// Integer literals where a float is expected, select's argument order,
// keywords in module paths, and the note on integer atomics given a float's
// bits.

#include "brokernel/brokernel.h"
#include "brokernel/compile_cache.h"

#undef NDEBUG
#include <cassert>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

using namespace brokernel;

namespace {

size_t count(const CompileResult& res, Severity sev) {
    size_t n = 0;
    for (const auto& d : res.diagnostics.items()) n += d.severity == sev ? 1 : 0;
    return n;
}

bool has_message(const CompileResult& res, Severity sev, const std::string& text) {
    for (const auto& d : res.diagnostics.items()) {
        if (d.severity == sev && d.message.find(text) != std::string::npos) return true;
    }
    return false;
}

CompileResult compile_cpu(const char* src, const char* name) {
    auto res = compile_source(src, name);
    if (!res.ok) std::cerr << res.error_message() << "\n";
    return res;
}

void test_int_literal_where_float_expected() {
    // Every context with a concrete float type: let / var, assignment and
    // compound assignment, a store element, a non-generic parameter (and a
    // concrete parameter of a generic function), return, a binary operand,
    // a comparison, a vector splat.
    const char* src = R"(
        fn scale(x: f32, s: f32) -> f32 { return x * s; }
        fn one() -> f32 { return 1; }
        fn keep<T>(x: T, k: f32) -> T { return x * k; }

        @kernel @grid(1)
        fn k(g: grid<1>, out: rw_store<f32, 1>) {
            let a: f32 = 1;
            var b: f32 = -3;
            b = 2;
            b += 1;
            let c = scale(b, 4);
            let d = a * 2 + 3 - b;
            let e = 1 - d;
            let v: vec3<f32> = vec3<f32>(1.0, 2.0, 3.0) * 2;
            let s: vec2<f32> = 5;
            let w = keep(v.x, 2);
            if (e > 0) { b = 0; }
            out.store(1, 7);
            out[0] = a + c + d + e + v.y + s.x + w + one() + b;
            out.atomic_max(2, 5);
        }
    )";
    auto res = compile_cpu(src, "int_lit_float.bk");
    assert(res.ok);
    const auto* k = res.find_kernel("k");
    assert(k);
    std::vector<float> out = {0.0f, 0.0f, -10.0f};
    std::string err;
    assert(k->dispatch_cpu(GridShape(1), {KernelArg::store(out)}, nullptr, &err));
    // a=1, b=3 then 0, c=12, d=2, e=-1, v.y=4, s.x=5, w=4, one()=1
    assert(out[0] == 1.0f + 12.0f + 2.0f - 1.0f + 4.0f + 5.0f + 4.0f + 1.0f + 3.0f);
    assert(out[1] == 7.0f);
    assert(out[2] == 5.0f);

    // f64 on the CPU.
    const char* src64 = R"(
        @kernel @cpu fn k64(x: f64) -> f64 {
            let a: f64 = -2;
            return x * a + 1;
        }
    )";
    auto r64 = compile_cpu(src64, "int_lit_f64.bk");
    assert(r64.ok);
    assert(r64.default_kernel()->eval_f64({KernelArg(3.0)}) == -5.0);

    // Still errors: a non-literal int, a suffixed literal, an expression of
    // literals, an int variable in a float binary op.
    const char* bad = R"(
        @kernel @grid(1)
        fn k(g: grid<1>, out: write_store<f32, 1>) {
            let n: i32 = g.x();
            let a: f32 = n;
            let b: f32 = 1u;
            let c: f32 = 1 + 2;
            let d = a * n;
            out.write(a + b + c + d);
        }
    )";
    auto rb = compile_source(bad, "int_lit_bad.bk");
    assert(!rb.ok);
    assert(count(rb, Severity::Error) == 4);
    assert(has_message(rb, Severity::Error, "expected 'f32', got 'i32'"));
    assert(has_message(rb, Severity::Error, "expected 'f32', got 'u32'"));
    assert(has_message(rb, Severity::Error, "binary operator type mismatch: 'f32' vs 'i32'"));

    // A literal to a generic parameter keeps the type inference gives it.
    const char* gen = R"(
        fn pair<T>(a: T, b: T) -> T { return a + b; }
        @kernel @grid(1)
        fn k(g: grid<1>, out: write_store<f32, 1>) {
            let x: f32 = 2.0;
            out.write(pair(x, 1));
        }
    )";
    auto rg = compile_source(gen, "int_lit_generic.bk");
    assert(!rg.ok);
    assert(has_message(rg, Severity::Error, "type mismatch: expected 'f32', got 'i32'"));

    // One generic body at i32 and at f32: the literal is each one's.
    const char* both = R"(
        fn twice<T>(x: T) -> T { return x * 2; }
        @kernel @grid(1)
        fn k(g: grid<1>, out: write_store<f32, 1>, outi: write_store<i32, 1>) {
            let f: f32 = 1.5;
            out.write(twice(f));
            outi.write(twice(g.x() + 4));
        }
    )";
    auto rboth = compile_cpu(both, "int_lit_generic_both.bk");
    assert(rboth.ok);
    std::vector<float> outf(1, 0.0f);
    std::vector<int32_t> outi(1, 0);
    std::string err2;
    assert(rboth.find_kernel("k")->dispatch_cpu(GridShape(1), {KernelArg::store(outf), KernelArg::store(outi)},
                                                nullptr, &err2));
    assert(outf[0] == 3.0f && outi[0] == 8);
}

void test_select_order() {
    // WGSL's order (value, value, cond): one error naming the order.
    const char* src = R"(
        @kernel @grid(1)
        fn k(g: grid<1>, out: write_store<f32, 1>) {
            let c = g.x() > 3;
            let v: f32 = select(0.0, 1.0, c);
            out.write(v);
        }
    )";
    auto res = compile_source(src, "select_order.bk");
    assert(!res.ok);
    assert(count(res, Severity::Error) == 1);
    assert(has_message(res, Severity::Error,
                       "select(cond, a, b) takes the condition first (WGSL's select(f, t, cond) is the other way round)"));

    // A non-bool condition that is not the swapped order keeps its own error.
    const char* src2 = R"(
        @kernel @grid(1)
        fn k(g: grid<1>, out: write_store<f32, 1>) {
            out.write(select(1.0, 2.0, 3.0));
        }
    )";
    auto r2 = compile_source(src2, "select_cond.bk");
    assert(!r2.ok);
    assert(has_message(r2, Severity::Error, "cond is a f32, not a bool"));

    // The right order compiles.
    const char* ok = R"(
        @kernel @grid(1)
        fn k(g: grid<1>, out: write_store<f32, 1>) {
            out.write(select(g.x() > 3, 1.0, 0.0));
        }
    )";
    assert(compile_cpu(ok, "select_ok.bk").ok);
}

void test_keyword_module_path() {
    Compiler compiler;
    compiler.register_module("sw::shared", R"(
        module sw::shared;
        pub const GAIN: f32 = 2.0;
        pub fn boost(x: f32) -> f32 { return x * GAIN; }
    )");
    const char* src = R"(
        import sw::shared::*;
        use sw::shared::{boost};
        from sw::shared import GAIN;

        @kernel @grid(1)
        fn k(g: grid<1>, out: write_store<f32, 1>) {
            out.write(boost(1.5) + GAIN);
        }
    )";
    auto res = compiler.compile_source(src, "kw_path.bk");
    if (!res.ok) std::cerr << res.error_message() << "\n";
    assert(res.ok);
    std::vector<float> out(1, 0.0f);
    std::string err;
    assert(res.find_kernel("k")->dispatch_cpu(GridShape(1), {KernelArg::store(out)}, nullptr, &err));
    assert(out[0] == 5.0f);

    // Qualified through the module's name, as a statement's first word too.
    const char* qualified = R"(
        import sw::shared;

        @kernel @grid(1)
        fn k(g: grid<1>, out: write_store<f32, 1>) {
            shared::boost(0.0);
            out.write(shared::boost(1.0) + sw::shared::boost(2.0) + shared::GAIN);
        }
    )";
    auto rq = compiler.compile_source(qualified, "kw_path_qualified.bk");
    if (!rq.ok) std::cerr << rq.error_message() << "\n";
    assert(rq.ok);
    assert(rq.find_kernel("k")->dispatch_cpu(GridShape(1), {KernelArg::store(out)}, nullptr, &err));
    assert(out[0] == 8.0f);
}

void test_float_bits_atomic_note() {
    // The game's encoding of a float max on i32: a note, and it compiles.
    const char* src = R"(
        @kernel @grid(1)
        fn k(g: grid<1>, span: rw_store<i32, 1>, mx: rw_store<u32, 1>, vals: read_store<f32, 1>) {
            let over = vals.load(g.x());
            let bits = bitcast<i32>(over);
            span.atomic_max(0, 2147483647 - bits);
            atomic_min(mx, 1, bitcast<u32>(over) as u32);
        }
    )";
    auto res = compile_cpu(src, "float_bits_note.bk");
    assert(res.ok);
    assert(count(res, Severity::Note) == 2);
    assert(has_message(res, Severity::Note, "atomic_max on 'i32' is given an f32's bits"));
    assert(has_message(res, Severity::Note, "atomic_min on 'u32' is given an f32's bits"));

    // A compile-cache hit keeps them.
    const auto dir = std::filesystem::temp_directory_path() / "brokernel_ergonomics_cache";
    std::filesystem::remove_all(dir);
    CompileCacheConfig cfg;
    cfg.dir = dir;
    set_compile_cache(cfg);
    Compiler compiler;
    auto miss = compiler.compile_source(src, "float_bits_note.bk");
    auto hit = compiler.compile_source(src, "float_bits_note.bk");
    set_compile_cache(CompileCacheConfig{});
    std::filesystem::remove_all(dir);
    assert(miss.ok && hit.ok);
    assert(hit.cache_status == CacheStatus::Hit);
    assert(count(hit, Severity::Note) == 2);

    // Plain integer atomics, and other atomics of bits: no note.
    const char* plain = R"(
        @kernel @grid(1)
        fn k(g: grid<1>, s: rw_store<i32, 1>, vals: read_store<f32, 1>) {
            let i = g.x();
            let n = i32(vals.load(i));
            s.atomic_max(0, i * 3 - 7);
            s.atomic_min(1, n);
            s.atomic_add(2, bitcast<i32>(vals.load(i)));
        }
    )";
    auto rp = compile_cpu(plain, "plain_atomics.bk");
    assert(rp.ok);
    assert(count(rp, Severity::Note) == 0);
}

} // namespace

int main() {
    test_int_literal_where_float_expected();
    test_select_order();
    test_keyword_module_path();
    test_float_bits_atomic_note();
    std::cout << "test_lang_ergonomics: ALL PASSED\n";
    return 0;
}
