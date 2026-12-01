// CompiledKernel::prove over real stages: a fragment's outputs, its stage
// inputs and their bounds, an image store of a vector texel, and the fast
// exp2 a GPU build calls.
#include "brokernel/brokernel.h"

#include <cstdio>
#include <cstdlib>
#include <string>

using namespace brokernel;

#define CHECK(cond)                                                                                \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "CHECK FAILED (%s:%d): %s\n", __FILE__, __LINE__, #cond);         \
            std::abort();                                                                          \
        }                                                                                          \
    } while (0)

static KernelProveReport prove(const char* src, const char* entry, const KernelProveOptions& po = {}) {
    CompileOptions opts;
    opts.compile_cpu = false;
    auto res = compile_source(src, "prove.bk", opts);
    if (!res.ok) std::fprintf(stderr, "compile err: %s\n", res.error_message().c_str());
    CHECK(res.ok);
    const CompiledKernel* k = res.find_kernel(entry);
    CHECK(k);
    KernelProveReport rep = k->prove(po);
    if (!rep.supported) std::fprintf(stderr, "%s: %s\n", entry, rep.diagnostic.c_str());
    return rep;
}

static bool has_finding(const KernelProveReport& rep, const std::string& kind, const std::string& status) {
    for (const auto& f : rep.findings) {
        if (f.kind == kind && f.status == status) return true;
    }
    return false;
}

// A fragment that writes its colour is proved: the output is a sink, and the
// stage input it divides by is named in<location>.<lane>.
static void test_fragment_stage_input() {
    const char* src = R"(
        @fragment fn f(@location(0) uv: vec2<f32>) {
            set_frag_color(vec4<f32>(1.0 / uv.x, uv.y, 0.0, 1.0));
        }
    )";
    KernelProveReport wide = prove(src, "f");
    CHECK(wide.supported);
    CHECK(has_finding(wide, "div-zero", "counterexample"));
    bool named = false;
    for (const auto& f : wide.findings) {
        for (const auto& in : f.counterexample) named = named || in.name == "in0.x";
    }
    CHECK(named);

    KernelProveOptions po;
    po.bounds["in0"] = {0.5, 1.0};
    KernelProveReport narrow = prove(src, "f", po);
    CHECK(narrow.supported);
    CHECK(narrow.counterexamples == 0);
    CHECK(narrow.unknown == 0);
}

// A compute kernel storing a vector texel: the store's vector argument is
// passed through, not an undefined value.
static void test_image_store_vector() {
    const char* src = R"(
        @binding(0, 0) var src_buf: read_buffer<vec4<f32>>;
        @binding(0, 1) @format(rgba32f) var dst: image2d<vec4<f32>>;

        @compute @workgroup_size(16, 16, 1)
        fn blit(w: i32) {
            let p = global_id().xy;
            if (p.x >= w) {
                return;
            }
            let t = src_buf[p.y * w + p.x];
            dst.store(p, t / max(t.w, 1.0));
        }
    )";
    KernelProveReport rep = prove(src, "blit");
    CHECK(rep.supported);
    CHECK(rep.diagnostic.empty());
    CHECK(rep.counterexamples == 0);
}

// exp2 is positive: 1 / exp2(x) cannot divide by zero for x in [-10, 10].
static void test_exp2_positive() {
    const char* src = R"(
        @fragment fn f(@location(0) x: f32) {
            set_frag_color(vec4<f32>(1.0 / exp2(x), 0.0, 0.0, 1.0));
        }
    )";
    KernelProveOptions po;
    po.bounds["in0"] = {-10.0, 10.0};
    KernelProveReport rep = prove(src, "f", po);
    CHECK(rep.supported);
    CHECK(rep.counterexamples == 0);
    CHECK(!has_finding(rep, "div-zero", "unknown"));
}

// One uniform field read as a scalar and then as the vector holding it: two
// values, not one, so the vector keeps its four lanes.
static void test_scalar_then_vector_read() {
    const char* src = R"(
        struct U {
            v: vec4<f32>,
        }
        @fragment fn g(@binding(0, 0) u: uniform<U>) {
            let a = u.v.x;
            if (a > 0.5) {
                set_frag_color(vec4<f32>(1.0, 0.0, 0.0, 1.0));
                return;
            }
            let b = u.v;
            set_frag_color(vec4<f32>(a, b.y, b.z / max(b.w, 1.0), 1.0));
        }
    )";
    KernelProveReport rep = prove(src, "g");
    CHECK(rep.supported);
    CHECK(rep.counterexamples == 0);
}

// Reads of one uniform slot are one value: past `u.v.x > 0.5` returning,
// `b.x - 1.0` (b = u.v) is never zero, so no counterexample may pick
// u.v.x = 0 for the guard and b.x = 1 for the division.
static void test_slot_reads_agree() {
    const char* src = R"(
        struct U {
            v: vec4<f32>,
        }
        @fragment fn g(@binding(0, 0) u: uniform<U>) {
            if (u.v.x > 0.5) {
                set_frag_color(vec4<f32>(1.0, 0.0, 0.0, 1.0));
                return;
            }
            let b = u.v;
            set_frag_color(vec4<f32>(1.0 / (b.x - 1.0), b.y, 0.0, 1.0));
        }
    )";
    KernelProveReport rep = prove(src, "g");
    CHECK(rep.supported);
    CHECK(!has_finding(rep, "div-zero", "counterexample"));
}

// The tightened range of a math result keeps a real hazard: exp2(0) - 1 is 0.
static void test_exp2_hazard_kept() {
    const char* src = R"(
        @fragment fn f(@location(0) x: f32) {
            set_frag_color(vec4<f32>(1.0 / (exp2(x) - 1.0), 0.0, 0.0, 1.0));
        }
    )";
    KernelProveOptions po;
    po.bounds["in0"] = {-1.0, 1.0};
    KernelProveReport rep = prove(src, "f", po);
    CHECK(rep.supported);
    CHECK(has_finding(rep, "div-zero", "counterexample"));
}

// `c ? log2(x) : y` computes the log on both sides; it is a hazard only where
// its arm is taken. x > 0 keeps log2 finite; x >= 0 takes log2(0).
static void test_select_arm_guard() {
    const char* guarded = R"(
        @fragment fn f(@location(0) x: f32) {
            let y = x > 0.0 ? log2(x) : -1.0;
            set_frag_color(vec4<f32>(y, 0.0, 0.0, 1.0));
        }
    )";
    KernelProveOptions po;
    po.bounds["in0"] = {0.0, 10.0};
    KernelProveReport rep = prove(guarded, "f", po);
    CHECK(rep.supported);
    CHECK(rep.counterexamples == 0);

    const char* unguarded = R"(
        @fragment fn f(@location(0) x: f32) {
            let y = x >= 0.0 ? log2(x) : -1.0;
            set_frag_color(vec4<f32>(y, 0.0, 0.0, 1.0));
        }
    )";
    KernelProveReport bad = prove(unguarded, "f", po);
    CHECK(bad.supported);
    CHECK(has_finding(bad, "overflow", "counterexample"));
}

// A declared @workgroup_size bounds local_id: 8 - local_id().x is never zero
// in an 8-wide workgroup, and is in a 9-wide one.
static void test_workgroup_size_bounds_local_id() {
    auto src = [](int n) {
        return std::string(R"(
            @binding(0, 0) var dst: buffer<f32>;
            @compute @workgroup_size()") + std::to_string(n) + R"(, 1, 1)
            fn k() {
                let t = local_id().x;
                dst[global_id().x] = 1.0 / f32(8 - t);
            }
        )";
    };
    KernelProveReport ok = prove(src(8).c_str(), "k");
    CHECK(ok.supported);
    CHECK(ok.counterexamples == 0);
    KernelProveReport bad = prove(src(9).c_str(), "k");
    CHECK(bad.supported);
    CHECK(has_finding(bad, "div-zero", "counterexample"));

    // A division the coordinates' bounds do not touch keeps its
    // counterexample, behind guards on them (the integers taken at their
    // upper bounds: width 0 would fail p.x < width).
    const char* guarded = R"(
        struct U { width: i32, height: i32, lo: f32, hi: f32 }
        @binding(0, 0) var dst: buffer<f32>;
        @compute @workgroup_size(8, 8, 1)
        fn k(u: U) {
            let p = global_id().xy * 4 + vec2<i32>(1, 1);
            if (p.x < u.width && p.y < u.height) {
                dst[p.x] = 1.0 / (u.hi - u.lo);
            }
        }
    )";
    KernelProveReport g = prove(guarded, "k");
    CHECK(g.supported);
    CHECK(has_finding(g, "div-zero", "counterexample"));
}

int main() {
    test_workgroup_size_bounds_local_id();
    test_select_arm_guard();
    test_slot_reads_agree();
    test_exp2_hazard_kept();
    test_scalar_then_vector_read();
    test_fragment_stage_input();
    test_exp2_positive();
    test_image_store_vector();
    std::printf("test_kernel_prove: ALL PASSED\n");
    return 0;
}
