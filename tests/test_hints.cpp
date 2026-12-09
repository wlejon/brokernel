// Hints (brokernel/hints.h): notes on an entry kernel of many scalar
// arguments and on a store of scalars read only at fixed indices; none where
// neither is so.

#include "brokernel/brokernel.h"
#include "brokernel/hints.h"

#undef NDEBUG
#include <cassert>
#include <iostream>
#include <string>
#include <vector>

using namespace brokernel;

namespace {

std::vector<Diagnostic> hints_of(const char* src) {
    DiagnosticBag parsed, out;
    auto ast = parse_source(src, "hints.bk", parsed);
    assert(ast);
    add_module_hints(*ast, out);
    for (const auto& d : out.items()) {
        assert(d.severity == Severity::Note);
        std::cout << d.format() << "\n";
    }
    return out.items();
}

bool any_has(const std::vector<Diagnostic>& ds, const std::string& text) {
    for (const auto& d : ds) {
        if (d.message.find(text) != std::string::npos) return true;
    }
    return false;
}

void test_many_scalars() {
    const auto ds = hints_of(R"(
        @kernel @grid(1)
        fn k_wide(g: grid<1>, out: write_store<f32, 1>, a: f32, b: f32, c: f32, d: f32, e: f32, f: f32,
                  h: f32, i: f32, j: f32, k: f32, l: f32, m: i32) { out[g.x()] = a; }
        @kernel @grid(1)
        fn k_narrow(g: grid<1>, out: write_store<f32, 1>, a: f32, b: vec3<f32>) { out[g.x()] = a; }
    )");
    assert(ds.size() == 1);
    assert(any_has(ds, "'k_wide' takes 12 scalar and vector arguments"));
    assert(any_has(ds, "k_wide.dispatch(grid, { a, b, ... })"));
}

void test_fixed_index_store() {
    const auto ds = hints_of(R"(
        const P_A: i32 = 0;
        const P_B: i32 = 1;
        const P_C: i32 = 2;
        fn helper(params: read_store<f32, 1>) -> f32 { return params[P_A]; }
        @kernel @grid(1)
        fn k_params(g: grid<1>, params: read_store<f32, 1>, out: write_store<f32, 1>) {
            let a = params[P_A];
            let b = params[P_B];
            let c = params[P_C + 1];
            out[g.x()] = a + b + c + params[3] + helper(params);
        }
        @kernel @grid(1)
        fn k_data(g: grid<1>, src: read_store<f32, 1>, out: write_store<f32, 1>) {
            out[g.x()] = src[P_A] + src[P_B] + src[P_C] + src[g.x()];
        }
    )");
    assert(ds.size() == 1);
    assert(any_has(ds, "'params' is read only at fixed indices (P_A, P_B, P_C"));
}

} // namespace

int main() {
    test_many_scalars();
    test_fixed_index_store();
    std::cout << "test_hints: ok\n";
    return 0;
}
