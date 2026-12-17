// Lexer and Parser tests for brokernel (.bk).

#include "brokernel/brokernel.h"

#undef NDEBUG
#include <cassert>
#include <iostream>
#include <string>

using namespace brokernel;

static void test_lex_tokens() {
    const char* src = R"(
        module world::terrain;
        import std::noise::{fbm, simplex3d};
        from filter import laplacian2d;
        const RADIUS: f64 = 6371000.0f64;
        @kernel @grid(2) @workgroup_size(8, 8, 1)
        fn erode(h: stencil<f64, 2, 1>, out: write_store<f64, 2>, dt: f64) {
            for dy in -1..=1 {
                let v = h.at(0, dy);
            }
        }
    )";
    SourceMap sm("terrain.bk", src);
    DiagnosticBag diags;
    auto tokens = lex_source(sm, diags);
    assert(!diags.has_errors());
    assert(!tokens.empty());
    assert(tokens.front().kind == TokenKind::KwModule);
    assert(tokens.back().kind == TokenKind::Eof);

    auto ast = parse_module(sm, tokens, diags);
    assert(ast != nullptr);
    assert(!diags.has_errors());
    assert(ast->module_name == "world::terrain");
    assert(ast->imports.size() == 2);
    assert(ast->imports[0].symbols.size() == 2);
    assert(ast->imports[1].symbols.size() == 1);
    assert(ast->consts.size() == 1);
    assert(ast->functions.size() == 1);
    assert(ast->functions[0].is_entry_kernel());
    assert(ast->functions[0].has_attribute("grid"));
    assert(ast->functions[0].has_attribute("workgroup_size"));
}

static void test_parse_generics_and_expressions() {
    const char* src = R"(
        struct Sample<T, const D: i32> {
            pos: vec<T, D>,
            height: T,
        }

        fn blend<T>(a: T, b: T, w: T) -> T {
            let clamped = w < 0.0 ? 0.0 : (w > 1.0 ? 1.0 : w);
            return a * (1.0 - clamped) + b * clamped;
        }
    )";
    DiagnosticBag diags;
    auto ast = parse_source(src, "generics.bk", diags);
    assert(ast != nullptr);
    assert(!diags.has_errors());
    assert(ast->structs.size() == 1);
    assert(ast->structs[0].generic_params.size() == 2);
    assert(!ast->structs[0].generic_params[0].is_const);
    assert(ast->structs[0].generic_params[1].is_const);
    assert(ast->functions.size() == 1);
    assert(ast->functions[0].generic_params.size() == 1);
}

static void test_parse_syntax_error_diagnostics() {
    const char* bad_src = R"(
        fn broken(x: f64 -> f64 {
            return x + ;
        }
    )";
    DiagnosticBag diags;
    auto ast = parse_source(bad_src, "broken.bk", diags);
    (void)ast;
    assert(diags.has_errors());
    std::string formatted = diags.format_all();
    assert(formatted.find("broken.bk:") != std::string::npos);
    assert(formatted.find("error:") != std::string::npos);
}

// Shapes the per-call depth guard did not see: 100k `else if`s recursed in
// parse_if_stmt, and 100k-term `a+a+...` or `x[0][0]...` built a tree as deep
// as it was long. Each is an error now, not a stack overflow (here, or in
// the passes and destructor that walk the tree).
static void test_parse_long_chains_are_bounded() {
    const int n = 100000;
    auto expect_depth_error = [](const std::string& src) {
        DiagnosticBag diags;
        auto ast = parse_source(src, "chain.bk", diags);
        (void)ast;
        assert(diags.has_errors());
        assert(diags.format_all().find("nesting depth limit exceeded") != std::string::npos);
    };
    std::string elifs = "fn f(x: i32) -> i32 { if x == 0 { return 0; }";
    for (int i = 0; i < n; ++i) elifs += " else if x == 1 { return 1; }";
    elifs += " return 2; }";
    expect_depth_error(elifs);

    std::string sum = "fn g(a: i32) -> i32 { return a";
    for (int i = 0; i < n; ++i) sum += " + a";
    sum += "; }";
    expect_depth_error(sum);

    std::string idx = "fn h(x: i32) -> i32 { return x";
    for (int i = 0; i < n; ++i) idx += "[0]";
    idx += "; }";
    expect_depth_error(idx);

    // Ordinary lengths still parse.
    std::string ok = "fn k(a: i32) -> i32 { if a == 0 { return 0; }";
    for (int i = 0; i < 50; ++i) ok += " else if a == 1 { return a + a + a + a; }";
    ok += " return a; }";
    DiagnosticBag diags;
    auto ast = parse_source(ok, "ok.bk", diags);
    assert(!diags.has_errors());
    (void)ast;
}

int main() {
    test_lex_tokens();
    test_parse_generics_and_expressions();
    test_parse_syntax_error_diagnostics();
    test_parse_long_chains_are_bounded();
    std::cout << "test_lexer_parser: ALL PASSED\n";
    return 0;
}
