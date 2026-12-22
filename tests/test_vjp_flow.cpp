// Reverse mode against forward mode: the gradient of a loss by its @knobs from
// compile_vjp's one sweep and from compile_knob_grid_grads, a knob at a time.
// They agree, or compile_vjp refuses the function: it never leaves part of a
// gradient out.
//
//   test_vjp_flow [file.bk fn cells]   compares them for `fn(g, A, n)` of a file, for every knob
#include "brokernel/brokernel.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace brokernel;

#define CHECK(cond)                                                                                \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "CHECK FAILED (%s:%d): %s\n", __FILE__, __LINE__, #cond);         \
            std::abort();                                                                          \
        }                                                                                          \
    } while (0)

namespace {

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

CompileResult compile(const std::string& src, const char* name) {
    CompileOptions opts;
    opts.runtime_knobs = true;
    auto res = compile_source(src, name, opts);
    if (!res.ok) std::fprintf(stderr, "%s: %s\n", name, res.error_message().c_str());
    CHECK(res.ok);
    return res;
}

void run(const CompiledKernel& k, size_t cells, std::vector<KernelArg> args) {
    std::string err;
    const bool ok = k.dispatch_cpu(GridShape(cells), args, nullptr, &err);
    if (!ok) std::fprintf(stderr, "%s: %s\n", k.name.c_str(), err.c_str());
    CHECK(ok);
}

std::vector<float> samples(size_t n) {
    std::vector<float> a(n);
    for (size_t i = 0; i < n; ++i) a[i] = std::sin(0.7f * static_cast<float>(i)) * 1.3f;
    return a;
}

// `body` declares cell_loss(g: grid<1>, A: read_store<f32, 1>) -> f32 over the knobs K and L.
void agree(const char* what, const std::string& body) {
    auto res = compile("@knob const K: f32 = 1.3;\n@knob const L: f32 = 0.4;\n" + body, what);
    auto fwd = res.compile_knob_grid_grads("cell_loss", {"K", "L"}, 1);
    CompileResult::VjpOptions vo;
    vo.knob_names = {"K", "L"};
    vo.grid_dim = 1;
    auto rev = res.compile_vjp("cell_loss", vo);
    if (!fwd.ok) std::fprintf(stderr, "%s forward: %s\n", what, fwd.error_message().c_str());
    if (!rev.ok) std::fprintf(stderr, "%s reverse: %s\n", what, rev.error_message().c_str());
    CHECK(fwd.ok && rev.ok);
    constexpr size_t N = 160;
    std::vector<float> a = samples(N);
    float f[2] = {0, 0}, r[2] = {0, 0};
    run(fwd.kernels[0], N, {KernelArg::store(a), KernelArg::buffer(f, sizeof(f))});
    run(rev.kernels[0], N, {KernelArg::store(a), KernelArg(1.0f), KernelArg::buffer(r, sizeof(r))});
    const float scale = std::fmax(1e-3f, std::fmax(std::fabs(f[0]), std::fabs(f[1])));
    std::printf("  %-28s dK %12.5f %12.5f   dL %12.5f %12.5f\n", what, f[0], r[0], f[1], r[1]);
    CHECK(std::fabs(f[0]) > 1e-4f);
    CHECK(std::fabs(f[0] - r[0]) < 1e-3f * scale);
    CHECK(std::fabs(f[1] - r[1]) < 1e-3f * scale);
}

void refused(const char* what, const std::string& body, const char* why) {
    auto res = compile("@knob const K: f32 = 1.3;\n" + body, what);
    CompileResult::VjpOptions vo;
    vo.knob_names = {"K"};
    vo.grid_dim = 1;
    auto rev = res.compile_vjp("cell_loss", vo);
    std::printf("  %-28s %s\n", what, rev.ok ? "NOT REFUSED" : rev.error_message().c_str());
    CHECK(!rev.ok);
    CHECK(rev.error_message().find(why) != std::string::npos);
}

const char* kLoss = "pub fn cell_loss(g: grid<1>, A: read_store<f32, 1>) -> f32 { return 3.0 * bent(A[g.x()]) + K; }\n";

void test_returns() {
    agree("return in a branch", std::string(R"(
        fn bent(x: f32) -> f32 {
            if x > 0.5 { return K * x; }
            return K * K * x + L;
        })") + kLoss);
    agree("return on both sides", std::string(R"(
        fn bent(x: f32) -> f32 {
            let y: f32 = x * K;
            if x > 0.5 { return y * L; } else if x > 0.0 { return sin(y); } else { return cos(y * L); }
        })") + kLoss);
    agree("a branch that may return", std::string(R"(
        fn bent(x: f32) -> f32 {
            var y: f32 = x * K;
            if x > 0.0 {
                y = y * y;
                if x > 0.6 { return y * L; }
                y += L * x;
            }
            return exp(-y);
        })") + kLoss);
    // The side not taken overflows: exp(200 |x|) is infinite, and 0 of it is still 0.
    agree("overflow on the other side", std::string(R"(
        fn bent(x: f32) -> f32 {
            let z: f32 = 200.0 * x * K;
            if z >= 0.0 { return L / (1.0 + exp(-z)); }
            let e: f32 = exp(z);
            return e * K / (1.0 + e);
        })") + kLoss);
    agree("the loss itself returns", R"(
        pub fn cell_loss(g: grid<1>, A: read_store<f32, 1>) -> f32 {
            let x: f32 = A[g.x()];
            if x > 0.5 { return K * x; }
            if x < -0.5 { return 0.0; }
            return K * L * x;
        })");
}

void test_branches() {
    agree("whole numbers by branch", std::string(R"(
        fn bent(x: f32) -> f32 {
            var n: i32 = 1;
            var up: bool = false;
            if x > 0.2 { n = 3; up = true; } else { n += 1; }
            let w: f32 = f32(n) * K;
            return up ? w * x : w * L;
        })") + kLoss);
    agree("a constant mode", std::string(R"(
        fn moded(mode: i32, x: f32) -> f32 {
            if mode == 0 { return x; } else if mode == 1 { return x * x * K; }
            return L * x;
        }
        fn bent(x: f32) -> f32 { return moded(1, x) + moded(2, x) + moded(0, K * x); })") + kLoss);
    agree("loops, one name twice", std::string(R"(
        fn bent(x: f32) -> f32 {
            var s: f32 = 0.0;
            for j in -1..2 { let c: f32 = f32(j) * K + x; if c > 0.3 { s += c * c; } }
            for j in 0..3 { let c: f32 = x * L - f32(j) * K; s = s + sin(c); }
            return s;
        })") + kLoss);
}

// A read behind a bound stays behind it: the last cell's neighbour is past the end of A.
void test_guarded_reads() {
    agree("a read behind a bound", R"(
        fn next(A: read_store<f32, 1>, i: i32) -> f32 {
            if i >= 159 { return L; }
            return A[i + 1] * K;
        }
        pub fn cell_loss(g: grid<1>, A: read_store<f32, 1>) -> f32 { return next(A, i32(g.x())) * 2.0; })");
}

void test_noise() {
    for (const char* n : {"simplex2d(vec2<f32>(x, 0.3 * x) * K, 3)", "simplex3d(vec3<f32>(x, 0.4, x * x) * K, 3)",
                          "supersimplex2d(vec2<f32>(x, 0.3) * K, 3)", "perlin2d(vec2<f32>(x, 0.3) * K, 3)",
                          "perlin3d(vec3<f32>(x, 0.3, 0.7) * K, 3)", "value2d(vec2<f32>(x, 0.3) * K, 3)",
                          "cellular_distance2d(vec2<f32>(x, 0.3) * K, 3, 0, 0, 1.0)"}) {
        agree(std::string(n).substr(0, std::string(n).find('(')).c_str(),
              std::string("import std::noise::*;\nfn bent(x: f32) -> f32 { return L * ") + n + "; }\n" + kLoss);
    }
}

void test_refusals() {
    refused("a struct", std::string(R"(
        struct Two { a: f32, b: f32 }
        fn both(x: f32) -> Two { return Two { a: x * K, b: x }; }
        fn bent(x: f32) -> f32 { let t: Two = both(x); return t.a + t.b; })") + kLoss, "cannot carry a gradient");
    refused("break", std::string(R"(
        fn bent(x: f32) -> f32 {
            var s: f32 = 0.0;
            for i in 0..4 { if s > 1.0 { break; } s += x * K; }
            return s;
        })") + kLoss, "'break'");
    refused("an argument written to", std::string(R"(
        fn bump(y: &mut f32, x: f32) { y = y + x * K; }
        fn bent(x: f32) -> f32 { var s: f32 = 0.0; bump(&mut s, x); return s; })") + kLoss, "for what it writes");
    refused("a return in a loop", std::string(R"(
        fn bent(x: f32) -> f32 {
            for i in 0..4 { if f32(i) > x { return x * K; } }
            return K;
        })") + kLoss, "inside a loop");
}

// compile_knob_grid_grads of many knobs is the sweep, with the arguments and slots the forward
// kernel has; a loop the sweep would have to bound goes forward, and is still right.
void test_grid_grads() {
    const char* knobs = "@knob const K: f32 = 1.3;\n@knob const V: vec3<f32> = vec3<f32>(0.2, 0.5, -0.7);\n@knob const L: f32 = 0.4;\n";
    const char* swept = R"(
        pub fn cell_loss(g: grid<1>, A: read_store<f32, 1>, n: i32) -> f32 {
            let x: f32 = A[g.x()];
            if g.x() >= n { return 0.0; }
            if x > 0.5 { return dot(V, vec3<f32>(x, x * x, K)) * L; }
            return V.y * sin(K * x) + L * V.z;
        })";
    const char* looped = R"(
        pub fn cell_loss(g: grid<1>, A: read_store<f32, 1>, n: i32) -> f32 {
            var s: f32 = 0.0;
            for i in 0..n * 2 { s += A[g.x()] * V.x * K + L * V.y * V.z; }
            return s;
        })";
    constexpr size_t N = 160;
    std::vector<float> a = samples(N);
    for (const char* body : {swept, looped}) {
        auto res = compile(std::string(knobs) + body, "grid grads");
        auto all = res.compile_knob_grid_grads("cell_loss", {"L", "V", "K"}, 1);
        if (!all.ok) std::fprintf(stderr, "%s\n", all.error_message().c_str());
        CHECK(all.ok);
        CHECK(all.kernels[0].name == "grad_grid_cell_loss");
        CHECK((all.source.find("grad_knob(") == std::string::npos) == (body == swept));
        float got[5] = {}, want[5] = {};
        run(all.kernels[0], N, {KernelArg::store(a), KernelArg(150), KernelArg::buffer(got, sizeof(got))});
        size_t slot = 0;
        for (const char* k : {"L", "V", "K"}) {
            auto one = res.compile_vjp("cell_loss", [&] {
                CompileResult::VjpOptions vo;
                vo.knob_names = {k};
                vo.grid_dim = 1;
                vo.max_loop_iters = 512;
                return vo;
            }());
            CHECK(one.ok);
            run(one.kernels[0], N, {KernelArg::store(a), KernelArg(150), KernelArg(1.0f), KernelArg::buffer(want + slot, (k[0] == 'V' ? 3 : 1) * 4)});
            slot += k[0] == 'V' ? 3 : 1;
        }
        for (int i = 0; i < 5; ++i) {
            std::printf("  grid grads slot %d: %12.5f %12.5f\n", i, got[i], want[i]);
            CHECK(std::fabs(got[i] - want[i]) < 1e-3f * std::fmax(1.0f, std::fabs(want[i])));
        }
    }
}

int compare_file(const char* path, const char* fn, int cells) {
    std::ifstream in(path);
    std::stringstream ss;
    ss << in.rdbuf();
    const std::string src = ss.str();
    std::vector<std::string> knobs;
    std::istringstream lines(src);
    for (std::string l; std::getline(lines, l);) {
        const std::string head = "@knob const ";
        if (l.rfind(head, 0) == 0) knobs.push_back(l.substr(head.size(), l.find(':') - head.size()));
    }
    auto res = compile(src, path);
    const auto t0 = Clock::now();
    CompileResult::VjpOptions vo;
    vo.knob_names = knobs;
    vo.grid_dim = 1;
    auto rev = res.compile_vjp(fn, vo);
    if (!rev.ok) { std::fprintf(stderr, "reverse: %s\n", rev.error_message().c_str()); return 1; }
    std::printf("reverse compiled in %.0f ms, %zu words of SPIR-V\n", ms_since(t0), rev.kernels[0].spirv.words.size());
    const size_t N = static_cast<size_t>(cells) * static_cast<size_t>(cells);
    std::vector<float> a = samples(N * 4), r(knobs.size() * 4, 0.0f);
    const auto t1 = Clock::now();
    run(rev.kernels[0], N, {KernelArg::store(a), KernelArg(cells), KernelArg(1.0f), KernelArg::buffer(r.data(), r.size() * 4)});
    std::printf("reverse ran in %.1f ms", ms_since(t1));
    std::vector<float> again(r.size(), 0.0f);
    const auto t3 = Clock::now();
    run(rev.kernels[0], N, {KernelArg::store(a), KernelArg(cells), KernelArg(1.0f), KernelArg::buffer(again.data(), again.size() * 4)});
    std::printf(", then in %.1f ms\n", ms_since(t3));
    const auto t4 = Clock::now();
    auto all = res.compile_knob_grid_grads(fn, knobs, 1);
    if (!all.ok) { std::fprintf(stderr, "%s\n", all.error_message().c_str()); return 1; }
    std::printf("knob grid grads compiled in %.0f ms, %zu words of SPIR-V\n", ms_since(t4), all.kernels[0].spirv.words.size());
    std::vector<float> g(r.size(), 0.0f);
    for (const char* when : {"first", "then"}) {
        const auto t5 = Clock::now();
        run(all.kernels[0], N, {KernelArg::store(a), KernelArg(cells), KernelArg::buffer(g.data(), g.size() * 4)});
        std::printf("  %s ran in %.1f ms\n", when, ms_since(t5));
    }
    double fwd_ms = 0.0;
    float worst = 0.0f;
    for (size_t i = 0; i < knobs.size(); ++i) {
        auto fwd = res.compile_knob_grid_grads(fn, {knobs[i]}, 1);
        if (!fwd.ok) { std::fprintf(stderr, "%s\n", fwd.error_message().c_str()); return 1; }
        float f = 0.0f;
        const auto t2 = Clock::now();
        run(fwd.kernels[0], N, {KernelArg::store(a), KernelArg(cells), KernelArg::buffer(&f, 4)});
        fwd_ms += ms_since(t2);
        const float rel = std::fabs(f - r[i]) / std::fmax(1e-3f, std::fabs(f));
        worst = std::fmax(worst, rel);
        std::printf("  %-10s forward %14.6f  reverse %14.6f  %.1e\n", knobs[i].c_str(), f, r[i], rel);
    }
    std::printf("forward ran in %.1f ms, a knob at a time; worst relative difference %.1e\n", fwd_ms, worst);
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 4) return compare_file(argv[1], argv[2], std::atoi(argv[3]));
    test_returns();
    test_branches();
    test_guarded_reads();
    test_noise();
    test_refusals();
    test_grid_grads();
    std::printf("PASS: test_vjp_flow\n");
    return 0;
}
