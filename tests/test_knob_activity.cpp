// Knob gradients differentiate only what depends on the knob: a noise whose
// position comes from the cell (hashed through bitcasts, which have no
// derivative) is a constant to them, while the knobs that scale or shift it
// get exact gradients, through helper functions and locals.
#include "brokernel/brokernel.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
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

const char* kSrc = R"(
    import std::noise::*;

    @knob const AMP: f32 = 0.7;
    @knob const SEA: f32 = 0.1;

    fn height(p: vec3<f32>) -> f32 {
        let c: f32 = simplex3d(p * 1.7, 3);
        let shore: f32 = c - SEA;
        return AMP * simplex3d(p * 4.0, 1) + shore * shore;
    }

    fn at(i: i32) -> f32 {
        let t: f32 = f32(i) * 0.013;
        return height(vec3<f32>(cos(t), sin(t), 0.3));
    }

    pub fn cell_loss(g: grid<1>, ys: read_store<f32, 1>, scale: f32) -> f32 {
        let i: i32 = g.x();
        let d: f32 = at(i) * scale - ys[i];
        return d * d;
    }

    @kernel @grid(1)
    pub fn loss(g: grid<1>, ys: read_store<f32, 1>, scale: f32, out: rw_store<f32, 1>) {
        out.atomic_add(0, cell_loss(g, ys, scale));
    }
)";

void test_knob_activity() {
    CompileOptions opts;
    opts.runtime_knobs = true;
    auto res = compile_source(kSrc, "knob_activity.bk", opts);
    if (!res.ok) std::fprintf(stderr, "compile failed: %s\n", res.error_message().c_str());
    CHECK(res.ok);
    const CompiledKernel* k_loss = res.find_kernel("loss");
    CHECK(k_loss);
    auto grad_res = res.compile_knob_grid_grads("cell_loss", {"AMP", "SEA"}, 1);
    if (!grad_res.ok) std::fprintf(stderr, "knob grads failed: %s\n", grad_res.error_message().c_str());
    CHECK(grad_res.ok);
    const CompiledKernel* k_grad = grad_res.find_kernel("grad_grid_cell_loss");
    CHECK(k_grad);

    constexpr size_t N = 400;
    std::vector<float> ys(N);
    for (size_t i = 0; i < N; ++i) ys[i] = 0.2f * std::sin(0.05f * static_cast<float>(i));
    const float scale = 1.3f;
    std::string err;

    auto loss_at = [&](float amp, float sea) {
        CHECK(k_loss->set_knobs({{"AMP", ConstValue::from_f32(amp)}, {"SEA", ConstValue::from_f32(sea)}}));
        float acc = 0.0f;
        KernelArg args[] = {KernelArg::store(ys), KernelArg(scale), KernelArg::buffer(&acc, sizeof(acc))};
        CHECK(k_loss->dispatch_cpu(GridShape(N), args, nullptr, &err));
        return acc;
    };
    const float a0 = 0.7f, s0 = 0.1f, eps = 1e-3f;
    CHECK(k_grad->set_knobs({{"AMP", ConstValue::from_f32(a0)}, {"SEA", ConstValue::from_f32(s0)}}));
    float g[2] = {0.0f, 0.0f};
    KernelArg args[] = {KernelArg::store(ys), KernelArg(scale), KernelArg::buffer(g, sizeof(g))};
    CHECK(k_grad->dispatch_cpu(GridShape(N), args, nullptr, &err));
    const float fd[2] = {(loss_at(a0 + eps, s0) - loss_at(a0 - eps, s0)) / (2 * eps),
                         (loss_at(a0, s0 + eps) - loss_at(a0, s0 - eps)) / (2 * eps)};
    for (int j = 0; j < 2; ++j) {
        std::printf("  d/d%s: knob grad %.5f, finite difference %.5f\n", j == 0 ? "AMP" : "SEA", g[j], fd[j]);
        CHECK(std::fabs(g[j] - fd[j]) < 1e-2f * std::fmax(1.0f, std::fabs(fd[j])));
        CHECK(std::fabs(g[j]) > 1e-3f);
    }
    std::printf("test_knob_activity OK\n");
}

} // namespace

int main() {
    test_knob_activity();
    return 0;
}
