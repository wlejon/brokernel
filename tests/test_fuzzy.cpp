// std::fuzzy: a rule written with soft truths is the hard program at width
// 0, and its thresholds and widths fit to labels through the knob gradients.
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

// Topples when it is pushed hard and pushed high, unless it is heavy: two
// thresholds and a width, all knobs.
const char* kSrc = R"(
    import std::fuzzy;

    @knob const PUSH: f32 = 1.0;
    @knob const HIGH: f32 = 0.5;
    @knob const W: f32 = 0.0;

    pub fn rule(push: f32, height: f32, heavy: f32) -> f32 {
        let tips: f32 = fuzzy::both(fuzzy::gt_ratio(push, PUSH, W), fuzzy::gt(height, HIGH, W));
        return fuzzy::pick(fuzzy::gt(heavy, 0.5, W), 0.0, tips);
    }

    pub fn cell_loss(g: grid<1>, xs: read_store<f32, 1>, ys: read_store<f32, 1>, inv_n: f32) -> f32 {
        let i: i32 = g.x();
        let p: f32 = rule(xs[i * 3], xs[i * 3 + 1], xs[i * 3 + 2]);
        return fuzzy::bce(p, ys[i]) * inv_n;
    }

    @kernel @grid(1)
    pub fn loss(g: grid<1>, xs: read_store<f32, 1>, ys: read_store<f32, 1>, inv_n: f32, out: rw_store<f32, 1>) {
        out.atomic_add(0, cell_loss(g, xs, ys, inv_n));
    }

    @kernel @grid(1)
    pub fn predict(g: grid<1>, xs: read_store<f32, 1>, out: write_store<f32, 1>) {
        let i: i32 = g.x();
        out[i] = rule(xs[i * 3], xs[i * 3 + 1], xs[i * 3 + 2]);
    }
)";

float hard_rule(float push, float height, float heavy, float push_t, float high_t) {
    if (heavy > 0.5f) return 0.0f;
    return (push > push_t && height > high_t) ? 1.0f : 0.0f;
}

void test_fuzzy() {
    CompileOptions opts;
    opts.runtime_knobs = true;
    auto res = compile_source(kSrc, "fuzzy_rule.bk", opts);
    if (!res.ok) std::fprintf(stderr, "compile failed: %s\n", res.error_message().c_str());
    CHECK(res.ok);
    const CompiledKernel* k_loss = res.find_kernel("loss");
    const CompiledKernel* k_pred = res.find_kernel("predict");
    CHECK(k_loss && k_pred);
    auto grad_res = res.compile_knob_grid_grads("cell_loss", {"PUSH", "HIGH", "W"}, 1);
    if (!grad_res.ok) std::fprintf(stderr, "knob grads failed: %s\n", grad_res.error_message().c_str());
    CHECK(grad_res.ok);
    const CompiledKernel* k_grad = grad_res.find_kernel("grad_grid_cell_loss");
    CHECK(k_grad != nullptr);

    // Scenes: push over [0.1, 10] (log-spread), height and heaviness in
    // [0, 1]; labels from the hard rule at PUSH 3, HIGH 0.6.
    constexpr size_t N = 512;
    std::vector<float> xs(N * 3), ys(N);
    uint32_t s = 12345u;
    auto next = [&] { s = s * 1664525u + 1013904223u; return static_cast<float>(s >> 8) / 16777216.0f; };
    for (size_t i = 0; i < N; ++i) {
        xs[i * 3] = std::exp(std::log(0.1f) + next() * (std::log(10.0f) - std::log(0.1f)));
        xs[i * 3 + 1] = next();
        xs[i * 3 + 2] = next();
        ys[i] = hard_rule(xs[i * 3], xs[i * 3 + 1], xs[i * 3 + 2], 3.0f, 0.6f);
    }
    const float inv_n = 1.0f / static_cast<float>(N);
    std::string err;

    // 1. Width 0 is the hard program, exactly.
    {
        CHECK(k_pred->set_knobs({{"PUSH", ConstValue::from_f32(3.0f)}, {"HIGH", ConstValue::from_f32(0.6f)},
                                 {"W", ConstValue::from_f32(0.0f)}}));
        std::vector<float> out(N, -1.0f);
        KernelArg args[] = {KernelArg::store(xs), KernelArg::store(out)};
        CHECK(k_pred->dispatch_cpu(GridShape(N), args, nullptr, &err));
        for (size_t i = 0; i < N; ++i) CHECK(out[i] == ys[i]);
    }

    auto loss_at = [&](float push, float high, float w) {
        CHECK(k_loss->set_knobs({{"PUSH", ConstValue::from_f32(push)}, {"HIGH", ConstValue::from_f32(high)},
                                 {"W", ConstValue::from_f32(w)}}));
        float acc = 0.0f;
        KernelArg args[] = {KernelArg::store(xs), KernelArg::store(ys), KernelArg(inv_n), KernelArg::buffer(&acc, sizeof(acc))};
        CHECK(k_loss->dispatch_cpu(GridShape(N), args, nullptr, &err));
        return acc;
    };
    auto grads_at = [&](float push, float high, float w, float g[3]) {
        CHECK(k_grad->set_knobs({{"PUSH", ConstValue::from_f32(push)}, {"HIGH", ConstValue::from_f32(high)},
                                 {"W", ConstValue::from_f32(w)}}));
        g[0] = g[1] = g[2] = 0.0f;
        KernelArg args[] = {KernelArg::store(xs), KernelArg::store(ys), KernelArg(inv_n), KernelArg::buffer(g, 3 * sizeof(float))};
        CHECK(k_grad->dispatch_cpu(GridShape(N), args, nullptr, &err));
    };

    // 2. Soft, the gradients are the loss's (thresholds and the width alike).
    {
        const float p0 = 1.2f, h0 = 0.4f, w0 = 0.15f, eps = 1e-3f;
        float g[3];
        grads_at(p0, h0, w0, g);
        const float fd[3] = {
            (loss_at(p0 + eps, h0, w0) - loss_at(p0 - eps, h0, w0)) / (2 * eps),
            (loss_at(p0, h0 + eps, w0) - loss_at(p0, h0 - eps, w0)) / (2 * eps),
            (loss_at(p0, h0, w0 + eps) - loss_at(p0, h0, w0 - eps)) / (2 * eps),
        };
        for (int j = 0; j < 3; ++j) {
            std::printf("  d/d%s: knob grad %.5f, finite difference %.5f\n", j == 0 ? "PUSH" : j == 1 ? "HIGH" : "W", g[j], fd[j]);
            CHECK(std::fabs(g[j] - fd[j]) < 2e-2f * std::fmax(1.0f, std::fabs(fd[j])));
        }
        CHECK(std::fabs(g[0]) > 1e-3f && std::fabs(g[1]) > 1e-3f);
    }

    // 3. Adam over the thresholds from wrong ones finds the labels' (the
    // width anneals toward hard as it goes).
    float p[2] = {1.0f, 0.3f}, m[2] = {}, v[2] = {};
    for (int step = 1; step <= 400; ++step) {
        const float w = 0.3f * std::pow(0.02f / 0.3f, static_cast<float>(step) / 400.0f);
        float g[3];
        grads_at(p[0], p[1], w, g);
        for (int j = 0; j < 2; ++j) {
            m[j] = 0.9f * m[j] + 0.1f * g[j];
            v[j] = 0.999f * v[j] + 0.001f * g[j] * g[j];
            const float mh = m[j] / (1 - std::pow(0.9f, static_cast<float>(step)));
            const float vh = v[j] / (1 - std::pow(0.999f, static_cast<float>(step)));
            p[j] -= 0.02f * mh / (std::sqrt(vh) + 1e-8f);
        }
    }
    std::printf("  fitted PUSH %.3f (labels 3.0), HIGH %.3f (labels 0.6)\n", p[0], p[1]);
    CHECK(std::fabs(std::log(p[0] / 3.0f)) < 0.1f);
    CHECK(std::fabs(p[1] - 0.6f) < 0.03f);
    std::printf("test_fuzzy OK\n");
}

} // namespace

int main() {
    test_fuzzy();
    return 0;
}
