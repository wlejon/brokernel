#include "brokernel/brokernel.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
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

bool run_cpu(const CompiledKernel* k, GridShape g, std::initializer_list<KernelArg> list) {
    std::vector<KernelArg> args(list);
    std::string err;
    if (!k->dispatch_cpu(g, args, nullptr, &err)) {
        std::fprintf(stderr, "dispatch_cpu(%s) failed: %s\n", k->name.c_str(), err.c_str());
        return false;
    }
    return true;
}

bool run_gpu(const CompiledKernel* k, GridShape g, std::initializer_list<KernelArg> list, std::string* err = nullptr) {
    std::vector<KernelArg> args(list);
    return k->dispatch_gpu(g, args, nullptr, err);
}

void require_spirv_valid(const CompileResult& res) {
#ifdef BROKERNEL_SPIRV_VAL
    const std::string tool = BROKERNEL_SPIRV_VAL;
#else
    const std::string tool;
#endif
    if (tool.empty()) return;
    auto dir = std::filesystem::temp_directory_path();
    for (const auto& k : res.kernels) {
        if (k.spirv.words.empty()) continue;
        auto spv = dir / ("brokernel_vjp_" + k.name + ".spv");
        auto log = dir / ("brokernel_vjp_" + k.name + ".log");
        {
            std::ofstream out(spv, std::ios::binary);
            out.write(reinterpret_cast<const char*>(k.spirv.words.data()),
                      static_cast<std::streamsize>(k.spirv.words.size() * sizeof(uint32_t)));
        }
        std::string cmd = "\"" + tool + "\" --target-env vulkan1.3 \"" + spv.string() + "\" > \"" + log.string() + "\" 2>&1";
#ifdef _WIN32
        cmd = "\"" + cmd + "\"";   // cmd.exe takes the outermost quotes off
#endif
        const int rc = std::system(cmd.c_str());
        if (rc != 0) {
            std::ifstream in(log);
            std::ostringstream ss;
            ss << in.rdbuf();
            std::fprintf(stderr, "spirv-val rejected VJP '%s':\n%s\n", k.name.c_str(), ss.str().c_str());
        }
        std::error_code ec;
        std::filesystem::remove(spv, ec);
        std::filesystem::remove(log, ec);
        CHECK(rc == 0);
    }
}

void test_1d_stencil_and_knobs() {
    const char* src = R"(
        @knob const W_DIFF: f32 = 0.75;
        @knob const W_NONLIN: f32 = 0.40;

        fn smooth_pen(x: f32) -> f32 {
            return sin(x) * sin(x) + 0.25 * smoothstep(-1.0, 1.0, x);
        }

        pub fn energy(g: grid<1>, u: read_store<f32, 1>, n: i32) -> f32 {
            let i: i32 = g.x();
            let ui: f32 = u[i];
            var ur: f32 = ui;
            if (i + 1 < n) {
                ur = u[i + 1];
            } else {
                ur = u[i - 1];
            }
            let diff: f32 = ur - ui;
            return W_DIFF * 0.5 * diff * diff + W_NONLIN * smooth_pen(ui);
        }

        @kernel @grid(1)
        pub fn sum_energy(g: grid<1>, u: read_store<f32, 1>, n: i32, out_e: rw_store<f32, 1>) {
            out_e.atomic_add(0, energy(g, u, n));
        }
    )";

    CompileOptions opts;
    opts.runtime_knobs = true;
    auto res = compile_source(src, "vjp_1d.bk", opts);
    if (!res.ok) std::fprintf(stderr, "compile failed: %s\n", res.error_message().c_str());
    CHECK(res.ok);

    CompileResult::VjpOptions vopts;
    vopts.store_params = {"u"};
    vopts.knob_names = {"W_DIFF", "W_NONLIN"};
    vopts.grid_dim = 1;
    auto vjp = res.compile_vjp("energy", vopts);
    if (!vjp.ok) std::fprintf(stderr, "compile_vjp failed: %s\n", vjp.error_message().c_str());
    CHECK(vjp.ok);
    require_spirv_valid(res);
    require_spirv_valid(vjp);

    const CompiledKernel* k_sum = res.find_kernel("sum_energy");
    const CompiledKernel* k_vjp = vjp.find_kernel("vjp_energy");
    CHECK(k_sum && k_vjp);

    const int N = 16;
    std::vector<float> u(N);
    for (int i = 0; i < N; ++i) u[i] = 0.55f * std::sin(i * 0.45f) - 0.15f * std::cos(i * 0.3f);

    auto eval_total = [&](const std::vector<float>& field, float wd, float wn) {
        k_sum->set_knobs({{"W_DIFF", ConstValue::from_f32(wd)}, {"W_NONLIN", ConstValue::from_f32(wn)}});
        std::vector<float> out_e(1, 0.0f);
        CHECK(run_cpu(k_sum, GridShape(N), {KernelArg::store(field), N, KernelArg::store(out_e)}));
        return out_e[0];
    };

    const float wd0 = 1.15f, wn0 = 0.65f;
    k_vjp->set_knobs({{"W_DIFF", ConstValue::from_f32(wd0)}, {"W_NONLIN", ConstValue::from_f32(wn0)}});
    std::vector<float> du_cpu(N, 0.0f), dk_cpu(2, 0.0f);
    CHECK(run_cpu(k_vjp, GridShape(N),
                  {KernelArg::store(u), N, 1.0f, KernelArg::store(du_cpu), KernelArg::store(dk_cpu)}));

    const float eps = 1e-3f;
    float max_u_err = 0.0f;
    for (int i = 0; i < N; ++i) {
        std::vector<float> up = u, um = u;
        up[i] += eps;
        um[i] -= eps;
        float fd = (eval_total(up, wd0, wn0) - eval_total(um, wd0, wn0)) / (2.0f * eps);
        max_u_err = std::max(max_u_err, std::fabs(du_cpu[i] - fd));
    }
    float fd_wd = (eval_total(u, wd0 + eps, wn0) - eval_total(u, wd0 - eps, wn0)) / (2.0f * eps);
    float fd_wn = (eval_total(u, wd0, wn0 + eps) - eval_total(u, wd0, wn0 - eps)) / (2.0f * eps);
    float max_k_err = std::max(std::fabs(dk_cpu[0] - fd_wd), std::fabs(dk_cpu[1] - fd_wn));
    std::printf("test_1d_stencil_and_knobs CPU: max_u_err=%.6g max_k_err=%.6g\n", max_u_err, max_k_err);
    CHECK(max_u_err < 1e-3f);
    CHECK(max_k_err < 1e-3f);

    if (brass::gpu::vulkan_available()) {
        std::vector<float> du_gpu(N, 0.0f), dk_gpu(2, 0.0f);
        std::string gpu_err;
        if (run_gpu(k_vjp, GridShape(N),
                    {KernelArg::store(u), N, 1.0f, KernelArg::store(du_gpu), KernelArg::store(dk_gpu)},
                    &gpu_err)) {
            float gpu_diff = 0.0f;
            for (int i = 0; i < N; ++i) gpu_diff = std::max(gpu_diff, std::fabs(du_gpu[i] - du_cpu[i]));
            gpu_diff = std::max(gpu_diff, std::fabs(dk_gpu[0] - dk_cpu[0]));
            gpu_diff = std::max(gpu_diff, std::fabs(dk_gpu[1] - dk_cpu[1]));
            std::printf("test_1d_stencil_and_knobs GPU parity diff=%.6g\n", gpu_diff);
            CHECK(gpu_diff < 1e-4f);
        }
    }
}

void test_2d_loop_and_vectors() {
    const char* src = R"(
        pub fn field_loss_2d(g: grid<2>, h: read_store<f32, 2>, w: i32, hh: i32) -> f32 {
            let x: i32 = g.x();
            let y: i32 = g.y();
            if (x <= 0 || y <= 0 || x >= w - 1 || y >= hh - 1) { return 0.0; }
            var acc: f32 = 0.0;
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let v: f32 = h[x + dx, y + dy];
                    acc += v * 0.11111111;
                }
            }
            let gx: f32 = h[x + 1, y] - h[x - 1, y];
            let gy: f32 = h[x, y + 1] - h[x, y - 1];
            let grad_v: vec2<f32> = vec2<f32>(gx, gy);
            let nrm: f32 = length(grad_v + vec2<f32>(0.01, 0.02));
            return 0.5 * acc * acc + 0.35 * nrm;
        }

        @kernel @grid(2)
        pub fn sum_2d(g: grid<2>, h: read_store<f32, 2>, w: i32, hh: i32, out_l: rw_store<f32, 1>) {
            out_l.atomic_add(0, field_loss_2d(g, h, w, hh));
        }
    )";

    CompileOptions opts;
    opts.runtime_knobs = true;
    auto res = compile_source(src, "vjp_2d.bk", opts);
    if (!res.ok) std::fprintf(stderr, "compile 2d failed: %s\n", res.error_message().c_str());
    CHECK(res.ok);

    CompileResult::VjpOptions vopts;
    vopts.store_params = {"h"};
    auto vjp = res.compile_vjp("field_loss_2d", vopts);
    if (!vjp.ok) std::fprintf(stderr, "compile_vjp 2d failed: %s\n", vjp.error_message().c_str());
    CHECK(vjp.ok);
    require_spirv_valid(res);
    require_spirv_valid(vjp);

    const CompiledKernel* k_sum = res.find_kernel("sum_2d");
    const CompiledKernel* k_vjp = vjp.find_kernel("vjp_field_loss_2d");
    CHECK(k_sum && k_vjp);

    const int W = 8, H = 8;
    std::vector<float> h(W * H);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
            h[y * W + x] = 0.4f * std::sin(x * 0.7f + y * 0.5f) + 0.2f * std::cos(y * 0.9f);

    auto eval_total = [&](const std::vector<float>& grid) {
        std::vector<float> out_l(1, 0.0f);
        CHECK(run_cpu(k_sum, GridShape(W, H), {KernelArg::store(grid), W, H, KernelArg::store(out_l)}));
        return out_l[0];
    };

    std::vector<float> dh(W * H, 0.0f);
    CHECK(run_cpu(k_vjp, GridShape(W, H), {KernelArg::store(h), W, H, 1.0f, KernelArg::store(dh)}));

    const float eps = 1e-3f;
    float max_err = 0.0f;
    for (int idx = 0; idx < W * H; ++idx) {
        std::vector<float> hp = h, hm = h;
        hp[idx] += eps;
        hm[idx] -= eps;
        float fd = (eval_total(hp) - eval_total(hm)) / (2.0f * eps);
        max_err = std::max(max_err, std::fabs(dh[idx] - fd));
    }
    std::printf("test_2d_loop_and_vectors CPU: max_err=%.6g\n", max_err);
    CHECK(max_err < 1e-3f);
}

void test_multistep_chained_pde_trajectory() {
    const char* src = R"(
        @knob const DIFF: f32 = 0.18;
        @knob const DECAY: f32 = 0.06;

        @kernel @grid(1)
        pub fn step_pde(g: grid<1>, u_in: read_store<f32, 1>, n: i32, u_out: write_store<f32, 1>) {
            let i: i32 = g.x();
            if (i >= n) { return; }
            let il: i32 = i > 0 ? i - 1 : 0;
            let ir: i32 = i + 1 < n ? i + 1 : n - 1;
            let uc: f32 = u_in[i];
            let lap: f32 = u_in[il] - 2.0 * uc + u_in[ir];
            u_out[i] = uc + DIFF * lap - DECAY * uc * uc;
        }

        pub fn mse_loss(g: grid<1>, u: read_store<f32, 1>, target: read_store<f32, 1>) -> f32 {
            let i: i32 = g.x();
            let d: f32 = u[i] - target[i];
            return 0.5 * d * d;
        }

        @kernel @grid(1)
        pub fn sum_mse(g: grid<1>, u: read_store<f32, 1>, target: read_store<f32, 1>, out_l: rw_store<f32, 1>) {
            out_l.atomic_add(0, mse_loss(g, u, target));
        }
    )";

    CompileOptions opts;
    opts.runtime_knobs = true;
    auto res = compile_source(src, "vjp_pde.bk", opts);
    if (!res.ok) std::fprintf(stderr, "compile pde failed: %s\n", res.error_message().c_str());
    CHECK(res.ok);

    auto vjp_step_res = res.compile_vjp("step_pde", {{"u_in"}, {"DIFF", "DECAY"}, 1});
    if (!vjp_step_res.ok) std::fprintf(stderr, "vjp step failed: %s\n", vjp_step_res.error_message().c_str());
    CHECK(vjp_step_res.ok);
    require_spirv_valid(vjp_step_res);

    auto vjp_loss_res = res.compile_vjp("mse_loss", {{"u"}, {}, 1});
    if (!vjp_loss_res.ok) std::fprintf(stderr, "vjp loss failed: %s\n", vjp_loss_res.error_message().c_str());
    CHECK(vjp_loss_res.ok);
    require_spirv_valid(vjp_loss_res);

    const CompiledKernel* k_step = res.find_kernel("step_pde");
    const CompiledKernel* k_sum = res.find_kernel("sum_mse");
    const CompiledKernel* k_vjp_step = vjp_step_res.find_kernel("vjp_step_pde");
    const CompiledKernel* k_vjp_loss = vjp_loss_res.find_kernel("vjp_mse_loss");
    CHECK(k_step && k_sum && k_vjp_step && k_vjp_loss);

    const int N = 12;
    std::vector<float> u0(N), target(N);
    for (int i = 0; i < N; ++i) {
        u0[i] = 0.5f + 0.35f * std::sin(i * 0.55f);
        target[i] = 0.3f + 0.25f * std::cos(i * 0.45f);
    }

    auto rollout_loss = [&](const std::vector<float>& init_u, float diff_k, float decay_k) {
        k_step->set_knobs({{"DIFF", ConstValue::from_f32(diff_k)}, {"DECAY", ConstValue::from_f32(decay_k)}});
        std::vector<float> u1(N, 0.0f), u2(N, 0.0f), out_l(1, 0.0f);
        CHECK(run_cpu(k_step, GridShape(N), {KernelArg::store(init_u), N, KernelArg::store(u1)}));
        CHECK(run_cpu(k_step, GridShape(N), {KernelArg::store(u1), N, KernelArg::store(u2)}));
        CHECK(run_cpu(k_sum, GridShape(N), {KernelArg::store(u2), KernelArg::store(target), KernelArg::store(out_l)}));
        return out_l[0];
    };

    const float diff0 = 0.20f, decay0 = 0.08f;
    k_step->set_knobs({{"DIFF", ConstValue::from_f32(diff0)}, {"DECAY", ConstValue::from_f32(decay0)}});
    k_vjp_step->set_knobs({{"DIFF", ConstValue::from_f32(diff0)}, {"DECAY", ConstValue::from_f32(decay0)}});

    std::vector<float> u1(N, 0.0f), u2(N, 0.0f);
    CHECK(run_cpu(k_step, GridShape(N), {KernelArg::store(u0), N, KernelArg::store(u1)}));
    CHECK(run_cpu(k_step, GridShape(N), {KernelArg::store(u1), N, KernelArg::store(u2)}));

    std::vector<float> du2(N, 0.0f), du1(N, 0.0f), du0(N, 0.0f), dk(2, 0.0f);
    CHECK(run_cpu(k_vjp_loss, GridShape(N), {KernelArg::store(u2), KernelArg::store(target), 1.0f, KernelArg::store(du2)}));
    CHECK(run_cpu(k_vjp_step, GridShape(N), {KernelArg::store(u1), N, KernelArg::store(du2), KernelArg::store(du1), KernelArg::store(dk)}));
    CHECK(run_cpu(k_vjp_step, GridShape(N), {KernelArg::store(u0), N, KernelArg::store(du1), KernelArg::store(du0), KernelArg::store(dk)}));

    const float eps = 1e-3f;
    float max_u0_err = 0.0f;
    for (int i = 0; i < N; ++i) {
        std::vector<float> up = u0, um = u0;
        up[i] += eps;
        um[i] -= eps;
        float fd = (rollout_loss(up, diff0, decay0) - rollout_loss(um, diff0, decay0)) / (2.0f * eps);
        max_u0_err = std::max(max_u0_err, std::fabs(du0[i] - fd));
    }
    float fd_diff = (rollout_loss(u0, diff0 + eps, decay0) - rollout_loss(u0, diff0 - eps, decay0)) / (2.0f * eps);
    float fd_decay = (rollout_loss(u0, diff0, decay0 + eps) - rollout_loss(u0, diff0, decay0 - eps)) / (2.0f * eps);
    float max_k_err = std::max(std::fabs(dk[0] - fd_diff), std::fabs(dk[1] - fd_decay));
    std::printf("test_multistep_chained_pde_trajectory CPU: max_u0_err=%.6g max_k_err=%.6g\n", max_u0_err, max_k_err);
    CHECK(max_u0_err < 1e-3f);
    CHECK(max_k_err < 1e-3f);
}

void test_knob_propagation_and_grid_sum() {
    const char* src = R"(
        @knob const ALPHA: f32 = 0.5;
        @knob const BETA: f32 = 0.25;

        pub fn quad_loss(g: grid<1>, x: read_store<f32, 1>) -> f32 {
            let i: i32 = g.x();
            let v: f32 = x[i];
            return ALPHA * v * v + BETA * v;
        }

        @kernel @grid(1)
        pub fn scale_x(g: grid<1>, x: read_store<f32, 1>, y: write_store<f32, 1>) {
            let i: i32 = g.x();
            y[i] = ALPHA * x[i] + BETA;
        }
    )";

    CompileOptions opts;
    opts.runtime_knobs = true;
    auto res = compile_source(src, "vjp_knob_prop.bk", opts);
    CHECK(res.ok);

    // Mutate runtime knobs BEFORE synthesizing VJP and grid_sum — both must inherit live values.
    const CompiledKernel* k_scale = res.find_kernel("scale_x");
    CHECK(k_scale != nullptr);
    const float a1 = 1.75f, b1 = -0.60f;
    CHECK(k_scale->set_knobs({{"ALPHA", ConstValue::from_f32(a1)}, {"BETA", ConstValue::from_f32(b1)}}));

    auto sum_res = res.compile_grid_sum("quad_loss");
    if (!sum_res.ok) std::fprintf(stderr, "compile_grid_sum failed: %s\n", sum_res.error_message().c_str());
    CHECK(sum_res.ok);
    auto vjp_res = res.compile_vjp("quad_loss", {{"x"}, {"ALPHA", "BETA"}, 1});
    CHECK(vjp_res.ok);
    require_spirv_valid(sum_res);
    require_spirv_valid(vjp_res);

    const CompiledKernel* k_sum = sum_res.find_kernel("__sum_quad_loss");
    const CompiledKernel* k_vjp = vjp_res.find_kernel("vjp_quad_loss");
    CHECK(k_sum && k_vjp);

    const int N = 8;
    std::vector<float> x(N);
    float expected_sum = 0.0f, expected_da = 0.0f, expected_db = 0.0f;
    for (int i = 0; i < N; ++i) {
        x[i] = -0.8f + 0.25f * static_cast<float>(i);
        expected_sum += a1 * x[i] * x[i] + b1 * x[i];
        expected_da += x[i] * x[i];
        expected_db += x[i];
    }

    std::vector<float> out_sum(1, 0.0f);
    CHECK(run_cpu(k_sum, GridShape(N), {KernelArg::store(x), KernelArg::store(out_sum)}));
    CHECK(std::fabs(out_sum[0] - expected_sum) < 1e-4f);

    std::vector<float> dx(N, 0.0f), dk(2, 0.0f);
    CHECK(run_cpu(k_vjp, GridShape(N), {KernelArg::store(x), 1.0f, KernelArg::store(dx), KernelArg::store(dk)}));
    float max_x_err = 0.0f;
    for (int i = 0; i < N; ++i) {
        float exp_dx = 2.0f * a1 * x[i] + b1;
        max_x_err = std::max(max_x_err, std::fabs(dx[i] - exp_dx));
    }
    CHECK(max_x_err < 1e-4f);
    CHECK(std::fabs(dk[0] - expected_da) < 1e-4f);
    CHECK(std::fabs(dk[1] - expected_db) < 1e-4f);
    std::printf("test_knob_propagation_and_grid_sum: sum=%.6g max_x_err=%.6g\n", out_sum[0], max_x_err);
}

void test_dynamic_while_and_for_loops_with_subgroup_knobs() {
    const char* src = R"(
        @knob const DECAY: f32 = 0.85;
        @knob const BIAS: f32 = 0.05;

        // Dynamic while loop with unknown runtime trip count per thread.
        pub fn while_relax(g: grid<1>, u: read_store<f32, 1>) -> f32 {
            let i: i32 = g.x();
            var x: f32 = u[i];
            var acc: f32 = x;
            while (acc > 0.35) {
                acc = acc * DECAY + BIAS * x;
            }
            return acc * acc;
        }

        // Dynamic C-style for loop with runtime steps (>64), inner branch, and vec component update.
        pub fn dynamic_for_rollout(g: grid<1>, u: read_store<f32, 1>, steps: i32) -> f32 {
            let i: i32 = g.x();
            let ui: f32 = u[i];
            var p: vec2<f32> = vec2<f32>(ui, 0.25);
            for (var k: i32 = 0; k < steps; k += 1) {
                if (p.x > 0.5) {
                    p.x = 0.5 + (p.x - 0.5) * DECAY + BIAS * (ui - 0.5);
                } else {
                    p.x = 0.5 + (p.x - 0.5) * 0.92 + BIAS * (ui - 0.5);
                }
                p.y += 0.005 * p.x;
            }
            return p.x * p.x + p.y * p.y;
        }

        // Runtime-bounded for-in range loop (also tested at steps == 0 and steps == 80).
        pub fn runtime_range_loss(g: grid<1>, u: read_store<f32, 1>, steps: i32) -> f32 {
            let i: i32 = g.x();
            var a: f32 = u[i];
            for k in 0..steps {
                a = a * 0.95 + BIAS * u[i];
            }
            return a * a;
        }
    )";

    CompileOptions opts;
    opts.runtime_knobs = true;
    auto res = compile_source(src, "vjp_dyn_loops.bk", opts);
    if (!res.ok) std::fprintf(stderr, "compile failed: %s\n", res.error_message().c_str());
    CHECK(res.ok);

    // 1. Dynamic while loop VJP (CPU + GPU + spirv-val)
    {
        CompileResult::VjpOptions vopts;
        vopts.store_params = {"u"};
        vopts.knob_names = {"DECAY", "BIAS"};
        vopts.max_loop_iters = 128;
        vopts.subgroup_reduce_knobs = true;
        auto vjp = res.compile_vjp("while_relax", vopts);
        auto sum = res.compile_grid_sum("while_relax", 1);
        if (!vjp.ok) std::fprintf(stderr, "while_relax compile_vjp failed: %s\n", vjp.error_message().c_str());
        CHECK(vjp.ok && sum.ok);
        require_spirv_valid(vjp);

        const int N = 37; // Non-multiple of 32 to exercise partial subgroup election!
        std::vector<float> u(N);
        // Choose inputs whose trajectories stay away from the exact 0.35 threshold boundary under +/-1e-4 perturbation.
        for (int i = 0; i < N; ++i) u[i] = 0.55f + 0.004f * static_cast<float>(i);

        const CompiledKernel* k_sum = sum.find_kernel("__sum_while_relax");
        const CompiledKernel* k_vjp = vjp.find_kernel("vjp_while_relax");
        CHECK(k_sum && k_vjp);

        auto eval = [&](const std::vector<float>& f, float dec, float bi) {
            k_sum->set_knobs({{"DECAY", ConstValue::from_f32(dec)}, {"BIAS", ConstValue::from_f32(bi)}});
            std::vector<float> out(1, 0.0f);
            CHECK(run_cpu(k_sum, GridShape(N), {KernelArg::store(f), KernelArg::store(out)}));
            return out[0];
        };

        const float d0 = 0.72f, b0 = 0.04f;
        k_vjp->set_knobs({{"DECAY", ConstValue::from_f32(d0)}, {"BIAS", ConstValue::from_f32(b0)}});
        std::vector<float> du(N, 0.0f), dk(2, 0.0f);
        CHECK(run_cpu(k_vjp, GridShape(N), {KernelArg::store(u), 1.0f, KernelArg::store(du), KernelArg::store(dk)}));

        const float eps = 1e-4f;
        float max_u_err = 0.0f;
        for (int i = 0; i < N; ++i) {
            std::vector<float> up = u, um = u;
            up[i] += eps; um[i] -= eps;
            float fd = (eval(up, d0, b0) - eval(um, d0, b0)) / (2.0f * eps);
            // Skip points right at the discrete threshold jump if any
            if (std::fabs(fd) < 50.0f) max_u_err = std::max(max_u_err, std::fabs(du[i] - fd));
        }
        float fd_d = (eval(u, d0 + eps, b0) - eval(u, d0 - eps, b0)) / (2.0f * eps);
        float fd_b = (eval(u, d0, b0 + eps) - eval(u, d0, b0 - eps)) / (2.0f * eps);
        std::printf("while_relax CPU: max_u_err=%.6g dk=(%.5f,%.5f) fd=(%.5f,%.5f)\n",
                    max_u_err, dk[0], dk[1], fd_d, fd_b);
        CHECK(max_u_err < 2e-2f);
        CHECK(std::fabs(dk[0] - fd_d) < 5e-2f);
        CHECK(std::fabs(dk[1] - fd_b) < 5e-2f);

        if (brass::gpu::vulkan_available()) {
            std::vector<float> du_gpu(N, 0.0f), dk_gpu(2, 0.0f);
            std::string gerr;
            if (run_gpu(k_vjp, GridShape(N), {KernelArg::store(u), 1.0f, KernelArg::store(du_gpu), KernelArg::store(dk_gpu)}, &gerr)) {
                for (int i = 0; i < N; ++i) CHECK(std::fabs(du_gpu[i] - du[i]) < 1e-3f);
                CHECK(std::fabs(dk_gpu[0] - dk[0]) < 1e-2f);
                CHECK(std::fabs(dk_gpu[1] - dk[1]) < 1e-2f);
                std::printf("while_relax GPU: parity OK (N=%d partial subgroup)\n", N);
            }
        }
    }

    // 2. Dynamic C-style for loop with 100 iterations (>64!) + inner branch + vec2 component assign
    {
        CompileResult::VjpOptions vopts;
        vopts.store_params = {"u"};
        vopts.knob_names = {"DECAY", "BIAS"};
        vopts.max_loop_iters = 256;
        vopts.subgroup_reduce_knobs = true;
        auto vjp = res.compile_vjp("dynamic_for_rollout", vopts);
        auto sum = res.compile_grid_sum("dynamic_for_rollout", 1);
        if (!vjp.ok) std::fprintf(stderr, "dynamic_for_rollout compile_vjp failed: %s\n", vjp.error_message().c_str());
        CHECK(vjp.ok && sum.ok);
        require_spirv_valid(vjp);

        const int N = 37;
        const int steps = 100;
        std::vector<float> u(N);
        for (int i = 0; i < N; ++i) u[i] = 0.25f + 0.02f * static_cast<float>(i);

        const CompiledKernel* k_sum = sum.find_kernel("__sum_dynamic_for_rollout");
        const CompiledKernel* k_vjp = vjp.find_kernel("vjp_dynamic_for_rollout");
        CHECK(k_sum && k_vjp);

        auto eval = [&](const std::vector<float>& f, float dec, float bi) {
            k_sum->set_knobs({{"DECAY", ConstValue::from_f32(dec)}, {"BIAS", ConstValue::from_f32(bi)}});
            std::vector<float> out(1, 0.0f);
            CHECK(run_cpu(k_sum, GridShape(N), {KernelArg::store(f), steps, KernelArg::store(out)}));
            return out[0];
        };

        const float d0 = 0.85f, b0 = 0.05f;
        k_vjp->set_knobs({{"DECAY", ConstValue::from_f32(d0)}, {"BIAS", ConstValue::from_f32(b0)}});
        std::vector<float> du(N, 0.0f), dk(2, 0.0f);
        CHECK(run_cpu(k_vjp, GridShape(N), {KernelArg::store(u), steps, 1.0f, KernelArg::store(du), KernelArg::store(dk)}));

        const float eps = 1e-4f;
        float max_u_err = 0.0f;
        for (int i = 0; i < N; ++i) {
            std::vector<float> up = u, um = u;
            up[i] += eps; um[i] -= eps;
            float fd = (eval(up, d0, b0) - eval(um, d0, b0)) / (2.0f * eps);
            max_u_err = std::max(max_u_err, std::fabs(du[i] - fd));
        }
        float fd_d = (eval(u, d0 + eps, b0) - eval(u, d0 - eps, b0)) / (2.0f * eps);
        float fd_b = (eval(u, d0, b0 + eps) - eval(u, d0, b0 - eps)) / (2.0f * eps);
        std::printf("dynamic_for_rollout(100 iters) CPU: max_u_err=%.6g dk=(%.5f,%.5f) fd=(%.5f,%.5f)\n",
                    max_u_err, dk[0], dk[1], fd_d, fd_b);
        CHECK(max_u_err < 2e-2f);
        CHECK(std::fabs(dk[0] - fd_d) < 5e-2f);
        CHECK(std::fabs(dk[1] - fd_b) < 5e-2f);

        if (brass::gpu::vulkan_available()) {
            std::vector<float> du_gpu(N, 0.0f), dk_gpu(2, 0.0f);
            std::string gerr;
            if (run_gpu(k_vjp, GridShape(N), {KernelArg::store(u), steps, 1.0f, KernelArg::store(du_gpu), KernelArg::store(dk_gpu)}, &gerr)) {
                for (int i = 0; i < N; ++i) CHECK(std::fabs(du_gpu[i] - du[i]) < 2e-3f);
                CHECK(std::fabs(dk_gpu[0] - dk[0]) < 2e-2f);
                CHECK(std::fabs(dk_gpu[1] - dk[1]) < 2e-2f);
                std::printf("dynamic_for_rollout(100 iters) GPU: parity OK\n");
            }
        }
    }

    // 3. Runtime-bounded for-in range at steps=0 and steps=80
    {
        CompileResult::VjpOptions vopts;
        vopts.store_params = {"u"};
        vopts.knob_names = {"BIAS"};
        vopts.max_loop_iters = 128;
        auto vjp = res.compile_vjp("runtime_range_loss", vopts);
        if (!vjp.ok) std::fprintf(stderr, "runtime_range_loss compile_vjp failed: %s\n", vjp.error_message().c_str());
        CHECK(vjp.ok);
        require_spirv_valid(vjp);

        const CompiledKernel* k_vjp = vjp.find_kernel("vjp_runtime_range_loss");
        CHECK(k_vjp);
        const int N = 16;
        std::vector<float> u(N);
        for (int i = 0; i < N; ++i) u[i] = 0.3f + 0.1f * static_cast<float>(i);

        // Zero iterations: f(u) = u^2 => df/du = 2u, df/dBIAS = 0
        std::vector<float> du0(N, 0.0f), dk0(1, 0.0f);
        CHECK(run_cpu(k_vjp, GridShape(N), {KernelArg::store(u), 0, 1.0f, KernelArg::store(du0), KernelArg::store(dk0)}));
        for (int i = 0; i < N; ++i) CHECK(std::fabs(du0[i] - 2.0f * u[i]) < 1e-4f);
        CHECK(std::fabs(dk0[0]) < 1e-6f);

        // 80 iterations: a_80 = (0.95^80 + BIAS * (1 - 0.95^80)/0.05) * u = c * u => df/du = 2 * c^2 * u
        const float b0 = 0.05f;
        k_vjp->set_knobs({{"BIAS", ConstValue::from_f32(b0)}});
        std::vector<float> du80(N, 0.0f), dk80(1, 0.0f);
        CHECK(run_cpu(k_vjp, GridShape(N), {KernelArg::store(u), 80, 1.0f, KernelArg::store(du80), KernelArg::store(dk80)}));
        const float p80 = std::pow(0.95f, 80.0f);
        const float geom = (1.0f - p80) / 0.05f;
        const float c = p80 + b0 * geom;
        float exp_db = 0.0f;
        for (int i = 0; i < N; ++i) {
            CHECK(std::fabs(du80[i] - 2.0f * c * c * u[i]) < 2e-3f);
            exp_db += 2.0f * c * geom * u[i] * u[i];
        }
        CHECK(std::fabs(dk80[0] - exp_db) < 5e-2f);
        std::printf("runtime_range_loss(0 & 80 iters): OK\n");
    }
}

void test_mir_ad_verify_revolve_hvp_and_fusion() {
    const char* src = R"(
        pub fn quartic_2d(x: f32, y: f32) -> f32 {
            return x * x * x * y + 2.0 * x * y * y - 0.5 * y * y;
        }

        pub fn long_decay(x: f32, steps: i32) -> f32 {
            var s: f32 = x;
            for (var k: i32 = 0; k < steps; k += 1) {
                s = s * 0.99 + 0.005 * x * x;
            }
            return s;
        }

        @kernel @grid(1)
        pub fn scale_shift(g: grid<1>, u_in: read_store<f32, 1>, u_out: write_store<f32, 1>) {
            let i: i32 = g.x();
            let v: f32 = u_in[i];
            u_out[i] = v * v + 0.5 * v;
        }
    )";

    Compiler comp;
    auto res = comp.compile_source(src, "mir_ad_fusion.bk");
    if (!res.ok) std::fprintf(stderr, "mir_ad_fusion compile failed: %s\n", res.error_message().c_str());
    CHECK(res.ok);

    // 1. Formal SMT/algebraic verification certificate via Brass!
    {
        auto cert = res.verify_ad("quartic_2d");
        if (!cert.ok) std::fprintf(stderr, "verify_ad failed: %s\n", cert.diagnostic.c_str());
        CHECK(cert.ok);
        CHECK(cert.duality_proven);
        CHECK(cert.nan_safe);
        CHECK(cert.race_free);
        CHECK(cert.race_status == "skipped");
        std::printf("brokernel verify_ad(quartic_2d): duality=%s nan=%s queries=%u\n",
                    cert.duality_method.c_str(), cert.nan_method.c_str(), cert.queries_proven);

        // GPU kernel with global stores and no shared memory must NOT claim race_free=true when Skipped.
        auto gpu_cert = res.verify_ad("scale_shift");
        CHECK(!gpu_cert.ok);
        CHECK(!gpu_cert.race_free);
        CHECK(gpu_cert.race_status == "skipped");
        CHECK(gpu_cert.race_detail.find("global buffer stores not checked") != std::string::npos);
    }

    // 2. Exact 2nd-order HVP via Brass MIR build_hvp (JVP-over-VJP)!
    {
        auto hvp = res.compile_mir_hvp("quartic_2d");
        if (!hvp.ok) std::fprintf(stderr, "compile_mir_hvp failed: %s\n", hvp.diagnostic.c_str());
        CHECK(hvp.ok);
        CHECK(hvp.eval_cpu != nullptr);
        // f(x,y) = x^3 y + 2 x y^2 - 0.5 y^2
        // H = [[6 x y, 3 x^2 + 4 y], [3 x^2 + 4 y, 4 x - 1]]
        const float x = 1.5f, y = -0.8f, vx = 0.6f, vy = -1.2f;
        const float hxx = 6.0f * x * y;
        const float hxy = 3.0f * x * x + 4.0f * y;
        const float hyy = 4.0f * x - 1.0f;
        const float exp0 = hxx * vx + hxy * vy;
        const float exp1 = hxy * vx + hyy * vy;
        auto got = hvp.eval_cpu({x, y, vx, vy});
        CHECK(got.size() == 2);
        CHECK(std::fabs(got[0] - exp0) < 1e-4f);
        CHECK(std::fabs(got[1] - exp1) < 1e-4f);
        std::printf("brokernel compile_mir_hvp(quartic_2d): exact H*v OK (%.5f, %.5f)\n", got[0], got[1]);
    }

    // 3. Direct Brass MIR VJP with Revolve binomial checkpointing on a 1000-iter dynamic loop!
    {
        CompileResult::VjpOptions rv_opts;
        rv_opts.checkpoint_slots = 16;
        rv_opts.checkpoint_segment_len = 16;
        auto mvjp = res.compile_mir_vjp("long_decay", rv_opts);
        if (!mvjp.ok) std::fprintf(stderr, "compile_mir_vjp(long_decay) failed: %s\n", mvjp.diagnostic.c_str());
        CHECK(mvjp.ok);
        CHECK(mvjp.revolve_loops_checkpointed == 1);
        CHECK(mvjp.tape_alloca_bytes < 2048);
        CHECK(mvjp.eval_cpu != nullptr);
        const float xv = 1.4f;
        const int steps = 1000;
        const float p = std::pow(0.99f, static_cast<float>(steps));
        const float expected = p + (1.0f - p) * xv;
        auto got = mvjp.eval_cpu({xv, static_cast<float>(steps), 1.0f});
        CHECK(got.size() == 1);
        std::printf("brokernel compile_mir_vjp(long_decay, 1000 iters, Revolve %zu bytes): got=%.6f exp=%.6f OK\n",
                    mvjp.tape_alloca_bytes, got[0], expected);
        CHECK(std::fabs(got[0] - expected) < 1e-3f);
    }

    // 4. Cross-boundary brotensor <-> .bk prologue/epilogue fusion + single-dispatch VJP!
    {
        CompileResult::FusedKernelSpec fspec;
        fspec.fused_name = "scale_shift_fused";
        fspec.prologue_store = "u_in";
        fspec.prologue_ops = {{"silu", 0.0f}};
        fspec.epilogue_store = "u_out";
        fspec.epilogue_ops = {{"mul", 0.5f}, {"add", 1.0f}};
        auto fused = res.compile_fused("scale_shift", fspec);
        if (!fused.ok) std::fprintf(stderr, "compile_fused failed: %s\n", fused.error_message().c_str());
        CHECK(fused.ok);
        require_spirv_valid(fused);

        CompileResult::VjpOptions vopts;
        vopts.store_params = {"u_in"};
        auto fvjp = fused.compile_vjp("scale_shift_fused", vopts);
        if (!fvjp.ok) std::fprintf(stderr, "fused compile_vjp failed: %s\n", fvjp.error_message().c_str());
        CHECK(fvjp.ok);
        require_spirv_valid(fvjp);

        const CompiledKernel* kf = fused.find_kernel("scale_shift_fused");
        const CompiledKernel* kb = fvjp.find_kernel("vjp_scale_shift_fused");
        CHECK(kf && kb);
        const int N = 16;
        std::vector<float> u(N), out(N, 0.0f), dout(N), du(N, 0.0f);
        for (int i = 0; i < N; ++i) {
            u[i] = -1.2f + 0.17f * static_cast<float>(i);
            dout[i] = 0.5f + 0.1f * static_cast<float>(i);
        }
        CHECK(run_cpu(kf, GridShape(N), {KernelArg::store(u), KernelArg::store(out)}));
        CHECK(run_cpu(kb, GridShape(N), {KernelArg::store(u), KernelArg::store(dout), KernelArg::store(du)}));

        // Verify both forward and fused VJP backward against exact analytic derivatives!
        for (int i = 0; i < N; ++i) {
            const float x = u[i];
            const float sig = 1.0f / (1.0f + std::exp(-x));
            const float s = x * sig;
            const float ds_dx = sig + x * sig * (1.0f - sig);
            const float y = 0.5f * (s * s + 0.5f * s) + 1.0f;
            const float dy_dx = 0.5f * (2.0f * s + 0.5f) * ds_dx;
            CHECK(std::fabs(out[i] - y) < 1e-5f);
            CHECK(std::fabs(du[i] - dout[i] * dy_dx) < 1e-4f);
        }
        std::printf("brokernel compile_fused(silu -> .bk -> mul/add) + single-dispatch VJP: OK\n");
    }
}

} // namespace

int main() {
    test_1d_stencil_and_knobs();
    test_2d_loop_and_vectors();
    test_multistep_chained_pde_trajectory();
    test_knob_propagation_and_grid_sum();
    test_dynamic_while_and_for_loops_with_subgroup_knobs();
    test_mir_ad_verify_revolve_hvp_and_fusion();
    std::printf("PASS: test_vjp_ad\n");
    return 0;
}
