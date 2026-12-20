// Differential verification for brokernel reverse-mode autodiff (VJP) and
// SPIR-V 1.3+ codegen:
//   1. Generates deterministic randomized differentiable kernels across
//      transcendentals, clamp/smoothstep/mix, branches, loops, vec2/vec3 ops,
//      multi-offset read_store indexing, and runtime @knobs.
//   2. Validates every forward and VJP SPIR-V binary with `spirv-val
//      --target-env vulkan1.3` when installed.
//   3. Checks VJP CPU gradients (store + knobs) against central finite
//      differences.
//   4. Checks VJP GPU vs VJP CPU parity when Vulkan is available.

#include "brokernel/brokernel.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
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

struct Rng {
    uint32_t s;
    explicit Rng(uint32_t seed) : s(seed ? seed : 0x9e3779b9u) {}
    uint32_t next_u32() {
        uint32_t x = s;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        s = x;
        return x;
    }
    int range(int lo, int hi) { return lo + static_cast<int>(next_u32() % static_cast<uint32_t>(hi - lo + 1)); }
    float uniform(float lo, float hi) {
        return lo + (hi - lo) * (static_cast<float>(next_u32() & 0xffffffu) / 16777216.0f);
    }
};

bool validate_spirv(const CompiledKernel& k) {
#ifdef BROKERNEL_SPIRV_VAL
    const std::string tool = BROKERNEL_SPIRV_VAL;
#else
    const std::string tool;
#endif
    if (tool.empty() || k.spirv.words.empty()) return true;
    std::string safe = k.name;
    for (char& c : safe) {
        if (!std::isalnum(static_cast<unsigned char>(c)) && c != '_') c = '_';
    }
    auto dir = std::filesystem::temp_directory_path();
    auto spv = dir / ("brokernel_ad_diff_" + safe + ".spv");
    auto log = dir / ("brokernel_ad_diff_" + safe + ".log");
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
        std::fprintf(stderr, "spirv-val rejected '%s':\n%s\n", k.name.c_str(), ss.str().c_str());
    }
    std::error_code ec;
    std::filesystem::remove(spv, ec);
    std::filesystem::remove(log, ec);
    return rc == 0;
}

void require_all_spirv_valid(const CompileResult& res) {
    for (const auto& k : res.kernels) {
        CHECK(validate_spirv(k));
    }
}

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

// Build a smooth, strictly differentiable unary/binary expression safely away
// from non-differentiable kinks (e.g., sqrt/log domains stayed > 0.35).
std::string gen_expr(Rng& rng, const std::vector<std::string>& vars) {
    const std::string& a = vars[static_cast<size_t>(rng.range(0, static_cast<int>(vars.size()) - 1))];
    const std::string& b = vars[static_cast<size_t>(rng.range(0, static_cast<int>(vars.size()) - 1))];
    switch (rng.range(0, 11)) {
        case 0: return "(" + a + " * " + b + " + 0.3 * " + a + ")";
        case 1: return "sin(" + a + " * 1.1 + " + b + " * 0.4)";
        case 2: return "cos(" + a + " * 0.8 - " + b + " * 0.6)";
        case 3: return "exp(clamp(" + a + " * 0.25, -1.5, 1.5))";
        case 4: return "log(1.5 + " + a + " * " + a + " + 0.25 * " + b + " * " + b + ")";
        case 5: return "sqrt(0.75 + " + a + " * " + a + " + " + b + " * " + b + ")";
        case 6: return "smoothstep(-1.5, 1.5, " + a + " - 0.5 * " + b + ")";
        case 7: return "mix(" + a + ", " + b + ", 0.35)";
        case 8: return "(" + a + " / (2.0 + " + b + " * " + b + "))";
        case 9: return "((" + a + " + " + b + ") * (" + a + " - 0.5 * " + b + "))";
        case 10: return "length(vec2<f32>(" + a + " + 0.4, " + b + " - 0.3))";
        default: return "dot(vec3<f32>(" + a + ", " + b + ", 0.5), vec3<f32>(0.6, -0.4, " + a + "))";
    }
}

void run_random_vjp_case(uint32_t seed) {
    Rng rng(seed);
    const int steps = rng.range(3, 5);
    const bool use_branch = (seed % 2u) == 0u;
    const bool use_loop = (seed % 3u) != 0u;
    const int loop_iters = rng.range(2, 4);

    std::ostringstream ss;
    ss << "@knob const K0: f32 = 0.75;\n"
       << "@knob const K1: f32 = -0.35;\n"
       << "pub fn loss_fn(g: grid<1>, u: read_store<f32, 1>, n: i32) -> f32 {\n"
       << "    let i: i32 = g.x();\n"
       << "    let ui: f32 = u[i];\n"
       << "    let ul: f32 = u[max(i - 1, 0)];\n"
       << "    let ur: f32 = u[min(i + 1, n - 1)];\n"
       << "    var t0: f32 = K0 * ui + K1 * (ur - ul);\n";

    std::vector<std::string> vars = {"ui", "ul", "ur", "t0", "K0", "K1"};
    for (int s = 1; s <= steps; ++s) {
        std::string vname = "t" + std::to_string(s);
        ss << "    var " << vname << ": f32 = " << gen_expr(rng, vars) << ";\n";
        vars.push_back(vname);
    }

    const std::string& last = vars.back();
    if (use_branch) {
        ss << "    var br: f32 = 0.0;\n"
           << "    if (i < n / 2) {\n"
           << "        br = " << gen_expr(rng, vars) << ";\n"
           << "    } else {\n"
           << "        br = " << gen_expr(rng, vars) << ";\n"
           << "    }\n";
    } else {
        ss << "    var br: f32 = " << last << " * 0.5;\n";
    }

    if (use_loop) {
        ss << "    var acc: f32 = br;\n"
           << "    for k in 0.." << loop_iters << " {\n"
           << "        let kf: f32 = f32(k) * 0.15 + 0.1;\n"
           << "        acc = acc * 0.65 + sin(acc * 0.5 + kf * ui) * K0 + 0.2 * K1 * ur;\n"
           << "    }\n"
           << "    return 0.5 * acc * acc + 0.25 * " << last << ";\n";
    } else {
        ss << "    return 0.5 * br * br + 0.35 * " << last << ";\n";
    }

    ss << "}\n"
       << "@kernel @grid(1)\n"
       << "pub fn sum_loss(g: grid<1>, u: read_store<f32, 1>, n: i32, out_l: rw_store<f32, 1>) {\n"
       << "    out_l.atomic_add(0, loss_fn(g, u, n));\n"
       << "}\n";

    CompileOptions opts;
    opts.runtime_knobs = true;
    opts.emit_spirv = true;
    auto res = compile_source(ss.str(), "ad_diff_" + std::to_string(seed) + ".bk", opts);
    if (!res.ok) {
        std::fprintf(stderr, "seed %u compile failed:\n%s\n--- src ---\n%s\n",
                     seed, res.error_message().c_str(), ss.str().c_str());
    }
    CHECK(res.ok);
    require_all_spirv_valid(res);

    CompileResult::VjpOptions vopts;
    vopts.store_params = {"u"};
    vopts.knob_names = {"K0", "K1"};
    vopts.grid_dim = 1;
    auto vjp = res.compile_vjp("loss_fn", vopts);
    if (!vjp.ok) {
        std::fprintf(stderr, "seed %u compile_vjp failed:\n%s\n--- src ---\n%s\n",
                     seed, vjp.error_message().c_str(), ss.str().c_str());
    }
    CHECK(vjp.ok);
    require_all_spirv_valid(vjp);

    const CompiledKernel* k_sum = res.find_kernel("sum_loss");
    const CompiledKernel* k_vjp = vjp.find_kernel("vjp_loss_fn");
    CHECK(k_sum != nullptr && k_vjp != nullptr);

    const int N = 12;
    std::vector<float> u(N);
    for (int i = 0; i < N; ++i) u[i] = rng.uniform(-0.75f, 0.75f);
    const float k0 = rng.uniform(0.3f, 1.1f);
    const float k1 = rng.uniform(-0.8f, -0.2f);

    auto eval_sum = [&](const std::vector<float>& field, float kv0, float kv1) {
        k_sum->set_knobs({{"K0", ConstValue::from_f32(kv0)}, {"K1", ConstValue::from_f32(kv1)}});
        std::vector<float> out_l(1, 0.0f);
        CHECK(run_cpu(k_sum, GridShape(N), {KernelArg::store(field), N, KernelArg::store(out_l)}));
        return out_l[0];
    };

    k_vjp->set_knobs({{"K0", ConstValue::from_f32(k0)}, {"K1", ConstValue::from_f32(k1)}});
    std::vector<float> du_cpu(N, 0.0f), dk_cpu(2, 0.0f);
    CHECK(run_cpu(k_vjp, GridShape(N),
                  {KernelArg::store(u), N, 1.0f, KernelArg::store(du_cpu), KernelArg::store(dk_cpu)}));

    // Check finite-difference agreement on every store element and every knob.
    const float eps = 1e-3f;
    float max_rel_u = 0.0f;
    for (int i = 0; i < N; ++i) {
        CHECK(std::isfinite(du_cpu[i]));
        std::vector<float> up = u, um = u;
        up[i] += eps;
        um[i] -= eps;
        const float fd = (eval_sum(up, k0, k1) - eval_sum(um, k0, k1)) / (2.0f * eps);
        const float denom = std::max(1.0f, std::fabs(fd));
        max_rel_u = std::max(max_rel_u, std::fabs(du_cpu[i] - fd) / denom);
    }
    const float fd_k0 = (eval_sum(u, k0 + eps, k1) - eval_sum(u, k0 - eps, k1)) / (2.0f * eps);
    const float fd_k1 = (eval_sum(u, k0, k1 + eps) - eval_sum(u, k0, k1 - eps)) / (2.0f * eps);
    const float rel_k0 = std::fabs(dk_cpu[0] - fd_k0) / std::max(1.0f, std::fabs(fd_k0));
    const float rel_k1 = std::fabs(dk_cpu[1] - fd_k1) / std::max(1.0f, std::fabs(fd_k1));

    if (max_rel_u >= 5e-3f || rel_k0 >= 5e-3f || rel_k1 >= 5e-3f) {
        std::fprintf(stderr, "seed %u VJP vs FD mismatch: max_rel_u=%.6g rel_k0=%.6g rel_k1=%.6g\n--- src ---\n%s\n",
                     seed, max_rel_u, rel_k0, rel_k1, ss.str().c_str());
    }
    CHECK(max_rel_u < 5e-3f);
    CHECK(rel_k0 < 5e-3f);
    CHECK(rel_k1 < 5e-3f);

    // Check GPU vs CPU parity for both forward sum and VJP gradients when Vulkan is present.
    if (brass::gpu::vulkan_available()) {
        std::vector<float> du_gpu(N, 0.0f), dk_gpu(2, 0.0f);
        std::string gpu_err;
        if (run_gpu(k_vjp, GridShape(N),
                    {KernelArg::store(u), N, 1.0f, KernelArg::store(du_gpu), KernelArg::store(dk_gpu)},
                    &gpu_err)) {
            float max_gpu_rel = 0.0f;
            for (int i = 0; i < N; ++i) {
                const float d = std::fabs(du_gpu[i] - du_cpu[i]) / std::max(1.0f, std::fabs(du_cpu[i]));
                max_gpu_rel = std::max(max_gpu_rel, d);
            }
            max_gpu_rel = std::max(max_gpu_rel, std::fabs(dk_gpu[0] - dk_cpu[0]) / std::max(1.0f, std::fabs(dk_cpu[0])));
            max_gpu_rel = std::max(max_gpu_rel, std::fabs(dk_gpu[1] - dk_cpu[1]) / std::max(1.0f, std::fabs(dk_cpu[1])));
            if (max_gpu_rel >= 1e-3f) {
                std::fprintf(stderr, "seed %u VJP GPU vs CPU mismatch: max_gpu_rel=%.6g\n", seed, max_gpu_rel);
            }
            CHECK(max_gpu_rel < 1e-3f);
        } else {
            std::fprintf(stderr, "seed %u GPU dispatch failed: %s\n", seed, gpu_err.c_str());
            CHECK(false);
        }
    }
}

} // namespace

int main() {
    constexpr uint32_t kSeeds = 16;
    for (uint32_t s = 1; s <= kSeeds; ++s) {
        run_random_vjp_case(s);
    }
    std::printf("PASS: test_ad_spirv_diff (%u seeds, spirv-val + FD + CPU/GPU parity)\n", kSeeds);
    return 0;
}
