// std::noise on the CPU and the GPU (2D, 3D, 4D, and Simplex about an f64
// planetary origin) against FastNoise2's outputs, the library it ports,
// recorded in tests/noise_reference.bin (noise_reference.h).

#include "brokernel/brokernel.h"
#include "noise_reference.h"

#undef NDEBUG
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

using namespace brokernel;

namespace {

uint32_t ulp_distance(float a, float b) {
    if (a == b) return 0;
    if (std::isnan(a) || std::isnan(b)) return UINT32_MAX;
    int32_t ia = 0, ib = 0;
    std::memcpy(&ia, &a, sizeof(float));
    std::memcpy(&ib, &b, sizeof(float));
    if (ia < 0) ia = int32_t(0x80000000u) - ia;
    if (ib < 0) ib = int32_t(0x80000000u) - ib;
    return static_cast<uint32_t>(std::abs(int64_t(ia) - int64_t(ib)));
}

struct ParityStats {
    float max_abs_err = 0.0f;
    uint32_t max_ulp = 0;
};

ParityStats compare_buffers(const std::vector<float>& got, const std::vector<float>& ref) {
    assert(got.size() == ref.size());
    ParityStats s{};
    for (size_t i = 0; i < got.size(); ++i) {
        float err = std::abs(got[i] - ref[i]);
        s.max_abs_err = std::max(s.max_abs_err, err);
        if (err > 1e-6f) {
            s.max_ulp = std::max(s.max_ulp, ulp_distance(got[i], ref[i]));
        }
    }
    return s;
}

static int g_failures = 0;

void check_node_parity(
    const char* name,
    const CompiledKernel* k,
    const std::vector<float>& ref,
    std::vector<float>& cpu_buf,
    std::vector<float>& gpu_buf,
    std::vector<KernelArg>& cpu_args,
    std::vector<KernelArg>& gpu_args,
    uint32_t N,
    float tol = 6e-5f) {
    assert(k != nullptr);
    std::fill(cpu_buf.begin(), cpu_buf.end(), -999.0f);
    std::fill(gpu_buf.begin(), gpu_buf.end(), -999.0f);

    bool ok_cpu = k->dispatch_cpu(GridShape(N), cpu_args);
    assert(ok_cpu);
    bool ok_gpu = k->dispatch_gpu(GridShape(N), gpu_args);
    assert(ok_gpu);

    ParityStats cs = compare_buffers(cpu_buf, ref);
    ParityStats gs = compare_buffers(gpu_buf, ref);
    if (cs.max_abs_err > tol || gs.max_abs_err > tol) {
        ++g_failures;
        std::cerr << "FAIL " << name << ": CPU max_err=" << cs.max_abs_err
                  << " (ulp=" << cs.max_ulp << "), GPU max_err=" << gs.max_abs_err
                  << " (ulp=" << gs.max_ulp << ") tol=" << tol << "\n";
        for (size_t i = 0; i < std::min<size_t>(N, 6); ++i) {
            std::cerr << "  [" << i << "] ref=" << ref[i]
                      << " cpu=" << cpu_buf[i] << " gpu=" << gpu_buf[i] << "\n";
        }
    } else {
        std::cout << "PASS " << name << " (cpu_max=" << cs.max_abs_err << ", gpu_max=" << gs.max_abs_err << ")\n";
    }
}

} // namespace

int main() {
    if (!brass::gpu::vulkan_available()) {
        std::cout << "test_noise_reference: no Vulkan device, skipped\n";
        return 77;
    }
    NoiseReference noise_ref;
    std::string load_error;
    if (!load_noise_reference(BROKERNEL_NOISE_REFERENCE, noise_ref, &load_error)) {
        std::cerr << "test_noise_reference: " << load_error << "\n";
        return 1;
    }

    const char* bk_src = R"(
        import std::noise::*;

        @kernel @grid(1)
        fn k_value2d(g: grid<1>, px: read_store<f32, 1>, py: read_store<f32, 1>, out: write_store<f32, 1>, seed: i32) {
            let i = g.x();
            out[i] = value2d<f32>(vec2<f32>(px[i], py[i]), seed);
        }
        @kernel @grid(1)
        fn k_value3d(g: grid<1>, px: read_store<f32, 1>, py: read_store<f32, 1>, pz: read_store<f32, 1>, out: write_store<f32, 1>, seed: i32) {
            let i = g.x();
            out[i] = value3d<f32>(vec3<f32>(px[i], py[i], pz[i]), seed);
        }
        @kernel @grid(1)
        fn k_value4d(g: grid<1>, px: read_store<f32, 1>, py: read_store<f32, 1>, pz: read_store<f32, 1>, pw: read_store<f32, 1>, out: write_store<f32, 1>, seed: i32) {
            let i = g.x();
            out[i] = value4d<f32>(vec4<f32>(px[i], py[i], pz[i], pw[i]), seed);
        }

        @kernel @grid(1)
        fn k_perlin2d(g: grid<1>, px: read_store<f32, 1>, py: read_store<f32, 1>, out: write_store<f32, 1>, seed: i32) {
            let i = g.x();
            out[i] = perlin2d<f32>(vec2<f32>(px[i], py[i]), seed);
        }
        @kernel @grid(1)
        fn k_perlin3d(g: grid<1>, px: read_store<f32, 1>, py: read_store<f32, 1>, pz: read_store<f32, 1>, out: write_store<f32, 1>, seed: i32) {
            let i = g.x();
            out[i] = perlin3d<f32>(vec3<f32>(px[i], py[i], pz[i]), seed);
        }
        @kernel @grid(1)
        fn k_perlin4d(g: grid<1>, px: read_store<f32, 1>, py: read_store<f32, 1>, pz: read_store<f32, 1>, pw: read_store<f32, 1>, out: write_store<f32, 1>, seed: i32) {
            let i = g.x();
            out[i] = perlin4d<f32>(vec4<f32>(px[i], py[i], pz[i], pw[i]), seed);
        }

        @kernel @grid(1)
        fn k_simplex2d(g: grid<1>, px: read_store<f32, 1>, py: read_store<f32, 1>, out: write_store<f32, 1>, seed: i32) {
            let i = g.x();
            out[i] = simplex2d<f32>(vec2<f32>(px[i], py[i]), seed);
        }
        @kernel @grid(1)
        fn k_simplex3d(g: grid<1>, px: read_store<f32, 1>, py: read_store<f32, 1>, pz: read_store<f32, 1>, out: write_store<f32, 1>, seed: i32) {
            let i = g.x();
            out[i] = simplex3d<f32>(vec3<f32>(px[i], py[i], pz[i]), seed);
        }
        @kernel @grid(1)
        fn k_simplex4d(g: grid<1>, px: read_store<f32, 1>, py: read_store<f32, 1>, pz: read_store<f32, 1>, pw: read_store<f32, 1>, out: write_store<f32, 1>, seed: i32) {
            let i = g.x();
            out[i] = simplex4d<f32>(vec4<f32>(px[i], py[i], pz[i], pw[i]), seed);
        }

        @kernel @grid(1)
        fn k_supersimplex2d(g: grid<1>, px: read_store<f32, 1>, py: read_store<f32, 1>, out: write_store<f32, 1>, seed: i32) {
            let i = g.x();
            out[i] = supersimplex2d<f32>(vec2<f32>(px[i], py[i]), seed);
        }
        @kernel @grid(1)
        fn k_supersimplex3d(g: grid<1>, px: read_store<f32, 1>, py: read_store<f32, 1>, pz: read_store<f32, 1>, out: write_store<f32, 1>, seed: i32) {
            let i = g.x();
            out[i] = supersimplex3d<f32>(vec3<f32>(px[i], py[i], pz[i]), seed);
        }
        @kernel @grid(1)
        fn k_supersimplex4d(g: grid<1>, px: read_store<f32, 1>, py: read_store<f32, 1>, pz: read_store<f32, 1>, pw: read_store<f32, 1>, out: write_store<f32, 1>, seed: i32) {
            let i = g.x();
            out[i] = supersimplex4d<f32>(vec4<f32>(px[i], py[i], pz[i], pw[i]), seed);
        }

        @kernel @grid(1)
        fn k_white2d(g: grid<1>, px: read_store<f32, 1>, py: read_store<f32, 1>, out: write_store<f32, 1>, seed: i32) {
            let i = g.x();
            out[i] = white2d<f32>(vec2<f32>(px[i], py[i]), seed);
        }
        @kernel @grid(1)
        fn k_white3d(g: grid<1>, px: read_store<f32, 1>, py: read_store<f32, 1>, pz: read_store<f32, 1>, out: write_store<f32, 1>, seed: i32) {
            let i = g.x();
            out[i] = white3d<f32>(vec3<f32>(px[i], py[i], pz[i]), seed);
        }
        @kernel @grid(1)
        fn k_white4d(g: grid<1>, px: read_store<f32, 1>, py: read_store<f32, 1>, pz: read_store<f32, 1>, pw: read_store<f32, 1>, out: write_store<f32, 1>, seed: i32) {
            let i = g.x();
            out[i] = white4d<f32>(vec4<f32>(px[i], py[i], pz[i], pw[i]), seed);
        }

        @kernel @grid(1)
        fn k_fbm2d(g: grid<1>, px: read_store<f32, 1>, py: read_store<f32, 1>, out: write_store<f32, 1>, seed: i32) {
            let i = g.x();
            out[i] = fbm_perlin<f32, 2>(vec2<f32>(px[i], py[i]), 4, 2.0, 0.5, 0.25, seed);
        }
        @kernel @grid(1)
        fn k_fbm3d(g: grid<1>, px: read_store<f32, 1>, py: read_store<f32, 1>, pz: read_store<f32, 1>, out: write_store<f32, 1>, seed: i32) {
            let i = g.x();
            out[i] = fbm_perlin<f32, 3>(vec3<f32>(px[i], py[i], pz[i]), 4, 2.0, 0.5, 0.25, seed);
        }
        @kernel @grid(1)
        fn k_fbm4d(g: grid<1>, px: read_store<f32, 1>, py: read_store<f32, 1>, pz: read_store<f32, 1>, pw: read_store<f32, 1>, out: write_store<f32, 1>, seed: i32) {
            let i = g.x();
            out[i] = fbm_perlin<f32, 4>(vec4<f32>(px[i], py[i], pz[i], pw[i]), 4, 2.0, 0.5, 0.25, seed);
        }

        @kernel @grid(1)
        fn k_ridged2d(g: grid<1>, px: read_store<f32, 1>, py: read_store<f32, 1>, out: write_store<f32, 1>, seed: i32) {
            let i = g.x();
            out[i] = ridged_perlin<f32, 2>(vec2<f32>(px[i], py[i]), 4, 2.0, 0.5, 0.25, seed);
        }
        @kernel @grid(1)
        fn k_ridged3d(g: grid<1>, px: read_store<f32, 1>, py: read_store<f32, 1>, pz: read_store<f32, 1>, out: write_store<f32, 1>, seed: i32) {
            let i = g.x();
            out[i] = ridged_perlin<f32, 3>(vec3<f32>(px[i], py[i], pz[i]), 4, 2.0, 0.5, 0.25, seed);
        }
        @kernel @grid(1)
        fn k_ridged4d(g: grid<1>, px: read_store<f32, 1>, py: read_store<f32, 1>, pz: read_store<f32, 1>, pw: read_store<f32, 1>, out: write_store<f32, 1>, seed: i32) {
            let i = g.x();
            out[i] = ridged_perlin<f32, 4>(vec4<f32>(px[i], py[i], pz[i], pw[i]), 4, 2.0, 0.5, 0.25, seed);
        }

        @kernel @grid(1)
        fn k_pingpong2d(g: grid<1>, px: read_store<f32, 1>, py: read_store<f32, 1>, out: write_store<f32, 1>, seed: i32) {
            let i = g.x();
            out[i] = ping_pong_fn<f32>(perlin2d<f32>(vec2<f32>(px[i], py[i]), seed), 2.0);
        }
        @kernel @grid(1)
        fn k_pingpong3d(g: grid<1>, px: read_store<f32, 1>, py: read_store<f32, 1>, pz: read_store<f32, 1>, out: write_store<f32, 1>, seed: i32) {
            let i = g.x();
            out[i] = ping_pong_fn<f32>(perlin3d<f32>(vec3<f32>(px[i], py[i], pz[i]), seed), 2.0);
        }
        @kernel @grid(1)
        fn k_pingpong4d(g: grid<1>, px: read_store<f32, 1>, py: read_store<f32, 1>, pz: read_store<f32, 1>, pw: read_store<f32, 1>, out: write_store<f32, 1>, seed: i32) {
            let i = g.x();
            out[i] = ping_pong_fn<f32>(perlin4d<f32>(vec4<f32>(px[i], py[i], pz[i], pw[i]), seed), 2.0);
        }

        @kernel @grid(1)
        fn k_cell_val2d(g: grid<1>, px: read_store<f32, 1>, py: read_store<f32, 1>, out: write_store<f32, 1>, seed: i32) {
            let i = g.x();
            out[i] = cellular_value2d<f32>(vec2<f32>(px[i], py[i]), seed, 0, 1.0);
        }
        @kernel @grid(1)
        fn k_cell_val3d(g: grid<1>, px: read_store<f32, 1>, py: read_store<f32, 1>, pz: read_store<f32, 1>, out: write_store<f32, 1>, seed: i32) {
            let i = g.x();
            out[i] = cellular_value3d<f32>(vec3<f32>(px[i], py[i], pz[i]), seed, 0, 1.0);
        }
        @kernel @grid(1)
        fn k_cell_val4d(g: grid<1>, px: read_store<f32, 1>, py: read_store<f32, 1>, pz: read_store<f32, 1>, pw: read_store<f32, 1>, out: write_store<f32, 1>, seed: i32) {
            let i = g.x();
            out[i] = cellular_value4d<f32>(vec4<f32>(px[i], py[i], pz[i], pw[i]), seed, 0, 1.0);
        }

        @kernel @grid(1)
        fn k_cell_dist2d(g: grid<1>, px: read_store<f32, 1>, py: read_store<f32, 1>, out: write_store<f32, 1>, seed: i32) {
            let i = g.x();
            out[i] = cellular_distance2d<f32>(vec2<f32>(px[i], py[i]), seed, 0, 0, 1.0);
        }
        @kernel @grid(1)
        fn k_cell_dist3d(g: grid<1>, px: read_store<f32, 1>, py: read_store<f32, 1>, pz: read_store<f32, 1>, out: write_store<f32, 1>, seed: i32) {
            let i = g.x();
            out[i] = cellular_distance3d<f32>(vec3<f32>(px[i], py[i], pz[i]), seed, 0, 0, 1.0);
        }
        @kernel @grid(1)
        fn k_cell_dist4d(g: grid<1>, px: read_store<f32, 1>, py: read_store<f32, 1>, pz: read_store<f32, 1>, pw: read_store<f32, 1>, out: write_store<f32, 1>, seed: i32) {
            let i = g.x();
            out[i] = cellular_distance4d<f32>(vec4<f32>(px[i], py[i], pz[i], pw[i]), seed, 0, 0, 1.0);
        }

        @kernel @grid(1)
        fn k_cell_lookup2d(g: grid<1>, px: read_store<f32, 1>, py: read_store<f32, 1>, out: write_store<f32, 1>, seed: i32) {
            let i = g.x();
            out[i] = cellular_lookup_perlin2d<f32>(vec2<f32>(px[i], py[i]), seed, 1.0, 1.0);
        }
        @kernel @grid(1)
        fn k_cell_lookup3d(g: grid<1>, px: read_store<f32, 1>, py: read_store<f32, 1>, pz: read_store<f32, 1>, out: write_store<f32, 1>, seed: i32) {
            let i = g.x();
            out[i] = cellular_lookup_perlin3d<f32>(vec3<f32>(px[i], py[i], pz[i]), seed, 1.0, 1.0);
        }
        @kernel @grid(1)
        fn k_cell_lookup4d(g: grid<1>, px: read_store<f32, 1>, py: read_store<f32, 1>, pz: read_store<f32, 1>, pw: read_store<f32, 1>, out: write_store<f32, 1>, seed: i32) {
            let i = g.x();
            out[i] = cellular_lookup_perlin4d<f32>(vec4<f32>(px[i], py[i], pz[i], pw[i]), seed, 1.0, 1.0);
        }

        @kernel @grid(1)
        fn k_warp_grad2d(g: grid<1>, px: read_store<f32, 1>, py: read_store<f32, 1>, out: write_store<f32, 1>, seed: i32) {
            let i = g.x();
            let wp = domain_warp_gradient2d<f32>(vec2<f32>(px[i], py[i]), seed, 1.5, 0.5);
            out[i] = perlin2d<f32>(wp, seed);
        }
        @kernel @grid(1)
        fn k_warp_grad3d(g: grid<1>, px: read_store<f32, 1>, py: read_store<f32, 1>, pz: read_store<f32, 1>, out: write_store<f32, 1>, seed: i32) {
            let i = g.x();
            let wp = domain_warp_gradient3d<f32>(vec3<f32>(px[i], py[i], pz[i]), seed, 1.5, 0.5);
            out[i] = perlin3d<f32>(wp, seed);
        }
        @kernel @grid(1)
        fn k_warp_grad4d(g: grid<1>, px: read_store<f32, 1>, py: read_store<f32, 1>, pz: read_store<f32, 1>, pw: read_store<f32, 1>, out: write_store<f32, 1>, seed: i32) {
            let i = g.x();
            let wp = domain_warp_gradient4d<f32>(vec4<f32>(px[i], py[i], pz[i], pw[i]), seed, 1.5, 0.5);
            out[i] = perlin4d<f32>(wp, seed);
        }

        @kernel @grid(1)
        fn k_warp_prog2d(g: grid<1>, px: read_store<f32, 1>, py: read_store<f32, 1>, out: write_store<f32, 1>, seed: i32) {
            let i = g.x();
            let wp = domain_warp_fractal_progressive<f32, 2>(vec2<f32>(px[i], py[i]), 3, 2.0, 0.5, 0.25, 1.5, 0.5, seed);
            out[i] = perlin2d<f32>(wp, seed);
        }
        @kernel @grid(1)
        fn k_warp_prog3d(g: grid<1>, px: read_store<f32, 1>, py: read_store<f32, 1>, pz: read_store<f32, 1>, out: write_store<f32, 1>, seed: i32) {
            let i = g.x();
            let wp = domain_warp_fractal_progressive<f32, 3>(vec3<f32>(px[i], py[i], pz[i]), 3, 2.0, 0.5, 0.25, 1.5, 0.5, seed);
            out[i] = perlin3d<f32>(wp, seed);
        }
        @kernel @grid(1)
        fn k_warp_prog4d(g: grid<1>, px: read_store<f32, 1>, py: read_store<f32, 1>, pz: read_store<f32, 1>, pw: read_store<f32, 1>, out: write_store<f32, 1>, seed: i32) {
            let i = g.x();
            let wp = domain_warp_fractal_progressive<f32, 4>(vec4<f32>(px[i], py[i], pz[i], pw[i]), 3, 2.0, 0.5, 0.25, 1.5, 0.5, seed);
            out[i] = perlin4d<f32>(wp, seed);
        }

        @kernel @grid(1)
        fn k_warp_indep2d(g: grid<1>, px: read_store<f32, 1>, py: read_store<f32, 1>, out: write_store<f32, 1>, seed: i32) {
            let i = g.x();
            let wp = domain_warp_fractal_independent<f32, 2>(vec2<f32>(px[i], py[i]), 3, 2.0, 0.5, 0.25, 1.5, 0.5, seed);
            out[i] = perlin2d<f32>(wp, seed);
        }
        @kernel @grid(1)
        fn k_warp_indep3d(g: grid<1>, px: read_store<f32, 1>, py: read_store<f32, 1>, pz: read_store<f32, 1>, out: write_store<f32, 1>, seed: i32) {
            let i = g.x();
            let wp = domain_warp_fractal_independent<f32, 3>(vec3<f32>(px[i], py[i], pz[i]), 3, 2.0, 0.5, 0.25, 1.5, 0.5, seed);
            out[i] = perlin3d<f32>(wp, seed);
        }
        @kernel @grid(1)
        fn k_warp_indep4d(g: grid<1>, px: read_store<f32, 1>, py: read_store<f32, 1>, pz: read_store<f32, 1>, pw: read_store<f32, 1>, out: write_store<f32, 1>, seed: i32) {
            let i = g.x();
            let wp = domain_warp_fractal_independent<f32, 4>(vec4<f32>(px[i], py[i], pz[i], pw[i]), 3, 2.0, 0.5, 0.25, 1.5, 0.5, seed);
            out[i] = perlin4d<f32>(wp, seed);
        }

        @kernel @cpu @grid(1)
        fn k_planet_f64_simplex3d(g: grid<1>, px: read_store<f32, 1>, py: read_store<f32, 1>, pz: read_store<f32, 1>, out: write_store<f32, 1>, origin: f64, seed: i32) {
            let i = g.x();
            let p = vec3<f64>((px[i] as f64) + origin, (py[i] as f64) + origin, (pz[i] as f64) + origin);
            out[i] = simplex3d<f64>(p, seed) as f32;
        }
    )";

    auto res = compile_source(bk_src, "noise_reference.bk");
    if (!res.ok) {
        std::cerr << res.error_message() << "\n";
    }
    assert(res.ok);

    constexpr int kSeed = 1337;
    const std::vector<float>& px = noise_ref.px;
    const std::vector<float>& py = noise_ref.py;
    const std::vector<float>& pz = noise_ref.pz;
    const std::vector<float>& pw = noise_ref.pw;
    const uint32_t N = static_cast<uint32_t>(px.size());
    std::vector<float> cpu_out(N), gpu_out(N);
    auto reference = [&](const std::string& name) -> const std::vector<float>& {
        const std::vector<float>* v = noise_ref.find(name);
        if (!v) {
            std::cerr << "test_noise_reference: no reference for " << name << "\n";
            std::exit(1);
        }
        return *v;
    };

    // Both builds are fast math (fused multiply-adds, fused at different
    // sites; FastNoise2's FastLengthSqrt is an approximate inverse square
    // root), so a lattice noise differs by up to ~6e-5 where a corner's
    // falloff is steep, and the cellular distances and the warps, which move
    // positions by them, by up to ~1e-4.
    constexpr float kTol = 1.5e-4f;
    auto run_dims = [&](const std::string& node, const char* kname_prefix) {
        for (int dim = 2; dim <= 4; ++dim) {
            const std::string name = node + " " + std::to_string(dim) + "D";
            const std::string kname = std::string(kname_prefix) + std::to_string(dim) + "d";
            std::vector<KernelArg> cargs = {KernelArg::store(px), KernelArg::store(py)};
            std::vector<KernelArg> gargs = cargs;
            if (dim >= 3) { cargs.push_back(KernelArg::store(pz)); gargs.push_back(KernelArg::store(pz)); }
            if (dim >= 4) { cargs.push_back(KernelArg::store(pw)); gargs.push_back(KernelArg::store(pw)); }
            cargs.push_back(KernelArg::store(cpu_out));
            gargs.push_back(KernelArg::store(gpu_out));
            cargs.push_back(KernelArg(kSeed));
            gargs.push_back(KernelArg(kSeed));
            check_node_parity(name.c_str(), res.find_kernel(kname), reference(name), cpu_out, gpu_out, cargs, gargs, N, kTol);
        }
    };

    run_dims("Value", "k_value");
    run_dims("Perlin", "k_perlin");
    run_dims("Simplex", "k_simplex");
    run_dims("SuperSimplex", "k_supersimplex");
    run_dims("White", "k_white");
    run_dims("FractalFBm", "k_fbm");
    run_dims("FractalRidged", "k_ridged");
    run_dims("PingPong", "k_pingpong");
    run_dims("CellularValue", "k_cell_val");
    run_dims("CellularDistance", "k_cell_dist");
    run_dims("CellularLookup", "k_cell_lookup");
    run_dims("DomainWarpGradient", "k_warp_grad");
    run_dims("DomainWarpFractalProgressive", "k_warp_prog");
    run_dims("DomainWarpFractalIndependent", "k_warp_indep");

    // Planetary double origin (6,371,000 m) Simplex 3D, on the CPU (f64 has
    // no GPU build).
    {
        const double origin = 6371000.0;
        const std::vector<float>& ref = reference("Simplex 3D f64 planet");
        std::vector<KernelArg> cargs = {KernelArg::store(px), KernelArg::store(py), KernelArg::store(pz), KernelArg::store(cpu_out), KernelArg(origin), KernelArg(kSeed)};
        const CompiledKernel* k = res.find_kernel("k_planet_f64_simplex3d");
        assert(k != nullptr && k->cpu_only && k->spirv.words.empty());
        std::fill(cpu_out.begin(), cpu_out.end(), -999.0f);
        assert(k->dispatch_cpu(GridShape(N), cargs));
        ParityStats cs = compare_buffers(cpu_out, ref);
        if (cs.max_abs_err > 1e-5f) {
            ++g_failures;
            std::cerr << "FAIL Simplex 3D (f64 planet origin): CPU max_err=" << cs.max_abs_err << "\n";
        }
    }

    assert(g_failures == 0);
    std::cout << "test_noise_reference: ALL 43 NODE/DIMENSION CONFIGURATIONS PASSED\n";
    return 0;
}
