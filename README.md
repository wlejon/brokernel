# brokernel

The WGSL-family kernel language (`.bk`) built so a coding agent can write, inspect, and tune world code fast. Part of the [bro ecosystem](https://github.com/wlejon/bro/blob/main/docs/ecosystem.md).

One kernel source compiles through [brass](https://github.com/wlejon/brass) to SPIR-V for the GPU and native x64/arm64 code for the CPU. The same function that fills a terrain tile on the GPU answers a height query for physics or camera placement on the CPU, with no second copy to keep in sync.

## Quick start

```cpp
#include "brokernel/brokernel.h"

const char* src = R"(
    fn poly(x: f32) -> f32 { return x * x * x + 2.0 * x; }

    @kernel fn eval_deriv(x: f32) -> f32 {
        return grad(poly, x);
    }
)";

auto res = brokernel::compile_source(src, "autodiff.bk");
const auto* k = res.find_kernel("eval_deriv");
float d = k->eval_f32({brokernel::KernelArg(3.0f)}); // 29.0 (3x^2 + 2)
// k->spirv.words holds verified SPIR-V; k->ensure_msl() lowers to MSL
```

## Architecture

```
world code (.bk files)
      │  brokernel: parse, check, AD / quadrature, lower
      ▼
brass MIR (KernelBuilder)
      ├── SpirvTarget  → SPIR-V (compute, vertex, fragment) for Vulkan
      └── brass native → x64 / arm64 vectorized functions for the CPU
```

- **brass** handles code generation (verified SPIR-V 1.5/1.6, MSL, PTX, and native CPU). `brokernel` is a frontend over it, alongside `bronze` (JS) and `brasslua` (Lua).
- **bro.kernel** (`src/api/`) exposes compilation, CPU/GPU dispatch, GPU command-graph recording (`bro.kernel.record` → `KernelGraph`), thread-safe C++ `CpuPointSampler` (`pointSamplerOf`), function harnesses, probes, knobs, and reflection to Bronze JavaScript.

## Capabilities

- **Single source for GPU & CPU:** `f32` GPU compute/vertex/fragment stages (`@kernel`, `@vertex`, `@fragment`, `@binding(set, binding)` descriptors, `GLSL.std.450` math) plus `@cpu` kernels with `f64` precision, vectorized grid loops, and SIMD point batching (AVX2 8-wide/4-wide and AArch64 NEON 4-wide).
- **Generics, grids & bounded stores:** generic math/noise/filters, `grid<1..3>` with 64-bit linear indices, compiler-visible `stencil<T, D>`, bounded `read_store`/`write_store`/`rw_store`, and built-in `std::math`, `std::quat`, `std::hash`, `std::ray`, `std::noise` (FastNoise2 nodes), `std::filter`, `std::sphere`, `std::color`, `std::dsp`, `std::audio`, `std::image`, `std::sim`, and `std::fuzzy`.
- **Inspect & tune without edits:** zero-cost `probe("label", expr)` value capture at any cell/pixel, `@knob const` runtime parameter overrides (`mod.withKnobs(...)`), and direct `mod.fn(name)` CPU/GPU test harnesses.
- **Autodiff & quadrature:** built-in forward-mode `grad(f, x)` for exact analytical derivatives, plus Gauss-Hermite `expect`/`moments` and 2×2 Gauss-Legendre `cell_expect` for LOD footprints.
- **Modules & JS reflection:** `import`/`use` with `pub` re-exports, on-demand module resolvers, `mod.consts`, `mod.enums`, `mod.structLayout(name)` (`std140`/`std430`), and `bro.kernel.registerConstants`.
- **Diagnostics, parity & static proving:** runtime `check`/`trap_non_finite`/`probe_if`/`compare_cpu_gpu`, plus `brokernel-check` (`--costs`, `--profile`, `--prove` for SMT NaN/Inf/div-by-zero/conversion proofs).
- **On-disk compile & CPU image cache:** caches SPIR-V, reflection, and native CPU shared-library images via Brass's `ArtifactCache` ([docs/compile-cache.md](docs/compile-cache.md)).

## Building & Embedding

```bash
# Linux / macOS
cmake -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release
ctest --test-dir build-release --output-on-failure

# Windows
cmake -B build
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

`brokernel` exposes both C++20 (`brokernel/brokernel.h`) and pure-C11 (`brokernel/brokernel_c.h`) APIs, with `BROKERNEL_ENABLE_API=OFF` by default so standalone embedders have no JS runtime dependency.

Install with `cmake --install build-release --prefix /opt/brokernel` for `find_package(brokernel CONFIG REQUIRED)` or `pkg-config` (`-DBROKERNEL_BUILD_SHARED=ON` optional).

### Standalone CLI Checker

```bash
brokernel-check world.bk -I modules/ --verify --costs --prove
```

`brokernel-check` type-checks, compiles, validates SPIR-V (`--spirv-val`, `--verify`, `--sandbox`), prints per-function MIR instruction costs (`--costs`), profiles fragment stages (`--profile`), and runs Brass's SMT prover over GPU builds (`--prove`). See [docs/language.md](docs/language.md).

## Documentation

| Doc | Contents |
|---|---|
| [docs/language.md](docs/language.md) | Language features, execution model, `brokernel-check --prove`, and source layout |
| [docs/compile-cache.md](docs/compile-cache.md) | On-disk compile cache, dependency keys, cached CPU images, and eviction |
| [docs/embedding.md](docs/embedding.md) | C++20 & C11 embedding, CMake options, `find_package`, and `pkg-config` |
| [examples/](examples/) | Runnable standalone examples (`c_compute`, `cpp_compute`) |

## License

[MIT](LICENSE). `std::noise` ports FastNoise2's nodes under FastNoise2's MIT license ([LICENSE-FastNoise2](LICENSE-FastNoise2)).
