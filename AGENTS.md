# AGENTS.md: brokernel

## Role & Boundaries

`brokernel` is the WGSL-family `.bk` kernel language and runtime. One kernel source compiles through `brass` to SPIR-V (compute, vertex, fragment), PTX, and MSL for the GPU, and to vectorized native x64/arm64 code for the CPU.

- **Optional JS API**: `brokernel_api` (`bro.kernel` for `bronze`) is off by default (`BROKERNEL_ENABLE_API=OFF`) so standalone C++20/C11 embedders have no JS runtime dependency. `bro` enables it.
- **Built-in stdlib**: `std::math`, `std::quat`, `std::hash`, `std::ray`, `std::noise`, `std::filter`, `std::sphere`, `std::color`, `std::dsp`, `std::audio`, `std::image`, `std::sim`, and `std::fuzzy`.
- **Boundaries**: `brokernel` owns the `.bk` frontend, sema, AD/quadrature, MIR lowering, compile cache, static proving/verification wrappers, and `bro.kernel` binding; backend codegen and SMT proving live in `brass`.

## Build & Test

Requires CMake 3.24+ and a C++20 compiler. Dependencies (`brass`, plus `bronze` when `BROKERNEL_ENABLE_API=ON`) resolve via `cmake/bro_deps.cmake` from sibling `../<name>` trees or `main`.

```bash
# Linux / macOS (Ninja)
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 4
ctest --test-dir build --output-on-failure

# With Bronze JS API (bro.kernel + test_kernel_api, test_kernel_graph_simd)
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBROKERNEL_ENABLE_API=ON
cmake --build build --parallel 4
ctest --test-dir build --output-on-failure

# Windows (MSVC)
cmake -B build
cmake --build build --config Release --parallel 4
ctest --test-dir build -C Release --output-on-failure
```

GPU tests without a Vulkan device exit with code `77` (CTest `SKIP_RETURN_CODE 77`).

## CMake Options & Targets

| Option / Target | Default / Type | Purpose |
|---|---|---|
| `BROKERNEL_ENABLE_API` | `OFF` | Builds `brokernel_api` (`bro.kernel`), `test_kernel_api`, and `test_kernel_graph_simd` (pulls `bronze`) |
| `BROKERNEL_BUILD_TESTS` | `PROJECT_IS_TOP_LEVEL` | Builds 29 C++ CTest binaries, `test_c_api`, and `brokernel_c_headers_check` (+ 2 API tests when `BROKERNEL_ENABLE_API=ON`) |
| `BROKERNEL_BUILD_TOOLS` | `PROJECT_IS_TOP_LEVEL` | Builds `brokernel-check` CLI checker |
| `BROKERNEL_BUILD_BENCH` | `PROJECT_IS_TOP_LEVEL` | Builds `bench_hillclimb` benchmark harness |
| `BROKERNEL_BUILD_SHARED` | `OFF` | Builds `brokernel_shared` (`brokernel::shared`) |
| `BROKERNEL_INSTALL` | `PROJECT_IS_TOP_LEVEL` | Installs headers (excluding `api.h`), CMake config, `brokernel.pc` |
| `brokernel` (`brokernel::brokernel`) | Static lib | Core C++20 + C11 kernel compiler and CPU/GPU runtime |
| `brokernel_shared` (`brokernel::shared`) | Optional `SHARED` lib | Shared library (`OUTPUT_NAME brokernel`) |
| `brokernel_api` | Static lib | Optional Bronze JS binding (`src/api/`) |
| `brokernel-check` | Executable | CLI type-checker, verifier (`--verify`, `--spirv-val`, `--sandbox`), `--costs`, `--profile`, `--prove` |
| `brokernel_c_headers_check` | Static C11 target | Compiles `test_c_headers.c` with `-std=c11 -Wall -Wextra -Werror` |

## Repository Layout

```
include/brokernel/   Public C++20 headers (brokernel.h, ast/types/sema/lowering/compile_cache/hints/kernel_arg.h) + brokernel_c.h
src/                 Lexer, parser (+ parser_decls.cpp), sema*, lowering_*, stdlib_*, runtime_{cpu,gpu,checks,knobs},
                     compile_cache*, kernel_{verify,prove,repair,report}, brokernel_c.cpp
src/api/             Optional Bronze JS binding (bro.kernel)
tools/               brokernel_check.cpp (standalone CLI checker)
tests/               29 C++ CTest binaries + test_c_api + brokernel_c_headers_check (+ test_kernel_api, test_kernel_graph_simd)
bench/, examples/    Hill-climb benchmarks and standalone C11/C++20 examples
docs/                language.md, compile-cache.md, embedding.md
```

## Load-Bearing Invariants

- **`f64` is `@cpu`-only**: GPU kernels (`@kernel`, `@vertex`, `@fragment`) reaching `f64` must remain a compile error at the `f64` site. Use `@cpu` kernels or CPU anchors + `f32` offsets for high precision.
- **Strict C11 header check**: `include/brokernel/brokernel_c.h` must compile cleanly under `-std=c11 -Wall -Wextra -Werror` (`brokernel_c_headers_check`).
- **Honest GPU skips**: GPU tests must return exit code `77` when no Vulkan device is present so CTest reports skipped, never silently passed.
- **Standalone install boundary**: `BROKERNEL_ENABLE_API` defaults to `OFF` and `include/brokernel/api.h` stays excluded from standalone installs.
- **File size limit**: keep every source and header file strictly under 1,000 lines; decompose growing modules.
- **Ecosystem workflow**: edit sibling repos (`brass`, `bronze`) in `../<name>`, never under `_deps/<name>-src/`. Ecosystem dependencies track `main` via `cmake/bro_deps.cmake` (release tags lock commits via `cmake/bro_lock.cmake`).
