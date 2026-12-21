# Embedding brokernel

`brokernel` compiles `.bk` kernel sources via [`brass`](https://github.com/wlejon/brass) to SPIR-V (GPU), MSL, PTX, and native x64/arm64 CPU machine code, and exposes both a C++20 API (`include/brokernel/brokernel.h`) and a pure-C11 API (`include/brokernel/brokernel_c.h`).

## Installing

Build and install from a checkout that also has `brass` (either installed beforehand via `CMAKE_PREFIX_PATH` or resolved as a sibling `../brass` / `bro_dependency` checkout):

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DBROKERNEL_BUILD_TESTS=OFF -DBROKERNEL_BUILD_BENCH=OFF
cmake --build build -j 4
cmake --install build --prefix /opt/brokernel
```

If using a pre-installed `brass`, pass `-DCMAKE_PREFIX_PATH=/opt/brass` during configure so `find_package(brass CONFIG)` finds it without cloning a copy.

| Option | Default | Purpose |
|---|---|---|
| `BROKERNEL_BUILD_TESTS` | `PROJECT_IS_TOP_LEVEL` | Build the unit test suite |
| `BROKERNEL_BUILD_BENCH` | `PROJECT_IS_TOP_LEVEL` | Build the benchmark executable (`bench_hillclimb`) |
| `BROKERNEL_BUILD_TOOLS` | `PROJECT_IS_TOP_LEVEL` | Build `brokernel-check` |
| `BROKERNEL_BUILD_SHARED` | `OFF` | Also build a shared library (`brokernel::shared`) |
| `BROKERNEL_INSTALL` | `PROJECT_IS_TOP_LEVEL` | Install headers, libraries, `brokernelConfig.cmake`, and `brokernel.pc` |
| `BROKERNEL_ENABLE_API` | `OFF` | Build optional Bronze JavaScript binding (`src/api/`); leave `OFF` for standalone native embedding |

## Consuming via CMake (`find_package`)

Both `brass` and `brokernel` prefixes should be visible in `CMAKE_PREFIX_PATH` (or installed into the same prefix):

### C11 / FFI Consumers

```cmake
find_package(brokernel CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE brokernel::brokernel) # or brokernel::shared
```

Include `"brokernel/brokernel_c.h"` from C11, C++, Rust `bindgen`, Zig `@cImport`, Go `cgo`, etc.

### C++20 Consumers

```cmake
find_package(brokernel CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE brokernel::brokernel)
target_compile_features(my_app PRIVATE cxx_std_20)
```

Include `<brokernel/brokernel.h>`.

## Consuming via `pkg-config`

`brokernel.pc` uses relocatable `${pcfiledir}` paths and declares `Requires: brass`:

```bash
cc -std=c11 main.c $(PKG_CONFIG_PATH=/opt/brokernel/lib/pkgconfig:/opt/brass/lib/pkgconfig pkg-config --cflags --libs --static brokernel) -o app
```

## Standalone Examples

- [examples/c_compute](../examples/c_compute/): pure-C11 compile, SPIR-V emission, and 1D grid CPU dispatch
- [examples/cpp_compute](../examples/cpp_compute/): C++20 forward-mode autodiff (`grad`), CPU eval, SPIR-V & MSL emission
