# brokernel Language, Execution Model & CLI Checker

`brokernel` is a statically typed, WGSL-family kernel language (`.bk`) designed for rapid world iteration by coding agents. One source compiles through [brass](https://github.com/wlejon/brass) to SPIR-V for the GPU and native x64/arm64 code for the CPU.

## Agent-First Language Features

### Named Probes (`probe("label", expr)`)

Wrap any scalar or vector subexpression in `probe("cu", cu)` inside any function, compute kernel, or fragment stage:

- Returns its argument unchanged and compiles to a zero-cost no-op in normal builds.
- When probed (`kernel.probe(...)`, `fn.probe(...)`, `CompiledKernel::probe_cpu` / `probe_gpu`, or fragment stage probing at `@binding(4, 23)`), records the exact intermediate value at the target cell or pixel (`{ cu: 0.041, ridge: 0.72, ... }`) without debug packing into color outputs.

### Knobs Without Source Edits (`@knob const`)

Mark tunable constants with `@knob const CU_CAP: f32 = 0.06;`:

- Override any set of knobs at compile time or on a compiled module/kernel (`mod.withKnobs({ CU_CAP: 0.04 })`, `k.knobs({ CU_CAP: 0.04 }).dispatch(...)`, `CompileResult::with_knobs`) to sweep parameters in-process without rewriting `.bk` files.
- `mod.knobs` reflects all declared knobs and their current values.

### Forward-Mode Automatic Differentiation (`grad`)

`grad(f, x, ...extra)` differentiates any function `f` in scope with respect to its first parameter `x` (`f32`, `f64`, or `vec2`..`vec4` for scalar-returning `f`), returning the exact analytical derivative or gradient vector $\nabla f(x)$. Terrain slopes, B-spline derivatives, soil gradients, and flow directions stay in sync with the height function automatically.

### Quadrature & Footprint Moments (`expect`, `moments`, `cell_expect`)

- `expect(f, mean, sigma, ...extra)` evaluates $\mathbb{E}[f(X)]$ for $X \sim \mathcal{N}(\text{mean}, \sigma^2)$ via 3-point Gauss-Hermite quadrature (scalar or vector returns).
- `moments(f, mean, sigma, ...extra)` returns `vec2(E[f(X)], Var[f(X)])` from the same 3 quadrature points.
- `cell_expect(f, center, du, dv, ...extra)` integrates `f(center + s*du + t*dv, ...)` over $[-0.5, 0.5]^2$ via $2 \times 2$ Gauss-Legendre quadrature for coarse LOD cell averages.

### Direct Function Harnesses (`mod.fn(name)`)

Call any `pub fn` directly from JavaScript without writing a `@kernel` wrapper by hand:

- `f.eval(...args)`: evaluates one point on the CPU.
- `f.run(count, ...args)`: runs `count` invocations on the CPU where each argument is either a broadcast scalar/vector or a per-invocation `TypedArray`.
- `f.dispatch(count, ...args)`: runs `count` invocations on the GPU with `KernelBuffer`s for per-invocation arguments.

### Arguments by Name, and Integers Kept Whole

- Wherever a kernel takes arguments from JavaScript (`eval`, `run`, `dispatch`, `bind`, `probe`, `check`, `probeIf`, `compareCpuGpu`, and a `mod.fn` harness), one plain object of them by parameter name may stand for all of them, in any order: `k.dispatch([n], { src, dst, gain: 2, bias: 1 })`, `k.compareCpuGpu([n], { src, dst, gain: 2 }, { absTol: 1e-6 })`. Options still follow the arguments.
- `bind({ radius, seed })` pins the parameters it names; the rest are left for each call, in the kernel's order (as `undefined` holes in a positional `bind`).
- A name the kernel does not take, a parameter left out (except in `bind`), or the grid's own parameter named is a `TypeError` that lists what the kernel takes. The object is names when every key is a parameter's name; when its keys are instead the fields of the kernel's first parameter, a struct, it is that struct, positionally (`k.bind({ gain, bias })` pins `p: Params`); `{ p: {...} }` names the parameter itself. Host handles (buffers, graph scalars, tensor views) are always arguments, never names.
- An integer parameter (`i32`, `u32`, `i64`, `u64`, and integer vector components) given a fraction, NaN or infinity throws (`'n' is i32 and takes an integer, got 1.7`) instead of truncating.
- A struct parameter is passed by value from a plain object of its fields (vectors as arrays) on the CPU and the GPU, so a block of per-dispatch settings can be one typed struct rather than a float buffer indexed by constants.

### Modules & Re-Exports (`pub import` / `pub use`)

- `import` and `use` are synonyms (`import a::b::*;`, `use a::b::{x, y};`, `from a::b import x, y;`).
- Prefixing with `pub` (`pub import sub::*;`, `pub use sub::{foo, BAR};`, `pub from sub import foo;`) re-exports functions, structs, constants, and descriptor bindings through the module so facades can split internals across files without breaking callers.
- `bro.kernel.resolve(fn)` and `bro.kernel.registerModule(name, source)` (and `Compiler::set_module_resolver` in C++) resolve imported modules on demand by name (`"world::fields"`), removing the need to pass `{ modules }` maps manually.

### Shared Declarations & Reflection

- **`mod.consts` (`CompileResult::constants`):** reflects every `pub const` (and re-exported `pub const`) as a JS number, boolean, or array.
- **`mod.enums` (`CompileResult::enums`) & nominal types:** supports `pub enum Name : i32|u32 { ... }`, `pub newtype Name = T;`, and compile-time `sizeof<T>()` / `offsetof<S, field>()`.
- **`bro.kernel.registerConstants(name, decls)`:** generates and registers a `.bk` constants/enums module from JS values, `[type, value]` tuples, or `{ __enum: 'i32'|'u32', ...variants }` objects.
- **`mod.structLayout(name)`:** returns `{ name, byteSize, std140Size, std140Align, std430Size, std430Align, fields: [{ name, type, byteOffset, std140Offset, std430Offset }] }` so host code and kernels share one source of truth for buffer layouts.

### Runtime Diagnostics & CPU/GPU Parity

- **`check("label", cond)`:** returns `cond` as a `bool` and records the first failing `(x, y, z)` coordinate when compiled with `enable_checks` / `{ enableChecks: true }` or inspected via `kernel.check(...)` / `CompiledKernel::check_cpu` / `check_gpu`. Enabling `trap_non_finite` / `trapNonFinite` also traps NaN/Inf store and return writes.
- **`probe_if("label", cond, expr)`:** captures up to `maxSamples` conditional samples with coordinates via `kernel.probeIf(...)` / `probe_if_cpu` / `probe_if_gpu`.
- **`compare_cpu_gpu`:** `kernel.compareCpuGpu(grid, ...args, { relTol, absTol, ulpTol })` reports `worst_coord` (`worstCoord`), `cpu_val` (`cpuVal`), and `gpu_val` (`gpuVal`).

## Core Execution Model

- **Generics:** write a noise function or filter once over its dimension and scalar type.
- **GPU is `f32`; `f64` is CPU-only:** a GPU kernel reaching `f64` is a compile error at the `f64` site. Precision far from the origin uses anchors (compute an anchor in `f64` on CPU, pass `f32` offsets to GPU). Kernels marked `@cpu` have no GPU build and use `f64` freely (e.g. planetary height queries for physics and camera).
- **Grids, stencils & bounded stores:** kernels run per point of `grid<1..3>`; neighbor reads use `stencil<T, D>` visible to the compiler; `read_store` / `write_store` / `rw_store` carry element bounds on both CPU and GPU (out-of-bounds reads return zero; out-of-bounds writes are ignored). `g.linear_index()` and `g.total_cells()` are 64-bit.
- **Bounded buffers & arrays:** an element of a `buffer<T>` / `read_buffer<T>` outside it reads zero, is not written, and its atomics return zero. A dynamic index into a local or `shared` array, a vector, or an array inside a store's or buffer's element is clamped to the elements there are. Both hold on the CPU and the GPU; `CompileOptions::unchecked_indices` (C++ only, for an embedder's own source) leaves the GPU's checks of these out, never the stores'.
- **Atomics:** `atomic_add` / `atomic_min` / `atomic_max` / `atomic_exchange` / `atomic_or` / `atomic_and` / `atomic_xor` / `atomic_cas` (or `add`, `min`, ...) on `rw_store`, `buffer<T>` and `shared` places of `i32` / `u32` return the old value; `rw_store` and `buffer<T>` take them on `i64` / `u64` too (a `u64` `atomic_max` of a depth above an id keeps the nearest). `f32` takes `atomic_add`, `atomic_min` and `atomic_max` (a compare-and-swap loop where the GPU has no instruction). `f32` min / max ignore a `NaN` operand as `fmin` / `fmax` do, leaving the stored value unchanged; a stored `NaN` is replaced by any other operand; `-0.0` and `+0.0` compare equal, so the stored zero keeps its sign. In a fragment stage a helper invocation (a quad's padding, or one `discard_fragment()` demoted), whose atomics touch no memory, leaves the loop at once. An `i32` / `u32` `atomic_min` / `atomic_max` given an `f32`'s bits (`bitcast<i32>(x)`) gets a note pointing at the `f32` form.
- **Literals:** an unsuffixed integer literal (optionally negated) where a concrete `f32` / `f64` is expected becomes a float literal: a typed `let` / `var`, an assignment or store element, a non-generic float parameter, a float `return`, the other operand of a float binary operation, or a float vector (splatted): `let x: f32 = 1;`, `v * 2`. A literal passed to a generic `T` parameter keeps the type inference gives it, and a non-literal integer needs `as f32`.
- **`select(cond, a, b)`:** the condition comes first (WGSL's `select(f, t, cond)` is the other way round): `let y = select(x > 0.0, x, 0.0);`.
- **Module paths:** a segment may be a keyword: `import sw::shared::*;`, `shared::boost(x)`.
- **Vertex & fragment stages (`@vertex`, `@fragment`):** stage inputs at `@location(n)` (`@flat` supported); outputs via `set_vertex_output`, `set_frag_output`, `set_frag_color`, `set_vertex_position`, `set_frag_depth`, `set_frag_depth_less` (preserves early depth tests by never writing a depth greater than rasterized); builtins `vertex_index()`, `instance_index()`, `frag_coord()`, `front_facing()`, `discard_fragment()`.
- **Descriptor resources (`@binding(set, binding)`):** combined samplers (`sampler2d<T>`, `sampler_cube<T>`, shadow samplers), separate `texture*` and `sampler`, storage images (`image2d<T>`, `@format(...)`), `uniform<T>` (`std140`), and `buffer<T>` / `read_buffer<T>` (`std430`; a struct or 32-bit scalars or vectors, or `i64` / `u64`). Module-scope `@binding(set, binding) pub var camera: uniform<Camera>;` declarations bind automatically for any stage that references them.
- **Fast math & CPU vectorization:** GPU builds use `GLSL.std.450` fast math; CPU builds use FMA and Cephes polynomials (`src/lowering_math.cpp`), vectorizing grid loops 8-wide (or 4-wide for 64-bit) on AVX2 hosts (`src/lowering_ops.cpp`).

## Standalone CLI Checker (`brokernel-check`)

Type-checks and compiles `.bk` files or directories. A file that passes still prints its notes and warnings (once each).

### General Flags

| Flag | Purpose |
|---|---|
| `-I <dir>` | Add module search path (repeatable) |
| `--resolve <prefix>=<dir>` | Map `<prefix>::name` to `<dir>/<name>.bk` (repeatable) |
| `--verify` | Verify compute SPIR-V safety and barrier uniformity |
| `--spirv-val` | Run Khronos `spirv-val --target-env vulkan1.3` on emitted SPIR-V |
| `--sandbox` | Harden compute sandbox and verify proof receipts |
| `--no-spirv` | Lex/parse/sema check only (skip SPIR-V and CPU codegen) |
| `--enable-checks` | Compile with runtime `check()` instrumentation |
| `--json` | Output machine-readable JSON report |
| `--entry <name>` | Compile only the named entry (`CompileOptions::entry_name`; repeatable) |
| `--each-entry` | Compile every `@kernel` / `@compute` / `@vertex` / `@fragment` fn individually (or every fn in a module with none; stage-only fns are reported as notes) |
| `--no-hints` | Suppress syntax-only hints (`brokernel/hints.h`), which otherwise note entry kernels with 12+ scalar/vector params and `read_store`/`rw_store` blocks read only at 4+ constant indices |
| `--dump-mir` | Print each GPU build's Brass MIR |
| `--costs` | Print each GPU build's MIR instruction count by source function (`CompiledKernel::function_costs`): `self` for its own body and `total` including inlined callees (loop bodies count once, measuring code size rather than runtime) |
| `--profile` | Compile fragment stages with `CompileOptions::profile`: times each inlined call via the subgroup clock into private memory and accumulates one lane per subgroup into set 4 binding 23 (`CompiledKernel::profile_functions`; read by `bro`'s `scene.profileShaders`) |

### Static Value Proving (`--prove`)

Runs `CompiledKernel::prove` (Brass's MIR value prover over the GPU build) on every compute, vertex, and fragment GPU build. A counterexample fails the file.

- **Checked hazards:** every float op that can produce `NaN` or `Inf` from finite operands, float division by zero, out-of-range float-to-int conversions, and integer division by zero. Each site is reported by source line and inlined call chain as proven unreachable, shown with a concretely checked counterexample input, or left unknown, followed by value ranges of what the kernel returns or stores.
- **Stage & workgroup domains:**
  - Fragment `dpdx` / `dpdy` and `frag_coord` are bounded inputs (`--bound dpdx=lo:hi`).
  - Stage `@location` inputs are named `in<location>.<lane>` (`--bound in0=lo:hi`).
  - With a declared `@workgroup_size`, `local_id.x` is bounded to `[0, size)`, `workgroup_id.x` to `[0, 65535]`, and `global_id.x` below 65,536 workgroups.
- **Sinks, loads & selects:**
  - Stage outputs and buffer / image / shared stores are sinks; a later read of stored data takes the `--loaded` domain.
  - A value consumed by only one arm of a select (e.g. `x > 0.0 ? log2(x) : y`) is checked under that arm's condition.
- **Bounds, loops & solver budget:**
  - `--bound name=lo:hi` bounds a parameter leaf (`origin.x`), a whole parameter, a module resource field (`params.city.w`), or a buffer field (`segs.z`).
  - `--floats lo:hi` sets bounds for unbounded float parameters; `--loaded lo:hi` sets bounds for floats loaded from buffers and textures (all default to `±1e6`).
  - `--unroll n` sets loop unroll count; `--budget ms` sets the per-function query budget (every site is tried cheaply first, then undecided sites in full while budget remains).

## Source Layout

| Path | What |
|---|---|
| `include/brokernel/brokernel.h`, `include/brokernel/brokernel_c.h`, `src/brokernel_c.cpp` | Public C++20 API (`compile_source`, `compile_file`, `Compiler`, `CompileResult`, `CompiledKernel`) and pure-C11 API wrapper |
| `include/brokernel/{ast,types,sema,lowering,module_loader,diagnostics,hints,kernel_arg}.h` | Compiler stages, hints, argument types, and `ModuleRegistry` |
| `include/brokernel/compile_cache.h`, `src/compile_cache*.cpp`, `src/compile_result_io.cpp` | On-disk compile cache & native CPU image cache over Brass's `ArtifactCache` |
| `src/lexer.cpp`, `src/parser.cpp`, `src/parser_decls.cpp` | Source to AST (`import` / `use`, `pub import`, declarations, `@knob`, `probe`) |
| `src/sema*.cpp`, `src/types.cpp` | Name resolution, re-exports, generics, type checking, forward/reverse AD (`sema_ad*.cpp`), quadrature |
| `src/lowering_*.cpp` | AST to Brass MIR: GPU SPIR-V entry points, CPU point/grid functions, CPU/GPU/fragment probes |
| `src/kernel_verify.cpp`, `src/kernel_prove.cpp`, `src/kernel_repair.cpp`, `src/kernel_report.cpp` | Multi-target verification, SMT value proving, automated repair, and JSON/text reporting |
| `src/stdlib_*.cpp` | Built-in modules: `std::math`, `std::quat`, `std::hash`, `std::ray`, `std::noise`, `std::filter`, `std::sphere`, `std::color`, `std::dsp`, `std::audio`, `std::image`, `std::sim`, `std::fuzzy` |
| `src/api/api.h`, `src/api/api*.cpp` | Bronze JS bindings (`bro.kernel`): `compile`, `compileAsync` (`api_async.cpp`), `resolve`, `registerModule`, `KernelModule`, `Kernel`, `KernelBuffer` |
| `tools/brokernel_check.cpp` | Standalone `brokernel-check` CLI checker (`--verify`, `--spirv-val`, `--sandbox`, `--costs`, `--profile`, `--prove`) |
| `tests/` | Unit & parity tests (lexer/parser, sema, modules/generics, SPIR-V stages, CPU/GPU parity, math, `std::noise` vs. `noise_reference.bin`, `test_wishlist.cpp`) |
| `bench/bench_hillclimb*.cpp` | Parity and speed harness for `std::noise`, 2D stencils, and planetary `f64` height fields against FastNoise2 and `glslc` |
