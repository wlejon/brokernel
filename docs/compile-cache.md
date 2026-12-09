# On-Disk Compile Cache

`Compiler::compile_source` — and everything built on it (`compile_file`, `with_knobs`, `with_sources`, probed variants, and `bro.kernel.compile`) — can load compiled results and native CPU images from disk via `include/brokernel/compile_cache.h`.

## Enabling & Disabling

- Off by default. Enable process-wide with `brokernel::set_compile_cache({dir, max_bytes})`.
- Disable for a single compiler instance with `Compiler::set_use_compile_cache(false)`.
- `CompileResult::cache_status` (`Off` / `Hit` / `Miss`) and `cache_note` (reason for a miss) report per-compile status; `compile_cache_stats()` tracks aggregate hit/miss and CPU image counters.

## Cache Keys & Module Dependency Tracking

Only successful compiles are cached. Each key hashes:

- **Brass codegen:** `brass::cache::KeyBuilder::add_brass_codegen` (a hash of Brass's sources, its cache format, target, and host AVX/AVX2/FMA features).
- **brokernel build:** version and a hash of brokernel's compiler sources taken at build time (`cmake/brokernel_source_fingerprint.cmake`; or `CompileCacheConfig::build_stamp`), plus the entry blob format version.

Each build lists the keys it stores in `<dir>/builds/<hash of the build>.keys`; when a cache is set, every build but the two that set it most recently has its entries and its list deleted (a checkout and an installed app taking turns keep both). What a compiler change leaves behind goes then, not only when the size limit's trim reaches it.

Neither key names the binary the compilers are linked into, so relinking an application (or rebuilding it with no compiler source changed) keeps every entry, native CPU images included (stored with `NativeOptions::key_by_codegen`).
- **Inputs & options:** source text, file name, and every `CompileOptions` field (knob overrides are order-independent).
- **Read modules:** every module the compile actually read (import as requested, resolved location, and source hash), whether registered by name, resolved via callback, or found on a search path.

On lookup, brokernel re-resolves each previously read module without parsing:

- One source compiled against different modules of the same names (e.g. a scene stage with different hooks) keeps a separate entry for each.
- A module registered for other sources that this compile never read is not part of its key.
- The last 8 module-dependency lists for a source are stored beside its entries to handle sources whose imported modules import different dependencies.

## Cache Hits

A hit restores every `CompileResult` and `CompiledKernel` field (SPIR-V, reflection, types, constants, probes, costs, hashes, diagnostics) while attaching the caller's source, options, modules, search paths, and resolver. Probed variants are compiled lazily when first requested.

## Cached Native CPU Images

- A kernel's CPU build — triggered on its first CPU run whether the compile hit or missed — is compiled into a shared library image via `brass::cache::NativeModuleCache` (keyed by the entry, module records, kernel, and CPU options) and loaded.
- Subsequent runs in the same or another process load the native image directly without recompiling.
- Only if no CPU image is cached yet does a cache-hit kernel recompile the source once for that kernel (including `@cpu` kernels) and store the image.
- A build that cannot be emitted as a standalone image (e.g. calling an undefined external function, which no kernel does today) falls back to in-memory `KernelJit`.
- One `KernelJit` compile produces both the point and grid functions of a kernel (they share a module).
- `compile_cache_stats()` counts `cpu_loads`, `cpu_stores`, and `cpu_in_memory`.
- Through the JS API with a host wait pump, a `@cpu` kernel's CPU build starts on a background thread as soon as compile finishes; the first `eval` / `run` waits pumped, and `module.cpuReady()` returns a Promise that settles once all CPU builds finish while frames keep running.

## On-Disk Store, Integrity & Eviction

- Backed by Brass's artifact cache (`brass::cache::ArtifactCache`; see Brass's `docs/artifact_cache.md`): one `<key>.bac` file per entry storing `modules` and `result` blobs, or a CPU image alongside its metadata.
- Entries are written to a temporary file and atomically renamed, so threads and processes safely share one directory.
- Header checksums and full key digests turn any truncated, damaged, colliding, or foreign entry into a clean miss.
- Native CPU images are loaded from private copies under `load/`.
- Hits update usage timestamps. When a store pushes the directory past `max_bytes` (counted in 4 KiB units, images included), a background thread evicts least-recently-used entries down to 7/8 of `max_bytes`; `flush_compile_cache()` waits for trimming to finish.
- Legacy cache files (`*.bkc`) from older brokernel versions are never read and are deleted when a cache is configured on their directory. Deleting the cache directory is always safe.
