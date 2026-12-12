#pragma once

// brokernel's bronze JavaScript binding: `bro.kernel`.
//
//   const mod = bro.kernel.compile(source, { file, modules });
//   const k = mod.kernel('k_height');
//   k.eval(x, y, z, seed)              // a point kernel at one position, on the CPU
//   k.run([w, h], src, out, 0.5)       // a grid kernel over the grid, on the CPU
//
// A store argument is a typed array of the store's element type (any typed
// array for a vector or struct element, read as raw bytes); every access to
// it stays inside it (the language's bounded stores, README.md). Compiling
// reads nothing from disk: imports resolve against the standard library and
// the `modules` given as source.
//
// The GPU half runs on the host's device (GpuDevice, setGpuDevice):
//
//   const buf = bro.kernel.createBuffer(new Float32Array(field));  // GPU memory
//   k.dispatch([w, h], buf, out, 0.5)  // a grid kernel over the grid, on the GPU
//   out.read(new Float32Array(w * h))  // after every dispatch so far
//
// A store argument of dispatch() is a KernelBuffer, bounded like a typed
// array is on the CPU. kernelOf() / bufferOf() hand the host the compiled
// kernel and the buffer behind a Kernel or KernelBuffer object.
//
// Compiling off the page thread:
//
//   const mod = await bro.kernel.compileAsync(source, { file, modules });
//
// compileAsync takes compile()'s arguments and returns a Promise of the same
// KernelModule, rejected with the same Error (its `.diagnostics`) where
// compile() would throw. On a thread with a wait pump (setThreadWaitPump) it
// starts the compile on a worker at once, so an app can start all its
// compiles together; the promises settle at the host's settleAsyncCompiles().
// On a thread with no pump it compiles at once and returns a settled promise.
// With a pump, compile() and the other compiles the API makes (withKnobs,
// knobs(), fn(), reload()) also run on a worker while the thread waits,
// pumping. Either way bro.kernel.resolve's function runs on this thread
// alone: a worker asks it for a module the registered, resolved and host
// modules do not hold.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>

#include "embed/embed.h"

namespace brokernel {
class CompiledKernel;
struct CompileResult;
struct ConstValue;
struct GpuLaunch;
}

namespace brokernel::api {

/// A buffer in the host's GPU memory: a KernelBuffer's storage.
/// Bytes copied out of a GpuBuffer without waiting for them: ready() turns
/// true once the GPU has made the copy, then data() holds bytes() bytes.
class GpuReadback {
public:
    virtual ~GpuReadback() = default;
    virtual bool ready() const = 0;
    virtual const void* data() const = 0;
    virtual size_t bytes() const = 0;
};

/// Where a KernelBuffer's bytes live.
enum class BufferResidency : uint8_t {
    Gpu = 0,     // GPU-only device buffer (default when GPU is available)
    Host = 1,    // Host-resident buffer (usable by kernel.run() without a GPU)
    Shared = 2,  // Dual-resident host + GPU buffer with lazy coherence
};

class GpuBuffer {
public:
    virtual ~GpuBuffer() = default;
    /// Its device address: a store argument of a dispatch.
    virtual uint64_t address() const = 0;
    /// Its bytes (a KernelBuffer's byteLength).
    virtual size_t bytes() const = 0;
    /// The bytes behind address(), at least bytes() (KernelArg::device).
    virtual size_t capacity() const = 0;
    /// Where this buffer's bytes reside.
    virtual BufferResidency residency() const { return BufferResidency::Gpu; }
    /// Host pointer for CPU kernel.run() on Host/Shared buffers.
    virtual void* hostDataForCpu() { return nullptr; }
    /// Ensure host memory reflects latest GPU writes before CPU execution.
    virtual bool prepareForCpu(std::string* err) {
        if (err) *err = "this KernelBuffer is GPU-resident (pass a TypedArray or create with { residency: 'shared' | 'host' })";
        return false;
    }
    /// Record that CPU execution modified host memory.
    virtual void markHostWritten() {}
    /// Ensure GPU memory reflects latest host writes before GPU dispatch.
    virtual bool prepareForGpu(std::string* err) {
        if (address() == 0) {
            if (err) *err = "this KernelBuffer is host-only (create with { residency: 'shared' | 'gpu' })";
            return false;
        }
        return true;
    }
    /// Record that GPU dispatch modified device memory.
    virtual void markGpuWritten() {}
    /// A 'shared' buffer's device buffer (null for every other kind): what a
    /// compiled KernelGraph's writes to it go to, in order with its dispatches.
    virtual std::shared_ptr<GpuBuffer> deviceBuffer() const { return nullptr; }
    /// The same bytes a write to deviceBuffer() put there, into a 'shared'
    /// buffer's host copy, leaving it clean (no upload owed). A host copy the
    /// GPU has written since it was read is left: it is read again whole.
    virtual void writeHostCopy(size_t offset, const void* data, size_t n) {}
    /// Copy `n` bytes of `data` (now) to byte `offset`, after every dispatch
    /// so far.
    virtual bool write(size_t offset, const void* data, size_t n, std::string* err) = 0;
    /// Copy `n` bytes at byte `offset` into `out`, after every dispatch so
    /// far (blocks until they are done).
    virtual bool read(size_t offset, void* out, size_t n, std::string* err) = 0;
    /// Copy `n` bytes at byte `offset` after every dispatch so far, without
    /// blocking: the returned readback turns ready when the GPU is done. A
    /// device without one returns null with `err` set.
    virtual std::shared_ptr<GpuReadback> readLater(size_t offset, size_t n, std::string* err) {
        (void)offset;
        (void)n;
        if (err) *err = "this device has no asynchronous reads";
        return nullptr;
    }
    /// Release the buffer's GPU memory once in-flight work finishes.
    virtual void destroy() {}
    /// True once destroy() has been called and the backing memory released.
    virtual bool isDestroyed() const { return false; }
};

/// Driver-level executable statistics for a compiled pipeline stage.
struct ExecutableStatEntry {
    std::string name;
    double value = 0.0;
};
struct ExecutableStats {
    std::string name;
    std::string description;
    uint32_t subgroupSize = 0;
    std::vector<ExecutableStatEntry> statistics;
};

/// A compiled kernel as the host's pipeline (GpuDevice::createProgram).
class GpuProgram {
public:
    virtual ~GpuProgram() = default;
    virtual std::vector<ExecutableStats> executableStats() { return {}; }
};

/// One step recorded into a bro.kernel.record() GPU command graph.
struct GpuGraphStep {
    enum class Kind : uint8_t { Dispatch, DispatchCounted, Write };
    Kind kind = Kind::Dispatch;
    std::shared_ptr<GpuProgram> program;
    std::shared_ptr<const CompiledKernel> kernel;
    std::shared_ptr<GpuLaunch> launch;
    std::shared_ptr<GpuBuffer> targetBuffer;
    size_t byteOffset = 0;
    std::vector<uint8_t> writeBytes;
    /// A dispatch's buffers (its stores and counts) and those it writes: the
    /// step-by-step replay prepares and marks them per step, as an eager
    /// dispatch does, so a Write between dispatches reaches the device first.
    std::vector<std::shared_ptr<GpuBuffer>> buffers;
    std::vector<std::shared_ptr<GpuBuffer>> writeBuffers;
};

/// Optional device-compiled GPU graph (pre-packed push constants and barriers).
class GpuCompiledGraph {
public:
    virtual ~GpuCompiledGraph() = default;
    /// Step `stepIndex`'s launch arguments changed (a KernelGraph scalar was
    /// set in its shared GpuLaunch): what the device packed from them is
    /// packed again before the next execute.
    virtual void invalidateStep(uint32_t stepIndex) = 0;
    virtual bool execute(bool flushBatch, std::string* err) = 0;
};

/// The host's GPU device: what bro.kernel's GPU half runs on. Its work runs
/// in the order it is asked for.
class GpuDevice {
public:
    virtual ~GpuDevice() = default;
    /// The device can run work now (`bro.kernel.gpu`; asked at every read,
    /// since a host's device may come up after its realms are installed).
    virtual bool available() const = 0;
    /// A buffer of `bytes` bytes, reading zero.
    virtual std::shared_ptr<GpuBuffer> createBuffer(size_t bytes, std::string* err) = 0;
    /// Reclaim GPU memory from destroyed buffers whose work has finished.
    virtual void reclaim() {}
    /// `kernel`'s SPIR-V as a pipeline; null (and `err`) when the device
    /// cannot run it. A host may build it on a thread of its own, its first
    /// dispatch waiting for it (and failing with the build's error); the API
    /// makes a grid kernel's program with its handle (KernelModule.kernel).
    virtual std::shared_ptr<GpuProgram> createProgram(const CompiledKernel& kernel, std::string* err) = 0;
    /// One dispatch of `program` (made from `kernel`).
    virtual bool dispatch(GpuProgram& program, const CompiledKernel& kernel, const GpuLaunch& launch,
                          std::string* err) = 0;
    /// The same dispatch with its thread-group counts read on the GPU when
    /// it runs: three u32 at `offset` bytes into `counts`, which earlier
    /// work may have written (`launch.groups` is their upper bound, the
    /// grid the kernel is told it has). A device without it fails.
    virtual bool dispatchCounted(GpuProgram& program, const CompiledKernel& kernel, const GpuLaunch& launch,
                                 GpuBuffer& counts, size_t offset, std::string* err) {
        (void)program; (void)kernel; (void)launch; (void)counts; (void)offset;
        if (err) *err = "this GPU device has no counted dispatch";
        return false;
    }
    /// Begin/end a batch of GPU compute dispatches recorded on a single command buffer.
    virtual void beginBatch() {}
    virtual bool endBatch(std::string* err = nullptr) {
        (void)err;
        return true;
    }
    /// Acquire/release transient GPU scratch buffers pooled by size bucket.
    virtual std::shared_ptr<GpuBuffer> acquireScratchBuffer(size_t bytes, std::string* err = nullptr) {
        return createBuffer(bytes, err);
    }
    virtual void releaseScratchBuffer(std::shared_ptr<GpuBuffer> buf) { (void)buf; }
    /// Optional compiled GPU graph replay (null => default step-by-step replay).
    virtual std::shared_ptr<GpuCompiledGraph> compileGraph(std::span<const GpuGraphStep> steps,
                                                           std::string* err = nullptr) {
        (void)steps; (void)err;
        return nullptr;
    }
};

/// The device the current thread's realms dispatch on (null: none). Set it
/// before installKernel: a realm installed without one has
/// `bro.kernel.gpu === false` and no createBuffer(); with one,
/// `bro.kernel.gpu` is its available().
void setGpuDevice(std::shared_ptr<GpuDevice> device);

/// The current thread's device (null: none), for another library making
/// KernelBuffers on it (bufferValue).
std::shared_ptr<GpuDevice> gpuDevice();

/// Mounts `bro.kernel` into the current bronze realm.
void installKernel();

/// The compiled kernel a `Kernel` object holds, kept alive with the module
/// it came from; nullptr for any other value.
std::shared_ptr<const CompiledKernel> kernelOf(bronze::Value v);

/// The GPU buffer a `KernelBuffer` object holds; nullptr for any other value.
std::shared_ptr<GpuBuffer> bufferOf(bronze::Value v);

/// A `KernelBuffer` object over a buffer the host made (a view into memory
/// it owns, say), in the current realm; undefined for null.
bronze::Value bufferValue(std::shared_ptr<GpuBuffer> buffer);

/// Returns the underlying CompileResult of a `KernelModule` JS value (or nullptr).
std::shared_ptr<const CompileResult> moduleResultOf(bronze::Value moduleVal);

/// Registers a host-synthesized derived CompileResult (e.g. VJP or grid-sum) with a
/// `KernelModule` so future `setKnobs` calls propagate to it automatically.
bool registerModuleDerivedResult(bronze::Value moduleVal,
                                 const std::shared_ptr<const CompileResult>& derived);

/// Applies runtime `@knob` float overrides onto a `KernelModule` and all its derived kernels.
bool setModuleFloatKnobs(bronze::Value moduleVal,
                         std::span<const std::pair<std::string, float>> overrides,
                         std::string* err = nullptr);

/// Reads the current float value of a runtime `@knob` on a `KernelModule`.
bool getModuleFloatKnob(bronze::Value moduleVal, std::string_view knobName, float& outVal);

/// Multi-component `f32` or `vec{2,3,4}<f32>` runtime `@knob` override.
struct FloatKnobOverride {
    std::string name;
    uint32_t dim = 1;
    float vals[4] = {0.0f, 0.0f, 0.0f, 0.0f};
};

/// Applies scalar or vector (`f32`/`vec{2,3,4}<f32>`) runtime `@knob` overrides onto a
/// `KernelModule` and all its derived kernels.
bool setModuleKnobFloats(bronze::Value moduleVal,
                         std::span<const FloatKnobOverride> overrides,
                         std::string* err = nullptr);

/// Reads a scalar or vector (`f32`/`vec{2,3,4}<f32>`) runtime `@knob` from a `KernelModule`.
bool getModuleKnobFloats(bronze::Value moduleVal,
                         std::string_view knobName,
                         float outVals[4],
                         uint32_t& outDim);

/// True when `v` is a `KernelGraph` created by `bro.kernel.record(...)`.
bool isKernelGraph(bronze::Value v);

/// Replays a `KernelGraph` (optionally patching scalar parameters from `params`).
/// When `flushBatch` is false, dispatches into an already-open host stream (e.g.
/// `bro.kernel.background`).
bool runKernelGraph(bronze::Value graph,
                    std::optional<bronze::Value> params,
                    bool flushBatch,
                    std::string* err);

/// Thread-safe, zero-JS-VM native evaluator for a @cpu point kernel or
/// `kernel.bind(...)` / `fn.bind(...)` closure taking 2 `(x, z)` or 3 `(x, y, z)`
/// unbound scalar coordinates and returning a scalar number.
class CpuPointSampler {
public:
    virtual ~CpuPointSampler() = default;
    /// Number of unbound coordinate slots (2 or 3).
    virtual uint32_t arity() const noexcept = 0;
    /// SIMD lane width used by evalBatch2/evalBatch3 (8 or 4 on AVX2/NEON, 1 if scalar).
    virtual uint32_t simdLanes() const noexcept { return 1; }
    /// Whether bro.kernel.reload() replaced the module this sampler's kernel
    /// came from, or setKnobs() changed the runtime @knobs it copied, since
    /// it was made: its owner makes it again (pointSamplerOf on the same
    /// kernel and arguments) to run the new code or values. Asked on the
    /// thread that reloads and sets knobs (the realm's page thread).
    virtual bool stale() const noexcept { return false; }
    virtual double eval2(double x, double z) const noexcept = 0;
    virtual double eval3(double x, double y, double z) const noexcept = 0;
    virtual void evalBatch2(const double* xz, size_t count, double* out) const noexcept = 0;
    virtual void evalBatch3(const double* xyz, size_t count, double* out) const noexcept = 0;
};

/// Builds a thread-safe C++ CpuPointSampler from a `Kernel`, `KernelFn`, or
/// bound function returned by `.bind(...)`. Its bound stores (TypedArrays,
/// KernelBuffers of any residency) and the kernel's runtime `@knob`s are
/// copied as they are now, so nothing done to them after races with the
/// threads evaluating it; a new sampler takes their changes. Returns nullptr
/// (with `*err` set) if invalid.
std::shared_ptr<CpuPointSampler> pointSamplerOf(bronze::Value kernelOrBound,
                                                std::span<const bronze::Value> boundArgs = {},
                                                std::string* err = nullptr);

/// Resolves a module by name using the current thread/realm's registered
/// modules (`bro.kernel.registerModule`) or JS resolver (`bro.kernel.resolve`).
std::optional<std::string> resolveRegisteredModule(std::string_view name);

/// Registers a built-in host module (e.g. "tiles") that persists across clearModules().
void registerHostModule(std::string_view name, std::string_view source);

/// What the current thread runs while it waits for a compile worker: called
/// every `intervalMs` (and when the worker asks it for a module) until the
/// worker is done. The host's pump lets the OS process its window's messages;
/// it must not run script. With one set, this thread's compiles run on
/// workers (see the header comment); null removes it.
using WaitPump = void (*)();
void setThreadWaitPump(WaitPump pump, int intervalMs);

/// On the thread that called compileAsync, once a frame: answers its
/// in-flight compiles' module requests and settles the finished ones'
/// promises, each in the realm that called compileAsync. With `waitAll` it
/// waits (pumping) until every compile of this thread has finished and is
/// settled, so a promise settles at the first call after compileAsync
/// (deterministic for headless runs). The promises' reactions run at the
/// host's next microtask checkpoint.
void settleAsyncCompiles(bool waitAll);

/// Drops this thread's pending compileAsync jobs (their promises never
/// settle) and joins their workers. A realm destroyed with jobs pending drops
/// its own the same way; their workers are joined here or by a later
/// settleAsyncCompiles.
void shutdownKernelAsync();

/// What is being built now, on any thread, for a host's loading screens and
/// work status: kernel modules compiling (compile's and compileAsync's
/// workers), and kernels' CPU builds running off the page thread (a module's
/// @cpu kernels made after it compiles, cpuReady's).
int compilesInFlight();
int cpuBuildsInFlight();

} // namespace brokernel::api
