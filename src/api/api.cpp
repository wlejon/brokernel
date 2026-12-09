#include "api_internal.h"

#include <condition_variable>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace brokernel::api {

ev::HostClass g_moduleClass;
ev::HostClass g_kernelClass;
ev::HostClass g_bufferClass;
ev::HostClass g_fnClass;

namespace {

ev::HostClass g_readbackClass;

struct ReadbackHandle {
    std::shared_ptr<GpuReadback> readback;
};

// The device this thread's realms dispatch on (setGpuDevice).
thread_local std::shared_ptr<GpuDevice> t_device;
// GPU buffer bytes allocated since the last collection, less bytes explicitly
// released by KernelBuffer.destroy().
thread_local size_t t_uncollectedBufferBytes = 0;
constexpr size_t kGcPressureBytes = 64ull * 1024 * 1024;

void collectAndReclaim() {
    t_uncollectedBufferBytes = 0;
    ev::collectGarbage();
    if (t_device) t_device->reclaim();
}

thread_local std::vector<std::weak_ptr<ModuleCell>> t_moduleCells;

const CompiledKernel* unwrapKernel(Value self) {
    KernelHandle* h = kernelHandle(self);
    return h ? h->kernel.get() : nullptr;
}

const char* roleName(ParamRole r) {
    switch (r) {
        case ParamRole::Scalar: return "scalar";
        case ParamRole::Vector: return "vector";
        case ParamRole::Struct: return "struct";
        case ParamRole::Array: return "array";
        case ParamRole::Grid: return "grid";
        case ParamRole::Store: return "store";
        case ParamRole::Stencil: return "stencil";
        case ParamRole::Image: return "image";
        case ParamRole::Sampler: return "sampler";
        case ParamRole::StageInput: return "stage_input";
        case ParamRole::Uniform: return "uniform";
        case ParamRole::Buffer: return "buffer";
        default: return "other";
    }
}

const char* accessName(AccessMode m) {
    switch (m) {
        case AccessMode::Read: return "read";
        case AccessMode::Write: return "write";
        default: return "read_write";
    }
}

// kernel.eval(...args): a point kernel at one point, on the CPU.
Value js_eval(Value self, std::span<const Value> args) {
    KernelHandle* h = kernelHandle(self);
    if (!h) return ev::throwTypeError("Kernel.eval: invalid receiver");
    return evalResolvedKernel(*h, args, "Kernel.eval");
}

// kernel.run(grid, ...args): a grid kernel over its grid, on the CPU. Its
// stores are written in place; a kernel that returns a value returns one per
// cell, in a typed array.
Value js_run(Value self, std::span<const Value> args) {
    KernelHandle* h = kernelHandle(self);
    if (!h) return ev::throwTypeError("Kernel.run: invalid receiver");
    return runResolvedKernel(*h, args);
}

// kernel.dispatch(grid, ...args): a grid kernel over its grid, on the GPU,
// after every dispatch so far. Its stores are KernelBuffers; a kernel that
// returns a value returns a new KernelBuffer of one value per cell.
// (`counts`: the buffer a counted dispatch reads its thread-group counts
// from, at `offset`; null for a dispatch over the whole grid.)
Value dispatchKernel(Value self, std::span<const Value> args, std::shared_ptr<GpuBuffer> counts, size_t offset, const std::string& what) {
    KernelHandle* h = kernelHandle(self);
    if (!h) return ev::throwTypeError(what + ": invalid receiver");
    const CompiledKernel& k = *h->kernel;
    if (!t_device || !t_device->available()) {
        return ev::throwError(what + ": this realm has no GPU device (bro.kernel.gpu is false)");
    }
    if (k.grid_dim == 0) return ev::throwTypeError(what + ": '" + k.name + "' is a point kernel; use eval()");
    if (args.empty()) return ev::throwTypeError(what + ": the grid is missing");
    const GridShape shape = shapeArg(args[0], k, what);
    ArgPack pack(k, args.subspan(1), what, /*gpu=*/true);

    std::string err;
    if (!h->program) {
        h->program = t_device->createProgram(k, &err);
        if (!h->program) return ev::throwError(what + ": " + err);
    }
    if (isRecordingGraph()) {
        if (k.has_return_value()) {
            return ev::throwTypeError(what + ": value-returning kernels cannot be recorded in bro.kernel.record; write into a store parameter");
        }
        auto launch = std::make_shared<GpuLaunch>();
        if (!k.gpu_launch(shape, pack.gpuArgs(), 0, *launch, &err)) {
            return ev::throwError(what + ": " + err);
        }
        recordGraphDispatch(self, *h, std::move(launch), std::move(counts), offset,
                            pack.buffers(), pack.writeBuffers(), pack.graphScalars());
        return ev::undefined();
    }
    std::shared_ptr<GpuBuffer> returns;
    if (const size_t bytes = k.gpu_return_bytes(shape)) {
        returns = allocateBuffer(bytes, &err);
        if (!returns) return ev::throwError(what + ": " + err);
    }
    GpuLaunch launch;
    syncKernelTelemetry(*h, /*gpu=*/true);
    if (!k.gpu_launch(shape, pack.gpuArgs(), returns ? returns->address() : 0, launch, &err) ||
        !(counts ? t_device->dispatchCounted(*h->program, k, launch, *counts, offset, &err)
                 : t_device->dispatch(*h->program, k, launch, &err))) {
        return ev::throwError(what + ": " + err);
    }
    finishKernelTelemetry(*h, /*gpu=*/true);
    pack.finishGpu();
    return returns ? makeBuffer(std::move(returns)) : ev::undefined();
}

Value js_dispatch(Value self, std::span<const Value> args) {
    return dispatchKernel(self, args, nullptr, 0, "Kernel.dispatch");
}

// A byte offset argument (default 0).
size_t offsetArg(std::span<const Value> args, size_t i, const std::string& what) {
    if (args.size() <= i || ev::isUndefined(args[i])) return 0;
    const double d = ev::toDouble(args[i]);
    if (!(d >= 0.0) || d != static_cast<double>(static_cast<uint64_t>(d))) {
        ev::throwRangeError(what + ": the byte offset is a non-negative integer");
    }
    return static_cast<size_t>(d);
}

GpuBuffer* unwrapBuffer(Value self, const std::string& what) {
    auto* h = static_cast<BufferHandle*>(g_bufferClass.unwrap(self));
    if (!h) ev::throwTypeError(what + ": invalid receiver");
    if (!h->buffer) ev::throwError(what + ": the KernelBuffer has been destroyed");
    return h->buffer.get();
}

// kernel.dispatchCounted(counts, byteOffset, grid, ...args): dispatch(grid,
// ...args) with its thread-group counts read on the GPU when it runs: three
// u32 at byteOffset of the KernelBuffer `counts` (each at most the grid's own,
// grid / localSize rounded up), which an earlier dispatch may have written.
// The kernel is told it has `grid`: it bounds its own work by the count.
Value js_dispatchCounted(Value self, std::span<const Value> args) {
    const std::string what = "Kernel.dispatchCounted";
    if (args.size() < 3) return ev::throwTypeError(what + ": (counts, byteOffset, grid, ...args)");
    auto* bh = static_cast<BufferHandle*>(g_bufferClass.unwrap(args[0]));
    if (!bh || !bh->buffer) return ev::throwTypeError(what + ": counts is a KernelBuffer");
    const size_t offset = offsetArg(args, 1, what);
    if (offset % 4 != 0 || offset + 12 > bh->buffer->bytes()) {
        return ev::throwRangeError(what + ": three u32 at a multiple of 4 inside counts");
    }
    return dispatchKernel(self, args.subspan(2), bh->buffer, offset, what);
}

// buffer.write(source, byteOffset = 0): `source`'s bytes (a typed array),
// copied now, written after every dispatch so far.
Value js_bufferWrite(Value self, std::span<const Value> args) {
    auto* bh = static_cast<BufferHandle*>(g_bufferClass.unwrap(self));
    if (!bh) return ev::throwTypeError("KernelBuffer.write: invalid receiver");
    if (!bh->buffer) return ev::throwError("KernelBuffer.write: the KernelBuffer has been destroyed");
    GpuBuffer* b = bh->buffer.get();
    if (args.empty() || !ev::isTypedArray(args[0])) return ev::throwTypeError("KernelBuffer.write: the source is a typed array");
    const size_t offset = offsetArg(args, 1, "KernelBuffer.write");
    const auto info = ev::typedArrayInfo(args[0]);
    if (offset > b->bytes() || info.byteLength > b->bytes() - offset) {
        return ev::throwRangeError("KernelBuffer.write: " + std::to_string(info.byteLength) + " byte(s) at " +
                                   std::to_string(offset) + " do not fit its " + std::to_string(b->bytes()));
    }
    if (isRecordingGraph()) {
        recordGraphWrite(bh->buffer, offset, info.data, info.byteLength);
        return ev::undefined();
    }
    std::string err;
    if (!b->write(offset, info.data, info.byteLength, &err)) return ev::throwError("KernelBuffer.write: " + err);
    return ev::undefined();
}

// buffer.read(target, byteOffset = 0): fills `target` (a typed array) with
// the bytes at byteOffset, after every dispatch so far; returns it.
Value js_bufferRead(Value self, std::span<const Value> args) {
    if (isRecordingGraph()) {
        return ev::throwTypeError("KernelBuffer.read: cannot read back buffers while recording a KernelGraph");
    }
    GpuBuffer* b = unwrapBuffer(self, "KernelBuffer.read");
    if (args.empty() || !ev::isTypedArray(args[0])) return ev::throwTypeError("KernelBuffer.read: the target is a typed array");
    const size_t offset = offsetArg(args, 1, "KernelBuffer.read");
    const auto info = ev::typedArrayInfo(args[0]);
    if (offset > b->bytes() || info.byteLength > b->bytes() - offset) {
        return ev::throwRangeError("KernelBuffer.read: " + std::to_string(info.byteLength) + " byte(s) at " +
                                   std::to_string(offset) + " are outside its " + std::to_string(b->bytes()));
    }
    std::string err;
    if (!b->read(offset, info.data, info.byteLength, &err)) return ev::throwError("KernelBuffer.read: " + err);
    return args[0];
}

// buffer.readLater(byteOffset = 0, byteLength = rest): a KernelReadback of
// those bytes after every dispatch so far, made without waiting for the GPU.
Value js_bufferReadLater(Value self, std::span<const Value> args) {
    if (isRecordingGraph()) {
        return ev::throwTypeError("KernelBuffer.readLater: cannot read back buffers while recording a KernelGraph");
    }
    GpuBuffer* b = unwrapBuffer(self, "KernelBuffer.readLater");
    const size_t offset = offsetArg(args, 0, "KernelBuffer.readLater");
    if (offset > b->bytes()) {
        return ev::throwRangeError("KernelBuffer.readLater: byte " + std::to_string(offset) + " is outside its " +
                                   std::to_string(b->bytes()));
    }
    size_t n = b->bytes() - offset;
    if (args.size() > 1 && !ev::isUndefined(args[1])) n = offsetArg(args, 1, "KernelBuffer.readLater");
    if (n == 0) return ev::throwRangeError("KernelBuffer.readLater: reads at least one byte");
    if (n > b->bytes() - offset) {
        return ev::throwRangeError("KernelBuffer.readLater: " + std::to_string(n) + " byte(s) at " +
                                   std::to_string(offset) + " are outside its " + std::to_string(b->bytes()));
    }
    if (n >= kGcPressureBytes || t_uncollectedBufferBytes >= kGcPressureBytes - n) collectAndReclaim();
    std::string err;
    std::shared_ptr<GpuReadback> r = b->readLater(offset, n, &err);
    if (!r) {
        collectAndReclaim();
        err.clear();
        r = b->readLater(offset, n, &err);
    }
    if (!r) return ev::throwError("KernelBuffer.readLater: " + err);
    t_uncollectedBufferBytes += n;
    auto handle = std::make_unique<ReadbackHandle>();
    handle->readback = std::move(r);
    return g_readbackClass.createInstance(std::move(handle));
}

GpuReadback* unwrapReadback(Value self, const std::string& what) {
    auto* h = static_cast<ReadbackHandle*>(g_readbackClass.unwrap(self));
    if (!h) ev::throwTypeError(what + ": invalid receiver");
    if (!h->readback) ev::throwError(what + ": the KernelReadback has been released");
    return h->readback.get();
}

// readback.read(target): fills `target` (a typed array, at most byteLength
// bytes) once ready; returns it, or null while the GPU has not made the copy.
Value js_readbackRead(Value self, std::span<const Value> args) {
    GpuReadback* r = unwrapReadback(self, "KernelReadback.read");
    if (args.empty() || !ev::isTypedArray(args[0])) return ev::throwTypeError("KernelReadback.read: the target is a typed array");
    const auto info = ev::typedArrayInfo(args[0]);
    if (info.byteLength > r->bytes()) {
        return ev::throwRangeError("KernelReadback.read: the target's " + std::to_string(info.byteLength) +
                                   " byte(s) exceed the readback's " + std::to_string(r->bytes()));
    }
    if (!r->ready()) return ev::null();
    if (info.byteLength) std::memcpy(info.data, r->data(), info.byteLength);
    return args[0];
}

// readback.release(): drops its staging memory now rather than at collection.
Value js_readbackRelease(Value self, std::span<const Value>) {
    auto* h = static_cast<ReadbackHandle*>(g_readbackClass.unwrap(self));
    if (!h) return ev::throwTypeError("KernelReadback.release: invalid receiver");
    if (h->readback) {
        const size_t bytes = h->readback->bytes();
        t_uncollectedBufferBytes = t_uncollectedBufferBytes > bytes ? t_uncollectedBufferBytes - bytes : 0;
        h->readback.reset();
    }
    return ev::undefined();
}

void decorateReadback(ev::ObjectBuilder& b) {
    b.def("read", 1, js_readbackRead);
    b.def("release", 0, js_readbackRelease);
    b.accessor("ready", [](Value self, std::span<const Value>) -> Value {
        auto* h = static_cast<ReadbackHandle*>(g_readbackClass.unwrap(self));
        return ev::fromBool(h && h->readback && h->readback->ready());
    });
    b.accessor("byteLength", [](Value self, std::span<const Value>) -> Value {
        auto* h = static_cast<ReadbackHandle*>(g_readbackClass.unwrap(self));
        return ev::fromDouble(h && h->readback ? static_cast<double>(h->readback->bytes()) : 0.0);
    });
}

// buffer.destroy(): releases the buffer's GPU memory once in-flight work
// finishes; any later use of the buffer throws.
Value js_bufferDestroy(Value self, std::span<const Value>) {
    auto* h = static_cast<BufferHandle*>(g_bufferClass.unwrap(self));
    if (!h) return ev::throwTypeError("KernelBuffer.destroy: invalid receiver");
    if (h->buffer) {
        const size_t bytes = h->buffer->bytes();
        t_uncollectedBufferBytes = t_uncollectedBufferBytes > bytes ? t_uncollectedBufferBytes - bytes : 0;
        h->buffer->destroy();
        h->buffer.reset();
    }
    return ev::undefined();
}

void decorateBuffer(ev::ObjectBuilder& b) {
    b.def("write", 1, js_bufferWrite);
    b.def("read", 1, js_bufferRead);
    b.def("readLater", 0, js_bufferReadLater);
    decorateBufferBatch(b);
    b.def("destroy", 0, js_bufferDestroy);
    b.accessor("byteLength", [](Value self, std::span<const Value>) -> Value {
        auto* h = static_cast<BufferHandle*>(g_bufferClass.unwrap(self));
        if (!h) return ev::undefined();
        if (!h->buffer) return ev::throwError("KernelBuffer.byteLength: the KernelBuffer has been destroyed");
        return ev::fromDouble(static_cast<double>(h->buffer->bytes()));
    });
    decorateBufferExtras(b);
}

Value paramInfo(const KernelParamInfo& p) {
    ev::ObjectBuilder b;
    b.set("name", p.name);
    b.set("kind", roleName(p.role));
    b.set("type", p.type.to_string());
    if (isStore(p)) {
        b.set("access", accessName(p.access));
        b.set("dimension", p.dimension);
        b.set("cells", p.grid_cover_dim);
    }
    return b.get();
}

void decorateKernel(ev::ObjectBuilder& b) {
    b.def("eval", 0, js_eval);
    b.def("run", 1, js_run);
    b.def("dispatch", 1, js_dispatch);
    b.def("dispatchCounted", 3, js_dispatchCounted);
    b.accessor("name", [](Value self, std::span<const Value>) -> Value {
        const CompiledKernel* k = unwrapKernel(self);
        return k ? ev::fromUtf8(k->name) : ev::undefined();
    });
    // (The threads of a group along x: what a counted dispatch's counts are in.)
    b.accessor("localSize", [](Value self, std::span<const Value>) -> Value {
        const CompiledKernel* k = unwrapKernel(self);
        return k ? ev::fromDouble(k->local_size[0]) : ev::undefined();
    });
    b.accessor("gridDim", [](Value self, std::span<const Value>) -> Value {
        const CompiledKernel* k = unwrapKernel(self);
        return k ? ev::fromDouble(k->grid_dim) : ev::undefined();
    });
    b.accessor("returns", [](Value self, std::span<const Value>) -> Value {
        const CompiledKernel* k = unwrapKernel(self);
        if (!k) return ev::undefined();
        return k->has_return_value() ? ev::fromUtf8(k->return_type.to_string()) : ev::null();
    });
    b.accessor("cpuLanes", [](Value self, std::span<const Value>) -> Value {
        const CompiledKernel* k = unwrapKernel(self);
        if (!k) return ev::undefined();
        ensureCpuBuilt(*k);
        return ev::fromDouble(k->cpu_grid_lanes());
    });
    b.def("cpuReady", 0, [](Value self, std::span<const Value>) -> Value {
        const CompiledKernel* k = unwrapKernel(self);
        if (!k) return ev::throwTypeError("Kernel.cpuReady: invalid receiver");
        return cpuReadyPromise(*k);
    });
    b.accessor("params", [](Value self, std::span<const Value>) -> Value {
        const CompiledKernel* k = unwrapKernel(self);
        if (!k) return ev::undefined();
        std::vector<const KernelParamInfo*> passed;
        for (const auto& p : k->params) {
            if (isPassed(p)) passed.push_back(&p);
        }
        ev::Persistent arr(ev::makeArray(static_cast<uint32_t>(passed.size())));
        for (size_t i = 0; i < passed.size(); ++i) {
            ev::Persistent v(paramInfo(*passed[i]));
            arr.set(ev::setElement(arr.get(), static_cast<uint32_t>(i), v.get()));
        }
        return arr.get();
    });
    decorateKernelExtras(b);
}

const CompileResult* unwrapModule(Value self) {
    auto* h = static_cast<ModuleHandle*>(g_moduleClass.unwrap(self));
    return h ? h->cell->result.get() : nullptr;
}

} // namespace

Value evalResolvedKernel(KernelHandle& h, std::span<const Value> args, const char* what) {
    const CompiledKernel* k = h.kernel.get();
    if (!k) return ev::throwTypeError(std::string(what) + ": invalid receiver");
    if (!isPointEvalKernel(*k)) return ev::throwTypeError(std::string(what) + ": '" + k->name + "' is a grid kernel; use run()");
    ensureCpuBuilt(*k);
    Value fastOut;
    if (tryFastEval(h, args, fastOut)) return fastOut;
    if (!k->cpu_point_fn().is_valid()) return ev::throwTypeError(std::string(what) + ": '" + k->name + "' has no CPU build" + (k->cpu_error().empty() ? std::string() : ": " + k->cpu_error()));
    ArgPack pack(*k, args, what);
    alignas(16) uint8_t ret[256] = {};
    std::string err;
    syncKernelTelemetry(h, /*gpu=*/false);
    const bool ok = k->eval_cpu(pack.bind(args), k->return_byte_size <= sizeof ret ? ret : nullptr, &err);
    finishKernelTelemetry(h, /*gpu=*/false);
    if (!ok) return ev::throwError(std::string(what) + ": " + err);
    if (!k->has_return_value() || k->return_byte_size > sizeof ret) return ev::undefined();
    return decodeLeaves(*k, ret);
}

Value runResolvedKernel(KernelHandle& h, std::span<const Value> args) {
    const CompiledKernel* k = h.kernel.get();
    if (!k) return ev::throwTypeError("Kernel.run: invalid receiver");
    if (k->grid_dim == 0) return ev::throwTypeError("Kernel.run: '" + k->name + "' is a point kernel; use eval()");
    ensureCpuBuilt(*k);
    if (!k->cpu_grid_fn().is_valid()) return ev::throwTypeError("Kernel.run: '" + k->name + "' has no CPU build" + (k->cpu_error().empty() ? std::string() : ": " + k->cpu_error()));
    if (args.empty()) return ev::throwTypeError("Kernel.run: the first argument is the grid");
    const GridShape shape = shapeArg(args[0], *k, "Kernel.run");
    const std::span<const Value> kargs = args.subspan(1);
    ArgPack pack(*k, kargs, "Kernel.run");

    ev::Persistent out;
    if (k->has_return_value()) {
        const auto& kinds = k->return_leaf_kinds;
        bool uniform = !kinds.empty();
        for (ScalarKind sk : kinds) uniform = uniform && sk == kinds[0];
        const auto kind = uniform ? elementKindOf(kinds[0]) : std::nullopt;
        const size_t cells = shape.total_points();
        const size_t count = kind ? cells * kinds.size() : cells * k->return_byte_size;
        if (count > 0xffffffffull) return ev::throwRangeError("Kernel.run: the grid's returns do not fit a typed array");
        HeldArgs held(kargs);
        out.set(ev::createTypedArray(kind ? *kind : ev::elements::Uint8, static_cast<uint32_t>(count)));
        const std::vector<Value> current = held.current();
        std::span<const KernelArg> bound = pack.bind(current);
        std::string err;
        const auto info = ev::typedArrayInfo(out.get());
        syncKernelTelemetry(h, /*gpu=*/false);
        const bool ok = k->dispatch_cpu(shape, bound, info.data, &err);
        finishKernelTelemetry(h, /*gpu=*/false);
        if (!ok) return ev::throwError("Kernel.run: " + err);
        pack.finishCpu();
        return out.get();
    }
    std::string err;
    syncKernelTelemetry(h, /*gpu=*/false);
    const bool ok = k->dispatch_cpu(shape, pack.bind(kargs), nullptr, &err);
    finishKernelTelemetry(h, /*gpu=*/false);
    if (!ok) return ev::throwError("Kernel.run: " + err);
    pack.finishCpu();
    return ev::undefined();
}

Value makeKernelValue(std::shared_ptr<ModuleCell> cell, const std::string& name, const char* what) {
    const std::shared_ptr<const CompileResult>& result = cell->result;
    const CompiledKernel* k = result->find_kernel(name);
    if (!k) return ev::throwError(std::string(what) + ": no kernel '" + name + "'");
    if (cell->cache_generation != cell->generation) {
        cell->programs.clear();
        cell->fast_plans.clear();
        cell->cache_generation = cell->generation;
    }
    auto handle = std::make_unique<KernelHandle>();
    handle->module_result = result;
    handle->kernel = std::shared_ptr<const CompiledKernel>(result, k);
    handle->owner = cell;
    handle->generation = cell->generation;
    if (auto fpIt = cell->fast_plans.find(name); fpIt != cell->fast_plans.end()) {
        handle->fast_eval = fpIt->second;
    }
    if (k->grid_dim > 0 && !k->cpu_only && !k->uses_f64 && !k->spirv.words.empty() && t_device && t_device->available()) {
        if (auto pIt = cell->programs.find(name); pIt != cell->programs.end()) {
            handle->program = pIt->second;
        } else {
            std::string err;
            handle->program = t_device->createProgram(*k, &err);
            if (handle->program) cell->programs[name] = handle->program;
        }
    }
    return g_kernelClass.createInstance(std::move(handle));
}

namespace {

void decorateModule(ev::ObjectBuilder& b) {
    b.def("kernel", 1, [](Value self, std::span<const Value> args) -> Value {
        auto* h = static_cast<ModuleHandle*>(g_moduleClass.unwrap(self));
        if (!h) return ev::throwTypeError("KernelModule.kernel: invalid receiver");
        const std::string name = !args.empty() && ev::isString(args[0]) ? ev::toUtf8(args[0]) : "";
        return brokernel::api::makeKernelValue(h->cell, name, "KernelModule.kernel");
    });
    b.accessor("kernels", [](Value self, std::span<const Value>) -> Value {
        const CompileResult* r = unwrapModule(self);
        if (!r) return ev::undefined();
        ev::Persistent arr(ev::makeArray(static_cast<uint32_t>(r->kernels.size())));
        for (size_t i = 0; i < r->kernels.size(); ++i) {
            ev::Persistent s(ev::fromUtf8(r->kernels[i].name));
            arr.set(ev::setElement(arr.get(), static_cast<uint32_t>(i), s.get()));
        }
        return arr.get();
    });
    b.def("cpuReady", 0, [](Value self, std::span<const Value>) -> Value {
        const CompileResult* r = unwrapModule(self);
        if (!r) return ev::throwTypeError("KernelModule.cpuReady: invalid receiver");
        return cpuReadyPromise(*r);
    });
    b.def("setKnobs", 1, js_moduleSetKnobs);
    decorateModuleExtras(b);
}

} // namespace

Value js_compile(Value, std::span<const Value> args) {
    if (args.empty() || !ev::isString(args[0])) return ev::throwTypeError("bro.kernel.compile: the source is a string");
    const std::string source = ev::toUtf8(args[0]);
    std::string file = "kernel.bk";
    Compiler compiler;
    CompileOptions compile_opts;
    configureCompilerModulesAndOptions(args, compiler, file, compile_opts);
    auto result = compileOff([&] {
        CompileResult r = compiler.compile_source(source, file, compile_opts);
        prebuildCpuOnlyKernels(r);
        return r;
    });
    if (!result->ok) throwCompileError(*result);
    return makeModuleValue(std::move(result));
}

namespace {

Value ensureBroKernel() {
    ev::Persistent broP;
    auto bro = ev::globalValue("bro");
    if (bro.found && ev::isObject(bro.value)) broP.set(bro.value);
    if (!ev::isObject(broP.get())) {
        broP.set(ev::createObject());
        ev::registerGlobal("bro", broP.get());
    }
    ev::Persistent kernelP(ev::getProperty(broP.get(), "kernel"));
    if (!ev::isObject(kernelP.get())) {
        kernelP.set(ev::createObject());
        broP.set(ev::setProperty(broP.get(), "kernel", kernelP.get()));
    }
    return kernelP.get();
}

} // namespace

GpuDevice* currentDevice() {
    return (t_device && t_device->available()) ? t_device.get() : nullptr;
}

std::shared_ptr<ModuleCell> makeModuleCell(std::shared_ptr<const CompileResult> result) {
    auto cell = std::make_shared<ModuleCell>();
    cell->result = std::move(result);
    std::erase_if(t_moduleCells, [](const std::weak_ptr<ModuleCell>& w) { return w.expired(); });
    t_moduleCells.push_back(cell);
    return cell;
}

std::vector<std::shared_ptr<ModuleCell>> liveModuleCells() {
    std::vector<std::shared_ptr<ModuleCell>> out;
    for (const auto& w : t_moduleCells) {
        if (auto c = w.lock()) out.push_back(std::move(c));
    }
    return out;
}

namespace {

// One thread that drops what releaseLater hands it, joined at exit (before
// the compiler's registries it was started after are destroyed).
class Releaser {
public:
    ~Releaser() {
        {
            std::lock_guard<std::mutex> lock(mu_);
            stop_ = true;
        }
        cv_.notify_one();
        if (thread_.joinable()) thread_.join();
    }
    void push(std::shared_ptr<const void> p) {
        {
            std::lock_guard<std::mutex> lock(mu_);
            queue_.push_back(std::move(p));
            if (!thread_.joinable()) thread_ = std::thread([this] { run(); });
        }
        cv_.notify_one();
    }

private:
    void run() {
        std::unique_lock<std::mutex> lock(mu_);
        for (;;) {
            cv_.wait(lock, [this] { return stop_ || !queue_.empty(); });
            if (queue_.empty()) return;
            std::vector<std::shared_ptr<const void>> batch;
            batch.swap(queue_);
            lock.unlock();
            batch.clear();
            lock.lock();
        }
    }
    std::mutex mu_;
    std::condition_variable cv_;
    std::vector<std::shared_ptr<const void>> queue_;
    bool stop_ = false;
    std::thread thread_;
};

} // namespace

void releaseLater(std::shared_ptr<const void> p) {
    if (!p) return;
    static Releaser releaser;
    releaser.push(std::move(p));
}

KernelHandle* kernelHandle(Value self) {
    auto* h = static_cast<KernelHandle*>(g_kernelClass.unwrap(self));
    if (!h || !h->owner || h->owner->generation == h->generation) return h;
    // Its module was reloaded: the same kernel of the new compile, with the
    // knobs this kernel set on itself. A kernel the new source no longer
    // has, or a compile of its knobs that fails, stays as it was.
    h->generation = h->owner->generation;
    std::shared_ptr<const CompileResult> res = h->owner->result;
    if (!h->knobs.empty()) {
        auto own = compileOff([&] { return res->with_knobs(h->knobs); });
        if (!own->ok) return h;
        res = std::move(own);
    }
    const CompiledKernel* nk = res->find_kernel(h->kernel->name);
    if (!nk) return h;
    releaseLater(std::exchange(h->module_result, res));
    releaseLater(std::exchange(h->kernel, std::shared_ptr<const CompiledKernel>(res, nk)));
    h->fast_eval.reset();
    h->program.reset();
    if (nk->grid_dim > 0 && !nk->cpu_only && !nk->uses_f64 && !nk->spirv.words.empty()) {
        if (GpuDevice* dev = currentDevice()) {
            std::string err;
            h->program = dev->createProgram(*nk, &err);
        }
    }
    return h;
}

std::shared_ptr<GpuBuffer> allocateBuffer(size_t bytes, std::string* err) {
    if (bytes >= kGcPressureBytes || t_uncollectedBufferBytes >= kGcPressureBytes - bytes) collectAndReclaim();
    std::shared_ptr<GpuBuffer> b = t_device->createBuffer(bytes, err);
    if (!b) {
        collectAndReclaim();
        if (err) err->clear();
        b = t_device->createBuffer(bytes, err);
    }
    if (b) t_uncollectedBufferBytes += bytes;
    return b;
}

Value makeBuffer(std::shared_ptr<GpuBuffer> buffer) {
    auto handle = std::make_unique<BufferHandle>();
    handle->buffer = std::move(buffer);
    return g_bufferClass.createInstance(std::move(handle));
}

Value decodeLeaves(const CompiledKernel& k, const uint8_t* raw) {
    std::vector<Value> decoded;
    decoded.reserve(k.return_leaf_kinds.size());
    size_t off = 0;
    for (size_t i = 0; i < k.return_leaf_kinds.size(); ++i) {
        const ScalarKind sk = k.return_leaf_kinds[i];
        if (sk == ScalarKind::DF32 && i + 1 < k.return_leaf_kinds.size() &&
            k.return_leaf_kinds[i + 1] == ScalarKind::DF32) {
            float hi = 0.0f, lo = 0.0f;
            std::memcpy(&hi, raw + off, 4);
            std::memcpy(&lo, raw + off + 4, 4);
            off += 8;
            ++i;
            decoded.push_back(ev::fromDouble(static_cast<double>(hi) + static_cast<double>(lo)));
            continue;
        }
        double d = 0.0;
        switch (sk) {
            case ScalarKind::F64: { double x; std::memcpy(&x, raw + off, 8); d = x; off += 8; break; }
            case ScalarKind::F32: { float x; std::memcpy(&x, raw + off, 4); d = x; off += 4; break; }
            case ScalarKind::I64: { int64_t x; std::memcpy(&x, raw + off, 8); d = static_cast<double>(x); off += 8; break; }
            case ScalarKind::U64: { uint64_t x; std::memcpy(&x, raw + off, 8); d = static_cast<double>(x); off += 8; break; }
            case ScalarKind::U32: { uint32_t x; std::memcpy(&x, raw + off, 4); d = x; off += 4; break; }
            case ScalarKind::Bool: { int32_t x; std::memcpy(&x, raw + off, 4); off += 4; decoded.push_back(ev::fromBool(x != 0)); continue; }
            default: { int32_t x; std::memcpy(&x, raw + off, 4); d = x; off += 4; break; }
        }
        decoded.push_back(ev::fromDouble(d));
    }
    if (decoded.size() == 1) return decoded[0];
    ev::Persistent arr(ev::makeArray(static_cast<uint32_t>(decoded.size())));
    for (size_t i = 0; i < decoded.size(); ++i) {
        ev::Persistent v(decoded[i]);
        arr.set(ev::setElement(arr.get(), static_cast<uint32_t>(i), v.get()));
    }
    return arr.get();
}

Value js_packDF32(Value, std::span<const Value> args) {
    if (args.empty()) return ev::throwTypeError("bro.kernel.packDF32: expected number, Array, or Float64Array");
    const Value src = args[0];
    auto writePair = [](double d, float* dst) {
        const float hi = static_cast<float>(d);
        const float lo = static_cast<float>(d - static_cast<double>(hi));
        dst[0] = hi;
        dst[1] = lo;
    };
    if (ev::isNumber(src)) {
        ev::Persistent out(ev::createTypedArray(ev::elements::Float32, 2));
        const auto info = ev::typedArrayInfo(out.get());
        writePair(ev::toDouble(src), reinterpret_cast<float*>(info.data));
        return out.get();
    }
    size_t count = 0;
    const double* f64Data = nullptr;
    if (ev::isTypedArray(src)) {
        const auto info = ev::typedArrayInfo(src);
        if (info.elementKind == ev::elements::Float64) {
            count = info.byteLength / 8;
            f64Data = reinterpret_cast<const double*>(info.data);
        } else {
            count = info.byteLength / 4;
        }
    } else if (ev::isObject(src)) {
        Value lenV = ev::getProperty(src, "length");
        if (!ev::isNumber(lenV)) return ev::throwTypeError("bro.kernel.packDF32: expected numeric array");
        count = static_cast<size_t>(ev::toDouble(lenV));
    } else {
        return ev::throwTypeError("bro.kernel.packDF32: expected number, Array, or TypedArray");
    }
    ev::Persistent out = (args.size() > 1 && ev::isTypedArray(args[1]))
                             ? ev::Persistent(args[1])
                             : ev::Persistent(ev::createTypedArray(ev::elements::Float32, count * 2));
    const auto dstInfo = ev::typedArrayInfo(out.get());
    if (!dstInfo.data || dstInfo.elementKind != ev::elements::Float32 || dstInfo.byteLength < count * 8) {
        return ev::throwRangeError("bro.kernel.packDF32: output Float32Array too small");
    }
    auto* dst = reinterpret_cast<float*>(dstInfo.data);
    if (f64Data) {
        for (size_t i = 0; i < count; ++i) writePair(f64Data[i], dst + i * 2);
    } else if (ev::isTypedArray(src)) {
        const auto sInfo = ev::typedArrayInfo(src);
        if (sInfo.elementKind == ev::elements::Float32) {
            const auto* f = reinterpret_cast<const float*>(sInfo.data);
            for (size_t i = 0; i < count; ++i) writePair(static_cast<double>(f[i]), dst + i * 2);
        } else {
            for (size_t i = 0; i < count; ++i) writePair(ev::toDouble(ev::getElement(src, static_cast<uint32_t>(i))), dst + i * 2);
        }
    } else {
        for (size_t i = 0; i < count; ++i) writePair(ev::toDouble(ev::getElement(src, static_cast<uint32_t>(i))), dst + i * 2);
    }
    return out.get();
}

Value js_unpackDF32(Value, std::span<const Value> args) {
    if (args.empty() || !ev::isTypedArray(args[0])) {
        return ev::throwTypeError("bro.kernel.unpackDF32: expected Float32Array");
    }
    const auto srcInfo = ev::typedArrayInfo(args[0]);
    if (!srcInfo.data || srcInfo.elementKind != ev::elements::Float32 || (srcInfo.byteLength % 8) != 0) {
        return ev::throwTypeError("bro.kernel.unpackDF32: expected Float32Array of even length");
    }
    const size_t count = srcInfo.byteLength / 8;
    const auto* src = reinterpret_cast<const float*>(srcInfo.data);
    ev::Persistent out = (args.size() > 1 && ev::isTypedArray(args[1]))
                             ? ev::Persistent(args[1])
                             : ev::Persistent(ev::createTypedArray(ev::elements::Float64, count));
    const auto dstInfo = ev::typedArrayInfo(out.get());
    if (!dstInfo.data || dstInfo.elementKind != ev::elements::Float64 || dstInfo.byteLength < count * 8) {
        return ev::throwRangeError("bro.kernel.unpackDF32: output Float64Array too small");
    }
    auto* dst = reinterpret_cast<double*>(dstInfo.data);
    for (size_t i = 0; i < count; ++i) {
        dst[i] = static_cast<double>(src[i * 2]) + static_cast<double>(src[i * 2 + 1]);
    }
    return out.get();
}

GridShape shapeArg(Value v, const CompiledKernel& k, const std::string& what) {
    auto extent = [&](Value e) -> uint32_t {
        const double d = ev::toDouble(e);
        if (!(d >= 1.0) || d > 4294967295.0) ev::throwRangeError(what + ": a grid extent is a positive integer");
        return static_cast<uint32_t>(d);
    };
    GridShape s;
    if (ev::isNumber(v)) {
        s.width = extent(v);
    } else if (ev::isObject(v)) {
        const uint32_t n = static_cast<uint32_t>(ev::toDouble(ev::getProperty(v, "length")));
        if (n < 1 || n > 3) ev::throwTypeError(what + ": the grid is [width, height, depth] (1 to 3 extents)");
        s.width = extent(ev::getElement(v, 0));
        if (n >= 2) s.height = extent(ev::getElement(v, 1));
        if (n >= 3) s.depth = extent(ev::getElement(v, 2));
    } else {
        ev::throwTypeError(what + ": the grid is a width or [width, height, depth]");
    }
    if ((s.height > 1 && k.grid_dim < 2) || (s.depth > 1 && k.grid_dim < 3)) {
        ev::throwTypeError(what + ": '" + k.name + "' is a " + std::to_string(k.grid_dim) + "D grid kernel");
    }
    return s;
}

Value makeModuleValue(std::shared_ptr<const CompileResult> result) {
    auto handle = std::make_unique<ModuleHandle>();
    handle->cell = makeModuleCell(std::move(result));
    return g_moduleClass.createInstance(std::move(handle));
}

[[noreturn]] void throwCompileError(const CompileResult& r) {
    ev::Persistent err(makeCompileError(r));
    ev::throwValue(err.get());
}

Value makeCompileError(const CompileResult& r) {
    ev::Persistent list(ev::makeArray(static_cast<uint32_t>(r.diagnostics.items().size())));
    uint32_t i = 0;
    for (const Diagnostic& d : r.diagnostics.items()) {
        ev::ObjectBuilder b;
        b.set("severity", d.severity == Severity::Error ? "error" : d.severity == Severity::Warning ? "warning" : "note");
        b.set("file", d.span.file);
        b.set("line", d.span.start.line);
        b.set("column", d.span.start.column);
        b.set("message", d.message);
        ev::Persistent v(b.get());
        list.set(ev::setElement(list.get(), i++, v.get()));
    }
    ev::Persistent err;
    auto ctor = ev::globalValue("Error");
    if (ctor.found && ev::isFunction(ctor.value)) {
        ev::Persistent c(ctor.value);
        ev::Persistent msg(ev::fromUtf8("bro.kernel.compile: " + r.error_message()));
        const Value arg = msg.get();
        auto made = ev::construct(c.get(), std::span<const Value>(&arg, 1));
        if (!made.thrown) err.set(made.value);
    }
    if (!ev::isObject(err.get())) {
        err.set(ev::createObject());
        err.set(ev::setProperty(err.get(), "message", ev::fromUtf8("bro.kernel.compile: " + r.error_message())));
    }
    err.set(ev::setProperty(err.get(), "diagnostics", list.get()));
    return err.get();
}

void installKernel() {
    ModuleRegistry::set_default_resolver([](std::string_view name) {
        return resolveRegisteredModule(name);
    });
    g_moduleClass.install("KernelModule", 0, nullptr, decorateModule, /*global=*/false);
    g_kernelClass.install("Kernel", 0, nullptr, decorateKernel, /*global=*/false);
    g_bufferClass.install("KernelBuffer", 0, nullptr, decorateBuffer, /*global=*/false);
    g_readbackClass.install("KernelReadback", 0, nullptr, decorateReadback, /*global=*/false);
    g_fnClass.install("KernelFn", 0, nullptr, decorateFnClass, /*global=*/false);
    installBufferClasses();
    installGraphClasses();
    ev::Persistent kernelObj(ensureBroKernel());
    ev::ObjectBuilder b(kernelObj.get());
    b.set("available", true);
    b.set("version", version());
    b.accessor("gpu", [](Value, std::span<const Value>) -> Value {
        return ev::fromBool(t_device && t_device->available());
    });
    b.def("compile", 2, js_compile);
    b.def("packDF32", 2, js_packDF32);
    b.def("unpackDF32", 2, js_unpackDF32);
    decorateAsync(b);
    installAsyncRealmHook();
    b.def("createBuffer", 1, js_createBuffer);
    decorateBroKernelGraph(b);
    decorateBroKernelExtras(b);
}

void setGpuDevice(std::shared_ptr<GpuDevice> device) {
    t_device = std::move(device);
    t_uncollectedBufferBytes = 0;
}

std::shared_ptr<GpuDevice> gpuDevice() {
    return t_device;
}

std::shared_ptr<const CompiledKernel> kernelOf(Value v) {
    KernelHandle* h = kernelHandle(v);
    return h ? h->kernel : nullptr;
}

std::shared_ptr<GpuBuffer> bufferOf(Value v) {
    auto* h = static_cast<BufferHandle*>(g_bufferClass.unwrap(v));
    return h ? h->buffer : nullptr;
}

Value bufferValue(std::shared_ptr<GpuBuffer> buffer) {
    return buffer ? makeBuffer(std::move(buffer)) : ev::undefined();
}

} // namespace brokernel::api
