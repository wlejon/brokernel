// Code-first GPU compute command recording: bro.kernel.record(fn) -> KernelGraph.
// Records dispatch(), dispatchCounted(), and KernelBuffer.write() calls with
// named dynamic scalar parameters (rec.scalar(name, init)) so hot GPU pipelines
// replay in one C++ call with zero JS dispatch overhead.
#include "api_internal.h"
#include "../compile_internal.h"

#include <brass/gpu/vulkan_driver.hpp>

#include <algorithm>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace brokernel::api {

namespace {

ev::HostClass g_graphClass;
ev::HostClass g_recorderClass;
ev::HostClass g_graphScalarClass;

struct ScalarBinding {
    uint32_t stepIndex = 0;
    uint32_t launchArgIndex = 0;
    ScalarKind scalarKind = ScalarKind::F32;
};

struct GraphScalarSlot {
    std::string name;
    double initialValue = 0.0;
    std::vector<ScalarBinding> bindings;
};

struct RecordingContext {
    GpuDevice* device = nullptr;
    std::vector<GpuGraphStep> steps;
    std::vector<ev::Persistent> stepKernels;   // a dispatch's Kernel, per step (empty for a write)
    std::vector<std::shared_ptr<const CompileResult>> moduleResults;
    std::vector<std::shared_ptr<GpuBuffer>> allBuffers;
    std::vector<std::shared_ptr<GpuBuffer>> writeBuffers;
    std::unordered_set<const GpuBuffer*> seenAllBuffers;
    std::unordered_set<const GpuBuffer*> seenWriteBuffers;
    std::vector<GraphScalarSlot> scalars;
    std::unordered_map<std::string, uint32_t> scalarIndexByName;
};

struct GraphScalarHandle {
    RecordingContext* owner = nullptr;
    uint32_t scalarId = 0;
    double initialValue = 0.0;
};

struct RecorderHandle {
    RecordingContext* ctx = nullptr;
};

struct GraphHandle {
    GpuDevice* device = nullptr;
    bool destroyed = false;
    std::vector<GpuGraphStep> steps;
    // Each dispatch's Kernel: a run follows bro.kernel.reload() through it.
    std::vector<ev::Persistent> stepKernels;
    std::vector<brass::gpu::VulkanArg> knobScratch;
    std::vector<std::shared_ptr<const CompileResult>> moduleResults;
    std::vector<std::shared_ptr<GpuBuffer>> allBuffers;
    std::vector<std::shared_ptr<GpuBuffer>> writeBuffers;
    std::vector<GraphScalarSlot> scalars;
    std::unordered_map<std::string, uint32_t> scalarIndexByName;
    std::shared_ptr<GpuCompiledGraph> compiled;
};

thread_local RecordingContext* t_recording = nullptr;

struct ScopedRecording {
    RecordingContext* prev = nullptr;
    explicit ScopedRecording(RecordingContext* ctx) : prev(t_recording) { t_recording = ctx; }
    ~ScopedRecording() { t_recording = prev; }
};

void trackBuffer(RecordingContext& ctx, const std::shared_ptr<GpuBuffer>& b, bool writable) {
    if (!b) return;
    if (ctx.seenAllBuffers.insert(b.get()).second) {
        ctx.allBuffers.push_back(b);
    }
    if (writable && ctx.seenWriteBuffers.insert(b.get()).second) {
        ctx.writeBuffers.push_back(b);
    }
}

uint32_t computeLaunchArgIndex(const CompiledKernel& k, size_t passedIdx) {
    uint32_t vkIdx = 0;
    size_t seen = 0;
    for (const auto& p : k.params) {
        if (is_bound_param(p.role)) continue;
        if (seen == passedIdx) return vkIdx;
        if (p.role == ParamRole::Store || p.role == ParamRole::Stencil) {
            vkIdx += 2;
        } else if (p.role == ParamRole::Scalar) {
            vkIdx += (p.type.scalar == ScalarKind::DF32) ? 2u : 1u;
        } else {
            vkIdx += p.mir_param_count;
        }
        ++seen;
    }
    return UINT32_MAX;
}

void patchScalarBinding(GraphHandle& g, const ScalarBinding& b, Value v) {
    if (b.stepIndex >= g.steps.size()) return;
    GpuGraphStep& step = g.steps[b.stepIndex];
    if (!step.launch || b.launchArgIndex >= step.launch->args.size()) return;

    auto setArg = [&](uint32_t argIdx, brass::gpu::VulkanArg arg) {
        if (argIdx >= step.launch->args.size()) return;
        step.launch->args[argIdx] = arg;
        if (g.compiled) g.compiled->invalidateStep(b.stepIndex);
    };

    switch (b.scalarKind) {
        case ScalarKind::F32:
            setArg(b.launchArgIndex, brass::gpu::VulkanArg(static_cast<float>(ev::toDouble(v))));
            break;
        case ScalarKind::F64:
            setArg(b.launchArgIndex, brass::gpu::VulkanArg(ev::toDouble(v)));
            break;
        case ScalarKind::DF32: {
            const double d = ev::toDouble(v);
            const float hi = static_cast<float>(d);
            const float lo = static_cast<float>(d - static_cast<double>(hi));
            setArg(b.launchArgIndex, brass::gpu::VulkanArg(hi));
            setArg(b.launchArgIndex + 1, brass::gpu::VulkanArg(lo));
            break;
        }
        case ScalarKind::U32:
            setArg(b.launchArgIndex, brass::gpu::VulkanArg(static_cast<uint32_t>(ev::toUint64(v))));
            break;
        case ScalarKind::U64:
            setArg(b.launchArgIndex, brass::gpu::VulkanArg(ev::toUint64(v)));
            break;
        case ScalarKind::I64:
            setArg(b.launchArgIndex, brass::gpu::VulkanArg(ev::toInt64(v)));
            break;
        case ScalarKind::Bool:
            setArg(b.launchArgIndex, brass::gpu::VulkanArg(static_cast<int32_t>(ev::toBool(v) ? 1 : 0)));
            break;
        default:
            setArg(b.launchArgIndex, brass::gpu::VulkanArg(static_cast<int32_t>(ev::toInt64(v))));
            break;
    }
}

bool applyScalarByName(GraphHandle& g, const std::string& name, Value v, std::string* err) {
    auto it = g.scalarIndexByName.find(name);
    if (it == g.scalarIndexByName.end()) {
        if (err) *err = "unknown KernelGraph scalar '" + name + "'";
        return false;
    }
    if (!ev::isNumber(v) && !ev::isBigInt(v) && !ev::isBool(v)) {
        if (err) *err = "KernelGraph scalar '" + name + "' requires a number or boolean";
        return false;
    }
    const GraphScalarSlot& slot = g.scalars[it->second];
    for (const auto& binding : slot.bindings) {
        patchScalarBinding(g, binding, v);
    }
    return true;
}

// Whether a launch made for `a` is a launch of `b`: the same arguments, laid
// out the same, over the same workgroups.
bool sameInterface(const CompiledKernel& a, const CompiledKernel& b) {
    if (a.params.size() != b.params.size() || a.runtime_knobs.size() != b.runtime_knobs.size()) return false;
    for (int i = 0; i < 3; ++i) {
        if (std::max(1u, a.local_size[i]) != std::max(1u, b.local_size[i])) return false;
    }
    if (a.probes_compiled != b.probes_compiled || a.checks_compiled != b.checks_compiled ||
        a.trap_non_finite_compiled != b.trap_non_finite_compiled || a.uses_telemetry != b.uses_telemetry) {
        return false;
    }
    for (size_t i = 0; i < a.params.size(); ++i) {
        const KernelParamInfo& pa = a.params[i];
        const KernelParamInfo& pb = b.params[i];
        if (pa.role != pb.role || !(pa.type == pb.type) || pa.access != pb.access ||
            pa.mir_param_index != pb.mir_param_index || pa.mir_param_count != pb.mir_param_count) {
            return false;
        }
    }
    return true;
}

// Before a run: a dispatch whose module bro.kernel.reload() replaced runs
// the new compile (its launch is the same when the kernel's interface is),
// and a kernel's runtime @knobs take their current values.
bool followKernels(GraphHandle& g, GpuDevice& dev, std::string* err) {
    bool recompile = false;
    for (size_t i = 0; i < g.steps.size(); ++i) {
        GpuGraphStep& step = g.steps[i];
        if (step.kind == GpuGraphStep::Kind::Write || i >= g.stepKernels.size()) continue;
        KernelHandle* h = kernelHandle(g.stepKernels[i].get());
        if (!h || !h->kernel) continue;
        if (h->kernel != step.kernel) {
            if (!sameInterface(*step.kernel, *h->kernel)) {
                if (err) {
                    *err = "kernel '" + step.kernel->name +
                           "' was reloaded with different parameters: record the KernelGraph again";
                }
                return false;
            }
            if (!h->program) {
                h->program = dev.createProgram(*h->kernel, err);
                if (!h->program) return false;
            }
            step.kernel = h->kernel;
            step.program = h->program;
            recompile = true;
        }
        if (!step.kernel->runtime_knobs.empty() && step.launch->knob_arg_index != static_cast<size_t>(-1)) {
            g.knobScratch.clear();
            detail::append_gpu_runtime_knob_args(*step.kernel, g.knobScratch);
            const size_t at = step.launch->knob_arg_index;
            if (at + g.knobScratch.size() > step.launch->args.size()) continue;
            bool changed = false;
            for (size_t k = 0; k < g.knobScratch.size(); ++k) {
                brass::gpu::VulkanArg& cur = step.launch->args[at + k];
                if (cur.kind() != g.knobScratch[k].kind() || cur.bits() != g.knobScratch[k].bits()) {
                    cur = g.knobScratch[k];
                    changed = true;
                }
            }
            if (changed && g.compiled) g.compiled->invalidateStep(static_cast<uint32_t>(i));
        }
    }
    if (recompile) {
        std::string cerr;
        g.compiled = dev.compileGraph(g.steps, &cerr);
        if (!g.compiled && !cerr.empty()) {
            if (err) *err = cerr;
            return false;
        }
    }
    return true;
}

bool executeGraphImpl(GraphHandle& g, std::optional<Value> params, bool flushBatch, std::string* err) {
    if (g.destroyed) {
        if (err) *err = "the KernelGraph has been destroyed";
        return false;
    }
    GpuDevice* dev = currentDevice();
    if (!dev || !dev->available()) {
        if (err) *err = "this realm has no GPU device (bro.kernel.gpu is false)";
        return false;
    }
    if (g.device != dev) {
        if (err) *err = "KernelGraph belongs to a different GPU device";
        return false;
    }
    if (!followKernels(g, *dev, err)) return false;
    for (const auto& b : g.allBuffers) {
        if (!b || b->isDestroyed()) {
            if (err) *err = "a KernelBuffer captured by this KernelGraph has been destroyed";
            return false;
        }
    }
    if (params.has_value() && !ev::isUndefined(*params) && !ev::isNull(*params)) {
        if (!ev::isObject(*params)) {
            if (err) *err = "KernelGraph.run: params must be an object";
            return false;
        }
        for (const auto& slot : g.scalars) {
            Value v = ev::getProperty(*params, slot.name);
            if (ev::isUndefined(v)) continue;
            if (!ev::isNumber(v) && !ev::isBigInt(v) && !ev::isBool(v)) {
                if (err) *err = "KernelGraph.run: scalar '" + slot.name + "' requires a number or boolean";
                return false;
            }
            for (const auto& binding : slot.bindings) {
                patchScalarBinding(g, binding, v);
            }
        }
    }

    if (g.compiled) {
        // (A compiled graph's writes go to device buffers: its host copies
        // are brought over once, before any of it runs.)
        for (const auto& b : g.allBuffers) {
            if (!b->prepareForGpu(err)) return false;
        }
        if (!g.compiled->execute(flushBatch, err)) return false;
        // A write to a 'shared' buffer went to its device buffer: its host
        // copy takes the same bytes, in order.
        for (const auto& step : g.steps) {
            if (step.kind == GpuGraphStep::Kind::Write && step.targetBuffer->deviceBuffer()) {
                step.targetBuffer->writeHostCopy(step.byteOffset, step.writeBytes.data(), step.writeBytes.size());
            }
        }
        for (const auto& b : g.writeBuffers) b->markGpuWritten();
    } else {
        // Step by step, each step's buffers prepared and marked as an eager
        // dispatch's are: a Write to a shared buffer between two dispatches
        // reaches the GPU before the second reads it.
        if (flushBatch) dev->beginBatch();
        bool ok = true;
        for (const auto& step : g.steps) {
            if (step.kind == GpuGraphStep::Kind::Write) {
                ok = step.targetBuffer->write(step.byteOffset, step.writeBytes.data(), step.writeBytes.size(), err);
                if (!ok) break;
                continue;
            }
            for (const auto& b : step.buffers) {
                if (!(ok = b->prepareForGpu(err))) break;
            }
            if (!ok) break;
            if (step.kind == GpuGraphStep::Kind::DispatchCounted) {
                ok = dev->dispatchCounted(*step.program, *step.kernel, *step.launch,
                                          *step.targetBuffer, step.byteOffset, err);
            } else {
                ok = dev->dispatch(*step.program, *step.kernel, *step.launch, err);
            }
            if (!ok) break;
            for (const auto& b : step.writeBuffers) b->markGpuWritten();
        }
        if (flushBatch) {
            std::string endErr;
            if (!dev->endBatch(&endErr) && ok) {
                ok = false;
                if (err) *err = std::move(endErr);
            }
        }
        if (!ok) return false;
    }
    return true;
}

Value js_recorderScalar(Value self, std::span<const Value> args) {
    auto* rh = static_cast<RecorderHandle*>(g_recorderClass.unwrap(self));
    if (!rh || !rh->ctx || rh->ctx != t_recording) {
        return ev::throwError("KernelGraphRecorder.scalar: recorder is no longer active");
    }
    if (args.empty() || !ev::isString(args[0])) {
        return ev::throwTypeError("KernelGraphRecorder.scalar: name must be a string");
    }
    const std::string name = ev::toUtf8(args[0]);
    if (name.empty()) {
        return ev::throwTypeError("KernelGraphRecorder.scalar: name must be non-empty");
    }
    double initVal = 0.0;
    if (args.size() > 1 && !ev::isUndefined(args[1])) {
        if (!ev::isNumber(args[1]) && !ev::isBool(args[1])) {
            return ev::throwTypeError("KernelGraphRecorder.scalar: initialValue must be a number or boolean");
        }
        initVal = ev::isBool(args[1]) ? (ev::toBool(args[1]) ? 1.0 : 0.0) : ev::toDouble(args[1]);
    }
    RecordingContext& ctx = *rh->ctx;
    uint32_t id = 0;
    if (auto it = ctx.scalarIndexByName.find(name); it != ctx.scalarIndexByName.end()) {
        id = it->second;
        if (args.size() > 1 && !ev::isUndefined(args[1])) {
            ctx.scalars[id].initialValue = initVal;
        }
        initVal = ctx.scalars[id].initialValue;
    } else {
        id = static_cast<uint32_t>(ctx.scalars.size());
        ctx.scalars.push_back(GraphScalarSlot{name, initVal, {}});
        ctx.scalarIndexByName.emplace(name, id);
    }
    auto sh = std::make_unique<GraphScalarHandle>();
    sh->owner = &ctx;
    sh->scalarId = id;
    sh->initialValue = initVal;
    return g_graphScalarClass.createInstance(std::move(sh));
}

Value js_graphSet(Value self, std::span<const Value> args) {
    auto* g = static_cast<GraphHandle*>(g_graphClass.unwrap(self));
    if (!g) return ev::throwTypeError("KernelGraph.set: invalid receiver");
    if (g->destroyed) return ev::throwError("KernelGraph.set: the KernelGraph has been destroyed");
    if (args.size() < 2 || !ev::isString(args[0])) {
        return ev::throwTypeError("KernelGraph.set: expected (name, value)");
    }
    std::string err;
    if (!applyScalarByName(*g, ev::toUtf8(args[0]), args[1], &err)) {
        return ev::throwTypeError("KernelGraph.set: " + err);
    }
    return self;
}

Value js_graphRun(Value self, std::span<const Value> args) {
    auto* g = static_cast<GraphHandle*>(g_graphClass.unwrap(self));
    if (!g) return ev::throwTypeError("KernelGraph.run: invalid receiver");
    std::optional<Value> params;
    if (!args.empty() && !ev::isUndefined(args[0])) params = args[0];
    std::string err;
    if (!executeGraphImpl(*g, params, /*flushBatch=*/true, &err)) {
        return ev::throwError("KernelGraph.run: " + err);
    }
    return ev::undefined();
}

Value js_graphDestroy(Value self, std::span<const Value>) {
    auto* g = static_cast<GraphHandle*>(g_graphClass.unwrap(self));
    if (!g) return ev::throwTypeError("KernelGraph.destroy: invalid receiver");
    g->destroyed = true;
    g->compiled.reset();
    g->steps.clear();
    g->stepKernels.clear();
    g->allBuffers.clear();
    g->writeBuffers.clear();
    g->moduleResults.clear();
    g->scalars.clear();
    g->scalarIndexByName.clear();
    return ev::undefined();
}

Value js_record(Value, std::span<const Value> args) {
    if (args.empty() || !ev::isFunction(args[0])) {
        return ev::throwTypeError("bro.kernel.record: expected a recording callback function");
    }
    GpuDevice* dev = currentDevice();
    if (!dev || !dev->available()) {
        return ev::throwError("bro.kernel.record: this realm has no GPU device (bro.kernel.gpu is false)");
    }
    if (t_recording) {
        return ev::throwError("bro.kernel.record: nested bro.kernel.record() calls are not supported");
    }

    RecordingContext ctx;
    ctx.device = dev;
    auto recHandle = std::make_unique<RecorderHandle>();
    recHandle->ctx = &ctx;
    RecorderHandle* recRaw = recHandle.get();
    ev::Persistent recObj(g_recorderClass.createInstance(std::move(recHandle)));

    ev::CallResult r;
    {
        ScopedRecording scope(&ctx);
        const Value recArg = recObj.get();
        r = ev::call(args[0], ev::undefined(), std::span<const Value>(&recArg, 1));
    }
    recRaw->ctx = nullptr;
    if (r.thrown) return ev::throwValue(r.value);

    auto gh = std::make_unique<GraphHandle>();
    gh->device = dev;
    gh->steps = std::move(ctx.steps);
    gh->stepKernels = std::move(ctx.stepKernels);
    gh->moduleResults = std::move(ctx.moduleResults);
    gh->allBuffers = std::move(ctx.allBuffers);
    gh->writeBuffers = std::move(ctx.writeBuffers);
    gh->scalars = std::move(ctx.scalars);
    gh->scalarIndexByName = std::move(ctx.scalarIndexByName);

    std::string err;
    gh->compiled = dev->compileGraph(gh->steps, &err);
    if (!gh->compiled && !err.empty()) {
        return ev::throwError("bro.kernel.record: " + err);
    }
    return g_graphClass.createInstance(std::move(gh));
}

void decorateRecorder(ev::ObjectBuilder& b) {
    b.def("scalar", 2, js_recorderScalar);
}

void decorateGraph(ev::ObjectBuilder& b) {
    b.def("set", 2, js_graphSet);
    b.def("run", 1, js_graphRun);
    b.def("destroy", 0, js_graphDestroy);
    b.accessor("commandCount", [](Value self, std::span<const Value>) -> Value {
        auto* g = static_cast<GraphHandle*>(g_graphClass.unwrap(self));
        return g ? ev::fromDouble(static_cast<double>(g->steps.size())) : ev::undefined();
    });
    // Whether the device packed the graph (push constants and hazards made
    // once); false: it replays step by step (a shared buffer's write or
    // counts, a kernel's spilled parameters, a tensor's memory, a device
    // with no packed graphs).
    b.accessor("prepacked", [](Value self, std::span<const Value>) -> Value {
        auto* g = static_cast<GraphHandle*>(g_graphClass.unwrap(self));
        return g ? ev::fromBool(g->compiled != nullptr) : ev::undefined();
    });
    b.accessor("scalars", [](Value self, std::span<const Value>) -> Value {
        auto* g = static_cast<GraphHandle*>(g_graphClass.unwrap(self));
        if (!g) return ev::undefined();
        ev::Persistent arr(ev::makeArray(static_cast<uint32_t>(g->scalars.size())));
        for (size_t i = 0; i < g->scalars.size(); ++i) {
            ev::Persistent s(ev::fromUtf8(g->scalars[i].name));
            arr.set(ev::setElement(arr.get(), static_cast<uint32_t>(i), s.get()));
        }
        return arr.get();
    });
}

} // namespace

bool isRecordingGraph() {
    return t_recording != nullptr;
}

bool tryUnwrapGraphScalar(Value v, uint32_t& outScalarId, double& outInitialValue) {
    auto* sh = static_cast<GraphScalarHandle*>(g_graphScalarClass.unwrap(v));
    if (!sh || !t_recording || sh->owner != t_recording) return false;
    outScalarId = sh->scalarId;
    outInitialValue = sh->initialValue;
    return true;
}

void recordGraphDispatch(Value kernelValue,
                         const KernelHandle& h,
                         std::shared_ptr<GpuLaunch> launch,
                         std::shared_ptr<GpuBuffer> counts,
                         size_t countsOffset,
                         const std::vector<std::shared_ptr<GpuBuffer>>& buffers,
                         const std::vector<std::shared_ptr<GpuBuffer>>& writeBuffers,
                         const std::vector<RecordedScalarRef>& scalarRefs) {
    RecordingContext& ctx = *t_recording;
    const uint32_t stepIndex = static_cast<uint32_t>(ctx.steps.size());
    for (const auto& b : buffers) trackBuffer(ctx, b, false);
    for (const auto& b : writeBuffers) trackBuffer(ctx, b, true);
    if (counts) trackBuffer(ctx, counts, false);
    if (h.module_result) ctx.moduleResults.push_back(h.module_result);

    for (const auto& sr : scalarRefs) {
        const uint32_t vkIdx = computeLaunchArgIndex(*h.kernel, sr.passedIndex);
        if (vkIdx != UINT32_MAX && sr.scalarId < ctx.scalars.size()) {
            ctx.scalars[sr.scalarId].bindings.push_back(ScalarBinding{stepIndex, vkIdx, sr.scalarKind});
        }
    }

    GpuGraphStep step;
    step.kind = counts ? GpuGraphStep::Kind::DispatchCounted : GpuGraphStep::Kind::Dispatch;
    step.program = h.program;
    step.kernel = h.kernel;
    step.launch = std::move(launch);
    step.buffers = buffers;
    if (counts) step.buffers.push_back(counts);
    step.writeBuffers = writeBuffers;
    step.targetBuffer = std::move(counts);
    step.byteOffset = countsOffset;
    ctx.steps.push_back(std::move(step));
    ctx.stepKernels.emplace_back(kernelValue);
}

void recordGraphWrite(std::shared_ptr<GpuBuffer> dst, size_t byteOffset, const uint8_t* data, size_t n) {
    RecordingContext& ctx = *t_recording;
    trackBuffer(ctx, dst, true);
    GpuGraphStep step;
    step.kind = GpuGraphStep::Kind::Write;
    step.targetBuffer = std::move(dst);
    step.byteOffset = byteOffset;
    if (n > 0 && data) {
        step.writeBytes.assign(data, data + n);
    }
    ctx.steps.push_back(std::move(step));
    ctx.stepKernels.emplace_back();
}

void installGraphClasses() {
    g_graphClass.install("KernelGraph", 0, nullptr, decorateGraph, /*global=*/false);
    g_recorderClass.install("KernelGraphRecorder", 0, nullptr, decorateRecorder, /*global=*/false);
    g_graphScalarClass.install("KernelScalar", 0, nullptr, nullptr, /*global=*/false);
}

void decorateBroKernelGraph(ev::ObjectBuilder& b) {
    b.def("record", 1, js_record);
}

bool isKernelGraph(Value v) {
    return g_graphClass.unwrap(v) != nullptr;
}

bool runKernelGraph(Value graph, std::optional<Value> params, bool flushBatch, std::string* err) {
    auto* g = static_cast<GraphHandle*>(g_graphClass.unwrap(graph));
    if (!g) {
        if (err) *err = "not a KernelGraph";
        return false;
    }
    return executeGraphImpl(*g, params, flushBatch, err);
}

} // namespace brokernel::api
