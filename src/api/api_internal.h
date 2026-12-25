#pragma once

#include "api.h"

#include "brokernel/brokernel.h"
#include "embed/embed_host_class.h"
#include "embed/embed_native.h"
#include "embed/embed_object_builder.h"
#include "embed/embed_typed_array.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace brokernel::api {

namespace ev = bronze::embed;
using Value = bronze::Value;

extern ev::HostClass g_moduleClass;
extern ev::HostClass g_kernelClass;
extern ev::HostClass g_bufferClass;
extern ev::HostClass g_fnClass;

bool isRecordingGraph();
bool tryUnwrapGraphScalar(Value v, uint32_t& outScalarId, double& outInitialValue);
void installGraphClasses();
void decorateBroKernelGraph(ev::ObjectBuilder& b);

struct RecordedScalarRef {
    uint32_t scalarId = 0;
    size_t passedIndex = 0;
    ScalarKind scalarKind = ScalarKind::F32;
};

// A compiled module as its handles share it: bro.kernel.reload() replaces
// `result` and counts `generation` up, and every Kernel and KernelFn taken
// from it follows at its next use.
struct FastEvalPlan;
void releaseLater(std::shared_ptr<const void> p);

struct ModuleCell {
    std::shared_ptr<const CompileResult> result;
    uint64_t generation = 0;
    uint64_t cache_generation = 0;
    std::unordered_map<std::string, std::shared_ptr<GpuProgram>> programs;
    std::unordered_map<std::string, std::shared_ptr<FastEvalPlan>> fast_plans;
    std::vector<std::weak_ptr<const CompileResult>> derivedResults;
    std::unordered_map<std::string, ConstValue> knobOverrides;

    ~ModuleCell() {
        if (result && result.use_count() == 1) {
            releaseLater(std::move(result));
        }
    }
};

struct ModuleHandle {
    std::shared_ptr<ModuleCell> cell;
};

// A new module's cell, listed for bro.kernel.reload().
std::shared_ptr<ModuleCell> makeModuleCell(std::shared_ptr<const CompileResult> result);
// This thread's modules still held by a handle.
std::vector<std::shared_ptr<ModuleCell>> liveModuleCells();

struct KernelHandle {
    std::shared_ptr<const CompileResult> module_result;
    std::shared_ptr<const CompiledKernel> kernel;
    std::shared_ptr<GpuProgram> program;
    std::shared_ptr<ModuleCell> owner;   // the module it came from
    uint64_t generation = 0;             // the owner's, as last followed
    std::unordered_map<std::string, ConstValue> knobs;   // its own (Kernel.knobs)
    std::shared_ptr<FastEvalPlan> fast_eval;
    std::shared_ptr<GpuBuffer> telemetry_buffer;
    std::shared_ptr<ev::Persistent> telemetry_typed_array;

    ~KernelHandle() {
        if (kernel && kernel.use_count() == 1) releaseLater(std::move(kernel));
        if (module_result && module_result.use_count() == 1) releaseLater(std::move(module_result));
    }
};

// The Kernel behind `self`, moved onto its module's current compile first.
KernelHandle* kernelHandle(Value self);

struct BufferHandle {
    std::shared_ptr<GpuBuffer> buffer;
};

GpuDevice* currentDevice();
std::shared_ptr<GpuBuffer> allocateBuffer(size_t bytes, std::string* err);
Value makeBuffer(std::shared_ptr<GpuBuffer> buffer);

inline bool isPassed(const KernelParamInfo& p) {
    return !is_bound_param(p.role);
}

inline bool isStore(const KernelParamInfo& p) {
    return p.role == ParamRole::Store || p.role == ParamRole::Stencil;
}

// A plain JS object: not an array, typed array, function or kernel handle.
bool isPlainObject(Value v);
// Object.keys(obj).
std::vector<std::string> objectOwnKeys(Value obj, const std::string& what);
size_t countPassedParams(const CompiledKernel& k) noexcept;

// Named arguments (api_named.cpp): a call's arguments are named when they are
// one plain object and the kernel would not take that object positionally
// (its only argument a struct, which takes a plain object of its fields,
// unless the object's one key is that parameter's name).
bool isNamedArgs(const CompiledKernel& k, std::span<const Value> js);
// The kernel's passed arguments in order, taken from the named-argument
// object `obj`. A name the kernel does not take is an error. A parameter the
// object leaves out (or gives as undefined) is undefined in `out` when
// `allowMissing` (bind's holes), else an error naming every one missing.
void resolveNamedArgs(const CompiledKernel& k, Value obj, const std::string& what, bool allowMissing,
                      std::vector<ev::Persistent>& out);

inline bool isIntegerKind(ScalarKind sk) {
    return sk == ScalarKind::I32 || sk == ScalarKind::U32 || sk == ScalarKind::I64 || sk == ScalarKind::U64;
}
// A JS number given to an integer parameter must be integral: 1.7 for an i32
// is a caller's mistake, not a value to truncate. (BigInts and booleans pass.)
inline bool integralForKind(ScalarKind sk, Value v) {
    if (!isIntegerKind(sk) || !ev::isNumber(v)) return true;
    const double d = ev::toDouble(v);
    return std::isfinite(d) && std::trunc(d) == d;
}
inline std::string numberText(Value v) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%.17g", ev::toDouble(v));
    return buf;
}
inline const char* scalarKindName(ScalarKind sk) {
    switch (sk) {
        case ScalarKind::I32: return "i32";
        case ScalarKind::U32: return "u32";
        case ScalarKind::I64: return "i64";
        case ScalarKind::U64: return "u64";
        default: return "integer";
    }
}

inline std::optional<bronze::ElementKind> elementKindOf(ScalarKind sk) {
    switch (sk) {
        case ScalarKind::F32:
        case ScalarKind::DF32: return ev::elements::Float32;
        case ScalarKind::F64: return ev::elements::Float64;
        case ScalarKind::I32:
        case ScalarKind::Bool: return ev::elements::Int32;
        case ScalarKind::U32: return ev::elements::Uint32;
        case ScalarKind::I64: return ev::elements::BigInt64;
        case ScalarKind::U64: return ev::elements::BigUint64;
        default: return std::nullopt;
    }
}

inline const char* elementKindName(bronze::ElementKind k) {
    if (k == ev::elements::Float32) return "Float32Array";
    if (k == ev::elements::Float64) return "Float64Array";
    if (k == ev::elements::Int32) return "Int32Array";
    if (k == ev::elements::Uint32) return "Uint32Array";
    if (k == ev::elements::BigInt64) return "BigInt64Array";
    if (k == ev::elements::BigUint64) return "BigUint64Array";
    return "typed array";
}

inline size_t scalarBytes(ScalarKind sk) {
    return (sk == ScalarKind::F64 || sk == ScalarKind::I64 || sk == ScalarKind::U64 || sk == ScalarKind::DF32) ? 8 : 4;
}

inline KernelArg scalarArg(ScalarKind sk, Value v) {
    switch (sk) {
        case ScalarKind::F32: return KernelArg(static_cast<float>(ev::toDouble(v)));
        case ScalarKind::F64:
        case ScalarKind::DF32: return KernelArg(ev::toDouble(v));
        case ScalarKind::U32: return KernelArg(static_cast<uint32_t>(ev::toUint64(v)));
        case ScalarKind::I64: return KernelArg(ev::toInt64(v));
        case ScalarKind::U64: return KernelArg(ev::toUint64(v));
        case ScalarKind::Bool: return KernelArg(ev::toBool(v));
        default: return KernelArg(static_cast<int32_t>(ev::toInt64(v)));
    }
}

bool packJsStructValue(const TypeRegistry& types, const Type& type, Value v,
                       uint8_t* dst, size_t dstBytes, const std::string& ctx, std::string& err);

class ArgPack {
public:
    ArgPack(const CompiledKernel& k, std::span<const Value> js, const std::string& what, bool gpu = false) {
        size_t passed = 0;
        for (const auto& p : k.params) passed += isPassed(p) ? 1 : 0;
        if (isNamedArgs(k, js)) resolveNamedArgs(k, js[0], what, /*allowMissing=*/false, named_);
        const size_t given = named_.empty() ? js.size() : named_.size();
        if (given != passed) {
            ev::throwTypeError(what + ": kernel '" + k.name + "' takes " + std::to_string(passed) +
                               " argument(s), got " + std::to_string(given));
        }
        args_.resize(passed);
        bytes_.resize(passed);
        size_t i = 0;
        for (const auto& p : k.params) {
            if (!isPassed(p)) continue;
            const Value v = at(js, i);
            if (isStore(p) && gpu) {
                auto* h = static_cast<BufferHandle*>(g_bufferClass.unwrap(v));
                if (!h) ev::throwTypeError(what + ": '" + p.name + "' is a store and takes a KernelBuffer");
                if (!h->buffer) ev::throwError(what + ": '" + p.name + "' is a destroyed KernelBuffer");
                std::shared_ptr<GpuBuffer> b = h->buffer;
                std::string err;
                if (!b->prepareForGpu(&err)) ev::throwTypeError(what + ": '" + p.name + "': " + err);
                args_[i] = KernelArg::device(b->address(), b->bytes(), b->capacity());
                if (can_Write(p.access)) write_buffers_.push_back(b);
                buffers_.push_back(std::move(b));
            } else if (isStore(p)) {
                if (auto* h = static_cast<BufferHandle*>(g_bufferClass.unwrap(v))) {
                    if (!h->buffer) ev::throwError(what + ": '" + p.name + "' is a destroyed KernelBuffer");
                    std::string err;
                    if (!h->buffer->prepareForCpu(&err)) ev::throwTypeError(what + ": '" + p.name + "': " + err);
                    args_[i] = KernelArg::buffer(h->buffer->hostDataForCpu(), h->buffer->bytes());
                    if (can_Write(p.access)) write_buffers_.push_back(h->buffer);
                    buffers_.push_back(h->buffer);
                } else {
                    if (!ev::isTypedArray(v)) ev::throwTypeError(what + ": '" + p.name + "' is a store and takes a typed array or host/shared KernelBuffer");
                    const Type elem = p.type.element_type();
                    const auto want = elem.is_scalar() ? elementKindOf(elem.scalar) : std::nullopt;
                    if (want && ev::typedArrayInfo(v).elementKind != *want) {
                        ev::throwTypeError(what + ": store '" + p.name + "' takes a " + elementKindName(*want));
                    }
                    stores_.push_back(i);
                }
            } else if (p.role == ParamRole::Scalar) {
                uint32_t scalarId = 0;
                double initVal = 0.0;
                if (gpu && isRecordingGraph() && tryUnwrapGraphScalar(v, scalarId, initVal)) {
                    args_[i] = scalarArg(p.type.scalar, ev::fromDouble(initVal));
                    graph_scalars_.push_back(RecordedScalarRef{scalarId, i, p.type.scalar});
                } else {
                    if (!ev::isNumber(v) && !ev::isBigInt(v) && !ev::isBool(v)) {
                        ev::throwTypeError(what + ": '" + p.name + "' takes a number");
                    }
                    if (!integralForKind(p.type.scalar, v)) {
                        ev::throwTypeError(what + ": '" + p.name + "' is " + scalarKindName(p.type.scalar) +
                                           " and takes an integer, got " + numberText(v));
                    }
                    args_[i] = scalarArg(p.type.scalar, v);
                }
            } else if (ev::isTypedArray(v)) {
                const auto info = ev::typedArrayInfo(v);
                bytes_[i].assign(info.data, info.data + info.byteLength);
                args_[i] = KernelArg::buffer(static_cast<const void*>(bytes_[i].data()), bytes_[i].size());
            } else if (ev::isObject(v) && p.role == ParamRole::Struct) {
                const size_t nbytes = k.types ? k.types->byte_size(p.type) : 0;
                if (!k.types || nbytes == 0) {
                    ev::throwTypeError(what + ": '" + p.name + "' struct metadata unavailable");
                }
                bytes_[i].assign(nbytes, 0);
                std::string err;
                if (!packJsStructValue(*k.types, p.type, v, bytes_[i].data(), bytes_[i].size(),
                                       what + ": '" + p.name + "'", err)) {
                    ev::throwTypeError(err);
                }
                args_[i] = KernelArg::buffer(static_cast<const void*>(bytes_[i].data()), bytes_[i].size());
            } else if (ev::isObject(v) && p.role != ParamRole::Struct) {
                const uint32_t n = static_cast<uint32_t>(ev::toDouble(ev::getProperty(v, "length")));
                if (n != p.mir_param_count) {
                    ev::throwTypeError(what + ": '" + p.name + "' takes " + std::to_string(p.mir_param_count) +
                                       " number(s)");
                }
                const ScalarKind sk = p.type.scalar;
                const size_t eb = scalarBytes(sk);
                bytes_[i].assign(n * eb, 0);
                for (uint32_t e = 0; e < n; ++e) {
                    const Value ev_e = ev::getElement(v, e);
                    if (!integralForKind(sk, ev_e)) {
                        ev::throwTypeError(what + ": '" + p.name + "' is a vector of " + scalarKindName(sk) +
                                           " and takes integers, got " + numberText(ev_e));
                    }
                    const double d = ev::toDouble(ev_e);
                    uint8_t* at = bytes_[i].data() + e * eb;
                    if (sk == ScalarKind::F64) {
                        std::memcpy(at, &d, 8);
                    } else if (sk == ScalarKind::F32) {
                        const float f = static_cast<float>(d);
                        std::memcpy(at, &f, 4);
                    } else if (eb == 8) {
                        const int64_t x = static_cast<int64_t>(d);
                        std::memcpy(at, &x, 8);
                    } else {
                        const int32_t x = static_cast<int32_t>(static_cast<int64_t>(d));
                        std::memcpy(at, &x, 4);
                    }
                }
                args_[i] = KernelArg::buffer(static_cast<const void*>(bytes_[i].data()), bytes_[i].size());
            } else {
                ev::throwTypeError(what + ": '" + p.name + "' takes " +
                                   (p.role == ParamRole::Struct ? "a plain object or typed array of its bytes"
                                                                : "an array of numbers"));
            }
            ++i;
        }
    }

    std::span<const KernelArg> bind(std::span<const Value> js) {
        for (size_t i : stores_) {
            const auto info = ev::typedArrayInfo(at(js, i));
            args_[i] = KernelArg::buffer(static_cast<void*>(info.data), info.byteLength);
        }
        return args_;
    }

    std::span<const KernelArg> gpuArgs() const { return args_; }
    const std::vector<std::shared_ptr<GpuBuffer>>& buffers() const { return buffers_; }
    const std::vector<std::shared_ptr<GpuBuffer>>& writeBuffers() const { return write_buffers_; }
    const std::vector<RecordedScalarRef>& graphScalars() const { return graph_scalars_; }
    void finishCpu() const {
        for (const auto& b : write_buffers_) b->markHostWritten();
    }
    void finishGpu() const {
        for (const auto& b : write_buffers_) b->markGpuWritten();
    }

private:
    // The i-th passed argument: positional, or resolved from named arguments
    // (held, since the young generation moves).
    Value at(std::span<const Value> js, size_t i) const { return named_.empty() ? js[i] : named_[i].get(); }

    std::vector<ev::Persistent> named_;
    std::vector<KernelArg> args_;
    std::vector<std::shared_ptr<GpuBuffer>> buffers_;
    std::vector<std::shared_ptr<GpuBuffer>> write_buffers_;
    std::vector<RecordedScalarRef> graph_scalars_;
    std::vector<size_t> stores_;
    std::vector<std::vector<uint8_t>> bytes_;
};

void recordGraphDispatch(Value kernelValue,
                         const KernelHandle& h,
                         std::shared_ptr<GpuLaunch> launch,
                         std::shared_ptr<GpuBuffer> counts,
                         size_t countsOffset,
                         const std::vector<std::shared_ptr<GpuBuffer>>& buffers,
                         const std::vector<std::shared_ptr<GpuBuffer>>& writeBuffers,
                         const std::vector<RecordedScalarRef>& scalarRefs);
void recordGraphWrite(std::shared_ptr<GpuBuffer> dst, size_t byteOffset, const uint8_t* data, size_t n);

struct HeldArgs {
    explicit HeldArgs(std::span<const Value> js) {
        held.reserve(js.size());
        for (Value v : js) held.emplace_back(v);
    }
    std::vector<Value> current() const {
        std::vector<Value> out;
        out.reserve(held.size());
        for (const auto& p : held) out.push_back(p.get());
        return out;
    }
    std::vector<ev::Persistent> held;
};

Value decodeLeaves(const CompiledKernel& k, const uint8_t* raw);
GridShape shapeArg(Value v, const CompiledKernel& k, const std::string& what);
// The Error a failed compile throws (its message and `.diagnostics`).
Value makeCompileError(const CompileResult& r);
[[noreturn]] void throwCompileError(const CompileResult& r);
// bro.kernel.compile(source, opts).
Value js_compile(Value self, std::span<const Value> args);
// A KernelModule object over `result`, in the current realm.
Value makeModuleValue(std::shared_ptr<const CompileResult> result);

// --- Compiling off the page thread (api_async.cpp) ---------------------------
//
// runCompileWork runs `work` on a worker thread while this thread waits in
// steps of its wait pump's interval, calling the pump between steps and
// answering the worker's module requests (the JS resolver runs here, never on
// the worker); inline when this thread has no pump, or is itself a worker.
// `work` touches no JS value or realm: it compiles. A JS resolver that throws
// is not asked again (the worker's requests answer nothing), and its exception
// is rethrown here once the worker is done.
void runCompileWork(const std::function<void()>& work);

// `compile()` (a CompileResult) through runCompileWork.
template <typename F>
std::shared_ptr<CompileResult> compileOff(F&& compile) {
    std::shared_ptr<CompileResult> out;
    runCompileWork([&] { out = std::make_shared<CompileResult>(compile()); });
    return out;
}

// On a compile worker: the module source as this thread's owner would resolve
// it (the global tables here, the JS resolver there).
bool onCompileWorker();
std::optional<std::string> workerResolve(std::string_view name);
// On a compile worker, the CPU builds of `r`'s @cpu kernels begun on a thread
// of their own, so the compile does not wait for them and their first run on
// the page thread finds them made or waits for them pumped (ensureCpuBuilt).
void prebuildCpuOnlyKernels(const CompileResult& r);
// Waits (pumped, as a compile does) for `k`'s CPU build, making it if no
// thread has begun it.
void ensureCpuBuilt(const CompiledKernel& k);
// module.cpuReady(): a promise settled (settleAsyncCompiles) once `r`'s @cpu
// kernels' CPU builds are made, begun now if none was.
Value cpuReadyPromise(const CompileResult& r);
// kernel.cpuReady(): the same for `k` alone, whichever it was built for.
Value cpuReadyPromise(const CompiledKernel& k);

// The module tables (api_modules.cpp). resolveFromTables reads the registered
// and resolved modules (and the host's with `withHostModules`) with no JS;
// resolveWithJs is resolveRegisteredModule on the owning thread, a resolver's
// throw left in `thrown` (`threw`) rather than raised.
bool threadHasJsResolver();
std::optional<std::string> resolveFromTables(std::string_view name, bool withHostModules);
std::optional<std::string> resolveWithJs(std::string_view name, ev::Persistent& thrown, bool& threw);
void registerModulesInto(Compiler& compiler);
void registerNamedModuleSource(std::string_view name, std::string source);
void decorateModuleRegistry(ev::ObjectBuilder& b);   // resolve, registerModule, clearModules
void decorateAsync(ev::ObjectBuilder& b);            // compileAsync
void installAsyncRealmHook();

void decorateFnClass(ev::ObjectBuilder& b);
void decorateModuleExtras(ev::ObjectBuilder& b);
void decorateKernelExtras(ev::ObjectBuilder& b);
void decorateBroKernelExtras(ev::ObjectBuilder& b);
void decorateReload(ev::ObjectBuilder& b);   // bro.kernel.reload (api_reload.cpp)
void decorateKernelDiagExtras(ev::ObjectBuilder& b);
void decorateModuleDiagExtras(ev::ObjectBuilder& b);
void decorateBroKernelDiagExtras(ev::ObjectBuilder& b);

// Dual-residency buffers & structView (api_buffer.cpp) and plain-object packing (api_struct_pack.cpp).
Value js_createBuffer(Value self, std::span<const Value> args);
void installBufferClasses();
void decorateBufferExtras(ev::ObjectBuilder& b);
Value js_moduleStructView(Value self, std::span<const Value> args);
bool packJsStructValue(const TypeRegistry& types, const Type& type, Value v,
                       uint8_t* dst, size_t dstBytes, const std::string& ctx, std::string& err);

// Zero-alloc fast CPU eval, bound closures & Bronze native export (api_fast.cpp, api_bind.cpp).
inline bool isPointEvalKernel(const CompiledKernel& k) {
    if (k.uses_grid_coords) return false;
    if (k.grid_dim == 0) return true;
    if (!k.has_return_value()) return false;
    for (const auto& p : k.params) {
        if (p.role == ParamRole::Stencil) return false;
    }
    return true;
}

struct FastEvalPlan;
const std::atomic<uint64_t>& reloadEpochCounter();
uint64_t currentReloadEpoch();
void bumpReloadEpoch();
bool tryFastEval(KernelHandle& h, std::span<const Value> args, Value& out);
bool tryFastEvalKernel(const CompiledKernel& k, std::shared_ptr<FastEvalPlan>& planSlot,
                       std::span<const Value> args, Value& out);
std::shared_ptr<FastEvalPlan> buildFastEvalPlan(const CompiledKernel& k);
bool fastPlanIsEligible(const FastEvalPlan& plan);
size_t fastPlanParamCount(const FastEvalPlan& plan);
bool packFastArgIntoSlots(const FastEvalPlan& plan, size_t argIdx, Value v, uint64_t* slots,
                          std::shared_ptr<GpuBuffer>* outWritableBuf, bool* outIsPinnedBuffer = nullptr);
Value evalFastPlanSlots(const FastEvalPlan& plan, const CompiledKernel& k, uint64_t* slots);
bool isFastScalarParam(const FastEvalPlan& plan, size_t argIdx);
bool fastParamScalarCoord(const FastEvalPlan& plan, size_t argIdx);
bool fastPlanHasScalarReturn(const FastEvalPlan& plan);
size_t fastPlanTotalSlots(const FastEvalPlan& plan);
bool fastParamStoreInfo(const FastEvalPlan& plan, size_t argIdx, uint32_t& outElemBytes,
                        uint32_t& outSlotOffset, bool& outWritable);
void packFastCoordDouble(const FastEvalPlan& plan, size_t argIdx, double coord, uint64_t* slots) noexcept;
double evalFastPlanToDouble(const FastEvalPlan& plan, const CompiledKernel& k, uint64_t* slots) noexcept;
const void* fastEmptyStorePtr() noexcept;
Value js_kernelExportNative(Value self, std::span<const Value> args);
bool exportKernelAsBronzeNative(const CompiledKernel& k, std::string_view jsPath, std::string* err);
// Registers `fn` as the native `jsPath`, and puts a function of that name on
// the object the path leads to, where there is one without it.
bool registerExport(std::string_view jsPath, void* fn, const ev::NativeSignature& sig,
                    const ev::NativeMirSpec* mir, std::string* err);

bool structViewFieldMeta(Value self, std::string_view fieldName, uint32_t& outStride,
                         uint32_t& outOffset, ScalarKind& outScalar, std::string* err);
Value evalResolvedKernel(KernelHandle& h, std::span<const Value> args, const char* what);
Value runResolvedKernel(KernelHandle& h, std::span<const Value> args);
Value evalFnWithArgs(Value self, std::span<const Value> args);
std::shared_ptr<const CompiledKernel> unwrapFnPointKernelShared(Value self);
// The module a KernelFn came from (null: none).
std::shared_ptr<ModuleCell> fnOwnerCell(Value self);
void decorateBind(ev::ObjectBuilder& b, bool isFn);
void decorateStructViewBind(ev::ObjectBuilder& b);
Value makeTypedArrayFromVec(std::shared_ptr<std::vector<uint8_t>> vec,
                            size_t byteLength,
                            bronze::ElementKind ek,
                            uint32_t elemBytes);
bool typedArrayKindForCtor(Value ctor, bronze::ElementKind& outKind, uint32_t& outBytes);
const std::shared_ptr<std::vector<uint8_t>>* hostBackingOf(GpuBuffer* b);
void decorateBufferBatch(ev::ObjectBuilder& b);
void decorateBroKernelBatch(ev::ObjectBuilder& b);
void settleAsyncReadbacks(bool waitAll);

// Runtime @knobs & knobGrad (api_knobs.cpp, helpers from api.cpp/api_fn.cpp).
std::unordered_map<std::string, ConstValue> parseKnobOverrides(Value obj, const std::string& what);
Value makeKernelValue(std::shared_ptr<ModuleCell> cell, const std::string& kernel_name, const char* what);
Value makeFnValueFromResult(std::shared_ptr<ModuleCell> cell,
                            std::shared_ptr<const CompileResult> res,
                            const std::string& fn_name);
Value js_kernelSetKnobs(Value self, std::span<const Value> args);
Value js_moduleSetKnobs(Value self, std::span<const Value> args);
Value js_moduleKnobGrad(Value self, std::span<const Value> args);
Value js_moduleKnobGradGrid(Value self, std::span<const Value> args);
Value js_moduleVjp(Value self, std::span<const Value> args);
Value js_moduleVerifyAd(Value self, std::span<const Value> args);
Value js_moduleFuse(Value self, std::span<const Value> args);
Value js_moduleMirHvp(Value self, std::span<const Value> args);
void syncKernelTelemetry(KernelHandle& h, bool gpu);
void finishKernelTelemetry(KernelHandle& h, bool gpu);
void decorateKernelTargetExtras(ev::ObjectBuilder& b);
// Kernel.prove / KernelFn.prove: the options in args[0], the report as an object.
Value proveKernelValue(const CompiledKernel& kernel, std::span<const Value> args);
Value buildProveReportJs(const KernelProveReport& rep);
// `extraKeys`: what the caller reads from the same object beyond prove's own options.
bool parseProveOptionsJs(Value optsVal, KernelProveOptions& opts, const char* fnName,
                         std::initializer_list<std::string_view> extraKeys = {});
std::vector<std::string> objectKeys(Value obj);
// Throws a TypeError naming the first key of `opts` that `fnName` does not read and the ones
// it does. Anything but an object passes.
void checkOptionKeys(Value opts, std::initializer_list<std::string_view> known, const char* fnName,
                     std::initializer_list<std::string_view> alsoKnown = {});
Value js_moduleRepairKnobs(Value self, std::span<const Value> args);
// Registered and resolved modules of these names take the new sources.
void updateRegisteredSources(const std::unordered_map<std::string, std::string>& sources);
void configureCompilerModulesAndOptions(
    std::span<const Value> args,
    Compiler& compiler,
    std::string& file,
    CompileOptions& compile_opts);

} // namespace brokernel::api
