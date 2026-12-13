#include "api_internal.h"
#include "embed/embed_native.h"

#include <brass/codegen/kernel_jit.hpp>
#include <brass/mir/builder.hpp>
#include <brass/mir/module.hpp>
#include <brass/target/host_cpu.hpp>

#include <algorithm>
#include <atomic>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace brokernel::api {

namespace {

struct BoundSlot {
    bool pinned = false;
    ev::Persistent value;
};

struct BoundClosure {
    bool is_fn = false;
    ev::Persistent target;
    std::vector<BoundSlot> slots;
    size_t placeholder_count = 0;

    // Cached fast-eval state (re-initialized when target kernel changes).
    const CompiledKernel* fast_kernel = nullptr;
    std::shared_ptr<FastEvalPlan> fast_plan;
    bool fast_checked = false;
    bool fast_eligible = false;
    uint64_t pinned_slots[32]{};
    bool has_cached_slot[16]{};
    std::shared_ptr<GpuBuffer> pinned_writable_bufs[16];

    // Cached SIMD point-batch state for boundFn.evalBatch(coords, out?).
    bool batch_checked = false;
    uint32_t batch_arity = 0;
    uint32_t batch_lanes = 1;
    size_t batch_coord_passed[3]{0, 0, 0};
    CompiledKernel::PointBatchFn batch_fn = nullptr;
};

uint32_t kernelParamIndexForPassed(const CompiledKernel& k, size_t passedIdx) {
    size_t seen = 0;
    for (size_t i = 0; i < k.params.size(); ++i) {
        if (!isPassed(k.params[i])) continue;
        if (seen == passedIdx) return static_cast<uint32_t>(i);
        ++seen;
    }
    return UINT32_MAX;
}

std::mutex g_fieldExportMu;
std::vector<brass::codegen::KernelFunction> g_fieldExportTrampolines;

std::mutex g_boundRegistryMu;
std::unordered_map<uint64_t, std::weak_ptr<BoundClosure>> g_boundRegistry;
std::atomic<uint64_t> g_nextBoundId{1};

uint64_t registerBoundClosure(const std::shared_ptr<BoundClosure>& closure) {
    const uint64_t id = g_nextBoundId.fetch_add(1, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lk(g_boundRegistryMu);
    if ((id & 255u) == 0u) {
        for (auto it = g_boundRegistry.begin(); it != g_boundRegistry.end();) {
            if (it->second.expired()) it = g_boundRegistry.erase(it);
            else ++it;
        }
    }
    g_boundRegistry.emplace(id, closure);
    return id;
}

std::shared_ptr<BoundClosure> lookupBoundClosure(Value v) {
    if (!ev::isObject(v) && !ev::isFunction(v)) return nullptr;
    Value idV = ev::getProperty(v, "__bkBoundId");
    if (!ev::isNumber(idV)) return nullptr;
    const double d = ev::toDouble(idV);
    if (!(d >= 1.0)) return nullptr;
    const uint64_t id = static_cast<uint64_t>(d);
    std::lock_guard<std::mutex> lk(g_boundRegistryMu);
    auto it = g_boundRegistry.find(id);
    return it != g_boundRegistry.end() ? it->second.lock() : nullptr;
}

void refreshFastBoundPlan(BoundClosure& closure, const CompiledKernel* k) {
    if (closure.fast_kernel == k && closure.fast_checked) return;
    closure.fast_kernel = k;
    closure.fast_checked = true;
    closure.fast_eligible = false;
    closure.fast_plan.reset();
    closure.batch_checked = false;
    closure.batch_arity = 0;
    closure.batch_lanes = 1;
    closure.batch_fn = nullptr;
    for (size_t i = 0; i < 16; ++i) {
        closure.has_cached_slot[i] = false;
        closure.pinned_writable_bufs[i].reset();
    }
    if (!k || k->uses_grid_coords || !k->cpu_built()) return;
    closure.fast_plan = buildFastEvalPlan(*k);
    if (!closure.fast_plan || !fastPlanIsEligible(*closure.fast_plan)) return;

    const size_t nparams = fastPlanParamCount(*closure.fast_plan);
    if (closure.slots.size() > nparams) return;

    for (size_t i = 0; i < closure.slots.size(); ++i) {
        if (!closure.slots[i].pinned) continue;
        std::shared_ptr<GpuBuffer> wbuf;
        bool isPinnedBuf = false;
        if (!packFastArgIntoSlots(*closure.fast_plan, i, closure.slots[i].value.get(),
                                  closure.pinned_slots, &wbuf, &isPinnedBuf)) {
            return;
        }
        // Cache pinned scalar slots and pinned KernelBuffer (external heap storage);
        // TypedArray pointers are re-queried on each invocation in case of backing shifts.
        if (isFastScalarParam(*closure.fast_plan, i) || isPinnedBuf) {
            closure.has_cached_slot[i] = true;
            closure.pinned_writable_bufs[i] = std::move(wbuf);
        }
    }
    closure.fast_eligible = true;
}

bool evalFastBound(BoundClosure& closure, const CompiledKernel* k, std::span<const Value> callArgs, Value& out) {
    if (!closure.fast_eligible || !closure.fast_plan || closure.fast_kernel != k) {
        refreshFastBoundPlan(closure, k);
        if (!closure.fast_eligible) return false;
    }
    const FastEvalPlan& plan = *closure.fast_plan;
    const size_t nparams = fastPlanParamCount(plan);
    const size_t trailing = nparams > closure.slots.size() ? nparams - closure.slots.size() : 0;
    if (callArgs.size() != closure.placeholder_count + trailing) return false;

    uint64_t slots[32]{};
    std::shared_ptr<GpuBuffer> dirtyBufs[16];
    std::memcpy(slots, closure.pinned_slots, sizeof(slots));

    size_t callIdx = 0;
    for (size_t i = 0; i < closure.slots.size(); ++i) {
        if (!closure.slots[i].pinned) {
            if (!packFastArgIntoSlots(plan, i, callArgs[callIdx++], slots, &dirtyBufs[i])) {
                return false;
            }
        } else if (!closure.has_cached_slot[i]) {
            if (!packFastArgIntoSlots(plan, i, closure.slots[i].value.get(), slots, &dirtyBufs[i])) {
                return false;
            }
        } else if (closure.pinned_writable_bufs[i]) {
            dirtyBufs[i] = closure.pinned_writable_bufs[i];
        }
    }
    for (size_t i = closure.slots.size(); i < nparams; ++i) {
        if (!packFastArgIntoSlots(plan, i, callArgs[callIdx++], slots, &dirtyBufs[i])) {
            return false;
        }
    }

    out = evalFastPlanSlots(plan, *k, slots);
    for (size_t i = 0; i < nparams; ++i) {
        if (dirtyBufs[i]) dirtyBufs[i]->markHostWritten();
    }
    return true;
}

Value invokeBound(BoundClosure& closure, std::span<const Value> callArgs) {
    if (closure.is_fn) {
        auto sp = unwrapFnPointKernelShared(closure.target.get());
        if (!sp) return ev::throwTypeError("KernelFn.bind: target KernelFn is invalid");
        if (!sp->uses_grid_coords && !sp->cpu_built()) ensureCpuBuilt(*sp);
        Value fastOut;
        if (evalFastBound(closure, sp.get(), callArgs, fastOut)) {
            return fastOut;
        }
        std::vector<Value> merged;
        merged.reserve(closure.slots.size() + callArgs.size());
        size_t ci = 0;
        for (const auto& s : closure.slots) {
            if (s.pinned) {
                merged.push_back(s.value.get());
            } else {
                if (ci >= callArgs.size()) {
                    return ev::throwRangeError("KernelFn.bind: missing call argument for unbound slot");
                }
                merged.push_back(callArgs[ci++]);
            }
        }
        while (ci < callArgs.size()) merged.push_back(callArgs[ci++]);
        return evalFnWithArgs(closure.target.get(), merged);
    }

    KernelHandle* kh = kernelHandle(closure.target.get());
    if (!kh || !kh->kernel) return ev::throwTypeError("Kernel.bind: target Kernel is invalid");
    const CompiledKernel* k = kh->kernel.get();
    if (isPointEvalKernel(*k)) {
        if (!k->cpu_built()) ensureCpuBuilt(*k);
        Value fastOut;
        if (evalFastBound(closure, k, callArgs, fastOut)) {
            return fastOut;
        }
    }

    std::vector<Value> merged;
    merged.reserve(closure.slots.size() + callArgs.size());
    size_t ci = 0;
    for (const auto& s : closure.slots) {
        if (s.pinned) {
            merged.push_back(s.value.get());
        } else {
            if (ci >= callArgs.size()) {
                return ev::throwRangeError("Kernel.bind: missing call argument for unbound slot");
            }
            merged.push_back(callArgs[ci++]);
        }
    }
    while (ci < callArgs.size()) merged.push_back(callArgs[ci++]);
    if (!isPointEvalKernel(*k)) return runResolvedKernel(*kh, merged);
    return evalResolvedKernel(*kh, merged, "Kernel.bind");
}

void ensureBoundBatchPlan(BoundClosure& closure, const CompiledKernel* k) {
    if (!closure.fast_eligible || !closure.fast_plan || closure.fast_kernel != k) {
        refreshFastBoundPlan(closure, k);
    }
    if (closure.batch_checked) return;
    closure.batch_checked = true;
    if (!closure.fast_eligible || !closure.fast_plan || !fastPlanHasScalarReturn(*closure.fast_plan)) return;

    const FastEvalPlan& plan = *closure.fast_plan;
    const size_t nparams = fastPlanParamCount(plan);
    uint32_t arity = 0;
    uint32_t kernelCoords[3]{0, 0, 0};
    for (size_t i = 0; i < nparams; ++i) {
        const bool isPinned = (i < closure.slots.size()) && closure.slots[i].pinned;
        if (isPinned) continue;
        if (!fastParamScalarCoord(plan, i) || arity >= 3) return;
        const uint32_t ki = kernelParamIndexForPassed(*k, i);
        if (ki == UINT32_MAX) return;
        closure.batch_coord_passed[arity] = i;
        kernelCoords[arity] = ki;
        ++arity;
    }
    if (arity != 2 && arity != 3) return;
    closure.batch_arity = arity;
    k->ensure_cpu_point_batch(arity, kernelCoords, closure.batch_fn, closure.batch_lanes, nullptr);
}

Value evalBoundBatch(BoundClosure& closure, std::span<const Value> args) {
    if (args.empty() || !ev::isTypedArray(args[0])) {
        return ev::throwTypeError("boundKernel.evalBatch: expected Float64Array or Float32Array coords");
    }
    const CompiledKernel* k = nullptr;
    if (closure.is_fn) {
        auto sp = unwrapFnPointKernelShared(closure.target.get());
        if (!sp) return ev::throwTypeError("boundKernel.evalBatch: target KernelFn is invalid");
        if (!sp->uses_grid_coords && !sp->cpu_built()) ensureCpuBuilt(*sp);
        k = sp.get();
        ensureBoundBatchPlan(closure, k);
    } else {
        KernelHandle* kh = kernelHandle(closure.target.get());
        if (!kh || !kh->kernel) return ev::throwTypeError("boundKernel.evalBatch: target Kernel is invalid");
        k = kh->kernel.get();
        if (!isPointEvalKernel(*k)) {
            return ev::throwTypeError("boundKernel.evalBatch: target kernel must be a point kernel");
        }
        if (!k->cpu_built()) ensureCpuBuilt(*k);
        ensureBoundBatchPlan(closure, k);
    }

    if (!closure.fast_eligible || !closure.fast_plan || (closure.batch_arity != 2 && closure.batch_arity != 3)) {
        return ev::throwTypeError("boundKernel.evalBatch: bound kernel must have 2 or 3 unbound scalar coordinates and return a scalar");
    }

    const auto inInfo = ev::typedArrayInfo(args[0]);
    const bool inF64 = (inInfo.elementKind == ev::elements::Float64);
    const bool inF32 = (inInfo.elementKind == ev::elements::Float32);
    if (!inF64 && !inF32) {
        return ev::throwTypeError("boundKernel.evalBatch: coords must be Float64Array or Float32Array");
    }
    const size_t inElemBytes = inF64 ? 8u : 4u;
    const size_t inElems = inInfo.byteLength / inElemBytes;
    const uint32_t arity = closure.batch_arity;
    if (inElems % arity != 0) {
        return ev::throwRangeError("boundKernel.evalBatch: coords length must be a multiple of " + std::to_string(arity));
    }
    const size_t count = inElems / arity;

    ev::Persistent outVal;
    if (args.size() > 1 && !ev::isUndefined(args[1])) {
        if (!ev::isTypedArray(args[1])) {
            return ev::throwTypeError("boundKernel.evalBatch: out must be Float64Array or Float32Array");
        }
        outVal.set(args[1]);
    } else {
        outVal.set(ev::createTypedArray(ev::elements::Float64, static_cast<uint32_t>(count)));
    }
    const auto outInfo = ev::typedArrayInfo(outVal.get());
    const bool outF64 = (outInfo.elementKind == ev::elements::Float64);
    const bool outF32 = (outInfo.elementKind == ev::elements::Float32);
    if (!outF64 && !outF32) {
        return ev::throwTypeError("boundKernel.evalBatch: out must be Float64Array or Float32Array");
    }
    const size_t outCap = outInfo.byteLength / (outF64 ? 8u : 4u);
    if (outCap < count) {
        return ev::throwRangeError("boundKernel.evalBatch: out typed array too small");
    }
    if (count == 0) return outVal.get();

    const FastEvalPlan& plan = *closure.fast_plan;
    const size_t nparams = fastPlanParamCount(plan);
    uint64_t slots[32]{};
    std::shared_ptr<GpuBuffer> dirtyBufs[16];
    std::memcpy(slots, closure.pinned_slots, sizeof(slots));
    for (size_t i = 0; i < closure.slots.size(); ++i) {
        if (!closure.slots[i].pinned) continue;
        if (!closure.has_cached_slot[i]) {
            if (!packFastArgIntoSlots(plan, i, closure.slots[i].value.get(), slots, &dirtyBufs[i])) {
                return ev::throwTypeError("boundKernel.evalBatch: failed to pack bound argument");
            }
        } else if (closure.pinned_writable_bufs[i]) {
            dirtyBufs[i] = closure.pinned_writable_bufs[i];
        }
    }
    if (!k->runtime_knobs.empty()) {
        slots[fastPlanTotalSlots(plan)] = reinterpret_cast<uint64_t>(k->runtime_knob_data());
    }

    // Re-query typed array pointers after potential allocation of outVal.
    const auto inNow = ev::typedArrayInfo(args[0]);
    const auto outNow = ev::typedArrayInfo(outVal.get());

    std::vector<double> tmpIn;
    const double* coordsPtr = nullptr;
    if (inF64) {
        coordsPtr = reinterpret_cast<const double*>(inNow.data);
    } else {
        tmpIn.resize(inElems);
        const auto* src = reinterpret_cast<const float*>(inNow.data);
        for (size_t i = 0; i < inElems; ++i) tmpIn[i] = static_cast<double>(src[i]);
        coordsPtr = tmpIn.data();
    }

    std::vector<double> tmpOut;
    double* dstPtr = nullptr;
    if (outF64) {
        dstPtr = reinterpret_cast<double*>(outNow.data);
    } else {
        tmpOut.resize(count);
        dstPtr = tmpOut.data();
    }

    if (closure.batch_fn) {
        closure.batch_fn(slots, coordsPtr, static_cast<int32_t>(count), dstPtr);
    } else {
        for (size_t i = 0; i < count; ++i) {
            for (uint32_t c = 0; c < arity; ++c) {
                packFastCoordDouble(plan, closure.batch_coord_passed[c], coordsPtr[i * arity + c], slots);
            }
            dstPtr[i] = evalFastPlanToDouble(plan, *k, slots);
        }
    }

    if (outF32) {
        auto* dst32 = reinterpret_cast<float*>(outNow.data);
        for (size_t i = 0; i < count; ++i) dst32[i] = static_cast<float>(dstPtr[i]);
    }
    for (size_t i = 0; i < nparams; ++i) {
        if (dirtyBufs[i]) dirtyBufs[i]->markHostWritten();
    }
    return outVal.get();
}

Value makeBoundFunction(bool isFn, Value target, std::span<const Value> boundArgs) {
    if (isFn) {
        if (!unwrapFnPointKernelShared(target)) {
            return ev::throwTypeError("KernelFn.bind: invalid receiver");
        }
    } else {
        if (!kernelHandle(target)) {
            return ev::throwTypeError("Kernel.bind: invalid receiver");
        }
    }

    // bind({ name: value, ... }): the parameters named are pinned and every
    // other passed parameter is a hole, filled in order by the call's arguments.
    std::vector<ev::Persistent> namedHeld;
    std::vector<Value> namedArgs;
    {
        std::shared_ptr<const CompiledKernel> sp;
        const CompiledKernel* k = nullptr;
        if (isFn) {
            sp = unwrapFnPointKernelShared(target);
            k = sp.get();
        } else if (KernelHandle* kh = kernelHandle(target)) {
            k = kh->kernel.get();
        }
        if (k && isNamedArgs(*k, boundArgs)) {
            resolveNamedArgs(*k, boundArgs[0], isFn ? "KernelFn.bind" : "Kernel.bind", /*allowMissing=*/true,
                             namedHeld);
            namedArgs.reserve(namedHeld.size());
            for (const auto& p : namedHeld) namedArgs.push_back(p.get());
            boundArgs = namedArgs;
        }
    }

    auto closure = std::make_shared<BoundClosure>();
    closure->is_fn = isFn;
    closure->target.set(target);
    closure->slots.resize(boundArgs.size());
    for (size_t i = 0; i < boundArgs.size(); ++i) {
        if (ev::isUndefined(boundArgs[i])) {
            closure->slots[i].pinned = false;
            ++closure->placeholder_count;
        } else {
            closure->slots[i].pinned = true;
            closure->slots[i].value.set(boundArgs[i]);
        }
    }

    uint32_t arity = static_cast<uint32_t>(closure->placeholder_count);
    const uint64_t boundId = registerBoundClosure(closure);
    ev::Persistent fnVal(ev::makeFunction(
        [closure](Value, std::span<const Value> callArgs) -> Value {
            return invokeBound(*closure, callArgs);
        },
        arity,
        isFn ? "boundKernelFn" : "boundKernel"));
    ev::Persistent evalBatchFn(ev::makeFunction(
        [closure](Value, std::span<const Value> callArgs) -> Value {
            return evalBoundBatch(*closure, callArgs);
        },
        2,
        "evalBatch"));
    // simdLanes(): the lanes evalBatch's evaluator computes at once (8 or 4
    // on AVX2 / NEON; 1: the kernel did not vectorize and runs one point at
    // a time; 0: no batch evaluator for it).
    ev::Persistent lanesFn(ev::makeFunction(
        [closure](Value, std::span<const Value>) -> Value {
            const CompiledKernel* k = nullptr;
            std::shared_ptr<const CompiledKernel> sp;
            if (closure->is_fn) {
                sp = unwrapFnPointKernelShared(closure->target.get());
                if (sp && !sp->uses_grid_coords && !sp->cpu_built()) ensureCpuBuilt(*sp);
                k = sp.get();
            } else if (KernelHandle* kh = kernelHandle(closure->target.get())) {
                k = kh->kernel.get();
                if (k && isPointEvalKernel(*k) && !k->cpu_built()) ensureCpuBuilt(*k);
            }
            if (!k) return ev::fromDouble(0);
            ensureBoundBatchPlan(*closure, k);
            return ev::fromDouble(closure->batch_fn ? static_cast<double>(closure->batch_lanes) : 0.0);
        },
        0,
        "simdLanes"));
    fnVal.set(ev::setProperty(fnVal.get(), "__bkBoundId", ev::fromDouble(static_cast<double>(boundId))));
    fnVal.set(ev::setProperty(fnVal.get(), "evalBatch", evalBatchFn.get()));
    fnVal.set(ev::setProperty(fnVal.get(), "simdLanes", lanesFn.get()));
    return fnVal.get();
}

Value js_structViewExportFieldNative(Value self, std::span<const Value> args) {
    if (args.size() < 2 || !ev::isString(args[0]) || !ev::isString(args[1])) {
        return ev::throwTypeError(
            "StructView.exportFieldNative: requires (fieldName, jsPath[, arrayType])");
    }
    const std::string fieldName = ev::toUtf8(args[0]);
    const std::string jsPath = ev::toUtf8(args[1]);
    std::string arrayType = "u8[]";
    if (args.size() >= 3 && !ev::isUndefined(args[2])) {
        if (!ev::isString(args[2])) {
            return ev::throwTypeError("StructView.exportFieldNative: arrayType must be 'u8[]' or 'f32[]'");
        }
        arrayType = ev::toUtf8(args[2]);
    }

    uint32_t byteStride = 0;
    uint32_t byteOffset = 0;
    ScalarKind sk = ScalarKind::Void;
    std::string err;
    if (!structViewFieldMeta(self, fieldName, byteStride, byteOffset, sk, &err)) {
        return ev::throwError("StructView.exportFieldNative: " + err);
    }

    uint32_t unitBytes = 1;
    if (arrayType == "u8[]") {
        unitBytes = 1;
    } else if (arrayType == "f32[]") {
        if (byteStride % 4 != 0 || byteOffset % 4 != 0) {
            return ev::throwError(
                "StructView.exportFieldNative: 'f32[]' requires 4-byte aligned stride and field offset");
        }
        unitBytes = 4;
    } else {
        return ev::throwTypeError(
            "StructView.exportFieldNative: arrayType must be 'u8[]' or 'f32[]'");
    }

    const char* retName = nullptr;
    brass::Type mirRet = brass::Type::void_type();
    uint32_t fieldBytes = 0;
    switch (sk) {
        case ScalarKind::F32:  retName = "f64"; mirRet = brass::Type::f64(); fieldBytes = 4; break;
        case ScalarKind::F64:  retName = "f64"; mirRet = brass::Type::f64(); fieldBytes = 8; break;
        case ScalarKind::DF32: retName = "f64"; mirRet = brass::Type::f64(); fieldBytes = 8; break;
        case ScalarKind::I32:
        case ScalarKind::U32:
        case ScalarKind::Bool: retName = "i32"; mirRet = brass::Type::i32(); fieldBytes = 4; break;
        default:
            return ev::throwError(
                "StructView.exportFieldNative: field '" + fieldName + "' must be a scalar or df32");
    }

    auto mirMod = std::make_shared<brass::Module>("brokernel_struct_field_" + fieldName);
    const std::string entryName = "__bk_field_" + fieldName;
    brass::Function* fn = mirMod->create_function(
        entryName, mirRet, {brass::Type::i64(), brass::Type::i32(), brass::Type::i32()});
    brass::Builder b(*mirMod);
    b.set_function(fn);

    brass::BasicBlock* entry = b.append_block("entry");
    brass::BasicBlock* okBb = b.append_block("ok");
    brass::BasicBlock* oobBb = b.append_block("oob");

    brass::Value* ptr = b.add_block_param(entry, brass::Type::i64());
    brass::Value* taLen = b.add_block_param(entry, brass::Type::i32());
    brass::Value* idx = b.add_block_param(entry, brass::Type::i32());

    b.position_at_end(entry);
    brass::Value* nonNeg = b.build_sge(idx, b.build_iconst_i32(0));
    brass::Value* idx64 = b.build_zext_i64(idx);
    brass::Value* totalBytes64 = (unitBytes == 1)
                                     ? b.build_zext_i64(taLen)
                                     : b.build_mul(b.build_zext_i64(taLen), b.build_iconst_i64(unitBytes));
    brass::Value* baseOff = b.build_mul(idx64, b.build_iconst_i64(byteStride));
    brass::Value* fieldOff = b.build_add(baseOff, b.build_iconst_i64(byteOffset));
    brass::Value* endOff = b.build_add(fieldOff, b.build_iconst_i64(fieldBytes));
    brass::Value* inBounds = b.build_and(nonNeg, b.build_ule(endOff, totalBytes64));
    b.build_br_if(inBounds, okBb, oobBb);

    b.position_at_end(okBb);
    brass::Value* addr = b.build_add(ptr, fieldOff);
    brass::Value* val = nullptr;
    switch (sk) {
        case ScalarKind::F32:
            val = b.build_fpext_f64_f32(b.build_load(brass::Type::f32(), addr, 0));
            break;
        case ScalarKind::F64:
            val = b.build_load(brass::Type::f64(), addr, 0);
            break;
        case ScalarKind::DF32: {
            brass::Value* hi = b.build_load(brass::Type::f32(), addr, 0);
            brass::Value* lo = b.build_load(brass::Type::f32(), addr, 4);
            val = b.build_add(b.build_fpext_f64_f32(hi), b.build_fpext_f64_f32(lo));
            break;
        }
        case ScalarKind::Bool:
            val = b.build_ne(b.build_load(brass::Type::i32(), addr, 0), b.build_iconst_i32(0));
            break;
        default:
            val = b.build_load(brass::Type::i32(), addr, 0);
            break;
    }
    b.build_ret(val);

    b.position_at_end(oobBb);
    if (mirRet == brass::Type::f64()) {
        b.build_ret(b.build_fconst_f64(0.0));
    } else {
        b.build_ret(b.build_iconst_i32(0));
    }
    fn->rebuild_cfg_predecessors();

    brass::codegen::KernelOptions jitOpts;
    jitOpts.opt_level = 1;
    jitOpts.enable_superopt = false;
    jitOpts.enable_smt_guard_elim = false;
    jitOpts.enable_avx2 = brass::host_has_avx2();
    jitOpts.enable_fma = brass::host_has_fma();
    brass::codegen::KernelJit jit(jitOpts);
    brass::codegen::KernelFunction compiled = jit.compile(*fn);
    if (!compiled.is_valid()) {
        return ev::throwError("StructView.exportFieldNative: failed to compile field reader");
    }
    void* raw = compiled.entry_point();
    {
        std::lock_guard<std::mutex> lk(g_fieldExportMu);
        g_fieldExportTrampolines.push_back(std::move(compiled));
    }

    ev::NativeSignature sig;
    sig.returnType = retName;
    sig.paramTypes = {arrayType, "i32"};

    ev::NativeMirSpec spec;
    spec.mirModule = mirMod;
    spec.mirFunction = entryName;
    spec.epochPtr = &reloadEpochCounter();
    spec.expectedEpoch = currentReloadEpoch();
    spec.maxInlinedInsts = 512;

    if (!ev::registerNativeMir(jsPath, raw, sig, spec, &err)) {
        return ev::throwError("StructView.exportFieldNative: " + err);
    }
    return ev::undefined();
}

class CpuPointSamplerImpl final : public CpuPointSampler {
public:
    std::shared_ptr<const CompileResult> module_result;
    std::shared_ptr<const CompiledKernel> kernel;
    std::shared_ptr<FastEvalPlan> plan;
    uint32_t coord_arity = 0;
    size_t coord_indices[3]{0, 0, 0};
    uint64_t base_slots[32]{};
    std::vector<std::vector<uint8_t>> owned_stores;
    std::vector<uint8_t> knobs;   // the runtime @knobs' values, when made
    uint64_t knob_generation = 0; // and their generation then
    CompiledKernel::PointBatchFn batch_fn = nullptr;
    uint32_t batch_lanes = 1;
    std::shared_ptr<ModuleCell> owner;   // the module the kernel came from
    uint64_t generation = 0;             // the owner's, when made

    uint32_t arity() const noexcept override { return coord_arity; }
    uint32_t simdLanes() const noexcept override { return batch_lanes; }
    bool stale() const noexcept override {
        if (owner && owner->generation != generation) return true;
        return !knobs.empty() && kernel->runtime_knob_generation() != knob_generation;
    }

    double eval2(double x, double z) const noexcept override {
        uint64_t slots[32];
        std::memcpy(slots, base_slots, sizeof(slots));
        packFastCoordDouble(*plan, coord_indices[0], x, slots);
        packFastCoordDouble(*plan, coord_indices[1], z, slots);
        return evalFastPlanToDouble(*plan, *kernel, slots);
    }

    double eval3(double x, double y, double z) const noexcept override {
        uint64_t slots[32];
        std::memcpy(slots, base_slots, sizeof(slots));
        packFastCoordDouble(*plan, coord_indices[0], x, slots);
        packFastCoordDouble(*plan, coord_indices[1], y, slots);
        packFastCoordDouble(*plan, coord_indices[2], z, slots);
        return evalFastPlanToDouble(*plan, *kernel, slots);
    }

    void evalBatch2(const double* xz, size_t count, double* out) const noexcept override {
        if (!xz || !out || count == 0) return;
        if (batch_fn) {
            batch_fn(base_slots, xz, static_cast<int32_t>(count), out);
            return;
        }
        uint64_t slots[32];
        std::memcpy(slots, base_slots, sizeof(slots));
        for (size_t i = 0; i < count; ++i) {
            packFastCoordDouble(*plan, coord_indices[0], xz[2 * i], slots);
            packFastCoordDouble(*plan, coord_indices[1], xz[2 * i + 1], slots);
            out[i] = evalFastPlanToDouble(*plan, *kernel, slots);
        }
    }

    void evalBatch3(const double* xyz, size_t count, double* out) const noexcept override {
        if (!xyz || !out || count == 0) return;
        if (batch_fn) {
            batch_fn(base_slots, xyz, static_cast<int32_t>(count), out);
            return;
        }
        uint64_t slots[32];
        std::memcpy(slots, base_slots, sizeof(slots));
        for (size_t i = 0; i < count; ++i) {
            packFastCoordDouble(*plan, coord_indices[0], xyz[3 * i], slots);
            packFastCoordDouble(*plan, coord_indices[1], xyz[3 * i + 1], slots);
            packFastCoordDouble(*plan, coord_indices[2], xyz[3 * i + 2], slots);
            out[i] = evalFastPlanToDouble(*plan, *kernel, slots);
        }
    }
};

} // namespace

std::shared_ptr<CpuPointSampler> pointSamplerOf(Value kernelOrBound,
                                                std::span<const Value> boundArgs,
                                                std::string* err) {
    auto fail = [&](std::string msg) -> std::shared_ptr<CpuPointSampler> {
        if (err) *err = std::move(msg);
        return nullptr;
    };

    std::shared_ptr<const CompileResult> modRes;
    std::shared_ptr<const CompiledKernel> k;
    std::shared_ptr<ModuleCell> owner;
    std::vector<bool> pinned;
    std::vector<Value> pinnedVals;

    if (auto closure = lookupBoundClosure(kernelOrBound)) {
        if (!boundArgs.empty()) {
            return fail("pointSamplerOf: do not pass extra boundArgs with an already-bound kernel");
        }
        if (closure->is_fn) {
            k = unwrapFnPointKernelShared(closure->target.get());
            owner = fnOwnerCell(closure->target.get());
        } else if (KernelHandle* kh = kernelHandle(closure->target.get())) {
            k = kh->kernel;
            modRes = kh->module_result;
            owner = kh->owner;
        }
        if (!k) return fail("pointSamplerOf: bound target is not a valid Kernel or KernelFn");
        pinned.resize(closure->slots.size(), false);
        pinnedVals.resize(closure->slots.size(), ev::undefined());
        for (size_t i = 0; i < closure->slots.size(); ++i) {
            if (closure->slots[i].pinned) {
                pinned[i] = true;
                pinnedVals[i] = closure->slots[i].value.get();
            }
        }
    } else {
        if (KernelHandle* kh = kernelHandle(kernelOrBound)) {
            k = kh->kernel;
            modRes = kh->module_result;
            owner = kh->owner;
        } else {
            k = unwrapFnPointKernelShared(kernelOrBound);
            owner = fnOwnerCell(kernelOrBound);
        }
        if (!k) return fail("pointSamplerOf: expected a Kernel, KernelFn, or bound kernel");
        pinned.resize(boundArgs.size(), false);
        pinnedVals.resize(boundArgs.size(), ev::undefined());
        for (size_t i = 0; i < boundArgs.size(); ++i) {
            if (!ev::isUndefined(boundArgs[i])) {
                pinned[i] = true;
                pinnedVals[i] = boundArgs[i];
            }
        }
    }

    if (k->uses_grid_coords) {
        return fail("pointSamplerOf: grid kernels are not supported (expected a point kernel)");
    }
    if (!k->cpu_built()) ensureCpuBuilt(*k);
    auto plan = buildFastEvalPlan(*k);
    if (!plan || !fastPlanIsEligible(*plan)) {
        return fail("pointSamplerOf: kernel '" + k->name + "' is not eligible for fast CPU point evaluation");
    }
    if (!fastPlanHasScalarReturn(*plan)) {
        return fail("pointSamplerOf: kernel '" + k->name + "' must return a scalar number");
    }

    const size_t nparams = fastPlanParamCount(*plan);
    if (pinned.size() > nparams) {
        return fail("pointSamplerOf: too many bound arguments for kernel '" + k->name + "'");
    }

    auto sampler = std::make_shared<CpuPointSamplerImpl>();
    sampler->module_result = std::move(modRes);
    sampler->kernel = k;
    if (owner) sampler->generation = owner->generation;
    sampler->owner = std::move(owner);
    sampler->plan = std::move(plan);

    // Reserve up front so owned_stores vectors never reallocate and invalidate pointers.
    size_t storeCount = 0;
    for (size_t i = 0; i < nparams; ++i) {
        uint32_t eb = 0, so = 0;
        bool wr = false;
        if (fastParamStoreInfo(*sampler->plan, i, eb, so, wr)) ++storeCount;
    }
    sampler->owned_stores.reserve(storeCount);

    for (size_t i = 0; i < nparams; ++i) {
        const bool isPinned = (i < pinned.size()) && pinned[i];
        if (!isPinned) {
            if (!fastParamScalarCoord(*sampler->plan, i)) {
                return fail("pointSamplerOf: unbound coordinate parameter #" + std::to_string(i) +
                            " must be f32, f64, or df32");
            }
            if (sampler->coord_arity >= 3) {
                return fail("pointSamplerOf: kernel '" + k->name + "' has more than 3 unbound coordinates");
            }
            sampler->coord_indices[sampler->coord_arity++] = i;
            continue;
        }

        uint32_t elemBytes = 0, slotOffset = 0;
        bool writable = false;
        if (fastParamStoreInfo(*sampler->plan, i, elemBytes, slotOffset, writable)) {
            if (writable) {
                return fail("pointSamplerOf: writable store parameter #" + std::to_string(i) +
                            " is not allowed in a read-only field sampler");
            }
            const Value v = pinnedVals[i];
            if (auto* bh = static_cast<BufferHandle*>(g_bufferClass.unwrap(v))) {
                if (!bh->buffer || bh->buffer->isDestroyed()) {
                    return fail("pointSamplerOf: bound KernelBuffer #" + std::to_string(i) + " has been destroyed");
                }
                if (bh->buffer->residency() == BufferResidency::Gpu) {
                    return fail("pointSamplerOf: bound KernelBuffer must have 'host' or 'shared' residency");
                }
                std::string berr;
                if (!bh->buffer->prepareForCpu(&berr)) {
                    return fail("pointSamplerOf: " + berr);
                }
                const uint64_t count = elemBytes ? static_cast<uint64_t>(bh->buffer->bytes() / elemBytes) : 0;
                if (!count) {
                    sampler->base_slots[slotOffset] = reinterpret_cast<uint64_t>(fastEmptyStorePtr());
                } else {
                    // Its bytes now, whatever the residency: the sampler is
                    // read on other threads, and nothing the script does to
                    // the buffer after (a write, a typed-array view's, a
                    // dispatch, destroy()) reaches them.
                    const auto* src = static_cast<const uint8_t*>(bh->buffer->hostDataForCpu());
                    if (!src) return fail("pointSamplerOf: bound KernelBuffer #" + std::to_string(i) + " has no host bytes");
                    sampler->owned_stores.emplace_back(src, src + bh->buffer->bytes());
                    sampler->base_slots[slotOffset] = reinterpret_cast<uint64_t>(sampler->owned_stores.back().data());
                }
                sampler->base_slots[slotOffset + 1] = count;
            } else if (ev::isTypedArray(v)) {
                const auto info = ev::typedArrayInfo(v);
                if (!info.data && info.byteLength > 0) {
                    return fail("pointSamplerOf: invalid TypedArray for store parameter #" + std::to_string(i));
                }
                const uint64_t count = elemBytes ? static_cast<uint64_t>(info.byteLength / elemBytes) : 0;
                if (count > 0) {
                    sampler->owned_stores.emplace_back(info.data, info.data + info.byteLength);
                    sampler->base_slots[slotOffset] =
                        reinterpret_cast<uint64_t>(sampler->owned_stores.back().data());
                } else {
                    sampler->base_slots[slotOffset] = reinterpret_cast<uint64_t>(fastEmptyStorePtr());
                }
                sampler->base_slots[slotOffset + 1] = count;
            } else {
                return fail("pointSamplerOf: store parameter #" + std::to_string(i) +
                            " requires a TypedArray or host/shared KernelBuffer");
            }
        } else {
            if (!packFastArgIntoSlots(*sampler->plan, i, pinnedVals[i], sampler->base_slots, nullptr)) {
                return fail("pointSamplerOf: failed to pack bound argument #" + std::to_string(i));
            }
        }
    }

    if (sampler->coord_arity != 2 && sampler->coord_arity != 3) {
        return fail("pointSamplerOf: expected 2 or 3 unbound coordinate parameters, got " +
                    std::to_string(sampler->coord_arity));
    }
    if (!k->runtime_knobs.empty()) {
        // The runtime @knobs as they are now, copied as the stores are.
        sampler->knob_generation = k->runtime_knob_generation();
        const auto* kd = static_cast<const uint8_t*>(k->runtime_knob_data());
        sampler->knobs.assign(kd, kd + std::max<uint32_t>(k->runtime_knob_bytes, 4));
        sampler->base_slots[fastPlanTotalSlots(*sampler->plan)] = reinterpret_cast<uint64_t>(sampler->knobs.data());
    }
    uint32_t kernelCoords[3]{0, 0, 0};
    bool mappedCoords = true;
    for (uint32_t c = 0; c < sampler->coord_arity; ++c) {
        kernelCoords[c] = kernelParamIndexForPassed(*k, sampler->coord_indices[c]);
        if (kernelCoords[c] == UINT32_MAX) mappedCoords = false;
    }
    if (mappedCoords) {
        k->ensure_cpu_point_batch(sampler->coord_arity, kernelCoords, sampler->batch_fn, sampler->batch_lanes, nullptr);
    }
    return sampler;
}

void decorateBind(ev::ObjectBuilder& b, bool isFn) {
    b.def("bind", 0, [isFn](Value self, std::span<const Value> args) -> Value {
        return makeBoundFunction(isFn, self, args);
    });
}

void decorateStructViewBind(ev::ObjectBuilder& b) {
    b.def("exportFieldNative", 2, js_structViewExportFieldNative);
}

} // namespace brokernel::api
