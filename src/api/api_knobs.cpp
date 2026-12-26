// JS API surface for runtime `@knob`s and `mod.knobGrad(...)`.
#include "api_internal.h"

#include <algorithm>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace brokernel::api {

Value js_kernelSetKnobs(Value self, std::span<const Value> args) {
    KernelHandle* h = kernelHandle(self);
    if (!h || !h->kernel) {
        return ev::throwTypeError("Kernel.setKnobs: invalid receiver");
    }
    if (h->kernel->runtime_knobs.empty()) {
        return ev::throwError("Kernel.setKnobs: kernel was not compiled with { runtimeKnobs: true }");
    }
    if (args.empty() || !ev::isObject(args[0])) {
        return ev::throwTypeError("Kernel.setKnobs: expects an object of knob overrides");
    }
    auto overrides = parseKnobOverrides(args[0], "Kernel.setKnobs");
    if (!h->kernel->set_knobs(overrides)) {
        return ev::throwError("Kernel.setKnobs: unknown knob or incompatible type");
    }
    return self;
}

namespace {

void applyFilteredKnobsToResult(const CompileResult& target,
                                const std::unordered_map<std::string, ConstValue>& overrides) {
    if (overrides.empty()) return;
    for (const auto& dk : target.kernels) {
        if (dk.runtime_knobs.empty()) continue;
        std::unordered_map<std::string, ConstValue> filtered;
        for (const auto& [name, val] : overrides) {
            for (const auto& rk : dk.runtime_knobs) {
                if (rk.key == name || rk.name == name) {
                    filtered[name] = val;
                    break;
                }
            }
        }
        if (!filtered.empty()) {
            dk.set_knobs(filtered);
        }
    }
}

void attachDerivedResult(ModuleCell& cell, const std::shared_ptr<const CompileResult>& derived) {
    if (!derived) return;
    if (!cell.knobOverrides.empty()) {
        applyFilteredKnobsToResult(*derived, cell.knobOverrides);
    }
    if (cell.result) {
        for (const auto& src_k : cell.result->kernels) {
            for (const auto& dst_k : derived->kernels) {
                dst_k.adopt_knob_values(src_k);
            }
        }
    }
    cell.derivedResults.erase(
        std::remove_if(cell.derivedResults.begin(), cell.derivedResults.end(),
                       [&](const std::weak_ptr<const CompileResult>& w) {
                           auto sp = w.lock();
                           return !sp || sp == derived;
                       }),
        cell.derivedResults.end());
    cell.derivedResults.push_back(derived);
}

bool applyModuleKnobOverrides(ModuleCell& cell,
                              const std::unordered_map<std::string, ConstValue>& overrides,
                              std::string* err) {
    if (!cell.result) {
        if (err) *err = "invalid module";
        return false;
    }
    const CompileResult& res = *cell.result;
    if (!res.options.runtime_knobs) {
        if (err) *err = "module was not compiled with { runtimeKnobs: true }";
        return false;
    }
    if (overrides.empty()) return true;

    bool any_with_knobs = false;
    for (const auto& k : res.kernels) {
        if (k.runtime_knobs.empty()) continue;
        any_with_knobs = true;
        if (!k.set_knobs(overrides)) {
            if (err) *err = "unknown knob or incompatible type on kernel '" + k.name + "'";
            return false;
        }
    }
    if (!any_with_knobs && !res.kernels.empty()) {
        // Also allow modules whose exported @knobs are only referenced by non-@kernel pub fns.
        bool matched_all = true;
        for (const auto& [name, _] : overrides) {
            bool found = false;
            for (const auto& c : res.constants) {
                if (c.is_knob && (c.name == name || (c.module + "::" + c.name) == name)) {
                    found = true;
                    break;
                }
            }
            if (!found) {
                matched_all = false;
                break;
            }
        }
        if (!matched_all) {
            if (err) *err = "module has no runtime @knob constants matching overrides";
            return false;
        }
    }

    for (const auto& [name, val] : overrides) {
        cell.knobOverrides[name] = val;
    }

    // Prune expired weak_ptrs and propagate updates onto all live derived results (VJP, knobGrad, gridSum).
    auto& derived = cell.derivedResults;
    derived.erase(
        std::remove_if(derived.begin(), derived.end(),
                       [&](const std::weak_ptr<const CompileResult>& w) {
                           auto sp = w.lock();
                           if (!sp) return true;
                           applyFilteredKnobsToResult(*sp, overrides);
                           return false;
                       }),
        derived.end());
    return true;
}

} // namespace

Value js_moduleSetKnobs(Value self, std::span<const Value> args) {
    auto* h = static_cast<ModuleHandle*>(g_moduleClass.unwrap(self));
    if (!h || !h->cell || !h->cell->result) {
        return ev::throwTypeError("KernelModule.setKnobs: invalid receiver");
    }
    if (args.empty() || !ev::isObject(args[0])) {
        return ev::throwTypeError("KernelModule.setKnobs: expects an object of knob overrides");
    }
    auto overrides = parseKnobOverrides(args[0], "KernelModule.setKnobs");
    std::string err;
    if (!applyModuleKnobOverrides(*h->cell, overrides, &err)) {
        return ev::throwError("KernelModule.setKnobs: " + err);
    }
    return self;
}

Value js_moduleKnobGrad(Value self, std::span<const Value> args) {
    auto* h = static_cast<ModuleHandle*>(g_moduleClass.unwrap(self));
    if (!h || !h->cell || !h->cell->result) {
        return ev::throwTypeError("KernelModule.knobGrad: invalid receiver");
    }
    if (args.size() < 2 || !ev::isString(args[0])) {
        return ev::throwTypeError("KernelModule.knobGrad: expects (fnName, knobNameOrArray)");
    }
    const std::string fnName = ev::toUtf8(args[0]);
    std::vector<std::string> knobNames;
    bool returnMap = false;
    if (ev::isString(args[1])) {
        knobNames.push_back(ev::toUtf8(args[1]));
    } else if (ev::isObject(args[1])) {
        returnMap = true;
        ev::Persistent arr(args[1]);
        const uint32_t n = static_cast<uint32_t>(ev::toDouble(ev::getProperty(arr.get(), "length")));
        for (uint32_t i = 0; i < n; ++i) {
            const Value el = ev::getElement(arr.get(), i);
            if (!ev::isString(el)) {
                return ev::throwTypeError("KernelModule.knobGrad: knob array elements must be strings");
            }
            knobNames.push_back(ev::toUtf8(el));
        }
    } else {
        return ev::throwTypeError("KernelModule.knobGrad: second argument must be a knob name string or array");
    }

    auto gradRes = compileOff([&] {
        return h->cell->result->compile_knob_grads(fnName, knobNames);
    });
    if (!gradRes->ok) throwCompileError(*gradRes);
    std::shared_ptr<const CompileResult> sharedRes = std::move(gradRes);
    attachDerivedResult(*h->cell, sharedRes);
    auto gradCell = std::make_shared<ModuleCell>();
    gradCell->result = sharedRes;

    if (!returnMap) {
        if (sharedRes->kernels.empty()) {
            return ev::throwError("KernelModule.knobGrad: no gradient kernel generated");
        }
        return makeFnValueFromResult(gradCell, sharedRes, sharedRes->kernels[0].name);
    }
    ev::ObjectBuilder out;
    for (size_t i = 0; i < knobNames.size() && i < sharedRes->kernels.size(); ++i) {
        ev::Persistent fnVal(makeFnValueFromResult(gradCell, sharedRes, sharedRes->kernels[i].name));
        out.set(knobNames[i], fnVal.get());
    }
    return out.get();
}

Value js_moduleKnobGradGrid(Value self, std::span<const Value> args) {
    auto* h = static_cast<ModuleHandle*>(g_moduleClass.unwrap(self));
    if (!h || !h->cell || !h->cell->result) {
        return ev::throwTypeError("KernelModule.knobGradGrid: invalid receiver");
    }
    if (args.size() < 2 || !ev::isString(args[0])) {
        return ev::throwTypeError("KernelModule.knobGradGrid: expects (fnName, knobNameOrArray, gridDim?)");
    }
    const std::string fnName = ev::toUtf8(args[0]);
    std::vector<std::string> knobNames;
    if (ev::isString(args[1])) {
        knobNames.push_back(ev::toUtf8(args[1]));
    } else if (ev::isObject(args[1])) {
        ev::Persistent arr(args[1]);
        const uint32_t n = static_cast<uint32_t>(ev::toDouble(ev::getProperty(arr.get(), "length")));
        for (uint32_t i = 0; i < n; ++i) {
            const Value el = ev::getElement(arr.get(), i);
            if (!ev::isString(el)) {
                return ev::throwTypeError("KernelModule.knobGradGrid: knob array elements must be strings");
            }
            knobNames.push_back(ev::toUtf8(el));
        }
    } else {
        return ev::throwTypeError("KernelModule.knobGradGrid: second argument must be a knob name string or array");
    }
    uint32_t gridDim = 1;
    if (args.size() >= 3 && !ev::isUndefined(args[2]) && !ev::isNull(args[2])) {
        if (!ev::isNumber(args[2])) {
            return ev::throwTypeError("KernelModule.knobGradGrid: gridDim must be a number in 1..3");
        }
        const double d = ev::toDouble(args[2]);
        if (d < 1.0 || d > 3.0) {
            return ev::throwRangeError("KernelModule.knobGradGrid: gridDim must be 1, 2, or 3");
        }
        gridDim = static_cast<uint32_t>(d);
    }

    auto gradRes = compileOff([&] {
        return h->cell->result->compile_knob_grid_grads(fnName, knobNames, gridDim);
    });
    if (!gradRes->ok) throwCompileError(*gradRes);
    if (gradRes->kernels.empty()) {
        return ev::throwError("KernelModule.knobGradGrid: no gradient reduction kernel generated");
    }
    auto gradCell = makeModuleCell(std::move(gradRes));
    attachDerivedResult(*h->cell, gradCell->result);
    return makeKernelValue(gradCell, gradCell->result->kernels[0].name, "KernelModule.knobGradGrid");
}

Value js_moduleVjp(Value self, std::span<const Value> args) {
    auto* h = static_cast<ModuleHandle*>(g_moduleClass.unwrap(self));
    if (!h || !h->cell || !h->cell->result) {
        return ev::throwTypeError("KernelModule.vjp: invalid receiver");
    }
    if (args.size() < 2 || !ev::isString(args[0]) || !ev::isObject(args[1])) {
        return ev::throwTypeError("KernelModule.vjp: expects (fnName, { stores?, knobs?, gridDim? })");
    }
    const std::string fnName = ev::toUtf8(args[0]);
    ev::Persistent optsObj(args[1]);
    checkOptionKeys(optsObj.get(), {"stores", "knobs", "gridDim", "maxLoopIters", "subgroupReduceKnobs"},
                    "KernelModule.vjp");
    CompileResult::VjpOptions vjpOpts;

    auto readStrList = [&](const char* prop, std::vector<std::string>& dst) -> bool {
        Value v = ev::getProperty(optsObj.get(), prop);
        if (ev::isUndefined(v) || ev::isNull(v)) return true;
        if (ev::isString(v)) {
            dst.push_back(ev::toUtf8(v));
            return true;
        }
        if (!ev::isObject(v)) return false;
        ev::Persistent arr(v);
        const uint32_t n = static_cast<uint32_t>(ev::toDouble(ev::getProperty(arr.get(), "length")));
        for (uint32_t i = 0; i < n; ++i) {
            const Value el = ev::getElement(arr.get(), i);
            if (!ev::isString(el)) return false;
            dst.push_back(ev::toUtf8(el));
        }
        return true;
    };

    if (!readStrList("stores", vjpOpts.store_params)) {
        return ev::throwTypeError("KernelModule.vjp: 'stores' must be a string or array of strings");
    }
    if (!readStrList("knobs", vjpOpts.knob_names)) {
        return ev::throwTypeError("KernelModule.vjp: 'knobs' must be a string or array of strings");
    }
    Value gdVal = ev::getProperty(optsObj.get(), "gridDim");
    if (!ev::isUndefined(gdVal) && !ev::isNull(gdVal)) {
        if (!ev::isNumber(gdVal)) {
            return ev::throwTypeError("KernelModule.vjp: 'gridDim' must be a number in 1..3");
        }
        const double d = ev::toDouble(gdVal);
        if (d < 1.0 || d > 3.0) {
            return ev::throwRangeError("KernelModule.vjp: 'gridDim' must be 1, 2, or 3");
        }
        vjpOpts.grid_dim = static_cast<uint32_t>(d);
    }
    Value mlVal = ev::getProperty(optsObj.get(), "maxLoopIters");
    if (!ev::isUndefined(mlVal) && !ev::isNull(mlVal) && ev::isNumber(mlVal)) {
        const double ml = ev::toDouble(mlVal);
        if (ml < 1.0 || ml > 65536.0) {
            return ev::throwRangeError("KernelModule.vjp: 'maxLoopIters' must be in 1..65536");
        }
        vjpOpts.max_loop_iters = static_cast<uint32_t>(ml);
    }
    Value sgVal = ev::getProperty(optsObj.get(), "subgroupReduceKnobs");
    if (ev::isBool(sgVal)) {
        vjpOpts.subgroup_reduce_knobs = ev::toBool(sgVal);
    }

    auto vjpRes = compileOff([&] {
        return h->cell->result->compile_vjp(fnName, vjpOpts);
    });
    if (!vjpRes->ok) throwCompileError(*vjpRes);
    if (vjpRes->kernels.empty()) {
        return ev::throwError("KernelModule.vjp: no VJP kernel generated");
    }
    auto vjpCell = makeModuleCell(std::move(vjpRes));
    attachDerivedResult(*h->cell, vjpCell->result);
    return makeKernelValue(vjpCell, vjpCell->result->kernels[0].name, "KernelModule.vjp");
}

Value js_moduleVerifyAd(Value self, std::span<const Value> args) {
    auto* h = static_cast<ModuleHandle*>(g_moduleClass.unwrap(self));
    if (!h || !h->cell || !h->cell->result) {
        return ev::throwTypeError("KernelModule.verifyAd: invalid receiver");
    }
    if (args.empty() || !ev::isString(args[0])) {
        return ev::throwTypeError("KernelModule.verifyAd: expects (fnName, opts?)");
    }
    const std::string fnName = ev::toUtf8(args[0]);
    CompileResult::VjpOptions vjpOpts;
    if (args.size() >= 2 && ev::isObject(args[1])) {
        checkOptionKeys(args[1], {"checkpointSlots", "domainMin", "domainMax", "emitSmt2"}, "KernelModule.verifyAd");
        Value cs = ev::getProperty(args[1], "checkpointSlots");
        if (ev::isNumber(cs)) vjpOpts.checkpoint_slots = static_cast<uint32_t>(std::max(0.0, ev::toDouble(cs)));
        Value lo = ev::getProperty(args[1], "domainMin");
        Value hi = ev::getProperty(args[1], "domainMax");
        if (ev::isNumber(lo)) vjpOpts.verify_domain_lo = ev::toDouble(lo);
        if (ev::isNumber(hi)) vjpOpts.verify_domain_hi = ev::toDouble(hi);
        if (!std::isfinite(vjpOpts.verify_domain_lo) || !std::isfinite(vjpOpts.verify_domain_hi) ||
            vjpOpts.verify_domain_lo > vjpOpts.verify_domain_hi) {
            return ev::throwRangeError("KernelModule.verifyAd: domainMin and domainMax must be finite, domainMin <= domainMax");
        }
        Value smt = ev::getProperty(args[1], "emitSmt2");
        vjpOpts.verify_emit_smt2 = ev::isBool(smt) && ev::toBool(smt);
    }
    CompileResult::AdVerifyReport rep = h->cell->result->verify_ad(fnName, vjpOpts);
    ev::ObjectBuilder out;
    out.set("ok", rep.ok);
    out.set("dualityProven", rep.duality_proven);
    out.set("nanSafe", rep.nan_safe);
    out.set("raceFree", rep.race_free);
    out.set("raceStatus", rep.race_status);
    out.set("queriesProven", static_cast<double>(rep.queries_proven));
    out.set("dualityMethod", rep.duality_method);
    out.set("nanMethod", rep.nan_method);
    out.set("raceDetail", rep.race_detail);
    out.set("domainMin", rep.domain_lo);
    out.set("domainMax", rep.domain_hi);
    if (vjpOpts.verify_emit_smt2) out.set("smt2", rep.smt2_duality);
    out.set("diagnostic", rep.diagnostic);
    return out.get();
}

Value js_moduleFuse(Value self, std::span<const Value> args) {
    auto* h = static_cast<ModuleHandle*>(g_moduleClass.unwrap(self));
    if (!h || !h->cell || !h->cell->result) {
        return ev::throwTypeError("KernelModule.fuse: invalid receiver");
    }
    if (args.size() < 2 || !ev::isString(args[0]) || !ev::isObject(args[1])) {
        return ev::throwTypeError("KernelModule.fuse: expects (fnName, { fusedName?, prologueStore?, prologueOps?, epilogueStore?, epilogueOps? })");
    }
    const std::string fnName = ev::toUtf8(args[0]);
    ev::Persistent optsObj(args[1]);
    checkOptionKeys(optsObj.get(), {"fusedName", "prologueStore", "prologueOps", "epilogueStore", "epilogueOps"},
                    "KernelModule.fuse");
    CompileResult::FusedKernelSpec spec;
    Value fnVal = ev::getProperty(optsObj.get(), "fusedName");
    if (ev::isString(fnVal)) spec.fused_name = ev::toUtf8(fnVal);
    Value psVal = ev::getProperty(optsObj.get(), "prologueStore");
    if (ev::isString(psVal)) spec.prologue_store = ev::toUtf8(psVal);
    Value esVal = ev::getProperty(optsObj.get(), "epilogueStore");
    if (ev::isString(esVal)) spec.epilogue_store = ev::toUtf8(esVal);

    auto readOps = [&](const char* prop, std::vector<CompileResult::FusedElemOp>& dst) {
        Value arrV = ev::getProperty(optsObj.get(), prop);
        if (!ev::isObject(arrV)) return;
        ev::Persistent arr(arrV);
        const uint32_t n = static_cast<uint32_t>(ev::toDouble(ev::getProperty(arr.get(), "length")));
        for (uint32_t i = 0; i < n; ++i) {
            Value item = ev::getElement(arr.get(), i);
            CompileResult::FusedElemOp op;
            if (ev::isString(item)) {
                op.op = ev::toUtf8(item);
            } else if (ev::isObject(item)) {
                Value opName = ev::getProperty(item, "op");
                if (ev::isString(opName)) op.op = ev::toUtf8(opName);
                Value sc = ev::getProperty(item, "scalar");
                if (ev::isNumber(sc)) op.scalar = static_cast<float>(ev::toDouble(sc));
            }
            if (!op.op.empty()) dst.push_back(std::move(op));
        }
    };
    readOps("prologueOps", spec.prologue_ops);
    readOps("epilogueOps", spec.epilogue_ops);
    if (spec.prologue_store.empty() != spec.prologue_ops.empty() ||
        spec.epilogue_store.empty() != spec.epilogue_ops.empty() ||
        (spec.prologue_ops.empty() && spec.epilogue_ops.empty())) {
        return ev::throwTypeError("KernelModule.fuse: ops go with the store they run on: "
                                  "prologueStore + prologueOps, epilogueStore + epilogueOps, one pair at least");
    }

    auto fusedRes = compileOff([&] {
        return h->cell->result->compile_fused(fnName, spec);
    });
    if (!fusedRes->ok) throwCompileError(*fusedRes);
    return makeModuleValue(std::move(fusedRes));
}

Value js_moduleMirHvp(Value self, std::span<const Value> args) {
    auto* h = static_cast<ModuleHandle*>(g_moduleClass.unwrap(self));
    if (!h || !h->cell || !h->cell->result) {
        return ev::throwTypeError("KernelModule.mirHvp: invalid receiver");
    }
    if (args.size() < 2 || !ev::isString(args[0]) || !ev::isObject(args[1])) {
        return ev::throwTypeError("KernelModule.mirHvp: expects (fnName, inputsAndTangentsArray)");
    }
    const std::string fnName = ev::toUtf8(args[0]);
    ev::Persistent arr(args[1]);
    const uint32_t n = static_cast<uint32_t>(ev::toDouble(ev::getProperty(arr.get(), "length")));
    std::vector<float> flat;
    flat.reserve(n);
    for (uint32_t i = 0; i < n; ++i) {
        flat.push_back(static_cast<float>(ev::toDouble(ev::getElement(arr.get(), i))));
    }
    CompileResult::MirAdResult res = h->cell->result->compile_mir_hvp(fnName);
    if (!res.ok || !res.eval_cpu) {
        return ev::throwError("KernelModule.mirHvp: " + res.diagnostic);
    }
    std::vector<float> hv = res.eval_cpu(flat);
    ev::Persistent out(ev::makeArray(static_cast<uint32_t>(hv.size())));
    for (size_t i = 0; i < hv.size(); ++i) {
        out.set(ev::setElement(out.get(), static_cast<uint32_t>(i), ev::fromDouble(static_cast<double>(hv[i]))));
    }
    return out.get();
}

Value js_kernelVerify(Value self, std::span<const Value>) {
    KernelHandle* h = kernelHandle(self);
    if (!h || !h->kernel) {
        return ev::throwTypeError("Kernel.verify: invalid receiver");
    }
    KernelVerifyReport rep = h->kernel->verify();
    ev::Persistent violArr(ev::makeArray(static_cast<uint32_t>(rep.violations.size())));
    for (size_t i = 0; i < rep.violations.size(); ++i) {
        ev::Persistent s(ev::fromUtf8(rep.violations[i]));
        violArr.set(ev::setElement(violArr.get(), static_cast<uint32_t>(i), s.get()));
    }
    ev::ObjectBuilder out;
    out.set("spirvParsed", rep.spirv_parsed);
    out.set("memorySafe", rep.memory_safe);
    out.set("barrierUniform", rep.barrier_uniform);
    out.set("sharedAccessesProven", static_cast<double>(rep.shared_accesses_proven));
    out.set("globalAccessesProven", static_cast<double>(rep.global_accesses_proven));
    out.set("barriersProven", static_cast<double>(rep.barriers_proven));
    out.set("violations", violArr.get());
    out.set("diagnostic", rep.diagnostic);
    return out.get();
}

Value js_kernelVerifySandbox(Value self, std::span<const Value>) {
    KernelHandle* h = kernelHandle(self);
    if (!h || !h->kernel) {
        return ev::throwTypeError("Kernel.verifySandbox: invalid receiver");
    }
    KernelSandboxReport rep = h->kernel->verify_sandbox();
    ev::Persistent violArr(ev::makeArray(static_cast<uint32_t>(rep.violations.size())));
    for (size_t i = 0; i < rep.violations.size(); ++i) {
        ev::Persistent s(ev::fromUtf8(rep.violations[i]));
        violArr.set(ev::setElement(violArr.get(), static_cast<uint32_t>(i), s.get()));
    }
    ev::ObjectBuilder out;
    out.set("passed", rep.passed);
    out.set("portabilityOk", rep.portability_ok);
    out.set("spirvParsed", rep.spirv_parsed);
    out.set("memorySafe", rep.memory_safe);
    out.set("barrierUniform", rep.barrier_uniform);
    out.set("globalBoundsProven", rep.global_bounds_proven);
    out.set("proofTier", static_cast<int>(rep.proof_tier));
    out.set("hardeningTier", static_cast<int>(rep.hardening_tier));
    out.set("sharedAccessesProven", static_cast<double>(rep.shared_accesses_proven));
    out.set("globalAccessesProven", static_cast<double>(rep.global_accesses_proven));
    out.set("barriersProven", static_cast<double>(rep.barriers_proven));
    out.set("collectivesProven", static_cast<double>(rep.collectives_proven));
    out.set("clampedGlobalLoads", static_cast<double>(rep.clamped_global_loads));
    out.set("clampedGlobalStores", static_cast<double>(rep.clamped_global_stores));
    out.set("clampedSharedLoads", static_cast<double>(rep.clamped_shared_loads));
    out.set("clampedSharedStores", static_cast<double>(rep.clamped_shared_stores));
    out.set("skippedProvenAccesses", static_cast<double>(rep.skipped_proven_accesses));
    out.set("loopsFuelInstrumented", static_cast<double>(rep.loops_fuel_instrumented));
    out.set("hasProofReceipt", rep.proof_receipt.has_value());
    if (rep.proof_receipt.has_value()) {
        const auto& r = *rep.proof_receipt;
        ev::ObjectBuilder rb;
        rb.set("schemaVersion", static_cast<double>(r.schema_version));
        rb.set("isPureProven", r.is_pure_proven());
        rb.set("memoryStatus", static_cast<double>(r.memory_status));
        rb.set("barrierStatus", static_cast<double>(r.barrier_status));
        rb.set("hardeningTier", static_cast<double>(r.hardening_tier));
        rb.set("globalAccessesProven", static_cast<double>(r.global_accesses_proven));
        rb.set("sharedAccessesProven", static_cast<double>(r.shared_accesses_proven));
        rb.set("alignmentsProven", static_cast<double>(r.alignments_proven));
        rb.set("barriersProven", static_cast<double>(r.barriers_proven));
        rb.set("clampedAccesses", static_cast<double>(r.clamped_accesses));
        out.set("proofReceipt", rb.get());
    } else {
        out.set("proofReceipt", ev::null());
    }
    out.set("violations", violArr.get());
    out.set("diagnostic", rep.diagnostic);
    return out.get();
}

Value js_kernelVerifyProofReceipt(Value self, std::span<const Value>) {
    KernelHandle* h = kernelHandle(self);
    if (!h || !h->kernel) {
        return ev::throwTypeError("Kernel.verifyProofReceipt: invalid receiver");
    }
    std::string err;
    const bool valid = h->kernel->verify_proof_receipt(&err);
    ev::ObjectBuilder out;
    out.set("valid", valid);
    out.set("diagnostic", valid ? "proof receipt valid" : err);
    return out.get();
}

namespace {

// A domain option: [lo, hi].
bool readProveDomain(Value v, KernelProveDomain& d, const std::string& what) {
    if (ev::isUndefined(v) || ev::isNull(v)) return false;
    if (!ev::isObject(v) || ev::toDouble(ev::getProperty(v, "length")) != 2.0) {
        ev::throwTypeError("Kernel.prove: " + what + " expects [lo, hi]");
    }
    d.lo = ev::toDouble(ev::getElement(v, 0));
    d.hi = ev::toDouble(ev::getElement(v, 1));
    if (!(d.lo <= d.hi)) ev::throwRangeError("Kernel.prove: " + what + " has lo > hi");
    return true;
}

Value stringArray(const std::vector<std::string>& v) {
    ev::Persistent arr(ev::makeArray(static_cast<uint32_t>(v.size())));
    for (size_t i = 0; i < v.size(); ++i) {
        ev::Persistent s(ev::fromUtf8(v[i]));
        arr.set(ev::setElement(arr.get(), static_cast<uint32_t>(i), s.get()));
    }
    return arr.get();
}

} // namespace

Value js_kernelProve(Value self, std::span<const Value> args) {
    KernelHandle* h = kernelHandle(self);
    if (!h || !h->kernel) {
        return ev::throwTypeError("Kernel.prove: invalid receiver");
    }
    return proveKernelValue(*h->kernel, args);
}

std::vector<std::string> objectKeys(Value obj) {
    ev::Persistent o(obj);
    auto object = ev::globalValue("Object");
    if (!object.found) ev::throwError("no Object global");
    ev::Persistent keysFn(ev::getProperty(object.value, "keys"));
    const Value arg = o.get();
    auto keys = ev::call(keysFn.get(), ev::undefined(), std::span<const Value>(&arg, 1));
    if (keys.thrown) ev::throwValue(keys.value);
    ev::Persistent names(keys.value);
    const uint32_t n = static_cast<uint32_t>(ev::toDouble(ev::getProperty(names.get(), "length")));
    std::vector<std::string> out;
    for (uint32_t i = 0; i < n; ++i) out.push_back(ev::toUtf8(ev::getElement(names.get(), i)));
    return out;
}

void checkOptionKeys(Value opts, std::initializer_list<std::string_view> known, const char* fnName,
                     std::initializer_list<std::string_view> alsoKnown) {
    if (!ev::isObject(opts)) return;
    for (const std::string& k : objectKeys(opts)) {
        if (std::find(known.begin(), known.end(), k) != known.end() ||
            std::find(alsoKnown.begin(), alsoKnown.end(), k) != alsoKnown.end()) continue;
        std::string msg = std::string(fnName) + ": no option '" + k + "' (it takes";
        const char* sep = " ";
        for (const auto& list : {known, alsoKnown}) {
            for (std::string_view name : list) { msg += sep; msg += name; sep = ", "; }
        }
        ev::throwTypeError(msg + ")");
    }
}

bool parseProveOptionsJs(Value optsVal, KernelProveOptions& opts, const char* fnName,
                         std::initializer_list<std::string_view> extraKeys) {
    if (ev::isUndefined(optsVal) || ev::isNull(optsVal)) return true;
    if (!ev::isObject(optsVal)) {
        ev::throwTypeError(std::string(fnName) + ": expects an options object");
        return false;
    }
    ev::Persistent o(optsVal);
    checkOptionKeys(o.get(), {"floats", "ints", "loaded", "derivative", "gridExtent", "bounds", "unroll",
                              "budgetMs", "queryMs", "maxBoxes"}, fnName, extraKeys);
    readProveDomain(ev::getProperty(o.get(), "floats"), opts.default_float, "floats");
    readProveDomain(ev::getProperty(o.get(), "ints"), opts.default_int, "ints");
    readProveDomain(ev::getProperty(o.get(), "loaded"), opts.loaded_float, "loaded");
    readProveDomain(ev::getProperty(o.get(), "derivative"), opts.derivative, "derivative");
    readProveDomain(ev::getProperty(o.get(), "gridExtent"), opts.grid_extent, "gridExtent");
    auto num = [&](const char* name, auto& field) {
        const Value v = ev::getProperty(o.get(), name);
        if (ev::isUndefined(v)) return;
        const double d = ev::toDouble(v);
        if (!(d >= 0.0)) ev::throwRangeError(std::string(fnName) + ": " + name + " must be >= 0");
        field = static_cast<std::remove_reference_t<decltype(field)>>(d);
    };
    num("unroll", opts.loop_unroll_bound);
    num("budgetMs", opts.total_timeout_ms);
    num("queryMs", opts.query_timeout_ms);
    num("maxBoxes", opts.max_boxes);
    const Value bounds = ev::getProperty(o.get(), "bounds");
    if (!ev::isUndefined(bounds)) {
        if (!ev::isObject(bounds)) {
            ev::throwTypeError(std::string(fnName) + ": bounds expects an object");
            return false;
        }
        ev::Persistent bp(bounds);
        for (const std::string& k : objectKeys(bp.get())) {
            KernelProveDomain d;
            readProveDomain(ev::getProperty(bp.get(), k), d, "bounds['" + k + "']");
            opts.bounds[k] = d;
        }
    }
    return true;
}

Value buildProveReportJs(const KernelProveReport& rep) {
    ev::Persistent findings(ev::makeArray(static_cast<uint32_t>(rep.findings.size())));
    for (size_t i = 0; i < rep.findings.size(); ++i) {
        const KernelProveSite& f = rep.findings[i];
        ev::Persistent cex(ev::makeArray(static_cast<uint32_t>(f.counterexample.size())));
        for (size_t j = 0; j < f.counterexample.size(); ++j) {
            ev::ObjectBuilder in;
            in.set("name", f.counterexample[j].name);
            in.set("value", f.counterexample[j].value);
            ev::Persistent iv(in.get());
            cex.set(ev::setElement(cex.get(), static_cast<uint32_t>(j), iv.get()));
        }
        ev::Persistent ops(ev::makeArray(static_cast<uint32_t>(f.operands.size())));
        for (size_t j = 0; j < f.operands.size(); ++j) {
            ev::Persistent d(ev::fromDouble(f.operands[j]));
            ops.set(ev::setElement(ops.get(), static_cast<uint32_t>(j), d.get()));
        }
        ev::Persistent inl(stringArray(f.inlined));
        ev::ObjectBuilder fb;
        fb.set("kind", f.kind);
        fb.set("status", f.status);
        fb.set("op", f.op);
        fb.set("file", f.file);
        fb.set("line", static_cast<double>(f.line));
        fb.set("column", static_cast<double>(f.column));
        fb.set("inlined", inl.get());
        fb.set("counterexample", cex.get());
        fb.set("operands", ops.get());
        fb.set("result", f.result);
        fb.set("detail", f.detail);
        ev::Persistent fv(fb.get());
        findings.set(ev::setElement(findings.get(), static_cast<uint32_t>(i), fv.get()));
    }
    ev::Persistent outputs(ev::makeArray(static_cast<uint32_t>(rep.outputs.size())));
    for (size_t i = 0; i < rep.outputs.size(); ++i) {
        const KernelProveRange& r = rep.outputs[i];
        ev::ObjectBuilder rb;
        rb.set("name", r.name);
        rb.set("file", r.file);
        rb.set("line", static_cast<double>(r.line));
        rb.set("lo", r.lo);
        rb.set("hi", r.hi);
        rb.set("mayBeNaN", r.may_be_nan);
        ev::Persistent rv(rb.get());
        outputs.set(ev::setElement(outputs.get(), static_cast<uint32_t>(i), rv.get()));
    }
    ev::Persistent unmodelled(stringArray(rep.unmodelled_calls));

    ev::ObjectBuilder out;
    out.set("supported", rep.supported);
    out.set("diagnostic", rep.diagnostic);
    out.set("loopsTruncated", rep.loops_truncated);
    out.set("sites", static_cast<double>(rep.sites));
    out.set("proven", static_cast<double>(rep.proven));
    out.set("counterexamples", static_cast<double>(rep.counterexamples));
    out.set("unknown", static_cast<double>(rep.unknown));
    out.set("findings", findings.get());
    out.set("outputs", outputs.get());
    out.set("unmodelledCalls", unmodelled.get());
    out.set("ms", rep.ms);
    return out.get();
}

Value proveKernelValue(const CompiledKernel& kernel, std::span<const Value> args) {
    KernelProveOptions opts;
    if (!args.empty() && !parseProveOptionsJs(args[0], opts, "Kernel.prove")) return ev::undefined();
    KernelProveReport rep = kernel.prove(opts);
    return buildProveReportJs(rep);
}

Value js_kernelSetTelemetry(Value self, std::span<const Value> args) {
    KernelHandle* h = kernelHandle(self);
    if (!h || !h->kernel) {
        return ev::throwTypeError("Kernel.setTelemetry: invalid receiver");
    }
    if (args.empty() || ev::isNull(args[0]) || ev::isUndefined(args[0])) {
        h->telemetry_buffer.reset();
        h->telemetry_typed_array.reset();
        h->kernel->set_telemetry_buffer(nullptr, 0, 0);
        return self;
    }
    if (auto* bh = static_cast<BufferHandle*>(g_bufferClass.unwrap(args[0]))) {
        if (!bh->buffer) {
            return ev::throwError("Kernel.setTelemetry: KernelBuffer has been destroyed");
        }
        h->telemetry_typed_array.reset();
        h->telemetry_buffer = bh->buffer;
        const uint32_t cap = static_cast<uint32_t>(
            std::min<size_t>(bh->buffer->bytes() / sizeof(float), 0x7fffffffu));
        h->kernel->set_telemetry_buffer(
            static_cast<float*>(bh->buffer->hostDataForCpu()),
            cap,
            bh->buffer->address());
        return self;
    }
    if (ev::isTypedArray(args[0])) {
        const auto info = ev::typedArrayInfo(args[0]);
        if (!info || info.elementKind != ev::elements::Float32) {
            return ev::throwTypeError("Kernel.setTelemetry: expects Float32Array, KernelBuffer, or null");
        }
        h->telemetry_buffer.reset();
        h->telemetry_typed_array = std::make_shared<ev::Persistent>(args[0]);
        const uint32_t cap = static_cast<uint32_t>(std::min<size_t>(info.elementCount, 0x7fffffffu));
        h->kernel->set_telemetry_buffer(reinterpret_cast<float*>(info.data), cap, 0);
        return self;
    }
    return ev::throwTypeError("Kernel.setTelemetry: expects Float32Array, KernelBuffer, or null");
}

void syncKernelTelemetry(KernelHandle& h, bool gpu) {
    if (!h.kernel || h.kernel->telemetry_slots == 0 || !h.kernel->uses_telemetry) return;
    if (h.telemetry_typed_array && !ev::isUndefined(h.telemetry_typed_array->get())) {
        const auto info = ev::typedArrayInfo(h.telemetry_typed_array->get());
        const uint32_t cap = static_cast<uint32_t>(std::min<size_t>(info.elementCount, 0x7fffffffu));
        h.kernel->set_telemetry_buffer(reinterpret_cast<float*>(info.data), cap, 0);
        return;
    }
    if (h.telemetry_buffer) {
        std::string err;
        const uint32_t cap = static_cast<uint32_t>(
            std::min<size_t>(h.telemetry_buffer->bytes() / sizeof(float), 0x7fffffffu));
        if (gpu) {
            if (!h.telemetry_buffer->prepareForGpu(&err)) {
                ev::throwError("Kernel.dispatch telemetry: " + err);
            }
            h.kernel->set_telemetry_buffer(nullptr, cap, h.telemetry_buffer->address());
        } else {
            if (!h.telemetry_buffer->prepareForCpu(&err)) {
                ev::throwError("Kernel.run telemetry: " + err);
            }
            h.kernel->set_telemetry_buffer(
                static_cast<float*>(h.telemetry_buffer->hostDataForCpu()),
                cap,
                h.telemetry_buffer->address());
        }
    }
}

void finishKernelTelemetry(KernelHandle& h, bool gpu) {
    if (!h.kernel || h.kernel->telemetry_slots == 0 || !h.kernel->uses_telemetry) return;
    if (!h.telemetry_buffer) return;
    if (gpu) {
        h.telemetry_buffer->markGpuWritten();
    } else {
        h.telemetry_buffer->markHostWritten();
    }
}

void decorateKernelTargetExtras(ev::ObjectBuilder& b) {
    b.def("verify", 0, js_kernelVerify);
    b.def("verifySandbox", 0, js_kernelVerifySandbox);
    b.def("verifyProofReceipt", 0, js_kernelVerifyProofReceipt);
    b.def("prove", 1, js_kernelProve);
    b.def("setTelemetry", 1, js_kernelSetTelemetry);
    b.accessor("telemetrySlots", [](Value self, std::span<const Value>) -> Value {
        KernelHandle* h = kernelHandle(self);
        return h && h->kernel ? ev::fromDouble(static_cast<double>(h->kernel->telemetry_slots)) : ev::undefined();
    });
    b.accessor("msl", [](Value self, std::span<const Value>) -> Value {
        KernelHandle* h = kernelHandle(self);
        return h && h->kernel ? ev::fromUtf8(h->kernel->msl) : ev::undefined();
    });
    b.accessor("mslEntry", [](Value self, std::span<const Value>) -> Value {
        KernelHandle* h = kernelHandle(self);
        return h && h->kernel ? ev::fromUtf8(h->kernel->msl_entry) : ev::undefined();
    });
    b.accessor("ptx", [](Value self, std::span<const Value>) -> Value {
        KernelHandle* h = kernelHandle(self);
        return h && h->kernel ? ev::fromUtf8(h->kernel->ptx) : ev::undefined();
    });
    b.accessor("spirvDisassembly", [](Value self, std::span<const Value>) -> Value {
        KernelHandle* h = kernelHandle(self);
        return h && h->kernel ? ev::fromUtf8(h->kernel->spirv_disassembly) : ev::undefined();
    });
}

std::shared_ptr<const CompileResult> moduleResultOf(bronze::Value moduleVal) {
    auto* h = static_cast<ModuleHandle*>(g_moduleClass.unwrap(moduleVal));
    if (!h || !h->cell) return nullptr;
    return h->cell->result;
}

bool registerModuleDerivedResult(bronze::Value moduleVal,
                                 const std::shared_ptr<const CompileResult>& derived) {
    auto* h = static_cast<ModuleHandle*>(g_moduleClass.unwrap(moduleVal));
    if (!h || !h->cell || !derived) return false;
    attachDerivedResult(*h->cell, derived);
    return true;
}

bool setModuleFloatKnobs(bronze::Value moduleVal,
                         std::span<const std::pair<std::string, float>> overrides,
                         std::string* err) {
    auto* h = static_cast<ModuleHandle*>(g_moduleClass.unwrap(moduleVal));
    if (!h || !h->cell || !h->cell->result) {
        if (err) *err = "invalid KernelModule";
        return false;
    }
    std::unordered_map<std::string, ConstValue> map;
    map.reserve(overrides.size());
    for (const auto& [name, val] : overrides) {
        map.emplace(name, ConstValue::from_f32(val));
    }
    return applyModuleKnobOverrides(*h->cell, map, err);
}

bool getModuleFloatKnob(bronze::Value moduleVal, std::string_view knobName, float& outVal) {
    auto* h = static_cast<ModuleHandle*>(g_moduleClass.unwrap(moduleVal));
    if (!h || !h->cell || !h->cell->result) return false;
    const std::string key(knobName);
    if (auto it = h->cell->knobOverrides.find(key); it != h->cell->knobOverrides.end()) {
        if (it->second.type.is_float_scalar()) {
            outVal = static_cast<float>(it->second.float_val);
            return true;
        }
    }
    for (const auto& k : h->cell->result->kernels) {
        const auto* data = static_cast<const uint8_t*>(k.runtime_knob_data());
        if (!data) continue;
        for (const auto& rk : k.runtime_knobs) {
            if ((rk.name == knobName || rk.key == knobName) && rk.type.is_f32() && rk.byte_size == 4) {
                std::memcpy(&outVal, data + rk.byte_offset, sizeof(float));
                return true;
            }
        }
    }
    for (const auto& c : h->cell->result->constants) {
        if (!c.is_knob) continue;
        if ((c.name == knobName || (c.module + "::" + c.name) == knobName) && c.type.is_float_scalar()) {
            outVal = static_cast<float>(c.value.float_val);
            return true;
        }
    }
    return false;
}

bool setModuleKnobFloats(bronze::Value moduleVal,
                         std::span<const FloatKnobOverride> overrides,
                         std::string* err) {
    auto* h = static_cast<ModuleHandle*>(g_moduleClass.unwrap(moduleVal));
    if (!h || !h->cell || !h->cell->result) {
        if (err) *err = "invalid KernelModule";
        return false;
    }
    std::unordered_map<std::string, ConstValue> map;
    map.reserve(overrides.size());
    for (const auto& ov : overrides) {
        if (ov.dim == 1u) {
            map.emplace(ov.name, ConstValue::from_f32(ov.vals[0]));
        } else if (ov.dim >= 2u && ov.dim <= 4u) {
            ConstValue cv;
            cv.type = Type::vec(ScalarKind::F32, ov.dim);
            cv.elements.reserve(ov.dim);
            for (uint32_t i = 0; i < ov.dim; ++i) {
                cv.elements.push_back(ConstValue::from_f32(ov.vals[i]));
            }
            map.emplace(ov.name, std::move(cv));
        } else {
            if (err) *err = "unsupported float @knob dimension for '" + ov.name + "'";
            return false;
        }
    }
    return applyModuleKnobOverrides(*h->cell, map, err);
}

bool getModuleKnobFloats(bronze::Value moduleVal,
                         std::string_view knobName,
                         float outVals[4],
                         uint32_t& outDim) {
    auto* h = static_cast<ModuleHandle*>(g_moduleClass.unwrap(moduleVal));
    if (!h || !h->cell || !h->cell->result) return false;
    auto extractConst = [&](const ConstValue& cv) -> bool {
        if (cv.type.is_float_scalar()) {
            outDim = 1u;
            outVals[0] = static_cast<float>(cv.float_val);
            return true;
        }
        if (cv.type.is_vector() && cv.type.scalar == ScalarKind::F32 &&
            cv.elements.size() >= 2u && cv.elements.size() <= 4u) {
            outDim = static_cast<uint32_t>(cv.elements.size());
            for (uint32_t i = 0; i < outDim; ++i) {
                outVals[i] = static_cast<float>(cv.elements[i].float_val);
            }
            return true;
        }
        return false;
    };

    const std::string key(knobName);
    if (auto it = h->cell->knobOverrides.find(key); it != h->cell->knobOverrides.end()) {
        if (extractConst(it->second)) return true;
    }
    for (const auto& k : h->cell->result->kernels) {
        const auto* data = static_cast<const uint8_t*>(k.runtime_knob_data());
        if (!data) continue;
        for (const auto& rk : k.runtime_knobs) {
            if (rk.name != knobName && rk.key != knobName) continue;
            if (rk.type.is_f32() && rk.byte_size >= 4u) {
                outDim = 1u;
                std::memcpy(&outVals[0], data + rk.byte_offset, sizeof(float));
                return true;
            }
            if (rk.type.is_vector() && rk.type.scalar == ScalarKind::F32 &&
                rk.type.dimension >= 2u && rk.type.dimension <= 4u &&
                rk.byte_size >= rk.type.dimension * sizeof(float)) {
                outDim = rk.type.dimension;
                std::memcpy(outVals, data + rk.byte_offset, outDim * sizeof(float));
                return true;
            }
        }
    }
    for (const auto& c : h->cell->result->constants) {
        if (!c.is_knob) continue;
        if (c.name == knobName || (c.module + "::" + c.name) == knobName) {
            if (extractConst(c.value)) return true;
        }
    }
    return false;
}

} // namespace brokernel::api
