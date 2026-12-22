// JS API surface for `mod.repairKnobs(fnName, opts)` — CEGIS proof-guided @knob repair.
#include "api_internal.h"

#include <algorithm>
#include <string>
#include <unordered_map>
#include <vector>

namespace brokernel::api {

namespace {

bool readDomainPair(Value v, KernelProveDomain& d, const std::string& what) {
    if (ev::isUndefined(v) || ev::isNull(v)) return false;
    if (!ev::isObject(v) || ev::toDouble(ev::getProperty(v, "length")) != 2.0) {
        ev::throwTypeError("KernelModule.repairKnobs: " + what + " expects [lo, hi]");
        return false;
    }
    d.lo = ev::toDouble(ev::getElement(v, 0));
    d.hi = ev::toDouble(ev::getElement(v, 1));
    if (!(d.lo <= d.hi)) {
        ev::throwRangeError("KernelModule.repairKnobs: " + what + " has lo > hi");
        return false;
    }
    return true;
}

bool readDomainMap(Value obj, std::unordered_map<std::string, KernelProveDomain>& out, const std::string& label) {
    if (ev::isUndefined(obj) || ev::isNull(obj)) return true;
    if (!ev::isObject(obj)) {
        ev::throwTypeError("KernelModule.repairKnobs: " + label + " expects an object");
        return false;
    }
    ev::Persistent op(obj);
    auto object = ev::globalValue("Object");
    if (!object.found) return false;
    ev::Persistent keysFn(ev::getProperty(object.value, "keys"));
    const Value arg = op.get();
    auto keys = ev::call(keysFn.get(), ev::undefined(), std::span<const Value>(&arg, 1));
    if (keys.thrown) {
        ev::throwValue(keys.value);
        return false;
    }
    ev::Persistent names(keys.value);
    const uint32_t n = static_cast<uint32_t>(ev::toDouble(ev::getProperty(names.get(), "length")));
    for (uint32_t i = 0; i < n; ++i) {
        const std::string k = ev::toUtf8(ev::getElement(names.get(), i));
        KernelProveDomain d;
        if (!readDomainPair(ev::getProperty(op.get(), k), d, label + "['" + k + "']")) return false;
        out[k] = d;
    }
    return true;
}

}  // namespace

Value js_moduleRepairKnobs(Value self, std::span<const Value> args) {
    auto* mh = static_cast<ModuleHandle*>(g_moduleClass.unwrap(self));
    if (!mh || !mh->cell || !mh->cell->result) {
        return ev::throwTypeError("KernelModule.repairKnobs: invalid receiver");
    }
    std::string fnName;
    Value optsVal = ev::undefined();
    if (!args.empty() && ev::isString(args[0])) {
        fnName = ev::toUtf8(args[0]);
        if (args.size() >= 2) optsVal = args[1];
    } else {
        if (!args.empty()) optsVal = args[0];
        if (!mh->cell->result->kernels.empty()) fnName = mh->cell->result->kernels[0].name;
        else if (!mh->cell->result->exported_functions.empty()) fnName = mh->cell->result->exported_functions[0];
    }
    if (fnName.empty()) {
        return ev::throwTypeError("KernelModule.repairKnobs: expects (fnName, opts?)");
    }

    CompileResult::KnobRepairOptions opts;
    bool applyLive = true;
    if (ev::isObject(optsVal)) {
        ev::Persistent o(optsVal);
        if (!parseProveOptionsJs(o.get(), opts.prove, "KernelModule.repairKnobs",
                                 {"knobs", "knobBounds", "outputBounds", "maxIters", "innerSteps", "lr", "margin",
                                  "regularization", "requireNoHazards", "apply"})) return ev::undefined();
        if (!readDomainMap(ev::getProperty(o.get(), "knobBounds"), opts.knob_bounds, "knobBounds")) return ev::undefined();
        if (!readDomainMap(ev::getProperty(o.get(), "outputBounds"), opts.output_bounds, "outputBounds")) return ev::undefined();

        Value kv = ev::getProperty(o.get(), "knobs");
        if (ev::isArray(kv)) {
            const uint32_t n = static_cast<uint32_t>(ev::toDouble(ev::getProperty(kv, "length")));
            for (uint32_t i = 0; i < n; ++i) {
                Value item = ev::getElement(kv, i);
                if (ev::isString(item)) opts.knobs.push_back(ev::toUtf8(item));
            }
        }
        auto rd = [&](const char* k, double& dst) {
            Value v = ev::getProperty(o.get(), k);
            if (ev::isNumber(v)) dst = ev::toDouble(v);
        };
        auto ru = [&](const char* k, uint32_t& dst) {
            Value v = ev::getProperty(o.get(), k);
            if (ev::isNumber(v) && ev::toDouble(v) >= 1.0) dst = static_cast<uint32_t>(ev::toDouble(v));
        };
        ru("maxIters", opts.max_iters);
        ru("innerSteps", opts.inner_steps);
        rd("lr", opts.lr);
        rd("margin", opts.margin);
        rd("regularization", opts.regularization);
        Value nh = ev::getProperty(o.get(), "requireNoHazards");
        if (ev::isBool(nh)) opts.require_no_hazards = ev::toBool(nh);
        Value al = ev::getProperty(o.get(), "apply");
        if (ev::isBool(al)) applyLive = ev::toBool(al);
    }

    CompileResult::KnobRepairReport rep = mh->cell->result->repair_knobs(fnName, opts);

    // If proven and module has runtime knobs enabled, apply repaired knobs live when opts.apply != false.
    if (rep.proven && applyLive && mh->cell->result->options.runtime_knobs) {
        std::unordered_map<std::string, ConstValue> ov;
        for (const auto& [k, v] : rep.knobs) ov[k] = ConstValue::from_f32(static_cast<float>(v));
        for (const auto& k : mh->cell->result->kernels) {
            if (!k.runtime_knobs.empty()) k.set_knobs(ov);
        }
        for (const auto& [k, v] : ov) mh->cell->knobOverrides[k] = v;
    }

    ev::ObjectBuilder initObj;
    for (const auto& [k, v] : rep.initial_knobs) initObj.set(k.c_str(), v);
    ev::ObjectBuilder knobsObj;
    for (const auto& [k, v] : rep.knobs) knobsObj.set(k.c_str(), v);
    ev::Persistent initP(initObj.get());
    ev::Persistent knobsP(knobsObj.get());
    ev::Persistent proofP(buildProveReportJs(rep.final_proof));

    ev::ObjectBuilder out;
    out.set("proven", rep.proven);
    out.set("ok", rep.proven);
    out.set("supported", rep.supported);
    out.set("iterations", static_cast<double>(rep.iterations));
    out.set("counterexamplesSeen", static_cast<double>(rep.counterexamples_seen));
    out.set("initialKnobs", initP.get());
    out.set("knobs", knobsP.get());
    out.set("proof", proofP.get());
    out.set("diagnostic", rep.diagnostic);
    return out.get();
}

}  // namespace brokernel::api
