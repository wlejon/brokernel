// Counterexample-Guided Inductive Synthesis (CEGIS) for `.bk` `@knob` constants:
// alternates Brass MIR value proving (`CompiledKernel::prove`) with Brass AD /
// projected-Adam synthesis over accumulated counterexamples until the prover
// certifies zero hazards and all requested `output_bounds` across the input domain.

#include "brokernel/brokernel.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

namespace brokernel {

namespace {

struct KnobVar {
    std::string name;
    double initial = 0.0;
    double value = 0.0;
    double lo = -1e6;
    double hi = 1e6;
};

struct HazardWitness {
    std::string kind;
    std::string op;
    uint32_t line = 0;
    std::unordered_map<std::string, double> inputs;
};

struct OutputWitness {
    std::string leaf;
    double targetLo = -1e30;
    double targetHi = 1e30;
    std::unordered_map<std::string, double> inputs;
};

double clampKnob(const KnobVar& kv, double v) {
    if (!std::isfinite(v)) return kv.initial;
    return std::clamp(v, kv.lo, kv.hi);
}

std::unordered_map<std::string, ConstValue> toOverrides(const std::vector<KnobVar>& vars) {
    std::unordered_map<std::string, ConstValue> ov;
    for (const auto& kv : vars) ov[kv.name] = ConstValue::from_f32(static_cast<float>(kv.value));
    return ov;
}

bool checkOutputsOk(const KernelProveReport& rep,
                    const std::unordered_map<std::string, KernelProveDomain>& outputBounds) {
    for (const auto& [name, dom] : outputBounds) {
        bool found = false;
        for (const auto& o : rep.outputs) {
            if (o.name == name) {
                found = true;
                if (o.may_be_nan || !(o.lo >= dom.lo) || !(o.hi <= dom.hi)) return false;
                break;
            }
        }
        if (!found) return false;
    }
    return true;
}

bool sameInputs(const std::unordered_map<std::string, double>& a,
                const std::unordered_map<std::string, double>& b) {
    if (a.size() != b.size()) return false;
    for (const auto& [k, v] : a) {
        auto it = b.find(k);
        if (it == b.end() || std::fabs(it->second - v) > 1e-6) return false;
    }
    return true;
}

// Signed safety margin of a hazard site at a concrete input point + candidate knobs.
// Positive means safe (> 0); negative means hazard violated.
double evalHazardMargin(const CompiledKernel& rtKernel,
                        const KernelProveOptions& baseProve,
                        const HazardWitness& w,
                        const std::vector<KnobVar>& vars,
                        double targetMargin) {
    KernelProveOptions po = baseProve;
    po.max_boxes = 4;
    po.query_timeout_ms = 50;
    po.total_timeout_ms = 200;
    const double probeRadius = (w.kind == "div-zero") ? std::max(0.05, targetMargin * 1.5) : 0.0;
    for (const auto& [pname, pval] : w.inputs) {
        if (probeRadius > 0.0) {
            double lo = pval - probeRadius, hi = pval + probeRadius;
            auto bit = baseProve.bounds.find(pname);
            if (bit != baseProve.bounds.end()) {
                lo = std::max(lo, bit->second.lo);
                hi = std::min(hi, bit->second.hi);
            }
            po.bounds[pname] = {lo, hi};
        } else {
            po.bounds[pname] = {pval, pval};
        }
    }
    for (const auto& kv : vars) {
        po.bounds[kv.name] = {kv.value, kv.value};
    }
    KernelProveReport rep = rtKernel.prove(po);

    // Search for the matching hazard site if still firing at this point/ball.
    for (const auto& f : rep.findings) {
        if (f.status != "counterexample") continue;
        if (w.line != 0 && f.line != w.line) continue;
        if (f.kind == "div-zero") {
            // Distance from witness point x_w to the counterexample pole x_c inside the probe ball
            double dist2 = 0.0;
            for (const auto& ci : f.counterexample) {
                auto it = w.inputs.find(ci.name);
                if (it != w.inputs.end()) {
                    const double d = ci.value - it->second;
                    dist2 += d * d;
                }
            }
            return std::sqrt(dist2);
        }
        if (f.kind == "nan" && !f.operands.empty()) {
            const double x = f.operands[0];
            if (f.op.find("acos") != std::string::npos || f.op.find("asin") != std::string::npos) {
                return 1.0 - std::fabs(x);
            }
            // sqrt / log / pow domain: argument must be >= 0 (or > 0)
            return x;
        }
        if (f.kind == "overflow") {
            return -1.0;
        }
    }
    if (rep.counterexamples == 0) {
        return std::max(1.0, targetMargin * 2.0);
    }
    return -0.5;
}

// Build KernelArg vector for a concrete scalar-float point kernel call.
bool buildPointArgs(const CompiledKernel& k,
                    const std::unordered_map<std::string, double>& inputs,
                    const KernelProveOptions& baseProve,
                    std::vector<KernelArg>& outArgs) {
    outArgs.clear();
    for (const auto& p : k.params) {
        if (p.role != ParamRole::Scalar) return false;
        if (p.type == Type::f32()) {
            double v = 0.5 * (baseProve.default_float.lo + baseProve.default_float.hi);
            auto it = inputs.find(p.name);
            if (it != inputs.end()) {
                v = it->second;
            } else {
                auto bit = baseProve.bounds.find(p.name);
                if (bit != baseProve.bounds.end()) v = 0.5 * (bit->second.lo + bit->second.hi);
            }
            outArgs.push_back(KernelArg(static_cast<float>(v)));
        } else if (p.type == Type::i32()) {
            double v = 0.0;
            auto it = inputs.find(p.name);
            if (it != inputs.end()) v = it->second;
            outArgs.push_back(KernelArg(static_cast<int32_t>(std::llround(v))));
        } else {
            return false;
        }
    }
    return true;
}

// Sample corners & midpoints of the input domain to find worst output-bound violations.
void sampleOutputViolations(const CompiledKernel& rtKernel,
                            const KernelProveOptions& baseProve,
                            const std::unordered_map<std::string, KernelProveDomain>& outputBounds,
                            std::vector<OutputWitness>& witnesses) {
    if (outputBounds.empty()) return;
    // Collect scalar f32 params with finite bounds
    struct Axis {
        std::string name;
        double lo, mid, hi;
    };
    std::vector<Axis> axes;
    for (const auto& p : rtKernel.params) {
        if (p.role != ParamRole::Scalar || p.type != Type::f32()) continue;
        KernelProveDomain d = baseProve.default_float;
        auto it = baseProve.bounds.find(p.name);
        if (it != baseProve.bounds.end()) d = it->second;
        axes.push_back({p.name, d.lo, 0.5 * (d.lo + d.hi), d.hi});
    }
    if (axes.empty() || axes.size() > 5) return;

    // 3^D grid (up to 243 points)
    size_t total = 1;
    for (size_t i = 0; i < axes.size(); ++i) total *= 3;

    for (const auto& [leaf, dom] : outputBounds) {
        if (leaf != "return") continue;
        double worstErr = 0.0;
        std::unordered_map<std::string, double> worstIn;
        for (size_t idx = 0; idx < total; ++idx) {
            size_t t = idx;
            std::unordered_map<std::string, double> pt;
            for (size_t a = 0; a < axes.size(); ++a) {
                const size_t c = t % 3;
                t /= 3;
                pt[axes[a].name] = (c == 0) ? axes[a].lo : (c == 1 ? axes[a].mid : axes[a].hi);
            }
            std::vector<KernelArg> kargs;
            if (!buildPointArgs(rtKernel, pt, baseProve, kargs)) continue;
            const float y = rtKernel.eval_f32(kargs);
            if (!std::isfinite(y)) continue;
            double err = 0.0;
            if (y < dom.lo) err = dom.lo - y;
            else if (y > dom.hi) err = y - dom.hi;
            if (err > worstErr) {
                worstErr = err;
                worstIn = std::move(pt);
            }
        }
        if (worstErr > 0.0 && !worstIn.empty()) {
            bool dup = false;
            for (const auto& ew : witnesses) {
                if (ew.leaf == leaf && sameInputs(ew.inputs, worstIn)) { dup = true; break; }
            }
            if (!dup) witnesses.push_back({leaf, dom.lo, dom.hi, std::move(worstIn)});
        }
    }
}

}  // namespace

CompileResult::KnobRepairReport CompileResult::repair_knobs(
    std::string_view fn_name,
    const KnobRepairOptions& opts) const {
    KnobRepairReport report;
    if (!ok) {
        report.diagnostic = "module did not compile";
        return report;
    }

    // 1. Collect editable scalar f32 @knobs
    std::vector<KnobVar> vars;
    for (const auto& c : constants) {
        if (!c.is_knob || c.type != Type::f32()) continue;
        if (!opts.knobs.empty()) {
            bool wanted = false;
            for (const auto& n : opts.knobs) {
                if (n == c.name || n == (c.module + "::" + c.name)) { wanted = true; break; }
            }
            if (!wanted) continue;
        }
        KnobVar kv;
        kv.name = c.name;
        kv.initial = c.value.float_val;
        kv.value = kv.initial;
        auto ovIt = options.knob_overrides.find(c.name);
        if (ovIt != options.knob_overrides.end()) {
            kv.initial = ovIt->second.float_val;
            kv.value = kv.initial;
        }
        auto bIt = opts.knob_bounds.find(c.name);
        if (bIt != opts.knob_bounds.end()) {
            kv.lo = bIt->second.lo;
            kv.hi = bIt->second.hi;
            kv.value = clampKnob(kv, kv.value);
        }
        report.initial_knobs[kv.name] = kv.initial;
        vars.push_back(std::move(kv));
    }
    if (vars.empty()) {
        report.diagnostic = "no editable scalar f32 @knob constants found in module";
        return report;
    }

    // 2. Compile ONE runtime-knob variant (for zero-recompile proving & CPU eval)
    CompileOptions rtOpts = options;
    rtOpts.entry_name = std::string(fn_name);
    rtOpts.compile_all_functions = true;
    rtOpts.runtime_knobs = true;
    rtOpts.compile_cpu = true;
    rtOpts.emit_spirv = true;
    rtOpts.knob_overrides.clear();
    Compiler compiler;
    for (const auto& sp : search_paths) compiler.add_search_path(sp);
    for (const auto& [mname, msrc] : loaded_modules) compiler.register_module(mname, msrc);
    if (module_resolver) compiler.set_module_resolver(module_resolver);
    CompileResult rtRes = compiler.compile_source(source, file_name, rtOpts);
    const CompiledKernel* rtKernel = rtRes.find_kernel(fn_name);
    if (!rtRes.ok || !rtKernel) {
        report.diagnostic = "failed to compile runtime-knob target '" + std::string(fn_name) + "': " + rtRes.error_message();
        return report;
    }

    // Compile Brass AD knob gradients once (for exact analytical d(fn)/d(knob) on output bounds)
    std::vector<std::string> knobNames;
    knobNames.reserve(vars.size());
    for (const auto& kv : vars) knobNames.push_back(kv.name);
    CompileResult gradRes = rtRes.compile_knob_grads(fn_name, knobNames);
    std::vector<const CompiledKernel*> gradKernels(vars.size(), nullptr);
    if (gradRes.ok) {
        for (size_t j = 0; j < vars.size(); ++j) {
            const std::string gName = std::string(fn_name) + "_d_" + vars[j].name;
            gradKernels[j] = gradRes.find_kernel(gName);
        }
    }

    std::vector<HazardWitness> hazardWitnesses;
    std::vector<OutputWitness> outputWitnesses;
    const uint32_t maxIters = std::max<uint32_t>(1, opts.max_iters);

    for (uint32_t iter = 0; iter <= maxIters; ++iter) {
        const auto overrides = toOverrides(vars);
        rtKernel->set_knobs(overrides);
        for (const CompiledKernel* gk : gradKernels) {
            if (gk && !gk->runtime_knobs.empty()) gk->set_knobs(overrides);
        }

        // Prove over the full continuous input box at the current knob values
        KernelProveOptions iterProve = opts.prove;
        for (const auto& kv : vars) iterProve.bounds[kv.name] = {kv.value, kv.value};
        KernelProveReport rep = rtKernel->prove(iterProve);
        report.supported = rep.supported;

        const bool hazardsOk = !opts.require_no_hazards || (rep.supported && rep.counterexamples == 0 && rep.unknown == 0);
        const bool outputsOk = checkOutputsOk(rep, opts.output_bounds);

        if (hazardsOk && outputsOk) {
            // Final verification on constant-specialized MIR via with_knobs so the certificate
            // is verified on the exact specialized artifact as well.
            CompileResult specRes = with_knobs(overrides);
            const CompiledKernel* specK = specRes.find_kernel(fn_name);
            KernelProveReport specRep = (specRes.ok && specK) ? specK->prove(opts.prove) : rep;
            const bool specHaz = !opts.require_no_hazards || (specRep.supported && specRep.counterexamples == 0 && specRep.unknown == 0);
            const bool specOut = checkOutputsOk(specRep, opts.output_bounds);
            if (specHaz && specOut) {
                report.proven = true;
                report.iterations = iter;
                report.final_proof = std::move(specRep);
                for (const auto& kv : vars) report.knobs[kv.name] = kv.value;
                report.diagnostic = "certified safe";
                return report;
            }
            rep = std::move(specRep);
        }

        if (iter == maxIters) {
            report.iterations = iter;
            report.final_proof = std::move(rep);
            for (const auto& kv : vars) report.knobs[kv.name] = kv.value;
            report.diagnostic = "max CEGIS iterations reached without full proof";
            return report;
        }

        // Accumulate counterexamples from prover findings
        for (const auto& f : rep.findings) {
            if (f.status != "counterexample") continue;
            std::unordered_map<std::string, double> inMap;
            for (const auto& ci : f.counterexample) {
                // Skip knob names in counterexample input map
                bool isKnob = false;
                for (const auto& kv : vars) if (kv.name == ci.name) { isKnob = true; break; }
                if (!isKnob) inMap[ci.name] = ci.value;
            }
            bool dup = false;
            for (const auto& hw : hazardWitnesses) {
                if (hw.line == f.line && hw.kind == f.kind && sameInputs(hw.inputs, inMap)) {
                    dup = true;
                    break;
                }
            }
            if (!dup) {
                hazardWitnesses.push_back({f.kind, f.op, f.line, std::move(inMap)});
                report.counterexamples_seen++;
            }
        }

        // Accumulate worst output-bound violations only once hazards are cleared
        // (optimizing output bounds across a div-zero/NaN pole fights the hazard gradient).
        if (hazardsOk) {
            const size_t beforeOut = outputWitnesses.size();
            sampleOutputViolations(*rtKernel, opts.prove, opts.output_bounds, outputWitnesses);
            report.counterexamples_seen += static_cast<uint32_t>(outputWitnesses.size() - beforeOut);
        }

        // Inner projected-Adam synthesis over accumulated witnesses (lexicographic:
        // eliminate hazards first, then jointly enforce hazards + output bounds).
        const bool optimizeOutputs = hazardsOk && !outputWitnesses.empty();
        const double hazardWeight = optimizeOutputs ? 100.0 : 1.0;
        const size_t P = vars.size();
        std::vector<double> m(P, 0.0), v(P, 0.0);
        const double beta1 = 0.9, beta2 = 0.999, adamEps = 1e-8;
        const double targetMargin = std::max(1e-4, opts.margin);
        const double reg = std::max(0.0, opts.regularization);

        for (uint32_t step = 1; step <= opts.inner_steps; ++step) {
            const auto stepOv = toOverrides(vars);
            rtKernel->set_knobs(stepOv);
            for (const CompiledKernel* gk : gradKernels) {
                if (gk && !gk->runtime_knobs.empty()) gk->set_knobs(stepOv);
            }

            std::vector<double> grad(P, 0.0);
            double totalViolation = 0.0;

            // 1. Output-bound witnesses (exact Brass AD gradients!)
            if (optimizeOutputs) for (const auto& ow : outputWitnesses) {
                std::vector<KernelArg> kargs;
                if (!buildPointArgs(*rtKernel, ow.inputs, opts.prove, kargs)) continue;
                const double y = static_cast<double>(rtKernel->eval_f32(kargs));
                if (!std::isfinite(y)) continue;
                const double loT = ow.targetLo + targetMargin;
                const double hiT = ow.targetHi - targetMargin;
                double dLdy = 0.0;
                if (y < loT) {
                    const double diff = loT - y;
                    totalViolation += diff * diff;
                    dLdy = -2.0 * diff;
                } else if (y > hiT) {
                    const double diff = y - hiT;
                    totalViolation += diff * diff;
                    dLdy = 2.0 * diff;
                }
                if (dLdy != 0.0) {
                    for (size_t j = 0; j < P; ++j) {
                        double dydk = 0.0;
                        if (gradKernels[j] && gradKernels[j]->return_type == Type::f32()) {
                            dydk = static_cast<double>(gradKernels[j]->eval_f32(kargs));
                        } else {
                            const double eps = 1e-3;
                            const double saved = vars[j].value;
                            vars[j].value = saved + eps;
                            rtKernel->set_knobs(toOverrides(vars));
                            const double yp = static_cast<double>(rtKernel->eval_f32(kargs));
                            vars[j].value = saved - eps;
                            rtKernel->set_knobs(toOverrides(vars));
                            const double ym = static_cast<double>(rtKernel->eval_f32(kargs));
                            vars[j].value = saved;
                            rtKernel->set_knobs(stepOv);
                            if (std::isfinite(yp) && std::isfinite(ym)) dydk = (yp - ym) / (2.0 * eps);
                        }
                        if (std::isfinite(dydk)) grad[j] += dLdy * dydk;
                    }
                }
            }

            // 2. Hazard witnesses (signed operand margin via point/ball-pinned MIR prover)
            for (const auto& hw : hazardWitnesses) {
                const double m0 = evalHazardMargin(*rtKernel, opts.prove, hw, vars, targetMargin);
                if (m0 >= targetMargin) continue;
                const double deficit = targetMargin - m0;
                totalViolation += deficit * deficit;
                const double eps = std::max(2e-3, 0.08 * targetMargin);
                for (size_t j = 0; j < P; ++j) {
                    const double saved = vars[j].value;
                    const double vp = clampKnob(vars[j], saved + eps);
                    const double vm = clampKnob(vars[j], saved - eps);
                    vars[j].value = vp;
                    const double mp = evalHazardMargin(*rtKernel, opts.prove, hw, vars, targetMargin);
                    vars[j].value = vm;
                    const double mm = evalHazardMargin(*rtKernel, opts.prove, hw, vars, targetMargin);
                    vars[j].value = saved;
                    const double denom = vp - vm;
                    if (denom > 1e-9 && std::isfinite(mp) && std::isfinite(mm)) {
                        double dmdk = (mp - mm) / denom;
                        // Break exact symmetric V-minimum at zero-measure poles (e.g. |x + k| == 0)
                        if (std::fabs(dmdk) < 1e-5 && (mp > m0 + 1e-6 || mm > m0 + 1e-6)) {
                            const double dir = ((vars[j].hi - saved) >= (saved - vars[j].lo)) ? 1.0 : -1.0;
                            dmdk = dir * std::max(mp - m0, mm - m0) / std::max(eps, 1e-6);
                        }
                        grad[j] += hazardWeight * (-2.0 * deficit) * dmdk;
                    }
                }
            }

            // Regularization toward initial knob values
            for (size_t j = 0; j < P; ++j) {
                grad[j] += reg * (vars[j].value - vars[j].initial);
            }

            // Projected Adam update
            const double bc1 = 1.0 - std::pow(beta1, static_cast<double>(step));
            const double bc2 = 1.0 - std::pow(beta2, static_cast<double>(step));
            for (size_t j = 0; j < P; ++j) {
                m[j] = beta1 * m[j] + (1.0 - beta1) * grad[j];
                v[j] = beta2 * v[j] + (1.0 - beta2) * grad[j] * grad[j];
                const double mHat = m[j] / bc1;
                const double vHat = v[j] / bc2;
                vars[j].value = clampKnob(vars[j], vars[j].value - opts.lr * mHat / (std::sqrt(vHat) + adamEps));
            }

            if (totalViolation < 1e-7 && step >= 4) break;
        }
    }

    return report;
}

}  // namespace brokernel
