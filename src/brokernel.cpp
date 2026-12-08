#include "brokernel/brokernel.h"
#include "ast_cache.h"
#include "compile_internal.h"
#include "kernel_report.h"

#include <brass/mir/gpu_opt.hpp>
#include <brass/mir/gpu_portability.hpp>
#include <brass/target/host_cpu.hpp>
#include <brass/target/ptx_target.hpp>
#include <brass/verify/gpu_equiv.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <sstream>
#include <unordered_map>

namespace brokernel {

// ---------------------------------------------------------------------------
// Compiler Implementation
// ---------------------------------------------------------------------------

Compiler::Compiler() = default;

void Compiler::register_module(std::string name, std::string source) {
    modules_.register_module(std::move(name), std::move(source));
}

void Compiler::add_search_path(std::filesystem::path dir) {
    modules_.add_search_path(std::move(dir));
}

CompileResult Compiler::compile_uncached(
    std::string_view source,
    std::string file_name,
    const CompileOptions& opts) {
    using clock = std::chrono::steady_clock;
    auto ms_since = [](clock::time_point a, clock::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    const auto t_total0 = clock::now();

    CompileResult res;
    res.source = std::string(source);
    res.file_name = file_name;
    res.options = opts;
    res.search_paths = modules_.search_paths();
    res.module_resolver = modules_.resolver();

    const auto t_parse0 = clock::now();
    auto ast = detail::parse_source_cached(source, file_name, res.diagnostics);
    res.timings.parse_ms = ms_since(t_parse0, clock::now());
    if (!ast || res.diagnostics.has_errors()) {
        res.timings.total_ms = ms_since(t_total0, clock::now());
        res.ok = false;
        return res;
    }

    std::filesystem::path root_dir;
    if (!file_name.empty()) {
        std::filesystem::path p(file_name);
        if (p.has_parent_path()) root_dir = p.parent_path();
    }

    // Shared: a kernel's CPU functions are lowered from it when first asked for.
    const auto t_sema0 = clock::now();
    std::shared_ptr<CheckedModule> checked = check_module(*ast, modules_, res.diagnostics, root_dir, opts.entry_name,
                                                          opts.knob_overrides.empty() ? nullptr : &opts.knob_overrides,
                                                          opts.runtime_knobs, opts.telemetry_slots, opts.entry_names);
    res.timings.sema_ms = ms_since(t_sema0, clock::now());
    res.loaded_modules = modules_.custom_modules();
    res.imports = modules_.imported_modules();
    if (!checked || res.diagnostics.has_errors()) {
        res.ok = false;
        return res;
    }
    checked->enable_probes = opts.enable_probes;
    checked->enable_fragment_probes = opts.enable_fragment_probes;
    checked->profile = opts.profile;
    checked->enable_checks = opts.enable_checks;
    checked->trap_non_finite = opts.trap_non_finite;

    res.module_name = checked->module_name;
    res.types = checked->types;
    auto types_ref = std::make_shared<const TypeRegistry>(res.types);
    res.constants = checked->exported_constants;
    res.enums = checked->exported_enums;
    res.probes = checked->probes;
    res.exported_functions = checked->exported_functions;
    for (const auto& [key, index] : checked->global_index) {
        const CheckedParam& g = checked->globals[index];
        if (g.role == ParamRole::Shared) continue;
        res.resources.push_back({g.name, key.substr(0, key.size() - g.name.size() - 2), g.descriptor_set,
                                 g.descriptor_binding, g.type, g.image_format});
    }
    std::sort(res.resources.begin(), res.resources.end(), [](const ResourceInfo& a, const ResourceInfo& b) {
        return a.set != b.set ? a.set < b.set : a.binding < b.binding;
    });

    bool any_explicit_kernel = false;
    for (const auto& fn : checked->functions) {
        if (fn.module_name == checked->module_name && fn.is_entry_kernel) {
            any_explicit_kernel = true;
            break;
        }
    }

    std::vector<const CheckedFunction*> targets;
    if (!opts.entry_names.empty()) {
        for (const std::string& wanted : opts.entry_names) {
            const CheckedFunction* found = nullptr;
            for (const auto& fn : checked->functions) {
                if (fn.module_name == checked->module_name &&
                    (fn.name == wanted || fn.source_name == wanted)) {
                    found = &fn;
                    break;
                }
            }
            if (!found) {
                for (const auto& fn : checked->functions) {
                    if (fn.name == wanted || fn.source_name == wanted) {
                        found = &fn;
                        break;
                    }
                }
            }
            if (!found) {
                res.diagnostics.error(ast->span, "entry function '" + wanted + "' not found in module");
                res.ok = false;
                return res;
            }
            if (std::find(targets.begin(), targets.end(), found) == targets.end()) {
                targets.push_back(found);
            }
        }
    } else {
        for (const auto& fn : checked->functions) {
            if (!opts.entry_name.empty()) {
                if (fn.name == opts.entry_name || fn.source_name == opts.entry_name) {
                    targets.push_back(&fn);
                }
                continue;
            }
            if (fn.module_name != checked->module_name) continue;
            if (opts.compile_all_functions || !any_explicit_kernel || fn.is_entry_kernel) {
                targets.push_back(&fn);
            }
        }
        if (!opts.entry_name.empty() && targets.empty()) {
            res.diagnostics.error(ast->span, "entry function '" + opts.entry_name + "' not found in module");
            res.ok = false;
            return res;
        }
    }

    for (const CheckedFunction* fn : targets) {
        // GPU code is f32: a kernel built for the GPU that reaches f64 is an
        // error at the f64. A @cpu kernel has no GPU build and may use it; a
        // plain function compiled as an entry (no @kernel in the module) has
        // only its CPU build when it does.
        bool gpu_build = opts.emit_spirv && !fn->cpu_only;
        if (fn->cpu_only && fn->stage != Stage::Compute) {
            res.diagnostics.error(fn->span, "'" + fn->source_name + "' is a vertex or fragment stage: it cannot be @cpu");
            continue;
        }
        if (gpu_build && fn->uses_f64) {
            if (fn->is_entry_kernel) {
                res.diagnostics.error(fn->f64_site ? *fn->f64_site : fn->span,
                                      "f64 in GPU kernel '" + fn->source_name +
                                          "': GPU code is f32 (compute in f64 on the CPU and pass f32 offsets from an "
                                          "anchor near the work), or mark the kernel @cpu");
                continue;
            }
            gpu_build = false;
        }
        const auto t_lower0 = clock::now();
        LoweredKernelMir lowered = lower_kernel_to_mir(*checked, *fn, res.diagnostics);
        res.timings.lower_ms += ms_since(t_lower0, clock::now());
        if (res.diagnostics.has_errors()) {
            res.ok = false;
            return res;
        }

        CompiledKernel ck;
        ck.name = fn->source_name;
        ck.types = types_ref;
        ck.is_entry_kernel = fn->is_entry_kernel;
        ck.is_pub = fn->is_pub;
        ck.stage = fn->stage;
        ck.grid_dim = fn->grid_dim;
        ck.local_size_declared = fn->has_explicit_local_size;
        for (int i = 0; i < 3; ++i) {
            ck.local_size[i] = fn->has_explicit_local_size ? fn->local_size[i]
                               : (fn->grid_dim >= 2 ? fn->local_size[i] : opts.local_size[i]);
        }
        ck.params = lowered.param_infos;
        ck.block_bindings = lowered.block_bindings;
        ck.probes = fn->probes;
        ck.probes_compiled = opts.enable_probes && !fn->probes.empty();
        ck.check_labels = std::move(lowered.check_labels);
        ck.profile_functions = std::move(lowered.profile_functions);
        ck.checks_compiled = opts.enable_checks;
        ck.trap_non_finite_compiled = opts.trap_non_finite;
        if (!opts.enable_probes && !fn->probes.empty()) ck.build_probed_variant = detail::probed_variant_builder(res, ck.name);
        ck.build_checked_variant = detail::checked_variant_builder(res, ck.name);
        if (!opts.emit_ptx && ck.stage == Stage::Compute && !fn->cpu_only && !fn->uses_f64) {
            ck.build_ptx_variant = detail::ptx_variant_builder(res, ck.name);
        }
        if (!opts.emit_msl && ck.stage == Stage::Compute && !fn->cpu_only && !fn->uses_f64) {
            ck.build_msl_variant = detail::msl_variant_builder(res, ck.name);
        }
        ck.uses_barriers_or_shared = lowered.uses_barriers_or_shared;
        ck.return_type = fn->return_type;
        ck.return_leaf_kinds = checked->types.flatten_scalars(fn->return_type);
        ck.return_flat_leaves = static_cast<uint32_t>(ck.return_leaf_kinds.size());
        ck.return_byte_size = checked->types.byte_size(fn->return_type);
        ck.uses_f64 = fn->uses_f64;
        ck.cpu_only = fn->cpu_only;
        ck.uses_grid_coords = fn->uses_grid_coords;
        ck.max_stencil_radius = fn->max_stencil_radius;
        ck.stencil_halo[0] = fn->stencil_halo[0];
        ck.stencil_halo[1] = fn->stencil_halo[1];
        ck.stencil_halo[2] = fn->stencil_halo[2];
        for (const auto& rk : checked->runtime_knobs) {
            ck.runtime_knobs.push_back(RuntimeKnobInfo{
                rk.name, rk.module, rk.key, rk.type, rk.byte_offset, rk.byte_size, rk.default_value});
        }
        ck.runtime_knob_bytes = checked->runtime_knob_bytes;
        ck.init_runtime_knobs();
        ck.telemetry_slots = opts.telemetry_slots;
        ck.uses_telemetry = fn->uses_telemetry;
        ck.init_telemetry();

        try {
            const bool emit_text_now = (opts.emit_ptx || opts.emit_msl) && ck.stage == Stage::Compute && !fn->cpu_only && !fn->uses_f64;
            if (opts.optimize_gpu_mir && opts.opt_level > 0 && (gpu_build || emit_text_now) &&
                lowered.gpu_function && lowered.gpu_module) {
                const auto t_opt0 = clock::now();
                brass::GpuOptOptions gpu_opts;
                gpu_opts.opt_level = opts.opt_level;
                // SMT guard elimination asks brass's bitvector solver whether a
                // guard can fail; it runs from opt_level 2, the default, as in
                // new_cpu_build. Superoptimization asks it far more (the engine's
                // shaders compile ~15x slower with it, to no fewer instructions
                // than guard elimination alone) and waits for opt_level 3.
                gpu_opts.enable_superopt = (opts.opt_level >= 3);
                gpu_opts.enable_gpu_superopt = (opts.opt_level >= 3);
                gpu_opts.enable_smt_guard_elim = (opts.opt_level >= 2);
                gpu_opts.enable_fma = !opts.trap_non_finite;
                gpu_opts.enable_load_coalesce = true;
                const brass::verify::GpuKernelContract gpu_contract =
                    ck.build_gpu_contract(lowered.gpu_function);
                gpu_opts.enable_proof_guided_opt = true;
                gpu_opts.contract = &gpu_contract;
                brass::optimize_gpu_function(*lowered.gpu_function, *lowered.gpu_module, gpu_opts);
                res.timings.gpu_opt_ms += ms_since(t_opt0, clock::now());
            }
            const auto t_spv0 = clock::now();
            brass::target::SpirvOptions spv_opts;
            spv_opts.stage = ck.stage;
            spv_opts.local_size_x = ck.local_size[0];
            spv_opts.local_size_y = ck.local_size[1];
            spv_opts.local_size_z = ck.local_size[2];
            spv_opts.local_size_spec_constants = opts.local_size_spec_constants;
            spv_opts.spirv_version = opts.spirv_version;
            spv_opts.loads_through_variable = opts.spirv_loads_through_variable;
            spv_opts.preserve_signed_zero_inf_nan = opts.trap_non_finite;

            if (opts.harden_sandbox && lowered.gpu_function && lowered.gpu_module &&
                ck.stage == Stage::Compute && !fn->cpu_only && !fn->uses_f64 &&
                (gpu_build || emit_text_now)) {
                brass::GpuHardenOptions hopts;
                hopts.sandbox_opts.spirv_opts = spv_opts;
                hopts.sandbox_opts.prover_opts = ck.build_gpu_prover_options(lowered.gpu_function);
                hopts.sandbox_opts.verify_spirv = true;
                hopts.sandbox_opts.run_smt_prover = true;
                hopts.sandbox_opts.max_smt_spirv_words = 3072;
                hopts.sandbox_opts.debug_ctx = &lowered.gpu_module->debug_context();
                hopts.fuel_opts.max_loop_iterations = opts.sandbox_max_loop_iterations;
                hopts.fuel_opts.debug_ctx = &lowered.gpu_module->debug_context();
                hopts.clamp_opts.debug_ctx = &lowered.gpu_module->debug_context();

                const brass::GpuHardenResult hres =
                    brass::harden_and_verify_gpu_sandbox(*lowered.gpu_function, hopts);
                const brass::GpuSandboxResult& sr =
                    hres.passed() ? hres.final_sandbox :
                    (hres.final_sandbox.spirv_checked() ? hres.final_sandbox : hres.initial_sandbox);
                KernelSandboxReport sb;
                sb.passed = hres.passed();
                sb.portability_ok = sr.portability_ok;
                sb.spirv_parsed = sr.spirv_parsed;
                sb.memory_safe = sr.memory_safe;
                sb.barrier_uniform = sr.barrier_uniform;
                sb.global_bounds_proven = sr.global_bounds_proven;
                sb.proof_tier = sr.proof_tier;
                sb.hardening_tier = hres.tier;
                sb.shared_accesses_proven = sr.shared_accesses_proven;
                sb.global_accesses_proven = sr.global_accesses_proven;
                sb.barriers_proven = sr.barriers_proven;
                sb.collectives_proven = sr.collectives_proven;
                sb.clamped_global_loads = hres.clamp.clamped_global_loads;
                sb.clamped_global_stores = hres.clamp.clamped_global_stores;
                sb.clamped_shared_loads = hres.clamp.clamped_shared_loads;
                sb.clamped_shared_stores = hres.clamp.clamped_shared_stores;
                sb.skipped_proven_accesses = hres.clamp.skipped_proven_accesses;
                sb.loops_fuel_instrumented = hres.fuel.loops_fuel_instrumented;
                sb.violations = hres.violations;
                if (sb.violations.empty() && !hres.passed()) sb.violations = sr.violations;
                sb.diagnostic = hres.diagnostic.empty() ? sr.diagnostic : hres.diagnostic;
                ck.precomputed_sandbox_ = std::move(sb);
            }

            if (lowered.gpu_function && ck.stage == Stage::Compute && !fn->cpu_only && !fn->uses_f64) {
                brass::DiagnosticReporter port_diag;
                ck.gpu_portability_ok = brass::verify_gpu_portability(*lowered.gpu_function, {}, &port_diag);
                if (!ck.gpu_portability_ok) {
                    ck.gpu_portability_violations.push_back(port_diag.format_all());
                }
            }
            if (gpu_build) {
                ck.spirv = brass::target::SpirvTarget::compile(*lowered.gpu_function, spv_opts);
                res.timings.spirv_ms += ms_since(t_spv0, clock::now());
                ck.function_costs = detail::function_costs(*lowered.gpu_function, lowered.gpu_module->debug_context(), ck.name);
                if (opts.emit_spirv_disassembly) {
                    ck.spirv_disassembly = brass::target::SpirvTarget::dump_function(*lowered.gpu_function, spv_opts);
                }

                for (auto& p : ck.params) {
                    if (p.mir_param_count > 0 && p.mir_param_index < ck.spirv.params.size()) {
                        p.push_constant_offset = ck.spirv.params[p.mir_param_index].offset;
                        uint32_t total_sz = 0;
                        for (uint32_t k = 0; k < p.mir_param_count && (p.mir_param_index + k) < ck.spirv.params.size(); ++k) {
                            total_sz += ck.spirv.params[p.mir_param_index + k].size;
                        }
                        p.push_constant_size = total_sz;
                    }
                }

                if (opts.verify_spirv_equivalence && ck.stage == Stage::Compute) {
                    auto eq = brass::verify::verify_spirv_equivalence(*lowered.gpu_function, spv_opts);
                    ck.spirv_equivalent = eq.is_equivalent();
                }

                if (ck.precomputed_sandbox_.has_value() && ck.precomputed_sandbox_->passed &&
                    !ck.spirv.words.empty()) {
                    auto& sb = *ck.precomputed_sandbox_;
                    brass::verify::GpuMemorySafetyResult mem;
                    mem.status = sb.memory_safe ? brass::verify::EquivStatus::ProvenEquivalent
                                                : brass::verify::EquivStatus::Unknown;
                    mem.shared_accesses_proven = static_cast<uint32_t>(sb.shared_accesses_proven);
                    mem.global_accesses_proven = static_cast<uint32_t>(sb.global_accesses_proven);

                    brass::verify::BarrierUniformityResult bar;
                    bar.status = sb.barrier_uniform ? brass::verify::EquivStatus::ProvenEquivalent
                                                    : brass::verify::EquivStatus::Unknown;
                    bar.barriers_proven = static_cast<uint32_t>(sb.barriers_proven);
                    bar.collectives_proven = static_cast<uint32_t>(sb.collectives_proven);

                    const uint32_t clamped = static_cast<uint32_t>(
                        sb.clamped_global_loads + sb.clamped_global_stores +
                        sb.clamped_shared_loads + sb.clamped_shared_stores);
                    sb.proof_receipt = brass::verify::issue_gpu_proof_receipt(
                        ck.spirv.words, ck.build_gpu_contract(lowered.gpu_function),
                        mem, bar, sb.hardening_tier, clamped);
                }
            }

            if (lowered.gpu_function) {
                detail::emit_optional_gpu_targets(opts, *fn, *lowered.gpu_function, ck);
                if (lowered.gpu_module && !fn->cpu_only && !fn->uses_f64) {
                    ck.gpu_mir_entry_ = lowered.gpu_function->name();
                    ck.gpu_mir_module_ = std::shared_ptr<brass::Module>(std::move(lowered.gpu_module));
                }
            }

            if (opts.compile_cpu && has_cpu_lowering(*fn)) {
                auto cpu = detail::new_cpu_build(opts);
                // The CPU functions from the checked module, into the build.
                auto lower = [checked, fn, bindings = lowered.block_bindings,
                              labels = ck.check_labels](CompiledKernel::CpuBuild& b,
                                                        DiagnosticBag& diags) {
                    LoweredKernelMir cpu_mir;
                    cpu_mir.block_bindings = bindings;
                    cpu_mir.check_labels = labels;
                    lower_kernel_cpu_to_mir(*checked, *fn, cpu_mir, diags);
                    b.module = std::move(cpu_mir.cpu_module);
                    b.point = cpu_mir.cpu_point_function;
                    b.grid = cpu_mir.cpu_grid_function;
                    b.grid_lanes = cpu_mir.cpu_grid_lanes ? cpu_mir.cpu_grid_lanes : 1;
                    b.shared_bytes = cpu_mir.cpu_shared_bytes;
                };
                if (gpu_build) {
                    // Lowered the first time the kernel runs on the CPU.
                    cpu->lower = [lower](CompiledKernel::CpuBuild& b) {
                        DiagnosticBag diags;
                        lower(b, diags);
                        if (diags.has_errors()) b.error = diags.format_all();
                    };
                } else {
                    // The CPU is its only build: lowered now, its errors the compile's.
                    lower(*cpu, res.diagnostics);
                    if (res.diagnostics.has_errors()) {
                        res.ok = false;
                        return res;
                    }
                }
                if (!fn->uses_barriers_or_shared && !fn->uses_grid_coords &&
                    !fn->uses_telemetry && ck.runtime_knobs.empty() &&
                    !ck.checks_compiled && !ck.trap_non_finite_compiled && !ck.probes_compiled) {
                    cpu->lower_direct_mir = [checked, fn](std::shared_ptr<const brass::Module>& out_mod,
                                                          std::string& out_entry,
                                                          std::string& out_err) {
                        lower_kernel_direct_cpu_mir(*checked, *fn, out_mod, out_entry, &out_err);
                    };
                }
                if (!fn->uses_barriers_or_shared && !fn->uses_grid_coords && !fn->return_type.is_void()) {
                    detail::install_point_batch_builder(*cpu, checked, fn, lowered.block_bindings, ck.check_labels);
                }
                ck.cpu_ = std::move(cpu);
            }
            ck.code_hash = detail::code_hash(ck);
        } catch (const std::exception& ex) {
            res.diagnostics.error(fn->span, std::string("backend compilation error: ") + ex.what());
            res.ok = false;
            return res;
        }

        res.kernels.push_back(std::move(ck));
    }

    res.timings.total_ms = ms_since(t_total0, clock::now());
    res.ok = !res.diagnostics.has_errors();
    return res;
}

CompileResult Compiler::compile_file(
    const std::filesystem::path& path,
    const CompileOptions& opts) {
    CompileResult res;
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        res.diagnostics.error({path.string(), 1, 1, 0, 0},
                              "could not open kernel file '" + path.string() + "'");
        res.ok = false;
        return res;
    }
    std::ostringstream ss;
    ss << ifs.rdbuf();
    return compile_source(ss.str(), path.string(), opts);
}

CompileResult compile_source(
    std::string_view source,
    std::string file_name,
    const CompileOptions& opts) {
    Compiler compiler;
    return compiler.compile_source(source, std::move(file_name), opts);
}

CompileResult compile_file(
    const std::filesystem::path& path,
    const CompileOptions& opts) {
    Compiler compiler;
    return compiler.compile_file(path, opts);
}

} // namespace brokernel
