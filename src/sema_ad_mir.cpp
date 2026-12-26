// Direct Brass MIR AD (build_vjp / build_hvp / Revolve checkpointing),
// SMT adjoint verification (verify_autodiff), and cross-boundary `.bk` <-> `brotensor`
// elementwise prologue/epilogue fusion.
#include "compile_internal.h"
#include "lowering_internal.h"
#include "parser_internal.h"
#include "sema_internal.h"

#include <brass/codegen/kernel_jit.hpp>
#include <brass/mir/autodiff.hpp>
#include <brass/mir/builder.hpp>
#include <brass/mir/module.hpp>
#include <brass/target/spirv_target.hpp>
#include <brass/verify/autodiff_verify.hpp>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <memory>
#include <sstream>

namespace brokernel {

namespace {

std::string fmt_f32_lit(float v) {
    std::ostringstream oss;
    oss << std::setprecision(9) << v;
    std::string s = oss.str();
    if (s.find('.') == std::string::npos && s.find('e') == std::string::npos && s.find('E') == std::string::npos) {
        s += ".0";
    }
    return s;
}

std::string apply_fused_ops_expr(std::string expr, const std::vector<CompileResult::FusedElemOp>& ops) {
    for (const auto& op : ops) {
        if (op.op == "add") expr = "((" + expr + ") + " + fmt_f32_lit(op.scalar) + ")";
        else if (op.op == "mul") expr = "((" + expr + ") * " + fmt_f32_lit(op.scalar) + ")";
        else if (op.op == "neg") expr = "(-(" + expr + "))";
        else if (op.op == "abs") expr = "abs(" + expr + ")";
        else if (op.op == "sqrt") expr = "sqrt(max(" + expr + ", 1e-12))";
        else if (op.op == "square") expr = "((" + expr + ") * (" + expr + "))";
        else if (op.op == "exp") expr = "exp(" + expr + ")";
        else if (op.op == "log") expr = "log(max(" + expr + ", 1e-12))";
        else if (op.op == "tanh") expr = "tanh(" + expr + ")";
        else if (op.op == "relu") expr = "max(" + expr + ", 0.0)";
        else if (op.op == "sigmoid") expr = "(1.0 / (1.0 + exp(-(" + expr + "))))";
        else if (op.op == "silu") expr = "((" + expr + ") / (1.0 + exp(-(" + expr + "))))";
    }
    return expr;
}

/// Checks if `s` at position `pos` has an identifier boundary on both ends.
bool is_ident_char(char c) noexcept {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
           (c >= '0' && c <= '9') || c == '_';
}

/// Rewrites `store_name[idx]` reads (when not followed by `=` assignment) in `body_src`
/// by wrapping each read expression in `prologue_ops`.
std::string rewrite_store_reads(const std::string& src, const std::string& store_name,
                                const std::vector<CompileResult::FusedElemOp>& ops) {
    if (store_name.empty() || ops.empty()) return src;
    std::string out;
    out.reserve(src.size() + 128);
    size_t i = 0;
    while (i < src.size()) {
        if (i + store_name.size() < src.size() &&
            src.compare(i, store_name.size(), store_name) == 0 &&
            (i == 0 || !is_ident_char(src[i - 1])) &&
            src[i + store_name.size()] == '[') {
            // Find matching ']'
            size_t j = i + store_name.size() + 1;
            int depth = 1;
            while (j < src.size() && depth > 0) {
                if (src[j] == '[') ++depth;
                else if (src[j] == ']') --depth;
                ++j;
            }
            // Skip whitespace to check if followed by '=' (not '==')
            size_t k = j;
            while (k < src.size() && (src[k] == ' ' || src[k] == '\t')) ++k;
            const bool is_lhs_assign = (k < src.size() && src[k] == '=' && (k + 1 >= src.size() || src[k + 1] != '='));
            if (!is_lhs_assign && depth == 0) {
                std::string raw_read = src.substr(i, j - i);
                out += apply_fused_ops_expr(raw_read, ops);
                i = j;
                continue;
            }
        }
        out.push_back(src[i++]);
    }
    return out;
}

/// Rewrites `store_name[idx] = rhs;` statements by wrapping `rhs` in `epilogue_ops`.
std::string rewrite_store_writes(const std::string& src, const std::string& store_name,
                                 const std::vector<CompileResult::FusedElemOp>& ops) {
    if (store_name.empty() || ops.empty()) return src;
    std::string out;
    out.reserve(src.size() + 128);
    size_t i = 0;
    while (i < src.size()) {
        if (i + store_name.size() < src.size() &&
            src.compare(i, store_name.size(), store_name) == 0 &&
            (i == 0 || !is_ident_char(src[i - 1])) &&
            src[i + store_name.size()] == '[') {
            size_t j = i + store_name.size() + 1;
            int depth = 1;
            while (j < src.size() && depth > 0) {
                if (src[j] == '[') ++depth;
                else if (src[j] == ']') --depth;
                ++j;
            }
            size_t k = j;
            while (k < src.size() && (src[k] == ' ' || src[k] == '\t')) ++k;
            if (depth == 0 && k < src.size() && src[k] == '=' && (k + 1 >= src.size() || src[k + 1] != '=')) {
                // Find terminating ';' at paren depth 0
                size_t semi = k + 1;
                int pdepth = 0;
                while (semi < src.size() && !(src[semi] == ';' && pdepth == 0)) {
                    if (src[semi] == '(' || src[semi] == '[') ++pdepth;
                    else if (src[semi] == ')' || src[semi] == ']') --pdepth;
                    ++semi;
                }
                if (semi < src.size() && src[semi] == ';') {
                    std::string lhs = src.substr(i, k + 1 - i);
                    std::string rhs = src.substr(k + 1, semi - (k + 1));
                    out += lhs + " " + apply_fused_ops_expr(rhs, ops) + ";";
                    i = semi + 1;
                    continue;
                }
            }
        }
        out.push_back(src[i++]);
    }
    return out;
}

/// Lowers a single scalar `.bk` function (f32/i32 params -> f32) directly into a clean
/// `brass::Module` for direct Brass MIR AD (`build_vjp`, `build_hvp`, `verify_autodiff`).
struct LoweredScalarMir {
    std::shared_ptr<brass::Module> mod;
    brass::Function* fn = nullptr;
    size_t param_count = 0;
    std::vector<bool> param_is_fp;
    bool is_gpu_kernel = false;
    std::string error;
};

LoweredScalarMir lower_function_to_brass_mir(const CompileResult& res, std::string_view fn_name) {
    LoweredScalarMir out;
    Compiler inspect_comp;
    for (const auto& sp : res.search_paths) inspect_comp.add_search_path(sp);
    for (const auto& [mn, ms] : res.loaded_modules) inspect_comp.register_module(mn, ms);
    if (res.module_resolver) inspect_comp.set_module_resolver(res.module_resolver);

    DiagnosticBag diags;
    auto ast = parse_source(res.source, res.file_name, diags);
    if (!ast || diags.has_errors()) {
        out.error = diags.format_all();
        return out;
    }
    std::filesystem::path root_dir = std::filesystem::path(res.file_name).parent_path();
    auto checked = check_module(*ast, inspect_comp.modules(), diags, root_dir, {},
                                res.options.knob_overrides.empty() ? nullptr : &res.options.knob_overrides,
                                true);
    if (!checked || diags.has_errors()) {
        out.error = diags.format_all();
        return out;
    }
    const CheckedFunction* target = checked->find_function(fn_name);
    if (!target) {
        out.error = "function '" + std::string(fn_name) + "' not found";
        return out;
    }

    // Try direct CPU MIR first for pure scalar functions (clean f64 SSA MIR, ideal for HVP/Revolve/SMT).
    if (target->grid_dim == 0 && !target->uses_grid_coords && !target->uses_barriers_or_shared) {
        const_cast<CheckedFunction*>(target)->is_entry_kernel = true;
        std::shared_ptr<const brass::Module> cmod;
        std::string entry;
        std::string derr;
        if (lower_kernel_direct_cpu_mir(*checked, *target, cmod, entry, &derr)) {
            out.mod = std::const_pointer_cast<brass::Module>(cmod);
            out.fn = out.mod->get_function(entry);
            out.is_gpu_kernel = false;
        } else {
            out.error = derr;
            return out;
        }
    } else {
        LoweredKernelMir lkm = lower_kernel_to_mir(*checked, *target, diags);
        if (!lkm.gpu_module || !lkm.gpu_function || diags.has_errors()) {
            out.error = diags.has_errors() ? diags.format_all() : "failed to lower GPU kernel to Brass MIR";
            return out;
        }
        out.mod = std::shared_ptr<brass::Module>(std::move(lkm.gpu_module));
        out.fn = lkm.gpu_function;
        out.is_gpu_kernel = true;
    }

    if (!out.fn) {
        out.error = "lowered Brass MIR function missing";
        return out;
    }
    out.param_count = out.fn->param_count();
    for (size_t i = 0; i < out.fn->param_count(); ++i) {
        out.param_is_fp.push_back(out.fn->param_type(i).is_any_float());
    }
    return out;
}

brass::verify::AdVerifyOptions verify_options(const CompileResult::VjpOptions& opts) {
    brass::verify::AdVerifyOptions v;
    v.input_lo = opts.verify_domain_lo;
    v.input_hi = opts.verify_domain_hi;
    v.export_smt2 = opts.verify_emit_smt2;
    return v;
}

const char* ad_status_name(brass::verify::AdCheckStatus st) {
    switch (st) {
        case brass::verify::AdCheckStatus::Proven:         return "proven";
        case brass::verify::AdCheckStatus::Skipped:        return "skipped";
        case brass::verify::AdCheckStatus::Unknown:        return "unknown";
        case brass::verify::AdCheckStatus::Counterexample: return "counterexample";
    }
    return "unknown";
}

CompileResult::AdVerifyReport to_report(const brass::verify::AdVerificationCertificate& cert,
                                        const brass::verify::AdVerifyOptions& vopts,
                                        bool is_gpu_kernel) {
    CompileResult::AdVerifyReport rep;
    rep.duality_proven = (cert.duality == brass::verify::AdCheckStatus::Proven);
    rep.nan_safe = (cert.nan_safe == brass::verify::AdCheckStatus::Proven);
    rep.race_status = ad_status_name(cert.race_free);
    // Pure scalar functions have no concurrent threads or buffers, so Skipped
    // is vacuously race-free; on GPU kernels, Skipped only means no shared
    // memory was present (global buffer stores are not proven race-free).
    rep.race_free = (cert.race_free == brass::verify::AdCheckStatus::Proven) ||
                    (!is_gpu_kernel && cert.race_free == brass::verify::AdCheckStatus::Skipped);
    rep.queries_proven = cert.queries_proven;
    rep.duality_method = cert.duality_method;
    rep.nan_method = cert.nan_method;
    rep.race_detail = cert.race_detail;
    if (is_gpu_kernel && cert.race_free == brass::verify::AdCheckStatus::Skipped) {
        rep.race_detail = "no shared-memory operations (global buffer stores not checked)";
    }
    rep.smt2_duality = cert.smt2_duality;
    rep.domain_lo = vopts.input_lo;
    rep.domain_hi = vopts.input_hi;
    rep.ok = cert.all_proven() && rep.race_free && !cert.has_counterexample();
    if (!cert.counterexamples.empty()) {
        rep.diagnostic = cert.counterexamples[0].property + ": " + cert.counterexamples[0].detail;
    }
    return rep;
}

} // namespace

CompileResult::MirAdResult CompileResult::compile_mir_vjp(std::string_view fn_name, const VjpOptions& opts) const {
    MirAdResult out;
    LoweredScalarMir lowered = lower_function_to_brass_mir(*this, fn_name);
    if (!lowered.fn) {
        out.diagnostic = "compile_mir_vjp: " + lowered.error;
        return out;
    }

    brass::AdConfig cfg;
    cfg.max_loop_tape_iters = std::max<uint32_t>(opts.max_loop_iters, 1u);
    cfg.checkpoint_slots = opts.checkpoint_slots;
    cfg.checkpoint_segment_len = std::max<uint32_t>(opts.checkpoint_segment_len, 1u);
    cfg.enable_subgroup_reduction = opts.subgroup_reduce_knobs;
    cfg.nan_safe_guards = true;
    cfg.prune_dead_primal = true;

    const bool is_f64_ret = (lowered.fn->return_type() == brass::Type::f64());
    const bool single_fp_scalar =
        is_f64_ret &&
        std::count(lowered.param_is_fp.begin(), lowered.param_is_fp.end(), true) == 1 &&
        lowered.fn->param_count() <= 4;
    cfg.return_single_grad = single_fp_scalar;

    brass::AdResult vjp = brass::build_vjp(*lowered.mod, *lowered.fn, cfg);
    if (!vjp.ok) {
        out.diagnostic = "compile_mir_vjp: " + vjp.diagnostic;
        return out;
    }

    out.loop_count = vjp.loop_count;
    out.revolve_loops_checkpointed = vjp.revolve_loops_checkpointed;
    out.tape_alloca_bytes = vjp.tape_alloca_bytes;
    out.shared_barriers_reversed = vjp.shared_barriers_reversed;
    out.pruned_dead_insts = vjp.pruned_dead_insts;

    if (opts.verify_certificate) {
        brass::AdResult jvp = brass::build_jvp(*lowered.mod, *lowered.fn, cfg);
        const auto vopts = verify_options(opts);
        auto cert = brass::verify::verify_autodiff(
            *lowered.fn, jvp.ok ? jvp.diff_fn : nullptr, vjp.diff_fn, cfg, vopts);
        out.certificate = to_report(cert, vopts, lowered.is_gpu_kernel);
    }

    // Compile SPIR-V when target is a GPU kernel (void return with pointers).
    if (lowered.is_gpu_kernel) {
        brass::target::SpirvOptions spv_opts;
        spv_opts.stage = brass::target::SpirvStage::Compute;
        spv_opts.local_size_x = 64;
        auto spv = brass::target::SpirvTarget::compile(*vjp.diff_fn, spv_opts);
        out.spirv_words = std::move(spv.words);
    }

    // Provide a host JIT evaluator for scalar f64 Bronze-ABI functions.
    if (is_f64_ret) {
        auto jit = std::make_shared<brass::codegen::KernelJit>();
        auto compiled = std::make_shared<brass::codegen::KernelFunction>(jit->compile(*vjp.diff_fn));
        if (compiled->is_valid()) {
            const size_t n_in = lowered.fn->param_count();
            const size_t n_act = vjp.activity.resolved_active_params.size();
            const bool ret_single = single_fp_scalar;
            const auto param_types = lowered.fn->param_types();
            out.eval_cpu = [jit, compiled, n_in, n_act, ret_single, param_types](const std::vector<float>& args) -> std::vector<float> {
                const double seed = (args.size() > n_in) ? static_cast<double>(args[n_in]) : 1.0;
                if (ret_single && n_in == 1) {
                    return {static_cast<float>(compiled->as<double(*)(double, double)>()(args[0], seed))};
                }
                if (ret_single && n_in == 2 && param_types[0] == brass::Type::f64() && param_types[1] == brass::Type::i32()) {
                    return {static_cast<float>(compiled->as<double(*)(double, int32_t, double)>()(
                        args[0], static_cast<int32_t>(args[1]), seed))};
                }
                if (!ret_single && n_in == 1 && n_act == 1) {
                    double g0 = 0.0;
                    compiled->as<void(*)(double, double, double*)>()(args[0], seed, &g0);
                    return {static_cast<float>(g0)};
                }
                if (!ret_single && n_in == 2 && n_act == 2) {
                    double g0 = 0.0, g1 = 0.0;
                    compiled->as<void(*)(double, double, double, double*, double*)>()(args[0], args[1], seed, &g0, &g1);
                    return {static_cast<float>(g0), static_cast<float>(g1)};
                }
                if (!ret_single && n_in == 3 && n_act == 3) {
                    double g0 = 0.0, g1 = 0.0, g2 = 0.0;
                    compiled->as<void(*)(double, double, double, double, double*, double*, double*)>()(
                        args[0], args[1], args[2], seed, &g0, &g1, &g2);
                    return {static_cast<float>(g0), static_cast<float>(g1), static_cast<float>(g2)};
                }
                return {};
            };
        }
    }

    out.ok = true;
    return out;
}

CompileResult::MirAdResult CompileResult::compile_mir_hvp(std::string_view fn_name, const VjpOptions& opts) const {
    MirAdResult out;
    LoweredScalarMir lowered = lower_function_to_brass_mir(*this, fn_name);
    if (!lowered.fn) {
        out.diagnostic = "compile_mir_hvp: " + lowered.error;
        return out;
    }

    brass::AdConfig cfg;
    cfg.max_loop_tape_iters = std::max<uint32_t>(opts.max_loop_iters, 1u);
    cfg.checkpoint_slots = opts.checkpoint_slots;
    cfg.checkpoint_segment_len = std::max<uint32_t>(opts.checkpoint_segment_len, 1u);
    cfg.nan_safe_guards = true;
    cfg.prune_dead_primal = true;

    brass::AdResult hvp = brass::build_hvp(*lowered.mod, *lowered.fn, cfg);
    if (!hvp.ok) {
        out.diagnostic = "compile_mir_hvp: " + hvp.diagnostic;
        return out;
    }

    out.loop_count = hvp.loop_count;
    out.revolve_loops_checkpointed = hvp.revolve_loops_checkpointed;
    out.tape_alloca_bytes = hvp.tape_alloca_bytes;
    out.pruned_dead_insts = hvp.pruned_dead_insts;

    auto jit = std::make_shared<brass::codegen::KernelJit>();
    auto compiled = std::make_shared<brass::codegen::KernelFunction>(jit->compile(*hvp.diff_fn));
    if (compiled->is_valid()) {
        const size_t n_in = lowered.fn->param_count();
        const bool ret_f64 = (hvp.diff_fn->return_type() == brass::Type::f64());
        out.eval_cpu = [jit, compiled, n_in, ret_f64](const std::vector<float>& args) -> std::vector<float> {
            // args: [x0..x_{n-1}, v0..v_{n-1}]
            if (ret_f64 && n_in == 1 && args.size() >= 2) {
                auto f = compiled->as<double(*)(double, double, double)>();
                return {static_cast<float>(f(args[0], 1.0, args[1]))};
            }
            if (!ret_f64 && n_in == 2 && args.size() >= 4) {
                double g0 = 0.0, g1 = 0.0, h0 = 0.0, h1 = 0.0;
                compiled->as<void(*)(double, double, double, double*, double*, double, double, double*, double*)>()(
                    args[0], args[1], 1.0, &g0, &g1, args[2], args[3], &h0, &h1);
                return {static_cast<float>(h0), static_cast<float>(h1)};
            }
            if (!ret_f64 && n_in == 3 && args.size() >= 6) {
                double g0 = 0.0, g1 = 0.0, g2 = 0.0, h0 = 0.0, h1 = 0.0, h2 = 0.0;
                compiled->as<void(*)(double, double, double, double, double*, double*, double*,
                                     double, double, double, double*, double*, double*)>()(
                    args[0], args[1], args[2], 1.0, &g0, &g1, &g2,
                    args[3], args[4], args[5], &h0, &h1, &h2);
                return {static_cast<float>(h0), static_cast<float>(h1), static_cast<float>(h2)};
            }
            return {};
        };
    }

    out.ok = true;
    return out;
}

CompileResult::AdVerifyReport CompileResult::verify_ad(std::string_view fn_name, const VjpOptions& opts) const {
    AdVerifyReport rep;
    LoweredScalarMir lowered = lower_function_to_brass_mir(*this, fn_name);
    if (!lowered.fn) {
        rep.diagnostic = "verify_ad: " + lowered.error;
        return rep;
    }

    brass::AdConfig cfg;
    cfg.max_loop_tape_iters = std::max<uint32_t>(opts.max_loop_iters, 1u);
    cfg.checkpoint_slots = opts.checkpoint_slots;
    cfg.nan_safe_guards = true;
    cfg.prune_dead_primal = true;

    brass::AdResult jvp = brass::build_jvp(*lowered.mod, *lowered.fn, cfg);
    brass::AdResult vjp = brass::build_vjp(*lowered.mod, *lowered.fn, cfg);
    if (!vjp.ok) {
        rep.diagnostic = "verify_ad: VJP synthesis failed: " + vjp.diagnostic;
        return rep;
    }

    const auto vopts = verify_options(opts);
    auto cert = brass::verify::verify_autodiff(
        *lowered.fn, jvp.ok ? jvp.diff_fn : nullptr, vjp.diff_fn, cfg, vopts);
    return to_report(cert, vopts, lowered.is_gpu_kernel);
}

CompileResult CompileResult::compile_fused(std::string_view fn_name, const FusedKernelSpec& spec) const {
    CompileResult out;
    // Locate `fn <fn_name>(` in source and clone/rewrite its body into a new fused kernel.
    const std::string needle = "fn " + std::string(fn_name) + "(";
    const size_t fn_pos = source.find(needle);
    if (fn_pos == std::string::npos) {
        out.diagnostics.error({file_name, 1, 1, 0, 0},
                              "compile_fused: function '" + std::string(fn_name) + "' not found in source");
        return out;
    }
    // Walk backward to include `@kernel @grid(D) pub ` prefix on the same/preceding attributes.
    size_t decl_start = fn_pos;
    while (decl_start > 0 && source[decl_start - 1] != '\n') --decl_start;
    while (decl_start > 0) {
        size_t prev_end = decl_start - 1;
        size_t prev_start = prev_end;
        while (prev_start > 0 && source[prev_start - 1] != '\n') --prev_start;
        std::string line = source.substr(prev_start, prev_end - prev_start);
        size_t first = line.find_first_not_of(" \t\r");
        if (first != std::string::npos && line[first] == '@') {
            decl_start = prev_start;
        } else {
            break;
        }
    }

    // Find matching function body `{ ... }`
    const size_t brace_open = source.find('{', fn_pos);
    if (brace_open == std::string::npos) {
        out.diagnostics.error({file_name, 1, 1, 0, 0}, "compile_fused: malformed function body");
        return out;
    }
    int depth = 1;
    size_t pos = brace_open + 1;
    while (pos < source.size() && depth > 0) {
        if (source[pos] == '{') ++depth;
        else if (source[pos] == '}') --depth;
        ++pos;
    }
    if (depth != 0) {
        out.diagnostics.error({file_name, 1, 1, 0, 0}, "compile_fused: unmatched '{' in function body");
        return out;
    }

    const std::string new_name = spec.fused_name.empty() ? (std::string(fn_name) + "_fused") : spec.fused_name;
    std::string header = source.substr(decl_start, brace_open - decl_start);
    const size_t name_in_hdr = header.find(needle);
    if (name_in_hdr != std::string::npos) {
        header.replace(name_in_hdr, needle.size(), "fn " + new_name + "(");
    }
    std::string body = source.substr(brace_open, pos - brace_open);
    body = rewrite_store_reads(body, spec.prologue_store, spec.prologue_ops);
    body = rewrite_store_writes(body, spec.epilogue_store, spec.epilogue_ops);

    std::string fused_src = source + "\n\n" + header + body + "\n";

    Compiler comp;
    for (const auto& sp : search_paths) comp.add_search_path(sp);
    for (const auto& [mn, ms] : loaded_modules) comp.register_module(mn, ms);
    if (module_resolver) comp.set_module_resolver(module_resolver);

    CompileOptions fused_opts = options;
    return comp.compile_source(fused_src, file_name, fused_opts);
}

} // namespace brokernel
