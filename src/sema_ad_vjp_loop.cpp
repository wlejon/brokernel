// Per-iteration checkpointed dynamic loop lowering (`while`, `for (init; cond; step)`,
// and runtime-bounded / large `for i in lo..hi`) + CompileResult::compile_vjp entry.
#include "sema_ad_vjp_internal.h"

#include <algorithm>
#include <set>
#include <sstream>

namespace brokernel::detail {

namespace {

void collect_assigned_vars(const Stmt* s, std::set<std::string>& out) {
    if (!s) return;
    if (s->kind == Stmt::Kind::Assign && s->assign_target) {
        const Expr* root = s->assign_target.get();
        while (root && (root->kind == Expr::Kind::Field || root->kind == Expr::Kind::Index)) {
            root = root->lhs.get();
        }
        if (root && root->kind == Expr::Kind::Ident) out.insert(root->name);
    }
    for (const auto& b : s->body) collect_assigned_vars(b.get(), out);
    for (const auto& b : s->else_body) collect_assigned_vars(b.get(), out);
    collect_assigned_vars(s->for_init.get(), out);
    collect_assigned_vars(s->for_step.get(), out);
}

std::string sanitize_vjp_ident(std::string s) {
    for (char& c : s) {
        if (c == ':' || c == '/' || c == '\\' || c == '<' || c == '>' || c == ',') c = '_';
    }
    return s;
}

const ConstInfo* find_vjp_knob(const CheckedModule& checked, const std::string& name) {
    for (const auto& c : checked.exported_constants) {
        if (!c.is_knob) continue;
        if (c.name == name || (c.module + "::" + c.name) == name) return &c;
    }
    return nullptr;
}

std::string store_type_str(const Type& t, const char* qualifier) {
    return std::string(qualifier) + "<" + t.element_type().to_string() + ", " + std::to_string(t.dimension) + ">";
}

} // namespace

void VjpBuilder::lower_dynamic_loop(const Stmt* s, Env& env) {
    const int lid = next_loop_id++;
    const std::string lid_s = std::to_string(lid);
    if (!dynamic_loops) {
        refuse(s->span, "how often this loop runs is not known when it compiles");
        return;
    }
    const uint32_t cap = std::max<uint32_t>(max_loop_iters, 1u);

    auto dl = std::make_shared<VjpDynamicLoop>();
    dl->loop_id = lid;
    dl->count_var = "_lcnt_" + lid_s;
    dl->mask_var = env.mask_var;

    // Collect variables mutated inside the loop (excluding newly declared loop-local vars).
    std::set<std::string> assigned;
    collect_assigned_vars(s, assigned);

    // Handle ForC init / ForRange loop counter as a loop-carried raw variable.
    bool has_loop_iv = false;
    std::string loop_iv_name;
    Type loop_iv_type = Type::i32();
    std::string loop_iv_init_expr;
    std::string loop_cond_str;
    std::string loop_step_var_update;

    Env cond_env = env;

    // 1. Register all mutated outer diff_vars as loop-carried checkpointed float/vec variables.
    std::vector<std::string> mod_diff_names;
    for (const std::string& name : assigned) {
        if (env.diff_vars.count(name)) mod_diff_names.push_back(name);
    }
    std::sort(mod_diff_names.begin(), mod_diff_names.end());

    // 2. Register all mutated outer raw_vars as loop-carried checkpointed raw variables.
    std::vector<std::string> mod_raw_names;
    for (const std::string& name : assigned) {
        if (env.raw_vars.count(name) && !env.diff_vars.count(name)) mod_raw_names.push_back(name);
    }
    std::sort(mod_raw_names.begin(), mod_raw_names.end());

    // Add ForRange / ForC induction variable to raw_vars list if declared by the loop header.
    if (s->kind == Stmt::Kind::ForRange) {
        has_loop_iv = true;
        loop_iv_name = s->var_name;
        loop_iv_type = s->resolved_var_type.is_integer() ? s->resolved_var_type : Type::i32();
        loop_iv_init_expr = emit_raw(s->range_start.get(), env);
    } else if (s->kind == Stmt::Kind::ForC && s->for_init) {
        if (s->for_init->kind == Stmt::Kind::Var || s->for_init->kind == Stmt::Kind::Let) {
            has_loop_iv = true;
            loop_iv_name = s->for_init->var_name;
            loop_iv_type = s->for_init->resolved_var_type;
            loop_iv_init_expr = s->for_init->init_expr ? emit_raw(s->for_init->init_expr.get(), env)
                                                       : vjp_zero_literal(loop_iv_type);
        } else {
            lower_stmt(s->for_init.get(), env, false);
        }
    }

    // Emit declarations of mutable loop-carried state variables & per-iteration checkpoint arrays.
    for (size_t m = 0; m < mod_diff_names.size(); ++m) {
        const std::string& vname = mod_diff_names[m];
        const int pre_id = env.diff_vars[vname];
        const Type& vt = tape[static_cast<size_t>(pre_id)].type;
        VjpLoopDiffVar dv;
        dv.var_name = vname;
        dv.type = vt;
        dv.state_var = "_lv_" + lid_s + "_" + std::to_string(m);
        dv.tape_var = "_lt_" + lid_s + "_" + std::to_string(m);
        dv.pre_outer_id = pre_id;
        fwd << indent << "var " << dv.state_var << ": " << vt.to_string() << " = "
            << tape[static_cast<size_t>(pre_id)].name << ";\n";
        fwd << indent << "var " << dv.tape_var << ": array<" << vt.to_string() << ", " << cap << ">;\n";
        cond_env.diff_vars.erase(vname);
        cond_env.raw_vars[vname] = dv.state_var;
        dl->diff_vars.push_back(std::move(dv));
    }

    for (size_t r = 0; r < mod_raw_names.size(); ++r) {
        const std::string& rname = mod_raw_names[r];
        if (has_loop_iv && rname == loop_iv_name) continue;
        Type rt = env.raw_var_types.count(rname) ? env.raw_var_types[rname] : Type::i32();
        VjpLoopRawVar rv;
        rv.var_name = rname;
        rv.type = rt;
        rv.state_var = "_lr_" + lid_s + "_" + std::to_string(dl->raw_vars.size());
        rv.tape_var = "_ltr_" + lid_s + "_" + std::to_string(dl->raw_vars.size());
        fwd << indent << "var " << rv.state_var << ": " << rt.to_string() << " = " << env.raw_vars[rname] << ";\n";
        fwd << indent << "var " << rv.tape_var << ": array<" << rt.to_string() << ", " << cap << ">;\n";
        cond_env.raw_vars[rname] = rv.state_var;
        cond_env.raw_var_types[rname] = rt;
        cond_env.const_ints.erase(rname);
        dl->raw_vars.push_back(std::move(rv));
    }

    std::string iv_state_var;
    if (has_loop_iv) {
        VjpLoopRawVar rv;
        rv.var_name = loop_iv_name;
        rv.type = loop_iv_type;
        rv.state_var = "_lr_" + lid_s + "_" + std::to_string(dl->raw_vars.size());
        rv.tape_var = "_ltr_" + lid_s + "_" + std::to_string(dl->raw_vars.size());
        iv_state_var = rv.state_var;
        fwd << indent << "var " << rv.state_var << ": " << loop_iv_type.to_string() << " = " << loop_iv_init_expr << ";\n";
        fwd << indent << "var " << rv.tape_var << ": array<" << loop_iv_type.to_string() << ", " << cap << ">;\n";
        cond_env.raw_vars[loop_iv_name] = rv.state_var;
        cond_env.raw_var_types[loop_iv_name] = loop_iv_type;
        cond_env.const_ints.erase(loop_iv_name);
        dl->raw_vars.push_back(std::move(rv));
    }

    std::string range_end_var;
    std::string range_step_var;
    if (s->kind == Stmt::Kind::ForRange) {
        range_end_var = "_lhi_" + lid_s;
        fwd << indent << "let " << range_end_var << ": " << loop_iv_type.to_string() << " = "
            << emit_raw(s->range_end.get(), env) << ";\n";
        range_step_var = "_lst_" + lid_s;
        std::string st_s = s->range_step ? emit_raw(s->range_step.get(), env) : "1";
        fwd << indent << "let " << range_step_var << ": " << loop_iv_type.to_string() << " = " << st_s << ";\n";
        loop_cond_str = "(" + iv_state_var + (s->inclusive_range ? " <= " : " < ") + range_end_var + ")";
    } else {
        loop_cond_str = s->cond ? emit_raw(s->cond.get(), cond_env) : "true";
    }

    fwd << indent << "var " << dl->count_var << ": i32 = 0;\n";

    // 3. Lower a single loop iteration body using a child VjpBuilder!
    VjpBuilder body_b(mod, diags);
    body_b.diff_stores = diff_stores;
    body_b.diff_knobs = diff_knobs;
    body_b.knob_list = knob_list;
    body_b.param_names = param_names;
    body_b.write_store_cotangents = write_store_cotangents;
    body_b.temp_prefix = "_bt" + lid_s + "_";
    body_b.cond_prefix = "_bc" + lid_s + "_";
    body_b.indent = indent + (env.mask_var.empty() ? "    " : "        ");
    body_b.max_loop_iters = max_loop_iters;
    body_b.max_nodes = max_nodes;
    body_b.next_loop_id = next_loop_id + 100;

    Env body_env;
    body_env.raw_vars = cond_env.raw_vars;
    body_env.raw_var_types = cond_env.raw_var_types;
    body_env.call_stack = env.call_stack;
    body_env.mask_var = ""; // loop itself is guarded by dl->mask_var

    // Bind outer read-only diff_vars as LoopOuterRef nodes inside body_b.
    std::set<std::string> mod_diff_set(mod_diff_names.begin(), mod_diff_names.end());
    std::vector<std::string> outer_diff_names;
    for (const auto& [k, _] : env.diff_vars) {
        if (!mod_diff_set.count(k)) outer_diff_names.push_back(k);
    }
    std::sort(outer_diff_names.begin(), outer_diff_names.end());
    for (const std::string& oname : outer_diff_names) {
        const int outer_id = env.diff_vars[oname];
        const VjpTapeNode& onode = tape[static_cast<size_t>(outer_id)];
        VjpTapeNode ref;
        ref.op = VjpTapeNode::Op::LoopOuterRef;
        ref.type = onode.type;
        ref.name = onode.name; // directly references outer immutable temp!
        ref.loop_var_idx = outer_id;
        ref.active = onode.active;
        body_env.diff_vars[oname] = body_b.push_node(std::move(ref));
    }

    // Bind loop-carried diff_vars as LoopVarIn nodes reading `dv.state_var`.
    for (size_t m = 0; m < dl->diff_vars.size(); ++m) {
        auto& dv = dl->diff_vars[m];
        VjpTapeNode in_n;
        in_n.op = VjpTapeNode::Op::LoopVarIn;
        in_n.type = dv.type;
        in_n.name = body_b.fresh_temp();
        in_n.loop_var_idx = static_cast<int>(m);
        in_n.active = true; // conservative: may become active via loop body or subsequent iterations
        body_b.fwd << body_b.indent << "let " << in_n.name << ": " << dv.type.to_string()
                   << " = " << dv.state_var << ";\n";
        dv.body_in_id = body_b.push_node(std::move(in_n));
        body_env.diff_vars[dv.var_name] = dv.body_in_id;
        body_env.raw_vars.erase(dv.var_name);
    }

    if (!body_b.open_scope(s->body, body_env)) {
        failed = true;
        return;
    }
    for (const auto& bs : s->body) {
        body_b.lower_stmt(bs.get(), body_env, false);
        if (body_b.failed) {
            failed = true;
            return;
        }
    }

    // Capture end-of-iteration body tape IDs for every loop-carried diff_var.
    for (auto& dv : dl->diff_vars) {
        dv.body_end_id = body_env.diff_vars[dv.var_name];
    }

    // Build step update statements for forward loop (mutated raw vars + ForC step / ForRange step).
    std::ostringstream fwd_updates;
    const std::string ind_loop = body_b.indent;
    for (const auto& dv : dl->diff_vars) {
        fwd_updates << ind_loop << dv.state_var << " = "
                    << body_b.tape[static_cast<size_t>(dv.body_end_id)].name << ";\n";
    }
    for (const auto& rv : dl->raw_vars) {
        if (has_loop_iv && rv.var_name == loop_iv_name) continue;
        if (body_env.raw_vars.count(rv.var_name) && body_env.raw_vars[rv.var_name] != rv.state_var) {
            fwd_updates << ind_loop << rv.state_var << " = " << body_env.raw_vars[rv.var_name] << ";\n";
        }
    }
    if (s->kind == Stmt::Kind::ForRange) {
        fwd_updates << ind_loop << iv_state_var << " += " << range_step_var << ";\n";
    } else if (s->kind == Stmt::Kind::ForC && s->for_step) {
        const Stmt* st = s->for_step.get();
        if (st->kind == Stmt::Kind::Assign && st->assign_target && st->assign_target->kind == Expr::Kind::Ident) {
            const std::string& tname = st->assign_target->name;
            std::string lhs_s = body_env.raw_vars.count(tname) ? body_env.raw_vars[tname] : tname;
            std::string rhs_s = body_b.emit_raw(st->assign_value.get(), body_env);
            if (st->compound_op.has_value()) {
                const char* op_s = (*st->compound_op == BinaryOp::Add) ? "+=" :
                                   (*st->compound_op == BinaryOp::Sub) ? "-=" : "*=";
                if (*st->compound_op != BinaryOp::Add && *st->compound_op != BinaryOp::Sub &&
                    *st->compound_op != BinaryOp::Mul) {
                    refuse(st->span, "a loop steps by '+=', '-=' or '*='");
                    return;
                }
                fwd_updates << ind_loop << lhs_s << " " << op_s << " " << rhs_s << ";\n";
            } else {
                fwd_updates << ind_loop << lhs_s << " = " << rhs_s << ";\n";
            }
        }
    }

    // 4. Emit the forward dynamic loop with per-iteration checkpointing!
    std::string loop_hdr_ind = indent;
    if (!env.mask_var.empty()) {
        fwd << indent << "if (" << env.mask_var << ") {\n";
        loop_hdr_ind = indent + "    ";
    }
    fwd << loop_hdr_ind << "while (" << dl->count_var << " < " << cap << " && (" << loop_cond_str << ")) {\n";
    for (const auto& dv : dl->diff_vars) {
        fwd << ind_loop << dv.tape_var << "[" << dl->count_var << "] = " << dv.state_var << ";\n";
    }
    for (const auto& rv : dl->raw_vars) {
        fwd << ind_loop << rv.tape_var << "[" << dl->count_var << "] = " << rv.state_var << ";\n";
    }
    fwd << body_b.fwd.str();
    fwd << fwd_updates.str();
    fwd << ind_loop << dl->count_var << " += 1;\n";
    fwd << loop_hdr_ind << "}\n";
    if (!env.mask_var.empty()) {
        fwd << indent << "}\n";
    }

    // Save body forward code and body tape into DynamicLoop for reverse replay.
    dl->body_fwd_code = body_b.fwd.str();
    dl->body_tape = std::move(body_b.tape);
    dl->body_seeds = std::move(body_b.seeds);

    // 5. Push DynamicLoop node FIRST, then LoopOut nodes AFTER it so reverse sweep sees post-loop
    //    uses -> LoopOut (no-op) -> DynamicLoop (reads _adj_<out_id>, reverses loop, writes _adj_<pre_id>).
    VjpTapeNode loop_node;
    loop_node.op = VjpTapeNode::Op::DynamicLoop;
    loop_node.type = Type::f32();
    loop_node.name = fresh_temp();
    loop_node.active = true;
    loop_node.dyn_loop = dl;
    push_node(std::move(loop_node));

    for (auto& dv : dl->diff_vars) {
        VjpTapeNode out_n;
        out_n.op = VjpTapeNode::Op::LoopOut;
        out_n.type = dv.type;
        out_n.name = fresh_temp();
        out_n.active = true;
        fwd << indent << "let " << out_n.name << ": " << dv.type.to_string() << " = " << dv.state_var << ";\n";
        dv.out_outer_id = push_node(std::move(out_n));
        env.diff_vars[dv.var_name] = dv.out_outer_id;
    }

    // Update modified outer raw_vars to point to their post-loop mutable state variables.
    for (const auto& rv : dl->raw_vars) {
        if (has_loop_iv && rv.var_name == loop_iv_name) continue;
        env.raw_vars[rv.var_name] = rv.state_var;
        env.const_ints.erase(rv.var_name);
    }
}

} // namespace brokernel::detail

namespace brokernel {

CompileResult CompileResult::compile_vjp(std::string_view fn_name, const VjpOptions& opts) const {
    using namespace detail;
    CompileResult out;
    if (opts.store_params.empty() && opts.knob_names.empty()) {
        out.diagnostics.error({file_name, 1, 1, 0, 0},
                              "compile_vjp: at least one store_param or knob_name is required");
        return out;
    }

    Compiler inspect_comp;
    for (const auto& sp : search_paths) inspect_comp.add_search_path(sp);
    for (const auto& [mn, ms] : loaded_modules) inspect_comp.register_module(mn, ms);
    if (module_resolver) inspect_comp.set_module_resolver(module_resolver);

    DiagnosticBag inspect_diags;
    auto ast = parse_source(source, file_name, inspect_diags);
    if (!ast || inspect_diags.has_errors()) {
        out.diagnostics.merge_from(inspect_diags);
        return out;
    }
    std::filesystem::path root_dir = std::filesystem::path(file_name).parent_path();
    auto checked = check_module(*ast, inspect_comp.modules(), inspect_diags, root_dir, {},
                                options.knob_overrides.empty() ? nullptr : &options.knob_overrides,
                                true);
    if (!checked || inspect_diags.has_errors()) {
        out.diagnostics.merge_from(inspect_diags);
        return out;
    }
    const CheckedFunction* target = checked->find_function(fn_name);
    if (!target) {
        out.diagnostics.error({file_name, 1, 1, 0, 0},
                              "compile_vjp: function '" + std::string(fn_name) + "' not found");
        return out;
    }

    bool scalar_mode = target->return_type.is_f32();
    bool step_mode = target->return_type.is_void();
    if (!scalar_mode && !step_mode) {
        out.diagnostics.error(target->span,
                              "compile_vjp: target function must return 'f32' or 'void' (with write_store outputs), got '" +
                                  target->return_type.to_string() + "'");
        return out;
    }

    uint32_t gdim = opts.grid_dim;
    bool has_grid_param = false;
    for (const auto& p : target->params) {
        if (p.role == ParamRole::Grid) {
            has_grid_param = true;
            if (gdim == 0) gdim = p.type.dimension;
            else if (p.type.dimension != gdim) {
                out.diagnostics.error(p.span, "compile_vjp: grid_dim does not match target function's grid<D>");
                return out;
            }
            break;
        }
    }
    if (gdim == 0) gdim = 1;
    if (gdim > 3) {
        out.diagnostics.error(target->span, "compile_vjp: grid_dim must be 1, 2, or 3");
        return out;
    }

    VjpBuilder builder(*checked, out.diagnostics);
    builder.max_loop_iters = std::max<uint32_t>(opts.max_loop_iters, 1u);
    builder.dynamic_loops = opts.dynamic_loops;
    builder.max_nodes = opts.max_nodes;

    std::vector<const CheckedParam*> diff_store_order;
    for (const std::string& sp_name : opts.store_params) {
        const CheckedParam* found = nullptr;
        for (const auto& p : target->params) {
            if (p.name == sp_name) { found = &p; break; }
        }
        if (!found || found->role != ParamRole::Store || !found->type.element_type().is_f32() ||
            found->access == AccessMode::Write) {
            out.diagnostics.error(target->span,
                                  "compile_vjp: store_param '" + sp_name + "' must be a readable f32 store parameter");
            return out;
        }
        builder.diff_stores[sp_name] = found->type.dimension;
        diff_store_order.push_back(found);
    }

    for (const std::string& kname : opts.knob_names) {
        const ConstInfo* ki = find_vjp_knob(*checked, kname);
        if (!ki || !ki->type.is_float() || ki->type.scalar != ScalarKind::F32 ||
            (!ki->type.is_scalar() && !ki->type.is_vector())) {
            out.diagnostics.error(target->span,
                                  "compile_vjp: @knob '" + kname + "' not found or not f32/vec<f32>");
            return out;
        }
        std::string canonical = ki->module.empty() ? ki->name : (ki->module + "::" + ki->name);
        int kidx = static_cast<int>(builder.knob_list.size());
        builder.diff_knobs[canonical] = kidx;
        builder.diff_knobs[ki->name] = kidx;
        builder.knob_list.push_back(ki);
    }

    bool any_write_store = false;
    for (const auto& p : target->params) {
        if (p.role == ParamRole::Store && p.access == AccessMode::Write) {
            if (!p.type.element_type().is_f32()) {
                out.diagnostics.error(p.span, "compile_vjp: write_store outputs must be f32");
                return out;
            }
            builder.write_store_cotangents[p.name] = "_d_" + p.name;
            any_write_store = true;
        }
    }
    if (step_mode && !any_write_store) {
        out.diagnostics.error(target->span, "compile_vjp: void kernel has no write_store<f32, D> output parameters");
        return out;
    }

    VjpBuilder::Env root_env;
    for (const auto& p : target->params) {
        builder.param_names.insert(p.name);
        if (p.role == ParamRole::Scalar || p.role == ParamRole::Vector) {
            root_env.raw_vars[p.name] = p.name;
            root_env.raw_var_types[p.name] = p.type;
        }
    }
    std::vector<const Stmt*> body;
    body.reserve(target->body.size());
    for (const auto& s : target->body) body.push_back(s.get());
    const int ret_id = builder.lower_body(body, root_env, true);
    if (builder.failed) return out;
    if (scalar_mode) builder.seeds.push_back({"__seed", ret_id, ""});

    std::ostringstream bwd;
    builder.emit_backward(bwd, opts.subgroup_reduce_knobs);

    const std::string synth_name =
        !opts.kernel_name.empty() ? opts.kernel_name : "vjp_" + sanitize_vjp_ident(std::string(fn_name));
    std::ostringstream synth_src;
    synth_src << source << "\n" << builder.alias_imports(builder.fwd.str() + bwd.str());
    if (target->cpu_only) synth_src << "@cpu ";
    synth_src << "@kernel @grid(" << gdim << ") pub fn " << synth_name << "(";
    bool comma = false;
    auto put_param = [&](const std::string& decl) {
        if (comma) synth_src << ", ";
        synth_src << decl;
        comma = true;
    };
    if (!has_grid_param) {
        put_param("_gg: grid<" + std::to_string(gdim) + ">");
    }
    for (const auto& p : target->params) {
        if (step_mode && p.role == ParamRole::Store && p.access == AccessMode::Write) {
            put_param("_d_" + p.name + ": " + store_type_str(p.type, "read_store"));
        } else {
            put_param(p.name + ": " + p.type.to_string());
        }
    }
    if (scalar_mode && !opts.unit_seed) {
        put_param("__seed: f32");
    }
    for (const CheckedParam* sp : diff_store_order) {
        put_param("_d_" + sp->name + ": " + store_type_str(sp->type, "rw_store"));
    }
    if (!builder.knob_list.empty()) {
        put_param("__grad_knobs: rw_store<f32, 1>");
    }
    synth_src << ") {\n";
    if (scalar_mode && opts.unit_seed) synth_src << "    let __seed: f32 = 1.0;\n";
    synth_src << builder.fwd.str() << bwd.str() << "}\n";

    Compiler synth;
    for (const auto& sp : search_paths) synth.add_search_path(sp);
    for (const auto& [mn, ms] : loaded_modules) synth.register_module(mn, ms);
    if (module_resolver) synth.set_module_resolver(module_resolver);

    CompileOptions copts = options;
    copts.runtime_knobs = true;
    copts.entry_name = synth_name;
    copts.compile_all_functions = false;
    CompileResult vjp_res = synth.compile_source(synth_src.str(), file_name, copts);
    if (vjp_res.ok) {
        for (const auto& src_k : kernels) {
            for (const auto& dst_k : vjp_res.kernels) {
                dst_k.adopt_knob_values(src_k);
            }
        }
    }
    return vjp_res;
}

} // namespace brokernel
