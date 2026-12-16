#include "sema_ad_internal.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <map>
#include <set>

namespace brokernel::detail {

bool is_ad_diff_type(const Type& t, const TypeRegistry& types) {
    if (t.is_float()) return true;
    if (t.is_array()) return is_ad_diff_type(t.element_type(), types);
    if (t.is_struct()) {
        if (const StructDef* sdef = types.find_struct(t.struct_id)) {
            for (const auto& f : sdef->fields) {
                if (is_ad_diff_type(f.type, types)) return true;
            }
        }
    }
    return false;
}

// ---- Activity: what depends on the target ----------------------------------
//
// A value is active when it depends on what is differentiated: a diff var,
// the target knob, or a call to a function that reads the knob. A call
// with nothing active has a zero derivative and is left alone, and a call
// with some active arguments gets a JVP specialised to them: an inactive
// parameter has no tangent, so its uses (a hash, an index, a bitcast) are
// never differentiated.
bool AdSynthesizer::fn_reads_knob(const std::string& name) {
    if (target_knob_key.empty()) return false;
    auto it = reads_knob_memo.find(name);
    if (it != reads_knob_memo.end()) return it->second;
    reads_knob_memo[name] = false;  // a cycle adds nothing
    const CheckedFunction* f = ctx.out->find_function(name);
    bool r = false;
    if (f) {
        for (const auto& s : f->body) {
            if (stmt_reads_knob(s.get())) { r = true; break; }
        }
    }
    reads_knob_memo[name] = r;
    return r;
}

bool AdSynthesizer::expr_reads_knob(const Expr* e) {
    if (!e || target_knob_key.empty()) return false;
    if (e->knob_key == target_knob_key) return true;
    if (e->kind == Expr::Kind::Call && ctx.out->find_function(e->name) && fn_reads_knob(e->name)) return true;
    if (expr_reads_knob(e->lhs.get()) || expr_reads_knob(e->rhs.get()) || expr_reads_knob(e->cond.get())) return true;
    for (const auto& a : e->args) if (expr_reads_knob(a.get())) return true;
    for (const auto& f : e->fields) if (expr_reads_knob(f.value.get())) return true;
    return false;
}

bool AdSynthesizer::stmt_reads_knob(const Stmt* s) {
    if (!s) return false;
    for (const Expr* e : {s->init_expr.get(), s->assign_target.get(), s->assign_value.get(), s->cond.get(),
                          s->range_start.get(), s->range_end.get(), s->range_step.get(), s->expr.get()}) {
        if (expr_reads_knob(e)) return true;
    }
    for (const auto& b : s->body) if (stmt_reads_knob(b.get())) return true;
    for (const auto& b : s->else_body) if (stmt_reads_knob(b.get())) return true;
    return stmt_reads_knob(s->for_init.get()) || stmt_reads_knob(s->for_step.get());
}

// active == nullptr: the entry's signature (see ensure_jvp_function).
// Otherwise one flag per parameter; the JVP takes tangents for the active
// differentiable ones only, and its name says which.
std::string AdSynthesizer::build_jvp_function(const std::string& fn_name, const std::vector<bool>* active) {
        std::string jvp_name = target_knob_key.empty()
                                   ? ("__ad_jvp_" + fn_name)
                                   : ("__ad_jvp_" + fn_name + "_knob_" + knob_suffix);
        if (active) {
            jvp_name += "_a";
            for (bool a : *active) jvp_name += a ? '1' : '0';
        }
        if (ctx.out->find_function(jvp_name)) return jvp_name;

        const CheckedFunction* orig_ptr = ctx.out->find_function(fn_name);
        if (!orig_ptr) return fn_name;
        std::vector<StmtPtr> orig_body;
        orig_body.reserve(orig_ptr->body.size());
        for (const auto& s : orig_ptr->body) orig_body.push_back(clone_stmt(s.get()));

        CheckedFunction jvp;
        jvp.span = orig_ptr->span;
        jvp.name = jvp_name;
        jvp.source_name = jvp_name;
        jvp.module_name = orig_ptr->module_name;
        jvp.is_entry_kernel = false;
        jvp.is_pub = false;
        jvp.stage = orig_ptr->stage;
        jvp.required_stage = orig_ptr->required_stage;
        jvp.return_type = orig_ptr->return_type;
        jvp.uses_f64 = orig_ptr->uses_f64;
        jvp.f64_site = orig_ptr->f64_site;
        jvp.uses_grid_coords = orig_ptr->uses_grid_coords;
        jvp.uses_descriptors = orig_ptr->uses_descriptors;
        jvp.uses_textures = orig_ptr->uses_textures;
        jvp.grid_dim = orig_ptr->grid_dim;

        std::set<std::string> saved_vars = diff_vars;
        diff_vars.clear();

        for (size_t i = 0; i < orig_ptr->params.size(); ++i) {
            const auto& p = orig_ptr->params[i];
            jvp.params.push_back(p);
            if (!is_diff_type(p.type, ctx.out->types)) continue;
            if (active && !(i < active->size() && (*active)[i])) continue;
            CheckedParam dp = p;
            dp.name = "_d_" + p.name;
            jvp.params.push_back(std::move(dp));
            if (active || target_knob_key.empty()) diff_vars.insert(p.name);
        }
        if (!target_knob_key.empty()) {
            CheckedParam dk;
            dk.span = orig_ptr->span;
            dk.name = "_d_knob";
            dk.type = target_knob_type;
            dk.role = target_knob_type.is_scalar() ? ParamRole::Scalar : ParamRole::Vector;
            jvp.params.push_back(std::move(dk));
        }

        jvp.body = diff_stmt_list(orig_body);
        diff_vars = std::move(saved_vars);

        size_t idx = ctx.out->functions.size();
        ctx.out->functions.push_back(std::move(jvp));
        ctx.fn_instances[jvp_name] = idx;
        return jvp_name;
    }

    ExprPtr AdSynthesizer::diff_lvalue(const Expr* target) {
        if (!target) return nullptr;
        if (target->kind == Expr::Kind::Ident) {
            if (diff_vars.count(target->name)) {
                return make_ident("_d_" + target->name, target->resolved_type, target->span);
            }
            return nullptr;
        }
        if (target->kind == Expr::Kind::Field) {
            ExprPtr base = diff_lvalue(target->lhs.get());
            if (!base) return nullptr;
            auto fld = std::make_unique<Expr>();
            fld->kind = Expr::Kind::Field;
            fld->span = target->span;
            fld->name = target->name;
            fld->lhs = std::move(base);
            fld->resolved_type = target->resolved_type;
            return fld;
        }
        if (target->kind == Expr::Kind::Index) {
            ExprPtr base = diff_lvalue(target->lhs.get());
            if (!base) return nullptr;
            auto idx = std::make_unique<Expr>();
            idx->kind = Expr::Kind::Index;
            idx->span = target->span;
            idx->lhs = std::move(base);
            for (const auto& a : target->args) idx->args.push_back(clone_expr(a.get()));
            idx->resolved_type = target->resolved_type;
            return idx;
        }
        return nullptr;
    }

    ExprPtr AdSynthesizer::diff_expr(const Expr* e) {
        if (!e) return make_float_lit(0.0, ScalarKind::F32, {});
        const Type& t = e->resolved_type;
        const SourceSpan& sp = e->span;
        if (!is_diff_type(t, ctx.out->types)) {
            return make_zero_expr(t, ctx.out->types, sp);
        }
        if (!target_knob_key.empty() && !e->knob_key.empty()) {
            if (e->knob_key == target_knob_key) {
                return make_ident("_d_knob", t, sp);
            }
            return make_zero_expr(t, ctx.out->types, sp);
        }
        switch (e->kind) {
            case Expr::Kind::IntLit:
            case Expr::Kind::FloatLit:
            case Expr::Kind::BoolLit:
            case Expr::Kind::StringLit:
                return make_zero_expr(t, ctx.out->types, sp);

            case Expr::Kind::Ident:
                if (diff_vars.count(e->name)) {
                    return make_ident("_d_" + e->name, t, sp);
                }
                return make_zero_expr(t, ctx.out->types, sp);

            case Expr::Kind::Path:
                return make_zero_expr(t, ctx.out->types, sp);

            case Expr::Kind::Unary:
                if (e->unary_op == UnaryOp::Neg) {
                    return make_unary(UnaryOp::Neg, diff_expr(e->lhs.get()), t, sp);
                }
                if (e->unary_op == UnaryOp::Pos) {
                    return diff_expr(e->lhs.get());
                }
                return make_zero_expr(t, ctx.out->types, sp);

            case Expr::Kind::Binary: {
                const Expr* l = e->lhs.get();
                const Expr* r = e->rhs.get();
                switch (e->binary_op) {
                    case BinaryOp::Add:
                        return make_binary(BinaryOp::Add, diff_expr(l), diff_expr(r), t, sp);
                    case BinaryOp::Sub:
                        return make_binary(BinaryOp::Sub, diff_expr(l), diff_expr(r), t, sp);
                    case BinaryOp::Mul: {
                        ExprPtr t1 = make_binary(BinaryOp::Mul, diff_expr(l), clone_expr(r), t, sp);
                        ExprPtr t2 = make_binary(BinaryOp::Mul, clone_expr(l), diff_expr(r), t, sp);
                        return make_binary(BinaryOp::Add, std::move(t1), std::move(t2), t, sp);
                    }
                    case BinaryOp::Div: {
                        ExprPtr num1 = make_binary(BinaryOp::Mul, diff_expr(l), clone_expr(r), t, sp);
                        ExprPtr num2 = make_binary(BinaryOp::Mul, clone_expr(l), diff_expr(r), t, sp);
                        ExprPtr num = make_binary(BinaryOp::Sub, std::move(num1), std::move(num2), t, sp);
                        ExprPtr den = make_binary(BinaryOp::Mul, clone_expr(r), clone_expr(r), t, sp);
                        return make_binary(BinaryOp::Div, std::move(num), std::move(den), t, sp);
                    }
                    default:
                        return make_zero_expr(t, ctx.out->types, sp);
                }
            }

            case Expr::Kind::Select: {
                auto sel = std::make_unique<Expr>();
                sel->kind = Expr::Kind::Select;
                sel->span = sp;
                sel->cond = clone_expr(e->cond.get());
                sel->lhs = diff_expr(e->lhs.get());
                sel->rhs = diff_expr(e->rhs.get());
                sel->resolved_type = t;
                return sel;
            }

            case Expr::Kind::Cast: {
                if (e->lhs && e->lhs->resolved_type.is_float() && t.is_float()) {
                    auto c = std::make_unique<Expr>();
                    c->kind = Expr::Kind::Cast;
                    c->span = sp;
                    c->lhs = diff_expr(e->lhs.get());
                    c->target_type = clone_type_expr(e->target_type.get());
                    c->resolved_type = t;
                    return c;
                }
                return make_zero_expr(t, ctx.out->types, sp);
            }

            case Expr::Kind::Field: {
                auto fld = std::make_unique<Expr>();
                fld->kind = Expr::Kind::Field;
                fld->span = sp;
                fld->name = e->name;
                fld->lhs = diff_expr(e->lhs.get());
                fld->resolved_type = t;
                return fld;
            }

            case Expr::Kind::Index: {
                auto idx = std::make_unique<Expr>();
                idx->kind = Expr::Kind::Index;
                idx->span = sp;
                idx->lhs = diff_expr(e->lhs.get());
                for (const auto& a : e->args) idx->args.push_back(clone_expr(a.get()));
                idx->resolved_type = t;
                return idx;
            }

            case Expr::Kind::StructLit: {
                auto sl = std::make_unique<Expr>();
                sl->kind = Expr::Kind::StructLit;
                sl->span = sp;
                sl->name = e->name;
                sl->path = e->path;
                sl->target_type = clone_type_expr(e->target_type.get());
                sl->resolved_type = t;
                for (const auto& f : e->fields) {
                    FieldInit fi;
                    fi.span = f.span;
                    fi.name = f.name;
                    fi.value = diff_expr(f.value.get());
                    sl->fields.push_back(std::move(fi));
                }
                return sl;
            }

            case Expr::Kind::MethodCall: {
                bool dep = expr_uses_diff_var(e->lhs.get(), diff_vars, target_knob_key);
                for (const auto& a : e->args) {
                    if (expr_uses_diff_var(a.get(), diff_vars, target_knob_key)) dep = true;
                }
                if (dep && is_diff_type(t, ctx.out->types)) {
                    ctx.diags.error(sp, "automatic differentiation does not support method call '" +
                                            e->name + "' with differentiated arguments");
                }
                return make_zero_expr(t, ctx.out->types, sp);
            }

            case Expr::Kind::Call:
                return diff_call(e);
        }
        return make_zero_expr(t, ctx.out->types, sp);
    }

    std::vector<StmtPtr> AdSynthesizer::diff_stmt_list(const std::vector<StmtPtr>& stmts) {
        std::vector<StmtPtr> out;
        for (const auto& s : stmts) {
            diff_stmt(s.get(), out);
        }
        return out;
    }

    void AdSynthesizer::diff_stmt(const Stmt* s, std::vector<StmtPtr>& out) {
        if (!s) return;
        const SourceSpan& sp = s->span;
        switch (s->kind) {
            case Stmt::Kind::Block: {
                auto blk = std::make_unique<Stmt>();
                blk->kind = Stmt::Kind::Block;
                blk->span = sp;
                blk->attributes = s->attributes;
                blk->body = diff_stmt_list(s->body);
                out.push_back(std::move(blk));
                break;
            }
            case Stmt::Kind::Let:
            case Stmt::Kind::Var: {
                bool is_var = (s->kind == Stmt::Kind::Var);
                const Type& vt = s->resolved_var_type;
                // A `let` is active only when its value is; a `var` may be
                // assigned an active value later, so it always is.
                const bool active = is_var || !s->init_expr || is_active(s->init_expr.get());
                if (!s->is_shared && is_diff_type(vt, ctx.out->types) && active) {
                    ExprPtr d_init = s->init_expr ? diff_expr(s->init_expr.get()) : make_zero_expr(vt, ctx.out->types, sp);
                    out.push_back(make_let_stmt("_d_" + s->var_name, vt, std::move(d_init), sp, is_var));
                    diff_vars.insert(s->var_name);
                }
                out.push_back(clone_stmt(s));
                break;
            }
            case Stmt::Kind::Assign: {
                ExprPtr d_target = diff_lvalue(s->assign_target.get());
                if (d_target) {
                    ExprPtr expanded_rhs;
                    if (s->compound_op.has_value()) {
                        expanded_rhs = make_binary(*s->compound_op, clone_expr(s->assign_target.get()),
                                                   clone_expr(s->assign_value.get()), s->assign_target->resolved_type, sp);
                    } else {
                        expanded_rhs = clone_expr(s->assign_value.get());
                    }
                    ExprPtr d_rhs = diff_expr(expanded_rhs.get());
                    auto dassign = std::make_unique<Stmt>();
                    dassign->kind = Stmt::Kind::Assign;
                    dassign->span = sp;
                    dassign->assign_target = std::move(d_target);
                    dassign->assign_value = std::move(d_rhs);
                    out.push_back(std::move(dassign));
                }
                out.push_back(clone_stmt(s));
                break;
            }
            case Stmt::Kind::If: {
                auto st = std::make_unique<Stmt>();
                st->kind = Stmt::Kind::If;
                st->span = sp;
                st->attributes = s->attributes;
                st->cond = clone_expr(s->cond.get());
                st->body = diff_stmt_list(s->body);
                st->else_body = diff_stmt_list(s->else_body);
                out.push_back(std::move(st));
                break;
            }
            case Stmt::Kind::ForRange: {
                auto st = std::make_unique<Stmt>();
                st->kind = Stmt::Kind::ForRange;
                st->span = sp;
                st->attributes = s->attributes;
                st->var_name = s->var_name;
                st->var_type = clone_type_expr(s->var_type.get());
                st->resolved_var_type = s->resolved_var_type;
                st->inclusive_range = s->inclusive_range;
                st->range_start = clone_expr(s->range_start.get());
                st->range_end = clone_expr(s->range_end.get());
                st->range_step = clone_expr(s->range_step.get());
                st->body = diff_stmt_list(s->body);
                out.push_back(std::move(st));
                break;
            }
            case Stmt::Kind::ForC: {
                auto st = std::make_unique<Stmt>();
                st->kind = Stmt::Kind::ForC;
                st->span = sp;
                st->attributes = s->attributes;
                if (s->for_init) {
                    if (s->for_init->kind == Stmt::Kind::Let || s->for_init->kind == Stmt::Kind::Var) {
                        const Type& vt = s->for_init->resolved_var_type;
                        if (is_diff_type(vt, ctx.out->types)) {
                            out.push_back(make_let_stmt("_d_" + s->for_init->var_name, vt,
                                s->for_init->init_expr ? diff_expr(s->for_init->init_expr.get()) : make_zero_expr(vt, ctx.out->types, sp),
                                sp, true));
                            diff_vars.insert(s->for_init->var_name);
                        }
                    }
                    st->for_init = clone_stmt(s->for_init.get());
                }
                st->cond = clone_expr(s->cond.get());
                st->body = diff_stmt_list(s->body);
                if (s->for_step) {
                    std::vector<StmtPtr> step_stmts;
                    diff_stmt(s->for_step.get(), step_stmts);
                    if (step_stmts.size() == 1) {
                        st->for_step = std::move(step_stmts[0]);
                    } else if (step_stmts.size() > 1) {
                        auto blk = std::make_unique<Stmt>();
                        blk->kind = Stmt::Kind::Block;
                        blk->span = s->for_step->span;
                        blk->body = std::move(step_stmts);
                        st->for_step = std::move(blk);
                    }
                }
                out.push_back(std::move(st));
                break;
            }
            case Stmt::Kind::While: {
                auto st = std::make_unique<Stmt>();
                st->kind = Stmt::Kind::While;
                st->span = sp;
                st->attributes = s->attributes;
                st->cond = clone_expr(s->cond.get());
                st->body = diff_stmt_list(s->body);
                out.push_back(std::move(st));
                break;
            }
            case Stmt::Kind::Return: {
                if (s->expr) {
                    out.push_back(make_return_stmt(diff_expr(s->expr.get()), sp));
                } else {
                    out.push_back(clone_stmt(s));
                }
                break;
            }
            case Stmt::Kind::Break:
            case Stmt::Kind::Continue:
            case Stmt::Kind::Expr:
                out.push_back(clone_stmt(s));
                break;
        }
    }

std::string synthesize_knob_jvp_function(
    SemaContext& ctx,
    const std::string& inst_name,
    const std::string& target_knob_key,
    const Type& knob_type,
    const std::string& knob_suffix) {
    AdSynthesizer ad{ctx, {}, target_knob_key, knob_type, knob_suffix, {}};
    return ad.ensure_jvp_function(inst_name);
}

std::string synthesize_grad_wrapper(
    SemaContext& ctx,
    const std::string& inst_name,
    const std::vector<CheckedParam>& base_params,
    const Type& x_type,
    const Type& f_ret,
    const SourceSpan& sp) {
    AdSynthesizer ad{ctx, {}, {}, {}, {}, {}};
    std::string jvp_name = ad.ensure_jvp_function(inst_name);

    std::string wrap_name = "__ad_grad_" + inst_name;
    if (!ctx.out->find_function(wrap_name)) {
        const CheckedFunction* orig = ctx.out->find_function(inst_name);
        CheckedFunction wrap;
        wrap.span = sp;
        wrap.name = wrap_name;
        wrap.source_name = wrap_name;
        wrap.module_name = orig->module_name;
        wrap.is_entry_kernel = false;
        wrap.is_pub = false;
        wrap.stage = orig->stage;
        wrap.required_stage = orig->required_stage;
        wrap.params = base_params;
        wrap.return_type = x_type;
        wrap.uses_f64 = orig->uses_f64;
        wrap.f64_site = orig->f64_site;
        wrap.uses_grid_coords = orig->uses_grid_coords;
        wrap.uses_descriptors = orig->uses_descriptors;
        wrap.uses_textures = orig->uses_textures;
        wrap.grid_dim = orig->grid_dim;

        auto build_jvp_call = [&](ExprPtr dx_expr) {
            std::vector<ExprPtr> jargs;
            jargs.push_back(make_ident(base_params[0].name, x_type, sp));
            jargs.push_back(std::move(dx_expr));
            for (size_t i = 1; i < base_params.size(); ++i) {
                jargs.push_back(make_ident(base_params[i].name, base_params[i].type, sp));
                if (is_diff_type(base_params[i].type, ctx.out->types)) {
                    jargs.push_back(make_zero_expr(base_params[i].type, ctx.out->types, sp));
                }
            }
            return make_call(jvp_name, std::move(jargs), f_ret, sp);
        };

        if (x_type.is_scalar()) {
            wrap.body.push_back(make_return_stmt(build_jvp_call(make_float_lit(1.0, x_type.scalar, sp)), sp));
        } else {
            std::vector<ExprPtr> comps;
            for (uint32_t c = 0; c < x_type.dimension; ++c) {
                std::vector<ExprPtr> basis_args;
                for (uint32_t j = 0; j < x_type.dimension; ++j) {
                    basis_args.push_back(make_float_lit(j == c ? 1.0 : 0.0, x_type.scalar, sp));
                }
                ExprPtr basis = make_call("vec" + std::to_string(x_type.dimension), std::move(basis_args), x_type, sp);
                std::string cname = "_g" + std::to_string(c);
                wrap.body.push_back(make_let_stmt(cname, f_ret, build_jvp_call(std::move(basis)), sp));
                comps.push_back(make_ident(cname, f_ret, sp));
            }
            wrap.body.push_back(make_return_stmt(make_call("vec" + std::to_string(x_type.dimension), std::move(comps), x_type, sp), sp));
        }
        size_t idx = ctx.out->functions.size();
        ctx.out->functions.push_back(std::move(wrap));
        ctx.fn_instances[wrap_name] = idx;
    }
    return wrap_name;
}

} // namespace brokernel::detail
