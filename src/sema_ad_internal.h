#pragma once
// Internal forward-mode AD helpers shared between sema_ad.cpp and sema_ad_rules.cpp.

#include "sema_internal.h"

#include <map>
#include <set>
#include <string>
#include <vector>

namespace brokernel::detail {

inline bool is_diff_type(const Type& t, const TypeRegistry& types) {
    return is_ad_diff_type(t, types);
}

inline ExprPtr make_float_lit(double v, ScalarKind sk, const SourceSpan& sp) {
    auto e = std::make_unique<Expr>();
    e->kind = Expr::Kind::FloatLit;
    e->span = sp;
    e->float_val = v;
    e->literal_suffix = sk;
    e->resolved_type = Type::scalar_type(sk);
    return e;
}

inline ExprPtr make_int_lit(int64_t v, ScalarKind sk, const SourceSpan& sp) {
    auto e = std::make_unique<Expr>();
    e->kind = Expr::Kind::IntLit;
    e->span = sp;
    e->int_val = v;
    e->literal_suffix = sk;
    e->resolved_type = Type::scalar_type(sk);
    return e;
}

inline ExprPtr make_splat_or_scalar(double v, const Type& t, const SourceSpan& sp) {
    ScalarKind sk = (t.scalar == ScalarKind::F64) ? ScalarKind::F64 : ScalarKind::F32;
    ExprPtr lit = make_float_lit(v, sk, sp);
    if (t.is_scalar()) return lit;
    auto call = std::make_unique<Expr>();
    call->kind = Expr::Kind::Call;
    call->span = sp;
    call->name = "__splat";
    call->resolved_type = t;
    call->args.push_back(std::move(lit));
    return call;
}

inline ExprPtr make_zero_expr(const Type& t, const TypeRegistry& types, const SourceSpan& sp) {
    if (t.is_float()) return make_splat_or_scalar(0.0, t, sp);
    if (t.is_bool()) {
        auto e = std::make_unique<Expr>();
        e->kind = Expr::Kind::BoolLit;
        e->span = sp;
        e->bool_val = false;
        e->resolved_type = t;
        return e;
    }
    if (t.is_integer()) {
        ExprPtr z = make_int_lit(0, t.scalar, sp);
        if (t.is_scalar()) return z;
        auto call = std::make_unique<Expr>();
        call->kind = Expr::Kind::Call;
        call->span = sp;
        call->name = "__splat";
        call->resolved_type = t;
        call->args.push_back(std::move(z));
        return call;
    }
    if (t.is_array()) {
        auto call = std::make_unique<Expr>();
        call->kind = Expr::Kind::Call;
        call->span = sp;
        call->name = "array";
        call->resolved_type = t;
        Type elem = t.element_type();
        for (uint32_t i = 0; i < t.dimension; ++i) {
            call->args.push_back(make_zero_expr(elem, types, sp));
        }
        return call;
    }
    if (t.is_struct()) {
        auto sl = std::make_unique<Expr>();
        sl->kind = Expr::Kind::StructLit;
        sl->span = sp;
        sl->name = t.struct_name;
        sl->resolved_type = t;
        if (const StructDef* sdef = types.find_struct(t.struct_id)) {
            for (const auto& f : sdef->fields) {
                FieldInit fi;
                fi.span = sp;
                fi.name = f.name;
                fi.value = make_zero_expr(f.type, types, sp);
                sl->fields.push_back(std::move(fi));
            }
        }
        return sl;
    }
    return make_float_lit(0.0, ScalarKind::F32, sp);
}

inline ExprPtr make_ident(const std::string& name, const Type& t, const SourceSpan& sp) {
    auto e = std::make_unique<Expr>();
    e->kind = Expr::Kind::Ident;
    e->span = sp;
    e->name = name;
    e->resolved_type = t;
    return e;
}

inline ExprPtr make_unary(UnaryOp op, ExprPtr lhs, const Type& t, const SourceSpan& sp) {
    auto e = std::make_unique<Expr>();
    e->kind = Expr::Kind::Unary;
    e->span = sp;
    e->unary_op = op;
    e->lhs = std::move(lhs);
    e->resolved_type = t;
    return e;
}

inline ExprPtr make_binary(BinaryOp op, ExprPtr lhs, ExprPtr rhs, const Type& t, const SourceSpan& sp) {
    if (lhs->resolved_type != t && lhs->resolved_type.is_scalar() && t.is_vector()) {
        auto sp_call = std::make_unique<Expr>();
        sp_call->kind = Expr::Kind::Call;
        sp_call->span = sp;
        sp_call->name = "__splat";
        sp_call->resolved_type = t;
        sp_call->args.push_back(std::move(lhs));
        lhs = std::move(sp_call);
    }
    if (rhs->resolved_type != t && rhs->resolved_type.is_scalar() && t.is_vector()) {
        auto sp_call = std::make_unique<Expr>();
        sp_call->kind = Expr::Kind::Call;
        sp_call->span = sp;
        sp_call->name = "__splat";
        sp_call->resolved_type = t;
        sp_call->args.push_back(std::move(rhs));
        rhs = std::move(sp_call);
    }
    auto e = std::make_unique<Expr>();
    e->kind = Expr::Kind::Binary;
    e->span = sp;
    e->binary_op = op;
    e->lhs = std::move(lhs);
    e->rhs = std::move(rhs);
    e->resolved_type = t;
    return e;
}

inline ExprPtr make_call(const std::string& name, std::vector<ExprPtr> args, const Type& ret_t, const SourceSpan& sp) {
    auto e = std::make_unique<Expr>();
    e->kind = Expr::Kind::Call;
    e->span = sp;
    e->name = name;
    e->args = std::move(args);
    e->resolved_type = ret_t;
    return e;
}

inline StmtPtr make_let_stmt(const std::string& name, const Type& t, ExprPtr init, const SourceSpan& sp, bool is_var = false) {
    auto s = std::make_unique<Stmt>();
    s->kind = is_var ? Stmt::Kind::Var : Stmt::Kind::Let;
    s->span = sp;
    s->var_name = name;
    s->resolved_var_type = t;
    s->init_expr = std::move(init);
    return s;
}

inline StmtPtr make_return_stmt(ExprPtr val, const SourceSpan& sp) {
    auto s = std::make_unique<Stmt>();
    s->kind = Stmt::Kind::Return;
    s->span = sp;
    s->expr = std::move(val);
    return s;
}

inline bool expr_uses_diff_var(const Expr* e, const std::set<std::string>& diff_vars,
                               const std::string& target_knob_key = {}) {
    if (!e) return false;
    if (!target_knob_key.empty() && e->knob_key == target_knob_key) {
        return true;
    }
    // An integer or boolean value carries no tangent, whatever it was
    // computed from (a lattice cell, a hash, a comparison).
    const Type& rt = e->resolved_type;
    if ((rt.is_scalar() || rt.is_vector()) && !rt.is_float()) return false;
    if (e->kind == Expr::Kind::Ident) {
        return diff_vars.count(e->name) > 0;
    }
    if (expr_uses_diff_var(e->lhs.get(), diff_vars, target_knob_key)) return true;
    if (expr_uses_diff_var(e->rhs.get(), diff_vars, target_knob_key)) return true;
    if (expr_uses_diff_var(e->cond.get(), diff_vars, target_knob_key)) return true;
    for (const auto& a : e->args) {
        if (expr_uses_diff_var(a.get(), diff_vars, target_knob_key)) return true;
    }
    for (const auto& f : e->fields) {
        if (expr_uses_diff_var(f.value.get(), diff_vars, target_knob_key)) return true;
    }
    return false;
}

struct AdSynthesizer {
    SemaContext& ctx;
    std::set<std::string> diff_vars;
    std::string target_knob_key;
    Type target_knob_type;
    std::string knob_suffix;
    std::map<std::string, bool> reads_knob_memo;

    std::string ensure_jvp_function(const std::string& fn_name) {
        return build_jvp_function(fn_name, nullptr);
    }

    bool fn_reads_knob(const std::string& name);
    bool expr_reads_knob(const Expr* e);
    bool stmt_reads_knob(const Stmt* s);
    bool is_active(const Expr* e) {
        return expr_uses_diff_var(e, diff_vars, target_knob_key) || expr_reads_knob(e);
    }

    std::string build_jvp_function(const std::string& fn_name, const std::vector<bool>* active);
    ExprPtr diff_lvalue(const Expr* target);
    ExprPtr diff_expr(const Expr* e);
    ExprPtr diff_call(const Expr* e);
    std::vector<StmtPtr> diff_stmt_list(const std::vector<StmtPtr>& stmts);
    void diff_stmt(const Stmt* s, std::vector<StmtPtr>& out);
};

} // namespace brokernel::detail
