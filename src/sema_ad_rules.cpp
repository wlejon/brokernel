#include "sema_ad_internal.h"

namespace brokernel::detail {

ExprPtr AdSynthesizer::diff_call(const Expr* e) {
    const std::string& n = e->name;
    const Type& t = e->resolved_type;
    const SourceSpan& sp = e->span;

    if (const CheckedFunction* callee = ctx.out->find_function(n)) {
        std::vector<CheckedParam> cparams = callee->params;
        std::vector<bool> active(cparams.size(), false);
        bool any = false;
        for (size_t i = 0; i < e->args.size() && i < cparams.size(); ++i) {
            active[i] = is_diff_type(cparams[i].type, ctx.out->types) && is_active(e->args[i].get());
            any = any || active[i];
        }
        if (!any && !fn_reads_knob(n)) {
            return make_zero_expr(t, ctx.out->types, sp);
        }
        std::string jvp_name = build_jvp_function(n, &active);
        std::vector<ExprPtr> jvp_args;
        for (size_t i = 0; i < e->args.size() && i < cparams.size(); ++i) {
            jvp_args.push_back(clone_expr(e->args[i].get()));
            if (active[i]) {
                jvp_args.push_back(diff_expr(e->args[i].get()));
            }
        }
        if (!target_knob_key.empty()) {
            jvp_args.push_back(make_ident("_d_knob", target_knob_type, sp));
        }
        return make_call(jvp_name, std::move(jvp_args), t, sp);
    }

    if ((n == "probe" || n == "__probe") && e->args.size() == 2) {
        return diff_expr(e->args[1].get());
    }
    if ((n == "probe_if" || n == "__probe_if") && e->args.size() == 3) {
        return diff_expr(e->args[2].get());
    }
    if ((n == "check" || n == "__check") && e->args.size() == 2) {
        return make_zero_expr(t, ctx.out->types, sp);
    }
    if (n == "__splat" && e->args.size() == 1) {
        std::vector<ExprPtr> a;
        a.push_back(diff_expr(e->args[0].get()));
        return make_call("__splat", std::move(a), t, sp);
    }
    if (n == "vec" || n == "vec2" || n == "vec3" || n == "vec4" ||
        n == "vec2f" || n == "vec3f" || n == "vec4f" ||
        n == "vec2d" || n == "vec3d" || n == "vec4d" || n == "array") {
        auto c = clone_expr(e);
        for (size_t i = 0; i < e->args.size(); ++i) {
            c->args[i] = diff_expr(e->args[i].get());
        }
        return c;
    }
    if ((n == "f32" || n == "f64") && e->args.size() == 1) {
        if (e->args[0]->resolved_type.is_float()) {
            std::vector<ExprPtr> a;
            a.push_back(diff_expr(e->args[0].get()));
            return make_call(n, std::move(a), t, sp);
        }
        return make_zero_expr(t, ctx.out->types, sp);
    }
    if (n == "floor" || n == "ceil" || n == "round" || n == "trunc" || n == "sign" || n == "step") {
        return make_zero_expr(t, ctx.out->types, sp);
    }
    if (n == "fract" && e->args.size() == 1) {
        return diff_expr(e->args[0].get());
    }

    // 1-arg math functions
    if (e->args.size() == 1) {
        const Expr* x = e->args[0].get();
        ExprPtr dx = diff_expr(x);
        auto call1 = [&](const std::string& fn_name, ExprPtr arg) {
            std::vector<ExprPtr> a;
            a.push_back(std::move(arg));
            return make_call(fn_name, std::move(a), t, sp);
        };
        if (n == "sin") {
            return make_binary(BinaryOp::Mul, call1("cos", clone_expr(x)), std::move(dx), t, sp);
        }
        if (n == "cos") {
            return make_unary(UnaryOp::Neg, make_binary(BinaryOp::Mul, call1("sin", clone_expr(x)), std::move(dx), t, sp), t, sp);
        }
        if (n == "tan") {
            ExprPtr cx = call1("cos", clone_expr(x));
            ExprPtr c2 = make_binary(BinaryOp::Mul, clone_expr(cx.get()), std::move(cx), t, sp);
            return make_binary(BinaryOp::Div, std::move(dx), std::move(c2), t, sp);
        }
        if (n == "asin" || n == "acos") {
            ExprPtr x2 = make_binary(BinaryOp::Mul, clone_expr(x), clone_expr(x), t, sp);
            ExprPtr one_minus = make_binary(BinaryOp::Sub, make_splat_or_scalar(1.0, t, sp), std::move(x2), t, sp);
            ExprPtr d = make_binary(BinaryOp::Div, std::move(dx), call1("sqrt", std::move(one_minus)), t, sp);
            return (n == "acos") ? make_unary(UnaryOp::Neg, std::move(d), t, sp) : std::move(d);
        }
        if (n == "atan") {
            ExprPtr x2 = make_binary(BinaryOp::Mul, clone_expr(x), clone_expr(x), t, sp);
            ExprPtr denom = make_binary(BinaryOp::Add, make_splat_or_scalar(1.0, t, sp), std::move(x2), t, sp);
            return make_binary(BinaryOp::Div, std::move(dx), std::move(denom), t, sp);
        }
        if (n == "sinh") {
            return make_binary(BinaryOp::Mul, call1("cosh", clone_expr(x)), std::move(dx), t, sp);
        }
        if (n == "cosh") {
            return make_binary(BinaryOp::Mul, call1("sinh", clone_expr(x)), std::move(dx), t, sp);
        }
        if (n == "tanh") {
            ExprPtr th = call1("tanh", clone_expr(x));
            ExprPtr th2 = make_binary(BinaryOp::Mul, clone_expr(th.get()), std::move(th), t, sp);
            ExprPtr sech2 = make_binary(BinaryOp::Sub, make_splat_or_scalar(1.0, t, sp), std::move(th2), t, sp);
            return make_binary(BinaryOp::Mul, std::move(sech2), std::move(dx), t, sp);
        }
        if (n == "exp") {
            return make_binary(BinaryOp::Mul, clone_expr(e), std::move(dx), t, sp);
        }
        if (n == "exp2") {
            ExprPtr c = make_splat_or_scalar(0.69314718055994530942, t, sp);
            return make_binary(BinaryOp::Mul, make_binary(BinaryOp::Mul, clone_expr(e), std::move(c), t, sp), std::move(dx), t, sp);
        }
        if (n == "log") {
            return make_binary(BinaryOp::Div, std::move(dx), clone_expr(x), t, sp);
        }
        if (n == "log2") {
            ExprPtr c = make_splat_or_scalar(1.44269504088896340736, t, sp);
            return make_binary(BinaryOp::Div, make_binary(BinaryOp::Mul, std::move(dx), std::move(c), t, sp), clone_expr(x), t, sp);
        }
        if (n == "sqrt") {
            ExprPtr two_sqrt = make_binary(BinaryOp::Mul, make_splat_or_scalar(2.0, t, sp), clone_expr(e), t, sp);
            return make_binary(BinaryOp::Div, std::move(dx), std::move(two_sqrt), t, sp);
        }
        if (n == "inversesqrt") {
            ExprPtr half = make_splat_or_scalar(-0.5, t, sp);
            ExprPtr num = make_binary(BinaryOp::Mul, make_binary(BinaryOp::Mul, std::move(half), std::move(dx), t, sp), clone_expr(e), t, sp);
            return make_binary(BinaryOp::Div, std::move(num), clone_expr(x), t, sp);
        }
        if (n == "abs") {
            return make_binary(BinaryOp::Mul, call1("sign", clone_expr(x)), std::move(dx), t, sp);
        }
        if (n == "length") {
            std::vector<ExprPtr> dargs;
            dargs.push_back(clone_expr(x));
            dargs.push_back(std::move(dx));
            ExprPtr d = make_call("dot", std::move(dargs), t, sp);
            return make_binary(BinaryOp::Div, std::move(d), clone_expr(e), t, sp);
        }
        if (n == "normalize") {
            Type st = Type::scalar_type(t.scalar);
            std::vector<ExprPtr> vv_args;
            vv_args.push_back(clone_expr(x));
            vv_args.push_back(clone_expr(x));
            ExprPtr vv = make_call("dot", std::move(vv_args), st, sp);
            std::vector<ExprPtr> vdv_args;
            vdv_args.push_back(clone_expr(x));
            vdv_args.push_back(clone_expr(dx.get()));
            ExprPtr vdv = make_call("dot", std::move(vdv_args), st, sp);
            ExprPtr term1 = make_binary(BinaryOp::Mul, std::move(dx), std::move(vv), t, sp);
            ExprPtr term2 = make_binary(BinaryOp::Mul, clone_expr(x), std::move(vdv), t, sp);
            ExprPtr num = make_binary(BinaryOp::Sub, std::move(term1), std::move(term2), t, sp);
            std::vector<ExprPtr> l_args;
            l_args.push_back(clone_expr(x));
            ExprPtr len = make_call("length", std::move(l_args), st, sp);
            ExprPtr len3 = make_binary(BinaryOp::Mul, make_binary(BinaryOp::Mul, clone_expr(len.get()), clone_expr(len.get()), st, sp), std::move(len), st, sp);
            return make_binary(BinaryOp::Div, std::move(num), std::move(len3), t, sp);
        }
    }

    // 2-arg math functions
    if (e->args.size() == 2) {
        const Expr* a = e->args[0].get();
        const Expr* b = e->args[1].get();
        ExprPtr da = diff_expr(a);
        ExprPtr db = diff_expr(b);
        auto step_call = [&](ExprPtr edge, ExprPtr val) {
            std::vector<ExprPtr> sargs;
            sargs.push_back(std::move(edge));
            sargs.push_back(std::move(val));
            return make_call("step", std::move(sargs), t, sp);
        };
        auto mix_call = [&](ExprPtr v0, ExprPtr v1, ExprPtr w) {
            std::vector<ExprPtr> margs;
            margs.push_back(std::move(v0));
            margs.push_back(std::move(v1));
            margs.push_back(std::move(w));
            return make_call("mix", std::move(margs), t, sp);
        };
        if (n == "atan" || n == "atan2") {
            ExprPtr num = make_binary(BinaryOp::Sub,
                make_binary(BinaryOp::Mul, std::move(da), clone_expr(b), t, sp),
                make_binary(BinaryOp::Mul, clone_expr(a), std::move(db), t, sp), t, sp);
            ExprPtr den = make_binary(BinaryOp::Add,
                make_binary(BinaryOp::Mul, clone_expr(b), clone_expr(b), t, sp),
                make_binary(BinaryOp::Mul, clone_expr(a), clone_expr(a), t, sp), t, sp);
            return make_binary(BinaryOp::Div, std::move(num), std::move(den), t, sp);
        }
        if (n == "pow") {
            ExprPtr ym1 = make_binary(BinaryOp::Sub, clone_expr(b), make_splat_or_scalar(1.0, t, sp), t, sp);
            std::vector<ExprPtr> pargs;
            pargs.push_back(clone_expr(a));
            pargs.push_back(std::move(ym1));
            ExprPtr p_ym1 = make_call("pow", std::move(pargs), t, sp);
            ExprPtr term1 = make_binary(BinaryOp::Mul, make_binary(BinaryOp::Mul, clone_expr(b), std::move(p_ym1), t, sp), std::move(da), t, sp);
            if (b->kind == Expr::Kind::FloatLit || b->kind == Expr::Kind::IntLit) {
                return term1;
            }
            std::vector<ExprPtr> largs;
            largs.push_back(clone_expr(a));
            ExprPtr lna = make_call("log", std::move(largs), t, sp);
            ExprPtr term2 = make_binary(BinaryOp::Mul, make_binary(BinaryOp::Mul, clone_expr(e), std::move(lna), t, sp), std::move(db), t, sp);
            return make_binary(BinaryOp::Add, std::move(term1), std::move(term2), t, sp);
        }
        if (n == "min") {
            return mix_call(std::move(db), std::move(da), step_call(clone_expr(a), clone_expr(b)));
        }
        if (n == "max") {
            return mix_call(std::move(da), std::move(db), step_call(clone_expr(a), clone_expr(b)));
        }
        if (n == "dot") {
            std::vector<ExprPtr> a1, a2;
            a1.push_back(std::move(da));
            a1.push_back(clone_expr(b));
            a2.push_back(clone_expr(a));
            a2.push_back(std::move(db));
            return make_binary(BinaryOp::Add, make_call("dot", std::move(a1), t, sp), make_call("dot", std::move(a2), t, sp), t, sp);
        }
        if (n == "cross") {
            std::vector<ExprPtr> a1, a2;
            a1.push_back(std::move(da));
            a1.push_back(clone_expr(b));
            a2.push_back(clone_expr(a));
            a2.push_back(std::move(db));
            return make_binary(BinaryOp::Add, make_call("cross", std::move(a1), t, sp), make_call("cross", std::move(a2), t, sp), t, sp);
        }
        if (n == "distance") {
            const Type& vt = a->resolved_type;
            ExprPtr diff_v = make_binary(BinaryOp::Sub, clone_expr(a), clone_expr(b), vt, sp);
            ExprPtr d_diff = make_binary(BinaryOp::Sub, std::move(da), std::move(db), vt, sp);
            std::vector<ExprPtr> dargs;
            dargs.push_back(std::move(diff_v));
            dargs.push_back(std::move(d_diff));
            return make_binary(BinaryOp::Div, make_call("dot", std::move(dargs), t, sp), clone_expr(e), t, sp);
        }
    }

    // 3-arg math functions
    if (e->args.size() == 3) {
        const Expr* a = e->args[0].get();
        const Expr* b = e->args[1].get();
        const Expr* c = e->args[2].get();
        ExprPtr da = diff_expr(a);
        ExprPtr db = diff_expr(b);
        ExprPtr dc = diff_expr(c);
        auto step_call = [&](ExprPtr edge, ExprPtr val) {
            std::vector<ExprPtr> sargs;
            sargs.push_back(std::move(edge));
            sargs.push_back(std::move(val));
            return make_call("step", std::move(sargs), t, sp);
        };
        auto mix_call = [&](ExprPtr v0, ExprPtr v1, ExprPtr w) {
            std::vector<ExprPtr> margs;
            margs.push_back(std::move(v0));
            margs.push_back(std::move(v1));
            margs.push_back(std::move(w));
            return make_call("mix", std::move(margs), t, sp);
        };
        if (n == "clamp") {
            // clamp(x, lo, hi): a=x, b=lo, c=hi
            ExprPtr inner = mix_call(std::move(dc), std::move(da), step_call(clone_expr(a), clone_expr(c)));
            return mix_call(std::move(db), std::move(inner), step_call(clone_expr(b), clone_expr(a)));
        }
        if (n == "mix") {
            // mix(a, b, t): da*(1-t) + db*t + (b-a)*dt
            ExprPtr one_minus_t = make_binary(BinaryOp::Sub, make_splat_or_scalar(1.0, t, sp), clone_expr(c), t, sp);
            ExprPtr t1 = make_binary(BinaryOp::Mul, std::move(da), std::move(one_minus_t), t, sp);
            ExprPtr t2 = make_binary(BinaryOp::Mul, std::move(db), clone_expr(c), t, sp);
            ExprPtr b_minus_a = make_binary(BinaryOp::Sub, clone_expr(b), clone_expr(a), t, sp);
            ExprPtr t3 = make_binary(BinaryOp::Mul, std::move(b_minus_a), std::move(dc), t, sp);
            return make_binary(BinaryOp::Add, make_binary(BinaryOp::Add, std::move(t1), std::move(t2), t, sp), std::move(t3), t, sp);
        }
        if (n == "smoothstep") {
            // smoothstep(e0, e1, x): u = clamp((x - e0)/(e1 - e0), 0, 1); d = 6*u*(1-u)*du
            ExprPtr span_e = make_binary(BinaryOp::Sub, clone_expr(b), clone_expr(a), t, sp);
            ExprPtr raw_u = make_binary(BinaryOp::Div, make_binary(BinaryOp::Sub, clone_expr(c), clone_expr(a), t, sp), clone_expr(span_e.get()), t, sp);
            std::vector<ExprPtr> cargs;
            cargs.push_back(clone_expr(raw_u.get()));
            cargs.push_back(make_splat_or_scalar(0.0, t, sp));
            cargs.push_back(make_splat_or_scalar(1.0, t, sp));
            ExprPtr u = make_call("clamp", std::move(cargs), t, sp);
            ExprPtr d_num = make_binary(BinaryOp::Sub, std::move(dc), std::move(da), t, sp);
            ExprPtr d_span = make_binary(BinaryOp::Sub, std::move(db), diff_expr(a), t, sp);
            ExprPtr du_unclamped = make_binary(BinaryOp::Div,
                make_binary(BinaryOp::Sub, std::move(d_num), make_binary(BinaryOp::Mul, clone_expr(u.get()), std::move(d_span), t, sp), t, sp),
                std::move(span_e), t, sp);
            ExprPtr mask = make_binary(BinaryOp::Mul,
                step_call(make_splat_or_scalar(0.0, t, sp), clone_expr(raw_u.get())),
                step_call(std::move(raw_u), make_splat_or_scalar(1.0, t, sp)), t, sp);
            ExprPtr du = make_binary(BinaryOp::Mul, std::move(du_unclamped), std::move(mask), t, sp);
            ExprPtr six_u = make_binary(BinaryOp::Mul, make_splat_or_scalar(6.0, t, sp), clone_expr(u.get()), t, sp);
            ExprPtr one_m_u = make_binary(BinaryOp::Sub, make_splat_or_scalar(1.0, t, sp), std::move(u), t, sp);
            return make_binary(BinaryOp::Mul, make_binary(BinaryOp::Mul, std::move(six_u), std::move(one_m_u), t, sp), std::move(du), t, sp);
        }
        if (n == "fma") {
            ExprPtr t1 = make_binary(BinaryOp::Mul, std::move(da), clone_expr(b), t, sp);
            ExprPtr t2 = make_binary(BinaryOp::Mul, clone_expr(a), std::move(db), t, sp);
            return make_binary(BinaryOp::Add, make_binary(BinaryOp::Add, std::move(t1), std::move(t2), t, sp), std::move(dc), t, sp);
        }
    }

    if (is_diff_type(t, ctx.out->types)) {
        for (const auto& a : e->args) {
            if (expr_uses_diff_var(a.get(), diff_vars, target_knob_key)) {
                ctx.diags.error(sp, "automatic differentiation does not support call to '" + n +
                                        "' with differentiated arguments");
                break;
            }
        }
    }
    return make_zero_expr(t, ctx.out->types, sp);
}

} // namespace brokernel::detail
