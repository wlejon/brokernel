// Semantic analysis for SPV_KHR_ray_query (`accel_struct` & `ray_query`).
#include "sema_internal.h"

namespace brokernel::detail {

std::optional<Type> resolve_ray_query_type(const TypeExpr* texpr, DiagnosticBag& diags) {
    if (!texpr) return std::nullopt;
    const std::string& n = texpr->name;
    if (n != "accel_struct" && n != "ray_query") return std::nullopt;
    if (!texpr->args.empty()) {
        diags.error(texpr->span, "'" + n + "' does not take generic arguments");
    }
    return n == "accel_struct" ? Type::accel_struct() : Type::ray_query();
}

void validate_ray_query_local_decl(FnCheckState& st, Stmt* s, const Type& final_t) {
    if (!final_t.is_ray_query()) return;
    st.fn.uses_ray_query = true;
    st.fn.uses_textures = true;
    if (st.fn.cpu_only) {
        st.ctx.diags.error(s->span, "'ray_query' is a GPU-only type and cannot be used in a @cpu function");
    }
    if (s->is_shared) {
        st.ctx.diags.error(s->span, "shared variable '" + s->var_name + "' cannot have type 'ray_query'");
    }
    if (!s->init_expr) {
        st.ctx.diags.error(s->span, "'ray_query' variable '" + s->var_name + "' must be initialized with 'ray_query()'");
        return;
    }
    if (s->init_expr->kind != Expr::Kind::Call || !s->init_expr->path.empty() || s->init_expr->name != "ray_query") {
        st.ctx.diags.error(s->init_expr->span,
                           "'ray_query' variable '" + s->var_name +
                               "' must be initialized directly by 'ray_query()' (ray_query handles cannot be copied)");
    }
}

void validate_ray_query_type_context(const Type& t, std::string_view where, const SourceSpan& span,
                                     DiagnosticBag& diags) {
    if (t.is_ray_query()) {
        diags.error(span, "'ray_query' cannot be used as " + std::string(where));
    }
}

bool classify_accel_struct_param(CheckedParam& cp, CheckedFunction& cfn, DiagnosticBag& diags) {
    if (cp.type.is_ray_query()) {
        diags.error(cp.span, "'ray_query' cannot be a function parameter (create a local with 'let rq = ray_query();')");
        return true;
    }
    if (!cp.type.is_accel_struct()) return false;
    cp.role = ParamRole::AccelStruct;
    cfn.uses_descriptors = true;
    cfn.uses_textures = true;
    cfn.uses_ray_query = true;
    if (cfn.cpu_only) {
        diags.error(cp.span, "'accel_struct' is GPU-only and cannot be used in a @cpu function");
    }
    return true;
}

void note_global_resource_use(FnCheckState& st, const CheckedParam& gp, const SourceSpan& span) {
    if (gp.role == ParamRole::Shared) {
        st.require_stage(Stage::Compute, "shared variable '" + gp.name + "'", span);
        st.fn.uses_barriers_or_shared = true;
        return;
    }
    st.fn.uses_descriptors = true;
    if (gp.role == ParamRole::Image || gp.role == ParamRole::Sampler) st.fn.uses_textures = true;
    if (gp.role == ParamRole::AccelStruct) {
        st.fn.uses_textures = true;
        st.fn.uses_ray_query = true;
        if (st.fn.cpu_only) {
            st.ctx.diags.error(span, "'accel_struct' is GPU-only and cannot be used in a @cpu function");
        }
    }
}

Type FnCheckState::check_ray_query_builtin(Expr* e) {
    if (!e->generic_args.empty()) {
        ctx.diags.error(e->span, "'ray_query()' does not take generic arguments");
    }
    if (!e->args.empty()) {
        ctx.diags.error(e->span, "'ray_query()' takes 0 arguments");
        for (auto& a : e->args) check_expr(a.get());
    }
    fn.uses_ray_query = true;
    fn.uses_textures = true;
    if (fn.cpu_only) {
        ctx.diags.error(e->span, "'ray_query()' is GPU-only and cannot be used in a @cpu function");
    }
    e->resolved_type = Type::ray_query();
    return e->resolved_type;
}

Type FnCheckState::check_ray_query_method(Expr* e) {
    const std::string& m = e->name;
    fn.uses_ray_query = true;
    fn.uses_textures = true;
    if (fn.cpu_only) {
        ctx.diags.error(e->span, "ray_query method '" + m + "' cannot be used in a @cpu function");
    }

    auto expect_no_args = [&](const Type& ret) -> Type {
        if (!e->args.empty()) {
            ctx.diags.error(e->span, "ray_query." + m + "() takes 0 arguments");
            for (auto& a : e->args) check_expr(a.get());
        }
        e->resolved_type = ret;
        return ret;
    };

    if (m == "init") {
        if (e->args.size() != 7) {
            ctx.diags.error(e->span, "ray_query.init(tlas, flags, mask, origin, tmin, dir, tmax) expects 7 arguments");
            for (auto& a : e->args) check_expr(a.get());
        } else {
            Type t_tlas = check_expr(e->args[0].get());
            if (!t_tlas.is_accel_struct()) {
                ctx.diags.error(e->args[0]->span,
                                "ray_query.init argument 1 must be 'accel_struct', got '" + t_tlas.to_string() + "'");
            }
            for (size_t i : {size_t{1}, size_t{2}}) {
                Type ti = check_expr(e->args[i].get(), Type::u32());
                if (!ti.is_u32() && !ti.is_i32()) {
                    ctx.diags.error(e->args[i]->span, "ray_query.init argument " + std::to_string(i + 1) +
                                                          " must be 'u32' or 'i32', got '" + ti.to_string() + "'");
                }
            }
            Type v3f = Type::vec(ScalarKind::F32, 3);
            check_expr(e->args[3].get(), v3f);
            check_assignable(e->args[3].get(), v3f, ctx.diags, e->args[3]->span);
            check_expr(e->args[4].get(), Type::f32());
            check_assignable(e->args[4].get(), Type::f32(), ctx.diags, e->args[4]->span);
            check_expr(e->args[5].get(), v3f);
            check_assignable(e->args[5].get(), v3f, ctx.diags, e->args[5]->span);
            check_expr(e->args[6].get(), Type::f32());
            check_assignable(e->args[6].get(), Type::f32(), ctx.diags, e->args[6]->span);
        }
        e->resolved_type = Type::void_type();
        return e->resolved_type;
    }

    if (m == "proceed") return expect_no_args(Type::bool_type());
    if (m == "terminate" || m == "confirm") return expect_no_args(Type::void_type());

    if (m == "generate") {
        if (e->args.size() != 1) {
            ctx.diags.error(e->span, "ray_query.generate(hit_t) expects 1 f32 argument");
            for (auto& a : e->args) check_expr(a.get());
        } else {
            check_expr(e->args[0].get(), Type::f32());
            check_assignable(e->args[0].get(), Type::f32(), ctx.diags, e->args[0]->span);
        }
        e->resolved_type = Type::void_type();
        return e->resolved_type;
    }

    if (m == "committed_type" || m == "candidate_type" ||
        m == "committed_instance_custom_index" || m == "candidate_instance_custom_index" ||
        m == "committed_instance_id" || m == "candidate_instance_id" ||
        m == "committed_geometry_index" || m == "candidate_geometry_index" ||
        m == "committed_primitive_index" || m == "candidate_primitive_index") {
        return expect_no_args(Type::u32());
    }

    if (m == "committed_t" || m == "candidate_t") {
        return expect_no_args(Type::f32());
    }

    if (m == "committed_barycentrics" || m == "candidate_barycentrics") {
        return expect_no_args(Type::vec(ScalarKind::F32, 2));
    }

    if (m == "committed_front_face" || m == "candidate_front_face" || m == "candidate_aabb_opaque") {
        return expect_no_args(Type::bool_type());
    }

    if (m == "committed_object_ray_origin" || m == "candidate_object_ray_origin" ||
        m == "committed_object_ray_direction" || m == "candidate_object_ray_direction") {
        return expect_no_args(Type::vec(ScalarKind::F32, 3));
    }

    if (m == "committed_object_to_world_col" || m == "candidate_object_to_world_col" ||
        m == "committed_world_to_object_col" || m == "candidate_world_to_object_col") {
        Type v3f = Type::vec(ScalarKind::F32, 3);
        if (e->args.size() != 1) {
            ctx.diags.error(e->span, "ray_query." + m + "(col) expects 1 compile-time column index in 0..3");
            for (auto& a : e->args) check_expr(a.get());
        } else {
            check_expr(e->args[0].get(), Type::i32());
            auto col = ctx.eval_const_int(e->args[0].get(), fn.module_name, genv, scopes);
            if (!col || *col < 0 || *col > 3) {
                ctx.diags.error(e->args[0]->span,
                                "ray_query." + m + " column index must be a compile-time integer in 0..3");
            } else {
                e->args[0]->kind = Expr::Kind::IntLit;
                e->args[0]->int_val = *col;
                e->args[0]->resolved_type = Type::i32();
            }
        }
        e->resolved_type = v3f;
        return v3f;
    }

    ctx.diags.error(e->span, "type 'ray_query' has no method '" + m + "'");
    e->resolved_type = Type::void_type();
    return e->resolved_type;
}

} // namespace brokernel::detail
