#include "sema_internal.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
namespace brokernel::detail {
static bool expr_has_runtime_knob(const Expr* e) {
    if (!e) return false;
    if (e->is_runtime_knob || !e->knob_key.empty()) return true;
    if (expr_has_runtime_knob(e->lhs.get()) || expr_has_runtime_knob(e->rhs.get()) || expr_has_runtime_knob(e->cond.get())) {
        return true;
    }
    for (const auto& a : e->args) if (expr_has_runtime_knob(a.get())) return true;
    for (const auto& f : e->fields) if (expr_has_runtime_knob(f.value.get())) return true;
    return false;
}
static bool match_type_pattern(const TypeExpr* pattern, const Type& actual, const std::string& decl_mod,
                               const std::vector<GenericParamDecl>& generic_params, SemaContext& ctx,
                               GenericEnv& inferred) {
    if (!pattern || actual.is_void()) return false;
    auto bind_const_param = [&](const std::string& name, int64_t val) {
        if (name.empty()) return;
        for (const auto& gp : generic_params) {
            if (gp.is_const && gp.name == name) {
                inferred.const_params[name] = ConstValue{Type::i32(), val, static_cast<double>(val), false};
                return;
            }
        }
    };
    if (pattern->args.empty()) {
        for (const auto& gp : generic_params) {
            if (!gp.is_const && gp.name == pattern->name) {
                auto [it, inserted] = inferred.type_params.emplace(pattern->name, actual);
                return inserted || it->second == actual;
            }
        }
    }
    if ((pattern->name == "vec2" || pattern->name == "vec3" || pattern->name == "vec4") &&
        actual.is_vector()) {
        uint32_t lanes = static_cast<uint32_t>(pattern->name.back() - '0');
        if (actual.dimension != lanes) return false;
        if (!pattern->args.empty() && pattern->args[0].type_arg) {
            return match_type_pattern(pattern->args[0].type_arg.get(), Type::scalar_type(actual.scalar), decl_mod, generic_params, ctx, inferred);
        }
        return true;
    }
    if (pattern->name == "vec" && pattern->args.size() == 2) {
        if (!actual.is_vector() && !actual.is_scalar()) return false;
        uint32_t lanes = actual.is_vector() ? actual.dimension : 1;
        if (pattern->args[0].type_arg) {
            match_type_pattern(pattern->args[0].type_arg.get(), Type::scalar_type(actual.scalar), decl_mod, generic_params, ctx, inferred);
        }
        bind_const_param(pattern->args[1].ident_or_const_name, lanes);
        return true;
    }
    if ((pattern->name == "mat2" || pattern->name == "mat3" || pattern->name == "mat4") &&
        actual.is_array() && actual.element_type().is_vector()) {
        uint32_t dim = static_cast<uint32_t>(pattern->name.back() - '0');
        if (actual.dimension != dim || actual.element_type().dimension != dim) return false;
        if (!pattern->args.empty() && pattern->args[0].type_arg) {
            return match_type_pattern(pattern->args[0].type_arg.get(), Type::scalar_type(actual.scalar), decl_mod, generic_params, ctx, inferred);
        }
        return true;
    }
    if (pattern->name == "array" && actual.is_array()) {
        if (!pattern->args.empty() && pattern->args[0].type_arg) {
            match_type_pattern(pattern->args[0].type_arg.get(), actual.element_type(), decl_mod, generic_params, ctx, inferred);
        }
        if (pattern->args.size() >= 2) {
            bind_const_param(pattern->args[1].ident_or_const_name, static_cast<int64_t>(actual.dimension));
        }
        return true;
    }
    if (pattern->name == "grid" && actual.is_grid()) {
        if (!pattern->args.empty()) {
            bind_const_param(pattern->args[0].ident_or_const_name, static_cast<int64_t>(actual.dimension));
        }
        return true;
    }
    if ((pattern->name == "stencil" || pattern->name == "stencil1d" ||
         pattern->name == "stencil2d" || pattern->name == "stencil3d") &&
        actual.is_stencil()) {
        if (!pattern->args.empty() && pattern->args[0].type_arg) {
            match_type_pattern(pattern->args[0].type_arg.get(), actual.element_type(), decl_mod, generic_params, ctx, inferred);
        }
        size_t rad_idx = 1;
        if (pattern->name == "stencil") {
            if (pattern->args.size() >= 2) {
                bind_const_param(pattern->args[1].ident_or_const_name, static_cast<int64_t>(actual.dimension));
            }
            rad_idx = 2;
        }
        if (pattern->args.size() > rad_idx) {
            int32_t r = actual.stencil_radius >= 0 ? actual.stencil_radius : 1;
            bind_const_param(pattern->args[rad_idx].ident_or_const_name, r);
        }
        return true;
    }
    if ((pattern->name == "store" || pattern->name == "read_store" ||
         pattern->name == "write_store" || pattern->name == "rw_store" ||
         pattern->name == "rstore" || pattern->name == "wstore" ||
         pattern->name == "store1d" || pattern->name == "store2d" || pattern->name == "store3d" ||
         pattern->name == "read_store1d" || pattern->name == "read_store2d" || pattern->name == "read_store3d" ||
         pattern->name == "write_store1d" || pattern->name == "write_store2d" || pattern->name == "write_store3d") &&
        actual.is_store()) {
        if (!pattern->args.empty() && pattern->args[0].type_arg) {
            match_type_pattern(pattern->args[0].type_arg.get(), actual.element_type(), decl_mod, generic_params, ctx, inferred);
        }
        if (pattern->args.size() >= 2) {
            bind_const_param(pattern->args[1].ident_or_const_name, static_cast<int64_t>(actual.dimension));
        }
        return true;
    }
    if (actual.is_struct() && !pattern->args.empty()) {
        std::string st_mod;
        const StructDecl* sdecl = ctx.find_struct_decl(decl_mod, pattern->name, &st_mod);
        const StructDef* sdef = ctx.out->types.find_struct(actual.struct_id);
        if (sdecl && sdef) {
            GenericEnv st_inferred;
            for (size_t fi = 0; fi < sdecl->fields.size() && fi < sdef->fields.size(); ++fi) {
                match_type_pattern(sdecl->fields[fi].type.get(), sdef->fields[fi].type, st_mod, sdecl->generic_params, ctx, st_inferred);
            }
            for (size_t gi = 0; gi < pattern->args.size() && gi < sdecl->generic_params.size(); ++gi) {
                const auto& sgp = sdecl->generic_params[gi];
                if (sgp.is_const) {
                    auto it = st_inferred.const_params.find(sgp.name);
                    if (it != st_inferred.const_params.end()) {
                        bind_const_param(pattern->args[gi].ident_or_const_name, it->second.int_val);
                    }
                } else if (pattern->args[gi].type_arg) {
                    auto it = st_inferred.type_params.find(sgp.name);
                    if (it != st_inferred.type_params.end()) {
                        match_type_pattern(pattern->args[gi].type_arg.get(), it->second, decl_mod, generic_params, ctx, inferred);
                    }
                }
            }
        }
        return true;
    }
    return true;
}
Type FnCheckState::check_user_call(Expr* e, const FnDecl& callee_decl, const std::string& callee_mod) {
    if (e->args.size() < callee_decl.params.size()) {
        for (size_t i = e->args.size(); i < callee_decl.params.size(); ++i) {
            if (!callee_decl.params[i].default_value) break;
            e->args.push_back(clone_expr(callee_decl.params[i].default_value.get()));
        }
    }
    if (e->args.size() != callee_decl.params.size()) {
        ctx.diags.error(e->span, "function '" + callee_decl.name + "' expects " +
                                 std::to_string(callee_decl.params.size()) + " argument(s), got " +
                                 std::to_string(e->args.size()));
        return Type::void_type();
    }
    // First type-check arguments without forced coercion if generic
    for (size_t i = 0; i < e->args.size(); ++i) {
        if (callee_decl.generic_params.empty()) {
            Type ptype = ctx.resolve_type(callee_decl.params[i].type.get(), callee_mod, {});
            check_expr(e->args[i].get(), ptype);
        } else {
            check_expr(e->args[i].get());
        }
    }
    GenericEnv call_env;
    if (!callee_decl.generic_params.empty()) {
        if (e->generic_args.size() > callee_decl.generic_params.size()) {
            ctx.diags.error(e->span, "too many generic arguments for function '" + callee_decl.name + "'");
            return Type::void_type();
        }
        auto make_const_param_val = [](const GenericParamDecl& gp, int64_t v) -> ConstValue {
            Type ct = Type::i32();
            if (gp.constraint_or_type) {
                if (gp.constraint_or_type->name == "bool") ct = Type::bool_type();
                else if (gp.constraint_or_type->name == "u32" || gp.constraint_or_type->name == "uint") ct = Type::u32();
            }
            return ConstValue{ct, v, static_cast<double>(v), v != 0};
        };
        // 1. Bind explicit generic arguments
        for (size_t i = 0; i < e->generic_args.size(); ++i) {
            const auto& gp = callee_decl.generic_params[i];
            const auto& ga = e->generic_args[i];
            if (gp.is_const) {
                std::optional<int64_t> val = ga.int_arg;
                if (!val && !ga.ident_or_const_name.empty()) {
                    auto cv = ctx.find_const(fn.module_name, {}, ga.ident_or_const_name, genv, scopes);
                    if (cv && (cv->type.is_integer() || cv->type.is_bool())) val = cv->int_val;
                }
                if (!val) {
                    ctx.diags.error(ga.span, "expected compile-time integer for const generic parameter '" + gp.name + "'");
                    val = 1;
                }
                call_env.const_params[gp.name] = make_const_param_val(gp, *val);
            } else {
                Type targ = Type::f32();
                if (ga.type_arg) {
                    targ = ctx.resolve_type(ga.type_arg.get(), fn.module_name, genv);
                } else if (!ga.ident_or_const_name.empty()) {
                    TypeExpr tmp{ga.span, ga.ident_or_const_name, {}};
                    targ = ctx.resolve_type(&tmp, fn.module_name, genv);
                }
                call_env.type_params[gp.name] = targ;
            }
        }
        // 2. Infer remaining generic parameters from argument types
        for (size_t i = 0; i < callee_decl.params.size(); ++i) {
            const TypeExpr* ptexpr = callee_decl.params[i].type.get();
            const Type& arg_t = e->args[i]->resolved_type;
            if (!ptexpr) continue;
            // Check direct generic param name
            bool is_gp_name = false;
            for (const auto& gp : callee_decl.generic_params) {
                if (!gp.is_const && gp.name == ptexpr->name && ptexpr->args.empty()) {
                    is_gp_name = true;
                    if (call_env.type_params.find(gp.name) == call_env.type_params.end() &&
                        !is_unsuffixed_literal(e->args[i].get())) {
                        call_env.type_params[gp.name] = arg_t;
                    }
                }
            }
            if (!is_gp_name) {
                match_type_pattern(ptexpr, arg_t, callee_mod, callee_decl.generic_params, ctx, call_env);
            }
        }
        // 3. Apply defaults or report missing generic parameters
        for (const auto& gp : callee_decl.generic_params) {
            if (gp.is_const) {
                if (call_env.const_params.find(gp.name) == call_env.const_params.end()) {
                    if (gp.default_int.has_value()) {
                        call_env.const_params[gp.name] = make_const_param_val(gp, *gp.default_int);
                    } else {
                        ctx.diags.error(e->span, "could not infer const generic parameter '" + gp.name + "' for '" + callee_decl.name + "'");
                        call_env.const_params[gp.name] = make_const_param_val(gp, 1);
                    }
                }
            } else {
                if (call_env.type_params.find(gp.name) == call_env.type_params.end()) {
                    if (gp.default_type) {
                        call_env.type_params[gp.name] = ctx.resolve_type(gp.default_type.get(), callee_mod, call_env);
                    } else {
                        // Second pass if all args were unsuffixed literals
                        call_env.type_params[gp.name] = Type::f32();
                    }
                }
            }
        }
    }
    const CheckedFunction* inst = ctx.instantiate_function(callee_decl, callee_mod, call_env, e->span, false);
    if (!inst) return Type::void_type();
    // Update call name to the mangled instantiation name so MIR lowering can look it up directly
    std::string inst_name = inst->name;
    std::vector<CheckedParam> inst_params = inst->params;
    Type inst_ret = inst->return_type;
    bool inst_f64 = inst->uses_f64;
    bool inst_grid = inst->uses_grid_coords;
    uint32_t inst_grid_dim = inst->grid_dim;
    e->kind = Expr::Kind::Call;
    e->path.clear();
    e->name = inst_name;
    if (inst_f64) note_f64(inst->f64_site ? &*inst->f64_site : &e->span);
    if (inst->uses_descriptors) fn.uses_descriptors = true;   // a resource read in the callee
    if (inst->uses_textures) fn.uses_textures = true;
    if (inst->uses_ray_query) fn.uses_ray_query = true;
    if (inst->uses_barriers_or_shared) fn.uses_barriers_or_shared = true;
    if (inst->uses_telemetry) fn.uses_telemetry = true;
    if (inst->required_stage) require_stage(*inst->required_stage, callee_decl.name, e->span);
    if (inst_grid) ensure_grid_dim(std::max(1u, inst_grid_dim));
    for (const auto& pr : inst->probes) {
        bool seen = false;
        for (const auto& existing : fn.probes) {
            if (existing.name == pr.name) { seen = true; break; }
        }
        if (!seen) fn.probes.push_back(pr);
    }
    for (const auto& lbl : inst->check_labels) {
        bool seen = false;
        for (const auto& existing : fn.check_labels) {
            if (existing == lbl) { seen = true; break; }
        }
        if (!seen) fn.check_labels.push_back(lbl);
    }
    // Coerce and validate arguments against instantiated parameter types, and propagate stencil offsets
    std::set<std::string> mut_borrowed_roots;
    for (size_t i = 0; i < e->args.size() && i < inst_params.size(); ++i) {
        const auto& cparam = inst_params[i];
        if (cparam.is_ref) {
            const Expr* arg = e->args[i].get();
            if (arg->kind != Expr::Kind::Borrow) {
                ctx.diags.error(arg->span, std::string("parameter '") + cparam.name + "' expects " +
                                           (cparam.is_mut_ref ? "'&mut " : "'&") + cparam.type.to_string() + "'");
            } else if (cparam.is_mut_ref && !arg->is_mut) {
                ctx.diags.error(arg->span, "parameter '" + cparam.name + "' requires mutable reference '&mut'");
            } else if (cparam.is_mut_ref) {
                const Expr* root = arg->lhs.get();
                while (root && (root->kind == Expr::Kind::Field || root->kind == Expr::Kind::Index)) root = root->lhs.get();
                if (root && root->kind == Expr::Kind::Ident && !mut_borrowed_roots.insert(root->name).second) {
                    ctx.diags.error(arg->span, "cannot pass '&mut " + root->name + "' multiple times in the same call");
                }
            }
            if (arg->resolved_type != cparam.type && !arg->resolved_type.is_void()) {
                ctx.diags.error(arg->span, "reference parameter '" + cparam.name + "' expects '" +
                                           cparam.type.to_string() + "', got '" + arg->resolved_type.to_string() + "'");
            }
        } else if (e->args[i]->kind == Expr::Kind::Borrow) {
            ctx.diags.error(e->args[i]->span, "cannot pass reference to by-value parameter '" + cparam.name + "'");
        } else if (cparam.type.is_stencil()) {
            if (!e->args[i]->resolved_type.is_stencil() ||
                e->args[i]->resolved_type.element_type() != cparam.type.element_type() ||
                e->args[i]->resolved_type.dimension != cparam.type.dimension) {
                ctx.diags.error(e->args[i]->span, "stencil argument type mismatch: expected '" +
                                                  cparam.type.to_string() + "', got '" +
                                                  e->args[i]->resolved_type.to_string() + "'");
            }
            // Propagate stencil offsets from callee parameter back to caller's stencil parameter
            if (e->args[i]->kind == Expr::Kind::Ident) {
                if (LocalVar* lv = lookup_var(e->args[i]->name)) {
                    if (lv->param_index >= 0 && static_cast<size_t>(lv->param_index) < fn.params.size()) {
                        auto& caller_param = fn.params[lv->param_index];
                        for (const auto& off : cparam.stencil_offsets) {
                            caller_param.record_stencil_offset(off.dx, off.dy, off.dz);
                            if (caller_param.declared_radius >= 0) {
                                int32_t m = std::max({std::abs(off.dx), std::abs(off.dy), std::abs(off.dz)});
                                if (m > caller_param.declared_radius) {
                                    ctx.diags.error(e->span, "called function '" + callee_decl.name +
                                                             "' accesses stencil offset exceeding declared radius " +
                                                             std::to_string(caller_param.declared_radius));
                                }
                            }
                        }
                        fn.max_stencil_radius = std::max(fn.max_stencil_radius, caller_param.inferred_radius);
                        for (int a = 0; a < 3; ++a) {
                            fn.stencil_halo[a] = std::max(fn.stencil_halo[a], caller_param.halo[a]);
                        }
                    }
                }
            }
        } else if (cparam.type.is_store()) {
            if (!e->args[i]->resolved_type.is_store() ||
                e->args[i]->resolved_type.element_type() != cparam.type.element_type() ||
                e->args[i]->resolved_type.dimension != cparam.type.dimension) {
                ctx.diags.error(e->args[i]->span, "store argument type mismatch");
            }
            if (can_Write(cparam.type.access) && !can_Write(e->args[i]->resolved_type.access)) {
                ctx.diags.error(e->args[i]->span, "cannot pass read-only store to writable store parameter");
            }
            if (can_Read(cparam.type.access) && !can_Read(e->args[i]->resolved_type.access)) {
                ctx.diags.error(e->args[i]->span, "cannot pass write-only store to readable store parameter");
            }
        } else {
            // A literal to a generic parameter keeps the type inference gave it.
            check_assignable(e->args[i].get(), cparam.type, ctx.diags, e->args[i]->span,
                             !type_expr_mentions_generic(callee_decl.params[i].type.get(), callee_decl.generic_params));
        }
    }
    e->resolved_type = inst_ret;
    mark_type_usage(inst_ret);
    return inst_ret;
}

Type FnCheckState::check_expr(Expr* e, std::optional<Type> expected) {
    if (!e) return Type::void_type();
    SiteScope at(*this, &e->span);
    switch (e->kind) {
        case Expr::Kind::IntLit: {
            ScalarKind sk = (e->literal_suffix != ScalarKind::Void) ? e->literal_suffix : ScalarKind::I32;
            if (e->literal_suffix == ScalarKind::Void && expected && expected->is_integer() && expected->is_scalar()) {
                sk = expected->scalar;
            }
            e->resolved_type = Type::scalar_type(sk);
            mark_type_usage(e->resolved_type);
            return e->resolved_type;
        }
        case Expr::Kind::FloatLit: {
            ScalarKind sk = (e->literal_suffix != ScalarKind::Void) ? e->literal_suffix : ScalarKind::F32;
            if (e->literal_suffix == ScalarKind::Void && expected) {
                if (expected->is_f64() || ((expected->is_vector() || expected->is_array()) && expected->scalar == ScalarKind::F64)) {
                    sk = ScalarKind::F64;
                } else if (expected->is_df32() || ((expected->is_vector() || expected->is_array()) && expected->scalar == ScalarKind::DF32)) {
                    sk = ScalarKind::DF32;
                }
            }
            e->resolved_type = Type::scalar_type(sk);
            mark_type_usage(e->resolved_type);
            return e->resolved_type;
        }
        case Expr::Kind::BoolLit:
            e->resolved_type = Type::bool_type();
            return e->resolved_type;
        case Expr::Kind::StringLit:
            e->resolved_type = Type::void_type();
            return e->resolved_type;
        case Expr::Kind::Ident: {
            if (LocalVar* lv = lookup_var(e->name)) {
                if (lv->is_const) {
                    fold_const_into_expr(e, lv->const_val);
                }
                e->resolved_type = lv->type;
                mark_type_usage(lv->type);
                return lv->type;
            }
            auto cv = ctx.find_const(fn.module_name, {}, e->name, genv, scopes);
            if (cv) {
                if (auto kkey = ctx.find_knob_key(fn.module_name, {}, e->name)) {
                    auto kit = ctx.knob_index_by_key.find(*kkey);
                    if (ctx.runtime_knobs && kit != ctx.knob_index_by_key.end() && kit->second < ctx.out->runtime_knobs.size()) {
                        e->is_runtime_knob = true;
                        e->runtime_knob_index = kit->second;
                        e->knob_key = *kkey;
                        e->resolved_type = ctx.out->runtime_knobs[kit->second].type;
                        mark_type_usage(e->resolved_type);
                        return e->resolved_type;
                    }
                    fold_const_into_expr(e, *cv);
                    e->knob_key = *kkey;
                } else {
                    fold_const_into_expr(e, *cv);
                }
                mark_type_usage(cv->type);
                return cv->type;
            }
            if (int32_t g = ctx.find_global(fn.module_name, {}, e->name); g >= 0) {
                e->global_index = g;
                const auto& gp = ctx.out->globals[static_cast<size_t>(g)];
                note_global_resource_use(*this, gp, e->span);
                mark_type_usage(gp.type);
                return e->resolved_type = gp.type;
            }
            ctx.diags.error(e->span, "undeclared identifier '" + e->name + "'");
            return Type::void_type();
        }
        case Expr::Kind::Path: {
            auto cv = ctx.find_const(fn.module_name, e->path, e->name, genv, scopes);
            if (cv) {
                if (auto kkey = ctx.find_knob_key(fn.module_name, e->path, e->name)) {
                    auto kit = ctx.knob_index_by_key.find(*kkey);
                    if (ctx.runtime_knobs && kit != ctx.knob_index_by_key.end() && kit->second < ctx.out->runtime_knobs.size()) {
                        e->is_runtime_knob = true;
                        e->runtime_knob_index = kit->second;
                        e->knob_key = *kkey;
                        e->resolved_type = ctx.out->runtime_knobs[kit->second].type;
                        mark_type_usage(e->resolved_type);
                        return e->resolved_type;
                    }
                    fold_const_into_expr(e, *cv);
                    e->knob_key = *kkey;
                } else {
                    fold_const_into_expr(e, *cv);
                }
                mark_type_usage(cv->type);
                return cv->type;
            }
            if (int32_t g = ctx.find_global(fn.module_name, e->path, e->name); g >= 0) {
                e->global_index = g;
                const auto& gp = ctx.out->globals[static_cast<size_t>(g)];
                note_global_resource_use(*this, gp, e->span);
                mark_type_usage(gp.type);
                return e->resolved_type = gp.type;
            }
            ctx.diags.error(e->span, "undeclared constant or symbol '" + ModuleRegistry::format_module_path(e->path) + "'");
            return Type::void_type();
        }
        case Expr::Kind::Unary: {
            Type sub = check_expr(e->lhs.get(), e->unary_op == UnaryOp::Not ? Type::bool_type() : expected);
            if (sub.is_newtype()) {
                Type r = check_newtype_unary(*this, e, sub);
                if (!r.is_scalar() && !expr_has_runtime_knob(e)) {
                    if (auto cv = ctx.eval_const_expr(e, fn.module_name, genv, {})) {
                        cv->type = r;
                        fold_const_into_expr(e, *cv);
                    }
                }
                return r;
            }
            if (e->unary_op == UnaryOp::Not) {
                if (!sub.is_bool()) ctx.diags.error(e->span, "logical '!' requires a bool operand");
                return e->resolved_type = Type::bool_type();
            }
            if (e->unary_op == UnaryOp::BitNot && !sub.is_integer()) {
                ctx.diags.error(e->span, "bitwise '~' requires an integer operand");
            }
            e->resolved_type = sub;
            mark_type_usage(sub);
            if (!sub.is_scalar() && !expr_has_runtime_knob(e)) {
                if (auto cv = ctx.eval_const_expr(e, fn.module_name, genv, {})) {
                    cv->type = sub;
                    fold_const_into_expr(e, *cv);
                }
            }
            return sub;
        }
        case Expr::Kind::Binary: {
            bool is_cmp = (e->binary_op == BinaryOp::Eq || e->binary_op == BinaryOp::Ne || e->binary_op == BinaryOp::Lt ||
                           e->binary_op == BinaryOp::Le || e->binary_op == BinaryOp::Gt || e->binary_op == BinaryOp::Ge);
            Type lt = check_expr(e->lhs.get(), is_cmp ? std::nullopt : expected);
            if ((e->binary_op == BinaryOp::LogAnd || e->binary_op == BinaryOp::LogOr) &&
                !expr_has_runtime_knob(e->lhs.get())) {
                if (auto lcv = ctx.eval_const_expr(e->lhs.get(), fn.module_name, genv, scopes);
                    lcv && lcv->type.is_bool()) {
                    if ((e->binary_op == BinaryOp::LogAnd && !lcv->bool_val) ||
                        (e->binary_op == BinaryOp::LogOr && lcv->bool_val)) {
                        fold_const_into_expr(e, *lcv);
                        return Type::bool_type();
                    }
                    ExprPtr rhs = std::move(e->rhs);
                    *e = std::move(*rhs);
                    return check_expr(e, Type::bool_type());
                }
            }
            std::optional<Type> rhs_exp = is_cmp ? ((!lt.is_void() && !is_unsuffixed_literal(e->lhs.get())) ? std::optional<Type>(lt) : std::nullopt)
                                                 : ((e->binary_op == BinaryOp::Mul && (lt.is_matrix() || lt.is_vector())) ? std::nullopt : expected);
            Type rt = check_expr(e->rhs.get(), rhs_exp);
            if (e->binary_op == BinaryOp::Mul && !lt.is_scalar() && !rt.is_scalar() && (lt.is_matrix() || rt.is_matrix())) {
                Type res = lt;
                bool ok = (lt.scalar == rt.scalar);
                if (lt.is_matrix() && rt.is_vector()) {
                    ok = ok && (lt.dimension == rt.dimension);
                    res = Type::vec(lt.scalar, lt.elem_lanes);
                } else if (lt.is_vector() && rt.is_matrix()) {
                    ok = ok && (lt.dimension == rt.elem_lanes);
                    res = Type::vec(rt.scalar, rt.dimension);
                } else if (lt.is_matrix() && rt.is_matrix()) {
                    ok = ok && (lt.dimension == rt.elem_lanes);
                    res = Type::mat(lt.scalar, rt.dimension, lt.elem_lanes);
                } else {
                    ok = false;
                }
                if (!ok) ctx.diags.error(e->span, "matrix product dimension/scalar mismatch: '" + lt.to_string() + "' * '" + rt.to_string() + "'");
                mark_type_usage(res);
                e->resolved_type = res;
                return res;
            }
            if (lt != rt) {
                if (!coerce_expr_to_type(e->rhs.get(), lt)) coerce_expr_to_type(e->lhs.get(), rt);
                if (e->lhs->resolved_type != e->rhs->resolved_type &&
                    !promote_int_literal_to_float(e->rhs.get(), e->lhs->resolved_type)) {
                    promote_int_literal_to_float(e->lhs.get(), e->rhs->resolved_type);
                }
                lt = e->lhs->resolved_type;
                rt = e->rhs->resolved_type;
            }
            if (auto nt_res = check_newtype_or_enum_binary(*this, e, lt, rt)) {
                if (!nt_res->is_scalar() && !expr_has_runtime_knob(e)) {
                    if (auto cv = ctx.eval_const_expr(e, fn.module_name, genv, {})) {
                        cv->type = *nt_res;
                        fold_const_into_expr(e, *cv);
                    }
                }
                return *nt_res;
            }
            if (lt != rt) {
                if ((lt.is_f64() && rt.is_f32()) || (lt.is_f32() && rt.is_f64())) {
                    ctx.diags.error(e->span, "cannot mix 'f64' and 'f32' without an explicit cast");
                } else {
                    ctx.diags.error(e->span, "binary operator type mismatch: '" + lt.to_string() + "' vs '" + rt.to_string() + "'");
                }
            }
            mark_type_usage(lt);
            switch (e->binary_op) {
                case BinaryOp::Eq: case BinaryOp::Ne: case BinaryOp::Lt: case BinaryOp::Le:
                case BinaryOp::Gt: case BinaryOp::Ge: case BinaryOp::LogAnd: case BinaryOp::LogOr:
                    return e->resolved_type = Type::bool_type();
                default:
                    e->resolved_type = lt;
                    if (!lt.is_scalar() && !expr_has_runtime_knob(e)) {
                        if (auto cv = ctx.eval_const_expr(e, fn.module_name, genv, {})) {
                            cv->type = lt;
                            fold_const_into_expr(e, *cv);
                        }
                    }
                    return lt;
            }
        }
        case Expr::Kind::Select: {
            if (auto ccv = ctx.eval_const_expr(e->cond.get(), fn.module_name, genv, scopes);
                ccv && ccv->type.is_bool()) {
                ExprPtr chosen = ccv->bool_val ? std::move(e->lhs) : std::move(e->rhs);
                *e = std::move(*chosen);
                return check_expr(e, expected);
            }
            Type ct = check_expr(e->cond.get(), Type::bool_type());
            if (!ct.is_bool()) {
                ctx.diags.error(e->cond->span, "ternary condition must be 'bool'");
            }
            Type lt = check_expr(e->lhs.get(), expected);
            Type rt = check_expr(e->rhs.get(), expected);
            if (lt != rt) {
                if (!coerce_expr_to_type(e->rhs.get(), lt)) {
                    coerce_expr_to_type(e->lhs.get(), rt);
                }
                lt = e->lhs->resolved_type;
                rt = e->rhs->resolved_type;
            }
            if (lt != rt) {
                ctx.diags.error(e->span, "ternary branches must have identical types ('" +
                                         lt.to_string() + "' vs '" + rt.to_string() + "')");
            }
            validate_ray_query_type_context(lt, "a ternary expression", e->span, ctx.diags);
            mark_type_usage(lt);
            e->resolved_type = lt;
            return lt;
        }
        case Expr::Kind::Cast:
            return check_newtype_or_enum_cast(*this, e);
        case Expr::Kind::Call: {
            if (e->path.empty() &&
                (((e->name == "probe" || e->name == "__probe") && e->args.size() == 2) ||
                 ((e->name == "check" || e->name == "__check") && e->args.size() == 2) ||
                 ((e->name == "probe_if" || e->name == "__probe_if") && e->args.size() == 3)) &&
                e->args[0] && e->args[0]->kind == Expr::Kind::StringLit) {
                return check_ad_or_quadrature_call(e, expected);
            }
            std::string callee_mod;
            const FnDecl* fdecl = ctx.find_fn_decl(fn.module_name, e->path, e->name, &callee_mod);
            if (fdecl) {
                return check_user_call(e, *fdecl, callee_mod);
            }
            if (e->path.empty() && e->name == "grad_knob") {
                return check_grad_knob_call(e, expected);
            }
            if (e->path.empty() &&
                (e->name == "probe" || e->name == "probe_if" || e->name == "check" ||
                 e->name == "grad" || e->name == "expect" ||
                 e->name == "moments" || e->name == "cell_expect")) {
                return check_ad_or_quadrature_call(e, expected);
            }
            if (!e->path.empty()) {
                if (auto nt_t = check_newtype_constructor(*this, e, ModuleRegistry::format_module_path(e->path))) {
                    return *nt_t;
                }
                ctx.diags.error(e->span, "unknown function '" + ModuleRegistry::format_module_path(e->path) + "'");
                return Type::void_type();
            }
            return check_builtin_call(e, expected);
        }
        case Expr::Kind::MethodCall:
            return check_method_call(e);
        case Expr::Kind::Field: {
            Type recv = check_expr(e->lhs.get());
            const std::string& f = e->name;
            if (recv.is_newtype()) {
                if (f == "0") {
                    Type u = ctx.out->types.unwrap_newtype(recv);
                    e->resolved_type = u;
                    mark_type_usage(u);
                    return u;
                }
                ctx.diags.error(e->span, "cannot access field '" + f + "' directly on newtype '" +
                                         recv.to_string() + "' (unwrap with '.0' first)");
                return Type::void_type();
            }
            // Allow .x on scalar (for D=1 generic vector code) and .hi/.lo on df32 / vecN<df32>
            if (recv.is_scalar() && (f == "x" || f == "r")) {
                e->resolved_type = recv;
                return recv;
            }
            if ((recv.is_df32() || (recv.is_vector() && recv.scalar == ScalarKind::DF32)) &&
                (f == "hi" || f == "lo")) {
                Type rt = recv.is_vector() ? Type::vec(ScalarKind::F32, recv.dimension) : Type::f32();
                e->resolved_type = rt;
                return rt;
            }
            if (recv.is_vector()) {
                if (f.empty() || f.size() > 4) {
                    ctx.diags.error(e->span, "invalid vector swizzle '." + f + "'");
                    return Type::scalar_type(recv.scalar);
                }
                for (char c : f) {
                    uint32_t idx = 4;
                    if (c == 'x' || c == 'r' || c == 's') idx = 0;
                    else if (c == 'y' || c == 'g' || c == 't') idx = 1;
                    else if (c == 'z' || c == 'b' || c == 'p') idx = 2;
                    else if (c == 'w' || c == 'a' || c == 'q') idx = 3;
                    if (idx >= recv.dimension) {
                        ctx.diags.error(e->span, "vector swizzle component '" + std::string(1, c) +
                                                 "' out of bounds for '" + recv.to_string() + "'");
                    }
                }
                Type rt = (f.size() == 1) ? Type::scalar_type(recv.scalar)
                                          : Type::vec(recv.scalar, static_cast<uint32_t>(f.size()));
                e->resolved_type = rt;
                if (!expr_has_runtime_knob(e)) {
                    if (auto cv = ctx.eval_const_expr(e, fn.module_name, genv, {})) {
                        fold_const_into_expr(e, *cv);
                    }
                }
                return rt;
            }
            if (recv.is_uniform() || (recv.is_buffer() && recv.element_type().is_struct()))
                recv = recv.element_type();   // a field of the block's T
            if (recv.is_struct()) {
                const StructDef* sdef = ctx.out->types.find_struct(recv.struct_id);
                if (sdef) {
                    if (const StructField* sf = sdef->find_field(f)) {
                        e->resolved_type = sf->type;
                        mark_type_usage(sf->type);
                        return sf->type;
                    }
                }
                ctx.diags.error(e->span, "struct '" + recv.struct_name + "' has no field '" + f + "'");
                return Type::void_type();
            }
            ctx.diags.error(e->span, "cannot access field '" + f + "' on type '" + recv.to_string() + "'");
            return Type::void_type();
        }
        case Expr::Kind::Index: {
            Type recv = check_expr(e->lhs.get());
            if (recv.is_buffer()) {   // an element of a storage buffer
                if (e->args.size() != 1) {
                    ctx.diags.error(e->span, "a buffer takes 1 index");
                }
                for (auto& a : e->args) {
                    Type at = check_expr(a.get(), Type::i32());
                    if (!at.is_integer() || !at.is_scalar()) {
                        ctx.diags.error(a->span, "buffer index must be a scalar integer, got '" + at.to_string() + "'");
                    }
                }
                Type elem = recv.element_type();
                mark_type_usage(elem);
                e->resolved_type = elem;
                return elem;
            }
            if (recv.is_stencil()) {
                LocalVar* lv = (e->lhs->kind == Expr::Kind::Ident) ? lookup_var(e->lhs->name) : nullptr;
                if (lv && lv->param_index >= 0) {
                    validate_stencil_access(fn.params[lv->param_index], e->args, e->span);
                }
                Type elem = recv.element_type();
                mark_type_usage(elem);
                e->resolved_type = elem;
                return elem;
            }
            if (recv.is_store()) {
                if (!can_Read(recv.access)) {
                    ctx.diags.error(e->span, "cannot read from write-only store");
                }
                if (e->args.size() != recv.dimension) {
                    ctx.diags.error(e->span, "store indexing expects " + std::to_string(recv.dimension) + " index argument(s)");
                }
                for (auto& a : e->args) {
                    Type at = check_expr(a.get(), Type::i32());
                    if (!at.is_integer() || !at.is_scalar()) {
                        ctx.diags.error(a->span, "store index must be a scalar integer, got '" + at.to_string() + "'");
                    }
                }
                Type elem = recv.element_type();
                mark_type_usage(elem);
                e->resolved_type = elem;
                return elem;
            }
            if (recv.is_vector() || recv.is_array() || recv.is_scalar()) {
                if (e->args.size() != 1) {
                    ctx.diags.error(e->span, "indexing expects 1 index expression");
                } else {
                    Type at = check_expr(e->args[0].get(), Type::i32());
                    if (!at.is_integer() || !at.is_scalar()) {
                        ctx.diags.error(e->args[0]->span, "index must be a scalar integer, got '" + at.to_string() + "'");
                    }
                }
                Type elem = recv.element_type();
                e->resolved_type = elem;
                if (!expr_has_runtime_knob(e)) {
                    if (auto cv = ctx.eval_const_expr(e, fn.module_name, genv, {})) {
                        fold_const_into_expr(e, *cv);
                    }
                }
                return elem;
            }
            ctx.diags.error(e->span, "type '" + recv.to_string() + "' is not indexable");
            return Type::void_type();
        }
        case Expr::Kind::StructLit: {
            Type st_type = ctx.resolve_type(e->target_type.get(), fn.module_name, genv);
            if (!st_type.is_struct()) {
                ctx.diags.error(e->span, "'" + (e->target_type ? e->target_type->name : "") + "' is not a struct type");
                return Type::void_type();
            }
            const StructDef* sdef = ctx.out->types.find_struct(st_type.struct_id);
            if (sdef) {
                for (auto& fi : e->fields) {
                    const StructField* sf = sdef->find_field(fi.name);
                    if (!sf) {
                        ctx.diags.error(fi.span, "struct '" + sdef->name + "' has no field '" + fi.name + "'");
                        check_expr(fi.value.get());
                    } else {
                        check_expr(fi.value.get(), sf->type);
                        check_assignable(fi.value.get(), sf->type, ctx.diags, fi.span);
                    }
                }
            }
            mark_type_usage(st_type);
            e->resolved_type = st_type;
            return st_type;
        }
        case Expr::Kind::Borrow: {
            Type inner = check_expr(e->lhs.get(), expected);
            const Expr* root = e->lhs.get();
            while (root && (root->kind == Expr::Kind::Field || root->kind == Expr::Kind::Index)) root = root->lhs.get();
            LocalVar* lv = (root && root->kind == Expr::Kind::Ident) ? lookup_var(root->name) : nullptr;
            if (!lv) {
                ctx.diags.error(e->span, "cannot take reference of non-variable expression");
            } else if (e->is_mut && !lv->is_mutable && !(lv->type.is_buffer() && lv->type.access != AccessMode::Read)) {
                ctx.diags.error(e->span, "cannot take mutable reference '&mut' of immutable variable '" + root->name + "'");
            }
            e->resolved_type = inner;
            return inner;
        }
    }
    return Type::void_type();
}

const CheckedFunction* SemaContext::instantiate_function(
    const FnDecl& decl,
    const std::string& decl_mod,
    const GenericEnv& genv,
    const SourceSpan& call_site,
    bool as_entry_kernel) {
    // Build mangled name
    std::string mangled = (decl_mod == out->module_name) ? decl.name : (decl_mod + "__" + decl.name);
    if (!decl.generic_params.empty()) {
        for (const auto& gp : decl.generic_params) {
            mangled += "_";
            if (gp.is_const) {
                auto it = genv.const_params.find(gp.name);
                mangled += (it != genv.const_params.end()) ? std::to_string(it->second.int_val) : "0";
            } else {
                auto it = genv.type_params.find(gp.name);
                std::string ts = (it != genv.type_params.end()) ? it->second.to_string() : "void";
                for (char c : ts) {
                    if (std::isalnum(static_cast<unsigned char>(c))) mangled.push_back(c);
                    else mangled.push_back('_');
                }
            }
        }
    }
    // Check recursion first
    for (const auto& active : active_fn_stack) {
        if (active == mangled) {
            diags.error(call_site, "recursive function call to '" + decl.name + "' is not allowed in GPU/world kernels");
            return nullptr;
        }
    }
    auto existing_it = fn_instances.find(mangled);
    if (existing_it != fn_instances.end()) {
        return &out->functions[existing_it->second];
    }
    CheckedFunction cfn;
    cfn.span = decl.span;
    cfn.name = mangled;
    cfn.source_name = decl.name;
    cfn.module_name = decl_mod;
    for (const auto& gp : decl.generic_params) {
        if (gp.is_const) {
            auto it = genv.const_params.find(gp.name);
            cfn.generic_args.push_back(it != genv.const_params.end() ? std::to_string(it->second.int_val) : "0");
        } else {
            auto it = genv.type_params.find(gp.name);
            cfn.generic_args.push_back(it != genv.type_params.end() ? it->second.to_string() : "void");
        }
    }
    cfn.is_pub = decl.is_pub;
    cfn.is_entry_kernel = as_entry_kernel || decl.is_entry_kernel();
    if (decl.has_attribute("vertex")) {
        cfn.stage = Stage::Vertex;
        cfn.required_stage = Stage::Vertex;
    } else if (decl.has_attribute("fragment")) {
        cfn.stage = Stage::Fragment;
        cfn.required_stage = Stage::Fragment;
    } else {
        cfn.stage = Stage::Compute;
        if (cfn.is_entry_kernel) cfn.required_stage = Stage::Compute;
    }
    cfn.cpu_only = decl.has_attribute("cpu");
    if (const Attribute* grid_attr = decl.find_attribute("grid")) {
        if (!grid_attr->int_args.empty()) {
            int64_t gd = grid_attr->int_args[0];
            if (gd < 1 || gd > 3) diags.error(grid_attr->span, "@grid(D) dimension D must be 1, 2, or 3");
            else cfn.grid_dim = static_cast<uint32_t>(gd);
        } else {
            cfn.grid_dim = 2;
        }
    }
    if (const Attribute* wg_attr = decl.find_attribute("workgroup_size")) {
        cfn.has_explicit_local_size = true;
        for (size_t i = 0; i < 3; ++i) {
            int64_t sz = (i < wg_attr->int_args.size()) ? wg_attr->int_args[i] : 1;
            if (sz <= 0) {
                diags.error(wg_attr->span, "@workgroup_size dimensions must be > 0");
                sz = 1;
            }
            cfn.local_size[i] = static_cast<uint32_t>(sz);
        }
    }
    for (const auto& pdecl : decl.params) {
        CheckedParam cp;
        cp.span = pdecl.span;
        cp.name = pdecl.name;
        cp.is_ref = pdecl.is_ref;
        cp.is_mut_ref = pdecl.is_mut_ref;
        if (cfn.is_entry_kernel && cp.is_ref) {
            diags.error(cp.span, "entry kernel parameter '" + cp.name + "' cannot be a reference (& / &mut)");
        }
        cp.type = resolve_type(pdecl.type.get(), decl_mod, genv);
        cp.access = cp.type.access;
        if (cp.type.scalar == ScalarKind::F64 ||
            ((cp.type.is_struct() || cp.type.is_array()) &&
             [&] { for (auto sk : out->types.flatten_scalars(cp.type)) if (sk == ScalarKind::F64) return true; return false; }())) {
            cfn.uses_f64 = true;
            if (!cfn.f64_site) cfn.f64_site = pdecl.type ? pdecl.type->span : cp.span;
        }
        if (cp.type.is_scalar()) cp.role = ParamRole::Scalar;
        else if (cp.type.is_vector()) cp.role = ParamRole::Vector;
        else if (cp.type.is_struct()) cp.role = ParamRole::Struct;
        else if (cp.type.is_array()) cp.role = ParamRole::Array;
        else if (cp.type.is_grid()) {
            cp.role = ParamRole::Grid;
            cfn.uses_grid_coords = true;
            cfn.grid_dim = std::max(cfn.grid_dim, cp.type.dimension);
        } else if (cp.type.is_store()) {
            cp.role = ParamRole::Store;
            cfn.grid_dim = std::max(cfn.grid_dim, cp.type.dimension);
        } else if (cp.type.is_stencil()) {
            cp.role = ParamRole::Stencil;
            cp.declared_radius = cp.type.stencil_radius;
            cfn.grid_dim = std::max(cfn.grid_dim, cp.type.dimension);
        } else if (cp.type.is_image()) {
            cp.role = ParamRole::Image;
            cp.image_format = resolve_image_format(cp, pdecl.find_attribute("format"), diags);
        } else if (cp.type.is_sampler()) cp.role = ParamRole::Sampler;
        else if (cp.type.is_uniform()) cp.role = ParamRole::Uniform;
        else if (cp.type.is_buffer()) cp.role = ParamRole::Buffer;
        else classify_accel_struct_param(cp, cfn, diags);
        if (cp.role == ParamRole::Image || cp.role == ParamRole::Sampler || cp.role == ParamRole::Uniform ||
            cp.role == ParamRole::Buffer)
            cfn.uses_descriptors = true;
        if (cp.role == ParamRole::Image || cp.role == ParamRole::Sampler)
            cfn.uses_textures = true;
        for (const auto& pattr : pdecl.attributes) {
            if (pattr.name == "binding") {
                if (pattr.int_args.size() == 1) cp.descriptor_binding = static_cast<uint32_t>(pattr.int_args[0]);
                else if (pattr.int_args.size() >= 2) {
                    cp.descriptor_set = static_cast<uint32_t>(pattr.int_args[0]);
                    cp.descriptor_binding = static_cast<uint32_t>(pattr.int_args[1]);
                }
            }
        }
        if (const Attribute* loc = pdecl.find_attribute("location")) {
            if (cfn.stage != Stage::Vertex && cfn.stage != Stage::Fragment) diags.error(loc->span, "@location is a vertex or fragment stage's input");
            if (loc->int_args.size() != 1 || loc->int_args[0] < 0) diags.error(loc->span, "@location takes one location, e.g. @location(0)");
            if (!(cp.type.is_scalar() || cp.type.is_vector()) ||
                (cp.type.scalar != ScalarKind::F32 && cp.type.scalar != ScalarKind::I32 && cp.type.scalar != ScalarKind::U32))
                diags.error(cp.span, "a stage input is f32, i32 or u32, or a vector of one");
            cp.role = ParamRole::StageInput;
            cp.location = loc->int_args.empty() ? 0 : static_cast<uint32_t>(loc->int_args[0]);
            cp.flat = pdecl.find_attribute("flat") != nullptr || cp.type.scalar != ScalarKind::F32;
        } else if (pdecl.find_attribute("flat")) {
            diags.error(cp.span, "@flat marks a stage input (@location)");
        }
        cfn.params.push_back(std::move(cp));
    }
    if (!cfn.has_explicit_local_size) {
        if (cfn.grid_dim == 2) { cfn.local_size[0] = 8; cfn.local_size[1] = 8; cfn.local_size[2] = 1; }
        else if (cfn.grid_dim == 3) { cfn.local_size[0] = 4; cfn.local_size[1] = 4; cfn.local_size[2] = 4; }
    }
    cfn.return_type = decl.return_type ? resolve_type(decl.return_type.get(), decl_mod, genv) : Type::void_type();
    validate_ray_query_type_context(cfn.return_type, "a function return type", decl.span, diags);
    if (cfn.return_type.scalar == ScalarKind::F64 ||
        ((cfn.return_type.is_struct() || cfn.return_type.is_array()) &&
         [&] { for (auto sk : out->types.flatten_scalars(cfn.return_type)) if (sk == ScalarKind::F64) return true; return false; }())) {
        cfn.uses_f64 = true;
        if (!cfn.f64_site) cfn.f64_site = decl.return_type ? decl.return_type->span : decl.span;
    }
    for (const auto& s : decl.body) cfn.body.push_back(clone_stmt(s.get()));
    active_fn_stack.push_back(mangled);
    {
        FnCheckState state{*this, cfn, genv, {}, 0};
        state.push_scope();
        for (size_t i = 0; i < cfn.params.size(); ++i) {
            const bool is_val_param = cfn.params[i].role == ParamRole::Scalar ||
                                      cfn.params[i].role == ParamRole::Vector ||
                                      cfn.params[i].role == ParamRole::Struct ||
                                      cfn.params[i].role == ParamRole::Array;
            const bool is_mut_param = cfn.params[i].is_ref ? cfn.params[i].is_mut_ref : is_val_param;
            state.scopes.back()[cfn.params[i].name] = LocalVar{cfn.params[i].name, cfn.params[i].type, is_mut_param, false, false, {}, static_cast<int>(i)};
        }
        for (const auto& [cname, cval] : genv.const_params) {
            state.scopes.back()[cname] = LocalVar{cname, cval.type, false, true, false, cval, -1};
        }
        state.check_block_stmts(cfn.body);
        state.pop_scope();
    }
    active_fn_stack.pop_back();
    size_t idx = out->functions.size();
    out->functions.push_back(std::move(cfn));
    fn_instances[mangled] = idx;
    return &out->functions[idx];
}
} // namespace brokernel::detail
