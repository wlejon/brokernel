#include "lowering_internal.h"
#include <algorithm>
#include <cmath>
namespace brokernel::detail {
MirBodyLowerer::LocScope::LocScope(MirBodyLowerer& l, const SourceSpan& sp)
    : bld(l.kb.builder()), saved(l.kb.builder().current_loc()) {
    if (sp.start.line == 0) return;
    brass::Module* m = bld.current_module();
    if (!m) return;
    uint32_t file = saved.file_id;
    if (!sp.file.empty()) {
        if (sp.file == l.last_loc_file && l.last_loc_file_id != 0) {
            file = l.last_loc_file_id;
        } else {
            file = m->debug_context().get_or_add_file(sp.file);
            l.last_loc_file = sp.file;
            l.last_loc_file_id = file;
        }
    }
    bld.set_current_loc(brass::DebugLoc(file, sp.start.line, sp.start.column, saved.inlined_at_id));
}

ValueList MirBodyLowerer::lower_expr(const Expr* e) {
    if (!e) return {};
    LocScope loc_scope(*this, e->span);
    if (e->is_runtime_knob) return lower_runtime_knob(e);
    switch (e->kind) {
        case Expr::Kind::IntLit: {
            ScalarKind sk = e->resolved_type.scalar;
            if (sk == ScalarKind::I64 || sk == ScalarKind::U64) {
                return {b.build_iconst_i64(e->int_val)};
            }
            return {b.build_iconst_i32(static_cast<int32_t>(e->int_val))};
        }
        case Expr::Kind::FloatLit: {
            if (e->resolved_type.scalar == ScalarKind::F64) {
                return {b.build_fconst_f64(e->float_val)};
            }
            if (e->resolved_type.scalar == ScalarKind::DF32) {
                return lower_df32_const(e->float_val);
            }
            return {b.build_fconst_f32(static_cast<float>(e->float_val))};
        }
        case Expr::Kind::BoolLit:
            return {e->bool_val ? b.true_value() : b.build_iconst_i32(0)};
        case Expr::Kind::StringLit:
            return {};
        case Expr::Kind::Ident: {
            if (auto v = try_shared_read(e)) return *v;
            if (e->global_index >= 0) return global_value(e);
            if (auto v = try_block_read(e)) return *v;
            if (auto v = try_local_read(e)) return *v;
            int id = lookup_var_id(e->name);
            if (id >= 0) return var_values[id];
            return make_zero_leaves(e->resolved_type);
        }
        case Expr::Kind::Path:
            if (auto v = try_shared_read(e)) return *v;
            if (e->global_index >= 0) return global_value(e);
            return make_zero_leaves(e->resolved_type);
        case Expr::Kind::Unary: {
            ValueList sub = lower_expr(e->lhs.get());
            ValueList out;
            out.reserve(sub.size());
            for (brass::Value* v : sub) {
                if (e->unary_op == UnaryOp::Neg) {
                    out.push_back(b.build_neg(v));
                } else if (e->unary_op == UnaryOp::Not) {
                    out.push_back(b.build_eq(v, b.build_iconst_i32(0)));
                } else if (e->unary_op == UnaryOp::BitNot) {
                    out.push_back(b.build_not(v));
                } else {
                    out.push_back(v);
                }
            }
            return out;
        }
        case Expr::Kind::Binary: {
            if (e->binary_op == BinaryOp::LogAnd || e->binary_op == BinaryOp::LogOr) {
                ValueList lv = lower_expr(e->lhs.get());
                brass::Value* l = lv.empty() ? b.build_iconst_i32(0) : lv[0];
                brass::Value* cond = (e->binary_op == BinaryOp::LogAnd)
                                         ? l
                                         : b.build_eq(l, b.build_iconst_i32(0));
                if (b.vector_mode()) {
                    brass::Value* outer = b.mask;
                    b.mask = outer ? b.build_and(outer, cond) : cond;
                    ValueList rv = lower_expr(e->rhs.get());
                    b.mask = outer;
                    brass::Value* r = rv.empty() ? b.build_iconst_i32(0) : rv[0];
                    return {(e->binary_op == BinaryOp::LogAnd) ? b.build_and(l, r) : b.build_or(l, r)};
                }
                int res_id = alloc_var("", {l});
                lower_branch(
                    cond,
                    [&] { var_values[res_id] = lower_expr(e->rhs.get()); },
                    nullptr);
                brass::Value* res = var_values[res_id][0];
                var_values.erase(res_id);
                return {res};
            }
            ValueList lv = lower_expr(e->lhs.get());
            ValueList rv = lower_expr(e->rhs.get());
            const Type& lt = e->lhs->resolved_type;
            const Type& rt = e->rhs->resolved_type;
            if (e->binary_op == BinaryOp::Mul && !lt.is_scalar() && !rt.is_scalar() && (lt.is_matrix() || rt.is_matrix())) {
                bool is_fp = (lt.scalar == ScalarKind::F32 || lt.scalar == ScalarKind::F64);
                auto mac = [&](brass::Value* a, brass::Value* x, brass::Value* acc) {
                    return is_fp ? b.build_fma(a, x, acc) : b.build_add(acc, b.build_mul(a, x));
                };
                ValueList out;
                if (lt.is_matrix() && rt.is_vector()) {
                    uint32_t cols = lt.dimension, rows = lt.elem_lanes;
                    if (is_gpu && lt.scalar == ScalarKind::F32) {
                        std::vector<brass::Value*> ops = {b.build_iconst_i32(cols), b.build_iconst_i32(rows)};
                        ops.insert(ops.end(), lv.begin(), lv.end());
                        ops.insert(ops.end(), rv.begin(), rv.end());
                        brass::Value* prod = b.build_call("spirv_matrix_times_vector", brass::Type::f32x4(), ops);
                        for (uint32_t r = 0; r < rows; ++r) out.push_back(b.builder().build_vextract_lane(prod, static_cast<uint8_t>(r)));
                        return out;
                    }
                    for (uint32_t r = 0; r < rows; ++r) {
                        brass::Value* acc = b.build_mul(lv[r], rv[0]);
                        for (uint32_t c = 1; c < cols; ++c) acc = mac(lv[c * rows + r], rv[c], acc);
                        out.push_back(acc);
                    }
                    return out;
                }
                if (lt.is_vector() && rt.is_matrix()) {
                    uint32_t cols = rt.dimension, rows = rt.elem_lanes;
                    if (is_gpu && rt.scalar == ScalarKind::F32) {
                        std::vector<brass::Value*> ops = {b.build_iconst_i32(cols), b.build_iconst_i32(rows)};
                        ops.insert(ops.end(), lv.begin(), lv.end());
                        ops.insert(ops.end(), rv.begin(), rv.end());
                        brass::Value* prod = b.build_call("spirv_vector_times_matrix", brass::Type::f32x4(), ops);
                        for (uint32_t c = 0; c < cols; ++c) out.push_back(b.builder().build_vextract_lane(prod, static_cast<uint8_t>(c)));
                        return out;
                    }
                    for (uint32_t c = 0; c < cols; ++c) {
                        brass::Value* acc = b.build_mul(lv[0], rv[c * rows]);
                        for (uint32_t r = 1; r < rows; ++r) acc = mac(lv[r], rv[c * rows + r], acc);
                        out.push_back(acc);
                    }
                    return out;
                }
                uint32_t ca = lt.dimension, ra = lt.elem_lanes, cb = rt.dimension;
                if (is_gpu && lt.scalar == ScalarKind::F32) {
                    for (uint32_t c = 0; c < cb; ++c) {
                        std::vector<brass::Value*> ops = {
                            b.build_iconst_i32(ca), b.build_iconst_i32(ra), b.build_iconst_i32(cb), b.build_iconst_i32(c)};
                        ops.insert(ops.end(), lv.begin(), lv.end());
                        ops.insert(ops.end(), rv.begin(), rv.end());
                        brass::Value* col = b.build_call("spirv_matrix_times_matrix", brass::Type::f32x4(), ops);
                        for (uint32_t r = 0; r < ra; ++r) out.push_back(b.builder().build_vextract_lane(col, static_cast<uint8_t>(r)));
                    }
                    return out;
                }
                for (uint32_t c = 0; c < cb; ++c) {
                    for (uint32_t r = 0; r < ra; ++r) {
                        brass::Value* acc = b.build_mul(lv[r], rv[c * ca]);
                        for (uint32_t k = 1; k < ca; ++k) acc = mac(lv[k * ra + r], rv[c * ca + k], acc);
                        out.push_back(acc);
                    }
                }
                return out;
            }
            if (lv.empty() || rv.empty()) {
                diags.error((lv.empty() ? e->lhs : e->rhs)->span,
                            "internal error: an operand of type '" + (lv.empty() ? lt : rt).to_string() +
                                "' lowered to no value");
                return make_zero_leaves(e->resolved_type);
            }
            if (lt.scalar == ScalarKind::DF32) return lower_df32_binary(e->binary_op, lv, rv);
            size_t n = std::max(lv.size(), rv.size());
            ValueList out;
            out.reserve(n);
            ScalarKind sk = lt.scalar;
            for (size_t i = 0; i < n; ++i) {
                brass::Value* l = lv[i < lv.size() ? i : 0];
                brass::Value* r = rv[i < rv.size() ? i : 0];
                out.push_back(lower_scalar_binary(e->binary_op, l, r, sk));
            }
            return out;
        }
        case Expr::Kind::Select: {
            ValueList cv = lower_expr(e->cond.get());
            brass::Value* cond0 = cv.empty() ? b.build_iconst_i32(0) : cv[0];
            if (const brass::Instruction* def = (cv.size() <= 1 && cond0->is_instruction()) ? cond0->defining_instruction() : nullptr;
                def && def->opcode() == brass::Opcode::iconst_i32) {
                return lower_expr(def->imm_i32() != 0 ? e->lhs.get() : e->rhs.get());
            }
            ValueList lv = lower_expr(e->lhs.get());
            ValueList rv = lower_expr(e->rhs.get());
            if (e->resolved_type.scalar == ScalarKind::DF32) return lower_df32_math("select", {cv, lv, rv});
            ValueList out;
            out.reserve(lv.size());
            for (size_t i = 0; i < lv.size() && i < rv.size(); ++i) {
                out.push_back(b.build_select(i < cv.size() ? cv[i] : cond0, lv[i], rv[i]));
            }
            return out;
        }
        case Expr::Kind::Cast: {
            ValueList sub = lower_expr(e->lhs.get());
            ScalarKind from_sk = e->lhs->resolved_type.scalar;
            ScalarKind to_sk = e->resolved_type.scalar;
            if (from_sk == ScalarKind::DF32 || to_sk == ScalarKind::DF32) {
                return lower_df32_cast_expr(sub, from_sk, to_sk);
            }
            ValueList out;
            out.reserve(sub.size());
            for (brass::Value* v : sub) {
                out.push_back(lower_scalar_cast(v, from_sk, to_sk));
            }
            return out;
        }
        case Expr::Kind::Field: {
            if (auto v = try_store_place_read(e)) return *v;
            if (auto v = try_block_read(e)) return *v;
            if (auto v = try_shared_read(e)) return *v;
            if (auto v = try_local_read(e)) return *v;
            ValueList recv = lower_expr(e->lhs.get());
            const Type& rt = e->lhs->resolved_type;
            if (rt.is_newtype()) return recv;
            if (rt.scalar == ScalarKind::DF32 && !rt.is_struct() && !rt.is_array()) {
                return lower_df32_field(recv, rt, e->name);
            }
            if (rt.is_scalar()) return recv;
            if (recv.empty()) {
                diags.error(e->span, "internal error: '." + e->name + "' of a '" + rt.to_string() +
                                     "' that lowered to no value");
                return make_zero_leaves(e->resolved_type);
            }
            if (rt.is_vector()) {
                ValueList out;
                out.reserve(e->name.size());
                for (char c : e->name) {
                    uint32_t idx = swizzle_index(c);
                    out.push_back(idx < recv.size() ? recv[idx] : recv[0]);
                }
                return out;
            }
            if (rt.is_struct()) {
                const StructDef* sdef = mod.types.find_struct(rt.struct_id);
                if (sdef) {
                    if (const StructField* sf = sdef->find_field(e->name)) {
                        ValueList out;
                        for (uint32_t i = 0; i < sf->flat_leaf_count; ++i) {
                            uint32_t idx = sf->flat_leaf_offset + i;
                            if (idx < recv.size()) out.push_back(recv[idx]);
                        }
                        return out;
                    }
                }
            }
            return recv;
        }
        case Expr::Kind::Index: {
            if (auto v = try_store_place_read(e)) return *v;
            if (auto v = try_block_read(e)) return *v;
            if (auto v = try_shared_read(e)) return *v;
            if (auto v = try_local_read(e)) return *v;
            const Type& rt = e->lhs->resolved_type;
            if (rt.is_stencil()) return lower_stencil_read(e->lhs.get(), rt, e->args);
            if (rt.is_store()) {
                ValueList base = lower_expr(e->lhs.get());
                ValueList x = e->args.size() >= 1 ? lower_expr(e->args[0].get()) : ValueList{b.build_iconst_i32(0)};
                ValueList y = e->args.size() >= 2 ? lower_expr(e->args[1].get()) : ValueList{b.build_iconst_i32(0)};
                ValueList z = e->args.size() >= 3 ? lower_expr(e->args[2].get()) : ValueList{b.build_iconst_i32(0)};
                brass::Value* lin = compute_linear_index(rt.dimension, x[0], y[0], z[0]);
                return load_element_from_buffer(rt.element_type(), store_access(base, rt.dimension, x[0], y[0], z[0]), lin);
            }
            // Vector or array indexing
            ValueList recv = lower_expr(e->lhs.get());
            if (rt.is_scalar() || recv.size() <= 1) return recv;
            ValueList idx_v = lower_expr(e->args[0].get());
            brass::Value* idx = idx_v.empty() ? b.build_iconst_i32(0) : idx_v[0];
            if (idx->type() == brass::Type::i64()) idx = b.build_trunc_i32(idx);
            Type elem_t = rt.element_type();
            uint32_t elem_leaves = mod.types.flat_leaf_count(elem_t);
            uint32_t count = rt.dimension;
            const brass::Instruction* def = idx && idx->is_instruction() ? idx->defining_instruction() : nullptr;
            if (def && def->opcode() == brass::Opcode::iconst_i32) {
                uint32_t c = static_cast<uint32_t>(
                    std::clamp<int32_t>(def->imm_i32(), 0, static_cast<int32_t>(count) - 1));
                uint32_t off = c * elem_leaves;
                if (off + elem_leaves <= recv.size()) {
                    return ValueList(recv.begin() + off, recv.begin() + off + elem_leaves);
                }
            }
            ValueList res(elem_leaves, recv[0]);
            for (uint32_t k = 0; k < elem_leaves; ++k) {
                brass::Value* acc = recv[k];
                for (uint32_t i = 1; i < count; ++i) {
                    // At least i, so an index past the end takes the last
                    // element, as bounded_index gives.
                    brass::Value* ge = b.build_sge(idx, b.build_iconst_i32(static_cast<int32_t>(i)));
                    acc = b.build_select(ge, recv[i * elem_leaves + k], acc);
                }
                res[k] = acc;
            }
            return res;
        }
        case Expr::Kind::StructLit: {
            const StructDef* sdef = mod.types.find_struct(e->resolved_type.struct_id);
            ValueList res = make_zero_leaves(e->resolved_type);
            if (!sdef) return res;
            for (const auto& fi : e->fields) {
                if (const StructField* sf = sdef->find_field(fi.name)) {
                    ValueList fv = lower_expr(fi.value.get());
                    for (uint32_t k = 0; k < sf->flat_leaf_count && k < fv.size(); ++k) {
                        res[sf->flat_leaf_offset + k] = fv[k];
                    }
                }
            }
            return res;
        }
        case Expr::Kind::MethodCall: {
            const Type& rt = e->lhs->resolved_type;
            const std::string& m = e->name;
            if (rt.is_grid()) {
                if (m == "x") return {gx};
                if (m == "y") return {gy};
                if (m == "z") return {gz};
                if (m == "width") return {gw};
                if (m == "height") return {gh};
                if (m == "depth") return {gd};
                if (m == "linear_index") {
                    brass::Value* lin = compute_linear_index(rt.dimension, gx, gy, gz);
                    linear_indices.insert(lin);
                    return {lin};
                }
                if (m == "total_cells") {
                    brass::Value* total = b.build_sext_i64(gw);
                    if (rt.dimension >= 2) total = b.build_mul(total, b.build_sext_i64(gh));
                    if (rt.dimension >= 3) total = b.build_mul(total, b.build_sext_i64(gd));
                    return {total};
                }
                if (m == "coord" || m == "pos") {
                    if (rt.dimension == 1) return {gx};
                    if (rt.dimension == 2) return {gx, gy};
                    return {gx, gy, gz};
                }
                if (m == "uv") {
                    auto uv_comp = [&](brass::Value* c, brass::Value* ext) {
                        brass::Value* ci = b.build_sitofp_f32_i32(c);
                        brass::Value* half = b.build_fconst_f32(0.5f);
                        brass::Value* cf = b.build_add(ci, half);
                        return b.build_sdiv(cf, b.build_sitofp_f32_i32(ext));
                    };
                    if (rt.dimension == 1) return {uv_comp(gx, gw)};
                    if (rt.dimension == 2) return {uv_comp(gx, gw), uv_comp(gy, gh)};
                    return {uv_comp(gx, gw), uv_comp(gy, gh), uv_comp(gz, gd)};
                }
                if (m == "uv_f64") {
                    auto uv_comp = [&](brass::Value* c, brass::Value* ext) {
                        brass::Value* ci = b.build_sitofp_f64_i32(c);
                        brass::Value* half = b.build_fconst_f64(0.5);
                        brass::Value* cf = b.build_add(ci, half);
                        return b.build_sdiv(cf, b.build_sitofp_f64_i32(ext));
                    };
                    if (rt.dimension == 1) return {uv_comp(gx, gw)};
                    if (rt.dimension == 2) return {uv_comp(gx, gw), uv_comp(gy, gh)};
                    return {uv_comp(gx, gw), uv_comp(gy, gh), uv_comp(gz, gd)};
                }
            }
            if (rt.is_stencil()) return lower_stencil_read(e->lhs.get(), rt, e->args);
            if (rt.is_image() || rt.is_sampler()) return lower_texture_call(e);
            if (rt.is_ray_query()) return lower_ray_query_method(e);
            if (rt.is_buffer() && e->name == "len") {
                // The runtime array's words over an element's.
                ValueList base = lower_expr(e->lhs.get());
                auto found = base.empty() ? block_param.end() : block_param.find(base[0]);
                if (found == block_param.end()) return {b.build_iconst_i32(0)};
                used_block_params.insert(found->second);
                brass::Value* n = block_len(found->second, rt.element_type());
                return {is_gpu ? n : b.build_trunc_i32(n)};
            }
            if (m.rfind("atomic_", 0) == 0 && is_block_path(e->lhs.get())) {
                BlockPlace bp;
                if (!block_place(e->lhs.get(), bp)) {
                    diags.error(e->span, "this atomic access to a buffer is not a path of fields, indices and swizzles");
                    return make_zero_leaves(e->resolved_type);
                }
                std::vector<ValueList> avs;
                avs.reserve(e->args.size());
                for (const auto& a : e->args) avs.push_back(lower_expr(a.get()));
                return block_atomic(e, bp, m, avs);
            }
            if (m.rfind("atomic_", 0) == 0 && is_shared_path(e->lhs.get())) {
                SharedPlace sp;
                if (!shared_place(e->lhs.get(), sp)) {
                    diags.error(e->span, "this atomic access to shared memory is not a path of fields, indices and swizzles");
                    return make_zero_leaves(e->resolved_type);
                }
                std::vector<ValueList> avs;
                avs.reserve(e->args.size());
                for (const auto& a : e->args) avs.push_back(lower_expr(a.get()));
                return shared_atomic(e, sp, m, avs);
            }
            if (rt.is_store()) {
                ValueList base = lower_expr(e->lhs.get());
                uint32_t dim = rt.dimension;
                Type elem_t = rt.element_type();
                if (m == "read") {
                    brass::Value* lin = compute_linear_index(dim, gx, gy, gz);
                    return load_element_from_buffer(elem_t, store_access(base, dim, gx, gy, gz), lin);
                }
                if (m == "write") {
                    ValueList val = lower_expr(e->args[0].get());
                    brass::Value* lin = compute_linear_index(dim, gx, gy, gz);
                    store_element_to_buffer(elem_t, store_access(base, dim, gx, gy, gz), lin, val);
                    return {};
                }
                if (m == "load") {
                    ValueList x = dim >= 1 ? lower_expr(e->args[0].get()) : ValueList{b.build_iconst_i32(0)};
                    ValueList y = dim >= 2 ? lower_expr(e->args[1].get()) : ValueList{b.build_iconst_i32(0)};
                    ValueList z = dim >= 3 ? lower_expr(e->args[2].get()) : ValueList{b.build_iconst_i32(0)};
                    brass::Value* lin = compute_linear_index(dim, x[0], y[0], z[0]);
                    return load_element_from_buffer(elem_t, store_access(base, dim, x[0], y[0], z[0]), lin);
                }
                if (m == "store") {
                    ValueList x = dim >= 1 ? lower_expr(e->args[0].get()) : ValueList{b.build_iconst_i32(0)};
                    ValueList y = dim >= 2 ? lower_expr(e->args[1].get()) : ValueList{b.build_iconst_i32(0)};
                    ValueList z = dim >= 3 ? lower_expr(e->args[2].get()) : ValueList{b.build_iconst_i32(0)};
                    ValueList val = lower_expr(e->args[dim].get());
                    brass::Value* lin = compute_linear_index(dim, x[0], y[0], z[0]);
                    store_element_to_buffer(elem_t, store_access(base, dim, x[0], y[0], z[0]), lin, val);
                    return {};
                }
                if (m.rfind("atomic_", 0) == 0) {
                    ValueList x = dim >= 1 ? lower_expr(e->args[0].get()) : ValueList{b.build_iconst_i32(0)};
                    ValueList y = dim >= 2 ? lower_expr(e->args[1].get()) : ValueList{b.build_iconst_i32(0)};
                    ValueList z = dim >= 3 ? lower_expr(e->args[2].get()) : ValueList{b.build_iconst_i32(0)};
                    ValueList val = lower_expr(e->args[dim].get());
                    ValueList val2 = (m == "atomic_cas" && e->args.size() > dim + 1)
                                         ? lower_expr(e->args[dim + 1].get())
                                         : ValueList{};
                    brass::Value* lin = compute_linear_index(dim, x[0], y[0], z[0]);
                    if (auto it = store_param.find(base[0]); it != store_param.end() && it->second < store_atomic_access.size()) {
                        store_atomic_access[it->second] = 1;
                    }
                    base = store_access(base, dim, x[0], y[0], z[0]);
                    if (is_gpu) {
                        uint32_t esz = elem_t.scalar_size_bytes();
                        brass::Value* lin64 = (lin->type() == brass::Type::i64()) ? lin : b.build_sext_i64(lin);
                        brass::Value* byte_off = b.build_mul(lin64, b.build_iconst_i64(esz));
                        brass::Value* addr = b.build_add(base[0], byte_off);
                        auto atomic = [&]() -> brass::Value* {
                            if (elem_t.is_64bit()) {
                                const bool u64 = elem_t.is_u64();
                                if (m == "atomic_add") return kb.atom_add_i64(addr, val[0]);
                                if (m == "atomic_min") return u64 ? kb.atom_min_u64(addr, val[0]) : kb.atom_min_i64(addr, val[0]);
                                if (m == "atomic_max") return u64 ? kb.atom_max_u64(addr, val[0]) : kb.atom_max_i64(addr, val[0]);
                                if (m == "atomic_or") return kb.atom_or_i64(addr, val[0]);
                                if (m == "atomic_and") return kb.atom_and_i64(addr, val[0]);
                                if (m == "atomic_xor") return kb.atom_xor_i64(addr, val[0]);
                                if (m == "atomic_cas") return kb.atom_cas_i64(addr, val[0], val2[0]);
                                return kb.atom_exch_i64(addr, val[0]);
                            }
                            if (m == "atomic_add") {
                                if (elem_t.is_f32()) return kb.atom_add_f32(addr, val[0]);
                                return elem_t.is_u32() ? kb.atom_add_u32(addr, val[0]) : kb.atom_add_i32(addr, val[0]);
                            }
                            if (elem_t.is_f32() && (m == "atomic_min" || m == "atomic_max")) {
                                brass::Value* init_bits = b.builder().build_load(brass::Type::i32(), addr);
                                return f32_cas_loop(m, val[0], init_bits, [&](brass::Value* expected, brass::Value* desired) {
                                    return kb.atom_cas_u32(addr, expected, desired);
                                });
                            }
                            if (m == "atomic_min") {
                                return elem_t.is_u32() ? kb.atom_min_u32(addr, val[0]) : kb.atom_min_i32(addr, val[0]);
                            }
                            if (m == "atomic_max") {
                                return elem_t.is_u32() ? kb.atom_max_u32(addr, val[0]) : kb.atom_max_i32(addr, val[0]);
                            }
                            if (m == "atomic_or") {
                                return elem_t.is_u32() ? kb.atom_or_u32(addr, val[0]) : kb.atom_or_i32(addr, val[0]);
                            }
                            if (m == "atomic_and") {
                                return elem_t.is_u32() ? kb.atom_and_u32(addr, val[0]) : kb.atom_and_i32(addr, val[0]);
                            }
                            if (m == "atomic_xor") {
                                return elem_t.is_u32() ? kb.atom_xor_u32(addr, val[0]) : kb.atom_xor_i32(addr, val[0]);
                            }
                            if (m == "atomic_cas") {
                                return elem_t.is_u32() ? kb.atom_cas_u32(addr, val[0], val2[0])
                                                       : kb.atom_cas_i32(addr, val[0], val2[0]);
                            }
                            if (elem_t.is_f32()) return kb.atom_exch_f32(addr, val[0]);
                            return elem_t.is_u32() ? kb.atom_exch_u32(addr, val[0]) : kb.atom_exch_i32(addr, val[0]);
                        };
                        if (base.size() < 2) return {atomic()};
                        brass::BasicBlock* atom_bb = b.side_block("bounded_atomic");
                        brass::BasicBlock* done_bb = b.side_block("bounded_atomic_done");
                        brass::Value* old = b.add_block_param(done_bb, to_mir_scalar_type(elem_t.scalar));
                        brass::Value* zero = elem_t.is_f32()     ? b.build_fconst_f32(0.0f)
                                             : elem_t.is_64bit() ? b.build_iconst_i64(0)
                                                                 : b.build_iconst_i32(0);
                        b.builder().build_br_if(b.build_ult(lin64, base[1]), atom_bb, {}, done_bb, {zero});
                        b.position_at_end(atom_bb);
                        b.build_br(done_bb, {atomic()});
                        b.position_at_end(done_bb);
                        return {old};
                    } else {
                        brass::Type mt = to_mir_scalar_type(elem_t.scalar);
                        brass::Value* idx64 = (lin->type() == brass::Type::i64()) ? lin : b.build_sext_i64(lin);
                        const Ops::Bound bound_v{idx64, base.size() > 1 ? base[1] : nullptr};
                        const Ops::Bound* bound = bound_v.count ? &bound_v : nullptr;
                        const bool is_u = elem_t.is_unsigned_int();
                        brass::Value* rmw_val = (m == "atomic_cas") ? val2[0] : val[0];
                        brass::Value* cmp_val = (m == "atomic_cas") ? val[0] : nullptr;
                        brass::Value* old_v = b.build_atomic_rmw(
                            Ops::parse_atomic_op(m), mt, is_u, base[0], idx64,
                            static_cast<uint8_t>(mt.size_in_bytes()), rmw_val, cmp_val, bound);
                        return {old_v};
                    }
                }
            }
            return make_zero_leaves(e->resolved_type);
        }
        case Expr::Kind::Call:
            return lower_call_expr(e);
        case Expr::Kind::Borrow:
            return lower_expr(e->lhs.get());
    }
    return {};
}
} // namespace brokernel::detail
