#include "lowering_internal.h"
#include <algorithm>
#include <cmath>

namespace brokernel::detail {

bool MirBodyLowerer::resolve_var_leaf_slice(const Expr* e, int& out_var_id, size_t& out_offset,
                                            size_t& out_count) const {
    if (!e) return false;
    if (e->kind == Expr::Kind::Borrow) {
        return resolve_var_leaf_slice(e->lhs.get(), out_var_id, out_offset, out_count);
    }
    if (e->kind == Expr::Kind::Ident) {
        int id = lookup_var_id(e->name);
        if (id < 0 || !var_values.count(id)) return false;
        out_var_id = id;
        out_offset = 0;
        out_count = var_values.at(id).size();
        return true;
    }
    if (e->kind == Expr::Kind::Field && e->lhs) {
        int id = -1;
        size_t base_off = 0, base_cnt = 0;
        if (!resolve_var_leaf_slice(e->lhs.get(), id, base_off, base_cnt)) return false;
        const Type& lt = e->lhs->resolved_type;
        if (lt.is_struct()) {
            const StructDef* sd = mod.types.find_struct(lt.struct_id);
            if (!sd) return false;
            size_t off = 0;
            for (const auto& f : sd->fields) {
                size_t cnt = mod.types.flat_leaf_count(f.type);
                if (f.name == e->name) {
                    out_var_id = id;
                    out_offset = base_off + off;
                    out_count = cnt;
                    return out_offset + out_count <= base_off + base_cnt;
                }
                off += cnt;
            }
            return false;
        }
        if (lt.is_vector() && e->name.size() == 1) {
            uint32_t idx = swizzle_index(e->name[0]);
            if (idx < lt.dimension) {
                out_var_id = id;
                out_offset = base_off + idx;
                out_count = 1;
                return out_offset + 1 <= base_off + base_cnt;
            }
        }
        return false;
    }
    if (e->kind == Expr::Kind::Index && e->lhs && e->args.size() == 1 && e->args[0]->kind == Expr::Kind::IntLit) {
        int id = -1;
        size_t base_off = 0, base_cnt = 0;
        if (!resolve_var_leaf_slice(e->lhs.get(), id, base_off, base_cnt)) return false;
        const Type& lt = e->lhs->resolved_type;
        const int64_t idx = e->args[0]->int_val;
        if (lt.is_array() && idx >= 0 && static_cast<uint32_t>(idx) < lt.dimension) {
            size_t elem_cnt = mod.types.flat_leaf_count(lt.element_type());
            out_var_id = id;
            out_offset = base_off + static_cast<size_t>(idx) * elem_cnt;
            out_count = elem_cnt;
            return out_offset + out_count <= base_off + base_cnt;
        }
        if (lt.is_vector() && idx >= 0 && static_cast<uint32_t>(idx) < lt.dimension) {
            out_var_id = id;
            out_offset = base_off + static_cast<size_t>(idx);
            out_count = 1;
            return out_offset + 1 <= base_off + base_cnt;
        }
    }
    return false;
}

const MirBodyLowerer::CalleeScanCache& MirBodyLowerer::scan_callee(const CheckedFunction& callee) {
    auto it = callee_scan_cache.find(&callee);
    if (it != callee_scan_cache.end()) return it->second;
    CalleeScanCache c;
    for (const auto& st : callee.body) collect_assigned_names(st.get(), c.assigned);
    if (!b.vector_mode()) {
        auto saved = std::move(dyn_indexed_vars);
        dyn_indexed_vars.clear();
        collect_dyn_indexed_vars(callee.body);
        c.dyn_vars = std::move(dyn_indexed_vars);
        dyn_indexed_vars = std::move(saved);
    }
    auto [ins, _] = callee_scan_cache.emplace(&callee, std::move(c));
    return ins->second;
}

ValueList MirBodyLowerer::lower_inlined_call(
    const CheckedFunction& callee,
    const std::vector<ValueList>& arg_vals,
    const std::vector<std::optional<BlockPlace>>& arg_places,
    const std::vector<std::optional<LocalPlace>>& arg_local_places,
    const std::vector<std::optional<RefBinding>>& arg_refs) {
    int saved_has_ret = has_returned_var_id;
    int saved_ret_val = ret_val_var_id;
    Type saved_ret_type = active_return_type;
    std::string saved_fn_name = active_fn_name;
    auto saved_dyn_vars = std::move(dyn_indexed_vars);
    auto saved_scope_bindings = std::move(scope_bindings);
    auto saved_scope_marks = std::move(scope_marks);
    auto saved_loops = std::move(loop_stack);
    // Isolate callee locals from caller locals so lower_branch/lower_loop only
    // snapshot the callee's own variables, not every enclosing caller's.
    auto saved_vars = std::move(var_values);
    var_values.clear();
    scope_bindings.clear();
    scope_marks.clear();
    loop_stack.clear();
    const CalleeScanCache& cscan = scan_callee(callee);
    dyn_indexed_vars = cscan.dyn_vars;
    const std::set<std::string>& callee_assigned = cscan.assigned;
    push_scope();
    brass::Builder& bld = kb.builder();
    const brass::DebugLoc saved_loc = bld.current_loc();
    uint32_t prof_slot = 0, prof_parent = 0;
    brass::Value* prof_start = nullptr;
    if (brass::Module* m = bld.current_module()) {
        brass::DebugContext& dc = m->debug_context();
        const uint32_t file = dc.get_or_add_file(callee.module_name.empty() ? std::string("kernel.bk") : callee.module_name + ".bk");
        std::string shown = callee.source_name.empty() ? callee.name : callee.source_name;
        if (!callee.module_name.empty() && callee.name.rfind(callee.module_name + "__", 0) == 0)
            shown = callee.module_name + "::" + shown;
        const uint32_t scope = dc.record_inlined_scope(shown, saved_loc, saved_loc.inlined_at_id);
        bld.set_current_loc(brass::DebugLoc(file, 1, 0, scope));
        if (profiling) {
            prof_slot = profile_slot(shown);
            prof_parent = profile_active;
            profile_active = prof_slot;
            prof_start = profile_clock();
        }
    }
    active_return_type = callee.return_type;
    active_fn_name = callee.name;
    has_returned_var_id = alloc_var("__callee_has_ret", {b.build_iconst_i32(0)});
    if (!callee.return_type.is_void()) {
        ret_val_var_id = alloc_var("__callee_ret_val", make_zero_leaves(callee.return_type));
    } else {
        ret_val_var_id = -1;
    }
    struct Writeback {
        int param_id = -1;
        RefBinding ref;
    };
    std::vector<Writeback> writebacks;
    for (size_t i = 0; i < callee.params.size() && i < arg_vals.size(); ++i) {
        const auto& cp = callee.params[i];
        if (i < arg_places.size() && arg_places[i].has_value()) {
            int id = alloc_var(cp.name, {});
            block_places[id] = *arg_places[i];
        } else if (i < arg_local_places.size() && arg_local_places[i].has_value()) {
            int id = alloc_var(cp.name, {});
            local_places[id] = *arg_local_places[i];
        } else if ((cp.type.is_array() || cp.type.is_struct()) && dyn_indexed_vars.count(cp.name) && !cp.is_mut_ref) {
            alloc_local_place_var(cp.name, cp.type, arg_vals[i], !callee_assigned.count(cp.name));
        } else if ((cp.type.is_array() || cp.type.is_struct()) && dyn_indexed_vars.count(cp.name) && cp.is_mut_ref) {
            int id = alloc_local_place_var(cp.name, cp.type, arg_vals[i], false);
            if (i < arg_refs.size() && arg_refs[i].has_value() && arg_refs[i]->is_mut) {
                writebacks.push_back({id, *arg_refs[i]});
            }
        } else {
            int id = alloc_var(cp.name, arg_vals[i]);
            if (cp.is_mut_ref && i < arg_refs.size() && arg_refs[i].has_value() && arg_refs[i]->is_mut) {
                writebacks.push_back({id, *arg_refs[i]});
            }
        }
    }
    lower_stmt_list(callee.body);
    if (prof_start) {
        profile_add(prof_slot, prof_parent, prof_start);
        profile_active = prof_parent;
    }
    // Capture &mut ref updates before tearing down callee's var_values/local_places,
    // then restore caller's var_values and commit writebacks into it.
    std::vector<std::pair<RefBinding, ValueList>> pending_writebacks;
    pending_writebacks.reserve(writebacks.size());
    for (const Writeback& wb : writebacks) {
        if (wb.ref.caller_var_id < 0) continue;
        ValueList updated;
        if (auto lpit = local_places.find(wb.param_id); lpit != local_places.end()) {
            updated = local_load(nullptr, lpit->second);
        } else if (auto pit = var_values.find(wb.param_id); pit != var_values.end()) {
            updated = pit->second;
        }
        pending_writebacks.emplace_back(wb.ref, std::move(updated));
    }
    ValueList result;
    if (ret_val_var_id >= 0) {
        result = std::move(var_values[ret_val_var_id]);
    }
    pop_scope();
    var_values = std::move(saved_vars);
    for (const auto& [ref, updated] : pending_writebacks) {
        auto cit = var_values.find(ref.caller_var_id);
        if (cit == var_values.end()) continue;
        for (size_t k = 0; k < ref.leaf_count && k < updated.size() && (ref.leaf_offset + k) < cit->second.size(); ++k) {
            cit->second[ref.leaf_offset + k] = updated[k];
        }
    }
    scope_bindings = std::move(saved_scope_bindings);
    scope_marks = std::move(saved_scope_marks);
    loop_stack = std::move(saved_loops);
    dyn_indexed_vars = std::move(saved_dyn_vars);
    has_returned_var_id = saved_has_ret;
    ret_val_var_id = saved_ret_val;
    active_return_type = saved_ret_type;
    active_fn_name = std::move(saved_fn_name);
    bld.set_current_loc(saved_loc);
    return result;
}

ValueList MirBodyLowerer::lower_call_expr(const Expr* e) {
    const std::string& n = e->name;
    // 1. User / stdlib function call (inlined)
    if (const CheckedFunction* callee = mod.find_function(n)) {
        const std::set<std::string>& callee_assigned = scan_callee(*callee).assigned;
        std::vector<ValueList> arg_vals;
        std::vector<std::optional<BlockPlace>> arg_places;
        std::vector<std::optional<LocalPlace>> arg_local_places;
        std::vector<std::optional<RefBinding>> arg_refs;
        arg_vals.reserve(e->args.size());
        arg_places.reserve(e->args.size());
        arg_local_places.reserve(e->args.size());
        arg_refs.reserve(e->args.size());
        for (size_t i = 0; i < e->args.size(); ++i) {
            const Expr* raw_a = e->args[i].get();
            const Expr* a = (raw_a && raw_a->kind == Expr::Kind::Borrow) ? raw_a->lhs.get() : raw_a;
            const bool is_ref_param = (i < callee->params.size() && callee->params[i].is_ref);
            const bool is_mut_ref_param = (i < callee->params.size() && callee->params[i].is_mut_ref);
            BlockPlace bp;
            LocalPlace lp;
            if (i < callee->params.size() &&
                (callee->params[i].type.is_struct() || callee->params[i].type.is_array()) &&
                !is_mut_ref_param &&
                is_block_path(a) && block_place(a, bp)) {
                arg_vals.emplace_back();
                arg_places.emplace_back(std::move(bp));
                arg_local_places.emplace_back(std::nullopt);
                arg_refs.emplace_back(std::nullopt);
            } else if (i < callee->params.size() &&
                       (is_ref_param ||
                        ((callee->params[i].type.is_struct() || callee->params[i].type.is_array()) &&
                         !callee_assigned.count(callee->params[i].name))) &&
                       is_local_path(a, is_mut_ref_param) && local_place(a, lp)) {
                arg_vals.emplace_back();
                arg_places.emplace_back(std::nullopt);
                arg_local_places.emplace_back(std::move(lp));
                arg_refs.emplace_back(std::nullopt);
            } else if (is_mut_ref_param) {
                RefBinding rb;
                rb.is_mut = true;
                if (resolve_var_leaf_slice(a, rb.caller_var_id, rb.leaf_offset, rb.leaf_count)) {
                    arg_vals.push_back(lower_expr(a));
                    arg_places.emplace_back(std::nullopt);
                    arg_local_places.emplace_back(std::nullopt);
                    arg_refs.emplace_back(rb);
                } else {
                    arg_vals.push_back(lower_expr(a));
                    arg_places.emplace_back(std::nullopt);
                    arg_local_places.emplace_back(std::nullopt);
                    arg_refs.emplace_back(std::nullopt);
                }
            } else {
                arg_vals.push_back(lower_expr(a));
                arg_places.emplace_back(std::nullopt);
                arg_local_places.emplace_back(std::nullopt);
                arg_refs.emplace_back(std::nullopt);
            }
        }
        return lower_inlined_call(*callee, arg_vals, arg_places, arg_local_places, arg_refs);
    }
    if (auto df = try_lower_df32_call(e)) return *df;
    // 2. Internal splat helper inserted by Sema
    if (n == "__splat") {
        ValueList sv = lower_expr(e->args[0].get());
        return ValueList(mod.types.flat_leaf_count(e->resolved_type), sv[0]);
    }
    if (n == "__probe") {
        ValueList vals = lower_expr(e->args[1].get());
        emit_probe(static_cast<uint32_t>(e->args[0]->int_val), e->resolved_type, vals);
        return vals;
    }
    if (n == "__check") return lower_check_expr(e);
    if (n == "__probe_if") return lower_probe_if_expr(e);
    if (n == "telemetry") {
        ValueList slot = lower_expr(e->args[0].get()), val = lower_expr(e->args[1].get());
        lower_telemetry(slot[0], e->args[0]->resolved_type.scalar, val[0], e->args[1]->resolved_type.scalar);
        return {};
    }
    if (n == "ray_query") {
        return {kb.rq_alloc()};
    }
    // 3. Newtype constructors Meters(x) and Scalar casts f32(x), ...
    if (e->resolved_type.is_newtype() && e->args.size() == 1) {
        return lower_expr(e->args[0].get());
    }
    if (n == "f32" || n == "f64" || n == "i32" || n == "u32" || n == "i64" || n == "u64" || n == "bool") {
        ValueList sv = lower_expr(e->args[0].get());
        ScalarKind from_sk = e->args[0]->resolved_type.scalar;
        ScalarKind to_sk = e->resolved_type.scalar;
        ValueList out;
        for (brass::Value* v : sv) out.push_back(lower_scalar_cast(v, from_sk, to_sk));
        return out;
    }
    if (n == "bitcast") {
        ValueList sv = lower_expr(e->args[0].get());
        ScalarKind from_sk = e->args[0]->resolved_type.scalar;
        ScalarKind to_sk = e->resolved_type.scalar;
        ValueList out;
        for (brass::Value* v : sv) {
            if (from_sk == ScalarKind::F32 && (to_sk == ScalarKind::I32 || to_sk == ScalarKind::U32)) out.push_back(b.build_bitcast_i32_f32(v));
            else if ((from_sk == ScalarKind::I32 || from_sk == ScalarKind::U32) && to_sk == ScalarKind::F32) out.push_back(b.build_bitcast_f32_i32(v));
            else if (from_sk == ScalarKind::F64 && (to_sk == ScalarKind::I64 || to_sk == ScalarKind::U64)) out.push_back(b.build_bitcast_i64_f64(v));
            else if ((from_sk == ScalarKind::I64 || from_sk == ScalarKind::U64) && to_sk == ScalarKind::F64) out.push_back(b.build_bitcast_f64_i64(v));
            else out.push_back(v);
        }
        return out;
    }
    // 4. Vector / Matrix / Array / Struct constructors
    if (n == "vec2" || n == "vec3" || n == "vec4" || n == "vec2f" || n == "vec3f" || n == "vec4f" ||
        n == "vec2d" || n == "vec3d" || n == "vec4d" || n == "vec2i" || n == "vec3i" || n == "vec4i" ||
        n == "vec2u" || n == "vec3u" || n == "vec4u" || n == "mat2" || n == "mat3" || n == "mat4" ||
        n == "mat2f" || n == "mat3f" || n == "mat4f" || n == "mat2d" || n == "mat3d" || n == "mat4d" ||
        n == "vec" || n == "mat" || n == "array" || e->resolved_type.is_struct()) {
        if (e->resolved_type.is_matrix() && e->args.size() == 1 && e->args[0]->resolved_type.is_matrix()) {
            const Type& st = e->args[0]->resolved_type;
            const Type& dt = e->resolved_type;
            ValueList sv = lower_expr(e->args[0].get());
            uint32_t sc = st.dimension, sr = st.elem_lanes, dc = dt.dimension, dr = dt.elem_lanes;
            ValueList out;
            out.reserve(dc * dr);
            for (uint32_t c = 0; c < dc; ++c) {
                for (uint32_t r = 0; r < dr; ++r) {
                    out.push_back((c < sc && r < sr)
                                      ? lower_scalar_cast(sv[c * sr + r], st.scalar, dt.scalar)
                                      : lower_scalar_cast(b.build_iconst_i32(c == r ? 1 : 0), ScalarKind::I32, dt.scalar));
                }
            }
            return out;
        }
        uint32_t target_leaves = mod.types.flat_leaf_count(e->resolved_type);
        std::vector<ScalarKind> target_sks = mod.types.flatten_scalars(e->resolved_type);
        ValueList flat;
        for (const auto& a : e->args) {
            ValueList av = lower_expr(a.get());
            std::vector<ScalarKind> arg_sks = mod.types.flatten_scalars(a->resolved_type);
            for (size_t i = 0; i < av.size(); ++i) {
                brass::Value* v = av[i];
                if (!e->resolved_type.is_struct() && !arg_sks.empty() && !target_sks.empty()) {
                    ScalarKind from_sk = arg_sks[std::min(i, arg_sks.size() - 1)];
                    ScalarKind to_sk = target_sks[std::min(flat.size(), target_sks.size() - 1)];
                    if (from_sk != to_sk) v = lower_scalar_cast(v, from_sk, to_sk);
                }
                flat.push_back(v);
            }
        }
        if (flat.empty()) return make_zero_leaves(e->resolved_type);
        if (flat.size() == 1 && target_leaves > 1) return ValueList(target_leaves, flat[0]);
        while (flat.size() < target_leaves) flat.push_back(flat.back());
        flat.resize(target_leaves);
        return flat;
    }
    // 5. Grid / Thread / Stage built-in queries
    if (n == "grid_x") return {gx};
    if (n == "grid_y") return {gy};
    if (n == "grid_z") return {gz};
    if (n == "grid_width") return {gw};
    if (n == "grid_height") return {gh};
    if (n == "grid_depth") return {gd};
    if (n == "grid_linear_index") {
        return {compute_linear_index(std::max(1u, root_fn.grid_dim), gx, gy, gz)};
    }
    if (n == "grid_total_cells") {
        uint32_t d = std::max(1u, root_fn.grid_dim);
        brass::Value* total = b.build_sext_i64(gw);
        if (d >= 2) total = b.build_mul(total, b.build_sext_i64(gh));
        if (d >= 3) total = b.build_mul(total, b.build_sext_i64(gd));
        return {total};
    }
    if (n == "grid_coord" || n == "grid_pos") {
        if (e->resolved_type.is_scalar()) return {gx};
        if (e->resolved_type.dimension == 2) return {gx, gy};
        return {gx, gy, gz};
    }
    if (n == "grid_uv") {
        auto uv_comp = [&](brass::Value* c, brass::Value* ext) {
            brass::Value* ci = b.build_sitofp_f32_i32(c);
            brass::Value* half = b.build_fconst_f32(0.5f);
            brass::Value* cf = b.build_add(ci, half);
            return b.build_sdiv(cf, b.build_sitofp_f32_i32(ext));
        };
        if (e->resolved_type.is_scalar()) return {uv_comp(gx, gw)};
        if (e->resolved_type.dimension == 2) return {uv_comp(gx, gw), uv_comp(gy, gh)};
        return {uv_comp(gx, gw), uv_comp(gy, gh), uv_comp(gz, gd)};
    }
    if (n == "grid_uv_f64") {
        auto uv_comp = [&](brass::Value* c, brass::Value* ext) {
            brass::Value* ci = b.build_sitofp_f64_i32(c);
            brass::Value* half = b.build_fconst_f64(0.5);
            brass::Value* cf = b.build_add(ci, half);
            return b.build_sdiv(cf, b.build_sitofp_f64_i32(ext));
        };
        if (e->resolved_type.is_scalar()) return {uv_comp(gx, gw)};
        if (e->resolved_type.dimension == 2) return {uv_comp(gx, gw), uv_comp(gy, gh)};
        return {uv_comp(gx, gw), uv_comp(gy, gh), uv_comp(gz, gd)};
    }
    auto get_lid_x = [&] { return is_gpu ? kb.tid_x() : (lid_x ? lid_x : b.build_iconst_i32(0)); };
    auto get_lid_y = [&] { return is_gpu ? kb.tid_y() : (lid_y ? lid_y : b.build_iconst_i32(0)); };
    auto get_lid_z = [&] { return is_gpu ? kb.tid_z() : (lid_z ? lid_z : b.build_iconst_i32(0)); };
    auto get_wgid_x = [&] { return is_gpu ? kb.ctaid_x() : (wgid_x ? wgid_x : b.build_iconst_i32(0)); };
    auto get_wgid_y = [&] { return is_gpu ? kb.ctaid_y() : (wgid_y ? wgid_y : b.build_iconst_i32(0)); };
    auto get_wgid_z = [&] { return is_gpu ? kb.ctaid_z() : (wgid_z ? wgid_z : b.build_iconst_i32(0)); };
    auto get_nwg_x = [&] { return is_gpu ? kb.nctaid_x() : (nwg_x ? nwg_x : b.build_iconst_i32(1)); };
    auto get_nwg_y = [&] { return is_gpu ? kb.nctaid_y() : (nwg_y ? nwg_y : b.build_iconst_i32(1)); };
    auto get_nwg_z = [&] { return is_gpu ? kb.nctaid_z() : (nwg_z ? nwg_z : b.build_iconst_i32(1)); };
    auto get_lsz_x = [&] { return is_gpu ? kb.ntid_x() : (lsz_x ? lsz_x : b.build_iconst_i32(1)); };
    auto get_lsz_y = [&] { return is_gpu ? kb.ntid_y() : (lsz_y ? lsz_y : b.build_iconst_i32(1)); };
    auto get_lsz_z = [&] { return is_gpu ? kb.ntid_z() : (lsz_z ? lsz_z : b.build_iconst_i32(1)); };
    auto get_gid_x = [&] { return gx ? gx : (is_gpu ? kb.global_tid_x() : b.build_iconst_i32(0)); };
    auto get_gid_y = [&] {
        if (is_gpu && root_fn.grid_dim < 2) {
            brass::Value* cy = kb.ctaid_y();
            brass::Value* ny = kb.ntid_y();
            brass::Value* base_y = b.build_mul(cy, ny);
            brass::Value* ty = kb.tid_y();
            return b.build_add(base_y, ty);
        }
        return gy ? gy : b.build_iconst_i32(0);
    };
    auto get_gid_z = [&] {
        if (is_gpu && root_fn.grid_dim < 3) {
            brass::Value* cz = kb.ctaid_z();
            brass::Value* nz = kb.ntid_z();
            brass::Value* base_z = b.build_mul(cz, nz);
            brass::Value* tz = kb.tid_z();
            return b.build_add(base_z, tz);
        }
        return gz ? gz : b.build_iconst_i32(0);
    };
    if (n == "thread_id_x" || n == "local_id_x") return {get_lid_x()};
    if (n == "thread_id_y" || n == "local_id_y") return {get_lid_y()};
    if (n == "thread_id_z" || n == "local_id_z") return {get_lid_z()};
    if (n == "local_id" || n == "thread_id") return {get_lid_x(), get_lid_y(), get_lid_z()};
    if (n == "group_id_x" || n == "workgroup_id_x") return {get_wgid_x()};
    if (n == "group_id_y" || n == "workgroup_id_y") return {get_wgid_y()};
    if (n == "group_id_z" || n == "workgroup_id_z") return {get_wgid_z()};
    if (n == "workgroup_id" || n == "group_id") return {get_wgid_x(), get_wgid_y(), get_wgid_z()};
    if (n == "num_workgroups_x") return {get_nwg_x()};
    if (n == "num_workgroups_y") return {get_nwg_y()};
    if (n == "num_workgroups_z") return {get_nwg_z()};
    if (n == "num_workgroups") return {get_nwg_x(), get_nwg_y(), get_nwg_z()};
    if (n == "global_id_x") return {get_gid_x()};
    if (n == "global_id_y") return {get_gid_y()};
    if (n == "global_id_z") return {get_gid_z()};
    if (n == "global_id") return {get_gid_x(), get_gid_y(), get_gid_z()};
    if (n == "workgroup_size_x") return {get_lsz_x()};
    if (n == "workgroup_size_y") return {get_lsz_y()};
    if (n == "workgroup_size_z") return {get_lsz_z()};
    if (n == "workgroup_size") return {get_lsz_x(), get_lsz_y(), get_lsz_z()};
    if (n == "local_invocation_index" || n == "local_index") {
        brass::Value* sx = get_lsz_x();
        brass::Value* sy = get_lsz_y();
        brass::Value* lx = get_lid_x();
        brass::Value* ly_sx = b.build_mul(get_lid_y(), sx);
        brass::Value* xy = b.build_add(lx, ly_sx);
        brass::Value* lz = get_lid_z();
        brass::Value* sxsy = b.build_mul(sx, sy);
        return {b.build_add(xy, b.build_mul(lz, sxsy))};
    }
    if (n == "subgroup_size") return {is_gpu ? b.build_call("spirv_subgroup_size", brass::Type::i32()) : b.build_iconst_i32(1)};
    if (n == "subgroup_invocation_id") return {is_gpu ? b.build_call("spirv_subgroup_local_id", brass::Type::i32()) : b.build_iconst_i32(0)};
    if (n == "workgroup_barrier" || n == "storage_barrier" || n == "barrier") {
        if (is_gpu) {
            kb.sync();
        } else if (cpu_barrier_fn && cpu_barrier_ctx) {
            b.builder().build_call_indirect(cpu_barrier_fn, brass::Type::void_type(), {cpu_barrier_ctx});
        }
        return {};
    }
    // Vertex & Fragment intrinsics
    if (n == "vertex_index") return {is_gpu ? b.build_call("spirv_vertex_index", brass::Type::i32()) : gx};
    if (n == "instance_index") return {is_gpu ? b.build_call("spirv_instance_index", brass::Type::i32()) : gy};
    if (n == "set_vertex_position") {
        ValueList v = lower_expr(e->args[0].get());
        if (is_gpu && v.size() >= 4) {
            b.build_call("spirv_set_vertex_position", brass::Type::void_type(), {v[0], v[1], v[2], v[3]});
        }
        return {};
    }
    if (n == "set_vertex_output" || n == "set_frag_output") {
        ValueList loc = lower_expr(e->args[0].get());
        ValueList v = lower_expr(e->args[1].get());
        const brass::Instruction* def = loc[0]->is_instruction() ? loc[0]->defining_instruction() : nullptr;
        if (!def || def->opcode() != brass::Opcode::iconst_i32) {
            diags.error(e->args[0]->span, "a stage output's location must be a constant");
            return {};
        }
        if (is_gpu) kb.stage_output(static_cast<uint32_t>(def->imm_i32()), v);
        return {};
    }
    if (n == "set_frag_color") {
        ValueList v = lower_expr(e->args[0].get());
        if (is_gpu) kb.stage_output(0, v);
        return {};
    }
    if (n == "set_frag_depth") {
        ValueList v = lower_expr(e->args[0].get());
        if (is_gpu) kb.set_frag_depth(v[0]);
        return {};
    }
    if (n == "set_frag_depth_less") {
        ValueList v = lower_expr(e->args[0].get());
        if (is_gpu) kb.set_frag_depth_less(v[0]);
        return {};
    }
    if (n == "frag_coord") {
        if (is_gpu) {
            return {b.build_call("spirv_frag_coord_x", brass::Type::f32()), b.build_call("spirv_frag_coord_y", brass::Type::f32()),
                    b.build_call("spirv_frag_coord_z", brass::Type::f32()), b.build_call("spirv_frag_coord_w", brass::Type::f32())};
        }
        return {b.build_sitofp_f32_i32(gx), b.build_sitofp_f32_i32(gy), b.build_fconst_f32(0.0f), b.build_fconst_f32(1.0f)};
    }
    if (n == "front_facing") return {is_gpu ? b.build_call("spirv_front_facing", brass::Type::i32()) : b.build_iconst_i32(1)};
    if (n == "discard_fragment") {
        if (is_gpu) b.build_call("spirv_demote_to_helper", brass::Type::void_type());
        return {};
    }
    // 6. Vector & matrix operations: transpose, dot, length, distance, cross, normalize, reflect
    if (n == "transpose") {
        const Type& mt = e->args[0]->resolved_type;
        ValueList mv = lower_expr(e->args[0].get());
        uint32_t cols = mt.dimension, rows = mt.elem_lanes;
        ValueList out;
        out.reserve(cols * rows);
        for (uint32_t r = 0; r < rows; ++r) {
            for (uint32_t c = 0; c < cols; ++c) out.push_back(mv[c * rows + r]);
        }
        return out;
    }
    if (n == "dot") {
        ValueList a = lower_expr(e->args[0].get()), c = lower_expr(e->args[1].get());
        brass::Value* sum = b.build_mul(a[0], c[0]);
        for (size_t i = 1; i < a.size() && i < c.size(); ++i) sum = b.build_add(sum, b.build_mul(a[i], c[i]));
        return {sum};
    }
    if (n == "length") {
        ValueList a = lower_expr(e->args[0].get());
        if (a.size() == 1) return {lower_scalar_math_1("abs", a[0], e->resolved_type.scalar)};
        brass::Value* sum = b.build_mul(a[0], a[0]);
        for (size_t i = 1; i < a.size(); ++i) sum = b.build_add(sum, b.build_mul(a[i], a[i]));
        return {b.build_sqrt(sum)};
    }
    if (n == "distance") {
        ValueList a = lower_expr(e->args[0].get()), c = lower_expr(e->args[1].get());
        brass::Value* d0 = b.build_sub(a[0], c[0]);
        if (a.size() == 1) return {lower_scalar_math_1("abs", d0, e->resolved_type.scalar)};
        brass::Value* sum = b.build_mul(d0, d0);
        for (size_t i = 1; i < a.size() && i < c.size(); ++i) {
            brass::Value* di = b.build_sub(a[i], c[i]);
            sum = b.build_add(sum, b.build_mul(di, di));
        }
        return {b.build_sqrt(sum)};
    }
    if (n == "normalize") {
        ValueList a = lower_expr(e->args[0].get());
        brass::Value* sum = b.build_mul(a[0], a[0]);
        for (size_t i = 1; i < a.size(); ++i) sum = b.build_add(sum, b.build_mul(a[i], a[i]));
        ValueList out;
        out.reserve(a.size());
        if (is_gpu && e->resolved_type.scalar == ScalarKind::F32) {
            brass::Value* inv = b.build_call("rsqrtf", brass::Type::f32(), {sum});
            for (brass::Value* v : a) out.push_back(b.build_mul(v, inv));
            return out;
        }
        brass::Value* len = b.build_sqrt(sum);
        for (brass::Value* v : a) out.push_back(b.build_sdiv(v, len));
        return out;
    }
    if (n == "cross") {
        ValueList a = lower_expr(e->args[0].get()), c = lower_expr(e->args[1].get());
        brass::Value* p0 = b.build_mul(a[1], c[2]);
        brass::Value* q0 = b.build_mul(a[2], c[1]);
        brass::Value* r0 = b.build_sub(p0, q0);
        brass::Value* p1 = b.build_mul(a[2], c[0]);
        brass::Value* q1 = b.build_mul(a[0], c[2]);
        brass::Value* r1 = b.build_sub(p1, q1);
        brass::Value* p2 = b.build_mul(a[0], c[1]);
        brass::Value* q2 = b.build_mul(a[1], c[0]);
        brass::Value* r2 = b.build_sub(p2, q2);
        return {r0, r1, r2};
    }
    if (n == "reflect") {
        ValueList iv = lower_expr(e->args[0].get()), nv = lower_expr(e->args[1].get());
        brass::Value* dt = b.build_mul(iv[0], nv[0]);
        for (size_t i = 1; i < iv.size(); ++i) dt = b.build_add(dt, b.build_mul(iv[i], nv[i]));
        brass::Value* two_dt = b.build_add(dt, dt);
        ValueList out;
        for (size_t i = 0; i < iv.size(); ++i) out.push_back(b.build_sub(iv[i], b.build_mul(two_dt, nv[i])));
        return out;
    }
    if (n == "faceforward") {
        ValueList nv = lower_expr(e->args[0].get());
        ValueList iv = lower_expr(e->args[1].get());
        ValueList rv = lower_expr(e->args[2].get());
        bool d = e->resolved_type.scalar == ScalarKind::F64;
        brass::Value* zero = d ? b.build_fconst_f64(0.0) : b.build_fconst_f32(0.0f);
        brass::Value* minus = d ? b.build_fconst_f64(-1.0) : b.build_fconst_f32(-1.0f);
        brass::Value* dt = b.build_mul(rv[0], iv[0]);
        for (size_t i = 1; i < rv.size(); ++i) dt = b.build_add(dt, b.build_mul(rv[i], iv[i]));
        brass::Value* front = b.build_slt(dt, zero);
        ValueList out;
        for (brass::Value* v : nv) out.push_back(b.build_select(front, v, b.build_mul(v, minus)));
        return out;
    }
    if (n == "refract") {
        ValueList iv = lower_expr(e->args[0].get());
        ValueList nv = lower_expr(e->args[1].get());
        brass::Value* eta = lower_expr(e->args[2].get())[0];
        bool d = e->resolved_type.scalar == ScalarKind::F64;
        brass::Value* zero = d ? b.build_fconst_f64(0.0) : b.build_fconst_f32(0.0f);
        brass::Value* one = d ? b.build_fconst_f64(1.0) : b.build_fconst_f32(1.0f);
        brass::Value* dt = b.build_mul(nv[0], iv[0]);
        for (size_t i = 1; i < nv.size(); ++i) dt = b.build_add(dt, b.build_mul(nv[i], iv[i]));
        brass::Value* eta2 = b.build_mul(eta, eta);
        brass::Value* one_minus_dt2 = b.build_sub(one, b.build_mul(dt, dt));
        brass::Value* k = b.build_sub(one, b.build_mul(eta2, one_minus_dt2));
        brass::Value* tir = b.build_slt(k, zero);
        brass::Value* eta_dt = b.build_mul(eta, dt);
        brass::Value* sq = b.build_sqrt(b.build_fmax(k, zero));
        brass::Value* f = b.build_add(eta_dt, sq);
        ValueList out;
        for (size_t i = 0; i < iv.size(); ++i) {
            brass::Value* eta_i = b.build_mul(eta, iv[i]);
            brass::Value* f_n = b.build_mul(f, nv[i]);
            brass::Value* r = b.build_sub(eta_i, f_n);
            out.push_back(b.build_select(tir, zero, r));
        }
        return out;
    }
    if (n == "unpack_unorm4x8") {
        brass::Value* w = lower_expr(e->args[0].get())[0];
        if (w->type() == brass::Type::i64()) w = b.build_trunc_i32(w);
        brass::Value* mask = b.build_iconst_i32(255);
        brass::Value* scale = b.build_fconst_f32(1.0f / 255.0f);
        ValueList out;
        for (int i = 0; i < 4; ++i) {
            brass::Value* byte = i == 0 ? b.build_and(w, mask)
                                        : b.build_and(b.build_lshr(w, b.build_iconst_i32(i * 8)), mask);
            out.push_back(b.build_mul(b.build_sitofp_f32_i32(byte), scale));
        }
        return out;
    }
    if (n == "unpack_unorm2x16") {
        brass::Value* w = lower_expr(e->args[0].get())[0];
        if (w->type() == brass::Type::i64()) w = b.build_trunc_i32(w);
        brass::Value* mask = b.build_iconst_i32(65535);
        brass::Value* scale = b.build_fconst_f32(1.0f / 65535.0f);
        brass::Value* lo = b.build_and(w, mask);
        brass::Value* hi = b.build_and(b.build_lshr(w, b.build_iconst_i32(16)), mask);
        return {b.build_mul(b.build_sitofp_f32_i32(lo), scale),
                b.build_mul(b.build_sitofp_f32_i32(hi), scale)};
    }
    if (n == "select") {
        ValueList cv = lower_expr(e->args[0].get());
        if (const brass::Instruction* def = (cv.size() == 1 && cv[0]->is_instruction()) ? cv[0]->defining_instruction() : nullptr;
            def && def->opcode() == brass::Opcode::iconst_i32) {
            return lower_expr(def->imm_i32() != 0 ? e->args[1].get() : e->args[2].get());
        }
        ValueList av = lower_expr(e->args[1].get());
        ValueList bv = lower_expr(e->args[2].get());
        ValueList out;
        for (size_t i = 0; i < av.size() && i < bv.size(); ++i) {
            out.push_back(b.build_select(cv[i < cv.size() ? i : 0], av[i], bv[i]));
        }
        return out;
    }
    // 7. Component-wise 1-, 2-, 3-arg math functions
    ScalarKind sk = e->resolved_type.scalar;
    if (e->args.size() == 1) {
        ValueList a = lower_expr(e->args[0].get());
        ValueList out;
        ScalarKind ask = e->args[0]->resolved_type.scalar;
        for (brass::Value* v : a) out.push_back(lower_scalar_math_1(n, v, ask));
        return out;
    }
    if (e->args.size() == 2) {
        ValueList a = lower_expr(e->args[0].get()), c = lower_expr(e->args[1].get()), out;
        for (size_t i = 0; i < a.size() && i < c.size(); ++i) out.push_back(lower_scalar_math_2(n, a[i], c[i], sk));
        return out;
    }
    if (e->args.size() == 3) {
        ValueList x = lower_expr(e->args[0].get()), y = lower_expr(e->args[1].get()), z = lower_expr(e->args[2].get()), out;
        for (size_t i = 0; i < x.size() && i < y.size() && i < z.size(); ++i) out.push_back(lower_scalar_math_3(n, x[i], y[i], z[i], sk));
        return out;
    }
    return make_zero_leaves(e->resolved_type);
}

} // namespace brokernel::detail
