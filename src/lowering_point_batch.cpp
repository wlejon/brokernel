// Multi-lane SIMD lowering and lazy JIT cache for @cpu point batch evaluation.
// Lowers a point kernel with 2 (x, z) or 3 (x, y, z) varying coordinate
// parameters into a vectorized loop (8-wide f32/df32 or 4-wide f64 on AVX2,
// 4-wide on AArch64 NEON) with a scalar tail loop for count % lanes.
#include "lowering_internal.h"
#include "compile_internal.h"
#include "brokernel/brokernel.h"

#include <brass/codegen/kernel_jit.hpp>
#include <brass/target/host_cpu.hpp>
#include <brass/target/target.hpp>

#include <algorithm>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace brokernel {
namespace detail {

namespace {

brass::BasicBlock* new_block(brass::Builder& b, std::string_view name) {
    brass::BasicBlock* prev = b.current_block();
    brass::BasicBlock* bb = b.append_block(name);
    if (prev) b.position_at_end(prev);
    return bb;
}

struct PointBatchCache {
    struct Entry {
        brass::codegen::KernelFunction jit_fn;
        CompiledKernel::PointBatchFn ptr = nullptr;
        uint32_t lanes = 1;
        std::string err;
    };

    std::mutex mu;
    // A code-cache hit has no checked module: this compiles the source again
    // for one (the kernel's own point-batch cache from that compile), once,
    // when a batch is first asked for.
    std::function<std::shared_ptr<void>(std::string&)> recompile;
    std::string recompile_err;
    std::shared_ptr<const CheckedModule> checked;
    const CheckedFunction* fn = nullptr;
    std::vector<KernelParamInfo> block_bindings;
    std::vector<std::string> check_labels;
    brass::codegen::KernelOptions options;
    std::unordered_map<uint32_t, Entry> entries;
};

struct PointBatchFrame {
    brass::Value* coords_ptr = nullptr;
    brass::Value* out_ptr = nullptr;
    brass::Value* scratch = nullptr;
    brass::Value* knobs_ptr = nullptr;
    brass::Value* telemetry_ptr = nullptr;
    brass::Value* telemetry_cap = nullptr;
    brass::Value* check_ptr = nullptr;
    brass::Value* check_active = nullptr;
    brass::Value* probe_if_ptr = nullptr;
    brass::Value* probe_if_active = nullptr;
    std::vector<ValueList> params;
    std::unordered_map<size_t, std::pair<brass::Value*, brass::Value*>> block_ptrs;
};

int coord_slot_of(size_t param_idx, uint32_t arity, const uint32_t coord_param_indices[3]) {
    for (uint32_t c = 0; c < arity; ++c) {
        if (coord_param_indices[c] == param_idx) return static_cast<int>(c);
    }
    return -1;
}

brass::Value* lane_value(brass::Builder& b, brass::Value* v, int lane) {
    if (lane >= 0 && v->type().is_vector()) {
        return b.build_vextract_lane(v, static_cast<uint32_t>(lane));
    }
    return v;
}

brass::Value* convert_return_to_f64(brass::Builder& b, ScalarKind rk, const ValueList& ret, int lane) {
    brass::Value* v0 = lane_value(b, ret[0], lane);
    switch (rk) {
        case ScalarKind::F64:
            return v0;
        case ScalarKind::F32:
            return b.build_fpext_f64_f32(v0);
        case ScalarKind::DF32: {
            brass::Value* v1 = lane_value(b, ret[1], lane);
            return b.build_add(b.build_fpext_f64_f32(v0), b.build_fpext_f64_f32(v1));
        }
        case ScalarKind::I32:
        case ScalarKind::Bool:
            return b.build_sitofp_f64_i32(v0);
        case ScalarKind::U32:
            return b.build_sitofp_f64_i64(b.build_zext_i64(v0));
        case ScalarKind::I64:
        case ScalarKind::U64:
            return b.build_sitofp_f64_i64(v0);
        default:
            return b.build_fconst_f64(0.0);
    }
}

void lower_point_lanes(brass::codegen::KernelBuilder& kb,
                       const CheckedModule& mod,
                       const CheckedFunction& fn,
                       const std::vector<std::string>& check_labels,
                       DiagnosticBag& diags,
                       const PointBatchFrame& f,
                       uint32_t arity,
                       const uint32_t coord_param_indices[3],
                       uint32_t lanes,
                       VectorPlan* plan,
                       brass::Value* idx) {
    brass::Builder& b = kb.builder();
    MirBodyLowerer lowerer(mod, fn, diags, kb, /*is_gpu=*/false);
    lowerer.check_labels = check_labels.empty() ? fn.check_labels : check_labels;
    lowerer.b.lanes = lanes;
    lowerer.b.scratch = f.scratch;
    lowerer.vplan = plan;
    lowerer.cell_coords_in_grid = false;
    lowerer.collect_dyn_indexed_vars(fn.body);
    lowerer.push_scope();

    brass::Value* zero = b.build_iconst_i32(0);
    brass::Value* one = b.build_iconst_i32(1);
    lowerer.gx = zero; lowerer.gy = zero; lowerer.gz = zero;
    lowerer.gw = one;  lowerer.gh = one;  lowerer.gd = one;
    lowerer.lsz_x = one; lowerer.lsz_y = one; lowerer.lsz_z = one;
    lowerer.nwg_x = one; lowerer.nwg_y = one; lowerer.nwg_z = one;
    lowerer.wgid_x = zero; lowerer.wgid_y = zero; lowerer.wgid_z = zero;
    lowerer.lid_x = zero; lowerer.lid_y = zero; lowerer.lid_z = zero;
    lowerer.cpu_knobs_ptr = f.knobs_ptr;
    lowerer.cpu_telemetry_ptr = f.telemetry_ptr;
    lowerer.cpu_telemetry_cap = f.telemetry_cap;
    lowerer.copy_diagnostic_cpu_ptrs(f.check_ptr, f.check_active, f.probe_if_ptr, f.probe_if_active);
    lowerer.cpu_block_ptrs = f.block_ptrs;
    lowerer.active_return_type = fn.return_type;
    lowerer.has_returned_var_id = lowerer.alloc_var("__has_returned", {zero});
    lowerer.ret_val_var_id = lowerer.alloc_var("__ret_val", lowerer.make_zero_leaves(fn.return_type));

    brass::Value* idx64 = b.build_sext_i64(idx);
    brass::Value* coord_base = b.build_mul(idx64, b.build_iconst_i64(static_cast<int64_t>(arity)));

    for (size_t i = 0; i < fn.params.size(); ++i) {
        const auto& cp = fn.params[i];
        const int cslot = coord_slot_of(i, arity, coord_param_indices);
        if (cslot >= 0) {
            const ScalarKind sk = cp.type.scalar;
            if (lanes > 0) {
                if (sk == ScalarKind::F64) {
                    const brass::Type vt = lowerer.b.vec_type(brass::Type::f64());
                    brass::Value* vec = b.build_vzero(vt);
                    for (uint32_t l = 0; l < lanes; ++l) {
                        const int32_t byte_off = static_cast<int32_t>((l * arity + static_cast<uint32_t>(cslot)) * 8u);
                        brass::Value* d = b.build_load_indexed(brass::Type::f64(), f.coords_ptr, coord_base, 8, byte_off);
                        vec = b.build_vinsert_lane(vec, d, l);
                    }
                    lowerer.alloc_var(cp.name, {vec});
                } else if (sk == ScalarKind::F32) {
                    const brass::Type vt = lowerer.b.vec_type(brass::Type::f32());
                    brass::Value* vec = b.build_vzero(vt);
                    for (uint32_t l = 0; l < lanes; ++l) {
                        const int32_t byte_off = static_cast<int32_t>((l * arity + static_cast<uint32_t>(cslot)) * 8u);
                        brass::Value* d = b.build_load_indexed(brass::Type::f64(), f.coords_ptr, coord_base, 8, byte_off);
                        brass::Value* fv = b.build_fptrunc_f32_f64(d);
                        vec = b.build_vinsert_lane(vec, fv, l);
                    }
                    lowerer.alloc_var(cp.name, {vec});
                } else {
                    const brass::Type vt = lowerer.b.vec_type(brass::Type::f32());
                    brass::Value* hi_vec = b.build_vzero(vt);
                    brass::Value* lo_vec = b.build_vzero(vt);
                    for (uint32_t l = 0; l < lanes; ++l) {
                        const int32_t byte_off = static_cast<int32_t>((l * arity + static_cast<uint32_t>(cslot)) * 8u);
                        brass::Value* d = b.build_load_indexed(brass::Type::f64(), f.coords_ptr, coord_base, 8, byte_off);
                        brass::Value* hi = b.build_fptrunc_f32_f64(d);
                        brass::Value* lo = b.build_fptrunc_f32_f64(b.build_sub(d, b.build_fpext_f64_f32(hi)));
                        hi_vec = b.build_vinsert_lane(hi_vec, hi, l);
                        lo_vec = b.build_vinsert_lane(lo_vec, lo, l);
                    }
                    lowerer.alloc_var(cp.name, {hi_vec, lo_vec});
                }
            } else {
                const int32_t byte_off = static_cast<int32_t>(static_cast<uint32_t>(cslot) * 8u);
                brass::Value* d = b.build_load_indexed(brass::Type::f64(), f.coords_ptr, coord_base, 8, byte_off);
                if (sk == ScalarKind::F64) {
                    lowerer.alloc_var(cp.name, {d});
                } else if (sk == ScalarKind::F32) {
                    lowerer.alloc_var(cp.name, {b.build_fptrunc_f32_f64(d)});
                } else {
                    brass::Value* hi = b.build_fptrunc_f32_f64(d);
                    brass::Value* lo = b.build_fptrunc_f32_f64(b.build_sub(d, b.build_fpext_f64_f32(hi)));
                    lowerer.alloc_var(cp.name, {hi, lo});
                }
            }
            continue;
        }

        ValueList pvals = f.params[i];
        if (lanes) {
            auto kinds = mod.types.flatten_scalars(cp.type);
            for (size_t k = 0; k < pvals.size() && k < kinds.size(); ++k) {
                if (kinds[k] == ScalarKind::Bool) {
                    pvals[k] = lowerer.b.build_ne(pvals[k], zero);
                }
            }
        }
        if ((cp.type.is_array() || cp.type.is_struct()) && lowerer.dyn_indexed_vars.count(cp.name)) {
            lowerer.alloc_local_place_var(cp.name, cp.type, pvals);
        } else {
            lowerer.alloc_var(cp.name, pvals);
        }
        if (cp.role == ParamRole::Store || cp.role == ParamRole::Stencil) {
            lowerer.bind_store_param(i, f.params[i]);
        } else if (cp.role == ParamRole::Uniform || cp.role == ParamRole::Buffer) {
            lowerer.block_param[pvals[0]] = i;
        }
    }

    lowerer.lower_stmt_list(fn.body);
    const ValueList& ret = lowerer.var_values[lowerer.ret_val_var_id];
    lowerer.trap_non_finite_return(fn.return_type, ret);
    const ScalarKind rk = fn.return_type.scalar;
    if (lanes > 0) {
        for (uint32_t l = 0; l < lanes; ++l) {
            brass::Value* out_val = convert_return_to_f64(b, rk, ret, static_cast<int>(l));
            b.build_store_indexed(brass::Type::f64(), f.out_ptr, idx64, 8, static_cast<int32_t>(l * 8u), out_val);
        }
    } else {
        brass::Value* out_val = convert_return_to_f64(b, rk, ret, -1);
        b.build_store_indexed(brass::Type::f64(), f.out_ptr, idx64, 8, 0, out_val);
    }
}

brass::Function* build_cpu_point_batch(brass::Module& m,
                                       const CheckedModule& mod,
                                       const CheckedFunction& fn,
                                       const std::vector<KernelParamInfo>& block_bindings,
                                       const std::vector<std::string>& check_labels,
                                       uint32_t arity,
                                       const uint32_t coord_param_indices[3],
                                       DiagnosticBag& diags,
                                       uint32_t lanes,
                                       VectorPlan* plan) {
    brass::Function* batch_fn = m.create_function(
        fn.name + "_cpu_point_batch",
        brass::Type::void_type(),
        {brass::Type::ptr(), brass::Type::ptr(), brass::Type::i32(), brass::Type::ptr()});
    brass::codegen::KernelBuilder kb(m, batch_fn);
    brass::Builder& b = kb.builder();
    brass::BasicBlock* entry = b.append_block("entry");
    b.position_at_end(entry);

    brass::Value* args_pack = b.add_param(brass::Type::ptr());
    PointBatchFrame f;
    f.coords_ptr = b.add_param(brass::Type::ptr());
    brass::Value* count = b.add_param(brass::Type::i32());
    f.out_ptr = b.add_param(brass::Type::ptr());
    if (lanes > 0) f.scratch = b.build_alloca(256, 32);

    f.params.reserve(fn.params.size());
    int32_t slot = 0;
    for (size_t i = 0; i < fn.params.size(); ++i) {
        const auto& cp = fn.params[i];
        const int cslot = coord_slot_of(i, arity, coord_param_indices);
        if (is_bound_param(cp.role)) {
            brass::Value* placeholder =
                b.build_iconst_i32(static_cast<int32_t>((cp.descriptor_set << 16) | cp.descriptor_binding));
            f.params.push_back({placeholder});
        } else if (cp.role == ParamRole::Store || cp.role == ParamRole::Stencil) {
            f.params.push_back({b.build_load(brass::Type::ptr(), args_pack, slot * 8),
                                b.build_load(brass::Type::i64(), args_pack, slot * 8 + 8)});
            slot += 2;
        } else {
            auto kinds = mod.types.flatten_scalars(cp.type);
            if (cslot >= 0) {
                slot += static_cast<int32_t>(kinds.size());
                f.params.push_back({});
            } else {
                ValueList leaves;
                leaves.reserve(kinds.size());
                for (ScalarKind sk : kinds) {
                    leaves.push_back(b.build_load(to_mir_scalar_type(sk), args_pack, slot * 8));
                    slot += 1;
                }
                f.params.push_back(std::move(leaves));
            }
        }
    }
    for (const auto& bb : block_bindings) {
        brass::Value* ptr_v = b.build_load(brass::Type::ptr(), args_pack, slot * 8);
        brass::Value* bytes_v = b.build_load(brass::Type::i64(), args_pack, slot * 8 + 8);
        f.block_ptrs[bb.mir_param_index] = {ptr_v, bytes_v};
        slot += 2;
    }
    if (!mod.runtime_knobs.empty()) {
        f.knobs_ptr = b.build_load(brass::Type::ptr(), args_pack, slot * 8);
        slot += 1;
    }
    if (mod.telemetry_slots > 0 && fn.uses_telemetry) {
        f.telemetry_ptr = b.build_load(brass::Type::ptr(), args_pack, slot * 8);
        f.telemetry_cap = b.build_load(brass::Type::i64(), args_pack, slot * 8 + 8);
        slot += 2;
    }
    if (mod.enable_probes && fn.has_conditional_probes()) {
        f.probe_if_ptr = b.build_load(brass::Type::ptr(), args_pack, slot * 8);
        f.probe_if_active = b.build_ne(b.build_load(brass::Type::i64(), args_pack, slot * 8), b.build_iconst_i64(0));
        slot += 1;
    }
    if (mod.enable_checks || mod.trap_non_finite) {
        f.check_ptr = b.build_load(brass::Type::ptr(), args_pack, slot * 8);
        f.check_active = b.build_ne(b.build_load(brass::Type::i64(), args_pack, slot * 8), b.build_iconst_i64(0));
        slot += 1;
    }

    brass::Value* zero = b.build_iconst_i32(0);
    brass::Value* safe_count = b.build_select(b.build_sgt(count, zero), count, zero);
    brass::Value* tail_start = zero;

    if (lanes > 0) {
        brass::Value* vec_end = b.build_and(safe_count, b.build_iconst_i32(-static_cast<int32_t>(lanes)));
        brass::BasicBlock* v_head = new_block(b, "pb_vec_head");
        brass::BasicBlock* v_body = new_block(b, "pb_vec_body");
        brass::BasicBlock* v_exit = new_block(b, "pb_vec_exit");
        b.build_br(v_head, {zero});
        brass::Value* iv = b.add_block_param(v_head, brass::Type::i32());
        b.position_at_end(v_head);
        b.build_br_if(b.build_slt(iv, vec_end), v_body, v_exit);
        b.position_at_end(v_body);
        lower_point_lanes(kb, mod, fn, check_labels, diags, f, arity, coord_param_indices, lanes, plan, iv);
        b.build_br(v_head, {b.build_add(iv, b.build_iconst_i32(static_cast<int32_t>(lanes)))});
        b.position_at_end(v_exit);
        tail_start = vec_end;
    }

    brass::BasicBlock* s_head = new_block(b, "pb_tail_head");
    brass::BasicBlock* s_body = new_block(b, "pb_tail_body");
    brass::BasicBlock* exit_bb = new_block(b, "pb_exit");
    b.build_br(s_head, {tail_start});
    brass::Value* is = b.add_block_param(s_head, brass::Type::i32());
    b.position_at_end(s_head);
    b.build_br_if(b.build_slt(is, safe_count), s_body, exit_bb);
    b.position_at_end(s_body);
    lower_point_lanes(kb, mod, fn, check_labels, diags, f, arity, coord_param_indices, 0, nullptr, is);
    b.build_br(s_head, {b.build_add(is, b.build_iconst_i32(1))});

    b.position_at_end(exit_bb);
    b.build_ret_void();
    return batch_fn;
}

} // namespace

void install_point_batch_builder(CompiledKernel::CpuBuild& cpu,
                                 std::shared_ptr<const CheckedModule> checked,
                                 const CheckedFunction* fn,
                                 std::vector<KernelParamInfo> block_bindings,
                                 std::vector<std::string> check_labels) {
    auto cache = std::make_shared<PointBatchCache>();
    cache->checked = std::move(checked);
    cache->fn = fn;
    cache->block_bindings = std::move(block_bindings);
    cache->check_labels = std::move(check_labels);
    cache->options = cpu.options;
    cpu.point_batch_cache = std::move(cache);
}

void install_recompiling_point_batch_builder(CompiledKernel::CpuBuild& cpu,
                                             std::function<std::shared_ptr<void>(std::string&)> recompile) {
    auto cache = std::make_shared<PointBatchCache>();
    cache->recompile = std::move(recompile);
    cache->options = cpu.options;
    cpu.point_batch_cache = std::move(cache);
}

} // namespace detail

bool CompiledKernel::ensure_cpu_point_batch(uint32_t arity,
                                            const uint32_t coord_param_indices[3],
                                            PointBatchFn& out_fn,
                                            uint32_t& out_lanes,
                                            std::string* err) const {
    out_fn = nullptr;
    out_lanes = 1;
    if (!cpu_ || !cpu_->point_batch_cache) {
        if (err) *err = "kernel '" + name + "' has no point-batch CPU builder";
        return false;
    }
    if (arity != 2 && arity != 3) {
        if (err) *err = "point batch arity must be 2 or 3";
        return false;
    }
    auto cache = std::static_pointer_cast<detail::PointBatchCache>(cpu_->point_batch_cache);
    if (cache->recompile) {
        std::lock_guard<std::mutex> lk(cache->mu);
        if (cache->recompile) {
            auto from = std::static_pointer_cast<detail::PointBatchCache>(cache->recompile(cache->recompile_err));
            cache->recompile = nullptr;
            if (from) {
                cache->checked = from->checked;
                cache->fn = from->fn;
                cache->block_bindings = from->block_bindings;
                cache->check_labels = from->check_labels;
            }
        }
    }
    if (!cache->fn && !cache->recompile_err.empty()) {
        if (err) *err = cache->recompile_err;
        return false;
    }
    const CheckedFunction* fn = cache->fn;
    if (!fn || !cache->checked || fn->uses_grid_coords || fn->uses_barriers_or_shared ||
        !fn->return_type.is_scalar()) {
        if (err) *err = "kernel '" + name + "' is not eligible for SIMD point batching";
        return false;
    }
    uint32_t norm_idx[3] = {0, 0, 0};
    for (uint32_t c = 0; c < arity; ++c) {
        const uint32_t pi = coord_param_indices[c];
        if (pi >= fn->params.size()) {
            if (err) *err = "coordinate parameter index out of range";
            return false;
        }
        const auto& cp = fn->params[pi];
        if (cp.role != ParamRole::Scalar || !cp.type.is_scalar() ||
            (cp.type.scalar != ScalarKind::F32 && cp.type.scalar != ScalarKind::F64 &&
             cp.type.scalar != ScalarKind::DF32)) {
            if (err) *err = "coordinate parameter '" + cp.name + "' must be f32, f64, or df32";
            return false;
        }
        norm_idx[c] = pi;
    }

    const uint32_t key = (arity << 24) | (norm_idx[0] & 0xffu) | ((norm_idx[1] & 0xffu) << 8) |
                         ((norm_idx[2] & 0xffu) << 16);
    std::lock_guard<std::mutex> lk(cache->mu);
    if (auto it = cache->entries.find(key); it != cache->entries.end()) {
        out_fn = it->second.ptr;
        out_lanes = it->second.lanes;
        if (!out_fn && err) *err = it->second.err;
        return out_fn != nullptr;
    }

    detail::PointBatchCache::Entry entry;
    try {
        brass::Module mod_mir(fn->name + "_cpu_pb");
        brass::Function* built_fn = nullptr;
        uint32_t built_lanes = 1;

        std::vector<uint32_t> lane_candidates;
        if (brass::host_has_avx2()) {
            lane_candidates = {8u, 4u};
        } else if (brass::Target::host().is_aarch64()) {
            lane_candidates = {4u};
        }

        for (uint32_t lanes : lane_candidates) {
            detail::VectorPlan plan;
            bool narrow = false;
            bool scalar_only = false;
            for (int attempt = 0; attempt < 64 && !built_fn; ++attempt) {
                DiagnosticBag attempt_diags;
                brass::Function* candidate = nullptr;
                try {
                    candidate = detail::build_cpu_point_batch(
                        mod_mir, *cache->checked, *fn, cache->block_bindings, cache->check_labels,
                        arity, norm_idx, attempt_diags, lanes, &plan);
                } catch (const detail::NeedNarrowLanes&) {
                    narrow = true;
                } catch (const detail::VectorUnsupported&) {
                    scalar_only = true;
                }
                if (candidate && !plan.redo && !attempt_diags.has_errors()) {
                    built_fn = candidate;
                    built_lanes = lanes;
                    break;
                }
                if (!candidate) {
                    if (!mod_mir.functions().empty()) mod_mir.remove_function(mod_mir.functions().back());
                } else {
                    mod_mir.remove_function(candidate);
                }
                plan.redo = false;
                if (narrow || scalar_only) break;
            }
            if (built_fn || scalar_only) break;
        }

        if (!built_fn) {
            DiagnosticBag diags;
            built_fn = detail::build_cpu_point_batch(
                mod_mir, *cache->checked, *fn, cache->block_bindings, cache->check_labels,
                arity, norm_idx, diags, 0, nullptr);
            if (diags.has_errors()) {
                entry.err = diags.format_all();
                built_fn = nullptr;
            }
            built_lanes = 1;
        }

        if (built_fn) {
            brass::codegen::KernelJit jit(cache->options);
            entry.jit_fn = jit.compile(*built_fn);
            if (entry.jit_fn.is_valid()) {
                entry.ptr = entry.jit_fn.as<PointBatchFn>();
                entry.lanes = built_lanes;
            } else {
                entry.err = "failed to JIT compile point batch function";
            }
        }
    } catch (const std::exception& ex) {
        entry.err = std::string("point batch compilation error: ") + ex.what();
    }

    out_fn = entry.ptr;
    out_lanes = entry.lanes;
    if (!out_fn && err) *err = entry.err;
    cache->entries.emplace(key, std::move(entry));
    return out_fn != nullptr;
}

} // namespace brokernel
