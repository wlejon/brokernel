#include "lowering_internal.h"
#include <brass/target/host_cpu.hpp>
#include <brass/target/target.hpp>
#include <algorithm>
#include <initializer_list>

namespace brokernel {
namespace detail {

namespace {

brass::Value* load_frame(brass::Builder& b, brass::Type t, brass::Value* base, int32_t offset) {
    brass::Value* v = b.build_load(t, base, offset);
    if (v && v->is_instruction()) {
        if (brass::Instruction* inst = v->defining_instruction()) {
            inst->set_alias_class(1);
            inst->set_non_trapping_load(true);
        }
    }
    return v;
}

brass::BasicBlock* new_block(brass::Builder& b, std::string_view name) {
    brass::BasicBlock* prev = b.current_block();
    brass::BasicBlock* bb = b.append_block(name);
    if (prev) b.position_at_end(prev);
    return bb;
}

// What every cell of the CPU grid function shares: the extents, the return
// store and the kernel's parameters, unpacked once in the entry block.
struct GridFrame {
    brass::Value* gw = nullptr;
    brass::Value* gh = nullptr;
    brass::Value* gd = nullptr;
    brass::Value* lsz_x = nullptr;
    brass::Value* lsz_y = nullptr;
    brass::Value* lsz_z = nullptr;
    brass::Value* nwg_x = nullptr;
    brass::Value* nwg_y = nullptr;
    brass::Value* nwg_z = nullptr;
    brass::Value* has_out_i32 = nullptr;   // the shape's fourth word: nonzero when out_ret is a store
    brass::Value* out_ret = nullptr;
    brass::Value* scratch = nullptr;       // a vector build's masked-off stores
    brass::Value* knobs_ptr = nullptr;     // packed runtime @knob bytes (if any)
    brass::Value* telemetry_ptr = nullptr; // runtime telemetry float buffer (if any)
    brass::Value* telemetry_cap = nullptr; // capacity in floats (i64)
    brass::Value* check_ptr = nullptr;
    brass::Value* check_active = nullptr;
    brass::Value* probe_if_ptr = nullptr;
    brass::Value* probe_if_active = nullptr;
    std::vector<ValueList> params;
    std::unordered_map<size_t, std::pair<brass::Value*, brass::Value*>> block_ptrs;
};

// One cell of the grid (lanes 0), or `lanes` cells from x on (x a uniform
// i32, the cells x .. x + lanes - 1 of row gy, slice gz).
void lower_grid_cells(brass::codegen::KernelBuilder& kb, const CheckedModule& mod, const CheckedFunction& fn,
                      DiagnosticBag& diags, const GridFrame& f, uint32_t lanes, VectorPlan* plan, brass::Value* x,
                      brass::Value* gy, brass::Value* gz, bool x_interior = false) {
    brass::Builder& b = kb.builder();
    MirBodyLowerer lowerer(mod, fn, diags, kb, /*is_gpu=*/false);
    lowerer.check_labels = fn.check_labels;
    lowerer.b.lanes = lanes;
    lowerer.b.scratch = f.scratch;
    lowerer.vplan = plan;
    lowerer.x_interior = x_interior;
    lowerer.collect_dyn_indexed_vars(fn.body);
    lowerer.push_scope();
    lowerer.gw = f.gw;
    lowerer.gh = f.gh;
    lowerer.gd = f.gd;
    lowerer.gx = lanes ? lowerer.b.build_add(x, lowerer.b.iota_i32()) : x;
    lowerer.gy = gy;
    lowerer.gz = gz;
    lowerer.lsz_x = f.lsz_x;
    lowerer.lsz_y = f.lsz_y;
    lowerer.lsz_z = f.lsz_z;
    lowerer.nwg_x = f.nwg_x;
    lowerer.nwg_y = f.nwg_y;
    lowerer.nwg_z = f.nwg_z;
    lowerer.cpu_knobs_ptr = f.knobs_ptr;
    lowerer.cpu_telemetry_ptr = f.telemetry_ptr;
    lowerer.cpu_telemetry_cap = f.telemetry_cap;
    lowerer.copy_diagnostic_cpu_ptrs(f.check_ptr, f.check_active, f.probe_if_ptr, f.probe_if_active);
    lowerer.wgid_x = lowerer.b.build_udiv(lowerer.gx, f.lsz_x);
    lowerer.wgid_y = b.build_udiv(gy, f.lsz_y);
    lowerer.wgid_z = b.build_udiv(gz, f.lsz_z);
    lowerer.lid_x = lowerer.b.build_sub(lowerer.gx, lowerer.b.build_mul(lowerer.wgid_x, f.lsz_x));
    lowerer.lid_y = b.build_sub(gy, b.build_mul(lowerer.wgid_y, f.lsz_y));
    lowerer.lid_z = b.build_sub(gz, b.build_mul(lowerer.wgid_z, f.lsz_z));
    lowerer.cpu_block_ptrs = f.block_ptrs;
    lowerer.active_return_type = fn.return_type;
    lowerer.has_returned_var_id = lowerer.alloc_var("__has_returned", {b.build_iconst_i32(0)});
    if (!fn.return_type.is_void()) {
        lowerer.ret_val_var_id = lowerer.alloc_var("__ret_val", lowerer.make_zero_leaves(fn.return_type));
    }
    for (size_t i = 0; i < fn.params.size(); ++i) {
        ValueList pvals = f.params[i];
        if (lanes) {
            auto kinds = mod.types.flatten_scalars(fn.params[i].type);
            for (size_t k = 0; k < pvals.size() && k < kinds.size(); ++k) {
                if (kinds[k] == ScalarKind::Bool) {
                    pvals[k] = lowerer.b.build_ne(pvals[k], b.build_iconst_i32(0));
                }
            }
        }
        if ((fn.params[i].type.is_array() || fn.params[i].type.is_struct()) &&
            lowerer.dyn_indexed_vars.count(fn.params[i].name)) {
            lowerer.alloc_local_place_var(fn.params[i].name, fn.params[i].type, pvals);
        } else {
            lowerer.alloc_var(fn.params[i].name, pvals);
        }
        const ParamRole role = fn.params[i].role;
        if (role == ParamRole::Store || role == ParamRole::Stencil) {
            lowerer.bind_store_param(i, f.params[i]);
        } else if (role == ParamRole::Uniform || role == ParamRole::Buffer) {
            lowerer.block_param[pvals[0]] = i;
        }
    }
    lowerer.lower_stmt_list(fn.body);
    if (lowerer.ret_val_var_id < 0) return;
    const ValueList& ret = lowerer.var_values[lowerer.ret_val_var_id];
    const uint32_t dim = std::max(1u, fn.grid_dim);
    Ops& ops = lowerer.b;
    brass::Value* has_out = b.build_ne(f.has_out_i32, b.build_iconst_i32(0));
    brass::Value* lin = lowerer.compute_linear_index(dim, lowerer.gx, gy, gz);
    brass::Value* zero = b.build_iconst_i32(0);
    brass::Value* first = lanes ? lowerer.compute_linear_index(dim, ops.iota_i32(), zero, zero)
                                : b.build_iconst_i64(0);
    lowerer.trap_non_finite_return(fn.return_type, ret);
    lowerer.store_element_to_buffer(fn.return_type, {f.out_ret}, ops.build_select(has_out, lin, first), ret);
}

// The CPU grid function:
//   void __cpu_grid(const uint64_t* args_pack, const int32_t* shape7, void* out_ret)
// Supports optional sub-range bounds in shape7[7..12] when shape7[13] != 0
// (used for multi-threaded slice/row dispatch without changing existing callers
// that pass 7 ints with a 14-int wrapper in runtime_cpu.cpp).
brass::Function* build_cpu_grid(brass::Module& m, const CheckedModule& mod, const CheckedFunction& fn,
                                const std::vector<KernelParamInfo>& block_bindings,
                                DiagnosticBag& diags, uint32_t lanes, VectorPlan* plan) {
    brass::Function* grid_fn = m.create_function(fn.name + "_cpu_grid", brass::Type::void_type(),
                                                 {brass::Type::ptr(), brass::Type::ptr(), brass::Type::ptr()});
    grid_fn->set_param_noalias(0);
    grid_fn->set_param_noalias(1);
    grid_fn->set_param_noalias(2);
    brass::codegen::KernelBuilder kb(m, grid_fn);
    brass::Builder& b = kb.builder();
    brass::BasicBlock* entry = b.append_block("entry");
    b.position_at_end(entry);
    brass::Value* args_pack = b.add_param(brass::Type::ptr());
    brass::Value* shape_ptr = b.add_param(brass::Type::ptr());
    GridFrame f;
    f.out_ret = b.add_param(brass::Type::ptr());
    f.gw = load_frame(b, brass::Type::i32(), shape_ptr, 0);
    f.gh = load_frame(b, brass::Type::i32(), shape_ptr, 4);
    f.gd = load_frame(b, brass::Type::i32(), shape_ptr, 8);
    f.has_out_i32 = load_frame(b, brass::Type::i32(), shape_ptr, 12);
    f.lsz_x = load_frame(b, brass::Type::i32(), shape_ptr, 16);
    f.lsz_y = load_frame(b, brass::Type::i32(), shape_ptr, 20);
    f.lsz_z = load_frame(b, brass::Type::i32(), shape_ptr, 24);
    // Optional sub-range in shape[7..13] (x0, x1, y0, y1, z0, z1, ranged_flag).
    // runtime_cpu.cpp always passes a 14-int shape buffer.
    brass::Value* x0_in = load_frame(b, brass::Type::i32(), shape_ptr, 28);
    brass::Value* x1_in = load_frame(b, brass::Type::i32(), shape_ptr, 32);
    brass::Value* y0_in = load_frame(b, brass::Type::i32(), shape_ptr, 36);
    brass::Value* y1_in = load_frame(b, brass::Type::i32(), shape_ptr, 40);
    brass::Value* z0_in = load_frame(b, brass::Type::i32(), shape_ptr, 44);
    brass::Value* z1_in = load_frame(b, brass::Type::i32(), shape_ptr, 48);
    brass::Value* ranged_flag = load_frame(b, brass::Type::i32(), shape_ptr, 52);
    brass::Value* zero32 = b.build_iconst_i32(0);
    brass::Value* has_range = b.build_ne(ranged_flag, zero32);
    brass::Value* x_lo = b.build_select(has_range, x0_in, b.build_iconst_i32(0));
    brass::Value* x_hi = b.build_select(has_range, x1_in, f.gw);
    brass::Value* y_lo = b.build_select(has_range, y0_in, b.build_iconst_i32(0));
    brass::Value* y_hi = b.build_select(has_range, y1_in, f.gh);
    brass::Value* z_lo = b.build_select(has_range, z0_in, b.build_iconst_i32(0));
    brass::Value* z_hi = b.build_select(has_range, z1_in, f.gd);

    auto ceil_div = [&](brass::Value* ext, brass::Value* lsz) {
        brass::Value* sum = b.build_add(ext, lsz);
        brass::Value* one = b.build_iconst_i32(1);
        return b.build_udiv(b.build_sub(sum, one), lsz);
    };
    f.nwg_x = ceil_div(f.gw, f.lsz_x);
    f.nwg_y = ceil_div(f.gh, f.lsz_y);
    f.nwg_z = ceil_div(f.gd, f.lsz_z);
    if (lanes) f.scratch = b.build_alloca(256, 32);
    f.params.reserve(fn.params.size());
    int32_t slot = 0;
    for (const auto& cp : fn.params) {
        if (is_bound_param(cp.role)) {
            brass::Value* placeholder =
                b.build_iconst_i32(static_cast<int32_t>((cp.descriptor_set << 16) | cp.descriptor_binding));
            f.params.push_back({placeholder});
        } else if (cp.role == ParamRole::Store || cp.role == ParamRole::Stencil) {
            f.params.push_back({load_frame(b, brass::Type::ptr(), args_pack, slot * 8),
                                load_frame(b, brass::Type::i64(), args_pack, slot * 8 + 8)});
            slot += 2;
        } else {
            auto kinds = mod.types.flatten_scalars(cp.type);
            ValueList leaves;
            leaves.reserve(kinds.size());
            for (ScalarKind sk : kinds) {
                leaves.push_back(load_frame(b, to_mir_scalar_type(sk), args_pack, slot * 8));
                slot += 1;
            }
            f.params.push_back(std::move(leaves));
        }
    }
    for (const auto& bb : block_bindings) {
        brass::Value* ptr_v = load_frame(b, brass::Type::ptr(), args_pack, slot * 8);
        brass::Value* bytes_v = load_frame(b, brass::Type::i64(), args_pack, slot * 8 + 8);
        f.block_ptrs[bb.mir_param_index] = {ptr_v, bytes_v};
        slot += 2;
    }
    if (!mod.runtime_knobs.empty()) {
        f.knobs_ptr = load_frame(b, brass::Type::ptr(), args_pack, slot * 8);
        slot += 1;
    }
    if (mod.telemetry_slots > 0 && fn.uses_telemetry) {
        f.telemetry_ptr = load_frame(b, brass::Type::ptr(), args_pack, slot * 8);
        f.telemetry_cap = load_frame(b, brass::Type::i64(), args_pack, slot * 8 + 8);
        slot += 2;
    }
    if (mod.enable_probes && fn.has_conditional_probes()) {
        f.probe_if_ptr = load_frame(b, brass::Type::ptr(), args_pack, slot * 8);
        brass::Value* pif_i64 = load_frame(b, brass::Type::i64(), args_pack, slot * 8);
        brass::Value* zero64 = b.build_iconst_i64(0);
        f.probe_if_active = b.build_ne(pif_i64, zero64);
        slot += 1;
    }
    if (mod.enable_checks || mod.trap_non_finite) {
        f.check_ptr = load_frame(b, brass::Type::ptr(), args_pack, slot * 8);
        brass::Value* chk_i64 = load_frame(b, brass::Type::i64(), args_pack, slot * 8);
        brass::Value* zero64 = b.build_iconst_i64(0);
        f.check_active = b.build_ne(chk_i64, zero64);
        slot += 1;
    }
    brass::BasicBlock* z_head = new_block(b, "grid_z_head");
    brass::BasicBlock* z_body = new_block(b, "grid_z_body");
    brass::BasicBlock* y_head = new_block(b, "grid_y_head");
    brass::BasicBlock* y_body = new_block(b, "grid_y_body");
    brass::BasicBlock* y_latch = new_block(b, "grid_y_latch");
    brass::BasicBlock* z_latch = new_block(b, "grid_z_latch");
    brass::BasicBlock* loop_exit = new_block(b, "grid_exit");

    b.build_br(z_head, {z_lo});
    brass::Value* gz = b.add_block_param(z_head, brass::Type::i32());
    b.position_at_end(z_head);
    b.build_br_if(b.build_slt(gz, z_hi), z_body, loop_exit);

    b.position_at_end(z_body);
    b.build_br(y_head, {y_lo});
    brass::Value* gy = b.add_block_param(y_head, brass::Type::i32());
    b.position_at_end(y_head);
    b.build_br_if(b.build_slt(gy, y_hi), y_body, z_latch);

    b.position_at_end(y_body);
    brass::Value* x_start = x_lo;
    if (lanes) {
        brass::Value* x_span = b.build_sub(x_hi, x_lo);
        brass::Value* vec_span = b.build_and(x_span, b.build_iconst_i32(-static_cast<int32_t>(lanes)));
        brass::Value* vec_end = b.build_add(x_lo, vec_span);
        brass::BasicBlock* v_head = new_block(b, "grid_xv_head");
        brass::BasicBlock* v_body = new_block(b, "grid_xv_body");
        brass::BasicBlock* v_exit = new_block(b, "grid_xv_exit");
        b.build_br(v_head, {x_lo});
        brass::Value* xv = b.add_block_param(v_head, brass::Type::i32());
        b.position_at_end(v_head);
        b.build_br_if(b.build_slt(xv, vec_end), v_body, v_exit);
        b.position_at_end(v_body);
        brass::Value* x_next = b.build_add(xv, b.build_iconst_i32(static_cast<int32_t>(lanes)));
        const int32_t halo = fn.stencil_halo[0];
        if (halo == 0) {
            lower_grid_cells(kb, mod, fn, diags, f, lanes, plan, xv, gy, gz, /*x_interior=*/true);
            b.build_br(v_head, {x_next});
        } else {
            brass::BasicBlock* v_inner = new_block(b, "grid_xv_inner");
            brass::BasicBlock* v_edge = new_block(b, "grid_xv_edge");
            brass::Value* hv = b.build_iconst_i32(halo);
            brass::Value* ge_lo = b.build_sge(xv, hv);
            brass::Value* le_hi = b.build_sle(b.build_add(x_next, hv), f.gw);
            brass::Value* inner = b.build_and(ge_lo, le_hi);
            b.build_br_if(inner, v_inner, v_edge);
            b.position_at_end(v_inner);
            lower_grid_cells(kb, mod, fn, diags, f, lanes, plan, xv, gy, gz, /*x_interior=*/true);
            b.build_br(v_head, {x_next});
            b.position_at_end(v_edge);
            lower_grid_cells(kb, mod, fn, diags, f, lanes, plan, xv, gy, gz);
            b.build_br(v_head, {x_next});
        }
        b.position_at_end(v_exit);
        x_start = vec_end;
    }
    brass::BasicBlock* x_head = new_block(b, "grid_x_head");
    brass::BasicBlock* x_body = new_block(b, "grid_x_body");
    b.build_br(x_head, {x_start});
    brass::Value* gx = b.add_block_param(x_head, brass::Type::i32());
    b.position_at_end(x_head);
    b.build_br_if(b.build_slt(gx, x_hi), x_body, y_latch);
    b.position_at_end(x_body);
    lower_grid_cells(kb, mod, fn, diags, f, 0, nullptr, gx, gy, gz);
    b.build_br(x_head, {b.build_add(gx, b.build_iconst_i32(1))});

    b.position_at_end(y_latch);
    b.build_br(y_head, {b.build_add(gy, b.build_iconst_i32(1))});

    b.position_at_end(z_latch);
    b.build_br(z_head, {b.build_add(gz, b.build_iconst_i32(1))});

    b.position_at_end(loop_exit);
    b.build_ret_void();
    return grid_fn;
}

} // namespace
} // namespace detail

using namespace detail;

bool has_cpu_lowering(const CheckedFunction& fn) {
    return fn.stage == Stage::Compute && !fn.uses_textures && !fn.uses_ray_query;
}

void lower_kernel_cpu_to_mir(
    const CheckedModule& mod,
    const CheckedFunction& fn,
    LoweredKernelMir& out,
    DiagnosticBag& diags) {
    if (!has_cpu_lowering(fn)) return;
    out.cpu_module = std::make_unique<brass::Module>(fn.name + "_cpu");
    out.cpu_point_function = out.cpu_module->create_function(
        fn.name + "_cpu_point", brass::Type::void_type(),
        {brass::Type::ptr(), brass::Type::ptr(), brass::Type::ptr()});
    out.cpu_point_function->set_param_noalias(0);
    out.cpu_point_function->set_param_noalias(1);
    out.cpu_point_function->set_param_noalias(2);
    {
        brass::codegen::KernelBuilder kb(*out.cpu_module, out.cpu_point_function);
        brass::Builder& b = kb.builder();
        brass::BasicBlock* entry = b.append_block("entry");
        b.position_at_end(entry);
        brass::Value* args_pack = b.add_param(brass::Type::ptr());
        brass::Value* coords_shape = b.add_param(brass::Type::ptr());
        brass::Value* out_ret = b.add_param(brass::Type::ptr());
        MirBodyLowerer lowerer(mod, fn, diags, kb, /*is_gpu=*/false);
        lowerer.check_labels = out.check_labels.empty() ? fn.check_labels : out.check_labels;
        lowerer.collect_dyn_indexed_vars(fn.body);
        lowerer.push_scope();
        lowerer.active_return_type = fn.return_type;
        lowerer.has_returned_var_id = lowerer.alloc_var("__has_returned", {b.build_iconst_i32(0)});
        if (!fn.return_type.is_void()) {
            lowerer.ret_val_var_id = lowerer.alloc_var("__ret_val", lowerer.make_zero_leaves(fn.return_type));
        }
        lowerer.gx = load_frame(b, brass::Type::i32(), coords_shape, 0);
        lowerer.gy = load_frame(b, brass::Type::i32(), coords_shape, 4);
        lowerer.gz = load_frame(b, brass::Type::i32(), coords_shape, 8);
        lowerer.gw = load_frame(b, brass::Type::i32(), coords_shape, 12);
        lowerer.gh = load_frame(b, brass::Type::i32(), coords_shape, 16);
        lowerer.gd = load_frame(b, brass::Type::i32(), coords_shape, 20);
        lowerer.lid_x = load_frame(b, brass::Type::i32(), coords_shape, 24);
        lowerer.lid_y = load_frame(b, brass::Type::i32(), coords_shape, 28);
        lowerer.lid_z = load_frame(b, brass::Type::i32(), coords_shape, 32);
        lowerer.wgid_x = load_frame(b, brass::Type::i32(), coords_shape, 36);
        lowerer.wgid_y = load_frame(b, brass::Type::i32(), coords_shape, 40);
        lowerer.wgid_z = load_frame(b, brass::Type::i32(), coords_shape, 44);
        lowerer.lsz_x = load_frame(b, brass::Type::i32(), coords_shape, 48);
        lowerer.lsz_y = load_frame(b, brass::Type::i32(), coords_shape, 52);
        lowerer.lsz_z = load_frame(b, brass::Type::i32(), coords_shape, 56);
        lowerer.nwg_x = load_frame(b, brass::Type::i32(), coords_shape, 60);
        lowerer.nwg_y = load_frame(b, brass::Type::i32(), coords_shape, 64);
        lowerer.nwg_z = load_frame(b, brass::Type::i32(), coords_shape, 68);
        lowerer.cpu_shared_base = load_frame(b, brass::Type::ptr(), coords_shape, 72);
        lowerer.cpu_barrier_fn = load_frame(b, brass::Type::ptr(), coords_shape, 80);
        lowerer.cpu_barrier_ctx = load_frame(b, brass::Type::ptr(), coords_shape, 88);
        if (mod.enable_probes && fn.has_unconditional_probes()) {
            lowerer.cpu_probe_ptr = load_frame(b, brass::Type::ptr(), coords_shape, 96);
            brass::Value* probe_i64 = load_frame(b, brass::Type::i64(), coords_shape, 96);
            brass::Value* zero64 = b.build_iconst_i64(0);
            lowerer.cpu_probe_active = b.build_ne(probe_i64, zero64);
        }
        lowerer.init_shared_memory();
        int32_t slot = 0;
        for (size_t i = 0; i < fn.params.size(); ++i) {
            const auto& cp = fn.params[i];
            if (is_bound_param(cp.role)) {
                brass::Value* placeholder =
                    b.build_iconst_i32(static_cast<int32_t>((cp.descriptor_set << 16) | cp.descriptor_binding));
                if (cp.role == ParamRole::Uniform || cp.role == ParamRole::Buffer) {
                    lowerer.block_param[placeholder] = i;
                }
                lowerer.alloc_var(cp.name, {placeholder});
            } else if (cp.role == ParamRole::Store || cp.role == ParamRole::Stencil) {
                brass::Value* ptr_v = load_frame(b, brass::Type::ptr(), args_pack, slot * 8);
                brass::Value* count_v = load_frame(b, brass::Type::i64(), args_pack, slot * 8 + 8);
                lowerer.alloc_var(cp.name, {ptr_v, count_v});
                lowerer.bind_store_param(i, {ptr_v, count_v});
                slot += 2;
            } else {
                auto kinds = mod.types.flatten_scalars(cp.type);
                ValueList leaves;
                leaves.reserve(kinds.size());
                for (ScalarKind sk : kinds) {
                    leaves.push_back(load_frame(b, to_mir_scalar_type(sk), args_pack, slot * 8));
                    slot += 1;
                }
                if ((cp.type.is_array() || cp.type.is_struct()) && lowerer.dyn_indexed_vars.count(cp.name)) {
                    lowerer.alloc_local_place_var(cp.name, cp.type, leaves);
                } else {
                    lowerer.alloc_var(cp.name, std::move(leaves));
                }
            }
        }
        for (const auto& bb : out.block_bindings) {
            brass::Value* ptr_v = load_frame(b, brass::Type::ptr(), args_pack, slot * 8);
            brass::Value* bytes_v = load_frame(b, brass::Type::i64(), args_pack, slot * 8 + 8);
            lowerer.cpu_block_ptrs[bb.mir_param_index] = {ptr_v, bytes_v};
            slot += 2;
        }
        if (!mod.runtime_knobs.empty()) {
            lowerer.cpu_knobs_ptr = load_frame(b, brass::Type::ptr(), args_pack, slot * 8);
            slot += 1;
        }
        if (mod.telemetry_slots > 0 && fn.uses_telemetry) {
            lowerer.cpu_telemetry_ptr = load_frame(b, brass::Type::ptr(), args_pack, slot * 8);
            lowerer.cpu_telemetry_cap = load_frame(b, brass::Type::i64(), args_pack, slot * 8 + 8);
            slot += 2;
        }
        lowerer.bind_diagnostic_cpu_params(args_pack, slot);
        lowerer.lower_stmt_list(fn.body);
        out.cpu_shared_bytes = lowerer.total_cpu_shared_bytes;
        if (lowerer.ret_val_var_id >= 0) {
            lowerer.trap_non_finite_return(fn.return_type, lowerer.var_values[lowerer.ret_val_var_id]);
            lowerer.store_element_to_buffer(fn.return_type, {out_ret}, b.build_iconst_i32(0),
                                            lowerer.var_values[lowerer.ret_val_var_id]);
        }
        b.build_ret_void();
    }
    if (fn.uses_barriers_or_shared || (fn.grid_dim == 0 && fn.return_type.is_void()) || !fn.uses_grid_coords) return;
    const bool has_x64_avx2 = brass::host_has_avx2();
    const bool has_a64_neon = brass::Target::host().is_aarch64();
    std::vector<uint32_t> lane_candidates;
    if (has_x64_avx2) {
        lane_candidates = {8u, 4u};
    } else if (has_a64_neon) {
        lane_candidates = {4u};
    }
    for (uint32_t lanes : lane_candidates) {
        VectorPlan plan;
        bool narrow = false;
        bool scalar_only = false;
        for (int attempt = 0; attempt < 64 && !out.cpu_grid_function; ++attempt) {
            DiagnosticBag attempt_diags;
            brass::Function* grid = nullptr;
            try {
                grid = build_cpu_grid(*out.cpu_module, mod, fn, out.block_bindings, attempt_diags, lanes, &plan);
            } catch (const NeedNarrowLanes&) {
                narrow = true;
            } catch (const VectorUnsupported&) {
                scalar_only = true;
            }
            if (grid && !plan.redo) {
                out.cpu_grid_function = grid;
                out.cpu_grid_lanes = lanes;
                break;
            }
            if (!grid) {
                out.cpu_module->remove_function(out.cpu_module->functions().back());
            } else {
                out.cpu_module->remove_function(grid);
            }
            plan.redo = false;
            if (narrow || scalar_only) break;
        }
        if (out.cpu_grid_function || scalar_only) break;
    }
    if (!out.cpu_grid_function) {
        out.cpu_grid_function = build_cpu_grid(*out.cpu_module, mod, fn, out.block_bindings, diags, 0, nullptr);
    }
}

} // namespace brokernel
