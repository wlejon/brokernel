// Atomics on buffers at descriptors and on shared workgroup memory, and the
// read-modify-write every atomic is on the CPU.
//
// An f32 atomic the GPU has no instruction for (min and max everywhere, add
// on a descriptor buffer) is a compare-and-swap loop on the word's bits: it
// reads the word, works out the new value, and swaps it in if the word still
// holds the bits it read, else goes round with the bits it found. The loop
// leaves on a bit comparison, so a stored NaN or a signed zero ends it.
//
// f32 min and max ignore a NaN operand, as fmin and fmax do: the word keeps
// its value. A stored NaN is replaced by any operand that is not NaN.
// -0.0 and +0.0 compare equal, so the stored zero keeps its sign.

#include "lowering_internal.h"

namespace brokernel::detail {

namespace {

// x is NaN, tested on its bits (fast math may assume a float compare never
// sees one).
brass::Value* is_nan_bits(brass::Builder& sb, brass::Value* x) {
    brass::Value* bits = sb.build_bitcast_i32_f32(x);
    brass::Value* mask = sb.build_iconst_i32(0x7fffffff);
    brass::Value* mag = sb.build_and(bits, mask);
    return sb.build_sgt(mag, sb.build_iconst_i32(0x7f800000));
}

} // namespace

brass::Value* atomic_combine(brass::Builder& sb, const std::string& op, bool is_u, bool is_f,
                             brass::Value* cur, brass::Value* v, brass::Value* cmp) {
    if (op == "atomic_add") return sb.build_add(cur, v);
    if (is_f && (op == "atomic_min" || op == "atomic_max")) {
        brass::Value* better = op == "atomic_min" ? sb.build_slt(v, cur) : sb.build_sgt(v, cur);
        brass::Value* take = sb.build_or(better, is_nan_bits(sb, cur));
        brass::Value* v_nan = is_nan_bits(sb, v);
        brass::Value* zero = sb.build_iconst_i32(0);
        take = sb.build_and(take, sb.build_eq(v_nan, zero));
        return sb.build_select(take, v, cur);
    }
    if (op == "atomic_min") return sb.build_select(is_u ? sb.build_ult(cur, v) : sb.build_slt(cur, v), cur, v);
    if (op == "atomic_max") return sb.build_select(is_u ? sb.build_ugt(cur, v) : sb.build_sgt(cur, v), cur, v);
    if (op == "atomic_or") return sb.build_or(cur, v);
    if (op == "atomic_and") return sb.build_and(cur, v);
    if (op == "atomic_xor") return sb.build_xor(cur, v);
    if (op == "atomic_cas") return sb.build_select(sb.build_eq(cur, cmp), v, cur);
    return v;
}

namespace {

brass::Value* cpu_atomic_op(Ops& b, brass::Type mt, bool is_u, bool /*is_f*/, brass::Value* base_ptr,
                            brass::Value* index64, uint8_t scale, const std::string& op,
                            const std::vector<ValueList>& args, const Ops::Bound* bound = nullptr) {
    brass::Value* val = (op == "atomic_cas") ? args[1][0] : args[0][0];
    brass::Value* cmp = (op == "atomic_cas") ? args[0][0] : nullptr;
    return b.build_atomic_rmw(Ops::parse_atomic_op(op), mt, is_u, base_ptr, index64, scale, val, cmp, bound);
}

} // namespace

brass::Value* MirBodyLowerer::f32_cas_loop(const std::string& op, brass::Value* v, brass::Value* init_bits,
                                           const std::function<brass::Value*(brass::Value*, brass::Value*)>& cas) {
    int cur_id = alloc_var("__fatom_cur", {init_bits});
    int old_id = alloc_var("__fatom_old", {b.build_fconst_f32(0.0f)});
    int broke_id = alloc_var("__fatom_broke", {b.build_iconst_i32(0)});
    int cont_id = alloc_var("__fatom_cont", {b.build_iconst_i32(0)});
    // The loop carries the variables these assign.
    Stmt cur_assign;
    cur_assign.kind = Stmt::Kind::Assign;
    cur_assign.assign_target = std::make_unique<Expr>();
    cur_assign.assign_target->kind = Expr::Kind::Ident;
    cur_assign.assign_target->name = "__fatom_cur";
    Stmt old_assign;
    old_assign.kind = Stmt::Kind::Assign;
    old_assign.assign_target = std::make_unique<Expr>();
    old_assign.assign_target->kind = Expr::Kind::Ident;
    old_assign.assign_target->name = "__fatom_old";
    lower_loop(
        broke_id, cont_id, -1, {&cur_assign, &old_assign},
        [&] { return b.true_value(); },
        [&] {
            brass::Value* expected = var_values[cur_id][0];
            brass::Value* cur_f = b.build_bitcast_f32_i32(expected);
            brass::Value* next_f = atomic_combine(b.builder(), op, false, true, cur_f, v, nullptr);
            brass::Value* desired = b.build_bitcast_i32_f32(next_f);
            brass::Value* prev = cas(expected, desired);
            var_values[old_id] = {cur_f};
            var_values[cur_id] = {prev};
            brass::Value* done = b.build_eq(prev, expected);
            // A fragment's helper invocation (a quad's padding, or one a
            // discard demoted) touches no memory: its swap never lands, so it
            // stops at once (what it would return is never seen).
            if (is_gpu && root_fn.stage == Stage::Fragment) {
                brass::Value* helper = b.build_call("spirv_is_helper_invocation", brass::Type::i32());
                done = b.build_or(done, b.build_ne(helper, b.build_iconst_i32(0)));
            }
            var_values[broke_id] = {done};
        },
        [] {});
    brass::Value* res = var_values[old_id][0];
    var_values.erase(cur_id);
    var_values.erase(old_id);
    var_values.erase(broke_id);
    var_values.erase(cont_id);
    return res;
}

ValueList MirBodyLowerer::block_atomic(const Expr* e, const BlockPlace& p, const std::string& op,
                                       const std::vector<ValueList>& args) {
    const CheckedParam* param = &bound_param(p.param);
    if (!param->type.is_buffer() || param->type.access == AccessMode::Read) {
        diags.error(e->span, "'" + param->name + "' is read-only (" + param->type.to_string() + ")");
        return make_zero_leaves(e->resolved_type);
    }
    if (!is_gpu) {
        const Ops::Bound bound_v{p.elem_index ? b.build_sext_i64(p.elem_index) : nullptr, p.elem_count};
        auto it = cpu_block_ptrs.find(p.param);
        brass::Value* base_ptr = it != cpu_block_ptrs.end() ? it->second.first : b.build_iconst_i64(0);
        return {cpu_atomic_op(b, to_mir_scalar_type(p.type.scalar), p.type.is_unsigned_int(), p.type.is_f32(), base_ptr,
                              b.build_sext_i64(p.offset), 1, op, args, p.elem_index ? &bound_v : nullptr)};
    }
    return in_block_bounds(p, make_zero_leaves(p.type), [&] { return block_atomic_word(p, op, args); });
}

// The GPU's atomic at `p`, with no check of where it is.
ValueList MirBodyLowerer::block_atomic_word(const BlockPlace& p, const std::string& op,
                                            const std::vector<ValueList>& args) {
    const CheckedParam* param = &bound_param(p.param);
    const uint32_t ds = param->descriptor_set;
    const uint32_t db = param->descriptor_binding;
    brass::Value* byte_off = p.offset;
    if (p.type.is_f32()) {
        if (op == "atomic_exchange") {
            brass::Value* vi = b.build_bitcast_i32_f32(args[0][0]);
            brass::Value* old = kb.buffer_atomic_exch_u32(ds, db, byte_off, vi);
            return {b.build_bitcast_f32_i32(old)};
        }
        brass::Value* init_bits = kb.buffer_load(ds, db, 0, byte_off, brass::Type::i32());
        return {f32_cas_loop(op, args[0][0], init_bits, [&](brass::Value* expected, brass::Value* desired) {
            return kb.buffer_atomic_cas_u32(ds, db, byte_off, expected, desired);
        })};
    }
    const bool u = p.type.is_u32();
    brass::Value* v0 = args[0][0];
    if (p.type.is_64bit()) {
        const bool u64 = p.type.is_u64();
        if (op == "atomic_add") return {kb.buffer_atomic_add_i64(ds, db, byte_off, v0)};
        if (op == "atomic_min") return {u64 ? kb.buffer_atomic_min_u64(ds, db, byte_off, v0) : kb.buffer_atomic_min_i64(ds, db, byte_off, v0)};
        if (op == "atomic_max") return {u64 ? kb.buffer_atomic_max_u64(ds, db, byte_off, v0) : kb.buffer_atomic_max_i64(ds, db, byte_off, v0)};
        if (op == "atomic_or") return {kb.buffer_atomic_or_i64(ds, db, byte_off, v0)};
        if (op == "atomic_and") return {kb.buffer_atomic_and_i64(ds, db, byte_off, v0)};
        if (op == "atomic_xor") return {kb.buffer_atomic_xor_i64(ds, db, byte_off, v0)};
        if (op == "atomic_cas") return {kb.buffer_atomic_cas_i64(ds, db, byte_off, v0, args[1][0])};
        return {kb.buffer_atomic_exch_i64(ds, db, byte_off, v0)};
    }
    if (op == "atomic_add") return {u ? kb.buffer_atomic_add_u32(ds, db, byte_off, v0) : kb.buffer_atomic_add_i32(ds, db, byte_off, v0)};
    if (op == "atomic_min") return {u ? kb.buffer_atomic_min_u32(ds, db, byte_off, v0) : kb.buffer_atomic_min_i32(ds, db, byte_off, v0)};
    if (op == "atomic_max") return {u ? kb.buffer_atomic_max_u32(ds, db, byte_off, v0) : kb.buffer_atomic_max_i32(ds, db, byte_off, v0)};
    if (op == "atomic_exchange") return {u ? kb.buffer_atomic_exch_u32(ds, db, byte_off, v0) : kb.buffer_atomic_exch_i32(ds, db, byte_off, v0)};
    if (op == "atomic_or") return {u ? kb.buffer_atomic_or_u32(ds, db, byte_off, v0) : kb.buffer_atomic_or_i32(ds, db, byte_off, v0)};
    if (op == "atomic_and") return {u ? kb.buffer_atomic_and_u32(ds, db, byte_off, v0) : kb.buffer_atomic_and_i32(ds, db, byte_off, v0)};
    if (op == "atomic_xor") return {u ? kb.buffer_atomic_xor_u32(ds, db, byte_off, v0) : kb.buffer_atomic_xor_i32(ds, db, byte_off, v0)};
    if (op == "atomic_cas") {
        brass::Value* v1 = args[1][0];
        return {u ? kb.buffer_atomic_cas_u32(ds, db, byte_off, v0, v1) : kb.buffer_atomic_cas_i32(ds, db, byte_off, v0, v1)};
    }
    return {v0};
}

ValueList MirBodyLowerer::shared_atomic(const Expr* e, const SharedPlace& p, const std::string& op,
                                        const std::vector<ValueList>& args) {
    (void)e;
    if (!is_gpu) {
        brass::Value* base_ptr = b.build_add(cpu_shared_base, b.build_iconst_i64(p.var->cpu_byte_offset));
        return {cpu_atomic_op(b, to_mir_scalar_type(p.type.scalar), p.type.is_u32(), p.type.is_f32(), base_ptr,
                              b.build_sext_i64(p.word_offset), 4, op, args)};
    }
    brass::Value* addr = p.var->gpu_base;
    const brass::Instruction* def =
        p.word_offset && p.word_offset->is_instruction() ? p.word_offset->defining_instruction() : nullptr;
    if (def && def->opcode() == brass::Opcode::iconst_i32) {
        if (def->imm_i32() != 0) {
            addr = b.build_add(addr, b.build_iconst_i64(static_cast<int64_t>(def->imm_i32()) * 4));
        }
    } else {
        brass::Value* woff = b.build_sext_i64(p.word_offset);
        brass::Value* four = b.build_iconst_i64(4);
        addr = b.build_add(addr, b.build_mul(woff, four));
    }
    const bool u = p.type.is_u32();
    const bool f = p.type.is_f32();
    brass::Value* v0 = args[0][0];
    if (f && (op == "atomic_min" || op == "atomic_max" || (op == "atomic_add" && !p.var->gpu_alloc_f32))) {
        // The variable is i32 words (init_shared_memory), so its words swap
        // as integers (and an add on it is the same loop).
        brass::Value* init_bits = kb.shared_load_i32_indexed(p.var->gpu_base, p.word_offset);
        return {f32_cas_loop(op, v0, init_bits, [&](brass::Value* expected, brass::Value* desired) {
            return kb.atom_shared_cas_i32(addr, expected, desired);
        })};
    }
    if (op == "atomic_add") {
        if (f) return {kb.atom_shared_add_f32(addr, v0)};
        return {u ? kb.atom_shared_add_u32(addr, v0) : kb.atom_shared_add_i32(addr, v0)};
    }
    if (op == "atomic_min") return {u ? kb.atom_shared_min_u32(addr, v0) : kb.atom_shared_min_i32(addr, v0)};
    if (op == "atomic_max") return {u ? kb.atom_shared_max_u32(addr, v0) : kb.atom_shared_max_i32(addr, v0)};
    if (op == "atomic_exchange") {
        if (f) return {kb.atom_shared_exch_f32(addr, v0)};
        return {u ? kb.atom_shared_exch_u32(addr, v0) : kb.atom_shared_exch_i32(addr, v0)};
    }
    if (op == "atomic_or") return {u ? kb.atom_shared_or_u32(addr, v0) : kb.atom_shared_or_i32(addr, v0)};
    if (op == "atomic_and") return {u ? kb.atom_shared_and_u32(addr, v0) : kb.atom_shared_and_i32(addr, v0)};
    if (op == "atomic_xor") return {u ? kb.atom_shared_xor_u32(addr, v0) : kb.atom_shared_xor_i32(addr, v0)};
    if (op == "atomic_cas") {
        brass::Value* v1 = args[1][0];
        return {u ? kb.atom_shared_cas_u32(addr, v0, v1) : kb.atom_shared_cas_i32(addr, v0, v1)};
    }
    return {v0};
}

} // namespace brokernel::detail
