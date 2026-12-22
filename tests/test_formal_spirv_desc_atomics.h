#pragma once

// Descriptor-buffer atomic (32-bit, 64-bit, f32 exch, CAS) and explicit-LOD
// texture sampling (combined & separate sampler across CFG branches) certification
// and surgical SPIR-V binary mutation tests.

#include "brokernel/brokernel.h"

#include <brass/brass.hpp>
#include <brass/target/spirv/spirv_isel.hpp>
#include <brass/verify/proof_bundle.hpp>
#include <spirv/unified1/spirv.hpp>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace brokernel_formal_test_detail {

inline bool mutate_spirv_opcode(std::vector<uint32_t>& words, uint32_t old_op, uint32_t new_op) {
    for (size_t i = 5; i < words.size(); ) {
        const uint32_t wc = words[i] >> 16;
        const uint32_t op = words[i] & 0xFFFFu;
        if (wc == 0 || i + wc > words.size()) return false;
        if (op == old_op) {
            words[i] = (wc << 16) | new_op;
            return true;
        }
        i += wc;
    }
    return false;
}

inline bool mutate_spirv_atomic_const_slot(std::vector<uint32_t>& words, uint32_t target_op,
                                           uint32_t op_slot, uint32_t new_const_val) {
    // Surgically insert a fresh OpConstant (u32) with `new_const_val` right after the
    // existing OpConstant used by `target_op`'s operand `op_slot`, and rewrite ONLY that slot
    // (never mutating shared constants like `0u` used by OpAccessChain!).
    if (words.size() < 5) return false;
    uint32_t target_const_id = 0;
    size_t target_inst_pos = 0;
    for (size_t i = 5; i < words.size(); ) {
        const uint32_t wc = words[i] >> 16;
        const uint32_t op = words[i] & 0xFFFFu;
        if (wc == 0 || i + wc > words.size()) return false;
        if (op == target_op && wc >= 4u + op_slot) {
            target_const_id = words[i + 3u + op_slot];
            target_inst_pos = i;
            break;
        }
        i += wc;
    }
    if (target_const_id == 0) return false;
    uint32_t u32_ty = 0;
    size_t insert_pos = 0;
    for (size_t i = 5; i < words.size(); ) {
        const uint32_t wc = words[i] >> 16;
        const uint32_t op = words[i] & 0xFFFFu;
        if (wc == 0 || i + wc > words.size()) return false;
        if (op == static_cast<uint32_t>(spv::OpConstant) && wc == 4u && words[i + 2] == target_const_id) {
            u32_ty = words[i + 1];
            insert_pos = i + wc;
            break;
        }
        i += wc;
    }
    if (u32_ty == 0 || insert_pos == 0 || insert_pos > target_inst_pos) return false;
    const uint32_t fresh_id = words[3]++;
    const uint32_t new_const[4] = {
        (4u << 16) | static_cast<uint32_t>(spv::OpConstant),
        u32_ty,
        fresh_id,
        new_const_val
    };
    words.insert(words.begin() + static_cast<std::ptrdiff_t>(insert_pos), new_const, new_const + 4);
    words[target_inst_pos + 4u + 3u + op_slot] = fresh_id;
    return true;
}

inline bool mutate_spirv_cas_swap_val_cmp(std::vector<uint32_t>& words) {
    // OpAtomicCompareExchange: [wc|op, res_ty, res_id, ptr, scope, eq_sem, neq_sem, val, cmp]
    for (size_t i = 5; i < words.size(); ) {
        const uint32_t wc = words[i] >> 16;
        const uint32_t op = words[i] & 0xFFFFu;
        if (wc == 0 || i + wc > words.size()) return false;
        if (op == static_cast<uint32_t>(spv::OpAtomicCompareExchange) && wc == 9u) {
            const uint32_t tmp = words[i + 7];
            words[i + 7] = words[i + 8];
            words[i + 8] = tmp;
            return true;
        }
        i += wc;
    }
    return false;
}

inline bool mutate_spirv_downgrade_atomic_or_to_nonatomic(std::vector<uint32_t>& words) {
    // Surgically replace OpAtomicOr(res_ty, res_id, ptr, scope, sem, val) with:
    //   OpLoad(res_ty, res_id, ptr)
    //   OpBitwiseOr(res_ty, fresh_or_id, res_id, val)
    //   OpStore(ptr, fresh_or_id)
    // This produces IDENTICAL single-thread global memory (gmem_diff == 0), so ONLY
    // `atom_diff` catches this non-atomic downgrade!
    if (words.size() < 5) return false;
    for (size_t i = 5; i < words.size(); ) {
        const uint32_t wc = words[i] >> 16;
        const uint32_t op = words[i] & 0xFFFFu;
        if (wc == 0 || i + wc > words.size()) return false;
        if (op == static_cast<uint32_t>(spv::OpAtomicOr) && wc == 7u) {
            const uint32_t res_ty = words[i + 1];
            const uint32_t res_id = words[i + 2];
            const uint32_t ptr_id = words[i + 3];
            const uint32_t val_id = words[i + 6];
            const uint32_t fresh_or_id = words[3]++;
            const std::vector<uint32_t> repl = {
                (4u << 16) | static_cast<uint32_t>(spv::OpLoad), res_ty, res_id, ptr_id,
                (5u << 16) | static_cast<uint32_t>(spv::OpBitwiseOr), res_ty, fresh_or_id, res_id, val_id,
                (3u << 16) | static_cast<uint32_t>(spv::OpStore), ptr_id, fresh_or_id
            };
            words.erase(words.begin() + static_cast<std::ptrdiff_t>(i),
                        words.begin() + static_cast<std::ptrdiff_t>(i + wc));
            words.insert(words.begin() + static_cast<std::ptrdiff_t>(i), repl.begin(), repl.end());
            return true;
        }
        i += wc;
    }
    return false;
}

inline bool mutate_spirv_sample_lod_mask(std::vector<uint32_t>& words, uint32_t new_mask) {
    // OpImageSampleExplicitLod: [wc|op, res_type, res_id, sampled_img, coord, img_ops_mask, lod]
    for (size_t i = 5; i < words.size(); ) {
        const uint32_t wc = words[i] >> 16;
        const uint32_t op = words[i] & 0xFFFFu;
        if (wc == 0 || i + wc > words.size()) return false;
        if (op == static_cast<uint32_t>(spv::OpImageSampleExplicitLod) && wc >= 7u) {
            words[i + 5] = new_mask;
            return true;
        }
        i += wc;
    }
    return false;
}

inline bool mutate_spirv_binding_for_desc(std::vector<uint32_t>& words, uint32_t old_bind, uint32_t new_bind) {
    // OpDecorate = 71: [4|71, target_id, Binding(33), binding_num]
    for (size_t i = 5; i < words.size(); ) {
        const uint32_t wc = words[i] >> 16;
        const uint32_t op = words[i] & 0xFFFFu;
        if (wc == 0 || i + wc > words.size()) return false;
        if (op == static_cast<uint32_t>(spv::OpDecorate) && wc == 4u &&
            words[i + 2] == static_cast<uint32_t>(spv::DecorationBinding) &&
            words[i + 3] == old_bind) {
            words[i + 3] = new_bind;
            return true;
        }
        i += wc;
    }
    return false;
}

}  // namespace brokernel_formal_test_detail

static void test_descriptor_atomics_and_sample_lod_certification_and_mutations() {
    using namespace brokernel;
    using namespace brokernel_formal_test_detail;

    const char* src = R"(
        struct AtomPush {
            n: u32,
            mask: u32,
            lod: f32,
            flag: u32,
        }

        @binding(0, 0) var atoms: buffer<u32>;
        @binding(0, 1) var tex2d: sampler2d<vec4<f32>>;
        @binding(0, 2) var tex3d: sampler3d<vec4<f32>>;
        @binding(0, 3) var out_f32: buffer<f32>;
        @binding(0, 4) var atoms_i64: buffer<i64>;
        @binding(0, 5) var atoms_i32: buffer<i32>;
        @binding(1, 0) var sep_tex: texture2d<vec4<f32>>;
        @binding(1, 7) var sep_samp: sampler;

        @compute @workgroup_size(64, 1, 1)
        fn desc_atomics_all(u: AtomPush) {
            let i = global_id().x as u32;
            if (i >= u.n) { return; }
            let a0 = atoms.atomic_add(i, 1u);
            let a1 = atoms.atomic_or(i, u.mask);
            let a2 = atoms.atomic_and(i, u.mask | 1u);
            let a3 = atoms.atomic_xor(i, 3u);
            let a4 = atoms.atomic_min(i, 100u);
            let a5 = atoms.atomic_max(i, 5u);
            let a6 = atoms.atomic_exchange(i, a0 ^ a1 ^ a2 ^ a3 ^ a4 ^ a5);
            let a7 = atoms.atomic_cas(i, 0u, u.mask | 2u);
            atoms[i + u.n] = a6 ^ a7;
        }

        @compute @workgroup_size(64, 1, 1)
        fn desc_atomic_or_only(u: AtomPush) {
            let i = global_id().x as u32;
            if (i >= u.n) { return; }
            atoms.atomic_or(i, u.mask);
        }

        @compute @workgroup_size(64, 1, 1)
        fn desc_atomic_cas_only(u: AtomPush) {
            let i = global_id().x as u32;
            if (i >= u.n) { return; }
            let prev = atoms.atomic_cas(i, 11u, u.mask);
            atoms[i + u.n] = prev;
        }

        @compute @workgroup_size(64, 1, 1)
        fn desc_atomic_i64_and_i32(u: AtomPush) {
            let i = global_id().x as u32;
            if (i >= u.n) { return; }
            let p64 = atoms_i64.atomic_add(i, 1i64);
            let q64 = atoms_i64.atomic_or(i, 4i64);
            let c64 = atoms_i64.atomic_cas(i, p64, q64);
            atoms_i64[i + u.n] = c64;
            let pi = atoms_i32.atomic_min(i, -5);
            let pj = atoms_i32.atomic_max(i, 5);
            let pe = atoms_i32.atomic_exchange(i, pi + pj);
            atoms_i32[i + u.n] = pe;
        }

        @compute @workgroup_size(64, 1, 1)
        fn desc_sample_lod_2d_3d(u: AtomPush) {
            let i = global_id().x as u32;
            if (i >= u.n) { return; }
            let fx = (i as f32) * 0.01;
            let s2 = tex2d.sample_lod(vec2<f32>(fx, 0.5), u.lod);
            let s3 = tex3d.sample_lod(vec3<f32>(fx, 0.5, 0.25), u.lod);
            out_f32[i] = s2.x + s3.y;
        }

        @compute @workgroup_size(64, 1, 1)
        fn desc_sample_lod_separate_branch(u: AtomPush) {
            let i = global_id().x as u32;
            if (i >= u.n) { return; }
            let fx = (i as f32) * 0.01;
            var acc: f32 = 0.0;
            if (u.flag != 0u) {
                let s = sep_tex.sample_lod(sep_samp, vec2<f32>(fx, 0.25), u.lod);
                acc = s.x + s.z;
            }
            out_f32[i] = acc;
        }
    )";

    CompileOptions opts;
    opts.compile_cpu = false;
    opts.emit_spirv = true;
    opts.local_size_spec_constants = false;

    auto res = compile_source(src, "desc_atom_sample.bk", opts);
    if (!res.ok) std::fprintf(stderr, "compile err: %s\n", res.error_message().c_str());
    CHECK(res.ok);

    // 1. Positive certification for 32-bit/64-bit/signed/CAS atomics and combined/separate sample_lod.
    for (const char* name : {"desc_atomics_all", "desc_atomic_or_only", "desc_atomic_cas_only",
                             "desc_atomic_i64_and_i32", "desc_sample_lod_2d_3d",
                             "desc_sample_lod_separate_branch"}) {
        const CompiledKernel* k = res.find_kernel(name);
        CHECK(k != nullptr);
        brass::verify::GpuCertifiedBundle bundle;
        std::string err;
        if (!k->certify_spirv_bundle(bundle, &err)) {
            std::fprintf(stderr, "certify_spirv_bundle(%s) failed: %s\n", name, err.c_str());
            std::abort();
        }
        CHECK(bundle.proven && bundle.spirv_equiv_proven);
    }

    // 2. Surgical SPIR-V mutation tests on atomics (opcode, signedness, scope, semantics, non-atomic downgrade).
    {
        const CompiledKernel* k = res.find_kernel("desc_atomics_all");
        CHECK(k != nullptr);
        const brass::Function* mir_fn = k->gpu_mir_module_->get_function(k->gpu_mir_entry_);
        CHECK(mir_fn != nullptr);
        const auto contract = k->build_gpu_contract(mir_fn);
        const auto popts = k->build_gpu_prover_options(mir_fn);

        // 2a. Mutate OpAtomicOr -> OpAtomicXor -> Sat divergence.
        std::vector<uint32_t> bad_or = k->spirv.words;
        CHECK(mutate_spirv_opcode(bad_or, static_cast<uint32_t>(spv::OpAtomicOr),
                                  static_cast<uint32_t>(spv::OpAtomicXor)));
        auto b_or = brass::verify::issue_gpu_mir_spirv_proof_bundle(*mir_fn, bad_or, contract, popts);
        CHECK(!b_or.proven && !b_or.spirv_equiv_proven);
        CHECK(b_or.diagnostic.find("(Sat)") != std::string::npos);

        // 2b. Mutate OpAtomicUMin -> OpAtomicSMin -> Sat divergence.
        std::vector<uint32_t> bad_min = k->spirv.words;
        CHECK(mutate_spirv_opcode(bad_min, static_cast<uint32_t>(spv::OpAtomicUMin),
                                  static_cast<uint32_t>(spv::OpAtomicSMin)));
        auto b_min = brass::verify::issue_gpu_mir_spirv_proof_bundle(*mir_fn, bad_min, contract, popts);
        CHECK(!b_min.proven && !b_min.spirv_equiv_proven);
        CHECK(b_min.diagnostic.find("(Sat)") != std::string::npos);

        // 2c. Mutate OpAtomicIAdd -> OpAtomicExchange -> Sat divergence.
        std::vector<uint32_t> bad_add = k->spirv.words;
        CHECK(mutate_spirv_opcode(bad_add, static_cast<uint32_t>(spv::OpAtomicIAdd),
                                  static_cast<uint32_t>(spv::OpAtomicExchange)));
        auto b_add = brass::verify::issue_gpu_mir_spirv_proof_bundle(*mir_fn, bad_add, contract, popts);
        CHECK(!b_add.proven && !b_add.spirv_equiv_proven);
        CHECK(b_add.diagnostic.find("(Sat)") != std::string::npos);
    }

    {
        const CompiledKernel* k = res.find_kernel("desc_atomic_or_only");
        CHECK(k != nullptr);
        const brass::Function* mir_fn = k->gpu_mir_module_->get_function(k->gpu_mir_entry_);
        CHECK(mir_fn != nullptr);
        const auto contract = k->build_gpu_contract(mir_fn);
        const auto popts = k->build_gpu_prover_options(mir_fn);

        // 2d. Mutate OpAtomicOr Scope (ScopeDevice -> ScopeWorkgroup) -> caught by atom_diff (Sat).
        std::vector<uint32_t> bad_scope = k->spirv.words;
        CHECK(mutate_spirv_atomic_const_slot(bad_scope, static_cast<uint32_t>(spv::OpAtomicOr), 1u,
                                             static_cast<uint32_t>(spv::ScopeWorkgroup)));
        auto b_scope = brass::verify::issue_gpu_mir_spirv_proof_bundle(*mir_fn, bad_scope, contract, popts);
        CHECK(!b_scope.proven && !b_scope.spirv_equiv_proven);
        CHECK(b_scope.diagnostic.find("(Sat)") != std::string::npos);

        // 2e. Mutate OpAtomicOr MemorySemantics (0 -> 0x00040008u, testing upper half of 32-bit semantics) -> Sat.
        std::vector<uint32_t> bad_sem = k->spirv.words;
        CHECK(mutate_spirv_atomic_const_slot(bad_sem, static_cast<uint32_t>(spv::OpAtomicOr), 2u, 0x00040008u));
        auto b_sem = brass::verify::issue_gpu_mir_spirv_proof_bundle(*mir_fn, bad_sem, contract, popts);
        CHECK(!b_sem.proven && !b_sem.spirv_equiv_proven);
        CHECK(b_sem.diagnostic.find("(Sat)") != std::string::npos);

        // 2f. Non-atomic downgrade: OpAtomicOr -> OpLoad + OpBitwiseOr + OpStore (identical gmem, ONLY atom_diff catches it!).
        std::vector<uint32_t> non_atomic = k->spirv.words;
        CHECK(mutate_spirv_downgrade_atomic_or_to_nonatomic(non_atomic));
        auto b_na = brass::verify::issue_gpu_mir_spirv_proof_bundle(*mir_fn, non_atomic, contract, popts);
        CHECK(!b_na.proven && !b_na.spirv_equiv_proven);
        CHECK(b_na.diagnostic.find("(Sat)") != std::string::npos);
    }

    // 3. Surgical SPIR-V mutation tests on OpAtomicCompareExchange (operand swap + Unequal semantics upper 32 bits).
    {
        const CompiledKernel* k = res.find_kernel("desc_atomic_cas_only");
        CHECK(k != nullptr);
        const brass::Function* mir_fn = k->gpu_mir_module_->get_function(k->gpu_mir_entry_);
        CHECK(mir_fn != nullptr);
        const auto contract = k->build_gpu_contract(mir_fn);
        const auto popts = k->build_gpu_prover_options(mir_fn);

        // 3a. Swap Value <-> Comparator operands in OpAtomicCompareExchange -> Sat divergence.
        std::vector<uint32_t> bad_cas_swap = k->spirv.words;
        CHECK(mutate_spirv_cas_swap_val_cmp(bad_cas_swap));
        auto b_swap = brass::verify::issue_gpu_mir_spirv_proof_bundle(*mir_fn, bad_cas_swap, contract, popts);
        CHECK(!b_swap.proven && !b_swap.spirv_equiv_proven);
        CHECK(b_swap.diagnostic.find("(Sat)") != std::string::npos);

        // 3b. Mutate OpAtomicCompareExchange Unequal semantics (slot 3, upper 32 bits of GpuSymAtomic::semantics) -> Sat.
        std::vector<uint32_t> bad_cas_neq = k->spirv.words;
        CHECK(mutate_spirv_atomic_const_slot(bad_cas_neq, static_cast<uint32_t>(spv::OpAtomicCompareExchange), 3u, 8u));
        auto b_neq = brass::verify::issue_gpu_mir_spirv_proof_bundle(*mir_fn, bad_cas_neq, contract, popts);
        CHECK(!b_neq.proven && !b_neq.spirv_equiv_proven);
        CHECK(b_neq.diagnostic.find("(Sat)") != std::string::npos);
    }

    // 4. Surgical SPIR-V mutation tests on OpImageSampleExplicitLod (combined + separate sampler).
    {
        const CompiledKernel* k = res.find_kernel("desc_sample_lod_2d_3d");
        CHECK(k != nullptr);
        const brass::Function* mir_fn = k->gpu_mir_module_->get_function(k->gpu_mir_entry_);
        CHECK(mir_fn != nullptr);
        const auto contract = k->build_gpu_contract(mir_fn);
        const auto popts = k->build_gpu_prover_options(mir_fn);

        std::vector<uint32_t> bad_tbind = k->spirv.words;
        CHECK(mutate_spirv_binding_for_desc(bad_tbind, 1u, 7u));
        auto b_tbind = brass::verify::issue_gpu_mir_spirv_proof_bundle(*mir_fn, bad_tbind, contract, popts);
        CHECK(!b_tbind.proven && !b_tbind.spirv_equiv_proven);
        CHECK(b_tbind.diagnostic.find("(Sat)") != std::string::npos);

        std::vector<uint32_t> bad_mask = k->spirv.words;
        CHECK(mutate_spirv_sample_lod_mask(bad_mask, 1u));
        auto b_mask = brass::verify::issue_gpu_mir_spirv_proof_bundle(*mir_fn, bad_mask, contract, popts);
        CHECK(!b_mask.proven && !b_mask.spirv_equiv_proven);
    }

    {
        const CompiledKernel* k = res.find_kernel("desc_sample_lod_separate_branch");
        CHECK(k != nullptr);
        const brass::Function* mir_fn = k->gpu_mir_module_->get_function(k->gpu_mir_entry_);
        CHECK(mir_fn != nullptr);
        const auto contract = k->build_gpu_contract(mir_fn);
        const auto popts = k->build_gpu_prover_options(mir_fn);

        // Mutate separate sampler binding (7 -> 9) -> Sat divergence.
        std::vector<uint32_t> bad_sbind = k->spirv.words;
        CHECK(mutate_spirv_binding_for_desc(bad_sbind, 7u, 9u));
        auto b_sbind = brass::verify::issue_gpu_mir_spirv_proof_bundle(*mir_fn, bad_sbind, contract, popts);
        CHECK(!b_sbind.proven && !b_sbind.spirv_equiv_proven);
        CHECK(b_sbind.diagnostic.find("(Sat)") != std::string::npos);
    }

    // 5. Direct Brass MIR -> SPIR-V certification for `spirv_buffer_atomic_exch_f32` (OpBitcast round-trip).
    {
        brass::Module mod("desc_exch_f32");
        brass::Function* fn = mod.create_function("exch_f32_kernel", brass::Type::void_type(), {brass::Type::f32()});
        brass::Builder b(*fn);
        brass::BasicBlock* entry = b.append_block("entry");
        brass::Value* p0 = b.add_block_param(entry, brass::Type::f32());
        b.position_at_end(entry);
        brass::Value* c0 = b.build_iconst_i32(0);
        brass::Value* c1 = b.build_iconst_i32(1);
        brass::Value* tid = b.build_call("ptx_tid_x", brass::Type::i32());
        brass::Value* byte_off = b.build_shl(tid, b.build_iconst_i32(2));
        brass::Value* prev = b.build_call("spirv_buffer_atomic_exch_f32", brass::Type::f32(),
                                          {c0, c0, c1, byte_off, p0});
        b.build_call("spirv_buffer_store", brass::Type::void_type(), {c0, c1, c1, byte_off, prev});
        b.build_ret_void();

        brass::target::SpirvOptions sopts;
        sopts.stage = brass::target::SpirvStage::Compute;
        sopts.local_size_x = 64;
        sopts.local_size_y = 1;
        sopts.local_size_z = 1;
        sopts.local_size_spec_constants = false;
        std::vector<uint32_t> spv_words = brass::target::SpirvTarget::emit_function(*fn, sopts);

        brass::verify::GpuKernelContract contract;
        contract.local_size_x = 64;
        contract.local_size_y = 1;
        contract.local_size_z = 1;
        auto popts = contract.to_prover_options(4, 4000);
        auto b_f32 = brass::verify::issue_gpu_mir_spirv_proof_bundle(*fn, spv_words, contract, popts);
        CHECK(b_f32.proven && b_f32.spirv_equiv_proven);

        // Mutating OpAtomicExchange scope -> ScopeWorkgroup must fail with Sat.
        std::vector<uint32_t> bad_f32 = spv_words;
        CHECK(mutate_spirv_atomic_const_slot(bad_f32, static_cast<uint32_t>(spv::OpAtomicExchange), 1u,
                                             static_cast<uint32_t>(spv::ScopeWorkgroup)));
        auto b_f32_bad = brass::verify::issue_gpu_mir_spirv_proof_bundle(*fn, bad_f32, contract, popts);
        CHECK(!b_f32_bad.proven && !b_f32_bad.spirv_equiv_proven);
        CHECK(b_f32_bad.diagnostic.find("(Sat)") != std::string::npos);
    }

    std::printf("PASS test_descriptor_atomics_and_sample_lod_certification_and_mutations\n");
}
