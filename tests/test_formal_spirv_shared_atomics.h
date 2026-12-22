#pragma once

// M41: Shared-memory atomic (or/and/xor/exch/cas/add/min/max) certification,
// constant-trip multi-iteration barrier scan loops, SharedRef::dyn_idx
// wraparound safety, and surgical SPIR-V binary mutation tests.

#include "test_formal_spirv_desc_atomics.h"

static void test_shared_atomics_scan_loops_and_mutations() {
    using namespace brokernel;
    using namespace brokernel_formal_test_detail;

    // 1. Positive certification: all shared-memory atomic ops (add, or, and, xor,
    //    min, max, exchange, cas) + 8-step Hillis-Steele workgroup scan loop +
    //    dynamic scaled shared index (exercising SharedRef::dyn_idx).
    const char* src = R"(
        @binding(0, 0) var inp: read_buffer<u32>;
        @binding(0, 1) var out: buffer<u32>;

        shared var sh: array<u32, 64>;
        shared var scan_buf: array<u32, 256>;

        @compute @workgroup_size(64, 1, 1)
        fn shared_atomics_all() {
            let li = local_index();
            sh[li] = 0u;
            barrier();
            let v = inp[li];
            let idx = ((v >> 2u) & 63u) as i32;
            let a0 = sh.atomic_add(idx, 1u);
            let a1 = sh.atomic_or(idx, v);
            let a2 = sh.atomic_and(idx, v | 1u);
            let a3 = sh.atomic_xor(idx, 0x5Au);
            let a4 = sh.atomic_min(idx, v + 7u);
            let a5 = sh.atomic_max(idx, v + 3u);
            let a6 = sh.atomic_exchange(idx, a0 ^ a1 ^ a2 ^ a3 ^ a4 ^ a5);
            let a7 = sh.atomic_cas(idx, a6, v);
            barrier();
            out[li] = sh[li] ^ a7;
        }

        @compute @workgroup_size(256, 1, 1)
        fn hillis_steele_8step() {
            let li = local_index();
            scan_buf[li] = inp[li];
            for (var s: i32 = 0; s < 8; s += 1) {
                barrier();
                if (((li >> s) & 1) != 0) {
                    scan_buf[li] = scan_buf[li] + scan_buf[((li >> s) << s) - 1];
                }
            }
            barrier();
            out[li] = scan_buf[li];
        }
    )";

    CompileOptions opts;
    opts.compile_cpu = false;
    opts.emit_spirv = true;
    opts.local_size_spec_constants = false;

    auto res = compile_source(src, "formal_shared_atomics_m41.bk", opts);
    if (!res.ok) std::fprintf(stderr, "compile err: %s\n", res.error_message().c_str());
    CHECK(res.ok);

    // 1a. Both valid kernels certify end-to-end with zero-SAT bundle recheck.
    for (const char* kname : {"shared_atomics_all", "hillis_steele_8step"}) {
        const CompiledKernel* k = res.find_kernel(kname);
        CHECK(k != nullptr);
        brass::verify::GpuCertifiedBundle bundle;
        std::string err;
        if (!k->certify_spirv_bundle(bundle, &err)) {
            std::fprintf(stderr, "certify_spirv_bundle(%s) failed: %s\n", kname, err.c_str());
            std::abort();
        }
        CHECK(bundle.proven && bundle.spirv_equiv_proven);
        CHECK(!bundle.vc_records.empty() && !bundle.spirv_equiv_records.empty());
    }

    // 1b. SharedRef::dyn_idx wraparound soundness check on raw Brass MIR:
    //     `idx = 0x40000000 + tid_x` (with `tid_x < 64`) multiplied by 4 in 64-bit MIR
    //     MUST NOT wrap via 32-bit `(idx * 4) >> 2` into `[0, 63]` in emitted SPIR-V!
    {
        brass::Module mir_mod("shared_dyn_idx_oob");
        brass::Function* fn = mir_mod.create_function("oob_wrap_kernel", brass::Type::void_type());
        brass::Builder b(*fn);
        brass::BasicBlock* entry = b.append_block("entry");
        b.position_at_end(entry);
        brass::Value* base = b.build_call("ptx_shared_alloc_i32", brass::Type::ptr(), {b.build_iconst_i32(64)});
        brass::Value* tid = b.build_call("ptx_tid_x", brass::Type::i32(), {});
        brass::Value* bad_idx = b.build_add(tid, b.build_iconst_i32(0x40000000));
        brass::Value* byte_off = b.build_mul(b.build_sext_i64(bad_idx), b.build_iconst_i64(4));
        brass::Value* addr = b.build_add(base, byte_off);
        (void)b.build_call("ptx_atom_shared_or_u32", brass::Type::i32(), {addr, b.build_iconst_i32(1)});
        b.build_ret(nullptr);

        brass::target::SpirvOptions sopts;
        sopts.local_size_x = 64;
        sopts.local_size_spec_constants = false;
        std::vector<uint32_t> spv_words = brass::target::SpirvTarget::emit_function(*fn, sopts);
        CHECK(!spv_words.empty());

        brass::spirv::Module spv_mod;
        std::string perr;
        CHECK(brass::spirv::parse_binary(spv_words, spv_mod, &perr));
        brass::verify::GpuKernelContract contract;
        contract.local_size_x = 64;
        const auto popts = contract.to_prover_options(4, 10000);
        auto mem = brass::verify::verify_spirv_memory_safety(spv_mod, popts);
        CHECK(!mem.is_safe());
        auto bundle = brass::verify::issue_gpu_mir_spirv_proof_bundle(*fn, spv_words, contract, popts);
        CHECK(!bundle.proven);
    }

    // 1c. SharedRef::dyn_idx wraparound check on `ptx_shared_load_f32_from_v4`:
    //     `idx = 0x40000000 + tid_x` scaled by 16 (i32x4) MUST NOT drop top 2 bits
    //     of `dyn_idx` via `(dyn_idx << 2) >> 2` into `[0, 63]`.
    {
        brass::Module mir_mod("shared_v4_dyn_idx_oob");
        brass::Function* fn = mir_mod.create_function("oob_v4_wrap_kernel", brass::Type::void_type());
        brass::Builder b(*fn);
        brass::BasicBlock* entry = b.append_block("entry");
        b.position_at_end(entry);
        brass::Value* base = b.build_call("ptx_shared_alloc_i32x4", brass::Type::ptr(), {b.build_iconst_i32(64)});
        brass::Value* tid = b.build_call("ptx_tid_x", brass::Type::i32(), {});
        brass::Value* bad_idx = b.build_add(tid, b.build_iconst_i32(0x40000000));
        brass::Value* byte_off = b.build_mul(b.build_sext_i64(bad_idx), b.build_iconst_i64(16));
        brass::Value* addr = b.build_add(base, byte_off);
        (void)b.build_call("ptx_shared_load_f32_from_v4", brass::Type::f32(), {addr, b.build_iconst_i32(0)});
        b.build_ret(nullptr);

        brass::target::SpirvOptions sopts;
        sopts.local_size_x = 64;
        sopts.local_size_spec_constants = false;
        std::vector<uint32_t> spv_words = brass::target::SpirvTarget::emit_function(*fn, sopts);
        CHECK(!spv_words.empty());

        brass::spirv::Module spv_mod;
        std::string perr;
        CHECK(brass::spirv::parse_binary(spv_words, spv_mod, &perr));
        brass::verify::GpuKernelContract contract;
        contract.local_size_x = 64;
        const auto popts = contract.to_prover_options(4, 10000);
        auto mem = brass::verify::verify_spirv_memory_safety(spv_mod, popts);
        CHECK(!mem.is_safe());
        auto bundle = brass::verify::issue_gpu_mir_spirv_proof_bundle(*fn, spv_words, contract, popts);
        CHECK(!bundle.proven);
    }

    // 1d. Float shared atomics (`ptx_atom_shared_add_f32` & `ptx_atom_shared_exch_f32`)
    //     certify end-to-end with zero-SAT bundle recheck.
    {
        brass::Module mir_mod("shared_f32_atomics");
        brass::Function* fn = mir_mod.create_function("shared_f32_atomics_kernel", brass::Type::void_type());
        brass::Builder b(*fn);
        brass::BasicBlock* entry = b.append_block("entry");
        b.position_at_end(entry);
        brass::Value* base = b.build_call("ptx_shared_alloc_f32", brass::Type::ptr(), {b.build_iconst_i32(64)});
        brass::Value* tid = b.build_call("ptx_tid_x", brass::Type::i32(), {});
        brass::Value* byte_off = b.build_mul(b.build_zext_i64(tid), b.build_iconst_i64(4));
        brass::Value* addr = b.build_add(base, byte_off);
        brass::Value* one = b.build_fconst_f32(1.0f);
        brass::Value* prev = b.build_call("ptx_atom_shared_add_f32", brass::Type::f32(), {addr, one});
        (void)b.build_call("ptx_atom_shared_exch_f32", brass::Type::f32(), {addr, prev});
        b.build_ret(nullptr);

        brass::target::SpirvOptions sopts;
        sopts.local_size_x = 64;
        sopts.local_size_spec_constants = false;
        std::vector<uint32_t> spv_words = brass::target::SpirvTarget::emit_function(*fn, sopts);
        CHECK(!spv_words.empty());

        brass::verify::GpuKernelContract contract;
        contract.local_size_x = 64;
        const auto popts = contract.to_prover_options(4, 10000);
        auto bundle = brass::verify::issue_gpu_mir_spirv_proof_bundle(*fn, spv_words, contract, popts);
        if (!bundle.proven || !bundle.spirv_equiv_proven) {
            std::fprintf(stderr, "shared_f32_atomics bundle failed: %s\n", bundle.diagnostic.c_str());
            std::abort();
        }
        std::string verr;
        CHECK(brass::verify::verify_gpu_mir_spirv_proof_bundle(*fn, bundle, spv_words, contract, popts, &verr));
    }

    // 2. Surgical SPIR-V binary mutation tests on `shared_atomics_all`:
    {
        const CompiledKernel* k = res.find_kernel("shared_atomics_all");
        CHECK(k != nullptr);
        const brass::Function* mir_fn = k->gpu_mir_module_->get_function(k->gpu_mir_entry_);
        CHECK(mir_fn != nullptr);
        const auto contract = k->build_gpu_contract(mir_fn);
        const auto popts = k->build_gpu_prover_options(mir_fn);

        // 2a. Mutate OpAtomicOr -> OpAtomicAnd: MUST fail MIR<->SPIR-V equivalence!
        {
            std::vector<uint32_t> bad = k->spirv.words;
            CHECK(mutate_spirv_opcode(bad, static_cast<uint32_t>(spv::OpAtomicOr),
                                      static_cast<uint32_t>(spv::OpAtomicAnd)));
            auto b = brass::verify::issue_gpu_mir_spirv_proof_bundle(*mir_fn, bad, contract, popts);
            CHECK(!b.proven && !b.spirv_equiv_proven);
            CHECK(b.diagnostic.find("(Sat)") != std::string::npos);
        }

        // 2b. Mutate OpAtomicXor -> OpAtomicOr: MUST fail MIR<->SPIR-V equivalence!
        {
            std::vector<uint32_t> bad = k->spirv.words;
            CHECK(mutate_spirv_opcode(bad, static_cast<uint32_t>(spv::OpAtomicXor),
                                      static_cast<uint32_t>(spv::OpAtomicOr)));
            auto b = brass::verify::issue_gpu_mir_spirv_proof_bundle(*mir_fn, bad, contract, popts);
            CHECK(!b.proven && !b.spirv_equiv_proven);
            CHECK(b.diagnostic.find("(Sat)") != std::string::npos);
        }

        // 2c. Mutate OpAtomicOr scope from ScopeWorkgroup (2) -> ScopeInvocation (4): MUST fail!
        {
            std::vector<uint32_t> bad = k->spirv.words;
            CHECK(mutate_spirv_atomic_const_slot(
                bad, static_cast<uint32_t>(spv::OpAtomicOr), /*op_slot=*/1u,
                static_cast<uint32_t>(spv::ScopeInvocation)));
            auto b = brass::verify::issue_gpu_mir_spirv_proof_bundle(*mir_fn, bad, contract, popts);
            CHECK(!b.proven && !b.spirv_equiv_proven);
            CHECK(b.diagnostic.find("(Sat)") != std::string::npos);
        }

        // 2d. Mutate OpAtomicOr semantics from None (0) -> AcquireRelease (8): MUST fail!
        {
            std::vector<uint32_t> bad = k->spirv.words;
            CHECK(mutate_spirv_atomic_const_slot(
                bad, static_cast<uint32_t>(spv::OpAtomicOr), /*op_slot=*/2u,
                static_cast<uint32_t>(spv::MemorySemanticsAcquireReleaseMask)));
            auto b = brass::verify::issue_gpu_mir_spirv_proof_bundle(*mir_fn, bad, contract, popts);
            CHECK(!b.proven && !b.spirv_equiv_proven);
            CHECK(b.diagnostic.find("(Sat)") != std::string::npos);
        }

        // 2e. Swap OpAtomicCompareExchange val/cmp operands: MUST fail!
        {
            std::vector<uint32_t> bad = k->spirv.words;
            CHECK(mutate_spirv_cas_swap_val_cmp(bad));
            auto b = brass::verify::issue_gpu_mir_spirv_proof_bundle(*mir_fn, bad, contract, popts);
            CHECK(!b.proven && !b.spirv_equiv_proven);
            CHECK(b.diagnostic.find("(Sat)") != std::string::npos);
        }

        // 2f. Non-atomic downgrade of OpAtomicOr -> OpLoad + OpBitwiseOr + OpStore: MUST fail!
        {
            std::vector<uint32_t> bad = k->spirv.words;
            CHECK(mutate_spirv_downgrade_atomic_or_to_nonatomic(bad));
            auto b = brass::verify::issue_gpu_mir_spirv_proof_bundle(*mir_fn, bad, contract, popts);
            CHECK(!b.proven && !b.spirv_equiv_proven);
            CHECK(b.diagnostic.find("(Sat)") != std::string::npos);
        }
    }

    std::printf("PASS test_shared_atomics_scan_loops_and_mutations\n");
}
