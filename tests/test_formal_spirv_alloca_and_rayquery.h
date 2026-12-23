#pragma once
#include <spirv/unified1/spirv.hpp>

// M44 tests: local `alloca` stack arrays (with private bounds proofs) and
// `SPV_KHR_ray_query` (accel_struct, init, proceed, confirm, getters, and
// surgical SPIR-V mutations + forged certificate rejection).

static bool mutate_spirv_opcode(
    std::vector<uint32_t>& words,
    uint16_t from_op,
    uint16_t to_op) {
    size_t i = 5;
    while (i < words.size()) {
        uint32_t wc = words[i] >> 16;
        uint16_t op = static_cast<uint16_t>(words[i] & 0xFFFFu);
        if (wc == 0 || i + wc > words.size()) break;
        if (op == from_op) {
            words[i] = (wc << 16) | to_op;
            return true;
        }
        i += wc;
    }
    return false;
}

static bool mutate_spirv_rq_get_t_swap_kind(std::vector<uint32_t>& words) {
    // Find OpConstant u32 0 (Candidate) and OpConstant u32 1 (Committed) IDs,
    // then swap the Intersection operand (operand index 3) of OpRayQueryGetIntersectionTKHR.
    uint32_t id_cand = 0, id_comm = 0;
    uint32_t u32_ty = 0;
    size_t i = 5;
    while (i < words.size()) {
        uint32_t wc = words[i] >> 16;
        uint16_t op = static_cast<uint16_t>(words[i] & 0xFFFFu);
        if (wc == 0 || i + wc > words.size()) break;
        if (op == static_cast<uint16_t>(spv::OpTypeInt) && wc == 4u && words[i + 2] == 32u && words[i + 3] == 0u) {
            u32_ty = words[i + 1];
        } else if (op == static_cast<uint16_t>(spv::OpConstant) && wc == 4u && words[i + 1] == u32_ty) {
            if (words[i + 3] == 0u && id_cand == 0u) id_cand = words[i + 2];
            if (words[i + 3] == 1u && id_comm == 0u) id_comm = words[i + 2];
        }
        i += wc;
    }
    if (id_cand == 0u || id_comm == 0u) return false;
    i = 5;
    while (i < words.size()) {
        uint32_t wc = words[i] >> 16;
        uint16_t op = static_cast<uint16_t>(words[i] & 0xFFFFu);
        if (wc == 0 || i + wc > words.size()) break;
        if (op == static_cast<uint16_t>(spv::OpRayQueryGetIntersectionTKHR) && wc == 5u && words[i + 4] == id_comm) {
            words[i + 4] = id_cand;
            return true;
        }
        i += wc;
    }
    return false;
}

static void test_alloca_and_ray_query_certification_and_mutations() {
    // 1. Local `alloca` stack arrays: positive + OOB rejection + SPIR-V mutation rejection.
    {
        const char* src = R"(
            @binding(0, 0) var in_buf: read_buffer<f32>;
            @binding(0, 1) var out_buf: buffer<f32>;

            struct Push { count: u32, idx: i32 }

            @compute @workgroup_size(64, 1, 1)
            fn local_arr_ok(u: Push) {
                let tid = global_id_x() as u32;
                if tid >= u.count { return; }
                let b = (tid * 4u) as i32;
                var w: array<f32, 4>;
                w[0] = in_buf[b];
                w[1] = in_buf[b + 1];
                w[2] = in_buf[b + 2];
                w[3] = in_buf[b + 3];
                var acc: f32 = 0.0;
                for (var k: i32 = 0; k < 4; k += 1) {
                    acc += w[k];
                }
                out_buf[tid as i32] = acc;
            }

            @compute @workgroup_size(64, 1, 1)
            fn local_arr_dyn(u: Push) {
                let tid = global_id_x() as u32;
                if tid >= u.count { return; }
                var w: array<f32, 4>;
                w[0] = 1.0; w[1] = 2.0; w[2] = 3.0; w[3] = 4.0;
                // brokernel clamps dynamic index into [0, 3]; prover certifies local_bounds + MIR<->SPIR-V!
                out_buf[tid as i32] = w[u.idx];
            }
        )";
        CompileOptions opts;
        opts.compile_cpu = false;
        opts.emit_spirv = true;
        opts.local_size_spec_constants = false;
        auto res = compile_source(src, "local_alloca_test.bk", opts);
        if (!res.ok) std::fprintf(stderr, "compile err: %s\n", res.error_message().c_str());
        CHECK(res.ok);

        const CompiledKernel* k_ok = res.find_kernel("local_arr_ok");
        CHECK(k_ok != nullptr);
        brass::verify::GpuCertifiedBundle b_ok;
        std::string err;
        if (!k_ok->certify_spirv_bundle(b_ok, &err)) {
            std::fprintf(stderr, "certify_spirv_bundle(local_arr_ok) failed: %s\n", err.c_str());
            std::abort();
        }
        CHECK(b_ok.proven && b_ok.spirv_equiv_proven);

        // Clamped dynamic local array access certifies cleanly (both local_bounds & MIR<->SPIR-V).
        const CompiledKernel* k_dyn = res.find_kernel("local_arr_dyn");
        CHECK(k_dyn != nullptr);
        brass::verify::GpuCertifiedBundle b_dyn;
        if (!k_dyn->certify_spirv_bundle(b_dyn, &err)) {
            std::fprintf(stderr, "certify_spirv_bundle(local_arr_dyn) failed: %s\n", err.c_str());
            std::abort();
        }
        CHECK(b_dyn.proven && b_dyn.spirv_equiv_proven);

        // Negative: shrinking SPIR-V OpTypeArray length constant 4 -> 2 MUST trigger spirv.access[*].local_bounds!
        {
            const brass::Function* mir_fn = k_ok->gpu_mir_module_->get_function(k_ok->gpu_mir_entry_);
            CHECK(mir_fn != nullptr);
            const auto contract = k_ok->build_gpu_contract(mir_fn);
            const auto popts = k_ok->build_gpu_prover_options(mir_fn);
            std::vector<uint32_t> bad_len = k_ok->spirv.words;
            // Find the OpTypeArray length constant ID for the Function local array and mutate 4 -> 2.
            uint32_t arr_len_id = 0;
            for (size_t i = 5; i < bad_len.size(); ) {
                uint32_t wc = bad_len[i] >> 16;
                uint16_t op = static_cast<uint16_t>(bad_len[i] & 0xFFFFu);
                if (wc == 0 || i + wc > bad_len.size()) break;
                if (op == 28u /* OpTypeArray */ && wc == 4u) {
                    arr_len_id = bad_len[i + 3];
                    break;
                }
                i += wc;
            }
            CHECK(arr_len_id != 0u);
            bool shrunk = false;
            for (size_t i = 5; i < bad_len.size(); ) {
                uint32_t wc = bad_len[i] >> 16;
                uint16_t op = static_cast<uint16_t>(bad_len[i] & 0xFFFFu);
                if (wc == 0 || i + wc > bad_len.size()) break;
                if (op == 43u /* OpConstant */ && wc == 4u && bad_len[i + 2] == arr_len_id && bad_len[i + 3] == 4u) {
                    bad_len[i + 3] = 2u;
                    shrunk = true;
                    break;
                }
                i += wc;
            }
            CHECK(shrunk);
            auto b_oob = brass::verify::issue_gpu_mir_spirv_proof_bundle(*mir_fn, bad_len, contract, popts);
            CHECK(!b_oob.proven && !b_oob.spirv_equiv_proven);
            CHECK(b_oob.diagnostic.find("local_bounds") != std::string::npos);
            std::string verr;
            CHECK(!brass::verify::verify_gpu_mir_spirv_proof_bundle(*mir_fn, b_ok, bad_len, contract, popts, &verr));
        }

        // Negative: raw MIR OOB local alloca load (offset 16 on 16-byte alloca) MUST fail MIR local_bounds!
        {
            brass::Module oob_mod("mir_local_oob");
            brass::Function* ofn = oob_mod.create_function("oob_local", brass::Type::void_type(), {});
            brass::Builder ob;
            ob.set_function(ofn);
            brass::BasicBlock* e = ob.append_block("entry");
            ob.position_at_end(e);
            brass::Value* slot = ob.build_alloca(16, 4);
            ob.build_store(brass::Type::i32(), slot, 16, ob.build_iconst_i32(7));
            ob.build_ret_void();
            ofn->rebuild_cfg_predecessors();
            brass::verify::GpuKernelContract oc;
            oc.local_size_x = 1; oc.local_size_y = 1; oc.local_size_z = 1;
            auto oopts = oc.to_prover_options(4, 5000);
            auto b_mir_oob = brass::verify::issue_gpu_mir_proof_bundle(*ofn, {}, oc, oopts);
            CHECK(!b_mir_oob.proven);
            CHECK(b_mir_oob.diagnostic.find("local_bounds") != std::string::npos);
        }

        // Regression C1: conditional local slot write followed by OOB global buffer index when untaken MUST fail!
        {
            brass::Module c1_mod("mir_local_c1");
            brass::Function* fn = c1_mod.create_function(
                "c1_uninit_branch", brass::Type::void_type(), {brass::Type::ptr(), brass::Type::i32()});
            brass::Builder cb;
            cb.set_function(fn);
            brass::BasicBlock* entry = cb.append_block("entry");
            brass::Value* out_p = cb.add_block_param(entry, brass::Type::ptr());
            brass::Value* flag = cb.add_block_param(entry, brass::Type::i32());
            brass::BasicBlock* b_then = cb.append_block("then");
            brass::BasicBlock* b_merge = cb.append_block("merge");
            cb.position_at_end(entry);
            brass::Value* slot = cb.build_alloca(16, 4);
            brass::Value* cond = cb.build_eq(flag, cb.build_iconst_i32(1));
            cb.build_br_if(cond, b_then, b_merge);
            cb.position_at_end(b_then);
            cb.build_store(brass::Type::i32(), slot, 0, cb.build_iconst_i32(0));
            cb.build_br(b_merge);
            cb.position_at_end(b_merge);
            brass::Value* idx = cb.build_load(brass::Type::i32(), slot, 0);
            cb.build_store_indexed(brass::Type::i32(), out_p, idx, 4, 0, cb.build_iconst_i32(1));
            cb.build_ret_void();
            fn->rebuild_cfg_predecessors();
            brass::verify::GpuKernelContract cc;
            cc.local_size_x = 1; cc.local_size_y = 1; cc.local_size_z = 1;
            brass::verify::GpuBufferSpec bs;
            bs.param_index = 0; bs.static_byte_size = 16; bs.elem_bytes = 4; bs.base_alignment = 4;
            cc.buffers.push_back(bs);
            auto b_c1 = brass::verify::issue_gpu_mir_proof_bundle(*fn, {}, cc, cc.to_prover_options(4, 5000));
            CHECK(!b_c1.proven);
        }

        // Regression C2: overlapping sub-word local store invalidates stale word slot (must catch OOB index)!
        {
            brass::Module c2_mod("mir_local_c2");
            brass::Function* fn = c2_mod.create_function(
                "c2_subword_overlap", brass::Type::void_type(), {brass::Type::ptr()});
            brass::Builder cb;
            cb.set_function(fn);
            brass::BasicBlock* entry = cb.append_block("entry");
            brass::Value* out_p = cb.add_block_param(entry, brass::Type::ptr());
            cb.position_at_end(entry);
            brass::Value* slot = cb.build_alloca(8, 4);
            cb.build_store(brass::Type::i32(), slot, 0, cb.build_iconst_i32(0));
            cb.build_store(brass::Type::i8(), slot, 1, cb.build_trunc_i8(cb.build_iconst_i32(255)));
            brass::Value* idx = cb.build_load(brass::Type::i32(), slot, 0);
            cb.build_store_indexed(brass::Type::i32(), out_p, idx, 4, 0, cb.build_iconst_i32(1));
            cb.build_ret_void();
            fn->rebuild_cfg_predecessors();
            brass::verify::GpuKernelContract cc;
            cc.local_size_x = 1; cc.local_size_y = 1; cc.local_size_z = 1;
            brass::verify::GpuBufferSpec bs;
            bs.param_index = 0; bs.static_byte_size = 16; bs.elem_bytes = 4; bs.base_alignment = 4;
            cc.buffers.push_back(bs);
            auto b_c2 = brass::verify::issue_gpu_mir_proof_bundle(*fn, {}, cc, cc.to_prover_options(4, 5000));
            CHECK(!b_c2.proven);
        }

        // Mutating output buffer binding on local_arr_ok MUST fail certification and reject forged cert.
        const brass::Function* mir_fn = k_ok->gpu_mir_module_->get_function(k_ok->gpu_mir_entry_);
        CHECK(mir_fn != nullptr);
        const auto contract = k_ok->build_gpu_contract(mir_fn);
        const auto popts = k_ok->build_gpu_prover_options(mir_fn);
        std::vector<uint32_t> bad_spv = k_ok->spirv.words;
        CHECK(mutate_spirv_binding(bad_spv, 1u, 7u));
        auto b_mut = brass::verify::issue_gpu_mir_spirv_proof_bundle(*mir_fn, bad_spv, contract, popts);
        CHECK(!b_mut.proven && !b_mut.spirv_equiv_proven);
        std::string verr;
        CHECK(!brass::verify::verify_gpu_mir_spirv_proof_bundle(*mir_fn, b_ok, bad_spv, contract, popts, &verr));
    }

    // 2. SPV_KHR_ray_query: positive certification + 3 surgical SPIR-V mutations + forged cert rejection.
    {
        const char* src = R"(
            import std::ray::*;

            @binding(0, 0) var scene_tlas: accel_struct;
            @binding(0, 1) var rays: read_buffer<vec4<f32>>;
            @binding(0, 2) var hits: buffer<vec4<f32>>;

            struct RqPush { count: u32, mask: u32 }

            @kernel @workgroup_size(64, 1, 1)
            fn rq_single_step(u: RqPush) {
                let tid = global_id_x() as u32;
                if tid >= u.count { return; }
                let rb = (tid * 2u) as i32;
                let r0 = rays[rb];
                let r1 = rays[rb + 1];
                let rq = ray_query();
                rq.init(scene_tlas, RAY_FLAG_NONE, u.mask, r0.xyz, r0.w, r1.xyz, r1.w);
                if rq.proceed() {
                    if rq.candidate_type() == CANDIDATE_TRIANGLE {
                        rq.confirm();
                    } else {
                        rq.terminate();
                    }
                }
                let ctype = rq.committed_type();
                let t = rq.committed_t();
                let bary = rq.committed_barycentrics();
                let col0 = rq.committed_object_to_world_col(0);
                let ff = rq.committed_front_face() ? 1.0 : 0.0;
                hits[rb] = vec4<f32>(t, bary.x, bary.y, ff);
                hits[rb + 1] = vec4<f32>(col0.x, col0.y, col0.z, bitcast<f32>(ctype));
            }
        )";
        CompileOptions opts;
        opts.compile_cpu = false;
        opts.emit_spirv = true;
        opts.local_size_spec_constants = false;
        auto res = compile_source(src, "ray_query_test.bk", opts);
        if (!res.ok) std::fprintf(stderr, "compile err: %s\n", res.error_message().c_str());
        CHECK(res.ok);

        const CompiledKernel* k = res.find_kernel("rq_single_step");
        CHECK(k != nullptr);
        brass::verify::GpuCertifiedBundle b_good;
        std::string err;
        if (!k->certify_spirv_bundle(b_good, &err)) {
            std::fprintf(stderr, "certify_spirv_bundle(rq_single_step) failed: %s\n", err.c_str());
            std::abort();
        }
        CHECK(b_good.proven && b_good.spirv_equiv_proven);

        const brass::Function* mir_fn = k->gpu_mir_module_->get_function(k->gpu_mir_entry_);
        CHECK(mir_fn != nullptr);
        const auto contract = k->build_gpu_contract(mir_fn);
        const auto popts = k->build_gpu_prover_options(mir_fn);
        std::string verr;

        // 2a. Swap OpRayQueryConfirmIntersectionKHR -> OpRayQueryTerminateKHR
        std::vector<uint32_t> bad_confirm = k->spirv.words;
        CHECK(mutate_spirv_opcode(bad_confirm,
                                  static_cast<uint16_t>(spv::OpRayQueryConfirmIntersectionKHR),
                                  static_cast<uint16_t>(spv::OpRayQueryTerminateKHR)));
        auto b_c = brass::verify::issue_gpu_mir_spirv_proof_bundle(*mir_fn, bad_confirm, contract, popts);
        CHECK(!b_c.proven && !b_c.spirv_equiv_proven);
        CHECK(b_c.diagnostic.find("(Sat)") != std::string::npos);
        CHECK(!brass::verify::verify_gpu_mir_spirv_proof_bundle(*mir_fn, b_good, bad_confirm, contract, popts, &verr));

        // 2b. Swap Committed (1) -> Candidate (0) on OpRayQueryGetIntersectionTKHR (6018)
        std::vector<uint32_t> bad_kind = k->spirv.words;
        CHECK(mutate_spirv_rq_get_t_swap_kind(bad_kind));
        auto b_k = brass::verify::issue_gpu_mir_spirv_proof_bundle(*mir_fn, bad_kind, contract, popts);
        CHECK(!b_k.proven && !b_k.spirv_equiv_proven);
        CHECK(b_k.diagnostic.find("(Sat)") != std::string::npos);
        CHECK(!brass::verify::verify_gpu_mir_spirv_proof_bundle(*mir_fn, b_good, bad_kind, contract, popts, &verr));

        // 2c. Mutate accel_struct descriptor binding (binding 0 -> binding 5)
        std::vector<uint32_t> bad_tlas = k->spirv.words;
        CHECK(mutate_spirv_binding(bad_tlas, 0u, 5u));
        auto b_t = brass::verify::issue_gpu_mir_spirv_proof_bundle(*mir_fn, bad_tlas, contract, popts);
        CHECK(!b_t.proven && !b_t.spirv_equiv_proven);
        CHECK(b_t.diagnostic.find("(Sat)") != std::string::npos);
        CHECK(!brass::verify::verify_gpu_mir_spirv_proof_bundle(*mir_fn, b_good, bad_tlas, contract, popts, &verr));
    }

    std::printf("PASS test_alloca_and_ray_query_certification_and_mutations\n");
}
