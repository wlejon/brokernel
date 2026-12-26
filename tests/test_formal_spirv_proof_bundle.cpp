// End-to-end formal verification test for .bk GPU kernels -> Brass MIR -> SPIR-V
// binary equivalence + SHA-256 VC-bound LRAT proof-bundle export (`brass-proof-bundle-v1`).

#include "brokernel/brokernel.h"

#include <brass/verify/counterexample_line.hpp>
#include <brass/verify/proof_bundle.hpp>

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace brokernel;

#define CHECK(cond)                                                                                \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "CHECK FAILED (%s:%d): %s\n", __FILE__, __LINE__, #cond);         \
            brass::verify::print_counterexample_line(                                              \
                {"check-failure", #cond, __func__, __FILE__, __LINE__});                           \
            std::abort();                                                                         \
        }                                                                                          \
    } while (0)

static std::string read_text(const std::filesystem::path& p) {
    std::ifstream ifs(p, std::ios::binary);
    CHECK(ifs.is_open());
    std::ostringstream ss;
    ss << ifs.rdbuf();
    return ss.str();
}

static void test_certified_bk_kernels_and_bundle_export() {
    const char* src = R"(
        shared var tile: array<f32, 64>;

        @kernel @grid(1) fn saxpy_1d(g: grid1d, a: read_store<f32, 1>, b: read_store<f32, 1>, out: write_store<f32, 1>, scale: f32) {
            let i: i32 = g.x();
            out[i] = a[i] * scale + b[i];
        }

        @kernel @grid(1) fn branch_clamp_i32(g: grid1d, inp: read_store<i32, 1>, out: write_store<i32, 1>) {
            let i: i32 = g.x();
            let v: i32 = inp[i];
            if v < 0 {
                out[i] = 0;
            } else if v > 255 {
                out[i] = 255;
            } else {
                out[i] = v;
            }
        }

        @kernel @grid(1) fn tile_shared_mix(g: grid1d, inp: read_store<f32, 1>, out: write_store<f32, 1>) {
            let i: i32 = g.x();
            let lid: i32 = i % 64;
            tile[lid] = inp[i];
            workgroup_barrier();
            out[i] = tile[lid] * 0.5 + tile[63 - lid] * 0.5;
        }
    )";

    CompileOptions opts;
    opts.compile_cpu = false;
    opts.emit_spirv = true;
    opts.local_size_spec_constants = false;

    auto res = compile_source(src, "formal_spirv_bundle.bk", opts);
    if (!res.ok) std::fprintf(stderr, "compile err: %s\n", res.error_message().c_str());
    CHECK(res.ok);

    namespace fs = std::filesystem;
    const fs::path bundle_dir = fs::temp_directory_path() / "brokernel_test_formal_spirv_bundle";
    std::error_code ec;
    fs::remove_all(bundle_dir, ec);

    std::vector<brass::verify::ProofBundleEntry> entries;
    const char* kernel_names[] = {"saxpy_1d", "branch_clamp_i32", "tile_shared_mix"};
    for (const char* kname : kernel_names) {
        const CompiledKernel* k = res.find_kernel(kname);
        CHECK(k != nullptr);
        brass::verify::GpuCertifiedBundle bundle;
        std::string err;
        if (!k->certify_spirv_bundle(bundle, &err)) {
            std::fprintf(stderr, "certify_spirv_bundle(%s) failed: %s\n", kname, err.c_str());
            std::abort();
        }
        CHECK(bundle.proven);
        CHECK(bundle.spirv_equiv_proven);
        CHECK(!bundle.vc_records.empty());
        CHECK(!bundle.spirv_equiv_records.empty());

        std::string berr;
        CHECK(brass::verify::export_gpu_certified_bundle(
            bundle_dir.string(), kname, bundle, entries,
            /*require_spirv_equiv=*/true, /*require_lrat=*/false, &berr));

        // Negative 1: flipping a single bit in SPIR-V words must break zero-SAT verification.
        std::vector<uint32_t> tampered_words = k->spirv.words;
        CHECK(!tampered_words.empty());
        tampered_words.back() ^= 1u;
        const brass::Function* mir_fn = k->gpu_mir_module_->get_function(k->gpu_mir_entry_);
        CHECK(mir_fn != nullptr);
        std::string terr;
        CHECK(!brass::verify::verify_gpu_mir_spirv_proof_bundle(
            *mir_fn, bundle, tampered_words, k->build_gpu_contract(mir_fn),
            k->build_gpu_prover_options(mir_fn), &terr));
        CHECK(!terr.empty());

        // Negative 2: tampering vc_bundle_sha256 must fail export_gpu_certified_bundle.
        brass::verify::GpuCertifiedBundle bad_bundle = bundle;
        bad_bundle.vc_bundle_sha256.bytes[0] ^= 0xffu;
        std::vector<brass::verify::ProofBundleEntry> dummy;
        std::string bad_err;
        CHECK(!brass::verify::export_gpu_certified_bundle(
            bundle_dir.string(), kname, bad_bundle, dummy, true, false, &bad_err));
        CHECK(!bad_err.empty());
    }

    std::string merr;
    CHECK(brass::verify::write_proof_bundle_manifest(bundle_dir.string(), entries, &merr));
    const std::string manifest = read_text(bundle_dir / "manifest.json");
    CHECK(manifest.find("\"format\": \"brass-proof-bundle-v1\"") != std::string::npos);
    CHECK(manifest.find("\"stage\": \"gpu_mir_safety\"") != std::string::npos);
    CHECK(manifest.find("\"stage\": \"gpu_mir_to_spirv\"") != std::string::npos);
    CHECK(manifest.find("\"cert_kind\": \"LratSatProof\"") != std::string::npos);

    size_t lrat_files = 0;
    for (const auto& e : entries) {
        if (e.cert_kind == brass::verify::ProofCertificateKind::LratSatProof) {
            CHECK(fs::is_regular_file(bundle_dir / e.cnf_file));
            CHECK(fs::is_regular_file(bundle_dir / e.lrat_file));
            CHECK(e.proof_steps > 0 && e.proof_hints > 0);
            ++lrat_files;
        }
    }
    CHECK(lrat_files >= 3);

    fs::remove_all(bundle_dir, ec);
    std::printf("PASS test_certified_bk_kernels_and_bundle_export (entries=%zu, lrat=%zu)\n",
                entries.size(), lrat_files);
}

static void test_negative_rejections() {
    CompileOptions opts;
    opts.compile_cpu = false;
    opts.emit_spirv = true;
    opts.local_size_spec_constants = false;

    // 1. Divergent workgroup_barrier() inside thread-dependent branch must fail certify_spirv_bundle.
    const char* div_bar_src = R"(
        shared var tile: array<f32, 64>;
        @kernel @grid(1) fn div_bar(g: grid1d, inp: read_store<f32, 1>, out: write_store<f32, 1>) {
            let i: i32 = g.x();
            let lid: i32 = i % 64;
            if lid < 32 {
                tile[lid] = inp[i];
                workgroup_barrier();
            }
            out[i] = tile[lid];
        }
    )";
    auto div_res = compile_source(div_bar_src, "div_bar.bk", opts);
    CHECK(div_res.ok);
    const CompiledKernel* div_k = div_res.find_kernel("div_bar");
    CHECK(div_k != nullptr);
    brass::verify::GpuCertifiedBundle bundle;
    std::string err;
    CHECK(!div_k->certify_spirv_bundle(bundle, &err));
    CHECK(!bundle.proven && !err.empty());

    // 2. Unguarded integer division by zero must fail certify_spirv_bundle (no_div_zero VC).
    const char* div_zero_src = R"(
        @kernel @grid(1) fn div_by_zero(g: grid1d, inp: read_store<i32, 1>, out: write_store<i32, 1>) {
            let i: i32 = g.x();
            let d: i32 = inp[i];
            out[i] = 100 / d;
        }
    )";
    auto dz_res = compile_source(div_zero_src, "div_by_zero.bk", opts);
    CHECK(dz_res.ok);
    const CompiledKernel* dz_k = dz_res.find_kernel("div_by_zero");
    CHECK(dz_k != nullptr);
    err.clear();
    CHECK(!dz_k->certify_spirv_bundle(bundle, &err));
    CHECK(!bundle.proven && !err.empty());

    // 3. Spec-constant workgroup size (default local_size_spec_constants=true) must be rejected.
    const char* ok_src = R"(
        @kernel @grid(1) fn copy_1d(g: grid1d, inp: read_store<f32, 1>, out: write_store<f32, 1>) {
            let i: i32 = g.x();
            out[i] = inp[i];
        }
    )";
    CompileOptions spec_opts;
    spec_opts.compile_cpu = false;
    spec_opts.emit_spirv = true;
    spec_opts.local_size_spec_constants = true;
    auto spec_res = compile_source(ok_src, "spec_const.bk", spec_opts);
    CHECK(spec_res.ok);
    const CompiledKernel* spec_k = spec_res.find_kernel("copy_1d");
    CHECK(spec_k != nullptr);
    err.clear();
    CHECK(!spec_k->certify_spirv_bundle(bundle, &err));
    CHECK(err.find("local_size_spec_constants") != std::string::npos);

    // 4. @cpu kernel must be rejected.
    const char* cpu_src = R"(
        @cpu @kernel fn cpu_only(g: grid1d, out: write_store<f32, 1>) {
            out[g.x()] = 1.0;
        }
    )";
    auto cpu_res = compile_source(cpu_src, "cpu_only.bk", opts);
    CHECK(cpu_res.ok);
    const CompiledKernel* cpu_k = cpu_res.find_kernel("cpu_only");
    CHECK(cpu_k != nullptr);
    err.clear();
    CHECK(!cpu_k->certify_spirv_bundle(bundle, &err));
    CHECK(err.find("@cpu") != std::string::npos);

    // 5. Graphics (@vertex) stage certifies under its Vertex contract, and rejects cross-stage Compute contract.
    const char* vert_src = R"(
        @vertex fn vs_main(vid: i32) -> vec4 {
            return vec4(0.0, 0.0, 0.0, 1.0);
        }
    )";
    auto vert_res = compile_source(vert_src, "vs_only.bk", opts);
    CHECK(vert_res.ok);
    const CompiledKernel* vert_k = vert_res.find_kernel("vs_main");
    CHECK(vert_k != nullptr && vert_k->stage == Stage::Vertex);
    err.clear();
    CHECK(vert_k->certify_spirv_bundle(bundle, &err));
    CHECK(bundle.proven && bundle.spirv_equiv_proven);
    {
        const brass::Function* vfn = vert_k->gpu_mir_module_->get_function(vert_k->gpu_mir_entry_);
        CHECK(vfn != nullptr);
        auto bad_contract = vert_k->build_gpu_contract(vfn);
        bad_contract.stage = brass::verify::GpuShaderStage::Compute;
        const auto vpopts = vert_k->build_gpu_prover_options(vfn);
        auto bad_b = brass::verify::issue_gpu_mir_spirv_proof_bundle(*vfn, vert_k->spirv.words, bad_contract, vpopts);
        CHECK(!bad_b.proven && !bad_b.spirv_equiv_proven);
        CHECK(bad_b.diagnostic.find("ExecutionModel") != std::string::npos);
    }

    // 6. Unconditional require_lrat=true rejection + digest/receipt forgery checks on export_gpu_certified_bundle.
    auto ok_res = compile_source(ok_src, "ok_copy.bk", opts);
    CHECK(ok_res.ok);
    const CompiledKernel* ok_k = ok_res.find_kernel("copy_1d");
    CHECK(ok_k != nullptr && ok_k->certify_spirv_bundle(bundle, &err));
    bool has_cf = false;
    for (const auto& r : bundle.vc_records) {
        if (r.cert_kind == brass::verify::ProofCertificateKind::ConstantFalse) has_cf = true;
    }
    for (const auto& r : bundle.spirv_equiv_records) {
        if (r.cert_kind == brass::verify::ProofCertificateKind::ConstantFalse) has_cf = true;
    }
    CHECK(has_cf);
    const std::string scratch = (std::filesystem::temp_directory_path() / "brokernel_neg_export").string();
    {
        std::vector<brass::verify::ProofBundleEntry> dummy;
        std::string rerr;
        CHECK(!brass::verify::export_gpu_certified_bundle(
            scratch, "copy_1d", bundle, dummy, /*require_spirv_equiv=*/true, /*require_lrat=*/true, &rerr));
        CHECK(rerr.find("ConstantFalse") != std::string::npos);
    }
    {
        // Zero spirv_sha256 / contract_sha256 / prover_opts_sha256 / unverified receipt must be rejected.
        auto test_forged = [&](auto mutate) {
            brass::verify::GpuCertifiedBundle forged = bundle;
            mutate(forged);
            std::vector<brass::verify::ProofBundleEntry> dummy;
            std::string ferr;
            CHECK(!brass::verify::export_gpu_certified_bundle(scratch, "copy_1d", forged, dummy, true, false, &ferr));
            CHECK(!ferr.empty());
        };
        test_forged([](auto& b) { b.spirv_sha256 = {}; });
        test_forged([](auto& b) { b.contract_sha256 = {}; });
        test_forged([](auto& b) { b.prover_opts_sha256 = {}; });
        test_forged([](auto& b) { b.receipt = {}; });
        test_forged([](auto& b) { b.receipt.proof_count += 1; });
        test_forged([](auto& b) { b.spirv_equiv_bundle_sha256.bytes[0] ^= 0xffu; });
    }
    {
        // Tampered spirv_equiv_bundle_sha256 must ALSO fail when require_spirv_equiv=false!
        brass::verify::GpuCertifiedBundle forged = bundle;
        forged.spirv_equiv_bundle_sha256.bytes[0] ^= 0xffu;
        std::vector<brass::verify::ProofBundleEntry> dummy;
        std::string ferr;
        CHECK(!brass::verify::export_gpu_certified_bundle(
            scratch, "copy_1d", forged, dummy, /*require_spirv_equiv=*/false, /*require_lrat=*/false, &ferr));
        CHECK(ferr.find("spirv_equiv_bundle_sha256") != std::string::npos);
    }

    // 7. Trivial zero-memory-access @compute kernel certifies and exports cleanly.
    const char* noop_src = R"(
        @kernel @grid(1) fn noop_k(g: grid1d) {
            let x: i32 = g.x() + 1;
        }
    )";
    auto noop_res = compile_source(noop_src, "noop_k.bk", opts);
    CHECK(noop_res.ok);
    const CompiledKernel* noop_k = noop_res.find_kernel("noop_k");
    CHECK(noop_k != nullptr);
    brass::verify::GpuCertifiedBundle noop_bundle;
    err.clear();
    CHECK(noop_k->certify_spirv_bundle(noop_bundle, &err));
    {
        std::vector<brass::verify::ProofBundleEntry> entries;
        std::string nerr;
        CHECK(brass::verify::export_gpu_certified_bundle(scratch, "noop_k", noop_bundle, entries, true, false, &nerr));
        CHECK(!entries.empty());
        std::error_code ec;
        std::filesystem::remove_all(scratch, ec);
    }

    std::printf("PASS test_negative_rejections\n");
}

static bool mutate_spirv_binding(std::vector<uint32_t>& words, uint32_t old_binding, uint32_t new_binding) {
    // SPIR-V header is 5 words; OpDecorate = 71, DecorationBinding = 33.
    for (size_t i = 5; i < words.size(); ) {
        const uint32_t wc = words[i] >> 16;
        const uint32_t op = words[i] & 0xFFFFu;
        if (wc == 0 || i + wc > words.size()) return false;
        if (op == 71u && wc == 4u && words[i + 2] == 33u && words[i + 3] == old_binding) {
            words[i + 3] = new_binding;
            return true;
        }
        i += wc;
    }
    return false;
}

static bool strip_spirv_binding_decoration(std::vector<uint32_t>& words, uint32_t target_binding) {
    // Replace OpDecorate <id> Binding <target_binding> (4 words) with 4 OpNop (0x00010000).
    for (size_t i = 5; i < words.size(); ) {
        const uint32_t wc = words[i] >> 16;
        const uint32_t op = words[i] & 0xFFFFu;
        if (wc == 0 || i + wc > words.size()) return false;
        if (op == 71u && wc == 4u && words[i + 2] == 33u && words[i + 3] == target_binding) {
            for (size_t k = 0; k < wc; ++k) words[i + k] = (1u << 16) | 0u; // OpNop
            return true;
        }
        i += wc;
    }
    return false;
}

static bool mutate_spirv_composite_insert_lane(std::vector<uint32_t>& words, uint32_t old_lane, uint32_t new_lane) {
    // OpCompositeInsert = 82: [hdr, res_ty, res_id, object, composite, literal_idx]
    for (size_t i = 5; i < words.size(); ) {
        const uint32_t wc = words[i] >> 16;
        const uint32_t op = words[i] & 0xFFFFu;
        if (wc == 0 || i + wc > words.size()) return false;
        if (op == 82u && wc == 6u && words[i + 5] == old_lane) {
            words[i + 5] = new_lane;
            return true;
        }
        i += wc;
    }
    return false;
}

static bool mutate_spirv_constant_u32(std::vector<uint32_t>& words, uint32_t old_val, uint32_t new_val) {
    // OpConstant = 43: [hdr, res_ty, res_id, val]
    for (size_t i = 5; i < words.size(); ) {
        const uint32_t wc = words[i] >> 16;
        const uint32_t op = words[i] & 0xFFFFu;
        if (wc == 0 || i + wc > words.size()) return false;
        if (op == 43u && wc == 4u && words[i + 3] == old_val) {
            words[i + 3] = new_val;
            return true;
        }
        i += wc;
    }
    return false;
}

static bool mutate_spirv_image_write_coord_as_texel(std::vector<uint32_t>& words) {
    // OpImageWrite = 99: [hdr, image, coord, texel, (optional image_operands...)]
    for (size_t i = 5; i < words.size(); ) {
        const uint32_t wc = words[i] >> 16;
        const uint32_t op = words[i] & 0xFFFFu;
        if (wc == 0 || i + wc > words.size()) return false;
        if (op == 99u && wc >= 4u) {
            words[i + 2] = words[i + 3]; // overwrite coord id with texel id
            return true;
        }
        i += wc;
    }
    return false;
}

static bool mutate_spirv_array_stride(std::vector<uint32_t>& words, uint32_t old_stride, uint32_t new_stride) {
    // OpDecorate = 71, DecorationArrayStride = 6: [hdr, target, 6, stride]
    for (size_t i = 5; i < words.size(); ) {
        const uint32_t wc = words[i] >> 16;
        const uint32_t op = words[i] & 0xFFFFu;
        if (wc == 0 || i + wc > words.size()) return false;
        if (op == 71u && wc == 4u && words[i + 2] == 6u && words[i + 3] == old_stride) {
            words[i + 3] = new_stride;
            return true;
        }
        i += wc;
    }
    return false;
}

static bool mutate_spirv_storage_block_member_offset(std::vector<uint32_t>& words, uint32_t old_off, uint32_t new_off) {
    // Find a StorageBuffer OpVariable -> OpTypePointer -> Block OpTypeStruct id,
    // then mutate that struct's OpMemberDecorate member 0 Offset.
    uint32_t ptr_ty = 0;
    for (size_t i = 5; i < words.size(); ) {
        const uint32_t wc = words[i] >> 16;
        const uint32_t op = words[i] & 0xFFFFu;
        if (wc == 0 || i + wc > words.size()) return false;
        // OpVariable = 59: [hdr, res_ty, res_id, storage_class]; StorageBuffer = 12.
        if (op == 59u && wc >= 4u && words[i + 3] == 12u) {
            ptr_ty = words[i + 1];
            break;
        }
        i += wc;
    }
    if (!ptr_ty) return false;
    uint32_t struct_ty = 0;
    for (size_t i = 5; i < words.size(); ) {
        const uint32_t wc = words[i] >> 16;
        const uint32_t op = words[i] & 0xFFFFu;
        if (wc == 0 || i + wc > words.size()) return false;
        // OpTypePointer = 32: [hdr, res_id, storage_class, pointee_ty]
        if (op == 32u && wc == 4u && words[i + 1] == ptr_ty) {
            struct_ty = words[i + 3];
            break;
        }
        i += wc;
    }
    if (!struct_ty) return false;
    // OpMemberDecorate = 72, DecorationOffset = 35: [hdr, struct_ty, member, 35, offset]
    for (size_t i = 5; i < words.size(); ) {
        const uint32_t wc = words[i] >> 16;
        const uint32_t op = words[i] & 0xFFFFu;
        if (wc == 0 || i + wc > words.size()) return false;
        if (op == 72u && wc == 5u && words[i + 1] == struct_ty &&
            words[i + 2] == 0u && words[i + 3] == 35u && words[i + 4] == old_off) {
            words[i + 4] = new_off;
            return true;
        }
        i += wc;
    }
    return false;
}

static bool mutate_spirv_image_format(std::vector<uint32_t>& words, uint32_t old_fmt, uint32_t new_fmt) {
    // OpTypeImage = 25: [hdr, res_id, sampled_ty, dim, depth, arrayed, ms, sampled, format]
    for (size_t i = 5; i < words.size(); ) {
        const uint32_t wc = words[i] >> 16;
        const uint32_t op = words[i] & 0xFFFFu;
        if (wc == 0 || i + wc > words.size()) return false;
        if (op == 25u && wc >= 9u && words[i + 8] == old_fmt) {
            words[i + 8] = new_fmt;
            return true;
        }
        i += wc;
    }
    return false;
}

static bool drop_first_spirv_image_write(std::vector<uint32_t>& words) {
    // Replace first OpImageWrite (99) with OpNops (valid SPIR-V, drops the image store).
    for (size_t i = 5; i < words.size(); ) {
        const uint32_t wc = words[i] >> 16;
        const uint32_t op = words[i] & 0xFFFFu;
        if (wc == 0 || i + wc > words.size()) return false;
        if (op == 99u && wc >= 4u) {
            for (size_t k = 0; k < wc; ++k) words[i + k] = (1u << 16) | 0u;
            return true;
        }
        i += wc;
    }
    return false;
}

static void test_descriptor_image_and_vector_certification_and_mutations() {
    const char* src = R"(
        struct BlitPush {
            width: i32,
            height: i32,
            offset: i32,
            pad: i32,
        }

        @binding(0, 0) var src_u32: read_buffer<u32>;
        @binding(0, 1) @format(rgba8) var dst_rgba8: image2d<vec4<f32>>;
        @binding(0, 2) var src_vec4: read_buffer<vec4<f32>>;
        @binding(0, 3) @format(rgba32f) var dst_rgba32f: image2d<vec4<f32>>;
        @binding(0, 4) var tex_in: sampler2d<vec4<f32>>;
        @binding(0, 5) var rw_flags: buffer<u32>;

        @compute @workgroup_size(16, 16, 1)
        fn desc_blit_u32(u: BlitPush) {
            let p = global_id().xy;
            if (p.x >= u.width || p.y >= u.height) {
                return;
            }
            dst_rgba8.store(p, unpack_unorm4x8(src_u32[u.offset + p.y * u.width + p.x]));
        }

        @compute @workgroup_size(16, 16, 1)
        fn desc_blit_vec4(u: BlitPush) {
            let p = global_id().xy;
            if (p.x >= u.width || p.y >= u.height) {
                return;
            }
            dst_rgba32f.store(p, src_vec4[u.offset + p.y * u.width + p.x]);
        }

        @compute @workgroup_size(16, 16, 1)
        fn desc_tex_and_rw(u: BlitPush) {
            let p = global_id().xy;
            if (p.x >= u.width || p.y >= u.height) {
                return;
            }
            let c = tex_in.fetch(p, 0);
            let idx = p.y * u.width + p.x;
            rw_flags[idx] = 7u;
            let v = rw_flags[idx];
            if (c.x != c.y) {
                rw_flags[idx] = v + 1u;
            }
        }

        @compute @workgroup_size(16, 16, 1)
        fn desc_img_raw(u: BlitPush) {
            let p = global_id().xy;
            if (p.x >= u.width || p.y >= u.height) {
                return;
            }
            dst_rgba32f.store(p, vec4<f32>(1.0, 2.0, 3.0, 4.0));
            let rd = dst_rgba32f.load(p);
            dst_rgba32f.store(p, vec4<f32>(0.0, 0.0, 0.0, 0.0));
            let idx = p.y * u.width + p.x;
            if (rd.x == 1.0) {
                rw_flags[idx] = 42u;
            }
        }
    )";

    CompileOptions opts;
    opts.compile_cpu = false;
    opts.emit_spirv = true;
    opts.local_size_spec_constants = false;

    auto res = compile_source(src, "desc_img_vec.bk", opts);
    if (!res.ok) std::fprintf(stderr, "compile err: %s\n", res.error_message().c_str());
    CHECK(res.ok);

    // 1. Positive certification for all 4 descriptor/image/vec4/RAW kernels.
    const char* names[] = {"desc_blit_u32", "desc_blit_vec4", "desc_tex_and_rw", "desc_img_raw"};
    for (const char* name : names) {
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

    // 2. Negative SPIR-V binary mutation tests proving the equivalence checker is NOT vacuous.
    {
        const CompiledKernel* k = res.find_kernel("desc_blit_u32");
        CHECK(k != nullptr);
        const brass::Function* mir_fn = k->gpu_mir_module_->get_function(k->gpu_mir_entry_);
        CHECK(mir_fn != nullptr);
        const auto contract = k->build_gpu_contract(mir_fn);
        const auto popts = k->build_gpu_prover_options(mir_fn);

        // 2a. Wrong descriptor binding (binding 1 -> binding 9 on dst_rgba8) -> Sat divergence.
        std::vector<uint32_t> bad_bind = k->spirv.words;
        CHECK(mutate_spirv_binding(bad_bind, 1u, 9u));
        auto b_bind = brass::verify::issue_gpu_mir_spirv_proof_bundle(*mir_fn, bad_bind, contract, popts);
        CHECK(!b_bind.proven && !b_bind.spirv_equiv_proven);
        CHECK(b_bind.diagnostic.find("(Sat)") != std::string::npos);

        // 2b. Stripped descriptor binding decoration must fail closed (Unresolved).
        std::vector<uint32_t> no_bind = k->spirv.words;
        CHECK(strip_spirv_binding_decoration(no_bind, 0u));
        auto b_nobind = brass::verify::issue_gpu_mir_spirv_proof_bundle(*mir_fn, no_bind, contract, popts);
        CHECK(!b_nobind.proven && !b_nobind.spirv_equiv_proven);
        CHECK(b_nobind.diagnostic.find("Unresolved") != std::string::npos);

        // 2c. Mutated OpCompositeInsert lane (lane 3 -> lane 2) -> Sat divergence.
        std::vector<uint32_t> bad_lane = k->spirv.words;
        CHECK(mutate_spirv_composite_insert_lane(bad_lane, 3u, 2u));
        auto b_lane = brass::verify::issue_gpu_mir_spirv_proof_bundle(*mir_fn, bad_lane, contract, popts);
        CHECK(!b_lane.proven && !b_lane.spirv_equiv_proven);
        CHECK(b_lane.diagnostic.find("(Sat)") != std::string::npos);

        // 2d. Mutated OpImageWrite coord operand -> fail closed (coord dimension mismatch).
        std::vector<uint32_t> bad_imgw = k->spirv.words;
        CHECK(mutate_spirv_image_write_coord_as_texel(bad_imgw));
        auto b_imgw = brass::verify::issue_gpu_mir_spirv_proof_bundle(*mir_fn, bad_imgw, contract, popts);
        CHECK(!b_imgw.proven && !b_imgw.spirv_equiv_proven);
        CHECK(b_imgw.diagnostic.find("coordinate count") != std::string::npos ||
              b_imgw.diagnostic.find("(Sat)") != std::string::npos);

        // 2e. Mutated ArrayStride (4 -> 16) on u32 storage buffer must fail closed (C3).
        std::vector<uint32_t> bad_stride = k->spirv.words;
        CHECK(mutate_spirv_array_stride(bad_stride, 4u, 16u));
        auto b_stride = brass::verify::issue_gpu_mir_spirv_proof_bundle(*mir_fn, bad_stride, contract, popts);
        CHECK(!b_stride.proven && !b_stride.spirv_equiv_proven);
        CHECK(b_stride.diagnostic.find("Unresolved") != std::string::npos);

        // 2f. Mutated MemberDecorate Offset (0 -> 16) on storage block must fail closed (C3).
        std::vector<uint32_t> bad_off = k->spirv.words;
        CHECK(mutate_spirv_storage_block_member_offset(bad_off, 0u, 16u));
        auto b_off = brass::verify::issue_gpu_mir_spirv_proof_bundle(*mir_fn, bad_off, contract, popts);
        CHECK(!b_off.proven && !b_off.spirv_equiv_proven);
        CHECK(b_off.diagnostic.find("Unresolved") != std::string::npos);

        // 2g. Mutated OpTypeImage ImageFormat (Rgba8=4 -> Rgba32f=1) must fail with Sat (M2).
        std::vector<uint32_t> bad_fmt = k->spirv.words;
        CHECK(mutate_spirv_image_format(bad_fmt, 4u, 1u));
        auto b_fmt = brass::verify::issue_gpu_mir_spirv_proof_bundle(*mir_fn, bad_fmt, contract, popts);
        CHECK(!b_fmt.proven && !b_fmt.spirv_equiv_proven);
        CHECK(b_fmt.diagnostic.find("(Sat)") != std::string::npos);
    }

    {
        // 2h. Wrong buffer binding (binding 2 -> binding 6) and wrong shift constant (4 -> 3)
        // on vec4 storage buffer (`desc_blit_vec4`).
        const CompiledKernel* k = res.find_kernel("desc_blit_vec4");
        CHECK(k != nullptr);
        const brass::Function* mir_fn = k->gpu_mir_module_->get_function(k->gpu_mir_entry_);
        CHECK(mir_fn != nullptr);
        const auto contract = k->build_gpu_contract(mir_fn);
        const auto popts = k->build_gpu_prover_options(mir_fn);

        std::vector<uint32_t> bad_vec4_bind = k->spirv.words;
        CHECK(mutate_spirv_binding(bad_vec4_bind, 2u, 6u));
        auto b_vbind = brass::verify::issue_gpu_mir_spirv_proof_bundle(*mir_fn, bad_vec4_bind, contract, popts);
        CHECK(!b_vbind.proven && !b_vbind.spirv_equiv_proven);
        CHECK(b_vbind.diagnostic.find("(Sat)") != std::string::npos);

        std::vector<uint32_t> bad_shift = k->spirv.words;
        CHECK(mutate_spirv_constant_u32(bad_shift, 4u, 3u));
        auto b_shift = brass::verify::issue_gpu_mir_spirv_proof_bundle(*mir_fn, bad_shift, contract, popts);
        CHECK(!b_shift.proven && !b_shift.spirv_equiv_proven);
        CHECK(b_shift.diagnostic.find("(Sat)") != std::string::npos);
    }

    {
        // 2i. C4 RAW soundness: dropping first OpImageWrite before OpImageRead + second OpImageWrite
        // produces identical final image stores, so ONLY stateful image memory catches the diverged rw_flags store!
        const CompiledKernel* k = res.find_kernel("desc_img_raw");
        CHECK(k != nullptr);
        const brass::Function* mir_fn = k->gpu_mir_module_->get_function(k->gpu_mir_entry_);
        CHECK(mir_fn != nullptr);
        const auto contract = k->build_gpu_contract(mir_fn);
        const auto popts = k->build_gpu_prover_options(mir_fn);

        std::vector<uint32_t> dropped_store = k->spirv.words;
        CHECK(drop_first_spirv_image_write(dropped_store));
        auto b_raw = brass::verify::issue_gpu_mir_spirv_proof_bundle(*mir_fn, dropped_store, contract, popts);
        CHECK(!b_raw.proven && !b_raw.spirv_equiv_proven);
        CHECK(b_raw.diagnostic.find("(Sat)") != std::string::npos);
    }

    std::printf("PASS test_descriptor_image_and_vector_certification_and_mutations\n");
}

#include "test_formal_spirv_desc_atomics.h"
#include "test_formal_spirv_shared_atomics.h"
#include "test_formal_spirv_alloca_and_rayquery.h"
#include "test_formal_spirv_graphics.h"

int main() {
    test_certified_bk_kernels_and_bundle_export();
    test_negative_rejections();
    test_descriptor_image_and_vector_certification_and_mutations();
    test_descriptor_atomics_and_sample_lod_certification_and_mutations();
    test_shared_atomics_scan_loops_and_mutations();
    test_alloca_and_ray_query_certification_and_mutations();
    test_graphics_vertex_and_fragment_certification_and_mutations();
    test_graphics_merges_after_early_return();
    return 0;
}
