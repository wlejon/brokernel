// End-to-end formal verification test for .bk GPU kernels -> Brass MIR -> SPIR-V
// binary equivalence + SHA-256 VC-bound LRAT proof-bundle export (`brass-proof-bundle-v1`).

#include "brokernel/brokernel.h"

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
            std::abort();                                                                          \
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

    // 5. Non-compute (@vertex) stage must be rejected.
    const char* vert_src = R"(
        @vertex fn vs_main(vid: i32) -> vec4 {
            return vec4(0.0, 0.0, 0.0, 1.0);
        }
    )";
    auto vert_res = compile_source(vert_src, "vs_only.bk", opts);
    CHECK(vert_res.ok);
    const CompiledKernel* vert_k = vert_res.find_kernel("vs_main");
    CHECK(vert_k != nullptr);
    err.clear();
    CHECK(!vert_k->certify_spirv_bundle(bundle, &err));
    CHECK(err.find("@compute") != std::string::npos);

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

int main() {
    test_certified_bk_kernels_and_bundle_export();
    test_negative_rejections();
    return 0;
}
