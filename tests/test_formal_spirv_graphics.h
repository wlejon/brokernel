#pragma once

// Graphics (@vertex / @fragment) MIR <-> SPIR-V proof-bundle certification and
// surgical binary mutation tests (included from test_formal_spirv_proof_bundle.cpp).

namespace {

static bool mutate_spirv_location_decoration(
    std::vector<uint32_t>& words,
    uint32_t target_id,
    uint32_t from_loc,
    uint32_t to_loc) {
    size_t pos = 5;
    while (pos < words.size()) {
        const uint32_t wc = words[pos] >> 16;
        const uint32_t op = words[pos] & 0xFFFFu;
        if (wc == 0 || pos + wc > words.size()) break;
        if (op == static_cast<uint32_t>(spv::OpDecorate) && wc == 4 &&
            words[pos + 1] == target_id &&
            words[pos + 2] == static_cast<uint32_t>(spv::DecorationLocation) &&
            words[pos + 3] == from_loc) {
            words[pos + 3] = to_loc;
            return true;
        }
        pos += wc;
    }
    return false;
}

static uint32_t find_spirv_var_by_storage_and_location(
    const std::vector<uint32_t>& words,
    spv::StorageClass sc,
    uint32_t loc) {
    std::unordered_map<uint32_t, uint32_t> loc_of;
    size_t pos = 5;
    while (pos < words.size()) {
        const uint32_t wc = words[pos] >> 16;
        const uint32_t op = words[pos] & 0xFFFFu;
        if (wc == 0 || pos + wc > words.size()) break;
        if (op == static_cast<uint32_t>(spv::OpDecorate) && wc == 4 &&
            words[pos + 2] == static_cast<uint32_t>(spv::DecorationLocation)) {
            loc_of[words[pos + 1]] = words[pos + 3];
        } else if (op == static_cast<uint32_t>(spv::OpVariable) && wc >= 4 &&
                   words[pos + 3] == static_cast<uint32_t>(sc)) {
            auto it = loc_of.find(words[pos + 2]);
            if (it != loc_of.end() && it->second == loc) return words[pos + 2];
        }
        pos += wc;
    }
    return 0u;
}

static bool drop_spirv_op(std::vector<uint32_t>& words, spv::Op target_op) {
    std::vector<uint32_t> out;
    out.reserve(words.size());
    for (size_t i = 0; i < 5 && i < words.size(); ++i) out.push_back(words[i]);
    bool dropped = false;
    size_t pos = 5;
    while (pos < words.size()) {
        const uint32_t wc = words[pos] >> 16;
        const uint32_t op = words[pos] & 0xFFFFu;
        if (wc == 0 || pos + wc > words.size()) break;
        if (!dropped && op == static_cast<uint32_t>(target_op)) {
            dropped = true;
            pos += wc;
            continue;
        }
        for (uint32_t k = 0; k < wc; ++k) out.push_back(words[pos + k]);
        pos += wc;
    }
    if (dropped) words = std::move(out);
    return dropped;
}

static bool mutate_spirv_entry_model(
    std::vector<uint32_t>& words,
    spv::ExecutionModel from_m,
    spv::ExecutionModel to_m) {
    size_t pos = 5;
    while (pos < words.size()) {
        const uint32_t wc = words[pos] >> 16;
        const uint32_t op = words[pos] & 0xFFFFu;
        if (wc == 0 || pos + wc > words.size()) break;
        if (op == static_cast<uint32_t>(spv::OpEntryPoint) && wc >= 4 &&
            words[pos + 1] == static_cast<uint32_t>(from_m)) {
            words[pos + 1] = static_cast<uint32_t>(to_m);
            return true;
        }
        pos += wc;
    }
    return false;
}

static bool mutate_spirv_exec_mode(
    std::vector<uint32_t>& words,
    spv::ExecutionMode from_m,
    spv::ExecutionMode to_m) {
    size_t pos = 5;
    while (pos < words.size()) {
        const uint32_t wc = words[pos] >> 16;
        const uint32_t op = words[pos] & 0xFFFFu;
        if (wc == 0 || pos + wc > words.size()) break;
        if (op == static_cast<uint32_t>(spv::OpExecutionMode) && wc >= 3 &&
            words[pos + 2] == static_cast<uint32_t>(from_m)) {
            words[pos + 2] = static_cast<uint32_t>(to_m);
            return true;
        }
        pos += wc;
    }
    return false;
}

static bool drop_spirv_exec_mode(std::vector<uint32_t>& words, spv::ExecutionMode target_m) {
    std::vector<uint32_t> out;
    out.reserve(words.size());
    for (size_t i = 0; i < 5 && i < words.size(); ++i) out.push_back(words[i]);
    bool dropped = false;
    size_t pos = 5;
    while (pos < words.size()) {
        const uint32_t wc = words[pos] >> 16;
        const uint32_t op = words[pos] & 0xFFFFu;
        if (wc == 0 || pos + wc > words.size()) break;
        if (!dropped && op == static_cast<uint32_t>(spv::OpExecutionMode) && wc >= 3 &&
            words[pos + 2] == static_cast<uint32_t>(target_m)) {
            dropped = true;
            pos += wc;
            continue;
        }
        for (uint32_t k = 0; k < wc; ++k) out.push_back(words[pos + k]);
        pos += wc;
    }
    if (dropped) words = std::move(out);
    return dropped;
}

static bool strip_spirv_decoration(std::vector<uint32_t>& words, spv::Decoration dec) {
    std::vector<uint32_t> out;
    out.reserve(words.size());
    for (size_t i = 0; i < 5 && i < words.size(); ++i) out.push_back(words[i]);
    bool stripped = false;
    size_t pos = 5;
    while (pos < words.size()) {
        const uint32_t wc = words[pos] >> 16;
        const uint32_t op = words[pos] & 0xFFFFu;
        if (wc == 0 || pos + wc > words.size()) break;
        if (!stripped && op == static_cast<uint32_t>(spv::OpDecorate) && wc == 3 &&
            words[pos + 2] == static_cast<uint32_t>(dec)) {
            stripped = true;
            pos += wc;
            continue;
        }
        for (uint32_t k = 0; k < wc; ++k) out.push_back(words[pos + k]);
        pos += wc;
    }
    if (stripped) words = std::move(out);
    return stripped;
}

static bool drop_spirv_store_to_builtin(std::vector<uint32_t>& words, spv::BuiltIn bi) {
    uint32_t var_id = 0;
    {
        size_t pos = 5;
        while (pos < words.size()) {
            const uint32_t wc = words[pos] >> 16;
            const uint32_t op = words[pos] & 0xFFFFu;
            if (wc == 0 || pos + wc > words.size()) break;
            if (op == static_cast<uint32_t>(spv::OpDecorate) && wc == 4 &&
                words[pos + 2] == static_cast<uint32_t>(spv::DecorationBuiltIn) &&
                words[pos + 3] == static_cast<uint32_t>(bi)) {
                var_id = words[pos + 1];
                break;
            }
            pos += wc;
        }
    }
    if (var_id == 0) return false;
    std::vector<uint32_t> out;
    out.reserve(words.size());
    for (size_t i = 0; i < 5 && i < words.size(); ++i) out.push_back(words[i]);
    bool dropped = false;
    size_t pos = 5;
    while (pos < words.size()) {
        const uint32_t wc = words[pos] >> 16;
        const uint32_t op = words[pos] & 0xFFFFu;
        if (wc == 0 || pos + wc > words.size()) break;
        if (!dropped && op == static_cast<uint32_t>(spv::OpStore) && wc >= 3 && words[pos + 1] == var_id) {
            dropped = true;
            pos += wc;
            continue;
        }
        for (uint32_t k = 0; k < wc; ++k) out.push_back(words[pos + k]);
        pos += wc;
    }
    if (dropped) words = std::move(out);
    return dropped;
}

} // namespace

static void test_graphics_vertex_and_fragment_certification_and_mutations() {
    const std::string src = R"bk(
struct GfxUbo {
    scale: vec4<f32>,
}

struct GfxPush {
    alpha: f32,
    cutoff: f32,
    pad0: i32,
    pad1: i32,
}

@binding(0, 0) var ubo: uniform<GfxUbo>;
@binding(0, 1) var offsets: read_buffer<vec4<f32>>;
@binding(0, 2) var albedo_tex: sampler2d<vec4<f32>>;
@binding(0, 3) var trace_out: buffer<u32>;
@binding(0, 4) @format(rgba32f) var aux_img: image2d<vec4<f32>>;

@vertex fn gfx_quad_vert(
    @location(0) in_pos: vec3<f32>,
    @location(1) in_tag: u32
) {
    let vid = vertex_index();
    let iid = instance_index();
    let off = offsets[iid];
    let uv = vec2<f32>(((vid << 1) & 2) as f32, (vid & 2) as f32);
    set_vertex_output(0, uv);
    set_vertex_output(1, in_tag + (vid as u32));
    set_vertex_position(vec4<f32>(in_pos * ubo.scale.xyz + off.xyz, 1.0));
}

@fragment fn gfx_shade_frag(
    @location(0) in_uv: vec2<f32>,
    @location(1) @flat in_tag: u32,
    push: GfxPush
) {
    let fc = frag_coord();
    let tex0 = albedo_tex.sample(in_uv);
    let tex1 = albedo_tex.sample_offset(in_uv, vec2<i32>(1, -1));
    let tex2 = albedo_tex.sample_lod_offset(in_uv, 0.0, vec2<i32>(-1, 1));
    let sz = albedo_tex.size(0);
    let isz = aux_img.size();
    let lv = albedo_tex.levels();
    let edge = fwidth(in_uv.x) + abs(dpdx(in_uv.y)) + abs(dpdy(in_uv.x));
    var a: f32 = (tex0.w + tex1.w + tex2.w) * 0.25 * push.alpha;
    if (!front_facing()) {
        a = a * 0.5;
    }
    if (a <= push.cutoff) {
        discard_fragment();
    }
    trace_out[0] = (in_tag + (isz.x as u32)) & 255u;
    let tint = ((in_tag + (sz.x as u32) + (lv as u32)) & 1u) != 0u ? 1.0 : 0.75;
    set_frag_depth_less(clamp(fc.z - edge * 0.01, 0.0, 1.0));
    set_frag_output(0, vec4<f32>(tex0.xyz * tint, a));
}
)bk";

    Compiler compiler;
    CompileOptions copts;
    copts.compile_cpu = false;
    copts.emit_spirv = true;
    copts.local_size_spec_constants = false;

    // 1. Positive @vertex certification + zero-SAT verification + C11 bundle export.
    {
        copts.entry_name = "gfx_quad_vert";
        CompileResult res = compiler.compile_source(src, "gfx_vert.bk", copts);
        CHECK(res.ok);
        const CompiledKernel* k = res.find_kernel("gfx_quad_vert");
        CHECK(k != nullptr && k->stage == Stage::Vertex);
        brass::verify::GpuCertifiedBundle bundle;
        std::string err;
        CHECK(k->certify_spirv_bundle(bundle, &err));
        CHECK(bundle.proven && bundle.spirv_equiv_proven);

        const brass::Function* mir_fn = k->gpu_mir_module_->get_function(k->gpu_mir_entry_);
        CHECK(mir_fn != nullptr);
        const auto contract = k->build_gpu_contract(mir_fn);
        const auto popts = k->build_gpu_prover_options(mir_fn);
        CHECK(contract.stage == brass::verify::GpuShaderStage::Vertex);
        CHECK(brass::verify::verify_gpu_mir_spirv_proof_bundle(*mir_fn, bundle, k->spirv.words, contract, popts, &err));

        // Negative 1a: dropping BuiltInPosition OpStore must fail with Sat.
        std::vector<uint32_t> no_pos = k->spirv.words;
        CHECK(drop_spirv_store_to_builtin(no_pos, spv::BuiltInPosition));
        auto b_nopos = brass::verify::issue_gpu_mir_spirv_proof_bundle(*mir_fn, no_pos, contract, popts);
        CHECK(!b_nopos.proven && !b_nopos.spirv_equiv_proven);
        CHECK(b_nopos.diagnostic.find("(Sat)") != std::string::npos);

        // Negative 1b: certifying Vertex SPIR-V under a Compute contract must fail.
        auto compute_contract = contract;
        compute_contract.stage = brass::verify::GpuShaderStage::Compute;
        auto b_wrong_stage = brass::verify::issue_gpu_mir_spirv_proof_bundle(*mir_fn, k->spirv.words, compute_contract, popts);
        CHECK(!b_wrong_stage.proven && !b_wrong_stage.spirv_equiv_proven);
        CHECK(b_wrong_stage.diagnostic.find("ExecutionModel") != std::string::npos);

        // Negative 1c: mutating @location(0) output -> @location(3) must fail with Sat.
        std::vector<uint32_t> bad_out_loc = k->spirv.words;
        const uint32_t out0_id = find_spirv_var_by_storage_and_location(bad_out_loc, spv::StorageClassOutput, 0u);
        CHECK(out0_id != 0u);
        CHECK(mutate_spirv_location_decoration(bad_out_loc, out0_id, 0u, 3u));
        auto b_out_loc = brass::verify::issue_gpu_mir_spirv_proof_bundle(*mir_fn, bad_out_loc, contract, popts);
        CHECK(!b_out_loc.proven && !b_out_loc.spirv_equiv_proven);
        CHECK(b_out_loc.diagnostic.find("(Sat)") != std::string::npos);
    }

    // 2. Positive @fragment certification + surgical SPIR-V binary mutations.
    {
        copts.entry_name = "gfx_shade_frag";
        CompileResult res = compiler.compile_source(src, "gfx_frag.bk", copts);
        CHECK(res.ok);
        const CompiledKernel* k = res.find_kernel("gfx_shade_frag");
        CHECK(k != nullptr && k->stage == Stage::Fragment);
        brass::verify::GpuCertifiedBundle bundle;
        std::string err;
        CHECK(k->certify_spirv_bundle(bundle, &err));
        CHECK(bundle.proven && bundle.spirv_equiv_proven);

        const brass::Function* mir_fn = k->gpu_mir_module_->get_function(k->gpu_mir_entry_);
        CHECK(mir_fn != nullptr);
        const auto contract = k->build_gpu_contract(mir_fn);
        const auto popts = k->build_gpu_prover_options(mir_fn);
        CHECK(contract.stage == brass::verify::GpuShaderStage::Fragment);
        CHECK(brass::verify::verify_gpu_mir_spirv_proof_bundle(*mir_fn, bundle, k->spirv.words, contract, popts, &err));

        // Negative 2a: dropping OpDemoteToHelperInvocation (discard_fragment) must fail with Sat.
        std::vector<uint32_t> no_demote = k->spirv.words;
        CHECK(drop_spirv_op(no_demote, spv::OpDemoteToHelperInvocation));
        auto b_nodem = brass::verify::issue_gpu_mir_spirv_proof_bundle(*mir_fn, no_demote, contract, popts);
        CHECK(!b_nodem.proven && !b_nodem.spirv_equiv_proven);
        CHECK(b_nodem.diagnostic.find("(Sat)") != std::string::npos);

        // Negative 2b: mutating output @location(0) -> @location(1) must fail with Sat.
        std::vector<uint32_t> bad_frag_out = k->spirv.words;
        const uint32_t out0_id = find_spirv_var_by_storage_and_location(bad_frag_out, spv::StorageClassOutput, 0u);
        CHECK(out0_id != 0u);
        CHECK(mutate_spirv_location_decoration(bad_frag_out, out0_id, 0u, 1u));
        auto b_fout = brass::verify::issue_gpu_mir_spirv_proof_bundle(*mir_fn, bad_frag_out, contract, popts);
        CHECK(!b_fout.proven && !b_fout.spirv_equiv_proven);
        CHECK(b_fout.diagnostic.find("(Sat)") != std::string::npos);

        // Negative 2c: mutating ExecutionModelFragment -> ExecutionModelVertex must fail.
        std::vector<uint32_t> bad_model = k->spirv.words;
        CHECK(mutate_spirv_entry_model(bad_model, spv::ExecutionModelFragment, spv::ExecutionModelVertex));
        auto b_model = brass::verify::issue_gpu_mir_spirv_proof_bundle(*mir_fn, bad_model, contract, popts);
        CHECK(!b_model.proven && !b_model.spirv_equiv_proven);
        CHECK(b_model.diagnostic.find("ExecutionModel") != std::string::npos);

        // Negative 2d: mutating OriginUpperLeft -> OriginLowerLeft must fail.
        std::vector<uint32_t> bad_origin = k->spirv.words;
        CHECK(mutate_spirv_exec_mode(bad_origin, spv::ExecutionModeOriginUpperLeft, spv::ExecutionModeOriginLowerLeft));
        auto b_orig = brass::verify::issue_gpu_mir_spirv_proof_bundle(*mir_fn, bad_origin, contract, popts);
        CHECK(!b_orig.proven && !b_orig.spirv_equiv_proven);
        CHECK(b_orig.diagnostic.find("OriginLowerLeft") != std::string::npos);

        // Negative 2e: stripping DecorationFlat from @flat integer fragment input must fail with Sat.
        std::vector<uint32_t> no_flat = k->spirv.words;
        CHECK(strip_spirv_decoration(no_flat, spv::DecorationFlat));
        auto b_noflat = brass::verify::issue_gpu_mir_spirv_proof_bundle(*mir_fn, no_flat, contract, popts);
        CHECK(!b_noflat.proven && !b_noflat.spirv_equiv_proven);
        CHECK(b_noflat.diagnostic.find("(Sat)") != std::string::npos);

        // Negative 2f: dropping ExecutionModeDepthLess or smuggling DepthGreater / LocalSize must fail.
        std::vector<uint32_t> no_depth_less = k->spirv.words;
        CHECK(drop_spirv_exec_mode(no_depth_less, spv::ExecutionModeDepthLess));
        auto b_nodl = brass::verify::issue_gpu_mir_spirv_proof_bundle(*mir_fn, no_depth_less, contract, popts);
        CHECK(!b_nodl.proven && !b_nodl.spirv_equiv_proven);
        CHECK(b_nodl.diagnostic.find("DepthLess") != std::string::npos);

        std::vector<uint32_t> smuggled_dg = k->spirv.words;
        CHECK(mutate_spirv_exec_mode(smuggled_dg, spv::ExecutionModeDepthLess, spv::ExecutionModeDepthGreater));
        auto b_dg = brass::verify::issue_gpu_mir_spirv_proof_bundle(*mir_fn, smuggled_dg, contract, popts);
        CHECK(!b_dg.proven && !b_dg.spirv_equiv_proven);
        CHECK(b_dg.diagnostic.find("Disallowed") != std::string::npos);

        std::vector<uint32_t> no_dr = k->spirv.words;
        CHECK(drop_spirv_exec_mode(no_dr, spv::ExecutionModeDepthReplacing));
        auto b_nodr = brass::verify::issue_gpu_mir_spirv_proof_bundle(*mir_fn, no_dr, contract, popts);
        CHECK(!b_nodr.proven && !b_nodr.spirv_equiv_proven);
        CHECK(b_nodr.diagnostic.find("DepthReplacing") != std::string::npos);

        std::vector<uint32_t> no_oul = k->spirv.words;
        CHECK(drop_spirv_exec_mode(no_oul, spv::ExecutionModeOriginUpperLeft));
        auto b_nooul = brass::verify::issue_gpu_mir_spirv_proof_bundle(*mir_fn, no_oul, contract, popts);
        CHECK(!b_nooul.proven && !b_nooul.spirv_equiv_proven);
        CHECK(b_nooul.diagnostic.find("OriginUpperLeft") != std::string::npos);

        // Negative 2g: cross-stage replay of valid Fragment bundle under Vertex contract must fail.
        auto vert_contract = contract;
        vert_contract.stage = brass::verify::GpuShaderStage::Vertex;
        std::string replay_err;
        CHECK(!brass::verify::verify_gpu_mir_spirv_proof_bundle(
            *mir_fn, bundle, k->spirv.words, vert_contract, popts, &replay_err));

        // Negative 2h: mutating sampler binding (2 -> 7) must fail with Sat.
        std::vector<uint32_t> bad_tex_bind = k->spirv.words;
        CHECK(mutate_spirv_binding(bad_tex_bind, 2u, 7u));
        auto b_tbind = brass::verify::issue_gpu_mir_spirv_proof_bundle(*mir_fn, bad_tex_bind, contract, popts);
        CHECK(!b_tbind.proven && !b_tbind.spirv_equiv_proven);
        CHECK(b_tbind.diagnostic.find("(Sat)") != std::string::npos);

        // Negative 2i: mutating output @location(0) -> 1025 (> 1023) must fail closed.
        std::vector<uint32_t> oob_loc = k->spirv.words;
        CHECK(mutate_spirv_location_decoration(oob_loc, out0_id, 0u, 1025u));
        auto b_oobloc = brass::verify::issue_gpu_mir_spirv_proof_bundle(*mir_fn, oob_loc, contract, popts);
        CHECK(!b_oobloc.proven && !b_oobloc.spirv_equiv_proven);
        CHECK(b_oobloc.diagnostic.find("1023") != std::string::npos);
    }

    // 3. Direct MIR -> SPIR-V test for spirv_is_helper_invocation + spirv_demote_to_helper.
    {
        brass::Module m("frag_helper_inv");
        brass::Function* fn = m.create_function("frag_helper", brass::Type::void_type(), {brass::Type::i32()});
        brass::Builder b;
        b.set_function(fn);
        brass::BasicBlock* entry = b.append_block("entry");
        brass::Value* c_flag = b.add_block_param(entry, brass::Type::i32());
        brass::BasicBlock* b_dem = b.append_block("dem");
        brass::BasicBlock* b_mrg = b.append_block("mrg");
        b.position_at_end(entry);
        brass::Value* zero = b.build_iconst_i32(0);
        brass::Value* one = b.build_iconst_i32(1);
        brass::Value* cond = b.build_ne(c_flag, zero);
        b.build_br_if(cond, b_dem, b_mrg);
        b.position_at_end(b_dem);
        b.build_call("spirv_demote_to_helper", brass::Type::void_type(), {});
        b.build_br(b_mrg);
        b.position_at_end(b_mrg);
        brass::Value* is_h = b.build_call("spirv_is_helper_invocation", brass::Type::i32(), {});
        brass::Value* desc_u32 = b.build_iconst_i32(1 | 0x100); // 1 lane, kSpirvStageInt
        b.build_call("spirv_stage_out", brass::Type::void_type(), {zero, desc_u32, b.build_add(is_h, one)});
        b.build_ret_void();
        fn->rebuild_cfg_predecessors();

        brass::target::SpirvOptions sopts;
        sopts.stage = brass::target::SpirvStage::Fragment;
        auto spv = brass::target::SpirvTarget::compile(*fn, sopts);
        CHECK(!spv.words.empty());

        brass::verify::GpuKernelContract c;
        c.stage = brass::verify::GpuShaderStage::Fragment;
        c.local_size_x = 1; c.local_size_y = 1; c.local_size_z = 1;
        auto popts = c.to_prover_options(4, 25000);

        auto ok_b = brass::verify::issue_gpu_mir_spirv_proof_bundle(*fn, spv.words, c, popts);
        CHECK(ok_b.proven && ok_b.spirv_equiv_proven);
        std::string verr;
        CHECK(brass::verify::verify_gpu_mir_spirv_proof_bundle(*fn, ok_b, spv.words, c, popts, &verr));

        std::vector<uint32_t> no_dem = spv.words;
        CHECK(drop_spirv_op(no_dem, spv::OpDemoteToHelperInvocation));
        auto bad_b = brass::verify::issue_gpu_mir_spirv_proof_bundle(*fn, no_dem, c, popts);
        CHECK(!bad_b.proven && !bad_b.spirv_equiv_proven);
        CHECK(bad_b.diagnostic.find("(Sat)") != std::string::npos);
    }

    std::printf("PASS test_graphics_vertex_and_fragment_certification_and_mutations\n");
}

// A star behind a planet: a return under two tests, then a merge of three ways,
// whose values go through a hash. That the hash's arguments are the same in the
// MIR and in the SPIR-V takes the solver more than a few hundred conflicts.
static void test_graphics_merges_after_early_return() {
    const std::string src = R"bk(
struct P { params: vec4<f32>, }
fn h21(p: vec2<f32>) -> f32 {
    return fract(sin(dot(p, vec2<f32>(127.1, 311.7))) * 43758.5453123);
}
struct FaceGrid { uv: vec2<f32>, salt: f32, }
fn face_grid(d: vec3<f32>, grid: f32) -> FaceGrid {
    let a = abs(d);
    var uv: vec2<f32> = vec2<f32>(0.0);
    var salt: f32 = 1.0;
    if (a.x >= a.y && a.x >= a.z) {
        uv = d.yz / a.x;
        salt = d.x > 0.0 ? 1.0 : 2.0;
    } else if (a.y >= a.z) {
        uv = d.xz / a.y;
        salt = d.y > 0.0 ? 3.0 : 4.0;
    } else {
        uv = d.xy / a.z;
        salt = d.z > 0.0 ? 5.0 : 6.0;
    }
    return FaceGrid { uv: (uv * 0.5 + 0.5) * grid, salt: salt };
}
fn star(g: vec2<f32>, c: vec2<f32>, salt: f32, thresh: f32) -> vec3<f32> {
    let cs = c + salt * 17.0;
    if (h21(cs) > thresh) { return vec3<f32>(0.0); }
    let pos = c + 0.2 + 0.6 * vec2<f32>(h21(cs + 1.7), h21(cs + 2.9));
    let mag = h21(cs + 5.3);
    let b = smoothstep(0.06 * (0.5 + mag), 0.0, length(g - pos)) * (0.2 + 0.8 * mag * mag);
    let tint = mix(vec3<f32>(1.0, 0.83, 0.66), vec3<f32>(0.74, 0.85, 1.0), h21(cs + 9.1));
    return max(vec3<f32>(0.0), b * tint);
}
fn sphere(ro: vec3<f32>, rd: vec3<f32>, r: f32) -> f32 {
    let b = dot(ro, rd);
    let d = b * b - (dot(ro, ro) - r * r);
    if (d < 0.0) { return -1.0; }
    let t = -b - sqrt(d);
    return t >= 0.0 ? t : -1.0;
}
@fragment fn star_frag(@location(0) w: vec3<f32>, k: P) {
    if (k.params.x > 0.0) {
        if (sphere(k.params.yzw, normalize(w), k.params.x) >= 0.0) {
            set_frag_output(0, vec4<f32>(0.0, 0.0, 0.0, 1.0));
            return;
        }
    }
    let fg = face_grid(normalize(w), 90.0);
    set_frag_output(0, vec4<f32>(star(fg.uv, floor(fg.uv), fg.salt, k.params.y), 1.0));
}
)bk";
    Compiler compiler;
    CompileOptions copts;
    copts.compile_cpu = false;
    copts.emit_spirv = true;
    copts.local_size_spec_constants = false;
    copts.entry_name = "star_frag";
    CompileResult res = compiler.compile_source(src, "star_frag.bk", copts);
    CHECK(res.ok);
    const CompiledKernel* k = res.find_kernel("star_frag");
    CHECK(k != nullptr);
    brass::verify::GpuCertifiedBundle bundle;
    std::string err;
    CHECK(k->certify_spirv_bundle(bundle, &err));
    CHECK(bundle.proven && bundle.spirv_equiv_proven);

    std::vector<uint32_t> bad = k->spirv.words;
    const uint32_t out0 = find_spirv_var_by_storage_and_location(bad, spv::StorageClassOutput, 0u);
    CHECK(out0 != 0u && mutate_spirv_location_decoration(bad, out0, 0u, 3u));
    const brass::Function* mir_fn = k->gpu_mir_module_->get_function(k->gpu_mir_entry_);
    auto b_bad = brass::verify::issue_gpu_mir_spirv_proof_bundle(*mir_fn, bad, k->build_gpu_contract(mir_fn),
                                                                 k->build_gpu_prover_options(mir_fn));
    CHECK(!b_bad.proven && !b_bad.spirv_equiv_proven);

    std::printf("PASS test_graphics_merges_after_early_return\n");
}
