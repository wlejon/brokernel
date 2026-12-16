// Compute shared memory, atomics, module resources, const pruning, dynamic arrays, and MSAA SPIR-V tests.

#include "brokernel/brokernel.h"

#undef NDEBUG
#include <cassert>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace brokernel;

void require_valid(const CompileResult& res);

// Module-level resources: a module declares the descriptors it reads
// (`@binding(s, b) var name: T;`), and a function of it, or of a module
// importing it, reads them by name, unqualified, through a symbol import,
// or by path; a buffer's elements are written through one.
void test_module_resources() {
    Compiler compiler;
    compiler.register_module("scene", R"(
        module scene;
        pub struct Camera { view_proj: vec4<f32>, eye: vec3<f32>, frame: vec4<f32> }
        pub struct Light { color: vec4<f32>, dir: vec4<f32> }
        pub struct Ray { dir: vec3<f32>, t: f32 }
        @binding(0, 0) pub var camera: uniform<Camera>;
        @binding(1, 0) pub var lights: read_buffer<Light>;
        @binding(1, 8) pub var linear: sampler;
        @binding(1, 1) pub var sky: texture_cube<vec3<f32>>;
        @binding(2, 5) pub var meter: buffer<vec4<f32>>;
        pub fn ray(d: vec3<f32>) -> Ray { return Ray { dir: d, t: 2.0 }; }
        pub fn sky_light(dir: vec3<f32>) -> vec3<f32> {
            return sky.sample_lod(linear, dir, 0.0) * lights[0].color.rgb;
        }
    )");
    const char* src = R"(
        import scene;
        from scene import camera;
        struct Ray { a: f32 }   // not scene's
        @fragment fn shade(@location(0) dir: vec3<f32>) {
            let own = Ray { a: 3.0 };
            let theirs = scene::ray(dir);
            let l: vec3<f32> = scene::sky_light(normalize(dir)) + camera.eye * scene::camera.frame.x +
                               theirs.dir * (theirs.t * own.a);
            scene::meter[scene::meter.len() - 1] = vec4<f32>(l, 1.0);
            set_frag_color(vec4<f32>(l, 1.0));
        }
        @kernel @grid(1) fn plain(out: write_store<f32, 1>, g: grid<1>) { out.write(1.0); }
    )";
    auto res = compiler.compile_source(src, "uses_scene.bk");
    if (!res.ok) std::cerr << res.error_message() << "\n";
    assert(res.ok);
    require_valid(res);
    const CompiledKernel* fs = nullptr;
    const CompiledKernel* cs = nullptr;
    for (const auto& k : res.kernels) {
        if (k.name == "shade") fs = &k;
        if (k.name == "plain") cs = &k;
    }
    assert(fs && cs);
    using brass::target::SpirvDescriptorKind;
    // Only what the stage reads is bound; the kernel reading none keeps its CPU build.
    assert(fs->spirv.descriptors.size() == 5);
    for (const auto& b : fs->spirv.descriptors) {
        if (b.set == 0) assert(b.kind == SpirvDescriptorKind::UniformBuffer);
        if (b.set == 2) assert(b.kind == SpirvDescriptorKind::StorageBuffer && b.binding == 5);
    }
    assert(cs->spirv.descriptors.empty() && cs->has_cpu_build());
    for (const auto& p : fs->params) assert(p.name == "dir");
    // Every resource reflected, with a uniform struct's std140 offsets.
    assert(res.resources.size() == 5);
    assert(res.resources[0].name == "camera" && res.resources[0].module == "scene");
    const StructDef* cam = res.types.find_struct(res.resources[0].type.struct_id);
    assert(cam);
    assert(res.types.block_field_offset(*cam, "eye", true) == 16);
    assert(res.types.block_field_offset(*cam, "frame", true) == 32);
    assert(res.types.block_layout(res.resources[0].type.element_type(), true).size == 48);

    // A module-level value that is no resource, one without a binding, a
    // read-only buffer written and an unexported module's resource refused.
    Compiler bad;
    for (const char* src_bad : {
             "@binding(0) var x: f32;",
             "var c: uniform<vec4<f32>>;",
             "@binding(0) var b: read_buffer<f32>;\n@fragment fn f() { b[0] = 1.0; }",
         }) {
        auto r = bad.compile_source(src_bad, "bad_resource.bk");
        if (r.ok) std::cerr << "module resources: accepted\n" << src_bad << "\n";
        assert(!r.ok);
    }
}

void test_const_pruning() {
    const char* src = R"(
        struct Camera { tint: vec4<f32> }
        @binding(0, 0) var camera: uniform<Camera>;
        @binding(0, 1) var indirect_buf: read_buffer<vec4<f32>>;
        @binding(0, 2) var extra_buf: read_buffer<vec4<f32>>;
        fn mesh_impl<const INDIRECT: i32, const WRITE_DEPTH: i32>(uv: vec2<f32>, extra_flag: bool) {
            set_frag_output(0, camera.tint);
            if ((INDIRECT & 1) != 0) { set_frag_output(1, indirect_buf[0]); }
            if (extra_flag) { set_frag_output(2, extra_buf[0]); }
            if (WRITE_DEPTH != 0) { set_frag_depth(uv.x); }
        }
        @fragment fn mesh_main(@location(0) uv: vec2<f32>) { mesh_impl<0, 0>(uv, false); }
        @fragment fn mesh_indirect_main(@location(0) uv: vec2<f32>) { mesh_impl<1, 1>(uv, true); }
    )";
    CompileOptions opts;
    opts.emit_spirv_disassembly = true;
    auto res = compile_source(src, "const_pruning.bk", opts);
    if (!res.ok) std::cerr << res.error_message() << "\n";
    assert(res.ok);
    require_valid(res);
    const CompiledKernel* direct = res.find_kernel("mesh_main");
    const CompiledKernel* indirect = res.find_kernel("mesh_indirect_main");
    assert(direct && indirect);
    auto has_depth_replacing = [](const std::string& dis) {
        std::istringstream lines(dis);
        for (std::string line; std::getline(lines, line);) {
            std::istringstream w(line);
            std::string o, id, v, more;
            if (w >> o >> id >> v && !(w >> more) && o == "OpExecutionMode" && v == "12") return true;
        }
        return false;
    };
    assert(direct->spirv.descriptors.size() == 1);
    assert(direct->spirv.descriptors[0].set == 0 && direct->spirv.descriptors[0].binding == 0);
    assert(direct->spirv_disassembly.find("out_loc0") != std::string::npos);
    assert(direct->spirv_disassembly.find("out_loc1") == std::string::npos);
    assert(direct->spirv_disassembly.find("out_loc2") == std::string::npos);
    assert(direct->spirv_disassembly.find("gl_FragDepth") == std::string::npos);
    assert(!has_depth_replacing(direct->spirv_disassembly));
    assert(indirect->spirv.descriptors.size() == 3);
    assert(indirect->spirv_disassembly.find("out_loc0") != std::string::npos);
    assert(indirect->spirv_disassembly.find("out_loc1") != std::string::npos);
    assert(indirect->spirv_disassembly.find("out_loc2") != std::string::npos);
    assert(indirect->spirv_disassembly.find("gl_FragDepth") != std::string::npos);
    assert(has_depth_replacing(indirect->spirv_disassembly));
}

void test_compute_shared_and_atomics() {
    // 1. Histogram kernel: module-level shared bins, shared atomic_add,
    // workgroup_barrier(), buffer atomic_add, and num_workgroups().
    const char* hist_src = R"(
        @binding(0, 0) var samples: read_buffer<u32>;
        @binding(0, 1) var hist_out: buffer<u32>;
        shared bins: array<u32, 16>;
        shared wg_done: bool;

        @compute @workgroup_size(64, 1, 1)
        fn histogram() {
            let lid: u32 = u32(local_id_x());
            let gid: u32 = u32(global_id_x());
            if (lid < 16u) {
                bins[lid] = 0u;
            }
            if (lid == 0u) {
                wg_done = false;
            }
            workgroup_barrier();

            let n: u32 = u32(samples.len());
            if (gid < n) {
                let b: u32 = samples[gid] & 15u;
                bins.atomic_add(b, 1u);
            }
            workgroup_barrier();

            if (lid == 0u) {
                wg_done = true;
            }
            workgroup_barrier();

            if (wg_done && lid < 16u) {
                hist_out.atomic_add(lid, bins[lid]);
            }
            if (gid == 0u) {
                hist_out[16] = u32(num_workgroups().x);
            }
        }
    )";
    CompileOptions opts;
    opts.emit_spirv_disassembly = true;
    auto hist_res = compile_source(hist_src, "histogram.bk", opts);
    if (!hist_res.ok) std::cerr << hist_res.error_message() << "\n";
    assert(hist_res.ok);
    require_valid(hist_res);
    const CompiledKernel* hist_k = hist_res.find_kernel("histogram");
    assert(hist_k && hist_k->has_cpu_build());

    std::vector<uint32_t> samples_data(256);
    std::vector<uint32_t> expected_hist(17, 0);
    for (uint32_t i = 0; i < 256; ++i) {
        samples_data[i] = (i * 7u + 3u) & 15u;
        expected_hist[samples_data[i]] += 1;
    }
    expected_hist[16] = 4; // 256 / 64 = 4 workgroups
    std::vector<uint32_t> hist_out(17, 0);
    std::vector<KernelArg> hist_args = {
        KernelArg::buffer(static_cast<const void*>(samples_data.data()), samples_data.size() * sizeof(uint32_t)),
        KernelArg::buffer(hist_out.data(), hist_out.size() * sizeof(uint32_t)),
    };
    if (brass::gpu::vulkan_available()) {
        auto rep = hist_k->compare_cpu_gpu(GridShape(256, 1, 1), hist_args);
        if (!rep.ok) std::cerr << "histogram parity: " << rep.message << "\n";
        assert(rep.ok);
        for (size_t i = 0; i < 17; ++i) {
            assert(hist_out[i] == expected_hist[i]);
        }
    }

    // 2. Bitset atomic_or (shadow_mark style) plus atomic_and, atomic_xor,
    // atomic_min, atomic_max, atomic_exchange, atomic_cas on @binding buffer<u32>.
    const char* bit_src = R"(
        @binding(0, 0) var tile_indices: read_buffer<u32>;
        @binding(0, 1) var bitset: buffer<u32>;
        @binding(0, 2) var stats: buffer<u32>;

        @compute @workgroup_size(64, 1, 1)
        fn mark_bits() {
            let gid: u32 = u32(global_id_x());
            if (gid < u32(tile_indices.len())) {
                let tile: u32 = tile_indices[gid];
                let word: u32 = tile >> 5u;
                let mask: u32 = 1u << (tile & 31u);
                bitset.atomic_or(word, mask);
                stats.atomic_min(0, tile);
                stats.atomic_max(1, tile);
                stats.atomic_xor(2, tile);
                stats.atomic_and(3, tile | 0xFFFFFF00u);
            }
            if (gid == 0u) {
                stats.atomic_exchange(4, 42u);
                stats.atomic_cas(5, 0u, 99u);
            }
        }
    )";
    auto bit_res = compile_source(bit_src, "bitset.bk", opts);
    if (!bit_res.ok) std::cerr << bit_res.error_message() << "\n";
    assert(bit_res.ok);
    require_valid(bit_res);
    const CompiledKernel* bit_k = bit_res.find_kernel("mark_bits");
    assert(bit_k && bit_k->has_cpu_build());

    std::vector<uint32_t> tiles(128);
    std::vector<uint32_t> expected_bits(8, 0);
    for (uint32_t i = 0; i < 128; ++i) {
        tiles[i] = (i * 3u + 5u) & 255u;
        expected_bits[tiles[i] >> 5u] |= (1u << (tiles[i] & 31u));
    }
    std::vector<uint32_t> bitset_out(8, 0);
    std::vector<uint32_t> stats_out = {0xFFFFFFFFu, 0u, 0u, 0xFFFFFFFFu, 0u, 0u};
    std::vector<KernelArg> bit_args = {
        KernelArg::buffer(static_cast<const void*>(tiles.data()), tiles.size() * sizeof(uint32_t)),
        KernelArg::buffer(bitset_out.data(), bitset_out.size() * sizeof(uint32_t)),
        KernelArg::buffer(stats_out.data(), stats_out.size() * sizeof(uint32_t)),
    };
    if (brass::gpu::vulkan_available()) {
        auto rep = bit_k->compare_cpu_gpu(GridShape(128, 1, 1), bit_args);
        if (!rep.ok) std::cerr << "bitset parity: " << rep.message << "\n";
        assert(rep.ok);
        for (size_t i = 0; i < 8; ++i) {
            assert(bitset_out[i] == expected_bits[i]);
        }
        assert(stats_out[4] == 42u && stats_out[5] == 99u);
    }

    // 3. 2D shared workgroup array: `shared c: array<array<vec3f, 64>, 6>`
    // (atmosphere_skylight tree reduction).
    const char* sky_src = R"(
        @binding(0, 0) var sh_out: buffer<vec4f>;

        @compute @workgroup_size(8, 8, 1)
        fn reduce_skylight() {
            shared c: array<array<vec3f, 64>, 6>;
            let i: i32 = local_invocation_index();
            for (var k: i32 = 0; k < 6; k += 1) {
                c[k][i] = vec3f(f32(k + 1), f32(i), f32(k * 2 + 1));
            }
            workgroup_barrier();

            var s: i32 = 32;
            while (s > 0) {
                if (i < s) {
                    for (var k: i32 = 0; k < 6; k += 1) {
                        c[k][i] = c[k][i] + c[k][i + s];
                    }
                }
                workgroup_barrier();
                s = s >> 1;
            }
            if (i < 6) {
                sh_out[i] = vec4f(c[i][0], 1.0);
            }
        }
    )";
    auto sky_res = compile_source(sky_src, "skylight.bk", opts);
    if (!sky_res.ok) std::cerr << sky_res.error_message() << "\n";
    assert(sky_res.ok);
    require_valid(sky_res);
    const CompiledKernel* sky_k = sky_res.find_kernel("reduce_skylight");
    assert(sky_k && sky_k->has_cpu_build());

    std::vector<float> sh_out(6 * 4, 0.0f);
    std::vector<KernelArg> sky_args = {
        KernelArg::buffer(sh_out.data(), sh_out.size() * sizeof(float)),
    };
    if (brass::gpu::vulkan_available()) {
        auto rep = sky_k->compare_cpu_gpu(GridShape(8, 8, 1), sky_args);
        if (!rep.ok) std::cerr << "skylight parity: " << rep.message << "\n";
        assert(rep.ok);
        for (int k = 0; k < 6; ++k) {
            assert(sh_out[k * 4 + 0] == float((k + 1) * 64));
            assert(sh_out[k * 4 + 1] == float(63 * 64 / 2));
            assert(sh_out[k * 4 + 2] == float((k * 2 + 1) * 64));
            assert(sh_out[k * 4 + 3] == 1.0f);
        }
    }
}

void test_dynamic_local_and_const_arrays() {
    // 1. 14-entry const table indexed by a loop variable, plus local array<vec3f, 6> (SkySh replacement).
    const char* src = R"(
        const WEIGHTS: array<f32, 14> = array<f32, 14>(
            1.0, 2.5, 3.25, 4.75, 5.5, 6.125, 7.875,
            8.0, 9.5, 10.25, 11.75, 12.5, 13.125, 14.375
        );

        fn eval_sky_sh(sh: array<vec3f, 6>, dir: vec3f) -> vec3f {
            let weights: array<f32, 6> = array<f32, 6>(
                max(0.0, dir.x), max(0.0, -dir.x),
                max(0.0, dir.y), max(0.0, -dir.y),
                max(0.0, dir.z), max(0.0, -dir.z)
            );
            var sum: vec3f = vec3f(0.0);
            for (var i: i32 = 0; i < 6; i += 1) {
                sum += sh[i] * weights[i];
            }
            return sum;
        }

        @kernel @grid(1)
        fn eval_table_and_sh(g: grid<1>, out: write_store<vec4f, 1>) {
            let x: i32 = g.x();
            var tbl_acc: f32 = 0.0;
            for (var i: i32 = 0; i < 14; i += 1) {
                let idx: i32 = (i + x) % 14;
                tbl_acc += WEIGHTS[idx] * f32(i + 1);
            }

            var sh: array<vec3f, 6>;
            for (var k: i32 = 0; k < 6; k += 1) {
                sh[k] = vec3f(f32(k + 1), f32(k * 2 + 1), f32(x + k));
            }
            let dir: vec3f = normalize(vec3f(f32(x) - 7.5, 2.0, -3.0));
            let col: vec3f = eval_sky_sh(sh, dir);
            out.write(vec4f(col, tbl_acc));
        }
    )";
    CompileOptions opts;
    opts.emit_spirv_disassembly = true;
    auto res = compile_source(src, "dyn_arrays.bk", opts);
    if (!res.ok) std::cerr << res.error_message() << "\n";
    assert(res.ok);
    require_valid(res);

    const CompiledKernel* k = res.find_kernel("eval_table_and_sh");
    assert(k && k->has_cpu_build());
    assert(k->spirv_disassembly.find("OpConstantComposite") != std::string::npos);
    assert(k->spirv_disassembly.find("OpAccessChain") != std::string::npos);
    // Neither WEIGHTS[idx] nor sh[i] / weights[i] should emit a float OpSelect ladder.
    assert(k->spirv_disassembly.find("OpSelect %50") == std::string::npos);
    size_t select_count = 0;
    for (size_t pos = 0; (pos = k->spirv_disassembly.find("OpSelect ", pos)) != std::string::npos; pos += 9) {
        ++select_count;
    }
    assert(select_count <= 9); // only loop-header bool materializations, no array ladder
    size_t fn_pos = k->spirv_disassembly.find("OpFunction ");
    assert(fn_pos != std::string::npos);
    size_t inst_count = 0;
    for (size_t pos = fn_pos; (pos = k->spirv_disassembly.find('\n', pos)) != std::string::npos; ++pos) {
        ++inst_count;
    }
    assert(inst_count < 300);

    std::vector<float> out_data(16 * 4, 0.0f);
    std::vector<KernelArg> args = {KernelArg::store(out_data)};
    if (brass::gpu::vulkan_available()) {
        auto rep = k->compare_cpu_gpu(GridShape(16), args, 1e-5, 1e-5);
        if (!rep.ok) std::cerr << "dyn_arrays parity: " << rep.message << "\n";
        assert(rep.ok && rep.ran_gpu);
    }
}

// A multisampled image (a G-buffer drawn at MSAA) fetched sample by sample,
// combined and separate; anything but a fetch of one is refused.
void test_multisampled_fetch() {
    const char* src = R"(
        @binding(0, 0) var normals: sampler2d_ms<vec4<f32>>;
        @binding(0, 1) var ids: texture2d_ms<u32>;
        @fragment fn shade(push: vec4<f32>) {
            let px = vec2<i32>(frag_coord().x as i32, frag_coord().y as i32);
            var sum: vec4<f32> = vec4<f32>(0.0);
            for (var s: i32 = 0; s < (push.x as i32); s += 1) {
                sum += normals.fetch(px, s) * (ids.fetch(px, s) as f32);
            }
            set_frag_color(sum);
        }
    )";
    auto res = compile_source(src, "ms.bk");
    if (!res.ok) std::cerr << res.error_message() << "\n";
    assert(res.ok);
    require_valid(res);
    const auto& desc = res.kernels[0].spirv.descriptors;
    assert(desc.size() == 2);
    for (const auto& b : desc) assert(b.multisampled && !b.arrayed);

    for (const char* bad : {
             "@fragment fn f(@binding(0) t: sampler2d_ms<vec4<f32>>) { set_frag_color(t.sample(vec2<f32>(0.0, 0.0))); }",
             "@fragment fn f(@binding(0) t: sampler2d_ms<vec4<f32>>) { let s = t.size(0); set_frag_color(vec4<f32>(0.0)); }",
         }) {
        auto r = compile_source(bad, "bad_ms.bk");
        if (r.ok) std::cerr << "multisampled: accepted\n" << bad << "\n";
        assert(!r.ok);
    }
}
