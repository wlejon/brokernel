#include "brokernel/brokernel.h"
#include "brokernel/compile_cache.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <vector>

using namespace brokernel;

#define CHECK(cond)                                                                                     \
    do {                                                                                                \
        if (!(cond)) {                                                                                  \
            std::cerr << "FAIL [" << __FILE__ << ":" << __LINE__ << "]: " << #cond << "\n";             \
            std::exit(1);                                                                               \
        }                                                                                               \
    } while (0)

#define CHECK_NEAR(a, b, eps) CHECK(std::fabs(static_cast<double>(a) - static_cast<double>(b)) <= (eps))

namespace {

void test_ref_params_and_local_place_aliasing() {
    const char* src = R"BK(
        struct Pose {
            q: [vec4<f32>; 16],
            t: [vec3<f32>; 16],
            scale: f32,
        }

        fn set_joint(p: &mut Pose, idx: i32, qv: vec4<f32>, tv: vec3<f32>) {
            p.q[idx] = qv;
            p.t[idx] = tv;
        }

        fn forward_set(p: &mut Pose, idx: i32, s: f32) {
            set_joint(&mut p, idx, vec4<f32>(s, s + 1.0, s + 2.0, 1.0), vec3<f32>(s * 2.0, s * 3.0, s * 4.0));
            p.scale += s;
        }

        fn sum_joint(p: &Pose, idx: i32) -> f32 {
            let q: vec4<f32> = p.q[idx];
            let t: vec3<f32> = p.t[idx];
            return q.x + q.y + q.z + q.w + t.x + t.y + t.z + p.scale;
        }

        @kernel
        fn k_pose(idx: i32, s: f32) -> f32 {
            var pose: Pose = Pose { scale: 1.0 };
            forward_set(&mut pose, idx, s);
            return sum_joint(&pose, idx);
        }

        fn accum_loop(acc: &mut vec3<f32>, delta: vec3<f32>) {
            acc.x += delta.x;
            acc.y += delta.y;
            acc.z += delta.z;
        }

        @kernel @grid(1)
        fn k_loop_ref(n: i32) -> f32 {
            let x: f32 = grid_x() as f32;
            var v: vec3<f32> = vec3<f32>(0.0, 0.0, 0.0);
            for i in 0..n {
                accum_loop(&mut v, vec3<f32>(x + (i as f32), 1.0, 2.0));
            }
            return v.x + v.y + v.z;
        }
    )BK";

    Compiler c;
    CompileOptions opts;
    opts.emit_spirv = true;
    opts.compile_cpu = true;
    CompileResult r = c.compile_source(src, "ref_test.bk", opts);
    if (!r.ok) {
        std::cerr << r.error_message() << "\n";
        CHECK(false);
    }
    const CompiledKernel* kp = r.find_kernel("k_pose");
    CHECK(kp != nullptr);
    const float got = kp->eval_f32({KernelArg(5), KernelArg(3.0f)});
    // q=(3,4,5,1)->13, t=(6,9,12)->27, scale=4 => 44
    CHECK_NEAR(got, 44.0f, 1e-4f);

    const CompiledKernel* kl = r.find_kernel("k_loop_ref");
    CHECK(kl != nullptr);
    std::vector<float> out(32, 0.0f);
    std::string err;
    CHECK(kl->dispatch_cpu(GridShape(32, 1, 1), {KernelArg(4)}, out.data(), &err));
    for (int i = 0; i < 32; ++i) {
        // sum_{k=0..3} ((i + k) + 1 + 2) = 4*i + 6 + 12 = 4*i + 18
        CHECK_NEAR(out[i], 4.0f * i + 18.0f, 1e-4f);
    }
    std::cout << "  &T / &mut T (LocalPlace aliasing, nested, SIMD loop): ok\n";
}

void test_ref_sema_errors() {
    auto expect_fail = [](const char* src, const char* label) {
        Compiler c;
        CompileOptions opts;
        opts.emit_spirv = false;
        opts.compile_cpu = false;
        CompileResult r = c.compile_source(src, "err.bk", opts);
        if (r.ok) {
            std::cerr << "Expected compile failure for: " << label << "\n";
            CHECK(false);
        }
    };
    expect_fail(R"BK(
        fn bad(x: &f32) { x = 2.0; }
        @kernel fn k() -> f32 { var a: f32 = 1.0; bad(&a); return a; }
    )BK", "mutating immutable &T");
    expect_fail(R"BK(
        fn bump(x: &mut f32) { x += 1.0; }
        @kernel fn k() -> f32 { let a: f32 = 1.0; bump(&mut a); return a; }
    )BK", "&mut on let");
    expect_fail(R"BK(
        fn both(a: &mut f32, b: &mut f32) { a += 1.0; b += 2.0; }
        @kernel fn k() -> f32 { var x: f32 = 1.0; both(&mut x, &mut x); return x; }
    )BK", "duplicate &mut aliasing");
    expect_fail(R"BK(
        @kernel fn k(x: &mut f32) -> f32 { return x; }
    )BK", "&mut on entry kernel");
    std::cout << "  &T / &mut T sema rejections: ok\n";
}

void test_dynamic_vec_index_and_vec_casts() {
    const char* src = R"BK(
        @kernel
        fn k_vec_idx(v: vec4<f32>, ri: i32, wi: i32, wv: f32) -> f32 {
            var m: vec4<f32> = v;
            m[wi] = wv;
            let iv: vec4<i32> = vec4<i32>(m);
            let fv: vec4<f32> = vec4<f32>(iv);
            return fv[ri];
        }
    )BK";
    Compiler c;
    CompileOptions opts;
    opts.emit_spirv = true;
    opts.compile_cpu = true;
    CompileResult r = c.compile_source(src, "vec_idx.bk", opts);
    if (!r.ok) {
        std::cerr << r.error_message() << "\n";
        CHECK(false);
    }
    const CompiledKernel* k = r.find_kernel("k_vec_idx");
    CHECK(k != nullptr);
    const KernelArg v = KernelArg::vec4f(1.2f, 2.7f, 3.9f, 4.1f);
    const float got = k->eval_f32({v, KernelArg(2), KernelArg(2), KernelArg(9.8f)});
    CHECK_NEAR(got, 9.0f, 1e-4f);
    const float got0 = k->eval_f32({v, KernelArg(1), KernelArg(2), KernelArg(9.8f)});
    CHECK_NEAR(got0, 2.0f, 1e-4f);
    std::cout << "  dynamic v[i] & vecN<T>(other_vec): ok\n";
}

void test_std_quat_and_hash() {
    const char* src = R"BK(
        import std::quat::*;
        import std::hash::*;

        @kernel
        fn k_quat(angle: f32) -> vec3<f32> {
            let qz: vec4<f32> = q_from_axis_angle(vec3<f32>(0.0, 0.0, 1.0), angle);
            let qhalf: vec4<f32> = q_slerp(q_id(), qz, 0.5);
            let q2: vec4<f32> = q_mul(qhalf, qhalf);
            let dq: DualQuat = dq_from_pose(q2, vec3<f32>(1.0, 2.0, 3.0));
            return dq_transform(dq, vec3<f32>(1.0, 0.0, 0.0));
        }

        @kernel
        fn k_mat_quat() -> vec3<f32> {
            // 90 deg rotation around Z: r0=(0,-1,0), r1=(1,0,0), r2=(0,0,1)
            let q: vec4<f32> = q_from_mat3_rows(
                vec3<f32>(0.0, -1.0, 0.0),
                vec3<f32>(1.0, 0.0, 0.0),
                vec3<f32>(0.0, 0.0, 1.0)
            );
            return q_rot(q, vec3<f32>(1.0, 0.0, 0.0));
        }

        @kernel
        fn k_hash(x: i32, y: i32, z: i32) -> vec4<f32> {
            let h1: f32 = hash11(mix32(pcg(x as u32)));
            let h2: f32 = hash21(vec2<i32>(x, y), 7u);
            let h3: f32 = hash31(vec3<i32>(x, y, z), 13u);
            let h4: vec4<f32> = hash34(vec3<i32>(x, y, z), 19u);
            return vec4<f32>(h1, h2, h3, h4.w);
        }
    )BK";
    Compiler c;
    CompileOptions opts;
    opts.emit_spirv = true;
    opts.compile_cpu = true;
    CompileResult r = c.compile_source(src, "quat_hash.bk", opts);
    if (!r.ok) {
        std::cerr << r.error_message() << "\n";
        CHECK(false);
    }
    const CompiledKernel* kq = r.find_kernel("k_quat");
    CHECK(kq != nullptr);
    float out3[3] = {};
    std::string err;
    CHECK(kq->eval_cpu({KernelArg(1.57079632679f)}, out3, &err));
    // rotate (1,0,0) by 90 deg around Z -> (0,1,0), plus translation (1,2,3) -> (1,3,3)
    CHECK_NEAR(out3[0], 1.0f, 1e-4f);
    CHECK_NEAR(out3[1], 3.0f, 1e-4f);
    CHECK_NEAR(out3[2], 3.0f, 1e-4f);

    const CompiledKernel* km = r.find_kernel("k_mat_quat");
    CHECK(km != nullptr);
    CHECK(km->eval_cpu({}, out3, &err));
    CHECK_NEAR(out3[0], 0.0f, 1e-4f);
    CHECK_NEAR(out3[1], 1.0f, 1e-4f);
    CHECK_NEAR(out3[2], 0.0f, 1e-4f);

    const CompiledKernel* kh = r.find_kernel("k_hash");
    CHECK(kh != nullptr);
    float out4[4] = {};
    CHECK(kh->eval_cpu({KernelArg(11), KernelArg(-5), KernelArg(42)}, out4, &err));
    for (int i = 0; i < 4; ++i) {
        CHECK(out4[i] >= 0.0f && out4[i] < 1.0f);
    }
    std::cout << "  std::quat & std::hash: ok\n";
}

void test_entry_names_and_parallel_dispatch() {
    const char* src = R"BK(
        @kernel @grid(2) fn k_a(bias: f32) -> f32 { return (grid_x() as f32) * 0.5 + (grid_y() as f32) * 3.0 + bias; }
        @kernel @grid(2) fn k_b(bias: f32) -> f32 { return missing_uncompiled_hook(bias); }
        @kernel @grid(2) fn k_c(bias: f32) -> f32 { return bias * 3.0; }
    )BK";
    Compiler c;
    CompileOptions opts;
    opts.emit_spirv = true;
    opts.compile_cpu = true;
    opts.entry_names = {"k_a", "k_c"};
    CompileResult r = c.compile_source(src, "multi.bk", opts);
    CHECK(r.ok);
    CHECK(r.kernels.size() == 2);
    CHECK(r.find_kernel("k_a") != nullptr);
    CHECK(r.find_kernel("k_b") == nullptr);
    CHECK(r.find_kernel("k_c") != nullptr);

    // Parallel dispatch_cpu (>= 32768 cells: 256x256 = 65536)
    const CompiledKernel* ka = r.find_kernel("k_a");
    std::vector<float> out(256 * 256, 0.0f);
    std::string err;
    CHECK(ka->dispatch_cpu(GridShape(256, 256, 1), {KernelArg(1.25f)}, out.data(), &err));
    for (int y = 0; y < 256; y += 17) {
        for (int x = 0; x < 256; x += 19) {
            const float expected = x * 0.5f + y * 3.0f + 1.25f;
            CHECK_NEAR(out[y * 256 + x], expected, 1e-4f);
        }
    }
    std::cout << "  entry_names multi-entry & parallel dispatch_cpu: ok\n";
}

void test_warm_cache_prove_and_direct_mir() {
    namespace fs = std::filesystem;
    fs::path tmp = fs::temp_directory_path() / "brokernel_warm_cache_test";
    std::error_code ec;
    fs::remove_all(tmp, ec);

    const char* src = R"BK(
        @kernel
        fn k_safe(x: f32) -> f32 {
            let d: f32 = x * x + 1.0;
            return x / d;
        }
    )BK";

    CompileOptions opts;
    opts.emit_spirv = true;
    opts.compile_cpu = true;
    set_compile_cache(CompileCacheConfig{.dir = tmp});

    {
        Compiler c1;
        CompileResult r1 = c1.compile_source(src, "warm.bk", opts);
        CHECK(r1.ok);
        CHECK(r1.cache_status == CacheStatus::Miss);
    }
    {
        Compiler c2;
        CompileResult r2 = c2.compile_source(src, "warm.bk", opts);
        CHECK(r2.ok);
        CHECK(r2.cache_status == CacheStatus::Hit);
        const CompiledKernel* k = r2.find_kernel("k_safe");
        CHECK(k != nullptr);

        // Warm-cache prove() must lazily rebuild GPU MIR and prove no div-by-zero
        KernelProveOptions popts;
        KernelProveReport rep = k->prove(popts);
        CHECK(rep.supported);
        CHECK(rep.counterexamples == 0);
        CHECK(rep.findings.empty());

        // Warm-cache direct CPU MIR must also work for exportNative inlining
        std::shared_ptr<const brass::Module> mir;
        std::string entry;
        std::string err;
        CHECK(k->ensure_direct_cpu_mir(mir, entry, &err));
        CHECK(mir != nullptr && !entry.empty());
    }

    set_compile_cache({});
    fs::remove_all(tmp, ec);
    std::cout << "  warm disk-cache prove() & direct CPU MIR: ok\n";
}

void test_varm_guarded_scalar_to_varying_in_loop() {
    // Regression: a heavy varying `if` arm (containing a loop -> varm_run/varm_done)
    // inside an outer loop that assigns uniform scalar constants to outer `var`s
    // must type varm_done's phi as vector (matching build_select(arm_mask, ...))
    // so both varm_done/loop_exit branches and outer loop vplan widening verify.
    const char* src = R"(
@kernel @cpu @grid(1)
fn k_guarded(g: grid<1>, out: write_store<i32, 1>) {
    let idx = g.x();
    var flag: i32 = 0;
    var acc: i32 = 0;
    for (var outer: i32 = 0; outer < 2; outer += 1) {
        if ((idx + outer) % 2 == 0) {
            var s: i32 = 0;
            for (var k: i32 = 0; k < 4; k += 1) {
                s += k;
            }
            flag = 1;
            acc += s + 10;
        }
    }
    out[idx] = flag * 100 + acc;
}
)";
    Compiler c;
    CompileOptions opts;
    opts.emit_spirv = false;
    opts.compile_cpu = true;
    CompileResult r = c.compile_source(src, "guarded.bk", opts);
    CHECK(r.ok && r.kernels.size() == 1);
    const CompiledKernel* k = r.find_kernel("k_guarded");
    CHECK(k != nullptr && k->cpu_grid_fn().is_valid());

    std::vector<int32_t> out(16, -1);
    std::string err;
    const bool ok = k->dispatch_cpu(GridShape(16), {KernelArg::store(out)}, nullptr, &err);
    CHECK(ok);
    // Every lane hits the `if` on exactly one of outer=0 or outer=1:
    // s = 0+1+2+3 = 6, acc = 16, flag = 1 -> 116.
    for (size_t i = 0; i < out.size(); ++i) {
        CHECK(out[i] == 116);
    }
    std::cout << "  varm guarded scalar->varying in loop: ok\n";
}

void test_runtime_knob_no_const_fold_in_let_if_select() {
    // Regression: in runtime_knobs mode, Sema must not constant-fold expressions
    // referencing a @knob against its default literal inside `let`, `if`,
    // ternary `?:`, or `select(...)`.
    const char* src = R"(
@knob pub const STEP: f32 = 0.0;
const THIN: f32 = 0.25;

fn eval_body(x: f32) -> f32 {
    let bed = STEP * THIN;
    var acc: f32 = x / bed;
    if (STEP > 10.0) {
        acc += 100.0;
    }
    acc += (STEP > 50.0) ? 1000.0 : 10.0;
    acc += select(STEP > 50.0, 10000.0, 1.0);
    return acc;
}

@kernel @cpu
fn k_pt(x: f32) -> f32 {
    return eval_body(x);
}

@kernel @cpu @grid(1)
fn k_grid(g: grid<1>, out: write_store<f32, 1>) {
    out[g.x()] = eval_body(f32(g.x() + 1) * 10.0);
}
)";
    Compiler c;
    CompileOptions opts;
    opts.emit_spirv = false;
    opts.compile_cpu = true;
    opts.runtime_knobs = true;
    CompileResult r = c.compile_source(src, "rt_knob_no_fold.bk", opts);
    CHECK(r.ok);
    const CompiledKernel* k_pt = r.find_kernel("k_pt");
    const CompiledKernel* k_grid = r.find_kernel("k_grid");
    CHECK(k_pt != nullptr && k_grid != nullptr);

    std::string err;
    // STEP = 20.0 -> bed = 5.0, if(20>10) true (+100), ternary false (+10), select false (+1)
    // eval_body(x) = x / 5.0 + 111.0
    CHECK(k_pt->set_knobs({{"STEP", ConstValue::from_f32(20.0f)}}));
    CHECK(k_grid->set_knobs({{"STEP", ConstValue::from_f32(20.0f)}}));
    float pt_out = 0.0f;
    CHECK(k_pt->eval_cpu({KernelArg(25.0f)}, &pt_out, &err));
    CHECK(std::fabs(pt_out - 116.0f) < 1e-4f);

    std::vector<float> grid_out(16, 0.0f);
    CHECK(k_grid->dispatch_cpu(GridShape(16), {KernelArg::store(grid_out)}, nullptr, &err));
    for (size_t i = 0; i < grid_out.size(); ++i) {
        const float expected = (static_cast<float>(i + 1) * 10.0f) / 5.0f + 111.0f;
        CHECK(std::fabs(grid_out[i] - expected) < 1e-4f);
    }

    // STEP = 100.0 -> bed = 25.0, if true (+100), ternary true (+1000), select true (+10000)
    // eval_body(x) = x / 25.0 + 11100.0
    CHECK(k_pt->set_knobs({{"STEP", ConstValue::from_f32(100.0f)}}));
    CHECK(k_grid->set_knobs({{"STEP", ConstValue::from_f32(100.0f)}}));
    CHECK(k_pt->eval_cpu({KernelArg(50.0f)}, &pt_out, &err));
    CHECK(std::fabs(pt_out - 11102.0f) < 1e-3f);

    CHECK(k_grid->dispatch_cpu(GridShape(16), {KernelArg::store(grid_out)}, nullptr, &err));
    for (size_t i = 0; i < grid_out.size(); ++i) {
        const float expected = (static_cast<float>(i + 1) * 10.0f) / 25.0f + 11100.0f;
        CHECK(std::fabs(grid_out[i] - expected) < 1e-3f);
    }
    std::cout << "  runtime knob no const-fold in let/if/select: ok\n";
}

} // namespace

int main() {
    test_ref_params_and_local_place_aliasing();
    test_ref_sema_errors();
    test_dynamic_vec_index_and_vec_casts();
    test_std_quat_and_hash();
    test_entry_names_and_parallel_dispatch();
    test_warm_cache_prove_and_direct_mir();
    test_varm_guarded_scalar_to_varying_in_loop();
    test_runtime_knob_no_const_fold_in_let_if_select();
    std::cout << "test_lang_upgrades: all passed\n";
    return 0;
}
