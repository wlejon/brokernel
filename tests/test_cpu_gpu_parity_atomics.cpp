// CPU vs GPU agreement of atomics on stores, descriptor buffers and shared
// memory (part of test_cpu_gpu_parity).

#include "brokernel/brokernel.h"

#include <brass/target/host_cpu.hpp>

#undef NDEBUG
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <vector>

using namespace brokernel;

void test_atomics_parity() {
    const char* src = R"(
        @kernel @grid(1)
        fn k_atomics(g: grid<1>,
                     s_i32: rw_store<i32, 1>,
                     s_u32: rw_store<u32, 1>,
                     s_f32: rw_store<f32, 1>,
                     exch_i32: rw_store<i32, 1>,
                     exch_u32: rw_store<u32, 1>) {
            let x = g.x();
            let sv: i32 = (x * 7) - 50;
            // Values spanning above 0x80000000u (2147483648u) so signed vs unsigned order differs
            let uv: u32 = 2147483640u + u32(x) * 3u;

            s_i32.atomic_add(0, sv);
            s_i32.atomic_min(1, sv);
            s_i32.atomic_max(2, sv);

            s_u32.atomic_add(0, u32(x + 1));
            s_u32.atomic_min(1, uv);
            s_u32.atomic_max(2, uv);

            s_f32.atomic_add(0, 1.5);

            // Per-cell exchange (deterministic across parallel threads)
            let prev_i = exch_i32.atomic_exchange(x, sv);
            s_i32.atomic_add(3, prev_i);
            let prev_u = exch_u32.atomic_exchange(x, uv);
            s_u32.atomic_add(3, prev_u);
        }
    )";

    auto res = compile_source(src, "atomics.bk");
    if (!res.ok) std::cerr << res.error_message() << "\n";
    assert(res.ok);
    const auto* k = res.find_kernel("k_atomics");
    assert(k != nullptr);
    if (brass::host_has_avx2()) {
        assert(k->cpu_grid_lanes() == 8);
    }

    const uint32_t W = 29;
    std::vector<int32_t> s_i32 = {0, 1000, -1000, 0};
    std::vector<uint32_t> s_u32 = {0u, 0xFFFFFFFFu, 0u, 0u};
    std::vector<float> s_f32 = {0.0f};
    std::vector<int32_t> exch_i32(W, 5);
    std::vector<uint32_t> exch_u32(W, 11u);

    std::vector<KernelArg> args = {
        KernelArg::store(s_i32),
        KernelArg::store(s_u32),
        KernelArg::store(s_f32),
        KernelArg::store(exch_i32),
        KernelArg::store(exch_u32),
    };
    auto rep = k->compare_cpu_gpu(GridShape(W), args, 0.0, 0.0);
    if (!rep.ok) std::cerr << "k_atomics parity failed: " << rep.message << "\n";
    assert(rep.ok && rep.ran_gpu);

    int32_t want_i_sum = 0, want_i_min = 1000, want_i_max = -1000;
    uint32_t want_u_sum = 0u, want_u_min = 0xFFFFFFFFu, want_u_max = 0u;
    for (uint32_t x = 0; x < W; ++x) {
        int32_t sv = static_cast<int32_t>(x) * 7 - 50;
        uint32_t uv = 2147483640u + x * 3u;
        want_i_sum += sv;
        want_i_min = std::min(want_i_min, sv);
        want_i_max = std::max(want_i_max, sv);
        want_u_sum += (x + 1u);
        want_u_min = std::min(want_u_min, uv);
        want_u_max = std::max(want_u_max, uv);
        assert(exch_i32[x] == sv);
        assert(exch_u32[x] == uv);
    }
    assert(s_i32[0] == want_i_sum);
    assert(s_i32[1] == want_i_min);
    assert(s_i32[2] == want_i_max);
    assert(s_i32[3] == static_cast<int32_t>(W) * 5);
    assert(s_u32[0] == want_u_sum);
    assert(s_u32[1] == want_u_min);
    assert(s_u32[2] == want_u_max);
    assert(s_u32[3] == W * 11u);
    assert(s_f32[0] == static_cast<float>(W) * 1.5f);
}

namespace {

// spirv-val --target-env vulkan1.3 on each kernel's module (skipped when the
// tool was not found at configure).
void require_valid_spirv(const CompileResult& res) {
    const std::string tool = BROKERNEL_SPIRV_VAL;
    if (tool.empty()) return;
    for (const auto& k : res.kernels) {
        auto dir = std::filesystem::temp_directory_path();
        auto spv = dir / ("brokernel_parity_" + k.name + ".spv");
        {
            std::ofstream out(spv, std::ios::binary);
            out.write(reinterpret_cast<const char*>(k.spirv.words.data()),
                      static_cast<std::streamsize>(k.spirv.words.size() * sizeof(uint32_t)));
        }
        std::string cmd = "\"" + tool + "\" --target-env vulkan1.3 \"" + spv.string() + "\"";
#ifdef _WIN32
        cmd = "\"" + cmd + "\"";
#endif
        const int rc = std::system(cmd.c_str());
        if (rc != 0) std::cerr << "spirv-val rejected '" << k.name << "'\n";
        assert(rc == 0);
    }
}

const float kNaN = std::numeric_limits<float>::quiet_NaN();

uint32_t bits_of(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

// Negative and positive values with a NaN every 13th.
std::vector<float> contended_values(uint32_t n) {
    std::vector<float> v(n);
    for (uint32_t i = 0; i < n; ++i) {
        v[i] = (i % 13 == 5) ? kNaN : static_cast<float>(static_cast<int32_t>((i * 7919u) % 2001u) - 1000) * 0.37f;
    }
    return v;
}

// min / max ignoring NaN operands, as the atomics do.
float fold_min(float acc, float v) { return std::isnan(v) ? acc : (std::isnan(acc) || v < acc ? v : acc); }
float fold_max(float acc, float v) { return std::isnan(v) ? acc : (std::isnan(acc) || v > acc ? v : acc); }

// f32 atomic_min / atomic_max on rw_store (the CPU's grid loop, the GPU's
// physical-pointer stores).
void test_float_atomic_store() {
    const char* src = R"(
        @kernel @grid(1)
        fn k_fminmax(g: grid<1>, vals: read_store<f32, 1>, zeros: read_store<f32, 1>,
                     acc: rw_store<f32, 1>, cmin: rw_store<f32, 1>, cmax: rw_store<f32, 1>,
                     old_min: write_store<f32, 1>, old_max: write_store<f32, 1>) {
            let x = g.x();
            let v = vals.load(x);
            acc.atomic_min(x % 4, v);
            acc.atomic_max(4 + x % 4, v);
            // Only signed zeros: the stored zero keeps its sign.
            let z = zeros.load(x);
            acc.atomic_min(8, z);
            acc.atomic_max(9, z);
            // A stored NaN is replaced.
            acc.atomic_max(10, v);
            // Uncontended: the old value comes back.
            old_min.write(cmin.atomic_min(x, v));
            old_max.write(atomic_max(cmax, x, v));
        }
    )";
    auto res = compile_source(src, "float_atomics.bk");
    if (!res.ok) std::cerr << res.error_message() << "\n";
    assert(res.ok);
    require_valid_spirv(res);
    const auto* k = res.find_kernel("k_fminmax");
    assert(k != nullptr);
    std::cout << "k_fminmax: CPU grid lanes " << k->cpu_grid_lanes() << "\n";
    if (brass::host_has_avx2()) assert(k->cpu_grid_lanes() == 8);

    const uint32_t W = 4096;
    const std::vector<float> vals = contended_values(W);
    std::vector<float> zeros(W);
    for (uint32_t i = 0; i < W; ++i) zeros[i] = (i % 2) ? -0.0f : 0.0f;
    const std::vector<float> acc0 = {1e30f, 1e30f, 1e30f, 1e30f, -1e30f, -1e30f, -1e30f, -1e30f, -0.0f, 0.0f, kNaN};
    std::vector<float> c0(W);
    for (uint32_t i = 0; i < W; ++i) c0[i] = static_cast<float>(static_cast<int32_t>(i % 37) - 18) * 10.0f;

    auto check = [&](const std::vector<float>& acc, const std::vector<float>& cmin, const std::vector<float>& cmax,
                     const std::vector<float>& old_min, const std::vector<float>& old_max) {
        std::vector<float> want(acc0);
        for (uint32_t i = 0; i < W; ++i) {
            want[i % 4] = fold_min(want[i % 4], vals[i]);
            want[4 + i % 4] = fold_max(want[4 + i % 4], vals[i]);
            want[10] = fold_max(want[10], vals[i]);
            assert(old_min[i] == c0[i] && old_max[i] == c0[i]);
            assert(bits_of(cmin[i]) == bits_of(fold_min(c0[i], vals[i])));
            assert(bits_of(cmax[i]) == bits_of(fold_max(c0[i], vals[i])));
        }
        for (size_t j = 0; j < 8; ++j) assert(acc[j] == want[j]);
        assert(bits_of(acc[8]) == 0x80000000u);   // -0.0 stays
        assert(bits_of(acc[9]) == 0u);            // +0.0 stays
        assert(!std::isnan(acc[10]) && acc[10] == want[10]);
    };

    // The CPU on its own.
    {
        std::vector<float> acc(acc0), cmin(c0), cmax(c0), old_min(W), old_max(W);
        std::string err;
        const bool ran = k->dispatch_cpu(GridShape(W),
                                         {KernelArg::store(vals), KernelArg::store(zeros), KernelArg::store(acc),
                                          KernelArg::store(cmin), KernelArg::store(cmax),
                                          KernelArg::store(old_min), KernelArg::store(old_max)},
                                         nullptr, &err);
        if (!ran) std::cerr << "k_fminmax CPU: " << err << "\n";
        assert(ran);
        check(acc, cmin, cmax, old_min, old_max);
    }
    // Both, compared; the GPU's results come back.
    std::vector<float> acc(acc0), cmin(c0), cmax(c0), old_min(W), old_max(W);
    std::vector<KernelArg> args = {KernelArg::store(vals), KernelArg::store(zeros), KernelArg::store(acc),
                                   KernelArg::store(cmin), KernelArg::store(cmax),
                                   KernelArg::store(old_min), KernelArg::store(old_max)};
    auto rep = k->compare_cpu_gpu(GridShape(W), args, 0.0, 0.0);
    if (!rep.ok) std::cerr << "k_fminmax parity failed: " << rep.message << "\n";
    assert(rep.ok && rep.ran_gpu);
    check(acc, cmin, cmax, old_min, old_max);
}

// The game's span gather in float form: the atomics in a helper, called in
// a loop.
void test_float_atomic_helper_loop() {
    const char* src = R"(
        fn gather_span(span: rw_store<f32, 1>, z: i32, over: f32) {
            span.atomic_min(2 * z, over);
            span.atomic_max(2 * z + 1, over);
        }

        @kernel @grid(1)
        fn k_span(g: grid<1>, vals: read_store<f32, 1>, span: rw_store<f32, 1>) {
            let v = vals.load(g.x());
            for (var j: i32 = 0; j < 3; j = j + 1) {
                gather_span(span, j, v + f32(j));
            }
        }
    )";
    auto res = compile_source(src, "float_atomics_span.bk");
    if (!res.ok) std::cerr << res.error_message() << "\n";
    assert(res.ok);
    require_valid_spirv(res);
    const auto* k = res.find_kernel("k_span");
    assert(k != nullptr);

    const uint32_t W = 1024;
    const std::vector<float> vals = contended_values(W);
    const std::vector<float> span0 = {1e30f, -1e30f, 1e30f, -1e30f, 1e30f, -1e30f};
    std::vector<float> want(span0);
    for (uint32_t i = 0; i < W; ++i) {
        for (int j = 0; j < 3; ++j) {
            want[2 * j] = fold_min(want[2 * j], vals[i] + static_cast<float>(j));
            want[2 * j + 1] = fold_max(want[2 * j + 1], vals[i] + static_cast<float>(j));
        }
    }
    {
        std::vector<float> span(span0);
        std::string err;
        assert(k->dispatch_cpu(GridShape(W), {KernelArg::store(vals), KernelArg::store(span)}, nullptr, &err));
        assert(span == want);
    }
    std::vector<float> span(span0);
    std::vector<KernelArg> args = {KernelArg::store(vals), KernelArg::store(span)};
    auto rep = k->compare_cpu_gpu(GridShape(W), args, 0.0, 0.0);
    if (!rep.ok) std::cerr << "k_span parity failed: " << rep.message << "\n";
    assert(rep.ok && rep.ran_gpu);
    assert(span == want);
}

// f32 atomic_min / atomic_max on a descriptor buffer and on shared memory.
void test_float_atomic_buffer_shared() {
    const char* src = R"(
        @binding(0, 0) var vals: read_buffer<f32>;
        @binding(0, 1) var acc: buffer<f32>;
        @binding(0, 2) var cells: buffer<f32>;
        @binding(0, 3) var old: buffer<f32>;
        shared wg: array<f32, 3>;

        @compute @workgroup_size(64, 1, 1)
        fn k_fminmax_buf() {
            let lid = local_id_x();
            let gid = global_id_x();
            if (lid == 0) {
                wg[0] = 1e30;
                wg[1] = -1e30;
                wg[2] = 0.0;
            }
            workgroup_barrier();
            if (gid < vals.len()) {
                let v = vals[gid];
                acc.atomic_min(gid % 4, v);
                acc.atomic_max(4 + gid % 4, v);
                wg.atomic_min(0, v);
                wg.atomic_max(1, v);
                wg.atomic_add(2, 1.0);
                old[gid] = cells.atomic_min(gid, v);
            }
            workgroup_barrier();
            if (lid == 0) {
                acc.atomic_min(8, wg[0]);
                acc.atomic_max(9, wg[1]);
                acc.atomic_add(10, wg[2]);
            }
        }
    )";
    auto res = compile_source(src, "float_atomics_buf.bk");
    if (!res.ok) std::cerr << res.error_message() << "\n";
    assert(res.ok);
    require_valid_spirv(res);
    const auto* k = res.find_kernel("k_fminmax_buf");
    assert(k != nullptr && k->has_cpu_build());

    const uint32_t N = 1024;
    const std::vector<float> vals = contended_values(N);
    const std::vector<float> acc0 = {1e30f, 1e30f, 1e30f, 1e30f, -1e30f, -1e30f, -1e30f, -1e30f, 1e30f, -1e30f, 0.0f};
    std::vector<float> c0(N);
    for (uint32_t i = 0; i < N; ++i) c0[i] = (i % 3 == 0) ? kNaN : static_cast<float>(static_cast<int32_t>(i % 41) - 20);

    auto check = [&](const std::vector<float>& acc, const std::vector<float>& cells, const std::vector<float>& old) {
        std::vector<float> want(acc0);
        for (uint32_t i = 0; i < N; ++i) {
            want[i % 4] = fold_min(want[i % 4], vals[i]);
            want[4 + i % 4] = fold_max(want[4 + i % 4], vals[i]);
            want[8] = fold_min(want[8], vals[i]);
            want[9] = fold_max(want[9], vals[i]);
            want[10] += 1.0f;   // the shared add on i32 words (the variable also takes min / max)
            assert(bits_of(old[i]) == bits_of(c0[i]));
            const float wc = fold_min(c0[i], vals[i]);
            assert(bits_of(cells[i]) == bits_of(wc));
        }
        for (size_t j = 0; j < acc.size(); ++j) assert(acc[j] == want[j]);
    };
    auto make_args = [&](std::vector<float>& acc, std::vector<float>& cells, std::vector<float>& old) {
        return std::vector<KernelArg>{
            KernelArg::buffer(static_cast<const void*>(vals.data()), vals.size() * sizeof(float)),
            KernelArg::buffer(acc.data(), acc.size() * sizeof(float)),
            KernelArg::buffer(cells.data(), cells.size() * sizeof(float)),
            KernelArg::buffer(old.data(), old.size() * sizeof(float)),
        };
    };
    {
        std::vector<float> acc(acc0), cells(c0), old(N, 0.0f);
        std::string err;
        const bool ran = k->dispatch_cpu(GridShape(N, 1, 1), make_args(acc, cells, old), nullptr, &err);
        if (!ran) std::cerr << "k_fminmax_buf CPU: " << err << "\n";
        assert(ran);
        check(acc, cells, old);
    }
    std::vector<float> acc(acc0), cells(c0), old(N, 0.0f);
    auto rep = k->compare_cpu_gpu(GridShape(N, 1, 1), make_args(acc, cells, old), 0.0, 0.0);
    if (!rep.ok) std::cerr << "k_fminmax_buf parity failed: " << rep.message << "\n";
    assert(rep.ok && rep.ran_gpu);
    check(acc, cells, old);
}

// The nearest of many at each of a few places: a depth's bits above an id, in
// a u64, and the same in an i64 whose order is the other way for the top bit.
uint64_t wide_key(uint32_t i) { return (static_cast<uint64_t>((i * 7919u) % 4001u * 1073000u) << 32) | i; }

constexpr const char* kWideKey = R"(
        fn wide_key(i: u32) -> u64 {
            return (u64((i * 7919u) % 4001u * 1073000u) << 32u64) | u64(i);
        }
)";

// One slot's eight words: max, min, add, or, and, xor, exchange, swap.
void fold_wide(std::vector<uint64_t>& u, std::vector<int64_t>& s, uint32_t n) {
    for (uint32_t i = 0; i < n; ++i) {
        const uint64_t k = wide_key(i);
        uint64_t* w = &u[(i % 3) * 8];
        w[0] = std::max(w[0], k);
        w[1] = std::min(w[1], k);
        w[2] += k;
        w[3] |= k;
        w[4] &= k;
        w[5] ^= k;
        s[0] = std::max(s[0], static_cast<int64_t>(k));
        s[1] = std::min(s[1], static_cast<int64_t>(k));
    }
}

const std::vector<uint64_t> kWide0 = [] {
    std::vector<uint64_t> w(24, 0);
    for (int j = 0; j < 3; ++j) w[j * 8 + 1] = w[j * 8 + 4] = ~0ull;
    return w;
}();
const std::vector<int64_t> kSigned0 = {std::numeric_limits<int64_t>::min(), std::numeric_limits<int64_t>::max()};

void check_wide(const std::vector<uint64_t>& u, const std::vector<int64_t>& s, const std::vector<uint64_t>& own, uint32_t n) {
    std::vector<uint64_t> want(kWide0);
    std::vector<int64_t> want_s(kSigned0);
    fold_wide(want, want_s, n);
    for (size_t j = 0; j < 24; ++j) {
        if (j % 8 < 6) assert(u[j] == want[j]);
    }
    assert(s == want_s);
    // Each point's own word: exchanged in, then swapped for twice itself.
    for (uint32_t i = 0; i < n; ++i) assert(own[i] == wide_key(i) * 2u);
}

// A GPU without 64-bit buffer atomics (Apple's before the M3) refuses the kernel by name; its
// CPU half has been checked by then.
bool lacks_wide_atomics(const ParityReport& rep) {
    if (rep.ok || rep.ran_gpu || rep.message.find("shaderBufferInt64Atomics") == std::string::npos) return false;
    std::cout << "[SKIP] the GPU half: " << rep.message << "\n";
    return true;
}

void test_wide_atomic_store() {
    const std::string src = std::string(kWideKey) + R"(
        @kernel @grid(1)
        fn k_wide(g: grid<1>, acc: rw_store<u64, 1>, sgn: rw_store<i64, 1>, own: rw_store<u64, 1>) {
            let k = wide_key(u32(g.x()));
            let s = (g.x() % 3) * 8;
            acc.atomic_max(s, k);
            acc.atomic_min(s + 1, k);
            acc.atomic_add(s + 2, k);
            acc.atomic_or(s + 3, k);
            acc.atomic_and(s + 4, k);
            acc.atomic_xor(s + 5, k);
            sgn.atomic_max(0, i64(k));
            sgn.atomic_min(1, i64(k));
            own.atomic_exchange(g.x(), k);
            own.atomic_cas(g.x(), k, k + k);
            acc.atomic_max(24, k);   // outside: nothing
        }
    )";
    auto res = compile_source(src, "wide_atomics.bk");
    if (!res.ok) std::cerr << res.error_message() << "\n";
    assert(res.ok);
    require_valid_spirv(res);
    const auto* k = res.find_kernel("k_wide");
    assert(k != nullptr);
    const uint32_t W = 4096;
    {
        std::vector<uint64_t> acc(kWide0), own(W, 5);
        std::vector<int64_t> sgn(kSigned0);
        std::string err;
        const bool ran = k->dispatch_cpu(GridShape(W), {KernelArg::store(acc), KernelArg::store(sgn), KernelArg::store(own)}, nullptr, &err);
        if (!ran) std::cerr << "k_wide CPU: " << err << "\n";
        assert(ran);
        check_wide(acc, sgn, own, W);
    }
    std::vector<uint64_t> acc(kWide0), own(W, 5);
    std::vector<int64_t> sgn(kSigned0);
    std::vector<KernelArg> args = {KernelArg::store(acc), KernelArg::store(sgn), KernelArg::store(own)};
    auto rep = k->compare_cpu_gpu(GridShape(W), args, 0.0, 0.0);
    if (lacks_wide_atomics(rep)) return;
    if (!rep.ok) std::cerr << "k_wide parity failed: " << rep.message << "\n";
    assert(rep.ok && rep.ran_gpu);
    check_wide(acc, sgn, own, W);
}

void test_wide_atomic_buffer() {
    const std::string src = R"(
        @binding(0, 0) var acc: buffer<u64>;
        @binding(0, 1) var sgn: buffer<i64>;
        @binding(0, 2) var own: buffer<u64>;
        @binding(0, 3) var copy: buffer<u64>;
        @binding(0, 4) var counts: buffer<i32>;
)" + std::string(kWideKey) + R"(
        @compute @workgroup_size(64, 1, 1)
        fn k_wide_buf() {
            let x = global_id_x();
            let k = wide_key(u32(x));
            let s = (x % 3) * 8;
            acc.atomic_max(s, k);
            acc.atomic_min(s + 1, k);
            acc.atomic_add(s + 2, k);
            acc.atomic_or(s + 3, k);
            acc.atomic_and(s + 4, k);
            acc.atomic_xor(s + 5, k);
            sgn.atomic_max(0, i64(k));
            sgn.atomic_min(1, i64(k));
            own.atomic_exchange(x, k);
            own.atomic_cas(x, k, k + k);
            acc.atomic_max(24, k);   // outside: nothing
            copy[x] = own[x] + 1u64;
            if (x == 0) {
                counts[0] = acc.len();
            }
        }
    )";
    auto res = compile_source(src, "wide_atomics_buf.bk");
    if (!res.ok) std::cerr << res.error_message() << "\n";
    assert(res.ok);
    require_valid_spirv(res);
    const auto* k = res.find_kernel("k_wide_buf");
    assert(k != nullptr && k->has_cpu_build());
    const uint32_t N = 1024;
    std::vector<uint64_t> acc(kWide0), own(N, 5), copy(N, 0);
    std::vector<int64_t> sgn(kSigned0);
    std::vector<int32_t> counts(1, 0);
    auto args = [&] {
        return std::vector<KernelArg>{
            KernelArg::buffer(acc.data(), acc.size() * 8),
            KernelArg::buffer(sgn.data(), sgn.size() * 8),
            KernelArg::buffer(own.data(), own.size() * 8),
            KernelArg::buffer(copy.data(), copy.size() * 8),
            KernelArg::buffer(counts.data(), counts.size() * 4),
        };
    };
    auto check = [&] {
        check_wide(acc, sgn, own, N);
        for (uint32_t i = 0; i < N; ++i) assert(copy[i] == own[i] + 1u);
        assert(counts[0] == 24);
    };
    std::string err;
    const bool ran = k->dispatch_cpu(GridShape(N, 1, 1), args(), nullptr, &err);
    if (!ran) std::cerr << "k_wide_buf CPU: " << err << "\n";
    assert(ran);
    check();
    acc = kWide0;
    sgn = kSigned0;
    own.assign(N, 5);
    copy.assign(N, 0);
    counts[0] = 0;
    auto rep = k->compare_cpu_gpu(GridShape(N, 1, 1), args(), 0.0, 0.0);
    if (lacks_wide_atomics(rep)) return;
    if (!rep.ok) std::cerr << "k_wide_buf parity failed: " << rep.message << "\n";
    assert(rep.ok && rep.ran_gpu);
    check();
}

} // namespace

void test_wide_atomics_parity() {
    test_wide_atomic_store();
    test_wide_atomic_buffer();
}

void test_float_atomic_min_max_parity() {
    test_float_atomic_store();
    test_float_atomic_helper_loop();
    test_float_atomic_buffer_shared();
}
