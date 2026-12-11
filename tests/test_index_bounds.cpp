// Indices outside local arrays, shared arrays and descriptor buffers, on the
// CPU and the GPU: an array's index is held to its elements, a buffer's
// element outside reads zero and is not written.

#include "brokernel/brokernel.h"

#undef NDEBUG
#include <cassert>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

using namespace brokernel;

namespace {

const std::vector<int32_t> kIndices = {0,          3,         4,           5,     -1,         -4,
                                       1000000000, 400000000, -2147483647, 65536, 2147483647, 1073741825};

KernelArg arg(std::vector<int32_t>& v) { return KernelArg::buffer(v.data(), v.size() * sizeof(int32_t)); }

const CompiledKernel* find(const CompileResult& res, const char* name) {
    if (!res.ok) std::cerr << res.error_message() << "\n";
    assert(res.ok);
    const CompiledKernel* k = res.find_kernel(name);
    assert(k != nullptr);
    return k;
}

// Runs `k` on the CPU, then on both, over copies of `bufs`; answers the CPU's.
std::vector<std::vector<int32_t>> run(const CompiledKernel* k, uint32_t n, const std::vector<std::vector<int32_t>>& bufs) {
    auto cpu = bufs;
    std::vector<KernelArg> args;
    for (auto& v : cpu) args.push_back(arg(v));
    std::string err;
    const bool ran = k->dispatch_cpu(GridShape(n, 1, 1), args, nullptr, &err);
    if (!ran) std::cerr << k->name << " CPU: " << err << "\n";
    assert(ran);

    auto both = bufs;
    std::vector<KernelArg> both_args;
    for (auto& v : both) both_args.push_back(arg(v));
    const auto rep = k->compare_cpu_gpu(GridShape(n, 1, 1), both_args, 0.0, 0.0);
    if (rep.ran_gpu && !rep.ok) std::cerr << k->name << " parity: " << rep.message << "\n";
    assert(!rep.ran_gpu || rep.ok);
    if (!rep.ran_gpu) std::cout << k->name << ": no GPU, CPU only\n";
    return cpu;
}

int32_t held(int32_t i, int32_t count) { return i < 0 ? 0 : i >= count ? count - 1 : i; }

void test_local_arrays() {
    const auto res = compile_source(R"(
        @kernel @grid(1)
        fn k_local(g: grid<1>, OUT: write_store<i32, 1>, I: read_store<i32, 1>) {
            var a: array<i32, 4>;
            for (var k = 0; k < 4; k = k + 1) { a[k] = 11 + k; }
            let at = I[g.x()];
            let before = a[at];
            a[at] = 100;
            OUT[g.x()] = before * 1000 + a[0] + a[1] + a[2] + a[3];
        }
        @kernel @grid(1)
        fn k_one(g: grid<1>, OUT: write_store<i32, 1>, I: read_store<i32, 1>) {
            var a: array<i32, 1>;
            a[0] = 5;
            a[I[g.x()]] = 7 + I[g.x()] % 3;
            OUT[g.x()] = a[0];
        }
        @kernel @grid(1)
        fn k_nested(g: grid<1>, OUT: write_store<i32, 1>, I: read_store<i32, 1>) {
            var a: array<array<i32, 3>, 2>;
            for (var r = 0; r < 2; r = r + 1) { for (var c = 0; c < 3; c = c + 1) { a[r][c] = r * 10 + c; } }
            OUT[g.x()] = a[I[g.x()]][I[g.x()]];
        }
    )", "bounds_local.bk");
    const auto n = static_cast<uint32_t>(kIndices.size());
    const std::vector<std::vector<int32_t>> bufs = {std::vector<int32_t>(n, -1), kIndices};
    const auto local = run(find(res, "k_local"), n, bufs)[0];
    const auto one = run(find(res, "k_one"), n, bufs)[0];
    const auto nested = run(find(res, "k_nested"), n, bufs)[0];
    for (uint32_t i = 0; i < n; ++i) {
        const int32_t before = 11 + held(kIndices[i], 4);
        assert(local[i] == before * 1000 + 50 - before + 100);
        assert(one[i] == 7 + kIndices[i] % 3);
        assert(nested[i] == held(kIndices[i], 2) * 10 + held(kIndices[i], 3));
    }
}

void test_shared_arrays() {
    const auto res = compile_source(R"(
        @binding(0, 0) var idx: read_buffer<i32>;
        @binding(0, 1) var res: buffer<i32>;
        shared wg: array<i32, 4>;
        shared tail: array<i32, 4>;
        @compute @workgroup_size(1, 1, 1)
        fn k_shared() {
            let at = idx[global_id_x()];
            for (var k = 0; k < 4; k = k + 1) { wg[k] = 11 + k; tail[k] = 0; }
            let before = wg[at];
            wg[at] = 100;
            wg.atomic_add(at, 1);
            res[global_id_x()] = before * 1000 + wg[0] + wg[1] + wg[2] + wg[3] + tail[0] * 7;
        }
    )", "bounds_shared.bk");
    const auto n = static_cast<uint32_t>(kIndices.size());
    const auto out = run(find(res, "k_shared"), n, {kIndices, std::vector<int32_t>(n, -1)})[1];
    for (uint32_t i = 0; i < n; ++i) {
        const int32_t before = 11 + held(kIndices[i], 4);
        assert(out[i] == before * 1000 + 50 - before + 101);
    }
}

void test_buffers() {
    const auto res = compile_source(R"(
        struct Item { pos: vec3<i32>, w: array<i32, 2> }
        @binding(0, 0) var idx: read_buffer<i32>;
        @binding(0, 1) var data: read_buffer<i32>;
        @binding(0, 2) var items: read_buffer<Item>;
        @binding(0, 3) var out: buffer<i32>;
        @binding(0, 4) var dst: buffer<i32>;
        @compute @workgroup_size(1, 1, 1)
        fn k_read() {
            let i = global_id_x();
            let at = idx[i];
            out[i * 4] = data[at];
            out[i * 4 + 1] = items[at].pos.y;
            out[i * 4 + 2] = items[at].w[at];
            let it = items[at];
            out[i * 4 + 3] = it.pos.x + it.pos.z;
            dst[0] = 0;
        }
        @compute @workgroup_size(1, 1, 1)
        fn k_write() {
            let i = global_id_x();
            let at = idx[i];
            if (at < 0 || at >= 4) {
                dst[at] = 77;
                out[i * 4] = dst.atomic_add(at, 5);
                dst[at] += 3;
            } else {
                out[i * 4] = 1;
            }
            out[i * 4 + 1] = data[at] + items[at].w[0];
        }
    )", "bounds_buffer.bk");
    const auto n = static_cast<uint32_t>(kIndices.size());
    const std::vector<int32_t> data = {21, 22, 23, 24};
    // std430: pos at 0, w at 12 and 16, 32 bytes an item.
    std::vector<int32_t> items(4 * 8, 0);
    for (int32_t k = 0; k < 4; ++k) {
        for (int32_t f = 0; f < 5; ++f) items[static_cast<size_t>(k) * 8 + f] = 1000 * (k + 1) + f;
    }
    const std::vector<std::vector<int32_t>> bufs = {kIndices, data, items, std::vector<int32_t>(n * 4, -1), {0, 9, 9, 9}};
    const auto read = run(find(res, "k_read"), n, bufs);
    const auto write = run(find(res, "k_write"), n, bufs);
    for (uint32_t i = 0; i < n; ++i) {
        const int32_t at = kIndices[i];
        const bool in = at >= 0 && at < 4;
        const int32_t item = 1000 * (at + 1);
        assert(read[3][i * 4] == (in ? data[static_cast<size_t>(at)] : 0));
        assert(read[3][i * 4 + 1] == (in ? item + 1 : 0));
        assert(read[3][i * 4 + 2] == (in ? item + 3 + held(at, 2) : 0));
        assert(read[3][i * 4 + 3] == (in ? item * 2 + 2 : 0));
        assert(write[3][i * 4] == (in ? 1 : 0));
    }
    assert((write[4] == std::vector<int32_t>{0, 9, 9, 9}));
}

// CompileOptions::unchecked_indices leaves the GPU's checks out and changes
// nothing for an index in bounds; a kernel compiled without it has them.
void test_unchecked_option() {
    const char* src = R"(
        @binding(0, 0) var idx: read_buffer<i32>;
        @binding(0, 1) var res: buffer<i32>;
        @compute @workgroup_size(1, 1, 1)
        fn k_copy() { res[global_id_x()] = idx[idx[global_id_x()]]; }
    )";
    CompileOptions opts;
    const auto checked = compile_source(src, "bounds_option.bk", opts);
    opts.unchecked_indices = true;
    const auto unchecked = compile_source(src, "bounds_option.bk", opts);
    const auto* a = find(checked, "k_copy");
    const auto* b = find(unchecked, "k_copy");
    assert(a->spirv.words.size() > b->spirv.words.size());
    const std::vector<std::vector<int32_t>> bufs = {{3, 2, 1, 0}, {0, 0, 0, 0}};
    assert((run(b, 4, bufs)[1] == std::vector<int32_t>{0, 1, 2, 3}));
}

} // namespace

int main() {
    test_local_arrays();
    test_shared_arrays();
    test_buffers();
    test_unchecked_option();
    std::cout << "test_index_bounds passed\n";
    return 0;
}
