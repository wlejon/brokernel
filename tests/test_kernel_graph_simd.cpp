// Tests SIMD multi-lane @cpu point batching (CpuPointSampler + bound.evalBatch)
// and code-first GPU command recording (bro.kernel.record / KernelGraph).
#include "api.h"
#include "brokernel/brokernel.h"
#include "embed/embed.h"
#include "eval/eval.h"

#include <brass/target/host_cpu.hpp>
#include <brass/target/target.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

namespace ev = bronze::embed;
using bronze::Value;
using namespace brokernel::api;

#define CHECK(cond)                                                                       \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                                 \
        }                                                                                 \
    } while (0)

namespace {

class MockGpuBuffer final : public GpuBuffer {
public:
    MockGpuBuffer(uint64_t addr, size_t bytes) : addr_(addr), data_(bytes, 0) {}

    uint64_t address() const override { return addr_; }
    size_t bytes() const override { return data_.size(); }
    size_t capacity() const override { return std::max<size_t>(data_.size(), 16); }
    bool isDestroyed() const override { return destroyed_; }

    bool write(size_t offset, const void* data, size_t n, std::string* err) override {
        if (destroyed_) {
            if (err) *err = "destroyed";
            return false;
        }
        if (offset + n > data_.size()) {
            if (err) *err = "oob";
            return false;
        }
        if (n > 0) std::memcpy(data_.data() + offset, data, n);
        ++writeCount;
        return true;
    }
    bool read(size_t offset, void* out, size_t n, std::string* err) override {
        if (destroyed_ || offset + n > data_.size()) {
            if (err) *err = "oob/destroyed";
            return false;
        }
        if (n > 0) std::memcpy(out, data_.data() + offset, n);
        return true;
    }
    void destroy() override { destroyed_ = true; }

    uint64_t addr_ = 0;
    std::vector<uint8_t> data_;
    bool destroyed_ = false;
    int writeCount = 0;
};

struct MockProgram final : GpuProgram {
    std::string name;
};

struct RecordedCall {
    std::string kind;
    std::string kernel;
    uint32_t groups[3]{0, 0, 0};
    std::vector<uint64_t> argBits;
    size_t offset = 0;
};

class MockGpuDevice final : public GpuDevice {
public:
    bool available() const override { return true; }

    std::shared_ptr<GpuBuffer> createBuffer(size_t bytes, std::string*) override {
        const uint64_t addr = nextAddr_;
        nextAddr_ += std::max<size_t>(bytes, 64) + 64;
        auto b = std::make_shared<MockGpuBuffer>(addr, bytes);
        buffers.push_back(b);
        return b;
    }

    std::shared_ptr<GpuProgram> createProgram(const brokernel::CompiledKernel& kernel, std::string*) override {
        auto p = std::make_shared<MockProgram>();
        p->name = kernel.name;
        return p;
    }

    bool dispatch(GpuProgram&, const brokernel::CompiledKernel& kernel, const brokernel::GpuLaunch& launch,
                  std::string*) override {
        RecordedCall rc;
        rc.kind = "dispatch";
        rc.kernel = kernel.name;
        for (int i = 0; i < 3; ++i) rc.groups[i] = launch.groups[i];
        for (const auto& a : launch.args) rc.argBits.push_back(a.bits());
        calls.push_back(std::move(rc));
        return true;
    }

    bool dispatchCounted(GpuProgram&, const brokernel::CompiledKernel& kernel, const brokernel::GpuLaunch& launch,
                         GpuBuffer&, size_t offset, std::string*) override {
        RecordedCall rc;
        rc.kind = "dispatchCounted";
        rc.kernel = kernel.name;
        rc.offset = offset;
        for (int i = 0; i < 3; ++i) rc.groups[i] = launch.groups[i];
        for (const auto& a : launch.args) rc.argBits.push_back(a.bits());
        calls.push_back(std::move(rc));
        return true;
    }

    void beginBatch() override { ++beginBatchCount; }
    bool endBatch(std::string*) override { ++endBatchCount; return true; }

    uint64_t nextAddr_ = 0x100000;
    std::vector<std::shared_ptr<MockGpuBuffer>> buffers;
    std::vector<RecordedCall> calls;
    int beginBatchCount = 0;
    int endBatchCount = 0;
};

void test_simd_point_batch() {
    const char* js = R"JS(
        const m = bro.kernel.compile(`
            @kernel @cpu fn k_f32_2d(x: f32, z: f32, lut: read_store<f32, 1>, gain: f32) -> f32 {
                var acc = 0.0;
                for (var i = 0; i < 4; i += 1) {
                    let s = lut[i];
                    let v = sin(x * 0.1 * f32(i + 1)) + cos(z * 0.07 * f32(i + 1));
                    acc += (v > 0.0 ? v * s : v * s * 0.5);
                }
                return acc * gain + x * 0.25 - z * 0.125;
            }
            @kernel @cpu fn k_f64_3d(dx: f64, dy: f64, dz: f64, r: f64, bias: read_store<f32, 1>) -> f64 {
                let d2 = dx * dx + dy * dy + dz * dz;
                let lift = d2 > 0.5 ? sqrt(d2) * 12.5 : d2 * 4.0;
                return lift + (bias[0] as f64) + r * 0.001 + dx * 3.0 - dy * 2.0 + dz * 5.0;
            }
            @kernel @cpu fn k_df32_2d(x: df32, z: df32, off: f32) -> f32 {
                let s = x + z;
                return (s as f32) + off;
            }
        `);
        const lut = new Float32Array([1.0, 0.5, 0.25, 0.125]);
        const bias = new Float32Array([7.25]);
        const b2 = m.kernel('k_f32_2d').bind(undefined, undefined, lut, 2.5);
        const b3 = m.kernel('k_f64_3d').bind(undefined, undefined, undefined, 715000.0, bias);
        const bd = m.kernel('k_df32_2d').bind(undefined, undefined, 1.5);
        [b2, b3, bd];
    )JS";

    auto res = bronze::eval::evalScript(js, bronze::eval::EvalOptions{.filename = "test_simd_point_batch.js"});
    CHECK(!res.thrown);
    ev::Persistent arr(res.value);

    std::string err;
    auto sp2 = pointSamplerOf(ev::getElement(arr.get(), 0), {}, &err);
    CHECK(sp2 != nullptr);
    CHECK(sp2->arity() == 2);
    if (brass::host_has_avx2()) {
        CHECK(sp2->simdLanes() == 8);
    } else if (brass::Target::host().is_aarch64()) {
        CHECK(sp2->simdLanes() == 4);
    }

    for (size_t count : {size_t(0), size_t(1), size_t(7), size_t(8), size_t(13), size_t(625)}) {
        std::vector<double> coords(count * 2);
        std::vector<double> outBatch(count, -999.0);
        for (size_t i = 0; i < count; ++i) {
            coords[2 * i] = -50.0 + 0.37 * static_cast<double>(i);
            coords[2 * i + 1] = 25.0 - 0.19 * static_cast<double>(i);
        }
        sp2->evalBatch2(coords.data(), count, outBatch.data());
        for (size_t i = 0; i < count; ++i) {
            const double ref = sp2->eval2(coords[2 * i], coords[2 * i + 1]);
            CHECK(std::abs(outBatch[i] - ref) < 1e-5);
        }
    }

    auto sp3 = pointSamplerOf(ev::getElement(arr.get(), 1), {}, &err);
    CHECK(sp3 != nullptr);
    CHECK(sp3->arity() == 3);
    if (brass::host_has_avx2() || brass::Target::host().is_aarch64()) {
        CHECK(sp3->simdLanes() == 4);
    }
    for (size_t count : {size_t(1), size_t(3), size_t(4), size_t(19), size_t(257)}) {
        std::vector<double> coords(count * 3);
        std::vector<double> outBatch(count, -999.0);
        for (size_t i = 0; i < count; ++i) {
            coords[3 * i] = std::sin(static_cast<double>(i) * 0.11);
            coords[3 * i + 1] = std::cos(static_cast<double>(i) * 0.07);
            coords[3 * i + 2] = 0.25 * std::sin(static_cast<double>(i) * 0.23);
        }
        sp3->evalBatch3(coords.data(), count, outBatch.data());
        for (size_t i = 0; i < count; ++i) {
            const double ref = sp3->eval3(coords[3 * i], coords[3 * i + 1], coords[3 * i + 2]);
            CHECK(std::abs(outBatch[i] - ref) < 1e-9);
        }
    }

    auto spd = pointSamplerOf(ev::getElement(arr.get(), 2), {}, &err);
    CHECK(spd != nullptr);
    {
        std::vector<double> coords(18);
        std::vector<double> outBatch(9);
        for (size_t i = 0; i < 9; ++i) {
            coords[2 * i] = 100000.0 + 0.125 * static_cast<double>(i);
            coords[2 * i + 1] = -99999.5 + 0.25 * static_cast<double>(i);
        }
        spd->evalBatch2(coords.data(), 9, outBatch.data());
        for (size_t i = 0; i < 9; ++i) {
            const double ref = spd->eval2(coords[2 * i], coords[2 * i + 1]);
            CHECK(std::abs(outBatch[i] - ref) < 1e-4);
        }
    }

    // Verify JS boundKernel.evalBatch(coords, out?) parity.
    const char* jsBatch = R"JS(
        (() => {
            const m = bro.kernel.compile(`
                @kernel @cpu fn k_p(x: f32, z: f32, scale: f32) -> f32 {
                    return (x * x + z) * scale;
                }
            `);
            const f = m.kernel('k_p').bind(undefined, undefined, 2.0);
            const coords = new Float64Array(2 * 19);
            for (let i = 0; i < 19; i++) { coords[2 * i] = i - 5; coords[2 * i + 1] = i * 0.5; }
            const out = new Float64Array(19);
            f.evalBatch(coords, out);
            for (let i = 0; i < 19; i++) {
                const want = f(coords[2 * i], coords[2 * i + 1]);
                if (Math.abs(out[i] - want) > 1e-5) throw new Error('mismatch at ' + i);
            }
            const autoOut = f.evalBatch(new Float32Array([3.0, 4.0, -2.0, 1.0]));
            if (autoOut.length !== 2) throw new Error('bad auto length');
            if (Math.abs(autoOut[0] - 26.0) > 1e-5 || Math.abs(autoOut[1] - 10.0) > 1e-5) {
                throw new Error('bad auto values');
            }
            return true;
        })();
    )JS";
    auto r2 = bronze::eval::evalScript(jsBatch, bronze::eval::EvalOptions{.filename = "test_js_evalbatch.js"});
    CHECK(!r2.thrown);
    std::cout << "  SIMD point batch (f32x" << sp2->simdLanes() << ", f64x" << sp3->simdLanes()
              << ", df32, JS evalBatch): ok\n";
}

void test_kernel_graph_record() {
    auto mockDev = std::make_shared<MockGpuDevice>();
    setGpuDevice(mockDev);

    const char* js = R"JS(
        (() => {
            const mod = bro.kernel.compile(`
                @kernel @grid(1) fn k_scale(g: grid<1>, data: rw_store<f32, 1>, gain: f32, bias: i32) {
                    let i = g.x();
                    data[i] = data[i] * gain + f32(bias);
                }
                @kernel @grid(1) fn k_step(g: grid<1>, data: rw_store<f32, 1>, dt: f32) {
                    let i = g.x();
                    data[i] = data[i] + dt;
                }
            `);
            const kScale = mod.kernel('k_scale');
            const kStep = mod.kernel('k_step');
            const data = bro.kernel.createBuffer(new Float32Array(64));
            const counts = bro.kernel.createBuffer(new Uint32Array([1, 1, 1]));
            const zero = new Uint32Array([0]);

            const g = bro.kernel.record((rec) => {
                const gain = rec.scalar('gain', 2.0);
                const bias = rec.scalar('bias', 3);
                const dt = rec.scalar('dt', 0.25);
                counts.write(zero, 0);
                kScale.dispatch([64], data, gain, bias);
                kStep.dispatchCounted(counts, 0, [64], data, dt);
            });

            if (g.commandCount !== 3) throw new Error('expected 3 commands, got ' + g.commandCount);
            if (g.scalars.length !== 3) throw new Error('expected 3 scalars');

            // Recording must not execute anything yet.
            return [g, data, counts];
        })();
    )JS";

    auto recRes = bronze::eval::evalScript(js, bronze::eval::EvalOptions{.filename = "test_graph_record.js"});
    CHECK(!recRes.thrown);
    CHECK(mockDev->calls.empty());

    ev::Persistent tuple(recRes.value);
    Value graphVal = ev::getElement(tuple.get(), 0);
    Value dataVal = ev::getElement(tuple.get(), 1);
    CHECK(isKernelGraph(graphVal));

    // Run once via C++ runKernelGraph with flushBatch=false (as bro.kernel.background does).
    std::string err;
    CHECK(runKernelGraph(graphVal, std::nullopt, /*flushBatch=*/false, &err));
    CHECK(mockDev->beginBatchCount == 0);
    CHECK(mockDev->calls.size() == 2);
    CHECK(mockDev->calls[0].kind == "dispatch" && mockDev->calls[0].kernel == "k_scale");
    CHECK(mockDev->calls[1].kind == "dispatchCounted" && mockDev->calls[1].kernel == "k_step");

    // Verify initial float bits (2.0f) at arg index 2 of k_scale (args: ptr, count, gain, bias).
    float fGain = 0.0f;
    uint32_t gainBits = static_cast<uint32_t>(mockDev->calls[0].argBits[2]);
    std::memcpy(&fGain, &gainBits, 4);
    CHECK(std::abs(fGain - 2.0f) < 1e-6f);
    CHECK(static_cast<int32_t>(mockDev->calls[0].argBits[3]) == 3);

    // Patch scalars via graph.set(...) and graph.run({ ... }) in JS, then verify destroyed buffer error.
    ev::registerGlobal("__g", graphVal);
    ev::registerGlobal("__data", dataVal);
    const char* jsRun = R"JS(
        (() => {
            __g.set('gain', 5.5).set('bias', -7);
            __g.run({ dt: 0.75 });
            __data.destroy();
            let threw = false;
            try { __g.run(); } catch (e) { threw = true; }
            if (!threw) throw new Error('expected throw on destroyed buffer');
            __g.destroy();
            return true;
        })();
    )JS";
    auto runRes = bronze::eval::evalScript(jsRun, bronze::eval::EvalOptions{.filename = "test_graph_run.js"});
    CHECK(!runRes.thrown);
    CHECK(mockDev->beginBatchCount == 1 && mockDev->endBatchCount == 1);
    CHECK(mockDev->calls.size() == 4);

    gainBits = static_cast<uint32_t>(mockDev->calls[2].argBits[2]);
    std::memcpy(&fGain, &gainBits, 4);
    CHECK(std::abs(fGain - 5.5f) < 1e-6f);
    CHECK(static_cast<int32_t>(mockDev->calls[2].argBits[3]) == -7);

    float fDt = 0.0f;
    uint32_t dtBits = static_cast<uint32_t>(mockDev->calls[3].argBits[2]);
    std::memcpy(&fDt, &dtBits, 4);
    CHECK(std::abs(fDt - 0.75f) < 1e-6f);

    setGpuDevice(nullptr);
    std::cout << "  KernelGraph (record, set, run, dispatchCounted, write, destroyed check): ok\n";
}

} // namespace

int main() {
    installKernel();
    test_simd_point_batch();
    test_kernel_graph_record();
    std::cout << "test_kernel_graph_simd: all passed\n";
    return 0;
}
