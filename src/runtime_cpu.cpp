#include "brokernel/brokernel.h"
#include "compile_internal.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstring>

#include <brass/gc/fiber.hpp>

#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace brokernel {

int32_t KernelArg::as_i32() const noexcept {
    switch (kind_) {
        case Kind::I32:
        case Kind::I64: return static_cast<int32_t>(i64_);
        case Kind::U32:
        case Kind::U64: return static_cast<int32_t>(u64_);
        case Kind::F32:
        case Kind::F64: return static_cast<int32_t>(f64_);
        case Kind::ScalarsI32: return i32_vals_.empty() ? 0 : i32_vals_[0];
        default: return 0;
    }
}

uint32_t KernelArg::as_u32() const noexcept {
    switch (kind_) {
        case Kind::U32:
        case Kind::U64: return static_cast<uint32_t>(u64_);
        case Kind::I32:
        case Kind::I64: return static_cast<uint32_t>(i64_);
        case Kind::F32:
        case Kind::F64: return static_cast<uint32_t>(f64_);
        default: return 0;
    }
}

int64_t KernelArg::as_i64() const noexcept {
    switch (kind_) {
        case Kind::I32:
        case Kind::I64: return i64_;
        case Kind::U32:
        case Kind::U64: return static_cast<int64_t>(u64_);
        case Kind::F32:
        case Kind::F64: return static_cast<int64_t>(f64_);
        default: return 0;
    }
}

uint64_t KernelArg::as_u64() const noexcept {
    switch (kind_) {
        case Kind::U32:
        case Kind::U64: return u64_;
        case Kind::I32:
        case Kind::I64: return static_cast<uint64_t>(i64_);
        case Kind::F32:
        case Kind::F64: return static_cast<uint64_t>(f64_);
        default: return 0;
    }
}

float KernelArg::as_f32() const noexcept {
    switch (kind_) {
        case Kind::F32:
        case Kind::F64: return static_cast<float>(f64_);
        case Kind::I32:
        case Kind::I64: return static_cast<float>(i64_);
        case Kind::U32:
        case Kind::U64: return static_cast<float>(u64_);
        case Kind::ScalarsF32: return f32_vals_.empty() ? 0.0f : f32_vals_[0];
        case Kind::ScalarsF64: return f64_vals_.empty() ? 0.0f : static_cast<float>(f64_vals_[0]);
        default: return 0.0f;
    }
}

double KernelArg::as_f64() const noexcept {
    switch (kind_) {
        case Kind::F32:
        case Kind::F64: return f64_;
        case Kind::I32:
        case Kind::I64: return static_cast<double>(i64_);
        case Kind::U32:
        case Kind::U64: return static_cast<double>(u64_);
        case Kind::ScalarsF64: return f64_vals_.empty() ? 0.0 : f64_vals_[0];
        case Kind::ScalarsF32: return f32_vals_.empty() ? 0.0 : static_cast<double>(f32_vals_[0]);
        default: return 0.0;
    }
}

const KernelParamInfo* CompiledKernel::find_param(std::string_view pname) const noexcept {
    for (const auto& p : params) {
        if (p.name == pname) return &p;
    }
    return nullptr;
}

const CompiledKernel* CompileResult::find_kernel(std::string_view name) const noexcept {
    for (const auto& k : kernels) {
        if (k.name == name) return &k;
    }
    return nullptr;
}

namespace {

struct alignas(8) CpuPointContext {
    int32_t gx, gy, gz;
    int32_t gw, gh, gd;
    int32_t lid_x, lid_y, lid_z;
    int32_t wgid_x, wgid_y, wgid_z;
    int32_t lsz_x, lsz_y, lsz_z;
    int32_t nwg_x, nwg_y, nwg_z;
    void* shared_base;
    void (*barrier_fn)(void*);
    void* barrier_ctx;
    void* probe_buf;
};
static_assert(offsetof(CpuPointContext, shared_base) == 72);
static_assert(offsetof(CpuPointContext, barrier_fn) == 80);
static_assert(offsetof(CpuPointContext, barrier_ctx) == 88);
static_assert(offsetof(CpuPointContext, probe_buf) == 96);

thread_local float* t_active_cpu_probe_buf = nullptr;

uint64_t pack_f32_bits(float v) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(float));
    return static_cast<uint64_t>(u);
}

uint64_t pack_f64_bits(double v) noexcept {
    uint64_t u = 0;
    std::memcpy(&u, &v, sizeof(double));
    return u;
}

size_t count_non_grid_params(const std::vector<KernelParamInfo>& params) noexcept {
    size_t c = 0;
    for (const auto& p : params) {
        if (!is_bound_param(p.role)) ++c;
    }
    return c;
}

size_t count_param_blocks(const std::vector<KernelParamInfo>& params) noexcept {
    size_t c = 0;
    for (const auto& p : params) {
        if (p.role == ParamRole::Uniform || p.role == ParamRole::Buffer) ++c;
    }
    return c;
}

uint64_t store_count(const KernelParamInfo& p, const KernelArg& a) {
    return p.element_bytes ? a.buffer_bytes() / p.element_bytes : 0;
}

bool store_covers(const KernelParamInfo& p, const KernelArg& a, GridShape shape, std::string* err) {
    if (p.grid_cover_dim == 0) return true;
    uint64_t cells = std::max(1u, shape.width);
    if (p.grid_cover_dim >= 2) cells *= std::max(1u, shape.height);
    if (p.grid_cover_dim >= 3) cells *= std::max(1u, shape.depth);
    const uint64_t count = store_count(p, a);
    if (count >= cells) return true;
    if (err) {
        *err = "store '" + p.name + "' has " + std::to_string(count) + " element(s); the kernel accesses it at the grid's " +
               std::to_string(cells) + " cell(s)";
    }
    return false;
}

const void* empty_store_block() {
    alignas(64) static const uint8_t zeros[4096] = {};
    return zeros;
}

bool pack_cpu_args(
    const CompiledKernel& kernel,
    std::span<const KernelArg> args,
    GridShape shape,
    std::vector<uint64_t>& slots_out,
    std::string* err) {
    const size_t non_grid = count_non_grid_params(kernel.params);
    const size_t param_blocks = count_param_blocks(kernel.params);
    const size_t global_blocks = kernel.block_bindings.size() >= param_blocks
                                     ? kernel.block_bindings.size() - param_blocks
                                     : 0;
    const size_t expected_with_blocks = non_grid + kernel.block_bindings.size();
    const size_t expected_full = kernel.params.size() + global_blocks;
    const bool skip_all_bound = (args.size() == non_grid && kernel.block_bindings.empty());
    const bool skip_non_block_bound = (args.size() == expected_with_blocks && expected_with_blocks != expected_full);
    if (args.size() != expected_full && !skip_all_bound && !skip_non_block_bound) {
        if (err) {
            *err = "kernel '" + kernel.name + "' expects " + std::to_string(expected_with_blocks) +
                   " argument(s), got " + std::to_string(args.size());
        }
        return false;
    }

    slots_out.clear();
    std::vector<const KernelArg*> param_block_args(kernel.params.size(), nullptr);
    size_t arg_idx = 0;
    for (size_t i = 0; i < kernel.params.size(); ++i) {
        const auto& p = kernel.params[i];
        if (is_bound_param(p.role)) {
            if (p.role == ParamRole::Uniform || p.role == ParamRole::Buffer) {
                if (!skip_all_bound && arg_idx < args.size()) {
                    param_block_args[i] = &args[arg_idx++];
                }
            } else if (!skip_all_bound && !skip_non_block_bound) {
                ++arg_idx;
            }
            continue;
        }
        const KernelArg& a = args[arg_idx++];
        if (p.role == ParamRole::Store || p.role == ParamRole::Stencil) {
            if (a.kind() != KernelArg::Kind::Buffer || !a.buffer_ptr()) {
                if (err) *err = "parameter '" + p.name + "' requires a buffer/store argument";
                return false;
            }
            if (!store_covers(p, a, shape, err)) return false;
            const uint64_t count = store_count(p, a);
            slots_out.push_back(reinterpret_cast<uint64_t>(count ? a.buffer_ptr() : empty_store_block()));
            slots_out.push_back(count);
        } else if (p.role == ParamRole::Scalar) {
            switch (p.type.scalar) {
                case ScalarKind::F32: slots_out.push_back(pack_f32_bits(a.as_f32())); break;
                case ScalarKind::F64: slots_out.push_back(pack_f64_bits(a.as_f64())); break;
                case ScalarKind::DF32: {
                    const double d = a.as_f64();
                    const float hi = static_cast<float>(d);
                    const float lo = static_cast<float>(d - static_cast<double>(hi));
                    slots_out.push_back(pack_f32_bits(hi));
                    slots_out.push_back(pack_f32_bits(lo));
                    break;
                }
                case ScalarKind::U32: slots_out.push_back(static_cast<uint64_t>(a.as_u32())); break;
                case ScalarKind::U64: slots_out.push_back(a.as_u64()); break;
                case ScalarKind::I64: slots_out.push_back(static_cast<uint64_t>(a.as_i64())); break;
                default: slots_out.push_back(static_cast<uint64_t>(static_cast<uint32_t>(a.as_i32()))); break;
            }
        } else {
            if (a.kind() == KernelArg::Kind::ScalarsF32) {
                for (float v : a.f32_values()) slots_out.push_back(pack_f32_bits(v));
            } else if (a.kind() == KernelArg::Kind::ScalarsF64) {
                for (double v : a.f64_values()) {
                    if (p.type.scalar == ScalarKind::DF32) {
                        const float hi = static_cast<float>(v);
                        const float lo = static_cast<float>(v - static_cast<double>(hi));
                        slots_out.push_back(pack_f32_bits(hi));
                        slots_out.push_back(pack_f32_bits(lo));
                    } else {
                        slots_out.push_back(pack_f64_bits(v));
                    }
                }
            } else if (a.kind() == KernelArg::Kind::ScalarsI32) {
                for (int32_t v : a.i32_values()) slots_out.push_back(static_cast<uint64_t>(static_cast<uint32_t>(v)));
            } else if (a.kind() == KernelArg::Kind::Buffer && a.buffer_ptr()) {
                const auto* raw = static_cast<const uint8_t*>(a.buffer_ptr());
                size_t off = 0;
                uint32_t elem_sz = p.type.scalar == ScalarKind::DF32 ? 4u : p.type.scalar_size_bytes();
                if (elem_sz == 0) elem_sz = 4;
                for (uint32_t k = 0; k < p.mir_param_count; ++k) {
                    uint64_t word = 0;
                    if (off + elem_sz <= a.buffer_bytes()) std::memcpy(&word, raw + off, elem_sz);
                    slots_out.push_back(word);
                    off += elem_sz;
                }
            } else {
                for (uint32_t k = 0; k < p.mir_param_count; ++k) {
                    if (p.type.scalar == ScalarKind::F64) slots_out.push_back(pack_f64_bits(a.as_f64()));
                    else if (p.type.scalar == ScalarKind::F32) slots_out.push_back(pack_f32_bits(a.as_f32()));
                    else slots_out.push_back(static_cast<uint64_t>(static_cast<uint32_t>(a.as_i32())));
                }
            }
        }
    }
    for (const auto& bb : kernel.block_bindings) {
        const KernelArg* ba = nullptr;
        if (bb.mir_param_index < kernel.params.size()) {
            ba = param_block_args[bb.mir_param_index];
        } else if (arg_idx < args.size()) {
            ba = &args[arg_idx++];
        }
        if (!ba || ba->kind() != KernelArg::Kind::Buffer || !ba->buffer_ptr()) {
            if (err) *err = "binding '" + bb.name + "' requires a buffer argument";
            return false;
        }
        slots_out.push_back(reinterpret_cast<uint64_t>(ba->buffer_ptr()));
        slots_out.push_back(static_cast<uint64_t>(ba->buffer_bytes()));
    }
    if (!kernel.runtime_knobs.empty()) {
        slots_out.push_back(reinterpret_cast<uint64_t>(kernel.runtime_knob_data()));
    }
    if (kernel.telemetry_slots > 0 && kernel.uses_telemetry) {
        float* ptr = kernel.telemetry_host_ptr();
        const uint32_t cap = ptr ? std::min(kernel.telemetry_slots, kernel.telemetry_capacity_floats()) : 0u;
        slots_out.push_back(reinterpret_cast<uint64_t>(ptr));
        slots_out.push_back(static_cast<uint64_t>(cap));
    }
    if (kernel.probes_compiled && kernel.has_conditional_probes()) {
        slots_out.push_back(reinterpret_cast<uint64_t>(detail::active_cpu_probe_if_buf()));
    }
    if (kernel.checks_compiled || kernel.trap_non_finite_compiled) {
        slots_out.push_back(reinterpret_cast<uint64_t>(detail::active_cpu_check_buf()));
    }
    return true;
}

const CompiledKernel::CpuBuild* cpu_build(const std::shared_ptr<CompiledKernel::CpuBuild>& cpu) {
    if (!cpu) return nullptr;
    std::call_once(cpu->once, [&] {
        try {
            if (cpu->lower) {
                cpu->lower(*cpu);
                cpu->lower = nullptr;   // and the checked module it held
            }
            cpu->source.reset();
            if (cpu->point && cpu->error.empty()) {
                brass::codegen::KernelJit jit_point(cpu->options);
                cpu->point_fn = jit_point.compile(*cpu->point);
                // KernelJit compiles the whole module the entry is in, so a
                // grid function beside it is already in the same code.
                if (cpu->grid && cpu->grid->parent() == cpu->point->parent() && cpu->point->parent()) {
                    if (auto engine = cpu->point_fn.engine()) {
                        if (void* addr = engine->get_symbol_address(cpu->grid->name())) {
                            cpu->grid_fn = brass::codegen::KernelFunction(std::string(cpu->grid->name()), addr, 0, engine);
                        }
                    }
                }
            }
            if (cpu->grid && !cpu->grid_fn.is_valid() && cpu->error.empty()) {
                brass::codegen::KernelJit jit_grid(cpu->options);
                cpu->grid_fn = jit_grid.compile(*cpu->grid);
            }
        } catch (const std::exception& ex) {
            cpu->error = std::string("backend compilation error: ") + ex.what();
        }
        cpu->module.reset();
        cpu->ready.store(true, std::memory_order_release);
    });
    return cpu.get();
}

const brass::codegen::KernelFunction kNoFunction{};
const std::string kNoError;

using PointFn = void (*)(const uint64_t*, const void*, void*);

// The barrier of an invocation that runs alone (a point evaluation, or a
// workgroup of one): every invocation of its workgroup has reached it.
void lone_barrier(void*) {}

// A workgroup's invocations, each on a stack of its own (brass's fibers), so
// that a barrier suspends one invocation and the next runs. The dispatcher
// resumes every unfinished invocation in turn; each runs to its next barrier
// or its end, so one round brings all of them to the same barrier. A lane's
// fiber runs the invocation of every workgroup given it: after an invocation
// ends it suspends, and its next resume starts the next workgroup's.
struct WorkgroupLanes {
    struct Lane {
        WorkgroupLanes* group = nullptr;
        CpuPointContext ctx{};
        void* ret = nullptr;
        bool done = false;
        std::unique_ptr<brass::gc::Fiber> fiber;
    };

    PointFn fn_ptr = nullptr;
    const uint64_t* slots = nullptr;
    std::vector<Lane> lanes;

    static void run(void* arg) {
        auto* lane = static_cast<Lane*>(arg);
        for (;;) {
            lane->group->fn_ptr(lane->group->slots, &lane->ctx, lane->ret);
            lane->done = true;
            brass::gc::Fiber::suspend();
        }
    }

    static void barrier(void*) { brass::gc::Fiber::suspend(); }

    // Creates the lanes' fibers; false (with *err set) if a stack cannot be made.
    bool start(size_t count, std::string* err) {
        lanes.resize(count);
        for (Lane& lane : lanes) {
            lane.group = this;
            // 128 KiB per workgroup fiber (sufficient for kernel local arrays while
            // cutting 64-lane workgroup memory from 64 MiB to 8 MiB).
            lane.fiber = brass::gc::Fiber::create(&WorkgroupLanes::run, &lane, size_t{128} * 1024);
            if (!lane.fiber) {
                if (err) *err = "cannot make the stacks of a workgroup's " + std::to_string(count) + " invocations";
                return false;
            }
        }
        return true;
    }

    // Runs the invocations whose contexts and return slots are set.
    void run_workgroup() {
        for (Lane& lane : lanes) lane.done = false;
        size_t remaining = lanes.size();
        while (remaining > 0) {
            for (Lane& lane : lanes) {
                if (lane.done) continue;
                lane.fiber->resume();
                if (lane.done) --remaining;
            }
        }
    }
};

class CpuGridPool {
public:
    uint32_t worker_count() const noexcept { return num_workers_; }

    void run_slices(uint32_t num_slices, const std::function<void(uint32_t)>& fn) {
        if (num_slices <= 1) {
            if (num_slices == 1) fn(0);
            return;
        }
        ensure_started();
        std::unique_lock<std::mutex> lock(run_mu_);
        {
            std::lock_guard<std::mutex> qlock(mu_);
            task_fn_ = &fn;
            next_slice_.store(1, std::memory_order_relaxed);
            total_slices_ = num_slices;
            pending_ = num_slices - 1;
            ++epoch_;
        }
        cv_.notify_all();
        // Main thread runs slice 0 immediately.
        fn(0);
        // Help drain remaining slices if workers haven't picked them all up.
        for (;;) {
            uint32_t idx = next_slice_.fetch_add(1, std::memory_order_relaxed);
            if (idx >= num_slices) break;
            fn(idx);
            std::lock_guard<std::mutex> qlock(mu_);
            if (--pending_ == 0) done_cv_.notify_one();
        }
        std::unique_lock<std::mutex> qlock(mu_);
        done_cv_.wait(qlock, [&] { return pending_ == 0; });
        task_fn_ = nullptr;
    }

    ~CpuGridPool() {
        {
            std::lock_guard<std::mutex> qlock(mu_);
            stop_ = true;
            ++epoch_;
        }
        cv_.notify_all();
        for (auto& t : threads_) {
            if (t.joinable()) t.join();
        }
    }

private:
    void ensure_started() {
        std::call_once(start_once_, [&] {
            uint32_t hw = std::thread::hardware_concurrency();
            num_workers_ = std::min<uint32_t>(8u, std::max<uint32_t>(1u, hw));
            for (uint32_t i = 1; i < num_workers_; ++i) {
                threads_.emplace_back([this] { worker_loop(); });
            }
        });
    }

    void worker_loop() {
        uint64_t seen = 0;
        for (;;) {
            const std::function<void(uint32_t)>* fn = nullptr;
            uint32_t total = 0;
            {
                std::unique_lock<std::mutex> qlock(mu_);
                cv_.wait(qlock, [&] { return stop_ || epoch_ != seen; });
                if (stop_) return;
                seen = epoch_;
                fn = task_fn_;
                total = total_slices_;
            }
            if (!fn) continue;
            for (;;) {
                uint32_t idx = next_slice_.fetch_add(1, std::memory_order_relaxed);
                if (idx >= total) break;
                (*fn)(idx);
                std::lock_guard<std::mutex> qlock(mu_);
                if (--pending_ == 0) done_cv_.notify_one();
            }
        }
    }

    std::once_flag start_once_;
    uint32_t num_workers_ = std::min<uint32_t>(8u, std::max<uint32_t>(1u, std::thread::hardware_concurrency()));
    std::mutex run_mu_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::condition_variable done_cv_;
    std::vector<std::thread> threads_;
    const std::function<void(uint32_t)>* task_fn_ = nullptr;
    std::atomic<uint32_t> next_slice_{0};
    uint32_t total_slices_ = 0;
    uint32_t pending_ = 0;
    uint64_t epoch_ = 0;
    bool stop_ = false;
};

CpuGridPool& cpu_grid_pool() {
    static CpuGridPool pool;
    return pool;
}

} // namespace

const brass::codegen::KernelFunction& CompiledKernel::cpu_point_fn() const {
    const CpuBuild* cpu = cpu_build(cpu_);
    return cpu ? cpu->point_fn : kNoFunction;
}

const brass::codegen::KernelFunction& CompiledKernel::cpu_grid_fn() const {
    const CpuBuild* cpu = cpu_build(cpu_);
    return cpu ? cpu->grid_fn : kNoFunction;
}

const std::string& CompiledKernel::cpu_error() const {
    const CpuBuild* cpu = cpu_build(cpu_);
    return cpu ? cpu->error : kNoError;
}

uint32_t CompiledKernel::cpu_grid_lanes() const {
    const CpuBuild* cpu = cpu_build(cpu_);
    return cpu ? cpu->grid_lanes : 1;
}

uint32_t CompiledKernel::cpu_shared_bytes() const {
    const CpuBuild* cpu = cpu_build(cpu_);
    return cpu ? cpu->shared_bytes : 0;
}

bool CompiledKernel::ensure_direct_cpu_mir(
    std::shared_ptr<const brass::Module>& out_mod,
    std::string& out_entry,
    std::string* err) const {
    out_mod.reset();
    out_entry.clear();
    if (!cpu_) {
        if (err) *err = "kernel '" + name + "' has no CPU build";
        return false;
    }
    CpuBuild* cpu = cpu_.get();
    std::call_once(cpu->direct_mir_once, [&] {
        if (!cpu->lower_direct_mir) {
            cpu->direct_mir_error = "direct CPU MIR lowering unavailable for kernel '" + name + "'";
            return;
        }
        try {
            cpu->lower_direct_mir(cpu->direct_mir_module, cpu->direct_mir_entry, cpu->direct_mir_error);
        } catch (const std::exception& ex) {
            cpu->direct_mir_error = std::string("direct CPU MIR error: ") + ex.what();
            cpu->direct_mir_module.reset();
            cpu->direct_mir_entry.clear();
        }
        cpu->lower_direct_mir = nullptr;
    });
    if (!cpu->direct_mir_module || cpu->direct_mir_entry.empty()) {
        if (err) *err = cpu->direct_mir_error.empty() ? "direct CPU MIR unavailable" : cpu->direct_mir_error;
        return false;
    }
    out_mod = cpu->direct_mir_module;
    out_entry = cpu->direct_mir_entry;
    return true;
}

bool CompiledKernel::eval_grid_point_cpu(
    int32_t gx, int32_t gy, int32_t gz,
    GridShape shape,
    std::span<const KernelArg> args,
    void* out_return,
    std::string* err) const {
    if (!cpu_point_fn().is_valid()) {
        if (err) *err = "kernel '" + name + "' has no CPU build" + (cpu_error().empty() ? std::string() : ": " + cpu_error());
        return false;
    }
    if (gx < 0 || gy < 0 || gz < 0 || uint32_t(gx) >= std::max(1u, shape.width) ||
        uint32_t(gy) >= std::max(1u, shape.height) || uint32_t(gz) >= std::max(1u, shape.depth)) {
        if (err) *err = "cell (" + std::to_string(gx) + ", " + std::to_string(gy) + ", " + std::to_string(gz) +
                        ") is outside the grid";
        return false;
    }
    thread_local std::vector<uint64_t> slots;
    if (!pack_cpu_args(*this, args, shape, slots, err)) return false;

    const int32_t gw = static_cast<int32_t>(std::max(1u, shape.width));
    const int32_t gh = static_cast<int32_t>(std::max(1u, shape.height));
    const int32_t gd = static_cast<int32_t>(std::max(1u, shape.depth));
    const int32_t lx = static_cast<int32_t>(std::max(1u, local_size[0]));
    const int32_t ly = static_cast<int32_t>(std::max(1u, local_size[1]));
    const int32_t lz = static_cast<int32_t>(std::max(1u, local_size[2]));
    const size_t shared_need = cpu_shared_bytes();
    alignas(64) uint8_t inline_shared[256] = {};
    std::vector<uint8_t> heap_shared;
    void* shared_ptr = inline_shared;
    if (shared_need > sizeof(inline_shared)) {
        heap_shared.assign(shared_need, 0);
        shared_ptr = heap_shared.data();
    }
    CpuPointContext ctx{
        gx, gy, gz, gw, gh, gd,
        gx % lx, gy % ly, gz % lz,
        gx / lx, gy / ly, gz / lz,
        lx, ly, lz,
        (gw + lx - 1) / lx, (gh + ly - 1) / ly, (gd + lz - 1) / lz,
        shared_ptr, &lone_barrier, nullptr, t_active_cpu_probe_buf,
    };

    uint64_t inline_ret[8] = {};
    std::vector<uint64_t> scratch_ret;
    void* ret_ptr = out_return;
    if (!ret_ptr) {
        if (return_byte_size <= sizeof(inline_ret)) {
            ret_ptr = inline_ret;
        } else {
            scratch_ret.assign((std::max<size_t>(return_byte_size, 8) + 7) / 8, 0);
            ret_ptr = scratch_ret.data();
        }
    }

    using PointFn = void (*)(const uint64_t*, const void*, void*);
    auto fn_ptr = cpu_point_fn().as<PointFn>();
    fn_ptr(slots.data(), &ctx, ret_ptr);
    return true;
}

bool CompiledKernel::eval_cpu(
    std::span<const KernelArg> args,
    void* out_return,
    std::string* err) const {
    return eval_grid_point_cpu(0, 0, 0, GridShape(1, 1, 1), args, out_return, err);
}

float CompiledKernel::eval_f32(std::span<const KernelArg> args) const {
    float res = 0.0f;
    eval_cpu(args, &res, nullptr);
    return res;
}

double CompiledKernel::eval_f64(std::span<const KernelArg> args) const {
    double res = 0.0;
    eval_cpu(args, &res, nullptr);
    return res;
}

int32_t CompiledKernel::eval_i32(std::span<const KernelArg> args) const {
    int32_t res = 0;
    eval_cpu(args, &res, nullptr);
    return res;
}

int64_t CompiledKernel::eval_i64(std::span<const KernelArg> args) const {
    int64_t res = 0;
    eval_cpu(args, &res, nullptr);
    return res;
}

float CompiledKernel::eval_point_2d_f32(
    int32_t gx, int32_t gy, uint32_t width, uint32_t height,
    std::span<const KernelArg> args) const {
    float res = 0.0f;
    eval_grid_point_cpu(gx, gy, 0, GridShape(width, height, 1), args, &res, nullptr);
    return res;
}

double CompiledKernel::eval_point_2d_f64(
    int32_t gx, int32_t gy, uint32_t width, uint32_t height,
    std::span<const KernelArg> args) const {
    double res = 0.0;
    eval_grid_point_cpu(gx, gy, 0, GridShape(width, height, 1), args, &res, nullptr);
    return res;
}

bool CompiledKernel::probe_cpu(
    int32_t gx, int32_t gy, int32_t gz,
    GridShape shape,
    std::span<const KernelArg> args,
    std::vector<ProbeSample>& out,
    std::string* err) const {
    out.clear();
    if (!probes_compiled && !probes.empty() && build_probed_variant && gpu_cache_) {
        std::shared_ptr<const CompiledKernel> pv;
        {
            std::lock_guard<std::mutex> lock(gpu_cache_->mu);
            if (!gpu_cache_->probed_variant) {
                gpu_cache_->probed_variant = build_probed_variant();
            }
            pv = gpu_cache_->probed_variant;
        }
        if (pv) return pv->probe_cpu(gx, gy, gz, shape, args, out, err);
    }
    uint32_t max_idx = 0;
    for (const auto& p : probes) max_idx = std::max(max_idx, p.index + 1);
    std::vector<float> pbuf(static_cast<size_t>(max_idx) * 5, 0.0f);
    float* prev = t_active_cpu_probe_buf;
    t_active_cpu_probe_buf = pbuf.empty() ? nullptr : pbuf.data();
    bool ok = eval_grid_point_cpu(gx, gy, gz, shape, args, nullptr, err);
    t_active_cpu_probe_buf = prev;
    if (!ok) return false;
    out.reserve(probes.size());
    for (const auto& p : probes) {
        ProbeSample s;
        s.name = p.name;
        s.type = p.type;
        s.lanes = p.type.is_vector() ? p.type.dimension : 1;
        size_t base = static_cast<size_t>(p.index) * 5;
        if (base + 5 <= pbuf.size()) {
            s.hit = (pbuf[base] != 0.0f);
            for (int i = 0; i < 4; ++i) s.values[i] = pbuf[base + 1 + i];
        }
        out.push_back(std::move(s));
    }
    return true;
}

bool CompiledKernel::dispatch_cpu(
    GridShape shape,
    std::span<const KernelArg> args,
    void* return_store_out,
    std::string* err) const {
    if (!uses_barriers_or_shared && shape.total_points() == 1) {
        return eval_grid_point_cpu(0, 0, 0, shape, args, return_store_out, err);
    }
    if (cpu_grid_fn().is_valid()) {
        std::vector<uint64_t> slots;
        if (!pack_cpu_args(*this, args, shape, slots, err)) return false;

        const int32_t gw = static_cast<int32_t>(std::max(1u, shape.width));
        const int32_t gh = static_cast<int32_t>(std::max(1u, shape.height));
        const int32_t gd = static_cast<int32_t>(std::max(1u, shape.depth));
        const int32_t has_out = return_store_out != nullptr ? 1 : 0;
        const int32_t lx = static_cast<int32_t>(std::max(1u, local_size[0]));
        const int32_t ly = static_cast<int32_t>(std::max(1u, local_size[1]));
        const int32_t lz = static_cast<int32_t>(std::max(1u, local_size[2]));

        using GridFn = void (*)(const uint64_t*, const int32_t*, void*);
        auto fn_ptr = cpu_grid_fn().as<GridFn>();

        bool can_parallel = shape.total_points() >= 32768 && !uses_barriers_or_shared && !uses_telemetry &&
                            !probes_compiled && !checks_compiled && !trap_non_finite_compiled &&
                            block_bindings.empty();
        if (can_parallel) {
            for (const auto& p : params) {
                if (p.role == ParamRole::Store && p.access != AccessMode::Read) {
                    if (p.access != AccessMode::Write || p.grid_cover_dim == 0) {
                        can_parallel = false;
                        break;
                    }
                }
            }
        }

        CpuGridPool& pool = cpu_grid_pool();
        const uint32_t workers = can_parallel ? pool.worker_count() : 1u;
        const uint32_t lanes = std::max(1u, cpu_grid_lanes());
        if (workers > 1u) {
            int axis = -1;
            int32_t axis_len = 0;
            if (gd >= static_cast<int32_t>(workers)) { axis = 2; axis_len = gd; }
            else if (gh >= static_cast<int32_t>(workers)) { axis = 1; axis_len = gh; }
            else if (gw >= static_cast<int32_t>(workers * lanes)) { axis = 0; axis_len = gw; }
            if (axis >= 0) {
                const uint32_t slices = workers;
                const size_t scratch_words = (std::max<size_t>(return_byte_size, 8) * lanes + 7) / 8;
                pool.run_slices(slices, [&](uint32_t s) {
                    int32_t x0 = 0, x1 = gw, y0 = 0, y1 = gh, z0 = 0, z1 = gd;
                    if (axis == 2) {
                        z0 = static_cast<int32_t>((int64_t(axis_len) * s) / slices);
                        z1 = static_cast<int32_t>((int64_t(axis_len) * (s + 1)) / slices);
                    } else if (axis == 1) {
                        y0 = static_cast<int32_t>((int64_t(axis_len) * s) / slices);
                        y1 = static_cast<int32_t>((int64_t(axis_len) * (s + 1)) / slices);
                    } else {
                        const int32_t step = static_cast<int32_t>(lanes);
                        const int32_t blocks = (gw + step - 1) / step;
                        x0 = static_cast<int32_t>((int64_t(blocks) * s) / slices) * step;
                        x1 = std::min(gw, static_cast<int32_t>((int64_t(blocks) * (s + 1)) / slices) * step);
                    }
                    if (x0 >= x1 || y0 >= y1 || z0 >= z1) return;
                    const int32_t shape14[14] = {gw, gh, gd, has_out, lx, ly, lz, x0, x1, y0, y1, z0, z1, 1};
                    std::vector<uint64_t> local_scratch;
                    void* ret_ptr = return_store_out;
                    if (!ret_ptr) {
                        local_scratch.resize(scratch_words);
                        ret_ptr = local_scratch.data();
                    }
                    fn_ptr(slots.data(), shape14, ret_ptr);
                });
                return true;
            }
        }

        const int32_t shape14[14] = {gw, gh, gd, has_out, lx, ly, lz, 0, 0, 0, 0, 0, 0, 0};
        std::vector<uint64_t> scratch_ret;
        void* ret_ptr = return_store_out;
        if (!ret_ptr) {
            scratch_ret.resize((std::max<size_t>(return_byte_size, 8) * lanes + 7) / 8);
            ret_ptr = scratch_ret.data();
        }
        fn_ptr(slots.data(), shape14, ret_ptr);
        return true;
    }

    if (!cpu_point_fn().is_valid()) {
        if (err) *err = "kernel '" + name + "' has no CPU build" + (cpu_error().empty() ? std::string() : ": " + cpu_error());
        return false;
    }

    std::vector<uint64_t> slots;
    if (!pack_cpu_args(*this, args, shape, slots, err)) return false;

    const uint32_t w = std::max(1u, shape.width);
    const uint32_t h = std::max(1u, shape.height);
    const uint32_t d = std::max(1u, shape.depth);
    const uint32_t lsz[3] = {
        std::max(1u, local_size[0]),
        std::max(1u, local_size[1]),
        std::max(1u, local_size[2]),
    };
    const uint32_t nwg[3] = {
        (w + lsz[0] - 1) / lsz[0],
        (grid_dim >= 2 || grid_dim == 0) ? (h + lsz[1] - 1) / lsz[1] : 1u,
        (grid_dim >= 3 || grid_dim == 0) ? (d + lsz[2] - 1) / lsz[2] : 1u,
    };
    const size_t wg_size = size_t(lsz[0]) * lsz[1] * lsz[2];
    const size_t ret_stride = std::max<size_t>(return_byte_size, 4);
    const size_t ret_words = (std::max<size_t>(return_byte_size, 8) + 7) / 8;
    const bool on_fibers = uses_barriers_or_shared && wg_size > 1;
    std::vector<uint64_t> scratch_ret(ret_words * (on_fibers ? wg_size : 1), 0);
    std::vector<uint8_t> shared_buf(std::max<size_t>(cpu_shared_bytes(), 64), 0);

    auto fn_ptr = cpu_point_fn().as<PointFn>();

    // A workgroup whose invocations meet at barriers runs them on fibers,
    // all of them, those outside the grid too (they reach the barriers);
    // otherwise each cell's invocation runs to its end in turn.
    WorkgroupLanes group;
    if (on_fibers) {
        group.fn_ptr = fn_ptr;
        group.slots = slots.data();
        if (!group.start(wg_size, err)) return false;
    }

    for (uint32_t wz = 0; wz < nwg[2]; ++wz) {
        for (uint32_t wy = 0; wy < nwg[1]; ++wy) {
            for (uint32_t wx = 0; wx < nwg[0]; ++wx) {
                std::fill(shared_buf.begin(), shared_buf.end(), 0);
                size_t idx = 0;
                for (uint32_t lz = 0; lz < lsz[2]; ++lz) {
                    for (uint32_t ly = 0; ly < lsz[1]; ++ly) {
                        for (uint32_t lx = 0; lx < lsz[0]; ++lx, ++idx) {
                            const uint32_t gx = wx * lsz[0] + lx;
                            const uint32_t gy = wy * lsz[1] + ly;
                            const uint32_t gz = wz * lsz[2] + lz;
                            const bool in_grid = gx < w && gy < h && gz < d;
                            if (!in_grid && !on_fibers) continue;
                            const CpuPointContext ctx{
                                static_cast<int32_t>(gx), static_cast<int32_t>(gy), static_cast<int32_t>(gz),
                                static_cast<int32_t>(w), static_cast<int32_t>(h), static_cast<int32_t>(d),
                                static_cast<int32_t>(lx), static_cast<int32_t>(ly), static_cast<int32_t>(lz),
                                static_cast<int32_t>(wx), static_cast<int32_t>(wy), static_cast<int32_t>(wz),
                                static_cast<int32_t>(lsz[0]), static_cast<int32_t>(lsz[1]), static_cast<int32_t>(lsz[2]),
                                static_cast<int32_t>(nwg[0]), static_cast<int32_t>(nwg[1]), static_cast<int32_t>(nwg[2]),
                                shared_buf.data(), on_fibers ? &WorkgroupLanes::barrier : &lone_barrier, nullptr, nullptr,
                            };
                            void* cell_ret = scratch_ret.data() + (on_fibers ? idx * ret_words : 0);
                            if (return_store_out && in_grid) {
                                size_t lin = (size_t(gz) * h + gy) * w + gx;
                                cell_ret = static_cast<uint8_t*>(return_store_out) + lin * ret_stride;
                            }
                            if (on_fibers) {
                                group.lanes[idx].ctx = ctx;
                                group.lanes[idx].ret = cell_ret;
                            } else {
                                fn_ptr(slots.data(), &ctx, cell_ret);
                            }
                        }
                    }
                }
                if (on_fibers) group.run_workgroup();
            }
        }
    }
    return true;
}

} // namespace brokernel
