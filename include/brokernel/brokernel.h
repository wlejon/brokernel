#pragma once
// brokernel: the kernel language for world code, compiled through brass to
// SPIR-V for the GPU and to native code for the CPU. See README.md.

#include "brokernel/ast.h"
#include "brokernel/compile_cache.h"
#include "brokernel/diagnostics.h"
#include "brokernel/lowering.h"
#include "brokernel/module_loader.h"
#include "brokernel/sema.h"
#include "brokernel/types.h"

#include <brass/codegen/kernel_jit.hpp>
#include <brass/gpu/vulkan_driver.hpp>
#include <brass/target/spirv_target.hpp>
#include <brass/verify/gpu_kernel_sandbox.hpp>
#include <brass/verify/gpu_proof_receipt.hpp>
#include <brass/verify/gpu_sandbox_instrument.hpp>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace brokernel {

/// The library's version, "major.minor.patch".
const char* version();

/// 1D, 2D or 3D grid extent for kernel dispatch and point queries.
struct GridShape {
    uint32_t width = 1;
    uint32_t height = 1;
    uint32_t depth = 1;

    constexpr GridShape() noexcept = default;
    constexpr explicit GridShape(uint32_t w, uint32_t h = 1, uint32_t d = 1) noexcept
        : width(w), height(h), depth(d) {}

    constexpr size_t total_points() const noexcept {
        return static_cast<size_t>(width) * static_cast<size_t>(height) * static_cast<size_t>(depth);
    }
};

/// Argument passed to a kernel at evaluation or dispatch time (CPU or GPU).
/// Supports scalars, vectors/structs (as flattened scalars or byte spans), and
/// host memory buffers (for `store` and `stencil` parameters).
class KernelArg {
public:
    enum class Kind : uint8_t {
        I32 = 0,
        U32,
        I64,
        U64,
        F32,
        F64,
        Buffer,      // Host pointer + byte size (for store / stencil)
        Device,      // Device address + byte size + capacity (a store on a GPU, gpu_launch)
        ScalarsF32,  // Multi-component f32 vector/struct
        ScalarsF64,  // Multi-component f64 vector/struct
        ScalarsI32,  // Multi-component i32 vector/struct
    };

    KernelArg() = default;
    KernelArg(int32_t v) noexcept : kind_(Kind::I32), i64_(v) {}          // NOLINT
    KernelArg(uint32_t v) noexcept : kind_(Kind::U32), u64_(v) {}         // NOLINT
    KernelArg(int64_t v) noexcept : kind_(Kind::I64), i64_(v) {}          // NOLINT
    KernelArg(uint64_t v) noexcept : kind_(Kind::U64), u64_(v) {}         // NOLINT
    KernelArg(float v) noexcept : kind_(Kind::F32), f64_(v) {}            // NOLINT
    KernelArg(double v) noexcept : kind_(Kind::F64), f64_(v) {}           // NOLINT
    KernelArg(bool v) noexcept : kind_(Kind::I32), i64_(v ? 1 : 0) {}     // NOLINT

    static KernelArg buffer(void* data, size_t byte_size) noexcept {
        KernelArg a;
        a.kind_ = Kind::Buffer;
        a.ptr_ = data;
        a.byte_size_ = byte_size;
        return a;
    }

    static KernelArg buffer(const void* data, size_t byte_size) noexcept {
        KernelArg a;
        a.kind_ = Kind::Buffer;
        a.ptr_ = const_cast<void*>(data);
        a.byte_size_ = byte_size;
        a.read_only_ = true;
        return a;
    }

    // A store in GPU memory, for gpu_launch: its device address, its bytes
    // (its elements are bytes / the element size) and the bytes behind the
    // address, at least one element even for an empty store (a bounded access
    // outside the store still reads element 0 and discards it).
    static KernelArg device(uint64_t address, size_t byte_size, size_t capacity) noexcept {
        KernelArg a;
        a.kind_ = Kind::Device;
        a.u64_ = address;
        a.byte_size_ = byte_size;
        a.capacity_ = capacity;
        return a;
    }

    template <typename T>
    static KernelArg store(std::vector<T>& vec) noexcept {
        return buffer(vec.data(), vec.size() * sizeof(T));
    }

    template <typename T>
    static KernelArg store(const std::vector<T>& vec) noexcept {
        return buffer(vec.data(), vec.size() * sizeof(T));
    }

    template <typename T>
    static KernelArg store(std::span<T> sp) noexcept {
        return buffer(sp.data(), sp.size_bytes());
    }

    template <typename T>
    static KernelArg store(std::span<const T> sp) noexcept {
        return buffer(sp.data(), sp.size_bytes());
    }

    static KernelArg vec2f(float x, float y) {
        KernelArg a;
        a.kind_ = Kind::ScalarsF32;
        a.f32_vals_ = {x, y};
        return a;
    }
    static KernelArg vec3f(float x, float y, float z) {
        KernelArg a;
        a.kind_ = Kind::ScalarsF32;
        a.f32_vals_ = {x, y, z};
        return a;
    }
    static KernelArg vec4f(float x, float y, float z, float w) {
        KernelArg a;
        a.kind_ = Kind::ScalarsF32;
        a.f32_vals_ = {x, y, z, w};
        return a;
    }
    static KernelArg vec2d(double x, double y) {
        KernelArg a;
        a.kind_ = Kind::ScalarsF64;
        a.f64_vals_ = {x, y};
        return a;
    }
    static KernelArg vec3d(double x, double y, double z) {
        KernelArg a;
        a.kind_ = Kind::ScalarsF64;
        a.f64_vals_ = {x, y, z};
        return a;
    }
    static KernelArg vec4d(double x, double y, double z, double w) {
        KernelArg a;
        a.kind_ = Kind::ScalarsF64;
        a.f64_vals_ = {x, y, z, w};
        return a;
    }
    static KernelArg vec2i(int32_t x, int32_t y) {
        KernelArg a;
        a.kind_ = Kind::ScalarsI32;
        a.i32_vals_ = {x, y};
        return a;
    }
    static KernelArg vec3i(int32_t x, int32_t y, int32_t z) {
        KernelArg a;
        a.kind_ = Kind::ScalarsI32;
        a.i32_vals_ = {x, y, z};
        return a;
    }
    static KernelArg vec4i(int32_t x, int32_t y, int32_t z, int32_t w) {
        KernelArg a;
        a.kind_ = Kind::ScalarsI32;
        a.i32_vals_ = {x, y, z, w};
        return a;
    }

    Kind kind() const noexcept { return kind_; }
    int32_t as_i32() const noexcept;
    uint32_t as_u32() const noexcept;
    int64_t as_i64() const noexcept;
    uint64_t as_u64() const noexcept;
    float as_f32() const noexcept;
    double as_f64() const noexcept;

    void* buffer_ptr() const noexcept { return ptr_; }
    size_t buffer_bytes() const noexcept { return byte_size_; }
    bool is_read_only() const noexcept { return read_only_; }
    uint64_t device_address() const noexcept { return kind_ == Kind::Device ? u64_ : 0; }
    size_t device_capacity() const noexcept { return capacity_; }

    const std::vector<float>& f32_values() const noexcept { return f32_vals_; }
    const std::vector<double>& f64_values() const noexcept { return f64_vals_; }
    const std::vector<int32_t>& i32_values() const noexcept { return i32_vals_; }

private:
    Kind kind_ = Kind::I32;
    int64_t i64_ = 0;
    uint64_t u64_ = 0;
    double f64_ = 0.0;
    void* ptr_ = nullptr;
    size_t byte_size_ = 0;
    size_t capacity_ = 0;
    bool read_only_ = false;
    std::vector<float> f32_vals_;
    std::vector<double> f64_vals_;
    std::vector<int32_t> i32_vals_;
};

/// Result of runtime `check(...)` or `trap_non_finite` diagnostics.
struct CheckReport {
    bool ok = true;
    uint32_t kind = 0; // 0 = ok, 1 = CheckFailed, 2 = NonFinite
    int32_t coord[3] = {0, 0, 0};
    std::string label;
    double value = 0.0;
    std::string message;
};

/// One captured runtime sample from `probe_if("label", cond, expr)`.
struct ConditionalProbeSample {
    int32_t coord[3] = {0, 0, 0};
    std::string label;
    std::vector<double> values;
};

/// Result of comparing a kernel's CPU build against its GPU (SPIR-V) build.
struct ParityReport {
    bool ran_gpu = false;
    bool ok = false;
    size_t elements_compared = 0;
    double max_abs_diff = 0.0;
    double max_rel_diff = 0.0;
    uint64_t max_ulp_diff = 0;
    int32_t worst_coord[3] = {0, 0, 0};
    double cpu_val = 0.0;
    double gpu_val = 0.0;
    std::string message;
};

/// Options for compiling a .bk source or file.
struct CompileOptions {
    std::string entry_name;              // Empty = compile all kernels (or all functions if compile_all_functions)
    std::vector<std::string> entry_names;// Non-empty = compile only these entry functions in one pass
    bool compile_all_functions = false;  // When true, also compiles non-@kernel functions as callable entry points
    Stage default_stage = Stage::Compute;
    uint32_t local_size[3] = {64, 1, 1};
    bool local_size_spec_constants = true;
    uint32_t spirv_version = 0x00010500u; // 0x00010500 (SPIR-V 1.5) or 0x00010600 (SPIR-V 1.6)
    // brass SpirvOptions::loads_through_variable: on where the SPIR-V runs
    // through MoltenVK, whose SPIRV-Cross (1.4.2's) otherwise moves a load
    // past a later store to the same address.
#ifdef __APPLE__
    bool spirv_loads_through_variable = true;
#else
    bool spirv_loads_through_variable = false;
#endif
    bool emit_spirv = true;
    bool emit_spirv_disassembly = false;
    bool emit_ptx = false;
    bool emit_msl = false;
    bool compile_cpu = true;
    bool optimize_gpu_mir = true;
    bool verify_spirv_equivalence = false;
    int opt_level = 2;
    bool enable_probes = false;
    bool enable_fragment_probes = false;
    /// A fragment stage times its source functions with the subgroup clock
    /// (VK_KHR_shader_clock): see CompiledKernel::profile_functions.
    bool profile = false;
    bool enable_checks = false;
    bool trap_non_finite = false;
    bool runtime_knobs = false;
    bool harden_sandbox = false;
    /// The GPU build's indices into buffer<T>, shared and local arrays are used
    /// as they are, with no bounds check: for source the embedder wrote itself
    /// and knows stays in bounds. Never for source that came from outside. The
    /// CPU build is checked either way, and so are stores.
    bool unchecked_indices = false;
    uint32_t sandbox_max_loop_iterations = 1000000;
    uint32_t telemetry_slots = 0;
    std::unordered_map<std::string, ConstValue> knob_overrides;
};

struct RuntimeKnobStorage;
struct TelemetryStorage;

struct RuntimeKnobInfo {
    std::string name;
    std::string module;
    std::string key;
    Type type;
    uint32_t byte_offset = 0;
    uint32_t byte_size = 0;
    ConstValue default_value;
};

struct KernelVerifyReport {
    bool spirv_parsed = false;
    bool memory_safe = false;
    bool barrier_uniform = false;
    size_t shared_accesses_proven = 0;
    size_t global_accesses_proven = 0;
    size_t barriers_proven = 0;
    std::vector<std::string> violations;
    std::string diagnostic;
};

struct KernelSandboxReport {
    bool passed = false;
    bool portability_ok = false;
    bool spirv_parsed = false;
    bool memory_safe = false;
    bool barrier_uniform = false;
    bool global_bounds_proven = false;
    brass::SandboxProofTier proof_tier = brass::SandboxProofTier::None;
    brass::HardeningTier hardening_tier = brass::HardeningTier::Rejected;
    size_t shared_accesses_proven = 0;
    size_t global_accesses_proven = 0;
    size_t barriers_proven = 0;
    size_t collectives_proven = 0;
    size_t clamped_global_loads = 0;
    size_t clamped_global_stores = 0;
    size_t clamped_shared_loads = 0;  // workgroup `shared` arrays; atomics included
    size_t clamped_shared_stores = 0;
    size_t skipped_proven_accesses = 0;
    size_t loops_fuel_instrumented = 0;
    std::vector<std::string> violations;
    std::string diagnostic;
    std::optional<brass::verify::GpuProofReceipt> proof_receipt;
};

/// The values one input of CompiledKernel::prove may take: a float is finite
/// and inside [lo, hi], an integer inside [lo, hi].
struct KernelProveDomain {
    double lo = -1e6;
    double hi = 1e6;
};

struct KernelProveOptions {
    /// Domains by name: a parameter's leaf ("cell", "origin.x", "v.uv.y"), a
    /// whole parameter ("v": every leaf in it), or a store / buffer / texture
    /// parameter, which bounds the floats read from it. A module resource's
    /// reads are named by the field they read ("params.city.w", a buffer's
    /// "segs[3].z" or "segs[i].z"), and bound by that name, the same without
    /// its indices ("segs.z"), or any enclosing one ("params.city", "segs").
    /// A stage's @location inputs are "in<location>.<lane>" ("in0.x", or "in0"
    /// for every lane); "vertex_index" / "instance_index" default to [0, 2^24].
    /// A compute stage with a declared @workgroup_size has "local_id.<axis>"
    /// in [0, size), "workgroup_id.<axis>" in [0, 65535] and "global_id.x"
    /// below 65536 workgroups.
    std::unordered_map<std::string, KernelProveDomain> bounds;
    KernelProveDomain default_float{-1e6, 1e6};
    KernelProveDomain default_int{-2147483648.0, 2147483647.0};
    KernelProveDomain grid_extent{1.0, 16384.0};    // a grid kernel's width / height / depth
    KernelProveDomain loaded_float{-1e6, 1e6};      // floats read from stores, buffers, textures
    KernelProveDomain derivative{-1e6, 1e6};        // a fragment's dpdx / dpdy (bounds "dpdx" / "dpdy" override)
    uint32_t loop_unroll_bound = 4;
    uint32_t max_boxes = 256;
    uint64_t query_timeout_ms = 200;
    uint64_t total_timeout_ms = 10000;   // a kernel's queries; what is left after it is unknown
};

struct KernelProveInput {
    std::string name;
    double value = 0.0;
};

/// One place a kernel can make a NaN or an infinity, divide by zero, or
/// convert a float that does not fit an integer.
struct KernelProveSite {
    std::string kind;     // "nan", "div-zero", "overflow", "int-div-zero", "float-to-int"
    std::string status;   // "proven", "counterexample", "unknown"
    std::string op;       // the MIR operation or the called function
    std::string file;
    uint32_t line = 0;
    uint32_t column = 0;
    /// The calls it was inlined through, innermost first: "sstep (terrain_produce.bk:66)".
    std::vector<std::string> inlined;
    std::vector<KernelProveInput> counterexample;   // the inputs that reach it
    std::vector<double> operands;                   // its operands there
    double result = 0.0;
    std::string detail;
};

/// The range of a float the kernel returns or stores.
struct KernelProveRange {
    std::string name;     // "return", "return.y", or the store written ("out")
    std::string file;
    uint32_t line = 0;
    double lo = 0.0;
    double hi = 0.0;
    bool may_be_nan = true;
};

struct KernelProveReport {
    bool supported = false;
    std::string diagnostic;
    bool loops_truncated = false;     // a loop ran past loop_unroll_bound: its later iterations are unchecked
    size_t sites = 0;
    size_t proven = 0;
    size_t counterexamples = 0;
    size_t unknown = 0;
    std::vector<KernelProveSite> findings;          // the sites not proven
    std::vector<KernelProveRange> outputs;
    std::vector<std::string> unmodelled_calls;
    double ms = 0.0;
};

struct MslArtifact {
    std::string source;
    std::string entry_name;
    uint32_t num_buffers = 0;
    uint32_t scalar_params_bytes = 0;
    std::vector<uint32_t> scalar_param_offsets;
};

/// One GPU dispatch of a kernel (CompiledKernel::gpu_launch): its arguments in
/// SpirvKernel::params order, the workgroups, and the workgroup size (the
/// kernel's local size, given to the pipeline as specialization constants 0..2
/// when SpirvKernel::local_size_spec_constants).
struct GpuLaunch {
    std::vector<brass::gpu::VulkanArg> args;
    uint32_t groups[3] = {1, 1, 1};
    uint32_t local_size[3] = {1, 1, 1};
    size_t probe_arg_index = static_cast<size_t>(-1);
    // Where the runtime @knob values start in `args` (a replayed launch takes
    // the knobs' current values there).
    size_t knob_arg_index = static_cast<size_t>(-1);
    size_t probe_if_arg_index = static_cast<size_t>(-1);
    size_t check_arg_index = static_cast<size_t>(-1);
    size_t telemetry_arg_index = static_cast<size_t>(-1);
};

/// One compiled kernel with its SPIR-V binary, CPU native builds, and reflection metadata.
class CompiledKernel {
public:
    std::string name;
    bool is_entry_kernel = true;
    bool is_pub = true;
    Stage stage = Stage::Compute;
    uint32_t grid_dim = 0;               // 0 = point kernel, 1..3 = 1D/2D/3D grid kernel
    uint32_t local_size[3] = {64, 1, 1};
    bool local_size_declared = false;    // from the source's @workgroup_size, not a default
    std::shared_ptr<const TypeRegistry> types;
    std::vector<KernelParamInfo> params; // Source parameters
    std::vector<KernelParamInfo> all_mir_params; // Includes implicit GridDim and ReturnStore
    std::vector<KernelParamInfo> block_bindings; // Descriptor-bound uniform<T> / buffer<T> used by the kernel
    std::vector<ProbeInfo> probes;
    // The GPU build's MIR instructions by the source function they came
    // from (every call is inlined, so the SPIR-V has one function): `self`
    // counts what a function's own body built, `total` adds what the
    // functions it called built inside it. Largest total first; the entry
    // function's total is the stage's whole count.
    struct FunctionCost { std::string name; uint32_t self = 0; uint32_t total = 0; };
    std::vector<FunctionCost> function_costs;
    // A profiled fragment stage (CompileOptions::profile): the source
    // function timed in each slot of its profile buffer (descriptor set 4,
    // binding 23), the stage itself in slot 0. Each slot is 8 u32 words, as
    // 64-bit (lo, hi) pairs: the lane-cycles spent in the function (the
    // subgroup clock, summed over the lanes that ran it), the lane-cycles of
    // those in the functions it called, and its visits by a lane. A lane
    // sums its own; one lane of each subgroup adds the subgroup's at the
    // stage's end. kProfileSlotWords / kMaxProfileSlots (lowering.h) give
    // the layout.
    std::vector<std::string> profile_functions;
    // The code compiled, hashed: its SPIR-V, or for a kernel with no GPU
    // build its lowered CPU functions (before they are built). Two compiles
    // with one hash are the same kernel (bro.kernel.reload's `kernels`).
    uint64_t code_hash = 0;
    bool probes_compiled = false;
    std::vector<std::string> check_labels;
    bool checks_compiled = false;
    bool trap_non_finite_compiled = false;
    std::function<std::shared_ptr<const CompiledKernel>()> build_probed_variant;
    std::function<std::shared_ptr<const CompiledKernel>(bool trap_nf)> build_checked_variant;
    std::function<std::string(std::string* err)> build_ptx_variant;
    std::function<MslArtifact(std::string* err)> build_msl_variant;

    bool has_unconditional_probes() const noexcept {
        for (const auto& p : probes) if (!p.is_conditional) return true;
        return false;
    }
    bool has_conditional_probes() const noexcept {
        for (const auto& p : probes) if (p.is_conditional) return true;
        return false;
    }
    Type return_type = Type::void_type();
    uint32_t return_flat_leaves = 0;
    uint32_t return_byte_size = 0;
    std::vector<ScalarKind> return_leaf_kinds;
    bool uses_f64 = false;               // only a @cpu kernel's (GPU code is f32)
    bool cpu_only = false;               // @cpu: no GPU build
    bool uses_grid_coords = false;
    bool uses_barriers_or_shared = false;
    int32_t max_stencil_radius = 0;
    int32_t stencil_halo[3] = {0, 0, 0};

    brass::target::SpirvKernel spirv;
    std::string spirv_disassembly;
    std::string ptx;
    std::string msl;
    std::string msl_entry;
    uint32_t msl_num_buffers = 0;
    uint32_t msl_scalar_params_bytes = 0;
    std::vector<uint32_t> msl_scalar_param_offsets;
    bool gpu_portability_ok = true;
    std::vector<std::string> gpu_portability_violations;
    bool spirv_equivalent = false;

    const std::string& ensure_ptx(std::string* err = nullptr) const;
    const MslArtifact& ensure_msl(std::string* err = nullptr) const;
    std::shared_ptr<const CompiledKernel> ensure_probed_variant() const;
    std::shared_ptr<const CompiledKernel> ensure_checked_variant(bool trap_non_finite) const;

    KernelVerifyReport verify() const;
    KernelSandboxReport verify_sandbox() const;
    /// Proves the GPU build's values over every input in the domains: which
    /// operations can make a NaN or infinity from finite operands, divide by
    /// zero, or convert an out-of-range float to an integer (a counterexample
    /// input for each that can), and the range of every float it returns or
    /// stores. A @compute kernel or function only (others report unsupported).
    KernelProveReport prove(const KernelProveOptions& opts = {}) const;
    brass::verify::GpuKernelContract build_gpu_contract(const brass::Function* mir_fn = nullptr) const;
    brass::GpuProverOptions build_gpu_prover_options(const brass::Function* mir_fn = nullptr) const;
    bool verify_dispatch_bounds(GridShape shape, std::span<const KernelArg> args, std::string* err = nullptr) const;
    bool verify_proof_receipt(std::string* err_out = nullptr) const;

    std::shared_ptr<brass::Module> gpu_mir_module_;
    std::string gpu_mir_entry_;
    std::optional<KernelSandboxReport> precomputed_sandbox_;

    std::vector<RuntimeKnobInfo> runtime_knobs;
    uint32_t runtime_knob_bytes = 0;
    std::shared_ptr<RuntimeKnobStorage> runtime_knob_storage;

    void init_runtime_knobs();
    bool set_knobs(const std::unordered_map<std::string, ConstValue>& overrides) const;
    // Takes the runtime knob values `from` has (the kernel a reload replaces)
    // for each knob of the same key and type.
    void adopt_knob_values(const CompiledKernel& from) const;
    const void* runtime_knob_data() const;
    uint64_t runtime_knob_generation() const;

    uint32_t telemetry_slots = 0;
    bool uses_telemetry = false;
    std::shared_ptr<TelemetryStorage> telemetry_storage;

    void init_telemetry();
    void set_telemetry_buffer(float* host_ptr, uint32_t capacity_floats, uint64_t gpu_address = 0) const;
    float* telemetry_host_ptr() const;
    uint32_t telemetry_capacity_floats() const;
    uint64_t telemetry_gpu_address() const;

    // The CPU builds: the point function and the grid function, lowered and
    // compiled the first time either is asked for (most kernels only ever run
    // on the GPU, and the CPU functions, the grid's vectorized over lanes,
    // are most of a compile). Invalid when the kernel has no CPU build or its
    // lowering or compilation failed (cpu_error() says why).
    const brass::codegen::KernelFunction& cpu_point_fn() const;
    const brass::codegen::KernelFunction& cpu_grid_fn() const;
    const std::string& cpu_error() const;
    bool has_cpu_build() const noexcept { return cpu_ != nullptr; }
    // Lazily lowers a pure-SSA Bronze-ABI MIR module for native call fusion.
    bool ensure_direct_cpu_mir(std::shared_ptr<const brass::Module>& out_mod,
                               std::string& out_entry,
                               std::string* err = nullptr) const;
    using PointBatchFn = void (*)(const uint64_t* args_pack, const double* coords, int32_t count, double* out_f64);
    bool ensure_cpu_point_batch(uint32_t arity, const uint32_t coord_param_indices[3],
                                PointBatchFn& out_fn, uint32_t& out_lanes, std::string* err = nullptr) const;
    // Whether the CPU functions are made already (no CPU build: true).
    bool cpu_built() const noexcept { return !cpu_ || cpu_->ready.load(std::memory_order_acquire); }
    // Cells the grid function computes per step along x: 8 or 4 (AVX2
    // lanes), or 1 when it runs one cell at a time (the CPU build is made).
    uint32_t cpu_grid_lanes() const;
    // Workgroup shared memory a CPU run needs (the CPU build is made).
    uint32_t cpu_shared_bytes() const;

    // The CPU functions: `lower` makes them (the module the kernel was
    // checked in held by it), then they are built once (compile_source).
    struct CpuBuild {
        std::once_flag once;
        std::atomic<bool> ready{false};   // set once `once` has run
        std::function<void(CpuBuild&)> lower;
        std::unique_ptr<brass::Module> module;
        brass::Function* point = nullptr;
        brass::Function* grid = nullptr;
        uint32_t grid_lanes = 1;
        uint32_t shared_bytes = 0;
        brass::codegen::KernelOptions options;
        brass::codegen::KernelFunction point_fn;
        brass::codegen::KernelFunction grid_fn;
        std::string error;

        std::once_flag direct_mir_once;
        std::function<void(std::shared_ptr<const brass::Module>&, std::string&, std::string&)> lower_direct_mir;
        std::shared_ptr<const brass::Module> direct_mir_module;
        std::string direct_mir_entry;
        std::string direct_mir_error;
        std::shared_ptr<void> point_batch_cache;
        // What the pieces above lower from (detail::install_cpu_build),
        // until the build has run.
        std::shared_ptr<void> source;
    };
    std::shared_ptr<CpuBuild> cpu_;

    bool valid() const noexcept {
        return !spirv.words.empty() || cpu_ != nullptr;
    }
    bool has_return_value() const noexcept { return !return_type.is_void(); }

    const KernelParamInfo* find_param(std::string_view pname) const noexcept;

    // -----------------------------------------------------------------------
    // CPU Point Evaluation (single continuous point or single grid cell)
    // -----------------------------------------------------------------------

    /// Evaluates a point kernel at `args` and writes the return value into `out_return`.
    /// For a grid kernel (`grid_dim > 0`), evaluates at grid coordinate `(0, 0, 0)` of shape `(1, 1, 1)`.
    bool eval_cpu(std::span<const KernelArg> args, void* out_return = nullptr, std::string* err = nullptr) const;
    bool eval_cpu(std::initializer_list<KernelArg> args, void* out_return = nullptr, std::string* err = nullptr) const {
        return eval_cpu(std::span<const KernelArg>(args.begin(), args.size()), out_return, err);
    }

    /// Evaluates a grid/stencil/store kernel at a single grid cell `(gx, gy, gz)` within `shape` on the CPU.
    bool eval_grid_point_cpu(
        int32_t gx, int32_t gy, int32_t gz,
        GridShape shape,
        std::span<const KernelArg> args,
        void* out_return = nullptr,
        std::string* err = nullptr) const;
    bool eval_grid_point_cpu(
        int32_t gx, int32_t gy, int32_t gz,
        GridShape shape,
        std::initializer_list<KernelArg> args,
        void* out_return = nullptr,
        std::string* err = nullptr) const {
        return eval_grid_point_cpu(gx, gy, gz, shape, std::span<const KernelArg>(args.begin(), args.size()), out_return, err);
    }

    float eval_f32(std::span<const KernelArg> args) const;
    float eval_f32(std::initializer_list<KernelArg> args) const {
        return eval_f32(std::span<const KernelArg>(args.begin(), args.size()));
    }
    double eval_f64(std::span<const KernelArg> args) const;
    double eval_f64(std::initializer_list<KernelArg> args) const {
        return eval_f64(std::span<const KernelArg>(args.begin(), args.size()));
    }
    int32_t eval_i32(std::span<const KernelArg> args) const;
    int32_t eval_i32(std::initializer_list<KernelArg> args) const {
        return eval_i32(std::span<const KernelArg>(args.begin(), args.size()));
    }
    int64_t eval_i64(std::span<const KernelArg> args) const;
    int64_t eval_i64(std::initializer_list<KernelArg> args) const {
        return eval_i64(std::span<const KernelArg>(args.begin(), args.size()));
    }

    float eval_point_2d_f32(int32_t gx, int32_t gy, uint32_t width, uint32_t height,
                            std::span<const KernelArg> args) const;
    float eval_point_2d_f32(int32_t gx, int32_t gy, uint32_t width, uint32_t height,
                            std::initializer_list<KernelArg> args) const {
        return eval_point_2d_f32(gx, gy, width, height, std::span<const KernelArg>(args.begin(), args.size()));
    }
    double eval_point_2d_f64(int32_t gx, int32_t gy, uint32_t width, uint32_t height,
                             std::span<const KernelArg> args) const;
    double eval_point_2d_f64(int32_t gx, int32_t gy, uint32_t width, uint32_t height,
                             std::initializer_list<KernelArg> args) const {
        return eval_point_2d_f64(gx, gy, width, height, std::span<const KernelArg>(args.begin(), args.size()));
    }

    // -----------------------------------------------------------------------
    // CPU Grid Dispatch (runs the kernel over the full 1D/2D/3D grid on CPU)
    // -----------------------------------------------------------------------

    bool dispatch_cpu(
        GridShape shape,
        std::span<const KernelArg> args,
        void* return_store_out = nullptr,
        std::string* err = nullptr) const;
    bool dispatch_cpu(
        GridShape shape,
        std::initializer_list<KernelArg> args,
        void* return_store_out = nullptr,
        std::string* err = nullptr) const {
        return dispatch_cpu(shape, std::span<const KernelArg>(args.begin(), args.size()), return_store_out, err);
    }

    // -----------------------------------------------------------------------
    // GPU (Vulkan) Dispatch & Point Evaluation
    // -----------------------------------------------------------------------

    // A dispatch on a device the caller owns: `args` with every store a
    // KernelArg::device, `return_address` the buffer of the per-cell returns
    // (gpu_return_bytes; ignored for a kernel that returns nothing). Fills
    // `out` with the push-constant arguments (brass::gpu::pack_push_constants
    // packs them into the SPIR-V's block) and the workgroups; checks what
    // dispatch_gpu checks (argument count and kinds, a store accessed at the
    // cells covering the grid). dispatch_gpu runs on brass's own device
    // through it.
    bool gpu_launch(
        GridShape shape,
        std::span<const KernelArg> args,
        uint64_t return_address,
        GpuLaunch& out,
        std::string* err = nullptr) const;
    // Bytes of the per-cell returns of a dispatch over `shape` (0 for a kernel
    // that returns nothing).
    size_t gpu_return_bytes(GridShape shape) const noexcept;

    bool dispatch_gpu(
        GridShape shape,
        std::span<const KernelArg> args,
        void* return_store_out = nullptr,
        std::string* err = nullptr) const;
    bool dispatch_gpu(
        GridShape shape,
        std::initializer_list<KernelArg> args,
        void* return_store_out = nullptr,
        std::string* err = nullptr) const {
        return dispatch_gpu(shape, std::span<const KernelArg>(args.begin(), args.size()), return_store_out, err);
    }

    bool eval_gpu(std::span<const KernelArg> args, void* out_return = nullptr, std::string* err = nullptr) const;
    bool eval_gpu(std::initializer_list<KernelArg> args, void* out_return = nullptr, std::string* err = nullptr) const {
        return eval_gpu(std::span<const KernelArg>(args.begin(), args.size()), out_return, err);
    }
    float eval_gpu_f32(std::span<const KernelArg> args, std::string* err = nullptr) const;
    float eval_gpu_f32(std::initializer_list<KernelArg> args, std::string* err = nullptr) const {
        return eval_gpu_f32(std::span<const KernelArg>(args.begin(), args.size()), err);
    }
    double eval_gpu_f64(std::span<const KernelArg> args, std::string* err = nullptr) const;
    double eval_gpu_f64(std::initializer_list<KernelArg> args, std::string* err = nullptr) const {
        return eval_gpu_f64(std::span<const KernelArg>(args.begin(), args.size()), err);
    }

    // -----------------------------------------------------------------------
    // Target Agreement (CPU vs GPU parity check)
    // -----------------------------------------------------------------------

    ParityReport compare_cpu_gpu(
        GridShape shape,
        std::span<const KernelArg> args,
        double rel_tol = 1e-5,
        double abs_tol = 1e-6) const;
    ParityReport compare_cpu_gpu(
        GridShape shape,
        std::initializer_list<KernelArg> args,
        double rel_tol = 1e-5,
        double abs_tol = 1e-6) const {
        return compare_cpu_gpu(shape, std::span<const KernelArg>(args.begin(), args.size()), rel_tol, abs_tol);
    }

    // -----------------------------------------------------------------------
    // Named Probes (`probe("label", expr)`)
    // -----------------------------------------------------------------------

    bool probe_cpu(
        int32_t gx, int32_t gy, int32_t gz,
        GridShape shape,
        std::span<const KernelArg> args,
        std::vector<ProbeSample>& out,
        std::string* err = nullptr) const;
    bool probe_cpu(
        int32_t gx, int32_t gy, int32_t gz,
        GridShape shape,
        std::initializer_list<KernelArg> args,
        std::vector<ProbeSample>& out,
        std::string* err = nullptr) const {
        return probe_cpu(gx, gy, gz, shape, std::span<const KernelArg>(args.begin(), args.size()), out, err);
    }

    bool probe_gpu(
        int32_t gx, int32_t gy, int32_t gz,
        GridShape shape,
        std::span<const KernelArg> args,
        std::vector<ProbeSample>& out,
        std::string* err = nullptr) const;
    bool probe_gpu(
        int32_t gx, int32_t gy, int32_t gz,
        GridShape shape,
        std::initializer_list<KernelArg> args,
        std::vector<ProbeSample>& out,
        std::string* err = nullptr) const {
        return probe_gpu(gx, gy, gz, shape, std::span<const KernelArg>(args.begin(), args.size()), out, err);
    }

    // -----------------------------------------------------------------------
    // Runtime Checks (`check("label", cond)` / `trap_non_finite`) & `probe_if`
    // -----------------------------------------------------------------------

    CheckReport check_cpu(
        GridShape shape,
        std::span<const KernelArg> args,
        bool trap_non_finite = true,
        std::string* err = nullptr) const;
    CheckReport check_cpu(
        GridShape shape,
        std::initializer_list<KernelArg> args,
        bool trap_non_finite = true,
        std::string* err = nullptr) const {
        return check_cpu(shape, std::span<const KernelArg>(args.begin(), args.size()), trap_non_finite, err);
    }

    CheckReport check_gpu(
        GridShape shape,
        std::span<const KernelArg> args,
        bool trap_non_finite = true,
        std::string* err = nullptr) const;
    CheckReport check_gpu(
        GridShape shape,
        std::initializer_list<KernelArg> args,
        bool trap_non_finite = true,
        std::string* err = nullptr) const {
        return check_gpu(shape, std::span<const KernelArg>(args.begin(), args.size()), trap_non_finite, err);
    }

    bool probe_if_cpu(
        GridShape shape,
        std::span<const KernelArg> args,
        std::vector<ConditionalProbeSample>& out,
        uint32_t max_samples = 32,
        std::string* err = nullptr) const;
    bool probe_if_cpu(
        GridShape shape,
        std::initializer_list<KernelArg> args,
        std::vector<ConditionalProbeSample>& out,
        uint32_t max_samples = 32,
        std::string* err = nullptr) const {
        return probe_if_cpu(shape, std::span<const KernelArg>(args.begin(), args.size()), out, max_samples, err);
    }

    bool probe_if_gpu(
        GridShape shape,
        std::span<const KernelArg> args,
        std::vector<ConditionalProbeSample>& out,
        uint32_t max_samples = 32,
        std::string* err = nullptr) const;
    bool probe_if_gpu(
        GridShape shape,
        std::initializer_list<KernelArg> args,
        std::vector<ConditionalProbeSample>& out,
        uint32_t max_samples = 32,
        std::string* err = nullptr) const {
        return probe_if_gpu(shape, std::span<const KernelArg>(args.begin(), args.size()), out, max_samples, err);
    }

    std::function<bool(std::shared_ptr<brass::Module>&, std::string&)> rebuild_gpu_mir_;

private:
    // The Vulkan pipeline, built on the first GPU dispatch and shared by copies.
    struct GpuCache {
        std::mutex mu;
        std::unique_ptr<brass::gpu::VulkanModule> module;
        std::shared_ptr<const CompiledKernel> probed_variant;
        std::shared_ptr<const CompiledKernel> checked_variant_no_nf;
        std::shared_ptr<const CompiledKernel> checked_variant_nf;
        bool ptx_tried = false;
        std::string ptx_cached;
        std::string ptx_error;
        bool msl_tried = false;
        MslArtifact msl_cached;
        std::string msl_error;
        std::shared_ptr<brass::Module> gpu_mir_rebuilt;
        std::string gpu_mir_rebuilt_entry;
    };
    std::shared_ptr<GpuCache> gpu_cache_ = std::make_shared<GpuCache>();
};

/// Result of compiling a .bk source unit.
/// A module-level resource (`@binding(set, binding) var name: T;`) of the
/// compiled module or one it imports. A uniform's fields are laid out by
/// `types.block_layout` / `block_field_offset` (std140), a buffer's
/// elements std430.
struct ResourceInfo {
    std::string name;
    std::string module;
    uint32_t set = 0;
    uint32_t binding = 0;
    Type type;
    uint32_t image_format = 0;   // a storage image's SPIR-V ImageFormat
};

struct CompileResult {
    bool ok = false;
    std::string module_name;
    DiagnosticBag diagnostics;
    TypeRegistry types;
    std::vector<ResourceInfo> resources;   // by set, then binding
    std::vector<ConstInfo> constants;      // root module's pub consts and @knob consts
    std::vector<EnumInfo> enums;           // root module's pub enums (and re-exported pub enums)
    std::vector<ProbeInfo> probes;         // distinct probes across compiled functions
    std::vector<std::string> exported_functions; // root module's pub fn names
    std::vector<CompiledKernel> kernels;

    std::string source;
    std::string file_name = "kernel.bk";
    CompileOptions options;
    std::unordered_map<std::string, std::string> loaded_modules;
    std::vector<std::string> imports;      // the modules it imported, directly or not (sorted)
    std::vector<std::filesystem::path> search_paths;
    ModuleRegistry::ModuleResolver module_resolver;

    // Diagnostic, not content: whether it came from the compile cache
    // (compile_cache.h), and for a miss a short reason ("no entry",
    // "module changed: world::fields", ...).
    CacheStatus cache_status = CacheStatus::Off;
    std::string cache_note;

    struct CompileTimings {
        double parse_ms = 0.0;
        double sema_ms = 0.0;
        double lower_ms = 0.0;
        double gpu_opt_ms = 0.0;
        double spirv_ms = 0.0;
        double total_ms = 0.0;
    };
    CompileTimings timings;

    const CompiledKernel* find_kernel(std::string_view name) const noexcept;
    const CompiledKernel* default_kernel() const noexcept {
        return kernels.empty() ? nullptr : &kernels.front();
    }
    std::string error_message() const { return diagnostics.format_all(); }

    /// Recompiles the module with updated `@knob` overrides without editing source text.
    CompileResult with_knobs(const std::unordered_map<std::string, ConstValue>& overrides) const;

    /// Compiles forward-mode gradients d(fn_name)/d(knob) for each listed float/vec `@knob`.
    CompileResult compile_knob_grads(
        std::string_view fn_name,
        const std::vector<std::string>& knob_names) const;

    /// Compiles a `@kernel @grid(D)` loss-gradient reduction kernel accumulating
    /// `d(fn_name)/d(knob)` over all grid cells into `rw_store<f32, 1>` via `atomic_add`,
    /// with `runtime_knobs = true` so iterative optimization needs zero recompilation.
    CompileResult compile_knob_grid_grads(
        std::string_view fn_name,
        const std::vector<std::string>& knob_names,
        uint32_t grid_dim = 1) const;

    /// True when `key` is this module's file or a module it imported.
    bool depends_on(const std::string& key) const;
    /// Recompiles with new sources, keyed by module name or by the root's
    /// file name; every other module keeps the source it had. Without
    /// `use_resolver` a module it did not hold yet is not found (a compile
    /// off the thread the resolver runs JS on).
    CompileResult with_sources(const std::unordered_map<std::string, std::string>& sources,
                               bool use_resolver = true) const;
};

/// Stateful compiler holding a ModuleRegistry (standard library + custom modules + search paths).
class Compiler {
public:
    Compiler();

    ModuleRegistry& modules() noexcept { return modules_; }
    const ModuleRegistry& modules() const noexcept { return modules_; }

    void register_module(std::string name, std::string source);
    void add_search_path(std::filesystem::path dir);
    void set_module_resolver(ModuleRegistry::ModuleResolver resolver) {
        modules_.set_resolver(std::move(resolver));
    }

    // Through the compile cache when one is set (compile_cache.h).
    CompileResult compile_source(
        std::string_view source,
        std::string file_name = "kernel.bk",
        const CompileOptions& opts = {});

    CompileResult compile_file(
        const std::filesystem::path& path,
        const CompileOptions& opts = {});

    /// Whether this compiler's compiles go through the compile cache (on by
    /// default; it is used only when set_compile_cache names a directory).
    void set_use_compile_cache(bool on) noexcept { use_cache_ = on; }

private:
    CompileResult compile_uncached(std::string_view source, std::string file_name, const CompileOptions& opts);

    ModuleRegistry modules_;
    bool use_cache_ = true;
};

/// Convenience one-shot compilation functions.
CompileResult compile_source(
    std::string_view source,
    std::string file_name = "kernel.bk",
    const CompileOptions& opts = {});

CompileResult compile_file(
    const std::filesystem::path& path,
    const CompileOptions& opts = {});

} // namespace brokernel
