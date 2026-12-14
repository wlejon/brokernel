#pragma once
// Internal shared structures for brokernel MIR lowering (src/lowering_mir.cpp & src/lowering_expr.cpp).

#include "brokernel/lowering.h"
#include "lowering_ops.h"

#include <functional>
#include <map>
#include <optional>
#include <set>
#include <span>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace brokernel::detail {

// Inline small-vector for SSA leaf values (4 inline = 32 B, covers scalars and
// vec2/vec3/vec4 without heap allocation; spills to heap only for larger structs/matrices).
class ValueList {
public:
    static constexpr size_t kInline = 4;

    ValueList() = default;
    ValueList(std::initializer_list<brass::Value*> il) {
        reserve(il.size());
        for (brass::Value* v : il) push_back(v);
    }
    ValueList(brass::Value* const* first, brass::Value* const* last) {
        assign(first, last);
    }
    operator std::vector<brass::Value*>() const {
        return std::vector<brass::Value*>(begin(), end());
    }
    explicit ValueList(size_t n, brass::Value* v = nullptr) {
        if (n <= kInline) {
            for (size_t i = 0; i < n; ++i) inline_[i] = v;
            count_ = static_cast<uint32_t>(n);
        } else {
            heap_.assign(n, v);
            count_ = static_cast<uint32_t>(n);
        }
    }

    size_t size() const noexcept { return count_; }
    bool empty() const noexcept { return count_ == 0; }
    brass::Value** data() noexcept { return count_ <= kInline ? inline_ : heap_.data(); }
    brass::Value* const* data() const noexcept { return count_ <= kInline ? inline_ : heap_.data(); }
    brass::Value** begin() noexcept { return data(); }
    brass::Value** end() noexcept { return data() + count_; }
    brass::Value* const* begin() const noexcept { return data(); }
    brass::Value* const* end() const noexcept { return data() + count_; }
    brass::Value*& operator[](size_t i) noexcept { return data()[i]; }
    brass::Value* operator[](size_t i) const noexcept { return data()[i]; }
    brass::Value*& front() noexcept { return data()[0]; }
    brass::Value* front() const noexcept { return data()[0]; }
    brass::Value*& back() noexcept { return data()[count_ - 1]; }
    brass::Value* back() const noexcept { return data()[count_ - 1]; }

    void push_back(brass::Value* v) {
        if (count_ < kInline) {
            inline_[count_++] = v;
        } else {
            if (count_ == kInline) {
                heap_.reserve(8);
                heap_.assign(inline_, inline_ + kInline);
            }
            heap_.push_back(v);
            ++count_;
        }
    }

    void reserve(size_t n) {
        if (n > kInline) heap_.reserve(n);
    }

    void resize(size_t n, brass::Value* v = nullptr) {
        if (n <= kInline) {
            if (count_ > kInline) {
                for (size_t i = 0; i < n; ++i) inline_[i] = heap_[i];
                heap_.clear();
            } else {
                for (size_t i = count_; i < n; ++i) inline_[i] = v;
            }
            count_ = static_cast<uint32_t>(n);
        } else {
            if (count_ <= kInline) heap_.assign(inline_, inline_ + count_);
            heap_.resize(n, v);
            count_ = static_cast<uint32_t>(n);
        }
    }

    void clear() noexcept {
        count_ = 0;
        heap_.clear();
    }

    void assign(brass::Value* const* first, brass::Value* const* last) {
        clear();
        const size_t n = static_cast<size_t>(last - first);
        reserve(n);
        for (size_t i = 0; i < n; ++i) push_back(first[i]);
    }

    template <typename It>
    void insert(brass::Value** pos, It first, It last) {
        // Only used as insert(end(), first, last) in lowering.
        (void)pos;
        for (; first != last; ++first) push_back(*first);
    }

private:
    brass::Value* inline_[kInline]{};
    std::vector<brass::Value*> heap_;
    uint32_t count_ = 0;
};

brass::Type to_mir_scalar_type(ScalarKind sk);
uint32_t swizzle_index(char c);
bool stmt_has_return(const Stmt* s);
void collect_assigned_names(const Stmt* s, std::set<std::string>& out);
// lowering_atomic.cpp: the value an atomic `op` stores over `cur` (`cmp` is
// atomic_cas's comparand). f32 min / max ignore a NaN operand.
brass::Value* atomic_combine(brass::Builder& sb, const std::string& op, bool is_u, bool is_f,
                             brass::Value* cur, brass::Value* v, brass::Value* cmp);

// lowering_math.cpp: the transcendentals as MIR arithmetic, one algorithm for
// the CPU and the GPU. nullptr when `name` is not one of them.
brass::Value* lower_transcendental_1(Ops& b, std::string_view name, brass::Value* x, ScalarKind sk);
brass::Value* lower_transcendental_2(Ops& b, std::string_view name, brass::Value* x, brass::Value* y,
                                     ScalarKind sk);
// isnan / isinf by their bit patterns (a bool).
brass::Value* lower_float_class(Ops& b, std::string_view name, brass::Value* x, ScalarKind sk);

struct LoopLoweringCtx {
    brass::BasicBlock* head_bb = nullptr;
    brass::BasicBlock* exit_bb = nullptr;
    int broke_var_id = -1;
    int cont_var_id = -1;
};

// A vector build's loop-carried values. A loop's head takes its carried
// values' types from the values entering it, before its body is lowered; a
// value the body makes varying, or changes in a loop whose lanes leave at
// different iterations, cannot be carried in a scalar. Such a value is
// recorded here as (loop, variable, leaf) — loops numbered in lowering order,
// which a rebuild repeats — and the build is redone with it widened at that
// loop's entry, until no loop records one.
struct VectorPlan {
    std::set<std::tuple<int, int, size_t>> widen;
    bool redo = false;
};

struct MirBodyLowerer {
    const CheckedModule& mod;
    const CheckedFunction& root_fn;
    DiagnosticBag& diags;
    brass::codegen::KernelBuilder& kb;
    Ops b;
    bool is_gpu = true;

    brass::Value* gx = nullptr;
    brass::Value* gy = nullptr;
    brass::Value* gz = nullptr;
    brass::Value* gw = nullptr;
    brass::Value* gh = nullptr;
    brass::Value* gd = nullptr;
    brass::Value* lid_x = nullptr;
    brass::Value* lid_y = nullptr;
    brass::Value* lid_z = nullptr;
    brass::Value* wgid_x = nullptr;
    brass::Value* wgid_y = nullptr;
    brass::Value* wgid_z = nullptr;
    brass::Value* lsz_x = nullptr;
    brass::Value* lsz_y = nullptr;
    brass::Value* lsz_z = nullptr;
    brass::Value* nwg_x = nullptr;
    brass::Value* nwg_y = nullptr;
    brass::Value* nwg_z = nullptr;
    brass::Value* cpu_shared_base = nullptr;
    brass::Value* cpu_barrier_fn = nullptr;
    brass::Value* cpu_barrier_ctx = nullptr;
    brass::Value* cpu_probe_ptr = nullptr;
    brass::Value* cpu_probe_active = nullptr;
    brass::Value* gpu_probe_ptr = nullptr;
    // CompileOptions::profile, on a fragment stage's GPU build: each inlined
    // call is timed with the subgroup clock into its function's slot
    // (CompiledKernel::profile_functions), and its caller's child cycles.
    // A lane sums its own in private memory (3 words a slot: cycles, child
    // cycles, visits); profile_flush adds the subgroup's to the buffer.
    bool profiling = false;
    uint32_t profile_active = 0;                       // the slot of the function being lowered
    std::vector<std::string>* profile_names = nullptr; // by slot
    brass::Value* profile_mem = nullptr;
    uint32_t profile_slot(const std::string& name);
    brass::Value* profile_clock();
    // Adds `start`..now to `slot`, and to `parent`'s child cycles (parent < 0: none).
    void profile_add(uint32_t slot, int64_t parent, brass::Value* start);
    void profile_flush();
    brass::Value* cpu_probe_if_ptr = nullptr;
    brass::Value* cpu_probe_if_active = nullptr;
    brass::Value* gpu_probe_if_ptr = nullptr;
    brass::Value* cpu_check_ptr = nullptr;
    brass::Value* cpu_check_active = nullptr;
    brass::Value* gpu_check_ptr = nullptr;
    std::vector<std::string> check_labels;
    std::unordered_map<size_t, std::pair<brass::Value*, brass::Value*>> cpu_block_ptrs;
    std::set<size_t> used_block_params;

    int next_var_id = 1;
    std::unordered_map<int, ValueList> var_values;
    std::vector<std::pair<std::string, int>> scope_bindings;
    std::vector<size_t> scope_marks;
    std::vector<LoopLoweringCtx> loop_stack;

    // Cached per-callee AST scans (computed once per CheckedFunction* per compile).
    struct CalleeScanCache {
        std::set<std::string> assigned;
        std::set<std::string> dyn_vars;
    };
    std::unordered_map<const CheckedFunction*, CalleeScanCache> callee_scan_cache;
    const CalleeScanCache& scan_callee(const CheckedFunction& callee);

    // Cached last debug file lookup for LocScope.
    std::string last_loc_file;
    uint32_t last_loc_file_id = 0;

    int has_returned_var_id = -1;
    int ret_val_var_id = -1;
    Type active_return_type = Type::void_type();

    VectorPlan* vplan = nullptr;   // set for a vector build (b.lanes != 0)
    int loop_seq = 0;
    // Every cell this body runs is at least the kernel's stencil halo from
    // the grid's x edges, so a stencil read's x needs no clamp (and in a
    // vector build stays x's stride: one contiguous load).
    bool x_interior = false;

    // Which store accesses the dispatch bounds rather than the access. One
    // at a cell of the grid (a stencil read, read() / write(), or an index
    // of the cell's own coordinates: g.x(), g.y(), g.z() in their places,
    // or g.linear_index() into a 1D store) is in bounds whenever its store
    // covers the grid's first `dim` axes, which the host checks once per
    // dispatch (KernelParamInfo::grid_cover_dim); any other access is
    // bounded (Ops::Bound). Only a compute kernel over a grid, with the
    // GPU's grid guard (no barriers), has its cells' coordinates in the
    // grid: a point kernel's or a barrier kernel's invocations run past it,
    // so their accesses are all bounded but a stencil's clamped reads. Every
    // build of a kernel decides alike, so grid_cover holds for all of them.
    bool cell_coords_in_grid = true;
    std::unordered_map<const brass::Value*, size_t> store_param;   // a store parameter's pointer -> its index
    std::vector<uint32_t> grid_cover;                              // per parameter
    std::vector<uint8_t> store_nonatomic_access;                   // per parameter: any non-atomic read/write
    std::vector<uint8_t> store_atomic_access;                      // per parameter: any atomic_* access
    std::unordered_set<const brass::Value*> linear_indices;        // values of g.linear_index()
    // A store parameter's leaves, its pointer recorded.
    void bind_store_param(size_t index, const ValueList& store) { store_param[store[0]] = index; }
    // CPU alias class for store/return accesses (1 = runtime frame/knobs, 2 = read-only store/stencil, 3 = writable).
    uint16_t cpu_store_alias_class(const brass::Value* base_ptr) const {
        if (is_gpu) return 0;
        auto it = store_param.find(base_ptr);
        if (it == store_param.end() || it->second >= root_fn.params.size()) return 3;
        const CheckedParam& p = root_fn.params[it->second];
        if (p.role == ParamRole::Stencil || (p.role == ParamRole::Store && p.access == AccessMode::Read)) return 2;
        return 3;
    }
    // A texture parameter's placeholder value -> its parameter index.
    std::unordered_map<const brass::Value*, size_t> texture_param;
    // The bound parameter at an index of texture_param / block_param: the
    // root function's parameters, then the module-level resources
    // (CheckedModule::globals) after them.
    const CheckedParam& bound_param(size_t index) const {
        return index < root_fn.params.size() ? root_fn.params[index] : mod.globals[index - root_fn.params.size()];
    }
    // A module-level resource named by `e`: a placeholder recorded as a
    // parameter's is, made at each use (it is a constant).
    ValueList global_value(const Expr* e) {
        const size_t index = root_fn.params.size() + static_cast<size_t>(e->global_index);
        const CheckedParam& p = bound_param(index);
        if (p.role == ParamRole::Shared) return {b.build_iconst_i32(0)};
        if (p.type.is_block()) used_block_params.insert(index);
        brass::Value* v = b.build_iconst_i32(static_cast<int32_t>((p.descriptor_set << 16) | p.descriptor_binding));
        (p.type.is_block() ? block_param : texture_param)[v] = index;
        return {v};
    }
    // An image's or a sampler's method (lowering_texture.cpp).
    ValueList lower_texture_call(const Expr* e);
    // A ray_query's method (lowering_rayquery.cpp).
    ValueList lower_ray_query_method(const Expr* e);

    // Buffers at descriptors (lowering_block.cpp). A block parameter's
    // placeholder value -> its parameter index.
    std::unordered_map<const brass::Value*, size_t> block_param;
    using BlockLayout = TypeRegistry::BlockLayout;
    struct BlockPlace {
        size_t param = 0;
        bool std140 = false;
        bool aligned16 = true;
        bool vec4_base = false;
        brass::Value* offset = nullptr;   // bytes, i32
        Type type;
        std::vector<uint32_t> lanes;      // a swizzle's
        // The element of a buffer<T> it is in, and how many there are: an
        // access outside reads zero, stores nothing. Null: not checked (a
        // uniform, or CompileOptions::unchecked_indices on the GPU).
        brass::Value* elem_index = nullptr;   // i32
        brass::Value* elem_count = nullptr;   // i32 on the GPU, i64 on the CPU
    };
    void bound_block_element(BlockPlace& p, brass::Value* idx);
    brass::Value* block_len(size_t param, const Type& elem);
    ValueList block_load_words(const BlockPlace& p);
    ValueList block_atomic_word(const BlockPlace& p, const std::string& op, const std::vector<ValueList>& args);
    // `leaves_if_out` unless `p` is in its buffer, then what `access` gives.
    ValueList in_block_bounds(const BlockPlace& p, ValueList leaves_if_out, const std::function<ValueList()>& access);
    std::unordered_map<int, BlockPlace> block_places;
    BlockLayout block_layout(const Type& t, bool std140) const { return mod.types.block_layout(t, std140); }
    uint32_t block_stride(const Type& elem, bool std140) const { return mod.types.block_stride(elem, std140); }
    uint32_t block_field_offset(const StructDef& sdef, const std::string& field, bool std140) const {
        return mod.types.block_field_offset(sdef, field, std140);
    }
    uint32_t uniform_bytes(const CheckedParam& param) const;
    bool block_place(const Expr* e, BlockPlace& p);
    bool is_block_path(const Expr* e) const;
    void block_words(const Type& t, bool std140, brass::Value* base, std::vector<brass::Value*>& out,
                     std::vector<ScalarKind>& kinds);
    ValueList block_load(const Expr* e, const BlockPlace& p);
    void block_store(const Expr* e, const BlockPlace& p, const ValueList& value);
    std::optional<ValueList> try_block_read(const Expr* e);
    bool try_block_assign(const Stmt* s, ValueList rhs);
    ValueList block_atomic(const Expr* e, const BlockPlace& p, const std::string& op,
                           const std::vector<ValueList>& args);

    // Shared workgroup memory (lowering_block.cpp).
    struct SharedVar {
        brass::Value* gpu_base = nullptr;
        uint32_t cpu_byte_offset = 0;
        Type type;
        bool gpu_alloc_f32 = false;
    };
    std::unordered_map<std::string, SharedVar> shared_vars;
    uint32_t total_cpu_shared_bytes = 0;
    std::string active_fn_name;
    struct SharedPlace {
        const SharedVar* var = nullptr;
        brass::Value* word_offset = nullptr;   // words (4 bytes), i32
        Type type;
        std::vector<uint32_t> lanes;
    };
    std::unordered_map<int, SharedPlace> shared_places;
    void init_shared_memory();
    bool shared_place(const Expr* e, SharedPlace& p);
    bool is_shared_path(const Expr* e) const;
    ValueList shared_load(const Expr* e, const SharedPlace& p);
    void shared_store(const Expr* e, const SharedPlace& p, const ValueList& value);
    std::optional<ValueList> try_shared_read(const Expr* e);
    bool try_shared_assign(const Stmt* s, ValueList rhs);
    // Atomics on blocks and shared memory (lowering_atomic.cpp).
    ValueList shared_atomic(const Expr* e, const SharedPlace& p, const std::string& op,
                            const std::vector<ValueList>& args);
    // An f32 atomic `op` with operand `v` as a compare-and-swap loop on the
    // word's bits, from `init_bits` (the word as read); `cas(expected,
    // desired)` swaps and returns the bits it found. Returns the old value.
    brass::Value* f32_cas_loop(const std::string& op, brass::Value* v, brass::Value* init_bits,
                               const std::function<brass::Value*(brass::Value*, brass::Value*)>& cas);

    // Function-local stack/Function-storage array places (lowering_block.cpp).
    struct LocalPlace {
        brass::Value* base = nullptr;
        brass::Value* word_offset = nullptr;   // element offset (units of elem_bytes), i32
        Type type;
        std::vector<uint32_t> lanes;
        uint32_t elem_bytes = 4;
        uint32_t total_words = 1;
    };
    std::unordered_map<int, LocalPlace> local_places;
    std::map<std::vector<uint64_t>, LocalPlace> const_array_slots;
    std::set<std::string> dyn_indexed_vars;
    void collect_dyn_indexed_vars(const std::vector<StmtPtr>& stmts);
    brass::Value* alloc_entry_slot(uint32_t bytes, uint32_t align);
    LocalPlace get_or_create_const_slot(const Type& t, const ValueList& leaves);
    LocalPlace materialize_array_slot(const Type& t, const ValueList& leaves, bool allow_const_slot = false);
    int alloc_local_place_var(const std::string& name, const Type& t, const ValueList& init_leaves,
                              bool is_const_init = false);
    bool is_local_path(const Expr* e, bool for_assign = false) const;
    bool local_place(const Expr* e, LocalPlace& p);
    ValueList local_load(const Expr* e, const LocalPlace& p);
    void local_store(const Expr* e, const LocalPlace& p, const ValueList& value);
    std::optional<ValueList> try_local_read(const Expr* e);
    bool try_local_assign(const Stmt* s, ValueList rhs);
    void assign_local_lvalue(const Stmt* s, const ValueList& rhs);

    // Structured store sub-element places (lowering_store_place.cpp).
    struct StorePlace {
        ValueList store;
        brass::Value* linear_idx = nullptr;
        uint32_t elem_bytes = 0;
        brass::Value* rel_byte_off = nullptr;
        Type type;
        std::vector<uint32_t> lanes;
    };
    bool is_store_subpath(const Expr* e) const;
    bool store_place(const Expr* e, StorePlace& p);
    ValueList store_place_load(const StorePlace& p);
    void store_place_store(const StorePlace& p, const ValueList& value);
    std::optional<ValueList> try_store_place_read(const Expr* e);
    bool try_store_place_assign(const Stmt* s, ValueList rhs);

    // Runtime @knobs (runtime_knobs.cpp).
    brass::Value* cpu_knobs_ptr = nullptr;
    std::unordered_map<uint32_t, ValueList> gpu_knob_values;
    ValueList lower_runtime_knob(const Expr* e);

    // Runtime telemetry buffer (lowering_telemetry.cpp).
    brass::Value* cpu_telemetry_ptr = nullptr;
    brass::Value* cpu_telemetry_cap = nullptr;
    brass::Value* gpu_telemetry_ptr = nullptr;
    brass::Value* gpu_telemetry_cap = nullptr;
    void lower_telemetry(brass::Value* slot_v, ScalarKind slot_sk, brass::Value* val_v, ScalarKind val_sk);

    // `store` accessed at a cell, covering `dim` axes: its pointer alone.
    ValueList at_cells(const ValueList& store, uint32_t dim);
    // `store` (of `dim` axes) accessed at (x, y, z): at_cells when those are
    // the cell's coordinates, else the store bounded.
    ValueList store_access(const ValueList& store, uint32_t dim, brass::Value* x, brass::Value* y, brass::Value* z);

    MirBodyLowerer(const CheckedModule& m, const CheckedFunction& f, DiagnosticBag& d,
                   brass::codegen::KernelBuilder& kbuilder, bool gpu)
        : mod(m), root_fn(f), diags(d), kb(kbuilder), b(kbuilder.builder()), is_gpu(gpu),
          cell_coords_in_grid(f.stage == Stage::Compute && f.grid_dim > 0 && !f.uses_barriers_or_shared),
          grid_cover(f.params.size(), 0), store_nonatomic_access(f.params.size(), 0),
          store_atomic_access(f.params.size(), 0), active_fn_name(f.name) {}

    void push_scope() { scope_marks.push_back(scope_bindings.size()); }
    void pop_scope() {
        const size_t mark = scope_marks.back();
        scope_marks.pop_back();
        const bool has_bp = !block_places.empty();
        const bool has_sp = !shared_places.empty();
        const bool has_lp = !local_places.empty();
        for (size_t i = mark; i < scope_bindings.size(); ++i) {
            const int id = scope_bindings[i].second;
            var_values.erase(id);
            if (has_bp) block_places.erase(id);
            if (has_sp) shared_places.erase(id);
            if (has_lp) local_places.erase(id);
        }
        scope_bindings.resize(mark);
    }

    int alloc_var(const std::string& name, ValueList initial_leaves);
    int lookup_var_id(const std::string& name) const;
    ValueList make_zero_leaves(const Type& t);
    std::vector<int> sorted_live_var_ids() const;
    std::vector<brass::Value*> pack_var_ids(const std::vector<int>& ids) const;

    brass::Value* clamp_coord(brass::Value* c, brass::Value* extent);
    // An index into an array or a vector of `count` elements, held to them.
    brass::Value* bounded_index(brass::Value* idx, uint32_t count);
    // s[dx, dy, dz]: the cell that far from this one, clamped into the grid.
    ValueList lower_stencil_read(const Expr* stencil, const Type& st, const std::vector<ExprPtr>& offsets);
    brass::Value* compute_linear_index(uint32_t dim, brass::Value* x, brass::Value* y, brass::Value* z);
    // An element of a store: `store` is its leaves, the pointer and, for a
    // kernel's store parameter, its element count, against which the access
    // is bounded (Ops::Bound). The return store the host sizes is the
    // pointer alone.
    ValueList load_element_from_buffer(const Type& elem_type, const ValueList& store, brass::Value* linear_idx);
    void store_element_to_buffer(const Type& elem_type, const ValueList& store, brass::Value* linear_idx,
                                 const ValueList& vals);

    brass::Value* lower_scalar_cast(brass::Value* v, ScalarKind from_sk, ScalarKind to_sk);
    brass::Value* lower_scalar_binary(BinaryOp op, brass::Value* l, brass::Value* r, ScalarKind sk);
    brass::Value* lower_scalar_math_1(const std::string& name, brass::Value* x, ScalarKind sk);
    // An f32 transcendental as the device's own instruction (render math),
    // null for any other name.
    brass::Value* lower_native_math_1(const std::string& name, brass::Value* x);
    brass::Value* lower_scalar_math_2(const std::string& name, brass::Value* a, brass::Value* c, ScalarKind sk);
    brass::Value* lower_scalar_math_3(const std::string& name, brass::Value* x, brass::Value* y, brass::Value* z, ScalarKind sk);

    // Double-float (df32) lowering (lowering_df32.cpp).
    ValueList lower_df32_const(double val);
    ValueList lower_df32_cast_to(const ValueList& src, ScalarKind from_sk);
    brass::Value* lower_df32_cast_from(brass::Value* hi, brass::Value* lo, ScalarKind to_sk);
    ValueList lower_df32_binary(BinaryOp op, const ValueList& lhs, const ValueList& rhs);
    ValueList lower_df32_math(const std::string& name, const std::vector<ValueList>& args);
    ValueList lower_df32_field(const ValueList& recv, const Type& rt, std::string_view fname);
    ValueList lower_df32_cast_expr(const ValueList& sub, ScalarKind from_sk, ScalarKind to_sk);
    std::optional<ValueList> try_lower_df32_call(const Expr* e);

    ValueList lower_expr(const Expr* e);
    // What a statement or expression builds carries its source position (the
    // inlined scope it is in kept); the enclosing one's is restored after, so
    // an operation built after its operands carries its own line.
    struct LocScope {
        brass::Builder& bld;
        brass::DebugLoc saved;
        LocScope(MirBodyLowerer& l, const SourceSpan& sp);
        ~LocScope() { bld.set_current_loc(saved); }
        LocScope(const LocScope&) = delete;
        LocScope& operator=(const LocScope&) = delete;
    };
    void emit_probe(uint32_t probe_idx, const Type& val_type, const ValueList& vals);
    // Runtime checks, trap_non_finite, and conditional probe_if (lowering_checks.cpp).
    uint32_t register_check_label(const std::string& label);
    void emit_check(const std::string& label, brass::Value* cond);
    void emit_probe_if(uint32_t probe_idx, brass::Value* cond, const Type& val_type, const ValueList& vals);
    ValueList lower_check_expr(const Expr* e);
    ValueList lower_probe_if_expr(const Expr* e);
    void emit_trap_non_finite(const std::string& label, const std::vector<ScalarKind>& kinds, const ValueList& vals,
                              const Ops::Bound* bound = nullptr);
    void trap_non_finite_type(const std::string& label, const Type& t, const ValueList& vals,
                              const Ops::Bound* bound = nullptr);
    void trap_non_finite_store(const Type& elem_type, const ValueList& store, const ValueList& vals,
                               const Ops::Bound* bound);
    void trap_non_finite_return(const Type& ret_type, const ValueList& vals);
    void bind_diagnostic_gpu_params(LoweredKernelMir& out, uint32_t& mir_idx);
    void bind_diagnostic_cpu_params(brass::Value* args_pack, int32_t& slot);
    void copy_diagnostic_cpu_ptrs(brass::Value* check_p, brass::Value* check_act, brass::Value* pif_p,
                                  brass::Value* pif_act);
    void lower_stmt(const Stmt* s);
    void lower_stmt_list(const std::vector<StmtPtr>& stmts);
    void lower_stmt_span(std::span<const StmtPtr> stmts);

    // Two arms of a branch: `then_arm` where cond holds, `else_arm` (may be
    // empty) where it does not; the variables they change merged after.
    // A varying cond runs both arms under their lane masks (optionally
    // short-circuiting heavy arms via `vany(arm_mask)` when `guard_heavy_arms`
    // is true) and merges via select/block params; a uniform one branches.
    void lower_branch(brass::Value* cond, const std::function<void()>& then_arm,
                      const std::function<void()>& else_arm, bool guard_heavy_arms = false);
    // A loop: cond_fn at the head (before the break/return flags), body_fn,
    // then step_fn. `counter_var_id` is a for-range's own counter (stepped
    // for every lane, so it stays uniform), else -1. Only the variables
    // `writers` (the body and step) assign are carried round the loop as
    // block params, with the flags; the rest keep their values (and what
    // the lowerer knows of them, like an index's affinity).
    void lower_loop(int broke_var_id, int cont_var_id, int counter_var_id,
                    const std::vector<const Stmt*>& writers,
                    const std::function<brass::Value*()>& cond_fn, const std::function<void()>& body_fn,
                    const std::function<void()>& step_fn);
    struct RefBinding {
        int caller_var_id = -1;
        size_t leaf_offset = 0;
        size_t leaf_count = 0;
        bool is_mut = false;
    };
    bool resolve_var_leaf_slice(const Expr* e, int& out_var_id, size_t& out_offset, size_t& out_count) const;
    ValueList lower_call_expr(const Expr* e);
    ValueList lower_inlined_call(const CheckedFunction& callee, const std::vector<ValueList>& arg_vals,
                                 const std::vector<std::optional<BlockPlace>>& arg_places = {},
                                 const std::vector<std::optional<LocalPlace>>& arg_local_places = {},
                                 const std::vector<std::optional<RefBinding>>& arg_refs = {});
};

} // namespace brokernel::detail
