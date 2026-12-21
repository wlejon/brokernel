// A compile's result as bytes and back, for the compile cache: every field
// a compile produces, in a fixed order (compile_cache_internal.h).
#include "compile_cache_internal.h"

#include <brass/target/spirv_target.hpp>
#include <algorithm>

namespace brokernel::detail {

namespace {

constexpr int kMaxTypeDepth = 64;

void put(ByteWriter& w, const Type& t) {
    w.u8(static_cast<uint8_t>(t.kind));
    w.u8(static_cast<uint8_t>(t.scalar));
    w.u32(t.dimension);
    w.i32(t.stencil_radius);
    w.u8(static_cast<uint8_t>(t.access));
    w.u32(t.struct_id);
    w.str(t.struct_name);
    w.u32(t.newtype_id);
    w.str(t.newtype_name);
    w.u32(t.enum_id);
    w.str(t.enum_name);
    w.u8(static_cast<uint8_t>(t.elem_kind));
    w.u32(t.elem_lanes);
    w.u8(t.image_flags);
    w.boolean(t.nested_elem != nullptr);
    if (t.nested_elem) put(w, *t.nested_elem);
}

Type get_type(ByteReader& r, int depth = 0) {
    Type t;
    t.kind = static_cast<TypeKind>(r.u8());
    t.scalar = static_cast<ScalarKind>(r.u8());
    t.dimension = r.u32();
    t.stencil_radius = r.i32();
    t.access = static_cast<AccessMode>(r.u8());
    t.struct_id = r.u32();
    t.struct_name = r.str();
    t.newtype_id = r.u32();
    t.newtype_name = r.str();
    t.enum_id = r.u32();
    t.enum_name = r.str();
    t.elem_kind = static_cast<TypeKind>(r.u8());
    t.elem_lanes = r.u32();
    t.image_flags = r.u8();
    if (r.boolean()) {
        if (depth >= kMaxTypeDepth) {
            r.fail();
            return t;
        }
        t.nested_elem = std::make_shared<const Type>(get_type(r, depth + 1));
    }
    return t;
}

void put(ByteWriter& w, const ConstValue& c) {
    put(w, c.type);
    w.i64(c.int_val);
    w.f64(c.float_val);
    w.boolean(c.bool_val);
    w.u64(c.elements.size());
    for (const auto& e : c.elements) put(w, e);
}

ConstValue get_const(ByteReader& r, int depth = 0) {
    ConstValue c;
    c.type = get_type(r);
    c.int_val = r.i64();
    c.float_val = r.f64();
    c.bool_val = r.boolean();
    const size_t n = r.count(8);
    if (n && depth >= kMaxTypeDepth) {
        r.fail();
        return c;
    }
    for (size_t i = 0; i < n && r.ok(); ++i) c.elements.push_back(get_const(r, depth + 1));
    return c;
}

void put(ByteWriter& w, const SourcePos& p) {
    w.u32(p.line);
    w.u32(p.column);
    w.u32(p.offset);
}

SourcePos get_pos(ByteReader& r) {
    SourcePos p;
    p.line = r.u32();
    p.column = r.u32();
    p.offset = r.u32();
    return p;
}

void put(ByteWriter& w, const ProbeInfo& p) {
    w.str(p.name);
    put(w, p.type);
    w.u32(p.index);
    w.boolean(p.is_conditional);
}

ProbeInfo get_probe(ByteReader& r) {
    ProbeInfo p;
    p.name = r.str();
    p.type = get_type(r);
    p.index = r.u32();
    p.is_conditional = r.boolean();
    return p;
}

void put(ByteWriter& w, const KernelParamInfo& p) {
    w.str(p.name);
    put(w, p.type);
    w.u8(static_cast<uint8_t>(p.role));
    w.u8(static_cast<uint8_t>(p.access));
    w.u32(p.dimension);
    w.i32(p.declared_radius);
    w.i32(p.inferred_radius);
    for (int32_t h : p.halo) w.i32(h);
    w.u64(p.stencil_offsets.size());
    for (const auto& o : p.stencil_offsets) {
        w.i32(o.dx);
        w.i32(o.dy);
        w.i32(o.dz);
    }
    w.u32(p.mir_param_index);
    w.u32(p.mir_param_count);
    w.u32(p.element_bytes);
    w.u32(p.grid_cover_dim);
    w.boolean(p.atomic_only_writes);
    w.u32(p.push_constant_offset);
    w.u32(p.push_constant_size);
    w.u32(p.descriptor_set);
    w.u32(p.descriptor_binding);
    w.u32(p.image_format);
}

KernelParamInfo get_param(ByteReader& r) {
    KernelParamInfo p;
    p.name = r.str();
    p.type = get_type(r);
    p.role = static_cast<ParamRole>(r.u8());
    p.access = static_cast<AccessMode>(r.u8());
    p.dimension = r.u32();
    p.declared_radius = r.i32();
    p.inferred_radius = r.i32();
    for (int32_t& h : p.halo) h = r.i32();
    const size_t n = r.count(12);
    p.stencil_offsets.resize(n);
    for (auto& o : p.stencil_offsets) {
        o.dx = r.i32();
        o.dy = r.i32();
        o.dz = r.i32();
    }
    p.mir_param_index = r.u32();
    p.mir_param_count = r.u32();
    p.element_bytes = r.u32();
    p.grid_cover_dim = r.u32();
    p.atomic_only_writes = r.boolean();
    p.push_constant_offset = r.u32();
    p.push_constant_size = r.u32();
    p.descriptor_set = r.u32();
    p.descriptor_binding = r.u32();
    p.image_format = r.u32();
    return p;
}

template <typename T, typename Put>
void put_list(ByteWriter& w, const std::vector<T>& v, Put each) {
    w.u64(v.size());
    for (const auto& x : v) each(x);
}

template <typename T, typename Get>
void get_list(ByteReader& r, std::vector<T>& v, Get each) {
    const size_t n = r.count();
    v.clear();
    v.reserve(n);
    for (size_t i = 0; i < n && r.ok(); ++i) v.push_back(each());
}

void put_strings(ByteWriter& w, const std::vector<std::string>& v) {
    put_list(w, v, [&](const std::string& s) { w.str(s); });
}

void get_strings(ByteReader& r, std::vector<std::string>& v) {
    get_list(r, v, [&] { return r.str(); });
}

void put(ByteWriter& w, const brass::target::SpirvKernel& s) {
    const std::vector<uint8_t> encoded = brass::target::serialize_spirv_kernel(s);
    w.u64(encoded.size());
    if (!encoded.empty()) w.raw(encoded.data(), encoded.size());
}

void get_spirv(ByteReader& r, brass::target::SpirvKernel& s) {
    const size_t n = r.count(1);
    std::vector<uint8_t> raw(n);
    if (n > 0) r.raw(raw.data(), n);
    if (!r.ok() || !brass::target::deserialize_spirv_kernel(raw, s)) {
        r.fail();
    }
}

void put(ByteWriter& w, const CompiledKernel& k) {
    w.str(k.name);
    w.boolean(k.is_entry_kernel);
    w.boolean(k.is_pub);
    w.u8(static_cast<uint8_t>(k.stage));
    w.u32(k.grid_dim);
    for (uint32_t l : k.local_size) w.u32(l);
    put_list(w, k.params, [&](const KernelParamInfo& p) { put(w, p); });
    put_list(w, k.all_mir_params, [&](const KernelParamInfo& p) { put(w, p); });
    put_list(w, k.block_bindings, [&](const KernelParamInfo& p) { put(w, p); });
    put_list(w, k.probes, [&](const ProbeInfo& p) { put(w, p); });
    put_list(w, k.function_costs, [&](const CompiledKernel::FunctionCost& c) {
        w.str(c.name);
        w.u32(c.self);
        w.u32(c.total);
    });
    put_strings(w, k.profile_functions);
    w.u64(k.code_hash);
    w.boolean(k.probes_compiled);
    put_strings(w, k.check_labels);
    w.boolean(k.checks_compiled);
    w.boolean(k.trap_non_finite_compiled);
    put(w, k.return_type);
    w.u32(k.return_flat_leaves);
    w.u32(k.return_byte_size);
    put_list(w, k.return_leaf_kinds, [&](ScalarKind s) { w.u8(static_cast<uint8_t>(s)); });
    w.boolean(k.uses_f64);
    w.boolean(k.cpu_only);
    w.boolean(k.uses_grid_coords);
    w.boolean(k.uses_barriers_or_shared);
    w.i32(k.max_stencil_radius);
    for (int32_t h : k.stencil_halo) w.i32(h);
    put(w, k.spirv);
    w.str(k.spirv_disassembly);
    w.str(k.ptx);
    w.str(k.msl);
    w.str(k.msl_entry);
    w.u32(k.msl_num_buffers);
    w.u32(k.msl_scalar_params_bytes);
    put_list(w, k.msl_scalar_param_offsets, [&](uint32_t off) { w.u32(off); });
    w.boolean(k.gpu_portability_ok);
    put_strings(w, k.gpu_portability_violations);
    w.boolean(k.spirv_equivalent);
    w.u32(k.runtime_knob_bytes);
    w.u32(k.runtime_knob_mir_index);
    put_list(w, k.runtime_knobs, [&](const RuntimeKnobInfo& rk) {
        w.str(rk.name);
        w.str(rk.module);
        w.str(rk.key);
        put(w, rk.type);
        w.u32(rk.byte_offset);
        w.u32(rk.byte_size);
        put(w, rk.default_value);
    });
    w.u32(k.telemetry_slots);
    w.boolean(k.uses_telemetry);
    w.boolean(k.precomputed_sandbox_.has_value());
    if (k.precomputed_sandbox_.has_value()) {
        const KernelSandboxReport& sb = *k.precomputed_sandbox_;
        w.boolean(sb.passed);
        w.boolean(sb.portability_ok);
        w.boolean(sb.spirv_parsed);
        w.boolean(sb.memory_safe);
        w.boolean(sb.barrier_uniform);
        w.boolean(sb.global_bounds_proven);
        w.u8(static_cast<uint8_t>(sb.proof_tier));
        w.u8(static_cast<uint8_t>(sb.hardening_tier));
        w.u64(sb.shared_accesses_proven);
        w.u64(sb.global_accesses_proven);
        w.u64(sb.barriers_proven);
        w.u64(sb.collectives_proven);
        w.u64(sb.clamped_global_loads);
        w.u64(sb.clamped_global_stores);
        w.u64(sb.clamped_shared_loads);
        w.u64(sb.clamped_shared_stores);
        w.u64(sb.skipped_proven_accesses);
        w.u64(sb.loops_fuel_instrumented);
        put_strings(w, sb.violations);
        w.str(sb.diagnostic);
        w.boolean(sb.proof_receipt.has_value());
        if (sb.proof_receipt.has_value()) {
            const std::vector<uint8_t> rbytes = brass::verify::serialize_gpu_proof_receipt(*sb.proof_receipt);
            w.u32(static_cast<uint32_t>(rbytes.size()));
            if (!rbytes.empty()) w.raw(rbytes.data(), rbytes.size());
        }
    }
    w.boolean(k.has_cpu_build());
}

void get_kernel(ByteReader& r, CompiledKernel& k, uint8_t& had_cpu) {
    k.name = r.str();
    k.is_entry_kernel = r.boolean();
    k.is_pub = r.boolean();
    k.stage = static_cast<Stage>(r.u8());
    k.grid_dim = r.u32();
    for (uint32_t& l : k.local_size) l = r.u32();
    get_list(r, k.params, [&] { return get_param(r); });
    get_list(r, k.all_mir_params, [&] { return get_param(r); });
    get_list(r, k.block_bindings, [&] { return get_param(r); });
    get_list(r, k.probes, [&] { return get_probe(r); });
    get_list(r, k.function_costs, [&] {
        CompiledKernel::FunctionCost c;
        c.name = r.str();
        c.self = r.u32();
        c.total = r.u32();
        return c;
    });
    get_strings(r, k.profile_functions);
    k.code_hash = r.u64();
    k.probes_compiled = r.boolean();
    get_strings(r, k.check_labels);
    k.checks_compiled = r.boolean();
    k.trap_non_finite_compiled = r.boolean();
    k.return_type = get_type(r);
    k.return_flat_leaves = r.u32();
    k.return_byte_size = r.u32();
    get_list(r, k.return_leaf_kinds, [&] { return static_cast<ScalarKind>(r.u8()); });
    k.uses_f64 = r.boolean();
    k.cpu_only = r.boolean();
    k.uses_grid_coords = r.boolean();
    k.uses_barriers_or_shared = r.boolean();
    k.max_stencil_radius = r.i32();
    for (int32_t& h : k.stencil_halo) h = r.i32();
    get_spirv(r, k.spirv);
    k.spirv_disassembly = r.str();
    k.ptx = r.str();
    k.msl = r.str();
    k.msl_entry = r.str();
    k.msl_num_buffers = r.u32();
    k.msl_scalar_params_bytes = r.u32();
    get_list(r, k.msl_scalar_param_offsets, [&] { return r.u32(); });
    k.gpu_portability_ok = r.boolean();
    get_strings(r, k.gpu_portability_violations);
    k.spirv_equivalent = r.boolean();
    k.runtime_knob_bytes = r.u32();
    k.runtime_knob_mir_index = r.u32();
    get_list(r, k.runtime_knobs, [&] {
        RuntimeKnobInfo rk;
        rk.name = r.str();
        rk.module = r.str();
        rk.key = r.str();
        rk.type = get_type(r);
        rk.byte_offset = r.u32();
        rk.byte_size = r.u32();
        rk.default_value = get_const(r);
        return rk;
    });
    k.init_runtime_knobs();
    k.telemetry_slots = r.u32();
    k.uses_telemetry = r.boolean();
    k.init_telemetry();
    if (r.boolean()) {
        KernelSandboxReport sb;
        sb.passed = r.boolean();
        sb.portability_ok = r.boolean();
        sb.spirv_parsed = r.boolean();
        sb.memory_safe = r.boolean();
        sb.barrier_uniform = r.boolean();
        sb.global_bounds_proven = r.boolean();
        sb.proof_tier = static_cast<brass::SandboxProofTier>(r.u8());
        sb.hardening_tier = static_cast<brass::HardeningTier>(r.u8());
        sb.shared_accesses_proven = static_cast<size_t>(r.u64());
        sb.global_accesses_proven = static_cast<size_t>(r.u64());
        sb.barriers_proven = static_cast<size_t>(r.u64());
        sb.collectives_proven = static_cast<size_t>(r.u64());
        sb.clamped_global_loads = static_cast<size_t>(r.u64());
        sb.clamped_global_stores = static_cast<size_t>(r.u64());
        sb.clamped_shared_loads = static_cast<size_t>(r.u64());
        sb.clamped_shared_stores = static_cast<size_t>(r.u64());
        sb.skipped_proven_accesses = static_cast<size_t>(r.u64());
        sb.loops_fuel_instrumented = static_cast<size_t>(r.u64());
        get_strings(r, sb.violations);
        sb.diagnostic = r.str();
        if (r.boolean()) {
            const uint32_t nbytes = r.u32();
            if (nbytes > 1024) {
                r.fail();
            } else if (nbytes > 0) {
                std::vector<uint8_t> rbytes(nbytes);
                r.raw(rbytes.data(), nbytes);
                brass::verify::GpuProofReceipt rec;
                if (brass::verify::deserialize_gpu_proof_receipt(rbytes, rec)) {
                    sb.proof_receipt = rec;
                } else {
                    r.fail();
                }
            }
        }
        k.precomputed_sandbox_ = std::move(sb);
    }
    had_cpu = r.boolean() ? 1 : 0;
}

void put(ByteWriter& w, const StructDef& s) {
    w.u32(s.id);
    w.str(s.name);
    put_list(w, s.fields, [&](const StructField& f) {
        w.str(f.name);
        put(w, f.type);
        w.u32(f.byte_offset);
        w.u32(f.flat_leaf_offset);
        w.u32(f.flat_leaf_count);
    });
    w.u32(s.byte_size);
    w.u32(s.flat_leaf_count);
}

// The registry the compile had: its structs registered again in their order
// (which lays them out as it did), checked against what was stored.
bool get_types(ByteReader& r, TypeRegistry& types) {
    const size_t n = r.count();
    for (size_t i = 0; i < n && r.ok(); ++i) {
        StructDef s;
        s.id = r.u32();
        s.name = r.str();
        get_list(r, s.fields, [&] {
            StructField f;
            f.name = r.str();
            f.type = get_type(r);
            f.byte_offset = r.u32();
            f.flat_leaf_offset = r.u32();
            f.flat_leaf_count = r.u32();
            return f;
        });
        s.byte_size = r.u32();
        s.flat_leaf_count = r.u32();
        if (!r.ok()) return false;
        const uint32_t id = types.register_struct(s);
        const StructDef* got = types.find_struct(id);
        if (id != s.id || !got || got->byte_size != s.byte_size || got->flat_leaf_count != s.flat_leaf_count ||
            got->fields.size() != s.fields.size()) {
            return false;
        }
        for (size_t f = 0; f < s.fields.size(); ++f) {
            const StructField& a = got->fields[f];
            const StructField& b = s.fields[f];
            if (a.byte_offset != b.byte_offset || a.flat_leaf_offset != b.flat_leaf_offset ||
                a.flat_leaf_count != b.flat_leaf_count) {
                return false;
            }
        }
    }
    const size_t nnt = r.count();
    for (size_t i = 0; i < nnt && r.ok(); ++i) {
        NewtypeDef nt;
        nt.id = r.u32();
        nt.name = r.str();
        nt.underlying = get_type(r);
        if (!r.ok()) return false;
        const uint32_t id = types.register_newtype(nt);
        if (id != nt.id) return false;
    }
    const size_t nen = r.count();
    for (size_t i = 0; i < nen && r.ok(); ++i) {
        EnumDef ed;
        ed.id = r.u32();
        ed.name = r.str();
        ed.underlying = static_cast<ScalarKind>(r.u8());
        if (!r.ok()) return false;
        const uint32_t id = types.register_enum(ed);
        if (id != ed.id) return false;
    }
    return r.ok();
}

} // namespace

void encode_options(const CompileOptions& o, ByteWriter& w) {
    w.str(o.entry_name);
    if (!o.entry_names.empty()) {
        w.u64(o.entry_names.size());
        for (const std::string& en : o.entry_names) w.str(en);
    } else {
        w.u64(0);
    }
    w.boolean(o.compile_all_functions);
    w.u8(static_cast<uint8_t>(o.default_stage));
    for (uint32_t l : o.local_size) w.u32(l);
    w.boolean(o.local_size_spec_constants);
    w.u32(o.spirv_version);
    w.boolean(o.spirv_loads_through_variable);
    w.boolean(o.emit_spirv);
    w.boolean(o.emit_spirv_disassembly);
    w.boolean(o.emit_ptx);
    w.boolean(o.emit_msl);
    w.boolean(o.compile_cpu);
    w.boolean(o.optimize_gpu_mir);
    w.boolean(o.verify_spirv_equivalence);
    w.i32(o.opt_level);
    w.boolean(o.enable_probes);
    w.boolean(o.enable_fragment_probes);
    w.boolean(o.profile);
    w.boolean(o.enable_checks);
    w.boolean(o.trap_non_finite);
    w.boolean(o.runtime_knobs);
    w.boolean(o.harden_sandbox);
    w.boolean(o.unchecked_indices);
    w.u32(o.sandbox_max_loop_iterations);
    w.u32(o.telemetry_slots);
    std::vector<const std::pair<const std::string, ConstValue>*> knobs;
    for (const auto& kv : o.knob_overrides) knobs.push_back(&kv);
    std::sort(knobs.begin(), knobs.end(), [](const auto* a, const auto* b) { return a->first < b->first; });
    w.u64(knobs.size());
    for (const auto* kv : knobs) {
        w.str(kv->first);
        put(w, kv->second);
    }
}

void encode_modules(const std::vector<ModuleRecord>& mods, ByteWriter& w) {
    put_list(w, mods, [&](const ModuleRecord& m) {
        w.str(m.name);
        w.str(m.importing_dir);
        w.str(m.key);
        w.str(m.path);
        w.u64(m.source.lo);
        w.u64(m.source.hi);
    });
}

bool decode_modules(ByteReader& r, std::vector<ModuleRecord>& mods) {
    get_list(r, mods, [&] {
        ModuleRecord m;
        m.name = r.str();
        m.importing_dir = r.str();
        m.key = r.str();
        m.path = r.str();
        m.source.lo = r.u64();
        m.source.hi = r.u64();
        return m;
    });
    return r.ok();
}

void encode_result(const CompileResult& res, ByteWriter& w) {
    w.str(res.module_name);
    put_list(w, res.diagnostics.items(), [&](const Diagnostic& d) {
        w.u8(static_cast<uint8_t>(d.severity));
        w.str(d.span.file);
        put(w, d.span.start);
        put(w, d.span.end);
        w.str(d.message);
        w.str(d.line_text);
    });
    put_list(w, res.types.structs(), [&](const StructDef& s) { put(w, s); });
    put_list(w, res.types.newtypes(), [&](const NewtypeDef& nt) {
        w.u32(nt.id);
        w.str(nt.name);
        put(w, nt.underlying);
    });
    put_list(w, res.types.enums(), [&](const EnumDef& ed) {
        w.u32(ed.id);
        w.str(ed.name);
        w.u8(static_cast<uint8_t>(ed.underlying));
    });
    put_list(w, res.resources, [&](const ResourceInfo& ri) {
        w.str(ri.name);
        w.str(ri.module);
        w.u32(ri.set);
        w.u32(ri.binding);
        put(w, ri.type);
        w.u32(ri.image_format);
    });
    put_list(w, res.constants, [&](const ConstInfo& c) {
        w.str(c.name);
        w.str(c.module);
        put(w, c.type);
        put(w, c.value);
        w.boolean(c.is_knob);
    });
    put_list(w, res.enums, [&](const EnumInfo& ei) {
        w.str(ei.name);
        w.str(ei.module);
        w.u8(static_cast<uint8_t>(ei.underlying));
        put_list(w, ei.variants, [&](const std::pair<std::string, int64_t>& v) {
            w.str(v.first);
            w.i64(v.second);
        });
    });
    put_list(w, res.probes, [&](const ProbeInfo& p) { put(w, p); });
    put_strings(w, res.exported_functions);
    put_list(w, res.kernels, [&](const CompiledKernel& k) { put(w, k); });
}

bool decode_result(ByteReader& r, CompileResult& res, std::vector<uint8_t>& had_cpu) {
    res.module_name = r.str();
    const size_t ndiag = r.count();
    for (size_t i = 0; i < ndiag && r.ok(); ++i) {
        const auto sev = static_cast<Severity>(r.u8());
        SourceSpan span;
        span.file = r.str();
        span.start = get_pos(r);
        span.end = get_pos(r);
        std::string msg = r.str();
        std::string line = r.str();
        res.diagnostics.add(sev, std::move(span), std::move(msg), std::move(line));
    }
    if (!get_types(r, res.types)) return false;
    get_list(r, res.resources, [&] {
        ResourceInfo ri;
        ri.name = r.str();
        ri.module = r.str();
        ri.set = r.u32();
        ri.binding = r.u32();
        ri.type = get_type(r);
        ri.image_format = r.u32();
        return ri;
    });
    get_list(r, res.constants, [&] {
        ConstInfo c;
        c.name = r.str();
        c.module = r.str();
        c.type = get_type(r);
        c.value = get_const(r);
        c.is_knob = r.boolean();
        return c;
    });
    get_list(r, res.enums, [&] {
        EnumInfo ei;
        ei.name = r.str();
        ei.module = r.str();
        ei.underlying = static_cast<ScalarKind>(r.u8());
        get_list(r, ei.variants, [&] {
            std::string vn = r.str();
            int64_t vv = r.i64();
            return std::make_pair(std::move(vn), vv);
        });
        return ei;
    });
    get_list(r, res.probes, [&] { return get_probe(r); });
    get_strings(r, res.exported_functions);
    const size_t nk = r.count();
    res.kernels.clear();
    res.kernels.reserve(nk);
    had_cpu.assign(nk, 0);
    for (size_t i = 0; i < nk && r.ok(); ++i) {
        res.kernels.emplace_back();
        get_kernel(r, res.kernels.back(), had_cpu[i]);
    }
    if (r.ok()) {
        auto types_ref = std::make_shared<const TypeRegistry>(res.types);
        for (auto& k : res.kernels) k.types = types_ref;
    }
    return r.ok() && r.at_end() && !res.diagnostics.has_errors();
}

} // namespace brokernel::detail
