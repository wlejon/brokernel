// CompiledKernel::prove: brass's MIR value prover over the GPU build, in the
// kernel's own names (parameters, fields, source lines).
#include "compile_internal.h"

#include <brass/mir/function.hpp>
#include <brass/mir/instruction.hpp>
#include <brass/mir/module.hpp>
#include <brass/verify/mir_value_prover.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <map>

namespace brokernel {

namespace {

// The scalar leaves of a value of type `t`, named under `prefix`:
// "v.uv.x", "m[1].y". In the order of TypeRegistry::flatten_scalars.
void leaf_names(const TypeRegistry& types, const Type& t, const std::string& prefix, std::vector<std::string>& out) {
    static const char* kLane[] = {"x", "y", "z", "w"};
    if (t.is_vector()) {
        for (uint32_t i = 0; i < t.dimension; ++i) {
            out.push_back(prefix + (t.dimension <= 4 ? std::string(".") + kLane[i] : "[" + std::to_string(i) + "]"));
        }
        return;
    }
    if (t.is_struct()) {
        if (const StructDef* sd = types.find_struct(t.struct_id)) {
            for (const auto& f : sd->fields) leaf_names(types, f.type, prefix + "." + f.name, out);
            return;
        }
    }
    if (t.is_array()) {
        const Type et = t.element_type();
        for (uint32_t i = 0; i < t.dimension; ++i) leaf_names(types, et, prefix + "[" + std::to_string(i) + "]", out);
        return;
    }
    if (t.is_newtype()) {
        leaf_names(types, types.unwrap_newtype(t), prefix, out);
        return;
    }
    out.push_back(prefix);
}

// The scalar leaves of a value of type `t` laid out in a descriptor block
// (std140 for a uniform, std430 for a buffer), by byte offset from `base`.
void block_leaves(const TypeRegistry& types, const Type& t, const std::string& prefix, uint32_t base, bool std140,
                  std::map<uint32_t, std::string>& out) {
    static const char* kLane[] = {"x", "y", "z", "w"};
    if (t.is_newtype()) return block_leaves(types, types.unwrap_newtype(t), prefix, base, std140, out);
    if (t.is_vector()) {
        for (uint32_t i = 0; i < t.dimension; ++i) {
            out[base + 4 * i] = prefix + (t.dimension <= 4 ? std::string(".") + kLane[i] : "[" + std::to_string(i) + "]");
        }
        return;
    }
    if (t.is_struct()) {
        if (const StructDef* sd = types.find_struct(t.struct_id)) {
            for (const auto& f : sd->fields) {
                const uint32_t off = types.block_field_offset(*sd, f.name, std140);
                if (off != UINT32_MAX) block_leaves(types, f.type, prefix + "." + f.name, base + off, std140, out);
            }
        }
        return;
    }
    if (t.is_array()) {
        const Type et = t.element_type();
        const uint32_t stride = types.block_stride(et, std140);
        for (uint32_t i = 0; i < t.dimension && i < 1024; ++i) {
            block_leaves(types, et, prefix + "[" + std::to_string(i) + "]", base + i * stride, std140, out);
        }
        return;
    }
    out[base] = prefix;
}

// A name's domain: its own, else the nearest enclosing name's ("v.uv.x",
// then "v.uv", then "v").
const KernelProveDomain* find_bound(const KernelProveOptions& opts, std::string name) {
    while (true) {
        auto it = opts.bounds.find(name);
        if (it != opts.bounds.end()) return &it->second;
        const size_t cut = name.find_last_of(".[");
        if (cut == std::string::npos || cut == 0) return nullptr;
        name.resize(cut);
    }
}

brass::verify::MirInputDomain to_mir(const KernelProveDomain& d) { return {d.lo, d.hi}; }

} // namespace

KernelProveReport CompiledKernel::prove(const KernelProveOptions& opts) const {
    const auto t0 = std::chrono::steady_clock::now();
    KernelProveReport rep;
    std::shared_ptr<brass::Module> mir_mod = gpu_mir_module_;
    std::string mir_entry = gpu_mir_entry_;
    if (!mir_mod && rebuild_gpu_mir_ && gpu_cache_) {
        std::lock_guard<std::mutex> lock(gpu_cache_->mu);
        if (!gpu_cache_->gpu_mir_rebuilt) {
            std::shared_ptr<brass::Module> built;
            std::string entry;
            if (rebuild_gpu_mir_(built, entry) && built) {
                gpu_cache_->gpu_mir_rebuilt = std::move(built);
                gpu_cache_->gpu_mir_rebuilt_entry = std::move(entry);
            }
        }
        mir_mod = gpu_cache_->gpu_mir_rebuilt;
        mir_entry = gpu_cache_->gpu_mir_rebuilt_entry;
    }
    const brass::Function* fn = mir_mod ? mir_mod->get_function(mir_entry) : nullptr;
    if (!fn) {
        rep.diagnostic = cpu_only ? "kernel '" + name + "' is @cpu: there is no GPU build to prove"
                       : uses_f64 ? "kernel '" + name + "' uses f64: there is no GPU build to prove"
                       : "kernel '" + name + "' has no GPU build";
        return rep;
    }

    brass::verify::MirValueProverOptions mo;
    mo.default_float = to_mir(opts.default_float);
    mo.default_int = to_mir(opts.default_int);
    mo.loaded_float = to_mir(opts.loaded_float);
    mo.derivative = to_mir(opts.derivative);
    // A declared @workgroup_size is the size the stage runs with.
    if (local_size_declared && stage == Stage::Compute) {
        for (int i = 0; i < 3; ++i) mo.workgroup_size[i] = local_size[i];
    }
    mo.loop_unroll_bound = opts.loop_unroll_bound;
    mo.max_boxes = opts.max_boxes;
    mo.query_timeout_ms = opts.query_timeout_ms;
    mo.total_timeout_ms = opts.total_timeout_ms;

    // Every MIR parameter's name, by (index, lane); a pointer's is the store's.
    std::map<std::pair<uint32_t, uint32_t>, std::string> names;
    std::map<uint32_t, const KernelParamInfo*> pointer_params;
    int32_t return_param = -1;
    const TypeRegistry empty_types;
    const TypeRegistry& reg = types ? *types : empty_types;
    // After the source parameters come the grid's extents, then the pointer
    // a value-returning kernel writes its returns through.
    uint32_t source_end = 0;
    for (const auto& p : params) source_end = std::max(source_end, p.mir_param_index + p.mir_param_count);
    std::vector<KernelParamInfo> infos = params;
    if (grid_dim > 0) {
        KernelParamInfo gd;
        gd.role = ParamRole::GridDim;
        gd.mir_param_index = source_end;
        gd.mir_param_count = grid_dim;
        infos.push_back(gd);
    }
    if (!return_type.is_void()) {
        for (uint32_t i = source_end + grid_dim; i < fn->param_count(); ++i) {
            if (fn->param_type(i) == brass::Type::ptr()) {
                KernelParamInfo rs;
                rs.role = ParamRole::ReturnStore;
                rs.mir_param_index = i;
                infos.push_back(rs);
                break;
            }
        }
    }
    for (const auto& p : infos) {
        const uint32_t base = p.mir_param_index;
        if (base >= fn->param_count()) continue;
        switch (p.role) {
            case ParamRole::Store:
            case ParamRole::Stencil: {
                names[{base, 0}] = p.name;
                pointer_params[base] = &p;
                if (const KernelProveDomain* d = find_bound(opts, p.name)) mo.params[base].loads = to_mir(*d);
                if (p.mir_param_count >= 2) names[{base + 1, 0}] = p.name + ".length";
                break;
            }
            case ParamRole::ReturnStore:
                names[{base, 0}] = "return";
                return_param = static_cast<int32_t>(base);
                break;
            case ParamRole::GridDim: {
                static const char* kAxis[] = {"grid.width", "grid.height", "grid.depth"};
                for (uint32_t i = 0; i < p.mir_param_count && i < 3; ++i) {
                    names[{base + i, 0}] = kAxis[i];
                    const KernelProveDomain* d = find_bound(opts, kAxis[i]);
                    mo.params[base + i].lanes = {to_mir(d ? *d : opts.grid_extent)};
                }
                break;
            }
            case ParamRole::Grid:
                break;
            default: {
                std::vector<std::string> leaves;
                leaf_names(reg, p.type, p.name, leaves);
                if (leaves.empty()) leaves.push_back(p.name);
                auto domain_of = [&](const std::string& leaf, bool is_float) -> brass::verify::MirInputDomain {
                    if (const KernelProveDomain* d = find_bound(opts, leaf)) return to_mir(*d);
                    return to_mir(is_float ? opts.default_float : opts.default_int);
                };
                if (p.mir_param_count == 1 && fn->param_type(base).is_vector()) {
                    const brass::Type mt = fn->param_type(base);
                    for (uint32_t l = 0; l < mt.vector_lanes() && l < leaves.size(); ++l) {
                        names[{base, l}] = leaves[l];
                        mo.params[base].lanes.push_back(domain_of(leaves[l], mt.element_type().is_float()));
                    }
                } else {
                    for (uint32_t i = 0; i < p.mir_param_count && base + i < fn->param_count(); ++i) {
                        const std::string leaf = i < leaves.size() ? leaves[i] : p.name + "#" + std::to_string(i);
                        names[{base + i, 0}] = leaf;
                        mo.params[base + i].lanes = {domain_of(leaf, fn->param_type(base + i).is_float())};
                    }
                }
                break;
            }
        }
    }

    // Bind runtime @knob MIR parameters (either from opts.bounds or pinned to their live values).
    if (!runtime_knobs.empty() && runtime_knob_mir_index != UINT32_MAX) {
        const uint8_t* raw = static_cast<const uint8_t*>(runtime_knob_data());
        uint32_t k_idx = runtime_knob_mir_index;
        for (const auto& rk : runtime_knobs) {
            std::vector<std::string> leaves;
            leaf_names(reg, rk.type, rk.name, leaves);
            if (leaves.empty()) leaves.push_back(rk.name);
            auto kinds = reg.flatten_scalars(rk.type);
            uint32_t off = rk.byte_offset;
            for (size_t li = 0; li < kinds.size() && k_idx < fn->param_count(); ++li, ++k_idx) {
                const std::string leaf = li < leaves.size() ? leaves[li] : rk.name;
                names[{k_idx, 0}] = leaf;
                const KernelProveDomain* d = find_bound(opts, leaf);
                if (!d && rk.key != rk.name) d = find_bound(opts, rk.key);
                if (d) {
                    mo.params[k_idx].lanes = {to_mir(*d)};
                } else if (raw && off + 4 <= runtime_knob_bytes) {
                    double v = 0.0;
                    if (kinds[li] == ScalarKind::F32) {
                        float fv = 0.0f;
                        std::memcpy(&fv, raw + off, 4);
                        v = static_cast<double>(fv);
                    } else if (kinds[li] == ScalarKind::F64 && off + 8 <= runtime_knob_bytes) {
                        std::memcpy(&v, raw + off, 8);
                    } else if (kinds[li] == ScalarKind::I32) {
                        int32_t iv = 0;
                        std::memcpy(&iv, raw + off, 4);
                        v = static_cast<double>(iv);
                    } else if (kinds[li] == ScalarKind::U32) {
                        uint32_t uv = 0;
                        std::memcpy(&uv, raw + off, 4);
                        v = static_cast<double>(uv);
                    } else if (kinds[li] == ScalarKind::Bool) {
                        uint32_t bv = 0;
                        std::memcpy(&bv, raw + off, 4);
                        v = bv ? 1.0 : 0.0;
                    }
                    mo.params[k_idx].lanes = {{v, v}};
                } else {
                    const double dv = rk.type.is_float() ? rk.default_value.float_val : static_cast<double>(rk.default_value.int_val);
                    mo.params[k_idx].lanes = {{dv, dv}};
                }
                off += (kinds[li] == ScalarKind::F64 || kinds[li] == ScalarKind::I64 || kinds[li] == ScalarKind::U64) ? 8u : 4u;
            }
        }
    }

    // Values read through descriptors, named by the field they read:
    // "params.city.w", "segs[3].z", "segs[i].z" (an index not known).
    struct BlockNames {
        const KernelParamInfo* info = nullptr;
        bool uniform = false;
        uint32_t stride = 0;
        std::map<uint32_t, std::string> leaves;   // offset within the block / element
    };
    std::map<std::pair<uint32_t, uint32_t>, BlockNames> blocks;
    for (const auto& b : block_bindings) {
        BlockNames bn;
        bn.info = &b;
        bn.uniform = b.type.is_uniform();
        const Type et = b.type.element_type();
        bn.stride = bn.uniform ? 0 : std::max(4u, b.element_bytes);
        block_leaves(reg, et, "", 0, bn.uniform, bn.leaves);
        blocks[{b.descriptor_set, b.descriptor_binding}] = std::move(bn);
    }
    auto strip_indices = [](const std::string& s) {
        std::string o;
        int depth = 0;
        for (char c : s) {
            if (c == '[') ++depth;
            else if (c == ']') --depth;
            else if (depth == 0) o += c;
        }
        return o;
    };
    mo.describe_input = [&](brass::verify::MirInputRef& ref, brass::verify::MirInputDomain& dom) {
        if (ref.set < 0 || ref.binding < 0) {
            // A fragment input ("dpdx %12", "frag_coord.x"): bound by its kind.
            std::string kind = ref.label.substr(0, ref.label.find(' '));
            if (const KernelProveDomain* d = find_bound(opts, kind)) dom = to_mir(*d);
            return;
        }
        static const char* kLane[] = {"x", "y", "z", "w"};
        std::string name;
        auto it = blocks.find({static_cast<uint32_t>(ref.set), static_cast<uint32_t>(ref.binding)});
        if (it == blocks.end()) {
            name = "binding(" + std::to_string(ref.set) + "," + std::to_string(ref.binding) + ")";
            if (ref.length) name += ".length";
            else if (ref.lane < 4) name += std::string(".") + kLane[ref.lane];
        } else {
            const BlockNames& bn = it->second;
            name = bn.info->name;
            if (ref.length) {
                name += ".length";
            } else if (bn.uniform) {
                auto lf = ref.offset >= 0 ? bn.leaves.find(static_cast<uint32_t>(ref.offset)) : bn.leaves.end();
                name += lf != bn.leaves.end() ? lf->second : "+" + std::to_string(ref.offset);
            } else if (ref.offset >= 0) {
                const uint32_t idx = static_cast<uint32_t>(ref.offset) / bn.stride;
                const uint32_t within = static_cast<uint32_t>(ref.offset) % bn.stride;
                auto lf = bn.leaves.find(within);
                name += "[" + std::to_string(idx) + "]" + (lf != bn.leaves.end() ? lf->second : std::string{});
            } else {
                // A vector load reads one element; a scalar one, some leaf.
                auto lf = bn.leaves.find(4 * ref.lane);
                name += "[i]" + (bn.leaves.size() > 1 && lf != bn.leaves.end() ? lf->second : std::string{});
            }
        }
        ref.label = name;
        const KernelProveDomain* d = find_bound(opts, name);
        if (!d) d = find_bound(opts, strip_indices(name));
        if (d) dom = to_mir(*d);
    };

    const brass::verify::MirValueProofResult r = brass::verify::prove_mir_values(*fn, mo);
    rep.supported = r.supported;
    rep.diagnostic = r.diagnostic;
    rep.loops_truncated = r.loops_truncated;
    rep.sites = r.sites.size();
    rep.proven = r.proven;
    rep.counterexamples = r.counterexamples;
    rep.unknown = r.unknown;
    rep.unmodelled_calls = r.unmodelled_calls;

    const brass::DebugContext& dbg = mir_mod->debug_context();
    auto file_of = [&](uint32_t id) -> std::string {
        return dbg.get_file(id); // 1-based; 0 (no file) is ""
    };
    auto input_name = [&](const brass::verify::MirInputRef& ref) -> std::string {
        using K = brass::verify::MirInputRef::Kind;
        if (ref.kind == K::Param) {
            auto it = names.find({ref.param, ref.lane});
            if (it != names.end()) return it->second;
        } else if (ref.kind == K::Load) {
            auto it = names.find({ref.param, 0});
            if (it != names.end() && pointer_params.count(ref.param)) return it->second + "[" + ref.label + "]";
        }
        return ref.label;
    };

    for (const auto& s : r.sites) {
        if (s.status == brass::verify::MirProofStatus::Proven) continue;
        KernelProveSite site;
        site.kind = brass::verify::mir_hazard_kind_name(s.kind);
        site.status = brass::verify::mir_proof_status_name(s.status);
        site.op = s.op;
        if (s.lane) site.op += " [lane " + std::to_string(s.lane) + "]";
        site.file = file_of(s.loc.file_id);
        site.line = s.loc.line;
        site.column = s.loc.column;
        for (uint32_t id = s.loc.inlined_at_id, guard = 0; id != 0 && guard < 32; ++guard) {
            const brass::InlinedScope* sc = dbg.get_inlined_scope(id);
            if (!sc) break;
            std::string where = file_of(sc->callsite_loc.file_id);
            const size_t slash = where.find_last_of("/\\");
            if (slash != std::string::npos) where = where.substr(slash + 1);
            site.inlined.push_back(sc->callee_name + " (called at " + where + ":" + std::to_string(sc->callsite_loc.line) + ")");
            id = sc->parent_inlined_at_id;
        }
        for (const auto& in : s.counterexample) site.counterexample.push_back({input_name(in.ref), in.value});
        site.operands = s.operands;
        site.result = s.result;
        site.detail = s.detail;
        rep.findings.push_back(std::move(site));
    }
    std::stable_sort(rep.findings.begin(), rep.findings.end(), [](const KernelProveSite& a, const KernelProveSite& b) {
        if (a.status != b.status) return a.status == "counterexample";
        return a.line < b.line;
    });

    // Outputs, by what they write: the return value's leaves, or the store.
    std::vector<std::string> ret_leaves;
    if (!return_type.is_void()) leaf_names(reg, return_type, "return", ret_leaves);
    std::map<std::string, size_t> by_name;
    for (const auto& o : r.outputs) {
        std::string oname;
        if (o.param == return_param || o.param < 0) {
            const uint32_t leaf_bytes = return_flat_leaves ? std::max(1u, return_byte_size / return_flat_leaves) : 4u;
            const int64_t within = return_byte_size ? (o.offset % static_cast<int64_t>(return_byte_size)) : 0;
            const size_t leaf = static_cast<size_t>(within / leaf_bytes) + o.lane;
            oname = leaf < ret_leaves.size() ? ret_leaves[leaf] : "return";
        } else {
            auto it = names.find({static_cast<uint32_t>(o.param), 0});
            oname = it != names.end() ? it->second : "%" + std::to_string(o.param);
        }
        auto it = by_name.find(oname);
        if (it == by_name.end()) {
            KernelProveRange kr;
            kr.name = oname;
            kr.file = file_of(o.loc.file_id);
            kr.line = o.loc.line;
            kr.lo = o.lo;
            kr.hi = o.hi;
            kr.may_be_nan = o.may_be_nan;
            by_name[oname] = rep.outputs.size();
            rep.outputs.push_back(std::move(kr));
        } else {
            KernelProveRange& kr = rep.outputs[it->second];
            kr.lo = std::min(kr.lo, o.lo);
            kr.hi = std::max(kr.hi, o.hi);
            kr.may_be_nan = kr.may_be_nan || o.may_be_nan;
        }
    }

    rep.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return rep;
}

} // namespace brokernel
