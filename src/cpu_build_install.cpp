// The pieces of a kernel's CPU build made on first use, one path for a
// compile and a compile-cache hit (compile_internal.h).
#include "compile_internal.h"
#include "brokernel/lowering.h"

#include <mutex>

namespace brokernel::detail {

namespace {

// The source, made once for every piece that asks.
struct SourceCell {
    std::mutex mu;
    CpuSourceFn make;
    std::shared_ptr<const CpuSource> got;
    std::string err;
};

CpuSourceFn once(std::shared_ptr<SourceCell> cell) {
    return [cell = std::move(cell)](std::string& err) -> std::shared_ptr<const CpuSource> {
        std::lock_guard<std::mutex> lk(cell->mu);
        if (cell->make) {
            cell->got = cell->make(cell->err);
            cell->make = nullptr;
            if (!cell->got && cell->err.empty()) cell->err = "no CPU source";
        }
        if (!cell->got) err = cell->err;
        return cell->got;
    };
}

} // namespace

void lower_cpu_build(CompiledKernel::CpuBuild& cpu, const CpuSource& source, DiagnosticBag& diags) {
    LoweredKernelMir m;
    m.block_bindings = source.block_bindings;
    m.check_labels = source.check_labels;
    lower_kernel_cpu_to_mir(*source.checked, *source.fn, m, diags);
    cpu.module = std::move(m.cpu_module);
    cpu.point = m.cpu_point_function;
    cpu.grid = m.cpu_grid_function;
    cpu.grid_lanes = m.cpu_grid_lanes ? m.cpu_grid_lanes : 1;
    cpu.shared_bytes = m.cpu_shared_bytes;
}

void install_cpu_build(const CompiledKernel& k, CompiledKernel::CpuBuild& cpu, CpuSourceFn source) {
    auto cell = std::make_shared<SourceCell>();
    cell->make = std::move(source);
    CpuSourceFn src = once(cell);
    cpu.source = cell;

    cpu.lower = [src](CompiledKernel::CpuBuild& b) {
        std::string err;
        auto s = src(err);
        if (!s) {
            b.error = err;
            return;
        }
        DiagnosticBag diags;
        lower_cpu_build(b, *s, diags);
        if (diags.has_errors()) b.error = diags.format_all();
    };

    if (!k.uses_barriers_or_shared && !k.uses_grid_coords && !k.uses_telemetry &&
        !k.checks_compiled && !k.trap_non_finite_compiled && !k.probes_compiled) {
        const void* knobs_ptr = k.runtime_knob_data();
        auto knobs_keepalive = k.runtime_knob_storage;
        cpu.lower_direct_mir = [src, knobs_ptr, knobs_keepalive = std::move(knobs_keepalive)](
                                   std::shared_ptr<const brass::Module>& out_mod, std::string& out_entry,
                                   std::string& out_err) {
            auto s = src(out_err);
            if (!s) return;
            lower_kernel_direct_cpu_mir(*s->checked, *s->fn, out_mod, out_entry, &out_err, knobs_ptr);
        };
    }

    if (!k.uses_barriers_or_shared && !k.uses_grid_coords && !k.return_type.is_void()) {
        install_point_batch_builder(cpu, src);
    }
}

CpuSourceFn cpu_source_of(const CompiledKernel::CpuBuild& cpu) {
    auto cell = std::static_pointer_cast<SourceCell>(cpu.source);
    if (!cell) return nullptr;
    return once(std::move(cell));
}

} // namespace brokernel::detail
