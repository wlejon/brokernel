#include "kernel_report.h"

#include <brass/mir/printer.hpp>

#include <algorithm>
#include <cstring>
#include <unordered_map>

namespace brokernel::detail {

uint64_t code_hash(const CompiledKernel& ck) {
    uint64_t h = 1469598103934665603ull;
    auto mix = [&h](const void* data, size_t n) {
        const auto* p = static_cast<const unsigned char*>(data);
        size_t i = 0;
        for (; i + 8 <= n; i += 8) {
            uint64_t w = 0;
            std::memcpy(&w, p + i, 8);
            h = (h ^ w) * 1099511628211ull;
        }
        for (; i < n; ++i) {
            h = (h ^ p[i]) * 1099511628211ull;
        }
        h ^= h >> 33;
        h *= 0xff51afd7ed558ccdull;
        h ^= h >> 33;
    };
    if (!ck.spirv.words.empty()) {
        mix(ck.spirv.words.data(), ck.spirv.words.size() * sizeof(uint32_t));
    } else if (ck.cpu_) {
        if (ck.cpu_->point) { const std::string s = brass::to_string(*ck.cpu_->point); mix(s.data(), s.size()); }
        if (ck.cpu_->grid) { const std::string s = brass::to_string(*ck.cpu_->grid); mix(s.data(), s.size()); }
    }
    return h;
}

std::vector<CompiledKernel::FunctionCost> function_costs(const brass::Function& fn, const brass::DebugContext& dc,
                                                         const std::string& entry) {
    // Aggregate instruction counts per unique inlined_at_id first (O(N) integer
    // increments), then walk each unique scope chain once instead of per inst.
    std::vector<uint32_t> scope_counts;
    for (const brass::BasicBlock* bb : fn.blocks()) {
        for (const brass::Instruction* inst : *bb) {
            const uint32_t id = inst->loc().inlined_at_id;
            if (id >= scope_counts.size()) scope_counts.resize(static_cast<size_t>(id) + 1, 0);
            ++scope_counts[id];
        }
    }
    struct CostAcc {
        uint32_t self = 0;
        uint32_t total = 0;
    };
    std::unordered_map<std::string_view, CostAcc> by;
    std::vector<std::string_view> chain;
    for (uint32_t id0 = 0; id0 < scope_counts.size(); ++id0) {
        const uint32_t cnt = scope_counts[id0];
        if (cnt == 0) continue;
        chain.clear();
        for (uint32_t id = id0; id != 0;) {
            const brass::InlinedScope* s = dc.get_inlined_scope(id);
            if (!s) break;
            chain.push_back(s->callee_name);
            id = s->parent_inlined_at_id;
        }
        chain.push_back(entry);
        by[chain.front()].self += cnt;
        // A function counts once however often it recurs up the chain.
        for (size_t i = 0; i < chain.size(); ++i) {
            if (std::find(chain.begin(), chain.begin() + static_cast<std::ptrdiff_t>(i), chain[i]) ==
                chain.begin() + static_cast<std::ptrdiff_t>(i)) {
                by[chain[i]].total += cnt;
            }
        }
    }
    std::vector<CompiledKernel::FunctionCost> out;
    out.reserve(by.size());
    for (const auto& [n, c] : by) {
        out.push_back(CompiledKernel::FunctionCost{std::string(n), c.self, c.total});
    }
    std::sort(out.begin(), out.end(), [](const auto& a, const auto& b) {
        return a.total != b.total ? a.total > b.total : a.name < b.name;
    });
    return out;
}

} // namespace brokernel::detail
