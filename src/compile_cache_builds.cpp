// The compile cache's ledger of builds (compile_cache_builds.h).
#include "compile_cache_builds.h"

#include <algorithm>
#include <fstream>
#include <string_view>
#include <vector>

namespace brokernel::detail {

namespace {

constexpr std::string_view kListExt = ".keys";

} // namespace

BuildLedger::BuildLedger(std::filesystem::path dir, const std::string& build) : dir_(std::move(dir) / "builds") {
    const auto name = brass::cache::KeyBuilder("brokernel.build-ledger/1").add("build", build).finish().hex();
    list_ = dir_ / (name + std::string(kListExt));
    std::error_code ec;
    std::filesystem::create_directories(dir_, ec);
    // Its mtime is when this build last set the cache: made, or touched.
    std::ofstream(list_, std::ios::app | std::ios::binary).flush();
    std::filesystem::last_write_time(list_, std::filesystem::file_time_type::clock::now(), ec);
}

void BuildLedger::note(const brass::cache::CacheKey& key) {
    if (!key.valid) return;
    std::lock_guard<std::mutex> lock(mu_);
    std::ofstream out(list_, std::ios::app | std::ios::binary);
    out << key.hex() << '\n';
}

size_t BuildLedger::retire_old(brass::cache::ArtifactCache& store, size_t keep) {
    struct List {
        std::filesystem::path path;
        std::filesystem::file_time_type mtime;
    };
    std::vector<List> lists;
    std::error_code ec;
    for (std::filesystem::directory_iterator it(dir_, ec), end; !ec && it != end; it.increment(ec)) {
        std::error_code e2;
        if (!it->is_regular_file(e2) || it->path().extension() != kListExt) continue;
        const auto mtime = it->last_write_time(e2);
        if (!e2) lists.push_back({it->path(), mtime});
    }
    std::sort(lists.begin(), lists.end(), [](const List& a, const List& b) { return a.mtime > b.mtime; });
    size_t removed = 0, kept = 0;
    for (const List& l : lists) {
        const bool mine = l.path == list_;
        if (mine || kept < keep) {
            // This build is always kept, and counts among the `keep`.
            ++kept;
            continue;
        }
        std::ifstream in(l.path, std::ios::binary);
        std::string line;
        while (std::getline(in, line)) {
            brass::cache::CacheKey key;
            if (!brass::Digest128::from_hex(line, key.id)) continue;
            key.valid = true;
            if (store.remove(key)) ++removed;
        }
        in.close();
        std::error_code rm;
        std::filesystem::remove(l.path, rm);
    }
    return removed;
}

} // namespace brokernel::detail
