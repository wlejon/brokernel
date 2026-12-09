#pragma once
// Which build stored each entry of a compile cache (compile_cache.h), so the
// entries of builds no longer run are deleted rather than left to the
// least-recently-used trim: a key names its build (base_key), so no entry is
// shared between two. `<dir>/builds/<hash of the build>.keys` lists the keys
// a build stored, one hex id a line; its mtime is when that build last set
// the cache.
#include <brass/cache/artifact_cache.hpp>

#include <filesystem>
#include <mutex>
#include <string>

namespace brokernel::detail {

class BuildLedger {
public:
    BuildLedger(std::filesystem::path dir, const std::string& build);

    // Records a key this build stored (thread-safe; a failed write only
    // leaves the entry to the trim).
    void note(const brass::cache::CacheKey& key);

    // Deletes the entries of every build but the `keep` most recent to set
    // the cache (this one among them), and their lists. Returns how many
    // entries were deleted.
    size_t retire_old(brass::cache::ArtifactCache& store, size_t keep);

private:
    std::filesystem::path dir_;     // <cache>/builds
    std::filesystem::path list_;    // this build's list
    std::mutex mu_;
};

} // namespace brokernel::detail
