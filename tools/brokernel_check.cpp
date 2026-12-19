#include "brokernel/brokernel.h"
#include "brokernel/hints.h"

#include <brass/mir/module.hpp>
#include <brass/mir/printer.hpp>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <map>
#include <iostream>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace {

struct ResolveMapping {
    std::string prefix;
    std::filesystem::path dir;
};

struct VerifyEntry {
    std::string kernel;
    bool ok = false;
    brokernel::KernelVerifyReport report;
};

struct SandboxEntry {
    std::string kernel;
    bool ok = false;
    bool receipt_valid = false;
    std::string receipt_error;
    brokernel::KernelSandboxReport report;
};

struct SpirvValEntry {
    std::string kernel;
    bool ok = false;
    std::string output;
};

struct ModuleCheckOutcome {
    std::string file;
    bool ok = false;
    std::vector<std::string> kernels;
    std::vector<brokernel::Diagnostic> diagnostics;
    std::vector<VerifyEntry> verify;
    std::vector<SandboxEntry> sandbox;
    std::vector<SpirvValEntry> spirv_val;
};

SpirvValEntry runSpirvVal(const brokernel::CompiledKernel& k) {
    SpirvValEntry entry;
    entry.kernel = k.name;
    std::string safe = k.name;
    for (char& c : safe) {
        if (!std::isalnum(static_cast<unsigned char>(c)) && c != '_') c = '_';
    }
    const auto dir = std::filesystem::temp_directory_path();
    const auto spv = dir / ("brokernel_check_" + safe + ".spv");
    const auto log = dir / ("brokernel_check_" + safe + ".log");
    {
        std::ofstream out(spv, std::ios::binary);
        out.write(reinterpret_cast<const char*>(k.spirv.words.data()),
                  static_cast<std::streamsize>(k.spirv.words.size() * sizeof(uint32_t)));
    }
    std::string cmd = "spirv-val --target-env vulkan1.3 \"" + spv.string() + "\" > \"" + log.string() + "\" 2>&1";
    const int rc = std::system(cmd.c_str());
    entry.ok = (rc == 0);
    if (!entry.ok) {
        std::ifstream in(log);
        std::ostringstream ss;
        ss << in.rdbuf();
        entry.output = ss.str();
    }
    std::error_code ec;
    std::filesystem::remove(spv, ec);
    std::filesystem::remove(log, ec);
    return entry;
}

void printUsage(std::ostream& os) {
    os << "Usage: brokernel-check [options] <file-or-dir>...\n"
       << "Options:\n"
       << "  -h, --help                 Show this help message\n"
       << "  --entry <name>             Compile only this entry (CompileOptions::entry_name), as a\n"
       << "                             host builds one stage of a file (repeatable)\n"
       << "  --each-entry               Compile each entry of a file on its own (each @kernel / @compute /\n"
       << "                             @vertex / @fragment fn; a module with none: each fn, and one\n"
       << "                             that builds only inside a stage is a note, not a failure)\n"
       << "  --no-hints                 Leave out the notes on where a language feature would say more\n"
       << "                             (arguments by name, a struct for a store read at fixed indices)\n"
       << "  -I <dir>                   Add module search path (repeatable)\n"
       << "  --resolve <prefix>=<dir>   Map <prefix>::name to <dir>/<name>.bk (repeatable)\n"
       << "  --verify                   Verify Compute SPIR-V safety & barrier uniformity\n"
       << "  --spirv-val                Run Khronos spirv-val (--target-env vulkan1.3) on all emitted SPIR-V\n"
       << "  --sandbox                  Harden Compute sandbox & verify proof receipts\n"
       << "  --no-spirv                 Lex/parse/sema check only (skip SPIR-V & CPU codegen)\n"
       << "  --enable-checks            Compile with runtime check() instrumentation\n"
       << "  --dump-mir                 Print each GPU build's MIR (the function SPIR-V is made from)\n"
       << "  --costs                    Print each GPU build's MIR instructions by source function\n"
       << "                             (self, and total with what it inlines; a loop body counts once)\n"
       << "  --profile                  Compile fragment stages timed by source function (subgroup clock\n"
       << "                             into set 4 binding 23), as scene.profileShaders runs them\n"
       << "  --prove                    Prove each GPU build's values: NaN / infinity / division by zero /\n"
       << "                             float-to-int sites (with counterexample inputs), output ranges\n"
       << "  --bound <name>=<lo>:<hi>   Domain of an input for --prove (a parameter, a leaf such as v.uv.x,\n"
       << "                             grid.width, a store: the floats read from it, a resource's field\n"
       << "                             such as params.city.w, a buffer's segs.z, a fragment's dpdx / dpdy /\n"
       << "                             frag_coord.x, a stage input in0 / in0.x) (repeatable)\n"
       << "  --floats <lo>:<hi>         Default domain of float inputs for --prove (default -1e6:1e6)\n"
       << "  --loaded <lo>:<hi>         Domain of floats read from memory and textures (default -1e6:1e6)\n"
       << "  --unroll <n>               Loop unroll bound for --prove (default 4)\n"
       << "  --budget <ms>              Time each function's --prove queries get (default 10000; 0: none)\n"
       << "  --json                     Output machine-readable JSON report\n";
}

std::string jsonEscape(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[7];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

const char* severityName(brokernel::Severity sev) {
    switch (sev) {
        case brokernel::Severity::Error: return "error";
        case brokernel::Severity::Warning: return "warning";
        default: return "note";
    }
}

bool parseResolveSpec(std::string_view spec, ResolveMapping& out) {
    const size_t eq = spec.find('=');
    if (eq == std::string_view::npos || eq == 0 || eq + 1 >= spec.size()) {
        return false;
    }
    out.prefix = std::string(spec.substr(0, eq));
    out.dir = std::filesystem::path(spec.substr(eq + 1));
    return true;
}

std::optional<std::string> resolvePrefixedModule(
    std::string_view name,
    const std::vector<ResolveMapping>& resolvers) {
    for (const auto& r : resolvers) {
        std::string_view rest;
        if (name.size() > r.prefix.size() + 2 &&
            name.compare(0, r.prefix.size(), r.prefix) == 0 &&
            name[r.prefix.size()] == ':' && name[r.prefix.size() + 1] == ':') {
            rest = name.substr(r.prefix.size() + 2);
        } else if (name.size() > r.prefix.size() + 1 &&
                   name.compare(0, r.prefix.size(), r.prefix) == 0 &&
                   name[r.prefix.size()] == '/') {
            rest = name.substr(r.prefix.size() + 1);
        } else {
            continue;
        }
        std::string rel;
        rel.reserve(rest.size());
        for (size_t i = 0; i < rest.size(); ++i) {
            if (i + 1 < rest.size() && rest[i] == ':' && rest[i + 1] == ':') {
                rel.push_back('/');
                ++i;
            } else {
                rel.push_back(rest[i]);
            }
        }
        const std::filesystem::path candidate = r.dir / (rel + ".bk");
        std::error_code ec;
        if (std::filesystem::is_regular_file(candidate, ec)) {
            std::ifstream ifs(candidate, std::ios::binary);
            if (ifs) {
                std::ostringstream ss;
                ss << ifs.rdbuf();
                return ss.str();
            }
        }
    }
    return std::nullopt;
}

std::string baseName(const std::string& path) {
    const size_t slash = path.find_last_of("/\\");
    return slash == std::string::npos ? path : path.substr(slash + 1);
}

// `callers`: the module's builds this function is inlined into. Proved on
// its own its parameters are unbounded, so what reaches a hazard there is a
// precondition its callers keep (each caller is proved with it inlined).
void printProveReport(std::ostream& os, const std::string& file, const std::string& kernel,
                      const brokernel::KernelProveReport& r, const std::vector<std::string>& callers) {
    os << baseName(file) << ": " << kernel << ": ";
    if (!callers.empty()) {
        os << "(helper of";
        for (size_t i = 0; i < callers.size(); ++i) os << (i ? ", " : " ") << callers[i];
        os << ") ";
    }
    if (!r.supported) {
        os << "not proved: " << r.diagnostic << "\n";
        return;
    }
    const bool helper = !callers.empty();
    const char* cex = helper ? " precondition" : " counterexample";
    os << r.sites << " sites, " << r.proven << " proven, " << r.counterexamples << cex
       << (r.counterexamples == 1 ? "" : "s") << ", " << r.unknown << " unknown (" << static_cast<int>(r.ms) << " ms)";
    if (r.loops_truncated) os << " [loops cut at the unroll bound: later iterations unchecked]";
    os << "\n";
    for (const auto& f : r.findings) {
        os << "  " << (helper && f.status == "counterexample" ? std::string("precondition") : f.status) << " " << f.kind << " " << f.op << " at " << baseName(f.file) << ":" << f.line << ":"
           << f.column << "\n";
        for (const auto& in : f.inlined) os << "      in " << in << "\n";
        if (!f.counterexample.empty()) {
            os << "      inputs:";
            for (const auto& in : f.counterexample) os << " " << in.name << "=" << in.value;
            os << "\n      operands:";
            for (double v : f.operands) os << " " << v;
            if (f.kind != "int-div-zero" && f.kind != "float-to-int") os << " -> " << f.result;
            os << "\n";
        }
        if (!f.detail.empty()) os << "      " << f.detail << "\n";
    }
    for (const auto& o : r.outputs) {
        os << "  output " << o.name << " in [" << o.lo << ", " << o.hi << "]" << (o.may_be_nan ? " or NaN" : "") << "\n";
    }
    if (!r.unmodelled_calls.empty()) {
        os << "  unmodelled calls:";
        for (const auto& c : r.unmodelled_calls) os << " " << c;
        os << "\n";
    }
}

void printJsonReport(
    std::ostream& os,
    size_t total_files,
    size_t passed_files,
    size_t failed_files,
    const std::vector<ModuleCheckOutcome>& outcomes) {
    os << "{\n"
       << "  \"files\": " << total_files << ",\n"
       << "  \"passed\": " << passed_files << ",\n"
       << "  \"failed\": " << failed_files << ",\n"
       << "  \"modules\": [\n";
    for (size_t i = 0; i < outcomes.size(); ++i) {
        const auto& m = outcomes[i];
        os << "    {\n"
           << "      \"file\": \"" << jsonEscape(m.file) << "\",\n"
           << "      \"ok\": " << (m.ok ? "true" : "false") << ",\n"
           << "      \"kernels\": [";
        for (size_t ki = 0; ki < m.kernels.size(); ++ki) {
            if (ki > 0) os << ", ";
            os << "\"" << jsonEscape(m.kernels[ki]) << "\"";
        }
        os << "],\n"
           << "      \"diagnostics\": [";
        if (!m.diagnostics.empty()) os << "\n";
        for (size_t di = 0; di < m.diagnostics.size(); ++di) {
            const auto& d = m.diagnostics[di];
            os << "        {\"severity\": \"" << severityName(d.severity) << "\""
               << ", \"file\": \"" << jsonEscape(d.span.file) << "\""
               << ", \"line\": " << d.span.start.line
               << ", \"column\": " << d.span.start.column
               << ", \"message\": \"" << jsonEscape(d.message) << "\"}";
            if (di + 1 < m.diagnostics.size()) os << ",";
            os << "\n";
        }
        os << (m.diagnostics.empty() ? "" : "      ") << "],\n"
           << "      \"verify\": [";
        if (!m.verify.empty()) os << "\n";
        for (size_t vi = 0; vi < m.verify.size(); ++vi) {
            const auto& v = m.verify[vi];
            os << "        {\"kernel\": \"" << jsonEscape(v.kernel) << "\""
               << ", \"ok\": " << (v.ok ? "true" : "false")
               << ", \"spirvParsed\": " << (v.report.spirv_parsed ? "true" : "false")
               << ", \"memorySafe\": " << (v.report.memory_safe ? "true" : "false")
               << ", \"barrierUniform\": " << (v.report.barrier_uniform ? "true" : "false")
               << ", \"sharedAccessesProven\": " << v.report.shared_accesses_proven
               << ", \"globalAccessesProven\": " << v.report.global_accesses_proven
               << ", \"barriersProven\": " << v.report.barriers_proven
               << ", \"violations\": [";
            for (size_t ui = 0; ui < v.report.violations.size(); ++ui) {
                if (ui > 0) os << ", ";
                os << "\"" << jsonEscape(v.report.violations[ui]) << "\"";
            }
            os << "], \"diagnostic\": \"" << jsonEscape(v.report.diagnostic) << "\"}";
            if (vi + 1 < m.verify.size()) os << ",";
            os << "\n";
        }
        os << (m.verify.empty() ? "" : "      ") << "],\n"
           << "      \"sandbox\": [";
        if (!m.sandbox.empty()) os << "\n";
        for (size_t si = 0; si < m.sandbox.size(); ++si) {
            const auto& s = m.sandbox[si];
            os << "        {\"kernel\": \"" << jsonEscape(s.kernel) << "\""
               << ", \"ok\": " << (s.ok ? "true" : "false")
               << ", \"passed\": " << (s.report.passed ? "true" : "false")
               << ", \"hardeningTier\": " << static_cast<int>(s.report.hardening_tier)
               << ", \"skippedProvenAccesses\": " << s.report.skipped_proven_accesses
               << ", \"clampedGlobalLoads\": " << s.report.clamped_global_loads
               << ", \"clampedGlobalStores\": " << s.report.clamped_global_stores
               << ", \"loopsFuelInstrumented\": " << s.report.loops_fuel_instrumented
               << ", \"hasProofReceipt\": " << (s.report.proof_receipt.has_value() ? "true" : "false")
               << ", \"receiptValid\": " << (s.receipt_valid ? "true" : "false")
               << ", \"violations\": [";
            for (size_t ui = 0; ui < s.report.violations.size(); ++ui) {
                if (ui > 0) os << ", ";
                os << "\"" << jsonEscape(s.report.violations[ui]) << "\"";
            }
            os << "], \"diagnostic\": \"" << jsonEscape(s.report.diagnostic) << "\"}";
            if (si + 1 < m.sandbox.size()) os << ",";
            os << "\n";
        }
        os << (m.sandbox.empty() ? "" : "      ") << "]\n"
           << "    }";
        if (i + 1 < outcomes.size()) os << ",";
        os << "\n";
    }
    os << "  ]\n"
       << "}\n";
}

} // namespace

int main(int argc, char** argv) {
    std::vector<std::filesystem::path> search_paths;
    std::vector<ResolveMapping> resolvers;
    std::vector<std::string> inputs;
    bool verify = false;
    bool spirv_val = false;
    bool hints = true;
    bool sandbox = false;
    bool no_spirv = false;
    bool enable_checks = false;
    bool json = false;
    bool dump_mir = false;
    bool costs = false;
    bool profile = false;
    bool prove = false;
    bool each_entry = false;
    std::vector<std::string> only_entries;
    brokernel::KernelProveOptions prove_opts;

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "-h" || arg == "--help") {
            printUsage(std::cout);
            return 0;
        }
        if (arg == "--verify") {
            verify = true;
            continue;
        }
        if (arg == "--spirv-val") {
            spirv_val = true;
            continue;
        }
        if (arg == "--no-hints") {
            hints = false;
            continue;
        }
        if (arg == "--sandbox") {
            sandbox = true;
            continue;
        }
        if (arg == "--no-spirv") {
            no_spirv = true;
            continue;
        }
        if (arg == "--enable-checks") {
            enable_checks = true;
            continue;
        }
        if (arg == "--json") {
            json = true;
            continue;
        }
        if (arg == "--dump-mir") {
            dump_mir = true;
            continue;
        }
        if (arg == "--costs") {
            costs = true;
            continue;
        }
        if (arg == "--profile") {
            profile = true;
            continue;
        }
        if (arg == "--prove") {
            prove = true;
            continue;
        }
        if (arg == "--each-entry") {
            each_entry = true;
            continue;
        }
        if (arg == "--entry") {
            if (i + 1 >= argc) {
                std::cerr << "brokernel-check: missing name after --entry\n";
                return 1;
            }
            only_entries.emplace_back(argv[++i]);
            continue;
        }
        if (arg == "--bound" || arg == "--floats" || arg == "--loaded" || arg == "--unroll" || arg == "--budget") {
            if (i + 1 >= argc) {
                std::cerr << "brokernel-check: missing value after " << arg << "\n";
                return 1;
            }
            const std::string val = argv[++i];
            if (arg == "--unroll") {
                prove_opts.loop_unroll_bound = static_cast<uint32_t>(std::stoul(val));
                continue;
            }
            if (arg == "--budget") {
                prove_opts.total_timeout_ms = std::stoull(val);
                continue;
            }
            std::string range = val;
            std::string bname;
            if (arg == "--bound") {
                const size_t eq = val.find('=');
                if (eq == std::string::npos) {
                    std::cerr << "brokernel-check: --bound expects <name>=<lo>:<hi>\n";
                    return 1;
                }
                bname = val.substr(0, eq);
                range = val.substr(eq + 1);
            }
            const size_t colon = range.find(':', 1);
            if (colon == std::string::npos) {
                std::cerr << "brokernel-check: expected <lo>:<hi>, got '" << range << "'\n";
                return 1;
            }
            const brokernel::KernelProveDomain d{std::stod(range.substr(0, colon)), std::stod(range.substr(colon + 1))};
            if (arg == "--bound") prove_opts.bounds[bname] = d;
            else if (arg == "--floats") prove_opts.default_float = d;
            else prove_opts.loaded_float = d;
            continue;
        }
        if (arg == "-I") {
            if (i + 1 >= argc) {
                std::cerr << "brokernel-check: missing directory after -I\n";
                return 1;
            }
            search_paths.emplace_back(argv[++i]);
            continue;
        }
        if (arg.size() > 2 && arg.substr(0, 2) == "-I") {
            search_paths.emplace_back(arg.substr(2));
            continue;
        }
        if (arg == "--resolve") {
            if (i + 1 >= argc) {
                std::cerr << "brokernel-check: missing <prefix>=<dir> after --resolve\n";
                return 1;
            }
            ResolveMapping m;
            if (!parseResolveSpec(argv[++i], m)) {
                std::cerr << "brokernel-check: invalid --resolve argument (expected <prefix>=<dir>)\n";
                return 1;
            }
            resolvers.push_back(std::move(m));
            continue;
        }
        if (arg.size() > 10 && arg.substr(0, 10) == "--resolve=") {
            ResolveMapping m;
            if (!parseResolveSpec(arg.substr(10), m)) {
                std::cerr << "brokernel-check: invalid --resolve argument (expected <prefix>=<dir>)\n";
                return 1;
            }
            resolvers.push_back(std::move(m));
            continue;
        }
        if (!arg.empty() && arg[0] == '-') {
            std::cerr << "brokernel-check: unknown option '" << arg << "'\n";
            printUsage(std::cerr);
            return 1;
        }
        inputs.emplace_back(arg);
    }

    if (inputs.empty()) {
        std::cerr << "brokernel-check: no input files or directories specified\n";
        printUsage(std::cerr);
        return 1;
    }

    std::vector<std::filesystem::path> files;
    for (const std::string& raw : inputs) {
        const std::filesystem::path p(raw);
        std::error_code ec;
        if (!std::filesystem::exists(p, ec)) {
            std::cerr << "brokernel-check: path not found: " << raw << "\n";
            return 1;
        }
        if (std::filesystem::is_regular_file(p, ec)) {
            files.push_back(p.lexically_normal());
        } else if (std::filesystem::is_directory(p, ec)) {
            for (const auto& entry : std::filesystem::recursive_directory_iterator(p, ec)) {
                if (ec) {
                    std::cerr << "brokernel-check: failed to scan directory '" << raw << "': " << ec.message() << "\n";
                    return 1;
                }
                if (entry.is_regular_file(ec) && entry.path().extension() == ".bk") {
                    files.push_back(entry.path().lexically_normal());
                }
            }
        } else {
            std::cerr << "brokernel-check: unsupported path type: " << raw << "\n";
            return 1;
        }
    }

    std::sort(files.begin(), files.end(), [](const std::filesystem::path& a, const std::filesystem::path& b) {
        return a.string() < b.string();
    });
    files.erase(std::unique(files.begin(), files.end()), files.end());

    std::vector<ModuleCheckOutcome> outcomes;
    outcomes.reserve(files.size());
    size_t passed = 0;
    size_t failed = 0;

    for (const auto& file : files) {
        auto compile_entry = [&](const std::string& entry) {
            brokernel::Compiler compiler;
            for (const auto& sp : search_paths) {
                compiler.add_search_path(sp);
            }
            if (!resolvers.empty()) {
                compiler.set_module_resolver([&resolvers](std::string_view name) {
                    return resolvePrefixedModule(name, resolvers);
                });
            }

            brokernel::CompileOptions opts;
            opts.compile_cpu = false;
            if (no_spirv) {
                opts.emit_spirv = false;
            }
            if (enable_checks) {
                opts.enable_checks = true;
            }
            if (sandbox && !no_spirv) {
                opts.harden_sandbox = true;
            }
            opts.profile = profile;
            opts.entry_name = entry;
            return compiler.compile_file(file, opts);
        };

        // The builds of this file: the whole module, or each entry on its
        // own (--entry, --each-entry). A module with no entry is a library:
        // each of its functions is built alone, and one that builds only
        // inside a stage (it samples a texture, reads a fragment's input)
        // is a note.
        struct Unit {
            std::string entry;
            bool library_fn = false;
            brokernel::CompileResult res;
        };
        std::vector<Unit> units;
        if (each_entry || !only_entries.empty()) {
            std::vector<std::string> entries, library_fns;
            std::ifstream in(file, std::ios::binary);
            std::stringstream ss;
            ss << in.rdbuf();
            brokernel::DiagnosticBag pd;
            if (auto ast = brokernel::parse_source(ss.str(), file.string(), pd)) {
                for (const auto& fn : ast->functions) {
                    if (!only_entries.empty()) {
                        if (std::find(only_entries.begin(), only_entries.end(), fn.name) != only_entries.end()) {
                            entries.push_back(fn.name);
                        }
                    } else if (fn.is_entry_kernel()) {
                        entries.push_back(fn.name);
                    } else if (fn.generic_params.empty()) {
                        library_fns.push_back(fn.name);
                    }
                }
            }
            if (!only_entries.empty() && entries.empty()) continue;   // none of the named entries here
            for (const auto& e : entries) units.push_back({e, false, compile_entry(e)});
            if (entries.empty()) {
                for (const auto& f : library_fns) units.push_back({f, true, compile_entry(f)});
            }
        }
        if (units.empty()) units.push_back({std::string(), false, compile_entry(std::string())});

        ModuleCheckOutcome out;
        out.file = file.string();
        out.ok = true;
        for (const auto& u : units) {
            if (!u.res.ok && u.library_fn) {
                if (!json) {
                    const auto& items = u.res.diagnostics.items();
                    std::cout << baseName(out.file) << ": " << u.entry << ": builds only inside a stage ("
                              << (items.empty() ? std::string("no build") : items.front().message) << ")\n";
                }
                continue;
            }
            if (!u.res.ok) out.ok = false;
            const auto& items = u.res.diagnostics.items();
            out.diagnostics.insert(out.diagnostics.end(), items.begin(), items.end());
        }
        if (hints) {
            std::ifstream in(file, std::ios::binary);
            std::stringstream ss;
            ss << in.rdbuf();
            brokernel::DiagnosticBag pd, hd;
            if (auto ast = brokernel::parse_source(ss.str(), file.string(), pd)) brokernel::add_module_hints(*ast, hd);
            const auto& items = hd.items();
            out.diagnostics.insert(out.diagnostics.end(), items.begin(), items.end());
        }
        // Which builds each function is inlined into (a helper's callers).
        std::map<std::string, std::vector<std::string>> callers_of;
        for (const auto& u : units) {
            for (const auto& k : u.res.kernels) {
                for (const auto& fc : k.function_costs) {
                    if (fc.name != k.name) callers_of[fc.name].push_back(k.name);
                }
            }
        }
        for (const auto& u : units)
        for (const auto& k : u.res.kernels) {
            const brokernel::CompileResult& res = u.res;
            out.kernels.push_back(k.name);
            if (costs && !k.function_costs.empty()) {
                // Largest total first; the entry's total is the stage's whole count.
                std::cout << file.string() << ": " << k.name << ": " << k.function_costs.front().total
                          << " MIR instructions\n";
                std::cout << "      total    self  function\n";
                for (const auto& fc : k.function_costs) {
                    char row[64];
                    std::snprintf(row, sizeof(row), "  %9u %7u  ", fc.total, fc.self);
                    std::cout << row << fc.name << "\n";
                }
            }
            if (dump_mir && k.gpu_mir_module_) {
                if (const brass::Function* fn = k.gpu_mir_module_->get_function(k.gpu_mir_entry_)) {
                    std::cout << "// " << file.string() << ": " << k.name << "\n";
                    brass::print_function(*fn, std::cout);
                    std::cout << "\n";
                }
            }
            if (prove && res.ok && k.gpu_mir_module_) {
                const brokernel::KernelProveReport pr = k.prove(prove_opts);
                auto cit = callers_of.find(k.name);
                const std::vector<std::string> callers = cit == callers_of.end() ? std::vector<std::string>{} : cit->second;
                printProveReport(std::cout, file.string(), k.name, pr, callers);
                // A helper's are its callers' to keep: they fail the file
                // only where a caller reaches them.
                if (pr.counterexamples > 0 && callers.empty()) out.ok = false;
            }
        }

        if (out.ok && verify && !no_spirv) {
            for (const auto& u : units)
            for (const auto& k : u.res.kernels) {
                if (k.stage != brokernel::Stage::Compute || k.spirv.words.empty()) continue;
                VerifyEntry ve;
                ve.kernel = k.name;
                ve.report = k.verify();
                ve.ok = ve.report.spirv_parsed && ve.report.memory_safe && ve.report.barrier_uniform;
                if (!ve.ok) out.ok = false;
                out.verify.push_back(std::move(ve));
            }
        }

        if (out.ok && spirv_val && !no_spirv) {
            for (const auto& u : units)
            for (const auto& k : u.res.kernels) {
                if (k.spirv.words.empty()) continue;
                SpirvValEntry sv = runSpirvVal(k);
                if (!sv.ok) out.ok = false;
                out.spirv_val.push_back(std::move(sv));
            }
        }

        if (out.ok && sandbox && !no_spirv) {
            for (const auto& u : units)
            for (const auto& k : u.res.kernels) {
                if (k.stage != brokernel::Stage::Compute || k.spirv.words.empty()) continue;
                SandboxEntry se;
                se.kernel = k.name;
                se.report = k.verify_sandbox();
                se.receipt_valid = k.verify_proof_receipt(&se.receipt_error);
                se.ok = se.report.passed && se.receipt_valid;
                if (!se.ok) out.ok = false;
                if (!json) {
                    std::cout << baseName(out.file) << ": " << se.kernel
                              << ": sandbox " << (se.ok ? "passed" : "failed")
                              << " (tier=" << static_cast<int>(se.report.hardening_tier)
                              << ", skipped=" << se.report.skipped_proven_accesses
                              << ", clamped=" << (se.report.clamped_global_loads + se.report.clamped_global_stores +
                                                   se.report.clamped_shared_loads + se.report.clamped_shared_stores)
                              << ", fuel=" << se.report.loops_fuel_instrumented
                              << ", receipt=" << (se.receipt_valid ? "valid" : "invalid") << ")\n";
                }
                out.sandbox.push_back(std::move(se));
            }
        }

        if (out.ok) {
            ++passed;
            if (!json) {
                // Its notes and warnings, once each (every entry's build reports them).
                std::set<std::string> shown;
                for (const auto& d : out.diagnostics) {
                    if (d.severity == brokernel::Severity::Error) continue;
                    std::string text = d.format();
                    if (shown.insert(text).second) std::cerr << text << "\n";
                }
            }
        } else {
            ++failed;
            if (!json) {
                for (const auto& u : units) {
                    if (!u.res.ok && !u.library_fn) std::cerr << u.res.error_message() << "\n";
                }
                for (const auto& ve : out.verify) {
                    if (!ve.ok) {
                        std::cerr << out.file << ": verify failed for kernel '" << ve.kernel << "': "
                                  << (ve.report.diagnostic.empty() ? "verification violation" : ve.report.diagnostic)
                                  << "\n";
                        for (const auto& v : ve.report.violations) {
                            std::cerr << "  - " << v << "\n";
                        }
                    }
                }
                for (const auto& sv : out.spirv_val) {
                    if (!sv.ok) {
                        std::cerr << out.file << ": spirv-val failed for kernel '" << sv.kernel << "':\n"
                                  << sv.output << "\n";
                    }
                }
                for (const auto& se : out.sandbox) {
                    if (!se.ok) {
                        std::cerr << out.file << ": sandbox failed for kernel '" << se.kernel << "': "
                                  << (se.report.diagnostic.empty() ? se.receipt_error : se.report.diagnostic)
                                  << "\n";
                        if (!se.receipt_error.empty()) {
                            std::cerr << "  - receipt: " << se.receipt_error << "\n";
                        }
                        for (const auto& v : se.report.violations) {
                            std::cerr << "  - " << v << "\n";
                        }
                    }
                }
            }
        }
        outcomes.push_back(std::move(out));
    }

    if (json) {
        printJsonReport(std::cout, files.size(), passed, failed, outcomes);
    } else {
        std::cout << "brokernel-check: " << files.size() << " file(s), "
                  << passed << " passed, " << failed << " failed\n";
    }
    return failed == 0 ? 0 : 1;
}
