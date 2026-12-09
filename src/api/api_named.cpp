// Named arguments: `k.dispatch(grid, { src, dst, gain: 2 })` in place of
// `k.dispatch(grid, src, dst, 2)`. The object is resolved into the kernel's
// passed parameters in order, so every path that takes positional arguments
// (ArgPack, bind's holes, the diagnostics' options split) takes names too.

#include "api_internal.h"

#include <string>
#include <unordered_set>
#include <vector>

namespace brokernel::api {

namespace {

std::string passedNames(const CompiledKernel& k) {
    std::string out;
    for (const auto& p : k.params) {
        if (!isPassed(p)) continue;
        if (!out.empty()) out += ", ";
        out += p.name;
    }
    return out;
}

} // namespace

// One plain object is the arguments by name when every key names one of the
// kernel's parameters. Otherwise, when the first passed parameter is a
// struct and every key is one of its fields, the object is that struct
// (positionally: `bind({ gain, bias })` pins `p: Params`). Any other object
// is names for a kernel of several parameters (so a misspelt one is told
// apart from the rest) and the struct itself for a kernel of one.
bool isNamedArgs(const CompiledKernel& k, std::span<const Value> js) {
    if (js.size() != 1 || !isPlainObject(js[0])) return false;
    const KernelParamInfo* first = nullptr;
    size_t passed = 0;
    std::unordered_set<std::string> names;
    for (const auto& p : k.params) {
        names.insert(p.name);
        if (!isPassed(p)) continue;
        if (!first) first = &p;
        ++passed;
    }
    if (passed == 0) return false;
    const std::vector<std::string> keys = objectOwnKeys(js[0], "named arguments");
    bool allNames = !keys.empty();
    for (const auto& key : keys) allNames = allNames && names.count(key) != 0;
    if (allNames) return true;
    if (first->role == ParamRole::Struct && k.types) {
        if (const StructDef* def = k.types->find_struct(first->type.struct_id)) {
            bool allFields = true;
            for (const auto& key : keys) allFields = allFields && def->find_field(key) != nullptr;
            if (allFields) return false;
        }
    }
    return passed > 1;
}

void resolveNamedArgs(const CompiledKernel& k, Value obj, const std::string& what, bool allowMissing,
                      std::vector<ev::Persistent>& out) {
    ev::Persistent held(obj);
    std::unordered_set<std::string> passed;
    std::unordered_set<std::string> bound;
    for (const auto& p : k.params) (isPassed(p) ? passed : bound).insert(p.name);

    for (const std::string& key : objectOwnKeys(held.get(), what)) {
        if (passed.count(key)) continue;
        if (bound.count(key)) {
            ev::throwTypeError(what + ": '" + key + "' of kernel '" + k.name +
                               "' is not an argument (the grid or a module binding supplies it)");
        }
        ev::throwTypeError(what + ": kernel '" + k.name + "' has no parameter '" + key + "' (it takes " +
                           passedNames(k) + ")");
    }

    out.clear();
    std::string missing;
    for (const auto& p : k.params) {
        if (!isPassed(p)) continue;
        const Value v = ev::getProperty(held.get(), p.name.c_str());
        if (ev::isUndefined(v) && !allowMissing) {
            if (!missing.empty()) missing += ", ";
            missing += "'" + p.name + "'";
        }
        out.emplace_back(v);
    }
    if (!missing.empty()) {
        ev::throwTypeError(what + ": kernel '" + k.name + "' is missing " + missing + " (it takes " +
                           passedNames(k) + ")");
    }
}

} // namespace brokernel::api
