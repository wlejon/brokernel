#include "sema_internal.h"
#include "ast_cache.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>

namespace brokernel {

void CheckedParam::record_stencil_offset(int32_t dx, int32_t dy, int32_t dz) {
    StencilOffset off{dx, dy, dz};
    bool found = false;
    for (const auto& existing : stencil_offsets) {
        if (existing == off) {
            found = true;
            break;
        }
    }
    if (!found) {
        stencil_offsets.push_back(off);
    }
    const int32_t ax = std::abs(dx);
    const int32_t ay = std::abs(dy);
    const int32_t az = std::abs(dz);
    halo[0] = std::max(halo[0], ax);
    halo[1] = std::max(halo[1], ay);
    halo[2] = std::max(halo[2], az);
    inferred_radius = std::max({inferred_radius, ax, ay, az});
}

void CheckedModule::rebuild_fn_index() const noexcept {
    fn_index_.clear();
    fn_index_.reserve(functions.size() * 2 + 8);
    for (size_t i = 0; i < functions.size(); ++i) {
        if (!functions[i].source_name.empty()) fn_index_.try_emplace(functions[i].source_name, i);
    }
    for (size_t i = 0; i < functions.size(); ++i) fn_index_[functions[i].name] = i;
    fn_index_size_ = functions.size();
    fn_index_base_ = functions.data();
}

namespace detail {

bool SemaContext::symbol_exists_in_module(
    const std::string& mod_name,
    const std::string& sym,
    std::string* resolved_mod_out,
    std::string* resolved_sym_out,
    std::set<std::string>& visited) const {
    if (!visited.insert(mod_name).second) return false;
    auto it = modules.find(mod_name);
    if (it == modules.end() || !it->second.ast) return false;
    const auto& scope = it->second;
    if (scope.fn_by_name.count(sym) || scope.struct_by_name.count(sym) ||
        scope.enum_by_name.count(sym) || scope.newtype_by_name.count(sym) ||
        scope.const_by_name.count(sym) || scope.binding_by_name.count(sym)) {
        if (resolved_mod_out) *resolved_mod_out = mod_name;
        if (resolved_sym_out) *resolved_sym_out = sym;
        return true;
    }
    auto pit = scope.pub_imported_symbols.find(sym);
    if (pit != scope.pub_imported_symbols.end()) {
        if (resolved_mod_out) *resolved_mod_out = pit->second.first;
        if (resolved_sym_out) *resolved_sym_out = pit->second.second;
        return true;
    }
    for (const auto& wmod : scope.pub_wildcard_modules) {
        if (symbol_exists_in_module(wmod, sym, resolved_mod_out, resolved_sym_out, visited)) {
            return true;
        }
    }
    return false;
}

const FnDecl* SemaContext::find_fn_in_module(
    const std::string& mod_name,
    const std::string& sym,
    std::string* resolved_mod_out,
    std::set<std::string>& visited) const {
    if (!visited.insert(mod_name).second) return nullptr;
    auto it = modules.find(mod_name);
    if (it == modules.end() || !it->second.ast) return nullptr;
    const auto& scope = it->second;
    if (auto fit = scope.fn_by_name.find(sym); fit != scope.fn_by_name.end()) {
        if (resolved_mod_out) *resolved_mod_out = mod_name;
        return fit->second;
    }
    auto pit = scope.pub_imported_symbols.find(sym);
    if (pit != scope.pub_imported_symbols.end()) {
        return find_fn_in_module(pit->second.first, pit->second.second, resolved_mod_out, visited);
    }
    for (const auto& wmod : scope.pub_wildcard_modules) {
        if (const FnDecl* fn = find_fn_in_module(wmod, sym, resolved_mod_out, visited)) return fn;
    }
    return nullptr;
}

const StructDecl* SemaContext::find_struct_in_module(
    const std::string& mod_name,
    const std::string& sym,
    std::string* resolved_mod_out,
    std::set<std::string>& visited) const {
    if (!visited.insert(mod_name).second) return nullptr;
    auto it = modules.find(mod_name);
    if (it == modules.end() || !it->second.ast) return nullptr;
    const auto& scope = it->second;
    if (auto sit = scope.struct_by_name.find(sym); sit != scope.struct_by_name.end()) {
        if (resolved_mod_out) *resolved_mod_out = mod_name;
        return sit->second;
    }
    auto pit = scope.pub_imported_symbols.find(sym);
    if (pit != scope.pub_imported_symbols.end()) {
        return find_struct_in_module(pit->second.first, pit->second.second, resolved_mod_out, visited);
    }
    for (const auto& wmod : scope.pub_wildcard_modules) {
        if (const StructDecl* st = find_struct_in_module(wmod, sym, resolved_mod_out, visited)) return st;
    }
    return nullptr;
}

std::optional<ConstValue> SemaContext::find_const_in_module(
    const std::string& mod_name,
    const std::string& sym,
    std::set<std::string>& visited) const {
    if (!visited.insert(mod_name).second) return std::nullopt;
    auto cit = out->constants.find(mod_name + "::" + sym);
    if (cit != out->constants.end()) return cit->second;
    auto it = modules.find(mod_name);
    if (it == modules.end()) return std::nullopt;
    const auto& scope = it->second;
    auto pit = scope.pub_imported_symbols.find(sym);
    if (pit != scope.pub_imported_symbols.end()) {
        return find_const_in_module(pit->second.first, pit->second.second, visited);
    }
    for (const auto& wmod : scope.pub_wildcard_modules) {
        if (auto cv = find_const_in_module(wmod, sym, visited)) return cv;
    }
    return std::nullopt;
}

int32_t SemaContext::find_global_in_module(
    const std::string& mod_name,
    const std::string& sym,
    std::set<std::string>& visited) const {
    if (!visited.insert(mod_name).second) return -1;
    auto git = out->global_index.find(mod_name + "::" + sym);
    if (git != out->global_index.end()) return static_cast<int32_t>(git->second);
    auto it = modules.find(mod_name);
    if (it == modules.end()) return -1;
    const auto& scope = it->second;
    auto pit = scope.pub_imported_symbols.find(sym);
    if (pit != scope.pub_imported_symbols.end()) {
        return find_global_in_module(pit->second.first, pit->second.second, visited);
    }
    for (const auto& wmod : scope.pub_wildcard_modules) {
        int32_t g = find_global_in_module(wmod, sym, visited);
        if (g >= 0) return g;
    }
    return -1;
}

bool SemaContext::load_and_index_module(
    const ModuleAst& ast,
    const std::string& canonical_name,
    const std::filesystem::path& file_dir) {
    for (const auto& active_mod : active_import_stack) {
        if (active_mod == canonical_name) {
            diags.error(ast.span, "circular import involving '" + canonical_name + "'");
            return false;
        }
    }
    if (modules.find(canonical_name) != modules.end()) return true;

    active_import_stack.push_back(canonical_name);
    ModuleScope scope;
    scope.name = canonical_name;
    scope.ast = &ast;
    // A name says one thing in a module: there are no overloads, so a second
    // declaration of it could only be ignored, and every call would silently
    // go to the first.
    bool unique = true;
    const auto index = [&](auto& by_name, const auto& decls, const char* kind) {
        by_name.reserve(decls.size());
        for (const auto& d : decls) {
            const auto [first, added] = by_name.emplace(d.name, &d);
            if (added) continue;
            unique = false;
            diags.error(d.span, std::string("duplicate ") + kind + " '" + d.name + "' in module '" +
                                    canonical_name + "': it is already declared on line " +
                                    std::to_string(first->second->span.start.line));
        }
    };
    index(scope.fn_by_name, ast.functions, "function");
    index(scope.struct_by_name, ast.structs, "struct");
    index(scope.enum_by_name, ast.enums, "enum");
    index(scope.newtype_by_name, ast.newtypes, "type");
    index(scope.const_by_name, ast.consts, "constant");
    index(scope.binding_by_name, ast.bindings, "binding");
    for (const auto& c : ast.consts) {
        if (c.is_knob) scope.has_transitive_knob = true;
    }
    modules.emplace(canonical_name, std::move(scope));
    if (!unique) {
        active_import_stack.pop_back();
        return false;
    }

    // Process imports first
    for (const auto& imp : ast.imports) {
        std::string target_key = !imp.file_path.empty()
                                     ? imp.file_path
                                     : ModuleRegistry::format_module_path(imp.module_path);
        std::vector<std::string> eff_symbols = imp.symbols;
        const ModuleAst* imported = nullptr;
        if (imp.file_path.empty() && imp.symbols.empty() && !imp.wildcard && imp.alias.empty() &&
            imp.module_path.size() >= 2) {
            DiagnosticBag probe_diags;
            imported = registry.load_module(target_key, imp.span, probe_diags, file_dir);
            if (!imported) {
                std::vector<std::string> parent_path(imp.module_path.begin(), imp.module_path.end() - 1);
                std::string parent_key = ModuleRegistry::format_module_path(parent_path);
                DiagnosticBag parent_diags;
                if (const ModuleAst* parent_mod = registry.load_module(parent_key, imp.span, parent_diags, file_dir)) {
                    imported = parent_mod;
                    target_key = parent_key;
                    eff_symbols.push_back(imp.module_path.back());
                } else {
                    diags.merge_from(probe_diags);
                }
            }
        } else {
            imported = registry.load_module(target_key, imp.span, diags, file_dir);
        }
        if (!imported) continue;

        std::string target_canon = !imported->module_name.empty() ? imported->module_name : target_key;
        out->module_imports.emplace(target_canon, target_key);
        std::filesystem::path next_dir = file_dir;
        if (!imported->file_path.empty()) {
            std::filesystem::path p(imported->file_path);
            if (p.has_parent_path()) next_dir = p.parent_path();
        }
        load_and_index_module(*imported, target_canon, next_dir);

        auto& cur_scope = modules[canonical_name];
        if (auto imp_it = modules.find(target_canon); imp_it != modules.end() && imp_it->second.has_transitive_knob) {
            cur_scope.has_transitive_knob = true;
        }
        std::string local_mod_name = imp.alias;
        if (local_mod_name.empty()) {
            if (imp.symbols.empty() && !eff_symbols.empty() && imp.module_path.size() >= 2) {
                local_mod_name = imp.module_path[imp.module_path.size() - 2];
            } else if (!imp.module_path.empty()) {
                local_mod_name = imp.module_path.back();
            } else {
                local_mod_name = target_canon;
            }
        }
        cur_scope.module_aliases[local_mod_name] = target_canon;
        cur_scope.module_aliases[target_canon] = target_canon;
        if (!imp.module_path.empty() && eff_symbols.empty()) {
            cur_scope.module_aliases[ModuleRegistry::format_module_path(imp.module_path)] = target_canon;
        } else if (!imp.module_path.empty()) {
            std::vector<std::string> parent_path(imp.module_path.begin(), imp.module_path.end() - 1);
            cur_scope.module_aliases[ModuleRegistry::format_module_path(parent_path)] = target_canon;
        }

        if (imp.wildcard) {
            cur_scope.wildcard_modules.push_back(target_canon);
            if (imp.is_pub) {
                cur_scope.pub_wildcard_modules.push_back(target_canon);
            }
        } else if (imp.is_pub && eff_symbols.empty() && imp.alias.empty()) {
            cur_scope.wildcard_modules.push_back(target_canon);
            cur_scope.pub_wildcard_modules.push_back(target_canon);
        }
        for (const auto& sym : eff_symbols) {
            std::string orig_mod;
            std::string orig_sym;
            std::set<std::string> visited;
            if (!symbol_exists_in_module(target_canon, sym, &orig_mod, &orig_sym, visited)) {
                diags.error(imp.span, "symbol '" + sym + "' not found in module '" + target_canon + "'");
            } else {
                cur_scope.imported_symbols[sym] = {orig_mod, orig_sym};
                if (imp.is_pub) {
                    cur_scope.pub_imported_symbols[sym] = {orig_mod, orig_sym};
                }
            }
        }
    }

    active_import_stack.pop_back();
    module_order.push_back(canonical_name);
    return !diags.has_errors();
}

const FnDecl* SemaContext::find_fn_decl(
    const std::string& current_mod,
    const std::vector<std::string>& path,
    const std::string& name,
    std::string* resolved_mod_out) const {
    auto mod_it = modules.find(current_mod);
    if (mod_it == modules.end()) return nullptr;
    const auto& scope = mod_it->second;

    if (!path.empty()) {
        std::vector<std::string> mod_parts(path.begin(), path.end() - 1);
        const std::string& fn_name = path.back();
        std::string mod_key = ModuleRegistry::format_module_path(mod_parts);

        std::string target_mod;
        auto alias_it = scope.module_aliases.find(mod_key);
        if (alias_it != scope.module_aliases.end()) {
            target_mod = alias_it->second;
        } else if (mod_parts.size() == 1) {
            auto single_it = scope.module_aliases.find(mod_parts[0]);
            if (single_it != scope.module_aliases.end()) target_mod = single_it->second;
        }
        if (target_mod.empty()) return nullptr;
        std::set<std::string> visited;
        return find_fn_in_module(target_mod, fn_name, resolved_mod_out, visited);
    }

    // 1. Current module
    if (auto fit = scope.fn_by_name.find(name); fit != scope.fn_by_name.end()) {
        if (resolved_mod_out) *resolved_mod_out = current_mod;
        return fit->second;
    }
    // 2. Selective imports
    auto sym_it = scope.imported_symbols.find(name);
    if (sym_it != scope.imported_symbols.end()) {
        std::set<std::string> visited;
        if (const FnDecl* fn = find_fn_in_module(sym_it->second.first, sym_it->second.second, resolved_mod_out, visited)) {
            return fn;
        }
    }
    // 3. Wildcard imports
    for (const auto& wmod : scope.wildcard_modules) {
        std::set<std::string> visited;
        if (const FnDecl* fn = find_fn_in_module(wmod, name, resolved_mod_out, visited)) {
            return fn;
        }
    }
    return nullptr;
}

const StructDecl* SemaContext::find_struct_decl(
    const std::string& current_mod,
    const std::string& name,
    std::string* resolved_mod_out) const {
    auto mod_it = modules.find(current_mod);
    if (mod_it == modules.end()) return nullptr;
    const auto& scope = mod_it->second;

    auto pos = name.rfind("::");
    if (pos != std::string::npos) {
        std::string mod_prefix = name.substr(0, pos);
        std::string st_name = name.substr(pos + 2);
        auto alias_it = scope.module_aliases.find(mod_prefix);
        if (alias_it != scope.module_aliases.end()) {
            std::set<std::string> visited;
            return find_struct_in_module(alias_it->second, st_name, resolved_mod_out, visited);
        }
        return nullptr;
    }

    if (auto sit = scope.struct_by_name.find(name); sit != scope.struct_by_name.end()) {
        if (resolved_mod_out) *resolved_mod_out = current_mod;
        return sit->second;
    }
    auto sym_it = scope.imported_symbols.find(name);
    if (sym_it != scope.imported_symbols.end()) {
        std::set<std::string> visited;
        if (const StructDecl* st = find_struct_in_module(sym_it->second.first, sym_it->second.second, resolved_mod_out, visited)) {
            return st;
        }
    }
    for (const auto& wmod : scope.wildcard_modules) {
        std::set<std::string> visited;
        if (const StructDecl* st = find_struct_in_module(wmod, name, resolved_mod_out, visited)) {
            return st;
        }
    }
    return nullptr;
}

std::optional<ConstValue> SemaContext::find_const(
    const std::string& current_mod,
    const std::vector<std::string>& path,
    const std::string& name,
    const GenericEnv& genv,
    const std::vector<std::unordered_map<std::string, LocalVar>>& scopes) const {
    if (path.empty()) {
        for (auto it = scopes.rbegin(); it != scopes.rend(); ++it) {
            auto vit = it->find(name);
            if (vit != it->end()) {
                if (vit->second.is_const) return vit->second.const_val;
                return std::nullopt;
            }
        }
        auto git = genv.const_params.find(name);
        if (git != genv.const_params.end()) return git->second;

        auto c_it = out->constants.find(current_mod + "::" + name);
        if (c_it != out->constants.end()) return c_it->second;

        auto mod_it = modules.find(current_mod);
        if (mod_it != modules.end()) {
            const auto& mscope = mod_it->second;
            auto sym_it = mscope.imported_symbols.find(name);
            if (sym_it != mscope.imported_symbols.end()) {
                std::set<std::string> visited;
                if (auto cv = find_const_in_module(sym_it->second.first, sym_it->second.second, visited)) return cv;
            }
            for (const auto& wmod : mscope.wildcard_modules) {
                std::set<std::string> visited;
                if (auto cv = find_const_in_module(wmod, name, visited)) return cv;
            }
        }
        auto plain_it = out->constants.find(name);
        if (plain_it != out->constants.end()) return plain_it->second;
        return std::nullopt;
    }

    auto mod_it = modules.find(current_mod);
    if (mod_it == modules.end()) return std::nullopt;
    const auto& mscope = mod_it->second;
    std::vector<std::string> mod_parts(path.begin(), path.end() - 1);
    std::string mod_key = ModuleRegistry::format_module_path(mod_parts);
    std::string target_mod;
    auto alias_it = mscope.module_aliases.find(mod_key);
    if (alias_it != mscope.module_aliases.end()) {
        target_mod = alias_it->second;
    } else if (mod_parts.size() == 1) {
        auto single_it = mscope.module_aliases.find(mod_parts[0]);
        if (single_it != mscope.module_aliases.end()) target_mod = single_it->second;
    }
    if (target_mod.empty()) return find_enum_variant_const(current_mod, path, name);
    std::set<std::string> visited;
    if (auto cv = find_const_in_module(target_mod, path.back(), visited)) return cv;
    return find_enum_variant_const(current_mod, path, name);
}

int32_t SemaContext::find_global(const std::string& current_mod, const std::vector<std::string>& path,
                                 const std::string& name) const {
    auto mod_it = modules.find(current_mod);
    if (mod_it == modules.end()) return -1;
    const auto& mscope = mod_it->second;
    if (path.empty()) {
        std::set<std::string> v0;
        if (int32_t g = find_global_in_module(current_mod, name, v0); g >= 0) return g;
        auto sym_it = mscope.imported_symbols.find(name);
        if (sym_it != mscope.imported_symbols.end()) {
            std::set<std::string> visited;
            if (int32_t g = find_global_in_module(sym_it->second.first, sym_it->second.second, visited); g >= 0) return g;
        }
        for (const auto& wmod : mscope.wildcard_modules) {
            std::set<std::string> visited;
            if (int32_t g = find_global_in_module(wmod, name, visited); g >= 0) return g;
        }
        return -1;
    }
    std::vector<std::string> mod_parts(path.begin(), path.end() - 1);
    auto alias_it = mscope.module_aliases.find(ModuleRegistry::format_module_path(mod_parts));
    if (alias_it == mscope.module_aliases.end() && mod_parts.size() == 1) alias_it = mscope.module_aliases.find(mod_parts[0]);
    if (alias_it == mscope.module_aliases.end()) return -1;
    std::set<std::string> visited;
    return find_global_in_module(alias_it->second, path.back(), visited);
}

static std::optional<int64_t> resolve_generic_int_arg(
    const GenericArg& arg,
    const std::string& current_mod,
    const GenericEnv& genv,
    SemaContext& ctx) {
    if (arg.int_arg.has_value()) return *arg.int_arg;
    if (!arg.ident_or_const_name.empty()) {
        auto git = genv.const_params.find(arg.ident_or_const_name);
        if (git != genv.const_params.end()) return git->second.int_val;
        auto cv = ctx.find_const(current_mod, {}, arg.ident_or_const_name, genv, {});
        if (cv && (cv->type.is_integer() || cv->type.is_bool())) return cv->int_val;
    }
    return std::nullopt;
}

Type SemaContext::resolve_type(
    const TypeExpr* texpr,
    const std::string& current_mod,
    const GenericEnv& genv) {
    if (!texpr) return Type::void_type();
    const std::string& n = texpr->name;

    // 1. Check generic type parameters first
    if (texpr->args.empty()) {
        auto git = genv.type_params.find(n);
        if (git != genv.type_params.end()) return git->second;
    }

    // 2. Built-in scalars
    if (n == "void") return Type::void_type();
    if (n == "bool") return Type::bool_type();
    if (n == "i32" || n == "int") return Type::i32();
    if (n == "u32" || n == "uint") return Type::u32();
    if (n == "i64") return Type::i64();
    if (n == "u64") return Type::u64();
    if (n == "f32" || n == "float") return Type::f32();
    if (n == "f64" || n == "double") return Type::f64();
    if (n == "df32") return Type::df32();

    // 3. Built-in vector shorthands
    if (n == "vec2f") return Type::vec(ScalarKind::F32, 2);
    if (n == "vec3f") return Type::vec(ScalarKind::F32, 3);
    if (n == "vec4f") return Type::vec(ScalarKind::F32, 4);
    if (n == "vec2d") return Type::vec(ScalarKind::F64, 2);
    if (n == "vec3d") return Type::vec(ScalarKind::F64, 3);
    if (n == "vec4d") return Type::vec(ScalarKind::F64, 4);
    if (n == "vec2i" || n == "ivec2") return Type::vec(ScalarKind::I32, 2);
    if (n == "vec3i" || n == "ivec3") return Type::vec(ScalarKind::I32, 3);
    if (n == "vec4i" || n == "ivec4") return Type::vec(ScalarKind::I32, 4);
    if (n == "vec2u" || n == "uvec2") return Type::vec(ScalarKind::U32, 2);
    if (n == "vec3u" || n == "uvec3") return Type::vec(ScalarKind::U32, 3);
    if (n == "vec4u" || n == "uvec4") return Type::vec(ScalarKind::U32, 4);

    if (n == "vec2" || n == "vec3" || n == "vec4") {
        uint32_t lanes = static_cast<uint32_t>(n.back() - '0');
        ScalarKind sk = ScalarKind::F32;
        if (!texpr->args.empty() && texpr->args[0].type_arg) {
            Type elem = resolve_type(texpr->args[0].type_arg.get(), current_mod, genv);
            if (!elem.is_scalar()) {
                diags.error(texpr->span, "vector element type must be a scalar");
                return Type::vec(ScalarKind::F32, lanes);
            }
            sk = elem.scalar;
        }
        return Type::vec(sk, lanes);
    }

    if (n == "vec") {
        if (texpr->args.size() != 2 || !texpr->args[0].type_arg) {
            diags.error(texpr->span, "'vec<T, D>' requires a scalar type T and dimension D (1..4)");
            return Type::vec(ScalarKind::F32, 3);
        }
        Type elem = resolve_type(texpr->args[0].type_arg.get(), current_mod, genv);
        auto dim_opt = resolve_generic_int_arg(texpr->args[1], current_mod, genv, *this);
        if (!dim_opt || *dim_opt < 1 || *dim_opt > 4) {
            diags.error(texpr->span, "'vec<T, D>' dimension D must be a compile-time integer in 1..4");
            return Type::vec(elem.scalar, 3);
        }
        return Type::vec(elem.scalar, static_cast<uint32_t>(*dim_opt));
    }

    if (n == "mat2f") return Type::mat(ScalarKind::F32, 2, 2);
    if (n == "mat3f") return Type::mat(ScalarKind::F32, 3, 3);
    if (n == "mat4f") return Type::mat(ScalarKind::F32, 4, 4);
    if (n == "mat2d") return Type::mat(ScalarKind::F64, 2, 2);
    if (n == "mat3d") return Type::mat(ScalarKind::F64, 3, 3);
    if (n == "mat4d") return Type::mat(ScalarKind::F64, 4, 4);

    if (n == "mat2" || n == "mat3" || n == "mat4") {
        uint32_t dim = static_cast<uint32_t>(n.back() - '0');
        ScalarKind sk = ScalarKind::F32;
        if (!texpr->args.empty() && texpr->args[0].type_arg) {
            Type elem = resolve_type(texpr->args[0].type_arg.get(), current_mod, genv);
            if (!elem.is_scalar()) {
                diags.error(texpr->span, "matrix element type must be a scalar");
                return Type::mat(ScalarKind::F32, dim, dim);
            }
            sk = elem.scalar;
        }
        return Type::mat(sk, dim, dim);
    }

    if (n == "mat") {
        if ((texpr->args.size() != 2 && texpr->args.size() != 3) || !texpr->args[0].type_arg) {
            diags.error(texpr->span, "'mat<T, C, R>' requires a scalar type T and dimensions");
            return Type::mat(ScalarKind::F32, 3, 3);
        }
        Type elem = resolve_type(texpr->args[0].type_arg.get(), current_mod, genv);
        auto cols_opt = resolve_generic_int_arg(texpr->args[1], current_mod, genv, *this);
        auto rows_opt = (texpr->args.size() == 3)
                            ? resolve_generic_int_arg(texpr->args[2], current_mod, genv, *this)
                            : cols_opt;
        if (!cols_opt || *cols_opt < 2 || *cols_opt > 4 || !rows_opt || *rows_opt < 2 || *rows_opt > 4) {
            diags.error(texpr->span, "matrix dimensions must be compile-time integers in 2..4");
            return Type::mat(elem.scalar, 3, 3);
        }
        return Type::mat(elem.scalar, static_cast<uint32_t>(*cols_opt), static_cast<uint32_t>(*rows_opt));
    }

    // 4. Fixed array: `array<T, N>`
    if (n == "array") {
        if (texpr->args.size() != 2 || !texpr->args[0].type_arg) {
            diags.error(texpr->span, "'array<T, N>' requires element type T and length N");
            return Type::array_of(Type::f32(), 1);
        }
        Type elem = resolve_type(texpr->args[0].type_arg.get(), current_mod, genv);
        validate_ray_query_type_context(elem, "an array element", texpr->span, diags);
        auto len_opt = resolve_generic_int_arg(texpr->args[1], current_mod, genv, *this);
        constexpr int64_t kMaxFixedArrayLen = 65536;
        if (!len_opt || *len_opt <= 0 || *len_opt > kMaxFixedArrayLen) {
            diags.error(texpr->span, "'array<T, N>' length N must be in 1..65536");
            return Type::array_of(elem, 1);
        }
        return Type::array_of(elem, static_cast<uint32_t>(*len_opt));
    }

    // 5. Execution domain: `grid<D>` or `grid1d`, `grid2d`, `grid3d`
    if (n == "grid" || n == "grid1d" || n == "grid2d" || n == "grid3d") {
        uint32_t dim = 2;
        if (n == "grid1d") dim = 1;
        else if (n == "grid2d") dim = 2;
        else if (n == "grid3d") dim = 3;
        else if (!texpr->args.empty()) {
            auto d_opt = resolve_generic_int_arg(texpr->args[0], current_mod, genv, *this);
            if (!d_opt || *d_opt < 1 || *d_opt > 3) {
                diags.error(texpr->span, "'grid<D>' dimension D must be 1, 2, or 3");
            } else {
                dim = static_cast<uint32_t>(*d_opt);
            }
        }
        return Type::grid(dim);
    }

    // 6. Stencils: `stencil<T, D[, R]>`, `stencil1d<T[, R]>`, `stencil2d<T[, R]>`, `stencil3d<T[, R]>`
    if (n == "stencil" || n == "stencil1d" || n == "stencil2d" || n == "stencil3d") {
        if (texpr->args.empty() || !texpr->args[0].type_arg) {
            diags.error(texpr->span, "'" + n + "' requires an element type parameter");
            return Type::stencil(Type::f32(), 2, -1);
        }
        Type elem = resolve_type(texpr->args[0].type_arg.get(), current_mod, genv);
        uint32_t dim = 2;
        int32_t radius = -1;
        size_t rad_idx = 1;
        if (n == "stencil") {
            if (texpr->args.size() < 2) {
                diags.error(texpr->span, "'stencil<T, D[, R]>' requires dimension D (1..3)");
                return Type::stencil(elem, 2, -1);
            }
            auto d_opt = resolve_generic_int_arg(texpr->args[1], current_mod, genv, *this);
            if (!d_opt || *d_opt < 1 || *d_opt > 3) {
                diags.error(texpr->span, "stencil dimension D must be 1, 2, or 3");
            } else {
                dim = static_cast<uint32_t>(*d_opt);
            }
            rad_idx = 2;
        } else {
            dim = static_cast<uint32_t>(n[7] - '0');
        }
        if (texpr->args.size() > rad_idx) {
            auto r_opt = resolve_generic_int_arg(texpr->args[rad_idx], current_mod, genv, *this);
            if (!r_opt || *r_opt < -1) {
                diags.error(texpr->span, "stencil radius R must be a non-negative compile-time integer");
            } else {
                radius = static_cast<int32_t>(*r_opt);
            }
        }
        return Type::stencil(elem, dim, radius);
    }

    // 7. Stores: `store<T, D>`, `read_store<T, D>`, `write_store<T, D>`, `rw_store<T, D>`, etc.
    if (n == "store" || n == "read_store" || n == "write_store" || n == "rw_store" ||
        n == "rstore" || n == "wstore" ||
        n == "store1d" || n == "store2d" || n == "store3d" ||
        n == "read_store1d" || n == "read_store2d" || n == "read_store3d" ||
        n == "write_store1d" || n == "write_store2d" || n == "write_store3d") {
        AccessMode mode = AccessMode::ReadWrite;
        if (n.rfind("read_", 0) == 0 || n == "rstore") mode = AccessMode::Read;
        else if (n.rfind("write_", 0) == 0 || n == "wstore") mode = AccessMode::Write;

        if (texpr->args.empty() || !texpr->args[0].type_arg) {
            diags.error(texpr->span, "'" + n + "' requires an element type parameter");
            return Type::store(Type::f32(), 2, mode);
        }
        Type elem = resolve_type(texpr->args[0].type_arg.get(), current_mod, genv);
        uint32_t dim = 2;
        if (n.size() >= 2 && n.back() == 'd' && (n[n.size() - 2] >= '1' && n[n.size() - 2] <= '3')) {
            dim = static_cast<uint32_t>(n[n.size() - 2] - '0');
        } else if (texpr->args.size() >= 2) {
            auto d_opt = resolve_generic_int_arg(texpr->args[1], current_mod, genv, *this);
            if (!d_opt || *d_opt < 1 || *d_opt > 3) {
                diags.error(texpr->span, "store dimension D must be 1, 2, or 3");
            } else {
                dim = static_cast<uint32_t>(*d_opt);
            }
        } else {
            dim = 1; // `store<T>` defaults to 1D if D omitted
        }
        return Type::store(elem, dim, mode);
    }

    // 8. Images & Samplers. A texel is f32 or u32, or a vector of either
    // (vec4<f32> when not given); a shadow sampler's is its comparison, f32.
    auto texel_arg = [&]() {
        Type elem = Type::vec(ScalarKind::F32, 4);
        if (!texpr->args.empty() && texpr->args[0].type_arg) {
            elem = resolve_type(texpr->args[0].type_arg.get(), current_mod, genv);
        }
        if (!(elem.is_scalar() || elem.is_vector()) ||
            (elem.scalar != ScalarKind::F32 && elem.scalar != ScalarKind::U32)) {
            diags.error(texpr->span, "'" + n + "' texel must be f32, u32 or a vector of either");
            elem = Type::vec(ScalarKind::F32, 4);
        }
        return elem;
    };
    if (n == "image" || n == "image1d" || n == "image2d" || n == "image3d" || n == "image2d_array" ||
        n == "read_image2d" || n == "write_image2d") {
        AccessMode mode = AccessMode::ReadWrite;
        if (n.rfind("read_", 0) == 0) mode = AccessMode::Read;
        else if (n.rfind("write_", 0) == 0) mode = AccessMode::Write;
        Type elem = texel_arg();
        uint32_t dim = 2;
        if (n.find("1d") != std::string::npos) dim = 1;
        else if (n.find("3d") != std::string::npos) dim = 3;
        else if (n == "image" && texpr->args.size() >= 2) {
            auto d_opt = resolve_generic_int_arg(texpr->args[1], current_mod, genv, *this);
            if (d_opt && *d_opt >= 1 && *d_opt <= 3) dim = static_cast<uint32_t>(*d_opt);
        }
        return Type::image(elem, dim, mode, n == "image2d_array" ? Type::kImageArrayed : 0);
    }

    // Buffers at descriptors: uniform<T> holds one T (std140), buffer<T> /
    // read_buffer<T> an array of T (std430).
    if (n == "uniform" || n == "buffer" || n == "read_buffer") {
        Type elem = Type::f32();
        if (texpr->args.size() == 1 && texpr->args[0].type_arg) {
            elem = resolve_type(texpr->args[0].type_arg.get(), current_mod, genv);
        } else {
            diags.error(texpr->span, "'" + n + "<T>' takes one type");
        }
        const bool wide_ok = n != "uniform" && (elem.is_i64() || elem.is_u64());
        if (!(elem.is_scalar() || elem.is_vector() || elem.is_struct()) || (elem.is_64bit() && !wide_ok) || elem.is_bool()) {
            diags.error(texpr->span, "'" + n + "' holds a struct, or 32-bit scalars or vectors" +
                                     (n == "uniform" ? "" : ", or 'i64' or 'u64'"));
        }
        if (n == "uniform") return Type::block(TypeKind::Uniform, elem, AccessMode::Read);
        return Type::block(TypeKind::Buffer, elem, n == "buffer" ? AccessMode::ReadWrite : AccessMode::Read);
    }

    // A sampler on its own, which a texture<...> is sampled through.
    if (n == "sampler") return Type::sampler(Type::f32(), 0, Type::kSamplerOnly);
    // texture*: the same shapes as sampler*, sampled through a separate sampler.
    bool separate = n.rfind("texture", 0) == 0;
    std::string sn = separate ? "sampler" + n.substr(7) : n;
    if (sn.rfind("sampler", 0) == 0) {
        uint8_t sep = separate ? Type::kImageSeparate : 0;
        static const struct { const char* name; uint32_t dim; uint8_t flags; } kSamplers[] = {
            {"sampler1d", 1, 0},
            {"sampler2d", 2, 0},
            {"sampler2d_ms", 2, Type::kImageMultisampled},
            {"sampler3d", 3, 0},
            {"sampler_cube", 3, Type::kImageCube},
            {"sampler2d_array", 2, Type::kImageArrayed},
            {"sampler_cube_array", 3, Type::kImageCube | Type::kImageArrayed},
            {"sampler2d_shadow", 2, Type::kImageShadow},
            {"sampler2d_array_shadow", 2, Type::kImageShadow | Type::kImageArrayed},
            {"sampler_cube_shadow", 3, Type::kImageShadow | Type::kImageCube},
        };
        for (const auto& s : kSamplers) {
            if (sn != s.name) continue;
            if (s.flags & Type::kImageShadow) {
                if (!texpr->args.empty()) diags.error(texpr->span, "'" + n + "' takes no texel type: it compares to an f32");
                return Type::sampler(Type::f32(), s.dim, s.flags | sep);
            }
            return Type::sampler(texel_arg(), s.dim, s.flags | sep);
        }
    }

    // 9. User-defined or imported Enum / Newtype / Struct (possibly generic)
    if (auto nt_or_enum = resolve_enum_or_newtype_type(texpr, current_mod)) {
        return *nt_or_enum;
    }
    std::string st_mod;
    const StructDecl* sdecl = find_struct_decl(current_mod, n, &st_mod);
    if (sdecl) {
        GenericEnv st_env;
        // Named by its module (but the root's), so two modules' structs of
        // one name stay two types.
        std::string mangled = st_mod == out->module_name ? sdecl->name : st_mod + "::" + sdecl->name;
        if (!sdecl->generic_params.empty()) {
            if (texpr->args.size() > sdecl->generic_params.size()) {
                diags.error(texpr->span, "too many generic arguments for struct '" + sdecl->name + "'");
                return Type::void_type();
            }
            mangled += "<";
            for (size_t i = 0; i < sdecl->generic_params.size(); ++i) {
                if (i > 0) mangled += ",";
                const auto& gp = sdecl->generic_params[i];
                if (gp.is_const) {
                    int64_t val = 0;
                    if (i < texpr->args.size()) {
                        auto vopt = resolve_generic_int_arg(texpr->args[i], current_mod, genv, *this);
                        if (!vopt) {
                            diags.error(texpr->span, "expected compile-time integer for generic parameter '" + gp.name + "'");
                        } else {
                            val = *vopt;
                        }
                    } else if (gp.default_int.has_value()) {
                        val = *gp.default_int;
                    } else {
                        diags.error(texpr->span, "missing generic argument for '" + gp.name + "'");
                    }
                    ConstValue cv;
                    cv.type = Type::i32();
                    cv.int_val = val;
                    st_env.const_params[gp.name] = cv;
                    mangled += std::to_string(val);
                } else {
                    Type targ = Type::f32();
                    if (i < texpr->args.size() && texpr->args[i].type_arg) {
                        targ = resolve_type(texpr->args[i].type_arg.get(), current_mod, genv);
                    } else if (gp.default_type) {
                        targ = resolve_type(gp.default_type.get(), st_mod, st_env);
                    } else {
                        diags.error(texpr->span, "missing generic type argument for '" + gp.name + "'");
                    }
                    st_env.type_params[gp.name] = targ;
                    mangled += targ.to_string();
                }
            }
            mangled += ">";
        }
        if (const StructDef* existing = out->types.find_struct(mangled)) {
            return Type::make_struct(existing->id, existing->name);
        }
        StructDef def;
        def.name = mangled;
        for (const auto& fdecl : sdecl->fields) {
            StructField sf{fdecl.name, resolve_type(fdecl.type.get(), st_mod, st_env)};
            validate_ray_query_type_context(sf.type, "a struct field", fdecl.span, diags);
            def.fields.push_back(std::move(sf));
        }
        uint32_t id = out->types.register_struct(std::move(def));
        return Type::make_struct(id, mangled);
    }

    diags.error(texpr->span, "unknown type '" + n + "'");
    return Type::void_type();
}

} // namespace detail

std::unique_ptr<CheckedModule> check_module(
    const ModuleAst& root_ast,
    ModuleRegistry& registry,
    DiagnosticBag& diags,
    const std::filesystem::path& root_dir,
    std::string_view entry_name,
    const std::unordered_map<std::string, ConstValue>* knob_overrides,
    bool runtime_knobs,
    uint32_t telemetry_slots,
    std::span<const std::string> entry_names) {
    detail::SemaContext ctx(registry, diags, root_dir, runtime_knobs);
    ctx.out->telemetry_slots = telemetry_slots;
    std::string root_name = !root_ast.module_name.empty() ? root_ast.module_name : "root";
    ctx.out->module_name = root_name;

    ctx.load_and_index_module(root_ast, root_name, root_dir);
    if (diags.has_errors()) return std::move(ctx.out);

    // Evaluate module-level constants and non-generic structs in dependency order
    detail::GenericEnv empty_env;
    std::vector<std::pair<std::string, ConstValue>> cached_consts;
    for (const auto& mod_name : ctx.module_order) {
        const auto& mod_scope = ctx.modules[mod_name];
        const ModuleAst* ast = mod_scope.ast;
        if (!ast) continue;

        const bool can_use_const_cache = !mod_scope.has_transitive_knob && ast->enums.empty() && ast->newtypes.empty();
        if (can_use_const_cache && detail::lookup_cached_module_consts(ast, cached_consts)) {
            for (const auto& [cname, cv] : cached_consts) {
                ctx.out->constants[mod_name + "::" + cname] = cv;
                if (mod_name == root_name) {
                    ctx.out->constants[cname] = cv;
                }
            }
            ctx.evaluate_module_enums(mod_name, root_name);
        } else {
            cached_consts.clear();
            bool store_consts = can_use_const_cache && !ast->consts.empty();
            auto apply_const_decl = [&](const ConstDecl& const_decl, bool emit_err) -> bool {
                auto cv_opt = ctx.eval_const_expr(const_decl.value.get(), mod_name, empty_env, {});
                if (!cv_opt) {
                    if (emit_err) {
                        diags.error(const_decl.span, "constant '" + const_decl.name + "' initializer must be a compile-time constant expression");
                        store_consts = false;
                    }
                    return false;
                }
                ConstValue cv = *cv_opt;
                if (const_decl.type) {
                    Type expected = ctx.resolve_type(const_decl.type.get(), mod_name, empty_env);
                    cv = detail::convert_const_value(cv, expected, ctx.out->types);
                }
                if (const_decl.is_knob && knob_overrides) {
                    auto oit = knob_overrides->find(mod_name + "::" + const_decl.name);
                    if (oit == knob_overrides->end()) oit = knob_overrides->find(const_decl.name);
                    if (oit != knob_overrides->end()) {
                        cv = detail::convert_const_value(oit->second, cv.type, ctx.out->types);
                    }
                }
                if (cv.type.is_enum() || cv.type.is_newtype()) store_consts = false;
                ctx.out->constants[mod_name + "::" + const_decl.name] = cv;
                if (mod_name == root_name) {
                    ctx.out->constants[const_decl.name] = cv;
                }
                if (store_consts) cached_consts.emplace_back(const_decl.name, cv);
                return true;
            };
            std::vector<size_t> deferred_consts;
            for (size_t ci = 0; ci < ast->consts.size(); ++ci) {
                if (!apply_const_decl(ast->consts[ci], false)) deferred_consts.push_back(ci);
            }
            ctx.evaluate_module_enums(mod_name, root_name);
            bool progress = true;
            while (!deferred_consts.empty() && progress) {
                progress = false;
                std::vector<size_t> next_deferred;
                for (size_t ci : deferred_consts) {
                    if (apply_const_decl(ast->consts[ci], false)) progress = true;
                    else next_deferred.push_back(ci);
                }
                deferred_consts = std::move(next_deferred);
            }
            for (size_t ci : deferred_consts) {
                apply_const_decl(ast->consts[ci], true);
            }
            if (store_consts) {
                detail::store_cached_module_consts(ast, std::move(cached_consts));
            }
        }

        for (const auto& ntdecl : ast->newtypes) {
            TypeExpr te;
            te.span = ntdecl.span;
            te.name = ntdecl.name;
            ctx.resolve_type(&te, mod_name, empty_env);
        }
        for (const auto& sdecl : ast->structs) {
            if (!sdecl.generic_params.empty()) continue; // Instantiated on demand
            TypeExpr te;
            te.span = sdecl.span;
            te.name = sdecl.name;
            ctx.resolve_type(&te, mod_name, empty_env);
        }
    }
    ctx.init_knobs_layout();
    ctx.collect_exported_constants(root_name);
    ctx.collect_exported_enums(root_name);

    ctx.resolve_globals();

    const bool has_filter = !entry_name.empty() || !entry_names.empty();
    auto wants_entry = [&](std::string_view n) {
        return (!entry_name.empty() && n == entry_name) ||
               std::find(entry_names.begin(), entry_names.end(), n) != entry_names.end();
    };
    std::set<std::string> seen_fns;
    for (const auto& fn : root_ast.functions) {
        if (fn.is_pub && !fn.is_entry_kernel() && fn.generic_params.empty()) {
            ctx.out->exported_functions.push_back(fn.name);
        }
        if (has_filter && !wants_entry(fn.name)) continue;
        if (!fn.generic_params.empty()) {
            if (fn.is_entry_kernel() || has_filter) {
                diags.error(fn.span, "entry kernel '" + fn.name + "' cannot have generic parameters");
            }
            continue;
        }
        seen_fns.insert(fn.name);
        ctx.instantiate_function(fn, root_name, empty_env, fn.span, fn.is_entry_kernel());
    }
    {
        std::set<std::string> visited_fn_mods;
        std::function<void(const std::string&)> collect_reexported_fns = [&](const std::string& mname) {
            if (!visited_fn_mods.insert(mname).second) return;
            auto mit = ctx.modules.find(mname);
            if (mit == ctx.modules.end() || !mit->second.ast) return;
            const auto& mscope = mit->second;
            if (mname != root_name) {
                for (const auto& fn : mscope.ast->functions) {
                    if (!seen_fns.insert(fn.name).second) continue;
                    if (fn.is_pub && !fn.is_entry_kernel() && fn.generic_params.empty()) {
                        ctx.out->exported_functions.push_back(fn.name);
                    }
                    if (has_filter && wants_entry(fn.name) && fn.generic_params.empty()) {
                        ctx.instantiate_function(fn, mname, empty_env, fn.span, fn.is_entry_kernel());
                    }
                }
            }
            for (const auto& [local_sym, target] : mscope.pub_imported_symbols) {
                std::string rmod;
                std::set<std::string> v;
                if (const FnDecl* fn = ctx.find_fn_in_module(target.first, target.second, &rmod, v)) {
                    if (seen_fns.insert(local_sym).second) {
                        if (!fn->is_entry_kernel() && fn->generic_params.empty()) {
                            ctx.out->exported_functions.push_back(local_sym);
                        }
                        if (has_filter && wants_entry(local_sym) && fn->generic_params.empty()) {
                            ctx.instantiate_function(*fn, rmod, empty_env, fn->span, fn->is_entry_kernel());
                        }
                    }
                }
            }
            for (const auto& wmod : mscope.pub_wildcard_modules) {
                collect_reexported_fns(wmod);
            }
        };
        collect_reexported_fns(root_name);
    }

    return std::move(ctx.out);
}

} // namespace brokernel
