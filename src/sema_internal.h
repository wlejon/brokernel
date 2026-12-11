#pragma once
// Internal shared structures for brokernel semantic analysis (src/sema.cpp & src/sema_check.cpp).
#include "brokernel/sema.h"
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>
namespace brokernel::detail {
struct GenericEnv {
    std::unordered_map<std::string, Type> type_params;
    std::unordered_map<std::string, ConstValue> const_params;
};
struct ModuleScope {
    std::string name;
    const ModuleAst* ast = nullptr;
    bool has_transitive_knob = false;
    std::unordered_map<std::string, const FnDecl*> fn_by_name;
    std::unordered_map<std::string, const StructDecl*> struct_by_name;
    std::unordered_map<std::string, const EnumDecl*> enum_by_name;
    std::unordered_map<std::string, const NewtypeDecl*> newtype_by_name;
    std::unordered_map<std::string, const ConstDecl*> const_by_name;
    std::unordered_map<std::string, const BindingDecl*> binding_by_name;
    std::unordered_map<std::string, std::string> module_aliases; // alias -> canonical module name
    std::unordered_map<std::string, std::pair<std::string, std::string>> imported_symbols; // local -> (mod, sym)
    std::vector<std::string> wildcard_modules;
    std::unordered_map<std::string, std::pair<std::string, std::string>> pub_imported_symbols; // local -> (mod, sym)
    std::vector<std::string> pub_wildcard_modules;
};
struct LocalVar {
    std::string name;
    Type type;
    bool is_mutable = false;
    bool is_const = false;
    bool is_shared = false;
    ConstValue const_val{};
    int param_index = -1; // >= 0 if this refers to a CheckedFunction parameter
    bool float_bits = false;   // its initializer is from an f32's bits (FnCheckState::from_float_bits)
};
struct SemaContext {
    ModuleRegistry& registry;
    DiagnosticBag& diags;
    std::filesystem::path root_dir;
    std::unique_ptr<CheckedModule> out;
    std::unordered_map<std::string, ModuleScope> modules;
    std::vector<std::string> module_order;
    // Instantiation cache: mangled_name -> index in out->functions
    std::unordered_map<std::string, size_t> fn_instances;
    // Active call stack of mangled function names for recursion detection
    std::vector<std::string> active_fn_stack;
    // Active module stack for circular import detection
    std::vector<std::string> active_import_stack;
    // Active newtype stack for cyclic newtype detection
    std::vector<std::string> active_newtype_stack;
    std::unordered_map<std::string, EnumInfo> enum_info_by_key;
    bool runtime_knobs = false;
    std::unordered_map<std::string, uint32_t> knob_index_by_key;
    SemaContext(ModuleRegistry& reg, DiagnosticBag& d, std::filesystem::path dir, bool rt_knobs = false)
        : registry(reg), diags(d), root_dir(std::move(dir)),
          out(std::make_unique<CheckedModule>()), runtime_knobs(rt_knobs) {}
    void init_knobs_layout();
    std::optional<std::string> find_knob_key(const std::string& current_mod,
                                             const std::vector<std::string>& path,
                                             const std::string& name) const;
    bool load_and_index_module(const ModuleAst& ast, const std::string& canonical_name,
                               const std::filesystem::path& file_dir);
    bool symbol_exists_in_module(const std::string& mod_name, const std::string& sym,
                                 std::string* resolved_mod_out, std::string* resolved_sym_out,
                                 std::set<std::string>& visited) const;
    const FnDecl* find_fn_in_module(const std::string& mod_name, const std::string& sym,
                                    std::string* resolved_mod_out, std::set<std::string>& visited) const;
    const StructDecl* find_struct_in_module(const std::string& mod_name, const std::string& sym,
                                            std::string* resolved_mod_out, std::set<std::string>& visited) const;
    std::optional<ConstValue> find_const_in_module(const std::string& mod_name, const std::string& sym,
                                                   std::set<std::string>& visited) const;
    int32_t find_global_in_module(const std::string& mod_name, const std::string& sym,
                                  std::set<std::string>& visited) const;
    const FnDecl* find_fn_decl(const std::string& current_mod,
                               const std::vector<std::string>& path,
                               const std::string& name,
                               std::string* resolved_mod_out) const;
    const StructDecl* find_struct_decl(const std::string& current_mod,
                                       const std::string& name,
                                       std::string* resolved_mod_out) const;
    const EnumDecl* find_enum_in_module(const std::string& mod_name, const std::string& sym,
                                        std::string* resolved_mod_out, std::set<std::string>& visited) const;
    const EnumDecl* find_enum_decl(const std::string& current_mod, const std::string& name,
                                   std::string* resolved_mod_out) const;
    const NewtypeDecl* find_newtype_in_module(const std::string& mod_name, const std::string& sym,
                                              std::string* resolved_mod_out, std::set<std::string>& visited) const;
    const NewtypeDecl* find_newtype_decl(const std::string& current_mod, const std::string& name,
                                         std::string* resolved_mod_out) const;
    std::optional<ConstValue> find_enum_variant_const(const std::string& current_mod,
                                                      const std::vector<std::string>& path,
                                                      const std::string& name) const;
    std::optional<Type> resolve_enum_or_newtype_type(const TypeExpr* texpr, const std::string& current_mod);
    void evaluate_module_enums(const std::string& mod_name, const std::string& root_name);
    void collect_exported_constants(const std::string& root_name);
    void collect_exported_enums(const std::string& root_name);
    std::optional<ConstValue> eval_sizeof_offsetof_query(
        const Expr* e,
        const std::string& current_mod,
        const GenericEnv& genv,
        DiagnosticBag* report_diags);
    std::optional<ConstValue> find_const(const std::string& current_mod,
                                         const std::vector<std::string>& path,
                                         const std::string& name,
                                         const GenericEnv& genv,
                                         const std::vector<std::unordered_map<std::string, LocalVar>>& scopes) const;
    // A module-level resource named from `current_mod`: its index in
    // out->globals, or -1.
    int32_t find_global(const std::string& current_mod, const std::vector<std::string>& path,
                        const std::string& name) const;
    // Every loaded module's resources into out->globals (sema_check.cpp).
    void resolve_globals();
    Type resolve_type(const TypeExpr* texpr, const std::string& current_mod, const GenericEnv& genv);
    std::optional<ConstValue> eval_const_expr(
        const Expr* e,
        const std::string& current_mod,
        const GenericEnv& genv,
        const std::vector<std::unordered_map<std::string, LocalVar>>& scopes);
    std::optional<int64_t> eval_const_int(
        const Expr* e,
        const std::string& current_mod,
        const GenericEnv& genv,
        const std::vector<std::unordered_map<std::string, LocalVar>>& scopes);
    const CheckedFunction* instantiate_function(
        const FnDecl& decl,
        const std::string& decl_mod,
        const GenericEnv& genv,
        const SourceSpan& call_site,
        bool as_entry_kernel);
};
/// Coerces an expression to `target_type` if permitted (e.g. unsuffixed literals or scalar->vector splat).
bool coerce_expr_to_type(Expr* e, const Type& target_type);
/// Checks if `from` can assign to `to` (updating `expr` if `expr` is an unsuffixed literal).
/// `promote_int_literal`: an unsuffixed integer literal may become the float `to` expects.
bool check_assignable(Expr* expr, const Type& to, DiagnosticBag& diags, const SourceSpan& span,
                      bool promote_int_literal = true);
/// An unsuffixed integer literal (optionally signed) rewritten as a float literal where `to`
/// is concretely f32 / f64, or a vector or matrix of them (splatted); false otherwise.
bool promote_int_literal_to_float(Expr* e, const Type& to);
/// `t` names one of `params`' type parameters, itself or in its arguments.
bool type_expr_mentions_generic(const TypeExpr* t, const std::vector<GenericParamDecl>& params);
bool is_unsuffixed_literal(const Expr* e);
ConstValue convert_const_value(const ConstValue& cv, const Type& target, const TypeRegistry& types);
void fold_const_into_expr(Expr* e, const ConstValue& cv);
bool validate_shared_type(const Type& t, const TypeRegistry& types, DiagnosticBag& diags, const SourceSpan& span, const std::string& name);
bool is_ad_diff_type(const Type& t, const TypeRegistry& types);
std::string synthesize_knob_jvp_function(
    SemaContext& ctx,
    const std::string& inst_name,
    const std::string& target_knob_key,
    const Type& knob_type,
    const std::string& knob_suffix);
struct FnCheckState {
    SemaContext& ctx;
    CheckedFunction& fn;
    const GenericEnv& genv;
    std::vector<std::unordered_map<std::string, LocalVar>> scopes;
    int loop_depth = 0;
    void push_scope() { scopes.emplace_back(); }
    void pop_scope() { scopes.pop_back(); }
    LocalVar* lookup_var(const std::string& name) {
        for (auto it = scopes.rbegin(); it != scopes.rend(); ++it) {
            auto vit = it->find(name);
            if (vit != it->end()) return &vit->second;
        }
        return nullptr;
    }
    // The expression or statement being checked: where an f64 it uses is.
    const SourceSpan* site = nullptr;
    struct SiteScope {
        FnCheckState& st;
        const SourceSpan* saved;
        SiteScope(FnCheckState& s, const SourceSpan* span) : st(s), saved(s.site) { if (span) s.site = span; }
        ~SiteScope() { st.site = saved; }
    };
    void note_f64(const SourceSpan* at) {
        fn.uses_f64 = true;
        if (!fn.f64_site) {
            if (at) fn.f64_site = *at;
            else if (site) fn.f64_site = *site;
        }
    }
    void mark_type_usage(const Type& t) {
        if (t.scalar == ScalarKind::F64) { note_f64(nullptr); return; }
        if (t.is_struct() || t.is_array()) {
            auto leaves = ctx.out->types.flatten_scalars(t);
            for (auto sk : leaves) {
                if (sk == ScalarKind::F64) { note_f64(nullptr); return; }
            }
        }
    }
    void ensure_grid_dim(uint32_t min_dim) {
        fn.uses_grid_coords = true;
        if (fn.grid_dim < min_dim) fn.grid_dim = min_dim;
    }
    void require_stage(Stage want, std::string_view what, const SourceSpan& span) {
        auto stage_label = [](Stage s) -> const char* {
            switch (s) {
            case Stage::Vertex: return "@vertex shaders";
            case Stage::Fragment: return "@fragment shaders";
            default: return "compute kernels";
            }
        };
        if (fn.is_entry_kernel) {
            if (fn.stage != want) {
                ctx.diags.error(span, "'" + std::string(what) + "' is only valid in " + stage_label(want));
            }
            return;
        }
        if (fn.required_stage && *fn.required_stage != want) {
            ctx.diags.error(span, "'" + std::string(what) + "' is only valid in " + stage_label(want));
            return;
        }
        fn.required_stage = want;
        fn.stage = want;
    }
    Type check_expr(Expr* e, std::optional<Type> expected = std::nullopt);
    Type check_store_lvalue(Expr* e, bool is_compound);
    void check_stmt(Stmt* s);
    void check_block_stmts(std::vector<StmtPtr>& stmts);
    bool validate_stencil_access(CheckedParam& param, const std::vector<ExprPtr>& offset_args, const SourceSpan& span);
    Type check_builtin_call(Expr* e, std::optional<Type> expected);
    Type check_ad_or_quadrature_call(Expr* e, std::optional<Type> expected);
    Type check_grad_knob_call(Expr* e, std::optional<Type> expected);
    Type check_user_call(Expr* e, const FnDecl& callee_decl, const std::string& callee_mod);
    Type check_method_call(Expr* e);
    Type check_texture_method(Expr* e, const Type& recv_t);   // an image's or a sampler's method
    Type check_ray_query_builtin(Expr* e);
    Type check_ray_query_method(Expr* e);
    // `e` is made from an f32's bits (`bitcast<i32>(x)` or `bitcast<u32>(x)`,
    // through arithmetic, casts and `let`s), seen syntactically.
    bool from_float_bits(const Expr* e);
    // A note on an integer atomic_min / max given a float's bits.
    void note_float_bits_atomic(const Expr* e, const Expr* value, const Type& elem);
};

// Phase 1 language feature helpers (src/sema_lang.cpp)
uint32_t resolve_image_format(const CheckedParam& cp, const Attribute* attr, DiagnosticBag& diags);
Type check_newtype_or_enum_cast(FnCheckState& st, Expr* e);
Type check_newtype_unary(FnCheckState& st, Expr* e, const Type& sub);
std::optional<Type> check_newtype_or_enum_binary(FnCheckState& st, Expr* e, Type lt, Type rt);
std::optional<Type> check_newtype_constructor(FnCheckState& st, Expr* e, const std::string& qname);

// Ray-query helpers (src/sema_rayquery.cpp)
std::optional<Type> resolve_ray_query_type(const TypeExpr* texpr, DiagnosticBag& diags);
void validate_ray_query_local_decl(FnCheckState& st, Stmt* s, const Type& final_t);
void validate_ray_query_type_context(const Type& t, std::string_view where, const SourceSpan& span, DiagnosticBag& diags);
bool classify_accel_struct_param(CheckedParam& cp, CheckedFunction& cfn, DiagnosticBag& diags);
void note_global_resource_use(FnCheckState& st, const CheckedParam& gp, const SourceSpan& span);

} // namespace brokernel::detail
