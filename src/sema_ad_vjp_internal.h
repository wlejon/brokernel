#pragma once
// Internal tape types and reverse-mode pullback emission shared by
// sema_ad_vjp.cpp and sema_ad_vjp_bwd.cpp.

#include "sema_internal.h"
#include "brokernel/brokernel.h"

#include <memory>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace brokernel::detail {

struct VjpDynamicLoop;

struct VjpTapeNode {
    enum class Op : uint8_t {
        Const = 0,
        StoreRead,
        KnobRead,
        UnaryNeg,
        Add, Sub, Mul, Div,
        Select,
        CastFloat,
        VecMake,
        FieldRead,
        Builtin,
        DynamicLoop,  // checkpointed dynamic while / for loop
        LoopOut,      // post-loop output value placeholder
        LoopVarIn,    // loop-carried variable read inside a DynamicLoop body
        LoopOuterRef, // read of an outer diff_var inside a DynamicLoop body
    };
    Op op = Op::Const;
    Type type = Type::f32();
    std::string name;      // temp name `_vtK`
    std::string aux_name;  // store name, builtin name, field/swizzle, or knob key
    int knob_idx = -1;
    int loop_var_idx = -1; // for LoopVarIn / LoopOuterRef
    std::string mask_var;  // active bool guard temp (empty = always true)
    std::vector<int> args; // input tape node ids (or -1 for inactive)
    std::vector<std::string> coord_exprs; // integer coord exprs for StoreRead
    bool active = false;
    std::shared_ptr<VjpDynamicLoop> dyn_loop;
};

struct VjpOutputSeed {
    std::string seed_expr; // `__seed` or `_d_out[c0, ...]`
    int val_id = -1;
    std::string mask_var;
};

struct VjpLoopDiffVar {
    std::string var_name;
    Type type = Type::f32();
    std::string state_var;     // mutable `_lv_<lid>_<m>`
    std::string tape_var;      // checkpoint array `_lt_<lid>_<m>`
    int pre_outer_id = -1;     // outer tape node id before the loop
    int out_outer_id = -1;     // outer LoopOut tape node id after the loop
    int body_in_id = -1;       // LoopVarIn node id inside body_tape
    int body_end_id = -1;      // final body_tape node id at end of iteration
    bool active = true;
};

struct VjpLoopRawVar {
    std::string var_name;
    Type type = Type::i32();
    std::string state_var;     // mutable `_lr_<lid>_<r>`
    std::string tape_var;      // checkpoint array `_ltr_<lid>_<r>`
};

struct VjpDynamicLoop {
    int loop_id = 0;
    std::string count_var;     // `_lcnt_<lid>`
    std::string mask_var;      // outer mask guard (if loop is inside an `if`)
    std::vector<VjpLoopDiffVar> diff_vars;
    std::vector<VjpLoopRawVar> raw_vars;
    std::string body_fwd_code; // single-iteration forward body emitted inside reverse loop
    std::vector<VjpTapeNode> body_tape;
    std::vector<VjpOutputSeed> body_seeds;
};

std::string vjp_fmt_float(double v, ScalarKind sk);
std::string vjp_zero_literal(const Type& t);
void emit_vjp_backward(const std::vector<VjpTapeNode>& tape,
                       const std::vector<VjpOutputSeed>& seeds,
                       const std::vector<const ConstInfo*>& knob_list,
                       std::ostringstream& bwd,
                       bool subgroup_reduce_knobs = true);

class VjpBuilder {
public:
    const CheckedModule& mod;
    DiagnosticBag& diags;
    std::unordered_map<std::string, uint32_t> diff_stores;
    std::unordered_map<std::string, int> diff_knobs;
    std::vector<const ConstInfo*> knob_list;
    std::unordered_map<std::string, std::string> write_store_cotangents;

    std::vector<VjpTapeNode> tape;
    std::vector<VjpOutputSeed> seeds;
    std::ostringstream fwd;
    std::string temp_prefix = "_vt";
    std::string cond_prefix = "_vc";
    std::string indent = "    ";
    int next_id = 0;
    int next_cond = 0;
    int next_inl = 0;
    int next_loop_id = 0;
    uint32_t max_loop_iters = 256;
    bool dynamic_loops = true;
    size_t max_nodes = 400000;
    bool failed = false;

    struct Env {
        std::unordered_map<std::string, std::string> raw_vars;
        std::unordered_map<std::string, Type> raw_var_types;
        std::unordered_map<std::string, int> diff_vars;
        std::unordered_map<std::string, int64_t> const_ints;
        std::set<std::string> call_stack;
        std::string mask_var;
    };

    VjpBuilder(const CheckedModule& m, DiagnosticBag& d) : mod(m), diags(d) {}

    std::string fresh_temp() { return temp_prefix + std::to_string(next_id++); }
    std::string fresh_cond() { return cond_prefix + std::to_string(next_cond++); }
    int push_node(VjpTapeNode n) {
        int id = static_cast<int>(tape.size());
        tape.push_back(std::move(n));
        return id;
    }

    /// Marks what is pushed while it lives as made on `env`'s branch, where an inner branch has not.
    /// Its pullback then runs only when the branch is taken: on the other one a value may have
    /// overflowed, and a cotangent of 0 times infinity is not 0.
    struct OnBranch {
        VjpBuilder& b;
        std::string mask;
        size_t from;
        OnBranch(VjpBuilder& builder, const Env& env) : b(builder), mask(env.mask_var), from(builder.tape.size()) {}
        OnBranch(const OnBranch&) = delete;
        OnBranch& operator=(const OnBranch&) = delete;
        ~OnBranch() {
            if (mask.empty()) return;
            for (size_t i = from; i < b.tape.size(); ++i) {
                if (b.tape[i].mask_var.empty()) b.tape[i].mask_var = mask;
            }
        }
    };

    std::optional<int64_t> eval_const_int(const Expr* e, const std::unordered_map<std::string, int64_t>& env);
    std::string emit_raw(const Expr* e, const Env& env);
    int emit_const_temp(const Type& t, const std::string& expr_str);
    int splat_if_needed(int id, const Type& target_t, const Env& env);
    int inline_user_call(const CheckedFunction* callee, const Expr* call_e, Env& caller_env);
    int lower_expr(const Expr* e, Env& env);
    int lower_node(const Expr* e, Env& env); // lower_expr's, or -1
    bool is_simple_early_return(const Stmt* s);
    void lower_stmt(const Stmt* s, Env& env, bool top_level_kernel);

    // Names as the synthesized source writes them, in whichever module they are (sema_ad_vjp_flow.cpp).
    std::set<std::string> param_names; // the kernel's own, which hide its module's names
    std::string module_alias(const std::string& module) const;
    std::string scoped_name(const std::string& module, const std::string& name, const SourceSpan& span);
    std::string callee_name(const Expr* call);
    std::string knob_name(const Expr* e);
    /// The imports that `code` uses the aliases of.
    std::string alias_imports(const std::string& code) const;
    /// `let name = e`; where a branch not taken could read out of range, only when it is taken.
    void emit_raw_let(const std::string& name, const Type& t, const Expr* e, const Env& env);
    int emit_raw_temp(const Type& t, const Expr* e, const Env& env);

    // Control flow (sema_ad_vjp_flow.cpp).
    struct Branches {
        std::string cond;
        Env then_env, else_env;
    };
    std::unordered_map<std::string, bool> fn_knob_memo;
    void refuse(const SourceSpan& span, const std::string& what);
    std::optional<bool> eval_const_bool(const Expr* e, const std::unordered_map<std::string, int64_t>& env);
    bool fn_reads_diff_knob(const std::string& name);
    /// Whether `e` depends on what is differentiated.
    bool reads_active(const Expr* e, const Env& env);
    bool open_scope(const std::vector<StmtPtr>& body, const Env& env);
    void close_scope(const std::vector<StmtPtr>& body, Env& env);
    Branches open_branches(const Expr* cond, const Env& env);
    int select_node(const std::string& cond, int tid, int eid);
    void merge_branches(const Branches& br, Env& env, const SourceSpan& span);
    void lower_if(const Stmt* s, Env& env, bool top_level_kernel);
    int lower_body(const std::vector<const Stmt*>& stmts, Env& env, bool top_level_kernel);

    void lower_dynamic_loop(const Stmt* s, Env& env);
    void emit_backward(std::ostringstream& bwd, bool subgroup_reduce_knobs);
};

} // namespace brokernel::detail
