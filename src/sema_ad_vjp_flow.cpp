// Control flow in reverse mode: bodies that return from inside a branch,
// branches that merge, and what the reverse pass cannot follow. A shape it
// cannot follow is a diagnostic, never a gradient that leaves it out.
#include "sema_ad_vjp_internal.h"

#include <algorithm>

namespace brokernel::detail {

namespace {

bool contains_return(const Stmt* s) {
    if (!s) return false;
    if (s->kind == Stmt::Kind::Return) return true;
    for (const auto& b : s->body) if (contains_return(b.get())) return true;
    for (const auto& b : s->else_body) if (contains_return(b.get())) return true;
    return false;
}

std::vector<const Stmt*> stmt_ptrs(const std::vector<StmtPtr>& body) {
    std::vector<const Stmt*> out;
    out.reserve(body.size());
    for (const auto& b : body) out.push_back(b.get());
    return out;
}

bool is_discrete(const Type& t) {
    return (t.is_scalar() || t.is_vector()) && (t.is_integer() || t.scalar == ScalarKind::Bool);
}

// Whether evaluating `e` where its branch is not taken could go wrong: a read, a whole-number
// division, or a function that may have one.
bool needs_its_branch(const Expr* e, const CheckedModule& mod) {
    if (!e) return false;
    if (e->kind == Expr::Kind::Index) return true;
    if (e->kind == Expr::Kind::MethodCall && e->lhs && !e->lhs->resolved_type.is_grid()) return true;
    if (e->kind == Expr::Kind::Binary && !e->resolved_type.is_float() &&
        (e->binary_op == BinaryOp::Div || e->binary_op == BinaryOp::Mod)) return true;
    if (e->kind == Expr::Kind::Call && mod.find_function(e->name)) return true;
    for (const Expr* c : {e->cond.get(), e->lhs.get(), e->rhs.get()}) if (needs_its_branch(c, mod)) return true;
    for (const auto& a : e->args) if (needs_its_branch(a.get(), mod)) return true;
    return false;
}

} // namespace

std::string VjpBuilder::module_alias(const std::string& module) const {
    auto it = mod.module_imports.find(module);
    if (it == mod.module_imports.end()) return "";
    return "_vm" + std::to_string(std::distance(mod.module_imports.begin(), it));
}

std::string VjpBuilder::alias_imports(const std::string& code) const {
    std::string out;
    for (const auto& [module, key] : mod.module_imports) {
        const std::string alias = module_alias(module);
        if (code.find(alias + "::") != std::string::npos) out += "import \"" + key + "\" as " + alias + ";\n";
    }
    return out;
}

std::string VjpBuilder::scoped_name(const std::string& module, const std::string& name, const SourceSpan& span) {
    if (module.empty() || module == mod.module_name) {
        if (param_names.count(name)) refuse(span, "'" + name + "' is also the name of a parameter of the kernel");
        return name;
    }
    const std::string alias = module_alias(module);
    if (alias.empty()) refuse(span, "'" + name + "' is in module '" + module + "', which cannot be imported by name");
    return alias + "::" + name;
}

std::string VjpBuilder::callee_name(const Expr* call) {
    const CheckedFunction* f = mod.find_function(call->name);
    if (!f) return call->name; // a builtin
    std::string s = scoped_name(f->module_name, f->source_name, call->span);
    for (size_t i = 0; i < f->generic_args.size(); ++i) s += (i ? ", " : "<") + f->generic_args[i];
    return f->generic_args.empty() ? s : s + ">";
}

std::string VjpBuilder::knob_name(const Expr* e) {
    const size_t at = e->knob_key.rfind("::");
    if (at == std::string::npos) return scoped_name("", e->knob_key, e->span);
    return scoped_name(e->knob_key.substr(0, at), e->knob_key.substr(at + 2), e->span);
}

void VjpBuilder::emit_raw_let(const std::string& name, const Type& t, const Expr* e, const Env& env) {
    const std::string value = emit_raw(e, env);
    if (env.mask_var.empty() || !(t.is_scalar() || t.is_vector()) || !needs_its_branch(e, mod)) {
        fwd << indent << "let " << name << ": " << t.to_string() << " = " << value << ";\n";
        return;
    }
    fwd << indent << "var " << name << ": " << t.to_string() << " = " << vjp_zero_literal(t) << ";\n";
    fwd << indent << "if (" << env.mask_var << ") { " << name << " = " << value << "; }\n";
}

int VjpBuilder::emit_raw_temp(const Type& t, const Expr* e, const Env& env) {
    VjpTapeNode n;
    n.op = VjpTapeNode::Op::Const;
    n.type = t;
    n.name = fresh_temp();
    emit_raw_let(n.name, t, e, env);
    return push_node(std::move(n));
}

void VjpBuilder::refuse(const SourceSpan& span, const std::string& what) {
    if (!failed) diags.error(span, "compile_vjp: " + what);
    failed = true;
}

std::optional<bool> VjpBuilder::eval_const_bool(const Expr* e, const std::unordered_map<std::string, int64_t>& env) {
    if (!e) return std::nullopt;
    if (e->kind == Expr::Kind::BoolLit) return e->bool_val;
    if (e->kind == Expr::Kind::Unary && e->unary_op == UnaryOp::Not) {
        auto v = eval_const_bool(e->lhs.get(), env);
        return v ? std::optional<bool>(!*v) : std::nullopt;
    }
    if (e->kind != Expr::Kind::Binary) return std::nullopt;
    if (e->binary_op == BinaryOp::LogAnd || e->binary_op == BinaryOp::LogOr) {
        const bool decides = e->binary_op == BinaryOp::LogOr;
        auto l = eval_const_bool(e->lhs.get(), env);
        auto r = eval_const_bool(e->rhs.get(), env);
        if ((l && *l == decides) || (r && *r == decides)) return decides;
        if (l && r) return !decides;
        return std::nullopt;
    }
    auto l = eval_const_int(e->lhs.get(), env);
    auto r = eval_const_int(e->rhs.get(), env);
    if (!l || !r) return std::nullopt;
    switch (e->binary_op) {
        case BinaryOp::Eq: return *l == *r;
        case BinaryOp::Ne: return *l != *r;
        case BinaryOp::Lt: return *l < *r;
        case BinaryOp::Le: return *l <= *r;
        case BinaryOp::Gt: return *l > *r;
        case BinaryOp::Ge: return *l >= *r;
        default: return std::nullopt;
    }
}

bool VjpBuilder::fn_reads_diff_knob(const std::string& name) {
    if (diff_knobs.empty()) return false;
    if (auto it = fn_knob_memo.find(name); it != fn_knob_memo.end()) return it->second;
    fn_knob_memo[name] = false; // a cycle adds nothing
    const CheckedFunction* f = mod.find_function(name);
    if (!f) return false;
    const Env none{};
    std::vector<const Stmt*> todo = stmt_ptrs(f->body);
    bool reads = false;
    while (!todo.empty() && !reads) {
        const Stmt* s = todo.back();
        todo.pop_back();
        if (!s) continue;
        for (const Expr* e : {s->init_expr.get(), s->assign_target.get(), s->assign_value.get(), s->cond.get(),
                              s->range_start.get(), s->range_end.get(), s->range_step.get(), s->expr.get()}) {
            if (reads_active(e, none)) reads = true;
        }
        for (const auto& b : s->body) todo.push_back(b.get());
        for (const auto& b : s->else_body) todo.push_back(b.get());
        todo.push_back(s->for_init.get());
        todo.push_back(s->for_step.get());
    }
    fn_knob_memo[name] = reads;
    return reads;
}

bool VjpBuilder::reads_active(const Expr* e, const Env& env) {
    if (!e || is_discrete(e->resolved_type)) return false; // whole numbers and tests have no derivative
    if (!e->knob_key.empty()) return diff_knobs.count(e->knob_key) != 0;
    if (e->kind == Expr::Kind::Ident) {
        if (auto it = env.diff_vars.find(e->name); it != env.diff_vars.end()) {
            return it->second >= 0 && tape[static_cast<size_t>(it->second)].active;
        }
        auto rit = env.raw_vars.find(e->name);
        return diff_stores.count(rit != env.raw_vars.end() ? rit->second : e->name) != 0;
    }
    if (e->kind == Expr::Kind::Call && fn_reads_diff_knob(e->name)) return true;
    if (reads_active(e->lhs.get(), env) || reads_active(e->rhs.get(), env)) return true;
    for (const auto& a : e->args) if (reads_active(a.get(), env)) return true;
    for (const auto& f : e->fields) if (reads_active(f.value.get(), env)) return true;
    return false;
}

// Names are kept in one map a function, so one declared inside a scope that hides an outer one is refused.
bool VjpBuilder::open_scope(const std::vector<StmtPtr>& body, const Env& env) {
    for (const auto& s : body) {
        if (!s || (s->kind != Stmt::Kind::Let && s->kind != Stmt::Kind::Var)) continue;
        if (env.diff_vars.count(s->var_name) || env.raw_vars.count(s->var_name)) {
            refuse(s->span, "'" + s->var_name + "' hides a variable of the same name outside its block");
            return false;
        }
    }
    return true;
}

void VjpBuilder::close_scope(const std::vector<StmtPtr>& body, Env& env) {
    for (const auto& s : body) {
        if (!s || (s->kind != Stmt::Kind::Let && s->kind != Stmt::Kind::Var)) continue;
        env.diff_vars.erase(s->var_name);
        env.raw_vars.erase(s->var_name);
        env.raw_var_types.erase(s->var_name);
        env.const_ints.erase(s->var_name);
    }
}

VjpBuilder::Branches VjpBuilder::open_branches(const Expr* cond, const Env& env) {
    Branches br;
    br.cond = fresh_cond();
    emit_raw_let(br.cond, Type::bool_type(), cond, env);
    const std::string then_mask = env.mask_var.empty() ? br.cond : fresh_cond();
    const std::string else_mask = fresh_cond();
    if (!env.mask_var.empty()) {
        fwd << indent << "let " << then_mask << ": bool = " << env.mask_var << " && " << br.cond << ";\n";
        fwd << indent << "let " << else_mask << ": bool = " << env.mask_var << " && !" << br.cond << ";\n";
    } else {
        fwd << indent << "let " << else_mask << ": bool = !" << br.cond << ";\n";
    }
    br.then_env = env;
    br.then_env.mask_var = then_mask;
    br.else_env = env;
    br.else_env.mask_var = else_mask;
    return br;
}

int VjpBuilder::select_node(const std::string& cond, int tid, int eid) {
    const Type vt = tape[static_cast<size_t>(tid)].type;
    VjpTapeNode m;
    m.op = VjpTapeNode::Op::Select;
    m.type = vt;
    m.name = fresh_temp();
    m.aux_name = cond;
    m.args = {tid, eid};
    m.active = tape[static_cast<size_t>(tid)].active || tape[static_cast<size_t>(eid)].active;
    fwd << indent << "let " << m.name << ": " << vt.to_string() << " = " << cond << " ? "
        << tape[static_cast<size_t>(tid)].name << " : " << tape[static_cast<size_t>(eid)].name << ";\n";
    return push_node(std::move(m));
}

// What a branch assigned, after it: each variable by the condition, in name order.
void VjpBuilder::merge_branches(const Branches& br, Env& env, const SourceSpan& span) {
    std::vector<std::string> names;
    for (const auto& kv : env.diff_vars) names.push_back(kv.first);
    std::sort(names.begin(), names.end());
    for (const std::string& v : names) {
        int& id = env.diff_vars[v];
        const int tid = br.then_env.diff_vars.at(v), eid = br.else_env.diff_vars.at(v);
        if (tid != id || eid != id) id = select_node(br.cond, tid, eid);
    }
    names.clear();
    for (const auto& kv : env.raw_vars) names.push_back(kv.first);
    std::sort(names.begin(), names.end());
    for (const std::string& v : names) {
        const std::string& t = br.then_env.raw_vars.at(v);
        const std::string& e = br.else_env.raw_vars.at(v);
        if (t == env.raw_vars[v] && e == env.raw_vars[v]) continue;
        auto ty = br.then_env.raw_var_types.find(v);
        if (ty == br.then_env.raw_var_types.end() || !is_discrete(ty->second)) {
            refuse(span, "'" + v + "' is assigned in a branch, and only numbers and vectors can be");
            return;
        }
        const Type type = ty->second;
        const std::string tmp = temp_prefix + "l" + std::to_string(next_id++);
        fwd << indent << "let " << tmp << ": " << type.to_string() << " = " << br.cond << " ? " << t << " : " << e << ";\n";
        env.raw_vars[v] = tmp;
        env.raw_var_types[v] = type;
        env.const_ints.erase(v);
    }
}

void VjpBuilder::lower_if(const Stmt* s, Env& env, bool top_level_kernel) {
    if (auto taken = eval_const_bool(s->cond.get(), env.const_ints)) {
        const auto& body = *taken ? s->body : s->else_body;
        if (!open_scope(body, env)) return;
        for (const auto& b : body) lower_stmt(b.get(), env, top_level_kernel);
        close_scope(body, env);
        return;
    }
    if (!open_scope(s->body, env) || !open_scope(s->else_body, env)) return;
    Branches br = open_branches(s->cond.get(), env);
    for (const auto& b : s->body) lower_stmt(b.get(), br.then_env, false);
    for (const auto& b : s->else_body) lower_stmt(b.get(), br.else_env, false);
    if (!failed) merge_branches(br, env, s->span);
}

// A function's statements, to the value it returns: -1 when it returns none.
// Where only one side of a branch returns, the other goes on with the
// statements after it, so each path is lowered to its own return.
int VjpBuilder::lower_body(const std::vector<const Stmt*>& stmts, Env& env, bool top_level_kernel) {
    for (size_t i = 0; i < stmts.size() && !failed; ++i) {
        const Stmt* s = stmts[i];
        if (!s) continue;
        auto then_rest = [&](const std::vector<StmtPtr>& head) {
            std::vector<const Stmt*> out = stmt_ptrs(head);
            out.insert(out.end(), stmts.begin() + static_cast<std::ptrdiff_t>(i) + 1, stmts.end());
            return out;
        };
        if (s->kind == Stmt::Kind::Return) {
            if (!s->expr) return -1;
            if (!s->expr->resolved_type.is_float()) {
                refuse(s->span, "a value of type '" + s->expr->resolved_type.to_string() + "' has no gradient here");
                return -1;
            }
            return lower_expr(s->expr.get(), env);
        }
        if (!contains_return(s)) {
            lower_stmt(s, env, top_level_kernel);
            continue;
        }
        if (s->kind == Stmt::Kind::Block) {
            if (!open_scope(s->body, env)) return -1;
            return lower_body(then_rest(s->body), env, top_level_kernel);
        }
        if (s->kind != Stmt::Kind::If) {
            refuse(s->span, "a return from inside a loop is not supported");
            return -1;
        }
        if (auto taken = eval_const_bool(s->cond.get(), env.const_ints)) {
            const auto& body = *taken ? s->body : s->else_body;
            if (!open_scope(body, env)) return -1;
            return lower_body(then_rest(body), env, top_level_kernel);
        }
        // A guard on the kernel itself (`if i >= n { return 0.0; }`) leaves before anything after it is read.
        if (top_level_kernel && env.mask_var.empty() && is_simple_early_return(s) &&
            !reads_active(s->body[0]->expr.get(), env)) {
            fwd << indent << "if (" << emit_raw(s->cond.get(), env) << ") { return; }\n";
            continue;
        }
        if (!open_scope(s->body, env) || !open_scope(s->else_body, env)) return -1;
        Branches br = open_branches(s->cond.get(), env);
        const int a = lower_body(then_rest(s->body), br.then_env, false);
        const int b = lower_body(then_rest(s->else_body), br.else_env, false);
        if (failed || (a < 0 && b < 0)) return -1;
        if (a < 0 || b < 0) {
            refuse(s->span, "a value is returned on one side of this branch only");
            return -1;
        }
        return select_node(br.cond, a, b);
    }
    return -1;
}

} // namespace brokernel::detail
