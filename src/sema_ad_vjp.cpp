// Reverse-mode automatic differentiation (VJP) for brokernel:
// CompileResult::compile_vjp synthesizes a `@kernel @grid(D)` backward pass
// accumulating dL/d(store) into `rw_store<f32, D>` and optional dL/d(@knob) into
// `rw_store<f32, 1>` via `atomic_add` in a single reverse sweep.
#include "sema_ad_vjp_internal.h"

#include <algorithm>
#include <cmath>
#include <optional>
#include <set>
#include <sstream>
#include <unordered_map>

namespace brokernel::detail {

using TapeNode = VjpTapeNode;
using OutputSeed = VjpOutputSeed;

namespace {
const char* op_token(BinaryOp op) {
    switch (op) {
        case BinaryOp::Add: return "+";
        case BinaryOp::Sub: return "-";
        case BinaryOp::Mul: return "*";
        case BinaryOp::Div: return "/";
        case BinaryOp::Mod: return "%";
        case BinaryOp::BitAnd: return "&";
        case BinaryOp::BitOr: return "|";
        case BinaryOp::BitXor: return "^";
        case BinaryOp::Shl: return "<<";
        case BinaryOp::Shr: return ">>";
        case BinaryOp::Eq: return "==";
        case BinaryOp::Ne: return "!=";
        case BinaryOp::Lt: return "<";
        case BinaryOp::Le: return "<=";
        case BinaryOp::Gt: return ">";
        case BinaryOp::Ge: return ">=";
        case BinaryOp::LogAnd: return "&&";
        case BinaryOp::LogOr: return "||";
    }
    return "+";
}
std::string fmt_float(double v, ScalarKind sk) { return vjp_fmt_float(v, sk); }
std::string zero_literal(const Type& t) { return vjp_zero_literal(t); }
} // namespace

// Evaluate compile-time integer expression (for constant-bound `for` loops).
std::optional<int64_t> VjpBuilder::eval_const_int(const Expr* e, const std::unordered_map<std::string, int64_t>& env) {
        if (!e) return std::nullopt;
        if (e->kind == Expr::Kind::IntLit) return e->int_val;
        if (e->kind == Expr::Kind::Ident) {
            if (auto it = env.find(e->name); it != env.end()) return it->second;
            for (const auto& c : mod.exported_constants) {
                if (!c.is_knob && c.name == e->name && c.type.is_integer()) return c.value.int_val;
            }
            return std::nullopt;
        }
        if (e->kind == Expr::Kind::Unary) {
            auto v = eval_const_int(e->lhs.get(), env);
            if (!v) return std::nullopt;
            if (e->unary_op == UnaryOp::Neg) return -(*v);
            if (e->unary_op == UnaryOp::Pos) return *v;
            return std::nullopt;
        }
        if (e->kind == Expr::Kind::Binary) {
            auto l = eval_const_int(e->lhs.get(), env);
            auto r = eval_const_int(e->rhs.get(), env);
            if (!l || !r) return std::nullopt;
            switch (e->binary_op) {
                case BinaryOp::Add: return *l + *r;
                case BinaryOp::Sub: return *l - *r;
                case BinaryOp::Mul: return *l * *r;
                case BinaryOp::Div: return (*r != 0) ? std::optional<int64_t>(*l / *r) : std::nullopt;
                default: return std::nullopt;
            }
        }
        return std::nullopt;
    }

    // Emit a non-differentiated expression string (for indices, booleans, grid coords, etc.).
    std::string VjpBuilder::emit_raw(const Expr* e, const Env& env) {
        if (!e) return "0";
        if (e->is_runtime_knob) return knob_name(e);
        switch (e->kind) {
            case Expr::Kind::IntLit:
                return std::to_string(e->int_val) + (e->resolved_type.scalar == ScalarKind::U32 ? "u" : "");
            case Expr::Kind::FloatLit:
                return fmt_float(e->float_val, e->resolved_type.scalar);
            case Expr::Kind::BoolLit:
                return e->bool_val ? "true" : "false";
            case Expr::Kind::Ident:
                if (auto it = env.diff_vars.find(e->name); it != env.diff_vars.end()) {
                    return tape[static_cast<size_t>(it->second)].name;
                }
                if (auto it = env.raw_vars.find(e->name); it != env.raw_vars.end()) {
                    return it->second;
                }
                return e->name;
            case Expr::Kind::Path: {
                std::string p;
                for (const auto& seg : e->path) p += seg + "::";
                return p + e->name;
            }
            case Expr::Kind::Unary: {
                const char* op = e->unary_op == UnaryOp::Neg ? "-" :
                                 e->unary_op == UnaryOp::Not ? "!" :
                                 e->unary_op == UnaryOp::BitNot ? "~" : "+";
                return std::string("(") + op + emit_raw(e->lhs.get(), env) + ")";
            }
            case Expr::Kind::Binary: {
                return "(" + emit_raw(e->lhs.get(), env) + " " + op_token(e->binary_op) + " " + emit_raw(e->rhs.get(), env) + ")";
            }
            case Expr::Kind::Select:
                return "(" + emit_raw(e->cond.get(), env) + " ? " + emit_raw(e->lhs.get(), env) + " : " + emit_raw(e->rhs.get(), env) + ")";
            case Expr::Kind::Cast:
                return "(" + emit_raw(e->lhs.get(), env) + " as " + e->resolved_type.to_string() + ")";
            case Expr::Kind::Field:
                return emit_raw(e->lhs.get(), env) + "." + e->name;
            case Expr::Kind::Index: {
                std::string s = emit_raw(e->lhs.get(), env) + "[";
                for (size_t i = 0; i < e->args.size(); ++i) {
                    if (i > 0) s += ", ";
                    s += emit_raw(e->args[i].get(), env);
                }
                return s + "]";
            }
            case Expr::Kind::MethodCall: {
                std::string s = emit_raw(e->lhs.get(), env) + "." + e->name + "(";
                for (size_t i = 0; i < e->args.size(); ++i) {
                    if (i > 0) s += ", ";
                    s += emit_raw(e->args[i].get(), env);
                }
                return s + ")";
            }
            case Expr::Kind::Call: {
                if (e->name == "__splat" && e->args.size() == 1) {
                    return e->resolved_type.to_string() + "(" + emit_raw(e->args[0].get(), env) + ")";
                }
                std::string s = callee_name(e) + "(";
                for (size_t i = 0; i < e->args.size(); ++i) {
                    if (i > 0) s += ", ";
                    s += emit_raw(e->args[i].get(), env);
                }
                return s + ")";
            }
            default:
                refuse(e->span, "this expression is not supported");
                return "0";
        }
    }

    int VjpBuilder::emit_const_temp(const Type& t, const std::string& expr_str) {
        TapeNode n;
        n.op = TapeNode::Op::Const;
        n.type = t;
        n.name = fresh_temp();
        n.active = false;
        fwd << indent << "let " << n.name << ": " << t.to_string() << " = " << expr_str << ";\n";
        return push_node(std::move(n));
    }

    int VjpBuilder::splat_if_needed(int id, const Type& target_t, const Env& env) {
        if (id < 0 || tape[static_cast<size_t>(id)].type == target_t) return id;
        const TapeNode& src = tape[static_cast<size_t>(id)];
        if (src.type.is_scalar() && target_t.is_vector()) {
            TapeNode n;
            n.op = TapeNode::Op::VecMake;
            n.type = target_t;
            n.name = fresh_temp();
            n.mask_var = env.mask_var;
            n.active = src.active;
            n.args.assign(target_t.dimension, id);
            fwd << indent << "let " << n.name << ": " << target_t.to_string() << " = " << target_t.to_string()
                << "(" << src.name << ");\n";
            return push_node(std::move(n));
        }
        return id;
    }

    // Inline a user-defined helper function call and return the tape node id of its return value.
    int VjpBuilder::inline_user_call(const CheckedFunction* callee, const Expr* call_e, Env& caller_env) {
        if (caller_env.call_stack.count(callee->name)) {
            diags.error(call_e->span, "compile_vjp: recursive function '" + callee->name + "' is not supported");
            failed = true;
            return -1;
        }
        Env sub;
        sub.call_stack = caller_env.call_stack;
        sub.call_stack.insert(callee->name);
        sub.mask_var = caller_env.mask_var;
        for (size_t i = 0; i < callee->params.size() && i < call_e->args.size(); ++i) {
            const auto& cp = callee->params[i];
            const Expr* arg = call_e->args[i].get();
            if (cp.is_mut_ref) {
                refuse(arg->span, "'" + callee->source_name + "' writes to its argument '" + cp.name + "'");
                return -1;
            }
            while (cp.is_ref && arg->kind == Expr::Kind::Borrow) arg = arg->lhs.get();
            if (cp.type.is_float()) {
                int aid = lower_expr(arg, caller_env);
                sub.diff_vars[cp.name] = splat_if_needed(aid, cp.type, caller_env);
            } else {
                std::string r = emit_raw(arg, caller_env);
                if (cp.role != ParamRole::Store && reads_active(arg, caller_env)) {
                    refuse(arg->span, "a value of type '" + cp.type.to_string() + "' cannot carry a gradient into a function");
                    return -1;
                }
                if (cp.role == ParamRole::Store) {
                    sub.raw_vars[cp.name] = r;
                } else {
                    std::string tmp = "_vi" + std::to_string(next_inl++);
                    emit_raw_let(tmp, cp.type, arg, caller_env);
                    sub.raw_vars[cp.name] = tmp;
                    sub.raw_var_types[cp.name] = cp.type;
                    if (auto ci = eval_const_int(arg, caller_env.const_ints)) sub.const_ints[cp.name] = *ci;
                }
            }
        }
        std::vector<const Stmt*> body;
        body.reserve(callee->body.size());
        for (const auto& s : callee->body) body.push_back(s.get());
        const int ret_id = lower_body(body, sub, false);
        if (ret_id < 0) refuse(call_e->span, "'" + callee->source_name + "' returns nothing on some path");
        return ret_id;
    }

    // Always a node of the tape: once something is refused, a stand-in that nothing is emitted from.
    int VjpBuilder::lower_expr(const Expr* e, Env& env) {
        const OnBranch mark(*this, env);
        const int id = lower_node(e, env);
        if (tape.size() > max_nodes) refuse(e ? e->span : SourceSpan{}, "the function unrolls to too many operations");
        if (id >= 0) return id;
        refuse(e ? e->span : SourceSpan{}, "this has no value to follow");
        TapeNode none;
        none.type = e && e->resolved_type.is_float() ? e->resolved_type : Type::f32();
        none.name = "0.0";
        return push_node(std::move(none));
    }

    int VjpBuilder::lower_node(const Expr* e, Env& env) {
        if (!e || failed) return -1;
        const Type& t = e->resolved_type;
        if (!t.is_float()) {
            return emit_raw_temp(t, e, env);
        }

        // Check `@knob` reference first
        if (!e->knob_key.empty()) {
            auto kit = diff_knobs.find(e->knob_key);
            if (kit != diff_knobs.end()) {
                TapeNode n;
                n.op = TapeNode::Op::KnobRead;
                n.type = t;
                n.name = fresh_temp();
                n.aux_name = e->knob_key;
                n.knob_idx = kit->second;
                n.mask_var = env.mask_var;
                n.active = true;
                fwd << indent << "let " << n.name << ": " << t.to_string() << " = " << knob_name(e) << ";\n";
                return push_node(std::move(n));
            }
            return emit_raw_temp(t, e, env);
        }

        switch (e->kind) {
            case Expr::Kind::FloatLit:
            case Expr::Kind::IntLit:
            case Expr::Kind::BoolLit:
                return emit_raw_temp(t, e, env);

            case Expr::Kind::Ident:
                if (auto it = env.diff_vars.find(e->name); it != env.diff_vars.end()) {
                    return it->second;
                }
                return emit_raw_temp(t, e, env);

            case Expr::Kind::Path:
                return emit_raw_temp(t, e, env);

            case Expr::Kind::Index:
            case Expr::Kind::MethodCall: {
                // Check for store read: `s[c0, ...]` or `s.load(c0, ...)`
                bool is_load = (e->kind == Expr::Kind::Index) || (e->kind == Expr::Kind::MethodCall && e->name == "load");
                if (is_load && e->lhs && e->lhs->kind == Expr::Kind::Ident) {
                    std::string sname = e->lhs->name;
                    if (auto rit = env.raw_vars.find(sname); rit != env.raw_vars.end()) sname = rit->second;
                    if (diff_stores.count(sname)) {
                        TapeNode n;
                        n.op = TapeNode::Op::StoreRead;
                        n.type = t;
                        n.name = fresh_temp();
                        n.aux_name = sname;
                        n.mask_var = env.mask_var;
                        n.active = true;
                        for (const auto& a : e->args) {
                            std::string ctmp = cond_prefix + "_i" + std::to_string(next_id++);
                            emit_raw_let(ctmp, a->resolved_type, a.get(), env);
                            n.coord_exprs.push_back(ctmp);
                        }
                        std::string idx_list;
                        for (size_t i = 0; i < n.coord_exprs.size(); ++i) {
                            if (i > 0) idx_list += ", ";
                            idx_list += n.coord_exprs[i];
                        }
                        if (env.mask_var.empty()) {
                            fwd << indent << "let " << n.name << ": " << t.to_string() << " = " << sname << "[" << idx_list << "];\n";
                        } else {
                            fwd << indent << "var " << n.name << ": " << t.to_string() << " = " << zero_literal(t) << ";\n";
                            fwd << indent << "if (" << env.mask_var << ") { " << n.name << " = " << sname << "[" << idx_list << "]; }\n";
                        }
                        return push_node(std::move(n));
                    }
                }
                // (Its coordinates may be: a read moves with them in whole steps.)
                bool active = reads_active(e->lhs.get(), env);
                if (e->kind == Expr::Kind::MethodCall && !is_load) {
                    for (const auto& a : e->args) active = active || reads_active(a.get(), env);
                }
                if (active) { refuse(e->span, "a read here has no gradient rule"); return -1; }
                return emit_raw_temp(t, e, env);
            }

            case Expr::Kind::Unary: {
                int a = lower_expr(e->lhs.get(), env);
                if (e->unary_op == UnaryOp::Pos) return a;
                if (e->unary_op == UnaryOp::Neg) {
                    TapeNode n;
                    n.op = TapeNode::Op::UnaryNeg;
                    n.type = t;
                    n.name = fresh_temp();
                    n.args = {a};
                    n.active = (a >= 0 && tape[static_cast<size_t>(a)].active);
                    fwd << indent << "let " << n.name << ": " << t.to_string() << " = -" << tape[static_cast<size_t>(a)].name << ";\n";
                    return push_node(std::move(n));
                }
                return emit_raw_temp(t, e, env);
            }

            case Expr::Kind::Binary: {
                int a = splat_if_needed(lower_expr(e->lhs.get(), env), t, env);
                int b = splat_if_needed(lower_expr(e->rhs.get(), env), t, env);
                TapeNode n;
                n.type = t;
                n.name = fresh_temp();
                n.args = {a, b};
                n.active = (a >= 0 && tape[static_cast<size_t>(a)].active) ||
                           (b >= 0 && tape[static_cast<size_t>(b)].active);
                const char* op_s = "+";
                switch (e->binary_op) {
                    case BinaryOp::Add: n.op = TapeNode::Op::Add; op_s = "+"; break;
                    case BinaryOp::Sub: n.op = TapeNode::Op::Sub; op_s = "-"; break;
                    case BinaryOp::Mul: n.op = TapeNode::Op::Mul; op_s = "*"; break;
                    case BinaryOp::Div: n.op = TapeNode::Op::Div; op_s = "/"; break;
                    default:
                        if (n.active) { refuse(e->span, "this operator has no gradient rule"); return -1; }
                        return emit_raw_temp(t, e, env);
                }
                fwd << indent << "let " << n.name << ": " << t.to_string() << " = "
                    << tape[static_cast<size_t>(a)].name << " " << op_s << " " << tape[static_cast<size_t>(b)].name << ";\n";
                return push_node(std::move(n));
            }

            case Expr::Kind::Select: {
                if (auto taken = eval_const_bool(e->cond.get(), env.const_ints)) {
                    return splat_if_needed(lower_expr(*taken ? e->lhs.get() : e->rhs.get(), env), t, env);
                }
                Branches br = open_branches(e->cond.get(), env);
                const std::string& c = br.cond;
                int a = splat_if_needed(lower_expr(e->lhs.get(), br.then_env), t, br.then_env);
                int b = splat_if_needed(lower_expr(e->rhs.get(), br.else_env), t, br.else_env);
                TapeNode n;
                n.op = TapeNode::Op::Select;
                n.type = t;
                n.name = fresh_temp();
                n.aux_name = c;
                n.args = {a, b};
                n.active = (a >= 0 && tape[static_cast<size_t>(a)].active) ||
                           (b >= 0 && tape[static_cast<size_t>(b)].active);
                fwd << indent << "let " << n.name << ": " << t.to_string() << " = " << c << " ? "
                    << tape[static_cast<size_t>(a)].name << " : " << tape[static_cast<size_t>(b)].name << ";\n";
                return push_node(std::move(n));
            }

            case Expr::Kind::Cast: {
                if (e->lhs && e->lhs->resolved_type.is_float()) {
                    int a = lower_expr(e->lhs.get(), env);
                    TapeNode n;
                    n.op = TapeNode::Op::CastFloat;
                    n.type = t;
                    n.name = fresh_temp();
                    n.args = {a};
                    n.active = (a >= 0 && tape[static_cast<size_t>(a)].active);
                    fwd << indent << "let " << n.name << ": " << t.to_string() << " = (" << tape[static_cast<size_t>(a)].name
                        << " as " << t.to_string() << ");\n";
                    return push_node(std::move(n));
                }
                return emit_raw_temp(t, e, env);
            }

            case Expr::Kind::Field: {
                if (!e->lhs->resolved_type.is_float()) {
                    if (reads_active(e->lhs.get(), env)) { refuse(e->span, "a struct's field has no gradient rule"); return -1; }
                    return emit_raw_temp(t, e, env);
                }
                int a = lower_expr(e->lhs.get(), env);
                TapeNode n;
                n.op = TapeNode::Op::FieldRead;
                n.type = t;
                n.name = fresh_temp();
                n.aux_name = e->name;
                n.args = {a};
                n.active = (a >= 0 && tape[static_cast<size_t>(a)].active);
                fwd << indent << "let " << n.name << ": " << t.to_string() << " = "
                    << tape[static_cast<size_t>(a)].name << "." << e->name << ";\n";
                return push_node(std::move(n));
            }

            case Expr::Kind::Call: {
                const std::string& fn = e->name;
                if (const CheckedFunction* callee = mod.find_function(fn)) {
                    return inline_user_call(callee, e, env);
                }
                if (fn == "__splat" && e->args.size() == 1) {
                    int a = lower_expr(e->args[0].get(), env);
                    return splat_if_needed(a, t, env);
                }
                if (fn == "vec" || fn == "vec2" || fn == "vec3" || fn == "vec4" ||
                    fn == "vec2f" || fn == "vec3f" || fn == "vec4f") {
                    TapeNode n;
                    n.op = TapeNode::Op::VecMake;
                    n.type = t;
                    n.name = fresh_temp();
                    bool any = false;
                    std::string args_s;
                    for (size_t i = 0; i < e->args.size(); ++i) {
                        int aid = lower_expr(e->args[i].get(), env);
                        n.args.push_back(aid);
                        if (aid >= 0 && tape[static_cast<size_t>(aid)].active) any = true;
                        if (i > 0) args_s += ", ";
                        args_s += tape[static_cast<size_t>(aid)].name;
                    }
                    n.active = any;
                    fwd << indent << "let " << n.name << ": " << t.to_string() << " = " << t.to_string() << "(" << args_s << ");\n";
                    return push_node(std::move(n));
                }
                if ((fn == "f32" || fn == "f64") && e->args.size() == 1) {
                    if (e->args[0]->resolved_type.is_float()) {
                        int a = lower_expr(e->args[0].get(), env);
                        TapeNode n;
                        n.op = TapeNode::Op::CastFloat;
                        n.type = t;
                        n.name = fresh_temp();
                        n.args = {a};
                        n.active = (a >= 0 && tape[static_cast<size_t>(a)].active);
                        fwd << indent << "let " << n.name << ": " << t.to_string() << " = " << fn << "(" << tape[static_cast<size_t>(a)].name << ");\n";
                        return push_node(std::move(n));
                    }
                    return emit_raw_temp(t, e, env);
                }
                if (fn == "floor" || fn == "ceil" || fn == "round" || fn == "trunc" || fn == "sign" || fn == "step") {
                    return emit_raw_temp(t, e, env);
                }
                if (fn == "fract" && e->args.size() == 1) {
                    int a = lower_expr(e->args[0].get(), env);
                    TapeNode n;
                    n.op = TapeNode::Op::Builtin;
                    n.type = t;
                    n.name = fresh_temp();
                    n.aux_name = "fract";
                    n.args = {a};
                    n.active = (a >= 0 && tape[static_cast<size_t>(a)].active);
                    fwd << indent << "let " << n.name << ": " << t.to_string() << " = fract(" << tape[static_cast<size_t>(a)].name << ");\n";
                    return push_node(std::move(n));
                }
                // Differentiable math builtins
                static const std::set<std::string> kDiffBuiltins = {
                    "sin", "cos", "tan", "asin", "acos", "atan", "atan2",
                    "sinh", "cosh", "tanh", "exp", "exp2", "log", "log2",
                    "sqrt", "inversesqrt", "abs", "pow", "min", "max",
                    "clamp", "mix", "smoothstep", "fma",
                    "dot", "cross", "length", "distance", "normalize",
                };
                if (kDiffBuiltins.count(fn)) {
                    TapeNode n;
                    n.op = TapeNode::Op::Builtin;
                    n.type = t;
                    n.name = fresh_temp();
                    n.aux_name = fn;
                    bool any = false;
                    std::string args_s;
                    for (size_t i = 0; i < e->args.size(); ++i) {
                        int aid = lower_expr(e->args[i].get(), env);
                        n.args.push_back(aid);
                        if (aid >= 0 && tape[static_cast<size_t>(aid)].active) any = true;
                        if (i > 0) args_s += ", ";
                        args_s += tape[static_cast<size_t>(aid)].name;
                    }
                    n.active = any;
                    fwd << indent << "let " << n.name << ": " << t.to_string() << " = " << fn << "(" << args_s << ");\n";
                    return push_node(std::move(n));
                }
                // Unknown call: check if any argument is active
                for (const auto& a : e->args) {
                    int aid = lower_expr(a.get(), env);
                    if (aid >= 0 && tape[static_cast<size_t>(aid)].active) {
                        diags.error(e->span, "compile_vjp: unsupported differentiable call '" + fn + "'");
                        failed = true;
                        return -1;
                    }
                }
                return emit_raw_temp(t, e, env);
            }

            default:
                return emit_raw_temp(t, e, env);
        }
    }

    bool VjpBuilder::is_simple_early_return(const Stmt* s) {
        if (!s || s->kind != Stmt::Kind::If || !s->else_body.empty()) return false;
        if (s->body.size() == 1 && s->body[0]->kind == Stmt::Kind::Return) return true;
        return false;
    }

    void VjpBuilder::lower_stmt(const Stmt* s, Env& env, bool top_level_kernel) {
        if (!s || failed) return;
        const OnBranch mark(*this, env);
        switch (s->kind) {
            case Stmt::Kind::Block:
                if (!open_scope(s->body, env)) break;
                for (const auto& b : s->body) lower_stmt(b.get(), env, top_level_kernel);
                close_scope(s->body, env);
                break;

            case Stmt::Kind::Let:
            case Stmt::Kind::Var: {
                const Type& vt = s->resolved_var_type;
                if (vt.is_float()) {
                    int id = s->init_expr ? lower_expr(s->init_expr.get(), env)
                                          : emit_const_temp(vt, zero_literal(vt));
                    env.diff_vars[s->var_name] = id;
                } else {
                    if (reads_active(s->init_expr.get(), env)) {
                        refuse(s->span, "'" + s->var_name + "' of type '" + vt.to_string() + "' cannot carry a gradient");
                        break;
                    }
                    std::string tmp = temp_prefix + "l" + std::to_string(next_id++);
                    if (s->init_expr) emit_raw_let(tmp, vt, s->init_expr.get(), env);
                    else fwd << indent << "let " << tmp << ": " << vt.to_string() << " = " << zero_literal(vt) << ";\n";
                    env.raw_vars[s->var_name] = tmp;
                    env.raw_var_types[s->var_name] = vt;
                    if (auto ci = eval_const_int(s->init_expr.get(), env.const_ints)) {
                        env.const_ints[s->var_name] = *ci;
                    }
                }
                break;
            }

            case Stmt::Kind::Assign: {
                // Case 1: write_store assignment `out[c0, ...] = rhs;` (Mode B seed!)
                if (s->assign_target && s->assign_target->kind == Expr::Kind::Index &&
                    s->assign_target->lhs && s->assign_target->lhs->kind == Expr::Kind::Ident) {
                    const std::string& target_name = s->assign_target->lhs->name;
                    auto wit = write_store_cotangents.find(target_name);
                    if (wit != write_store_cotangents.end()) {
                        int rhs_id = lower_expr(s->assign_value.get(), env);
                        std::string idx_list;
                        for (size_t i = 0; i < s->assign_target->args.size(); ++i) {
                            std::string ctmp = cond_prefix + "_o" + std::to_string(next_id++);
                            const Expr* ca = s->assign_target->args[i].get();
                            fwd << indent << "let " << ctmp << ": " << ca->resolved_type.to_string() << " = " << emit_raw(ca, env) << ";\n";
                            if (i > 0) idx_list += ", ";
                            idx_list += ctmp;
                        }
                        std::string seed_tmp = fresh_temp();
                        if (env.mask_var.empty()) {
                            fwd << indent << "let " << seed_tmp << ": f32 = " << wit->second << "[" << idx_list << "];\n";
                        } else {
                            fwd << indent << "var " << seed_tmp << ": f32 = 0.0;\n";
                            fwd << indent << "if (" << env.mask_var << ") { " << seed_tmp << " = " << wit->second << "[" << idx_list << "]; }\n";
                        }
                        seeds.push_back({seed_tmp, rhs_id, env.mask_var});
                        break;
                    }
                }
                // Case 2: local variable assignment
                if (s->assign_target && s->assign_target->kind == Expr::Kind::Ident) {
                    const std::string& vname = s->assign_target->name;
                    const Type& vt = s->assign_target->resolved_type;
                    if (vt.is_float()) {
                        int rhs_id = lower_expr(s->assign_value.get(), env);
                        if (s->compound_op.has_value()) {
                            int lhs_id = env.diff_vars.count(vname) ? env.diff_vars[vname]
                                                                    : emit_const_temp(vt, zero_literal(vt));
                            rhs_id = splat_if_needed(rhs_id, vt, env);
                            TapeNode n;
                            n.type = vt;
                            n.name = fresh_temp();
                            n.args = {lhs_id, rhs_id};
                            n.active = tape[static_cast<size_t>(lhs_id)].active || tape[static_cast<size_t>(rhs_id)].active;
                            const char* op_s = "+";
                            switch (*s->compound_op) {
                                case BinaryOp::Add: n.op = TapeNode::Op::Add; op_s = "+"; break;
                                case BinaryOp::Sub: n.op = TapeNode::Op::Sub; op_s = "-"; break;
                                case BinaryOp::Mul: n.op = TapeNode::Op::Mul; op_s = "*"; break;
                                case BinaryOp::Div: n.op = TapeNode::Op::Div; op_s = "/"; break;
                                default: refuse(s->span, "this operator has no gradient rule"); return;
                            }
                            fwd << indent << "let " << n.name << ": " << vt.to_string() << " = "
                                << tape[static_cast<size_t>(lhs_id)].name << " " << op_s << " "
                                << tape[static_cast<size_t>(rhs_id)].name << ";\n";
                            env.diff_vars[vname] = push_node(std::move(n));
                        } else {
                            env.diff_vars[vname] = splat_if_needed(rhs_id, vt, env);
                        }
                    } else {
                        if (reads_active(s->assign_value.get(), env)) {
                            refuse(s->span, "'" + vname + "' of type '" + vt.to_string() + "' cannot carry a gradient");
                            break;
                        }
                        std::string tmp = temp_prefix + "l" + std::to_string(next_id++);
                        std::string val = tmp + "v";
                        emit_raw_let(val, s->assign_value->resolved_type, s->assign_value.get(), env);
                        if (s->compound_op.has_value()) {
                            val = env.raw_vars[vname] + " " + op_token(*s->compound_op) + " " + val;
                            const bool divides = *s->compound_op == BinaryOp::Div || *s->compound_op == BinaryOp::Mod;
                            if (divides && !env.mask_var.empty()) val = env.mask_var + " ? (" + val + ") : " + env.raw_vars[vname];
                        }
                        fwd << indent << "let " << tmp << ": " << vt.to_string() << " = " << val << ";\n";
                        env.raw_vars[vname] = tmp;
                        env.raw_var_types[vname] = vt;
                        env.const_ints.erase(vname);
                    }
                    break;
                }
                // Case 3: vector component assignment `v.x = rhs;` or `v.y += rhs;`
                if (s->assign_target && s->assign_target->kind == Expr::Kind::Field &&
                    s->assign_target->lhs && s->assign_target->lhs->kind == Expr::Kind::Ident &&
                    s->assign_target->lhs->resolved_type.is_vector() &&
                    s->assign_target->lhs->resolved_type.is_float() &&
                    s->assign_target->name.size() == 1) {
                    static constexpr std::string_view kLanes = "xyzw";
                    size_t lane = kLanes.find(s->assign_target->name[0]);
                    const std::string& vname = s->assign_target->lhs->name;
                    const Type& vec_t = s->assign_target->lhs->resolved_type;
                    if (lane < vec_t.dimension && env.diff_vars.count(vname)) {
                        int base_id = env.diff_vars[vname];
                        int rhs_id = lower_expr(s->assign_value.get(), env);
                        const Type lane_t = Type::scalar_type(vec_t.scalar);
                        std::vector<int> comps(vec_t.dimension, -1);
                        static const char* kC[4] = {"x", "y", "z", "w"};
                        for (uint32_t c = 0; c < vec_t.dimension; ++c) {
                            TapeNode fn_node;
                            fn_node.op = TapeNode::Op::FieldRead;
                            fn_node.type = lane_t;
                            fn_node.name = fresh_temp();
                            fn_node.aux_name = kC[c];
                            fn_node.args = {base_id};
                            fn_node.active = tape[static_cast<size_t>(base_id)].active;
                            fwd << indent << "let " << fn_node.name << ": " << lane_t.to_string() << " = "
                                << tape[static_cast<size_t>(base_id)].name << "." << kC[c] << ";\n";
                            comps[c] = push_node(std::move(fn_node));
                        }
                        if (s->compound_op.has_value()) {
                            TapeNode cn;
                            cn.type = lane_t;
                            cn.name = fresh_temp();
                            cn.args = {comps[lane], rhs_id};
                            cn.active = tape[static_cast<size_t>(comps[lane])].active || tape[static_cast<size_t>(rhs_id)].active;
                            const char* op_s = "+";
                            switch (*s->compound_op) {
                                case BinaryOp::Add: cn.op = TapeNode::Op::Add; op_s = "+"; break;
                                case BinaryOp::Sub: cn.op = TapeNode::Op::Sub; op_s = "-"; break;
                                case BinaryOp::Mul: cn.op = TapeNode::Op::Mul; op_s = "*"; break;
                                case BinaryOp::Div: cn.op = TapeNode::Op::Div; op_s = "/"; break;
                                default: refuse(s->span, "this operator has no gradient rule"); return;
                            }
                            fwd << indent << "let " << cn.name << ": " << lane_t.to_string() << " = "
                                << tape[static_cast<size_t>(comps[lane])].name << " " << op_s << " "
                                << tape[static_cast<size_t>(rhs_id)].name << ";\n";
                            comps[lane] = push_node(std::move(cn));
                        } else {
                            comps[lane] = rhs_id;
                        }
                        TapeNode vm;
                        vm.op = TapeNode::Op::VecMake;
                        vm.type = vec_t;
                        vm.name = fresh_temp();
                        vm.args = comps;
                        vm.active = false;
                        fwd << indent << "let " << vm.name << ": " << vec_t.to_string() << " = " << vec_t.to_string() << "(";
                        for (uint32_t c = 0; c < vec_t.dimension; ++c) {
                            if (c > 0) fwd << ", ";
                            fwd << tape[static_cast<size_t>(comps[c])].name;
                            if (tape[static_cast<size_t>(comps[c])].active) vm.active = true;
                        }
                        fwd << ");\n";
                        env.diff_vars[vname] = push_node(std::move(vm));
                        break;
                    }
                }
                diags.error(s->span, "compile_vjp: unsupported assignment target");
                failed = true;
                break;
            }

            case Stmt::Kind::If: {
                lower_if(s, env, top_level_kernel);
                break;
            }

            case Stmt::Kind::ForRange: {
                auto lo = eval_const_int(s->range_start.get(), env.const_ints);
                auto hi = eval_const_int(s->range_end.get(), env.const_ints);
                std::optional<int64_t> step_opt = int64_t{1};
                if (s->range_step) {
                    step_opt = eval_const_int(s->range_step.get(), env.const_ints);
                }
                if (lo && hi && step_opt && *step_opt > 0) {
                    int64_t end_excl = s->inclusive_range ? (*hi + 1) : *hi;
                    int64_t trips = (end_excl > *lo) ? ((end_excl - *lo + *step_opt - 1) / *step_opt) : 0;
                    if (trips <= 64) {
                        auto saved_raw = env.raw_vars.find(s->var_name);
                        bool had_raw = saved_raw != env.raw_vars.end();
                        std::string prev_raw = had_raw ? saved_raw->second : "";
                        auto saved_ci = env.const_ints.find(s->var_name);
                        bool had_ci = saved_ci != env.const_ints.end();
                        int64_t prev_ci = had_ci ? saved_ci->second : 0;
                        for (int64_t iv = *lo; iv < end_excl && !failed; iv += *step_opt) {
                            env.raw_vars[s->var_name] = std::to_string(iv);
                            env.const_ints[s->var_name] = iv;
                            if (!open_scope(s->body, env)) break;
                            for (const auto& b : s->body) lower_stmt(b.get(), env, false);
                            close_scope(s->body, env);
                        }
                        if (had_raw) env.raw_vars[s->var_name] = prev_raw; else env.raw_vars.erase(s->var_name);
                        if (had_ci) env.const_ints[s->var_name] = prev_ci; else env.const_ints.erase(s->var_name);
                        break;
                    }
                }
                // Runtime-bounded or >64 trip-count ForRange: lower as checkpointed dynamic loop.
                lower_dynamic_loop(s, env);
                break;
            }

            case Stmt::Kind::Return:
                refuse(s->span, "a return from inside a loop is not supported"); // (lower_body takes every other)
                break;

            case Stmt::Kind::Break:
            case Stmt::Kind::Continue:
                refuse(s->span, "'break' and 'continue' are not supported");
                break;

            case Stmt::Kind::Expr: {
                // Support `out.store(c0, ..., val)` as Mode B output write
                if (s->expr && s->expr->kind == Expr::Kind::MethodCall && s->expr->name == "store" &&
                    s->expr->lhs && s->expr->lhs->kind == Expr::Kind::Ident && !s->expr->args.empty()) {
                    const std::string& target_name = s->expr->lhs->name;
                    auto wit = write_store_cotangents.find(target_name);
                    if (wit != write_store_cotangents.end()) {
                        int rhs_id = lower_expr(s->expr->args.back().get(), env);
                        std::string idx_list;
                        for (size_t i = 0; i + 1 < s->expr->args.size(); ++i) {
                            std::string ctmp = cond_prefix + "_o" + std::to_string(next_id++);
                            const Expr* ca = s->expr->args[i].get();
                            fwd << indent << "let " << ctmp << ": " << ca->resolved_type.to_string() << " = " << emit_raw(ca, env) << ";\n";
                            if (i > 0) idx_list += ", ";
                            idx_list += ctmp;
                        }
                        std::string seed_tmp = fresh_temp();
                        if (env.mask_var.empty()) {
                            fwd << indent << "let " << seed_tmp << ": f32 = " << wit->second << "[" << idx_list << "];\n";
                        } else {
                            fwd << indent << "var " << seed_tmp << ": f32 = 0.0;\n";
                            fwd << indent << "if (" << env.mask_var << ") { " << seed_tmp << " = " << wit->second << "[" << idx_list << "]; }\n";
                        }
                        seeds.push_back({seed_tmp, rhs_id, env.mask_var});
                        break;
                    }
                }
                // Anything else that writes an output, or a function given one, would go unseen.
                if (s->expr && s->expr->kind == Expr::Kind::Call && mod.find_function(s->expr->name)) {
                    refuse(s->span, "a function called for what it writes is not supported");
                } else if (s->expr) {
                    std::vector<const Expr*> named = {s->expr->lhs.get()};
                    for (const auto& a : s->expr->args) named.push_back(a.get());
                    for (const Expr* a : named) {
                        while (a && a->kind == Expr::Kind::Borrow) a = a->lhs.get();
                        if (a && a->kind == Expr::Kind::Ident && write_store_cotangents.count(a->name)) {
                            refuse(s->span, "'" + a->name + "' is written here in a way with no gradient rule");
                        }
                    }
                }
                break;
            }

            case Stmt::Kind::ForC:
            case Stmt::Kind::While:
                lower_dynamic_loop(s, env);
                break;

            default:
                break;
        }
    }

    void VjpBuilder::emit_backward(std::ostringstream& bwd, bool subgroup_reduce_knobs) {
        emit_vjp_backward(tape, seeds, knob_list, bwd, subgroup_reduce_knobs);
    }

} // namespace brokernel::detail
