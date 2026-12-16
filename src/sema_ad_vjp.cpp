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

namespace brokernel {

namespace {

using TapeNode = detail::VjpTapeNode;
using OutputSeed = detail::VjpOutputSeed;

std::string sanitize_vjp_ident(std::string s) {
    for (char& c : s) {
        if (c == ':' || c == '/' || c == '\\' || c == '<' || c == '>' || c == ',') c = '_';
    }
    return s;
}

std::string fmt_float(double v, ScalarKind sk) { return detail::vjp_fmt_float(v, sk); }
std::string zero_literal(const Type& t) { return detail::vjp_zero_literal(t); }

const ConstInfo* find_vjp_knob(const CheckedModule& checked, const std::string& name) {
    for (const auto& c : checked.exported_constants) {
        if (!c.is_knob) continue;
        if (c.name == name || (c.module + "::" + c.name) == name) return &c;
    }
    return nullptr;
}

std::string store_type_str(const Type& t, const char* qualifier) {
    return std::string(qualifier) + "<" + t.element_type().to_string() + ", " + std::to_string(t.dimension) + ">";
}

class VjpBuilder {
public:
    const CheckedModule& mod;
    DiagnosticBag& diags;
    std::unordered_map<std::string, uint32_t> diff_stores; // name -> store dim
    std::unordered_map<std::string, int> diff_knobs;       // canonical knob_key -> index
    std::vector<const ConstInfo*> knob_list;
    std::unordered_map<std::string, std::string> write_store_cotangents; // out_name -> _d_out

    std::vector<TapeNode> tape;
    std::vector<OutputSeed> seeds;
    std::ostringstream fwd;
    int next_id = 0;
    int next_cond = 0;
    int next_inl = 0;
    bool failed = false;

    VjpBuilder(const CheckedModule& m, DiagnosticBag& d) : mod(m), diags(d) {}

    std::string fresh_temp() { return "_vt" + std::to_string(next_id++); }
    std::string fresh_cond() { return "_vc" + std::to_string(next_cond++); }

    int push_node(TapeNode n) {
        int id = static_cast<int>(tape.size());
        tape.push_back(std::move(n));
        return id;
    }

    // Evaluate compile-time integer expression (for constant-bound `for` loops).
    std::optional<int64_t> eval_const_int(const Expr* e, const std::unordered_map<std::string, int64_t>& env) {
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

    struct Env {
        std::unordered_map<std::string, std::string> raw_vars; // non-diff or general var -> emitted expr/ident
        std::unordered_map<std::string, int> diff_vars;        // var -> tape node id
        std::unordered_map<std::string, int64_t> const_ints;
        std::set<std::string> call_stack;
        std::string mask_var;
    };

    // Emit a non-differentiated expression string (for indices, booleans, grid coords, etc.).
    std::string emit_raw(const Expr* e, const Env& env) {
        if (!e) return "0";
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
                const char* op = "+";
                switch (e->binary_op) {
                    case BinaryOp::Add: op = "+"; break;
                    case BinaryOp::Sub: op = "-"; break;
                    case BinaryOp::Mul: op = "*"; break;
                    case BinaryOp::Div: op = "/"; break;
                    case BinaryOp::Mod: op = "%"; break;
                    case BinaryOp::BitAnd: op = "&"; break;
                    case BinaryOp::BitOr: op = "|"; break;
                    case BinaryOp::BitXor: op = "^"; break;
                    case BinaryOp::Shl: op = "<<"; break;
                    case BinaryOp::Shr: op = ">>"; break;
                    case BinaryOp::Eq: op = "=="; break;
                    case BinaryOp::Ne: op = "!="; break;
                    case BinaryOp::Lt: op = "<"; break;
                    case BinaryOp::Le: op = "<="; break;
                    case BinaryOp::Gt: op = ">"; break;
                    case BinaryOp::Ge: op = ">="; break;
                    case BinaryOp::LogAnd: op = "&&"; break;
                    case BinaryOp::LogOr: op = "||"; break;
                }
                return "(" + emit_raw(e->lhs.get(), env) + " " + op + " " + emit_raw(e->rhs.get(), env) + ")";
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
                std::string s = e->name + "(";
                for (size_t i = 0; i < e->args.size(); ++i) {
                    if (i > 0) s += ", ";
                    s += emit_raw(e->args[i].get(), env);
                }
                return s + ")";
            }
            default:
                return "0";
        }
    }

    int emit_const_temp(const Type& t, const std::string& expr_str) {
        TapeNode n;
        n.op = TapeNode::Op::Const;
        n.type = t;
        n.name = fresh_temp();
        n.active = false;
        fwd << "    let " << n.name << ": " << t.to_string() << " = " << expr_str << ";\n";
        return push_node(std::move(n));
    }

    int splat_if_needed(int id, const Type& target_t, const Env& env) {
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
            fwd << "    let " << n.name << ": " << target_t.to_string() << " = " << target_t.to_string()
                << "(" << src.name << ");\n";
            return push_node(std::move(n));
        }
        return id;
    }

    // Inline a user-defined helper function call and return the tape node id of its return value.
    int inline_user_call(const CheckedFunction* callee, const Expr* call_e, Env& caller_env) {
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
            if (cp.type.is_float()) {
                int aid = lower_expr(arg, caller_env);
                if (aid >= 0) sub.diff_vars[cp.name] = aid;
            } else {
                std::string r = emit_raw(arg, caller_env);
                if (cp.role == ParamRole::Store) {
                    sub.raw_vars[cp.name] = r;
                } else {
                    std::string tmp = "_vi" + std::to_string(next_inl++);
                    fwd << "    let " << tmp << ": " << cp.type.to_string() << " = " << r << ";\n";
                    sub.raw_vars[cp.name] = tmp;
                    if (auto ci = eval_const_int(arg, caller_env.const_ints)) sub.const_ints[cp.name] = *ci;
                }
            }
        }
        int ret_id = -1;
        for (const auto& s : callee->body) {
            if (s->kind == Stmt::Kind::Return && s->expr) {
                ret_id = lower_expr(s->expr.get(), sub);
                break;
            }
            lower_stmt(s.get(), sub, false);
        }
        return ret_id;
    }

    int lower_expr(const Expr* e, Env& env) {
        if (!e || failed) return -1;
        const Type& t = e->resolved_type;
        if (!t.is_float()) {
            return emit_const_temp(t, emit_raw(e, env));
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
                std::string ref = (e->kind == Expr::Kind::Path) ? emit_raw(e, env) : e->name;
                fwd << "    let " << n.name << ": " << t.to_string() << " = " << ref << ";\n";
                return push_node(std::move(n));
            }
            return emit_const_temp(t, emit_raw(e, env));
        }

        switch (e->kind) {
            case Expr::Kind::FloatLit:
            case Expr::Kind::IntLit:
            case Expr::Kind::BoolLit:
                return emit_const_temp(t, emit_raw(e, env));

            case Expr::Kind::Ident:
                if (auto it = env.diff_vars.find(e->name); it != env.diff_vars.end()) {
                    return it->second;
                }
                return emit_const_temp(t, emit_raw(e, env));

            case Expr::Kind::Path:
                return emit_const_temp(t, emit_raw(e, env));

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
                            std::string ctmp = "_vc_i" + std::to_string(next_id++);
                            fwd << "    let " << ctmp << ": " << a->resolved_type.to_string() << " = " << emit_raw(a.get(), env) << ";\n";
                            n.coord_exprs.push_back(ctmp);
                        }
                        std::string idx_list;
                        for (size_t i = 0; i < n.coord_exprs.size(); ++i) {
                            if (i > 0) idx_list += ", ";
                            idx_list += n.coord_exprs[i];
                        }
                        if (env.mask_var.empty()) {
                            fwd << "    let " << n.name << ": " << t.to_string() << " = " << sname << "[" << idx_list << "];\n";
                        } else {
                            fwd << "    var " << n.name << ": " << t.to_string() << " = " << zero_literal(t) << ";\n";
                            fwd << "    if (" << env.mask_var << ") { " << n.name << " = " << sname << "[" << idx_list << "]; }\n";
                        }
                        return push_node(std::move(n));
                    }
                }
                return emit_const_temp(t, emit_raw(e, env));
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
                    fwd << "    let " << n.name << ": " << t.to_string() << " = -" << tape[static_cast<size_t>(a)].name << ";\n";
                    return push_node(std::move(n));
                }
                return emit_const_temp(t, emit_raw(e, env));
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
                    default: return emit_const_temp(t, emit_raw(e, env));
                }
                fwd << "    let " << n.name << ": " << t.to_string() << " = "
                    << tape[static_cast<size_t>(a)].name << " " << op_s << " " << tape[static_cast<size_t>(b)].name << ";\n";
                return push_node(std::move(n));
            }

            case Expr::Kind::Select: {
                std::string c = fresh_cond();
                fwd << "    let " << c << ": bool = " << emit_raw(e->cond.get(), env) << ";\n";
                int a = splat_if_needed(lower_expr(e->lhs.get(), env), t, env);
                int b = splat_if_needed(lower_expr(e->rhs.get(), env), t, env);
                TapeNode n;
                n.op = TapeNode::Op::Select;
                n.type = t;
                n.name = fresh_temp();
                n.aux_name = c;
                n.args = {a, b};
                n.active = (a >= 0 && tape[static_cast<size_t>(a)].active) ||
                           (b >= 0 && tape[static_cast<size_t>(b)].active);
                fwd << "    let " << n.name << ": " << t.to_string() << " = " << c << " ? "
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
                    fwd << "    let " << n.name << ": " << t.to_string() << " = (" << tape[static_cast<size_t>(a)].name
                        << " as " << t.to_string() << ");\n";
                    return push_node(std::move(n));
                }
                return emit_const_temp(t, emit_raw(e, env));
            }

            case Expr::Kind::Field: {
                int a = lower_expr(e->lhs.get(), env);
                TapeNode n;
                n.op = TapeNode::Op::FieldRead;
                n.type = t;
                n.name = fresh_temp();
                n.aux_name = e->name;
                n.args = {a};
                n.active = (a >= 0 && tape[static_cast<size_t>(a)].active);
                fwd << "    let " << n.name << ": " << t.to_string() << " = "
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
                    fwd << "    let " << n.name << ": " << t.to_string() << " = " << t.to_string() << "(" << args_s << ");\n";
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
                        fwd << "    let " << n.name << ": " << t.to_string() << " = " << fn << "(" << tape[static_cast<size_t>(a)].name << ");\n";
                        return push_node(std::move(n));
                    }
                    return emit_const_temp(t, emit_raw(e, env));
                }
                if (fn == "floor" || fn == "ceil" || fn == "round" || fn == "trunc" || fn == "sign" || fn == "step") {
                    return emit_const_temp(t, emit_raw(e, env));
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
                    fwd << "    let " << n.name << ": " << t.to_string() << " = fract(" << tape[static_cast<size_t>(a)].name << ");\n";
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
                    fwd << "    let " << n.name << ": " << t.to_string() << " = " << fn << "(" << args_s << ");\n";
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
                return emit_const_temp(t, emit_raw(e, env));
            }

            default:
                return emit_const_temp(t, emit_raw(e, env));
        }
    }

    bool is_simple_early_return(const Stmt* s) {
        if (!s || s->kind != Stmt::Kind::If || !s->else_body.empty()) return false;
        if (s->body.size() == 1 && s->body[0]->kind == Stmt::Kind::Return) return true;
        return false;
    }

    void lower_stmt(const Stmt* s, Env& env, bool top_level_kernel) {
        if (!s || failed) return;
        switch (s->kind) {
            case Stmt::Kind::Block:
                for (const auto& b : s->body) lower_stmt(b.get(), env, top_level_kernel);
                break;

            case Stmt::Kind::Let:
            case Stmt::Kind::Var: {
                const Type& vt = s->resolved_var_type;
                if (vt.is_float()) {
                    int id = s->init_expr ? lower_expr(s->init_expr.get(), env)
                                          : emit_const_temp(vt, zero_literal(vt));
                    env.diff_vars[s->var_name] = id;
                } else {
                    std::string tmp = "_vl" + std::to_string(next_id++);
                    std::string init_s = s->init_expr ? emit_raw(s->init_expr.get(), env) : zero_literal(vt);
                    fwd << "    let " << tmp << ": " << vt.to_string() << " = " << init_s << ";\n";
                    env.raw_vars[s->var_name] = tmp;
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
                            std::string ctmp = "_vc_o" + std::to_string(next_id++);
                            const Expr* ca = s->assign_target->args[i].get();
                            fwd << "    let " << ctmp << ": " << ca->resolved_type.to_string() << " = " << emit_raw(ca, env) << ";\n";
                            if (i > 0) idx_list += ", ";
                            idx_list += ctmp;
                        }
                        std::string seed_tmp = fresh_temp();
                        if (env.mask_var.empty()) {
                            fwd << "    let " << seed_tmp << ": f32 = " << wit->second << "[" << idx_list << "];\n";
                        } else {
                            fwd << "    var " << seed_tmp << ": f32 = 0.0;\n";
                            fwd << "    if (" << env.mask_var << ") { " << seed_tmp << " = " << wit->second << "[" << idx_list << "]; }\n";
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
                                default: break;
                            }
                            fwd << "    let " << n.name << ": " << vt.to_string() << " = "
                                << tape[static_cast<size_t>(lhs_id)].name << " " << op_s << " "
                                << tape[static_cast<size_t>(rhs_id)].name << ";\n";
                            env.diff_vars[vname] = push_node(std::move(n));
                        } else {
                            env.diff_vars[vname] = splat_if_needed(rhs_id, vt, env);
                        }
                    } else {
                        std::string tmp = "_vl" + std::to_string(next_id++);
                        std::string val_s = emit_raw(s->assign_value.get(), env);
                        if (s->compound_op.has_value()) {
                            const char* op_s = (*s->compound_op == BinaryOp::Add) ? "+" :
                                               (*s->compound_op == BinaryOp::Sub) ? "-" : "*";
                            val_s = "(" + env.raw_vars[vname] + " " + op_s + " " + val_s + ")";
                        }
                        fwd << "    let " << tmp << ": " << vt.to_string() << " = " << val_s << ";\n";
                        env.raw_vars[vname] = tmp;
                        env.const_ints.erase(vname);
                    }
                    break;
                }
                diags.error(s->span, "compile_vjp: unsupported assignment target");
                failed = true;
                break;
            }

            case Stmt::Kind::If: {
                // Top-level bounds guard: `if (i >= n) { return; }` or `return 0.0;`
                if (top_level_kernel && env.mask_var.empty() && is_simple_early_return(s)) {
                    fwd << "    if (" << emit_raw(s->cond.get(), env) << ") { return; }\n";
                    break;
                }
                std::string cond_v = fresh_cond();
                fwd << "    let " << cond_v << ": bool = " << emit_raw(s->cond.get(), env) << ";\n";
                std::string then_mask = env.mask_var.empty() ? cond_v : fresh_cond();
                std::string else_mask = fresh_cond();
                if (!env.mask_var.empty()) {
                    fwd << "    let " << then_mask << ": bool = " << env.mask_var << " && " << cond_v << ";\n";
                    fwd << "    let " << else_mask << ": bool = " << env.mask_var << " && !" << cond_v << ";\n";
                } else {
                    fwd << "    let " << else_mask << ": bool = !" << cond_v << ";\n";
                }
                Env then_env = env;
                then_env.mask_var = then_mask;
                for (const auto& b : s->body) lower_stmt(b.get(), then_env, false);

                Env else_env = env;
                else_env.mask_var = else_mask;
                for (const auto& b : s->else_body) lower_stmt(b.get(), else_env, false);

                // Phi-merge modified float variables via Select in deterministic name order
                std::vector<std::string> diff_keys;
                diff_keys.reserve(env.diff_vars.size());
                for (const auto& kv : env.diff_vars) diff_keys.push_back(kv.first);
                std::sort(diff_keys.begin(), diff_keys.end());
                for (const std::string& vname : diff_keys) {
                    int& orig_id = env.diff_vars[vname];
                    int tid = then_env.diff_vars.count(vname) ? then_env.diff_vars[vname] : orig_id;
                    int eid = else_env.diff_vars.count(vname) ? else_env.diff_vars[vname] : orig_id;
                    if (tid != orig_id || eid != orig_id) {
                        const Type& vt = tape[static_cast<size_t>(tid)].type;
                        TapeNode m;
                        m.op = TapeNode::Op::Select;
                        m.type = vt;
                        m.name = fresh_temp();
                        m.aux_name = cond_v;
                        m.args = {tid, eid};
                        m.active = tape[static_cast<size_t>(tid)].active || tape[static_cast<size_t>(eid)].active;
                        fwd << "    let " << m.name << ": " << vt.to_string() << " = " << cond_v << " ? "
                            << tape[static_cast<size_t>(tid)].name << " : " << tape[static_cast<size_t>(eid)].name << ";\n";
                        orig_id = push_node(std::move(m));
                    }
                }
                break;
            }

            case Stmt::Kind::ForRange: {
                auto lo = eval_const_int(s->range_start.get(), env.const_ints);
                auto hi = eval_const_int(s->range_end.get(), env.const_ints);
                int64_t step = 1;
                if (s->range_step) {
                    auto st = eval_const_int(s->range_step.get(), env.const_ints);
                    if (!st || *st <= 0) {
                        diags.error(s->span, "compile_vjp: for-range loop requires positive constant step");
                        failed = true;
                        return;
                    }
                    step = *st;
                }
                if (!lo || !hi) {
                    diags.error(s->span, "compile_vjp: for-range loop bounds must be compile-time constants");
                    failed = true;
                    return;
                }
                int64_t end_excl = s->inclusive_range ? (*hi + 1) : *hi;
                int64_t trips = (end_excl > *lo) ? ((end_excl - *lo + step - 1) / step) : 0;
                if (trips > 64) {
                    diags.error(s->span, "compile_vjp: for-range unroll trip count (" + std::to_string(trips) + ") exceeds limit of 64");
                    failed = true;
                    return;
                }
                auto saved_raw = env.raw_vars.find(s->var_name);
                bool had_raw = saved_raw != env.raw_vars.end();
                std::string prev_raw = had_raw ? saved_raw->second : "";
                auto saved_ci = env.const_ints.find(s->var_name);
                bool had_ci = saved_ci != env.const_ints.end();
                int64_t prev_ci = had_ci ? saved_ci->second : 0;
                for (int64_t iv = *lo; iv < end_excl; iv += step) {
                    env.raw_vars[s->var_name] = std::to_string(iv);
                    env.const_ints[s->var_name] = iv;
                    for (const auto& b : s->body) lower_stmt(b.get(), env, false);
                }
                if (had_raw) env.raw_vars[s->var_name] = prev_raw; else env.raw_vars.erase(s->var_name);
                if (had_ci) env.const_ints[s->var_name] = prev_ci; else env.const_ints.erase(s->var_name);
                break;
            }

            case Stmt::Kind::Return: {
                if (s->expr && s->expr->resolved_type.is_f32()) {
                    int rid = lower_expr(s->expr.get(), env);
                    seeds.push_back({"__seed", rid, env.mask_var});
                }
                break;
            }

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
                            std::string ctmp = "_vc_o" + std::to_string(next_id++);
                            const Expr* ca = s->expr->args[i].get();
                            fwd << "    let " << ctmp << ": " << ca->resolved_type.to_string() << " = " << emit_raw(ca, env) << ";\n";
                            if (i > 0) idx_list += ", ";
                            idx_list += ctmp;
                        }
                        std::string seed_tmp = fresh_temp();
                        if (env.mask_var.empty()) {
                            fwd << "    let " << seed_tmp << ": f32 = " << wit->second << "[" << idx_list << "];\n";
                        } else {
                            fwd << "    var " << seed_tmp << ": f32 = 0.0;\n";
                            fwd << "    if (" << env.mask_var << ") { " << seed_tmp << " = " << wit->second << "[" << idx_list << "]; }\n";
                        }
                        seeds.push_back({seed_tmp, rhs_id, env.mask_var});
                    }
                }
                break;
            }

            case Stmt::Kind::ForC:
            case Stmt::Kind::While:
                diags.error(s->span, "compile_vjp: unbounded while/C-style loops are not supported; use constant-bound for-in range loops");
                failed = true;
                break;

            default:
                break;
        }
    }

    void emit_backward(std::ostringstream& bwd) {
        detail::emit_vjp_backward(tape, seeds, knob_list, bwd);
    }
};

} // namespace

CompileResult CompileResult::compile_vjp(std::string_view fn_name, const VjpOptions& opts) const {
    CompileResult out;
    if (opts.store_params.empty() && opts.knob_names.empty()) {
        out.diagnostics.error({file_name, 1, 1, 0, 0},
                              "compile_vjp: at least one store_param or knob_name is required");
        return out;
    }

    Compiler inspect_comp;
    for (const auto& sp : search_paths) inspect_comp.add_search_path(sp);
    for (const auto& [mn, ms] : loaded_modules) inspect_comp.register_module(mn, ms);
    if (module_resolver) inspect_comp.set_module_resolver(module_resolver);

    DiagnosticBag inspect_diags;
    auto ast = parse_source(source, file_name, inspect_diags);
    if (!ast || inspect_diags.has_errors()) {
        out.diagnostics.merge_from(inspect_diags);
        return out;
    }
    std::filesystem::path root_dir = std::filesystem::path(file_name).parent_path();
    auto checked = check_module(*ast, inspect_comp.modules(), inspect_diags, root_dir, {},
                                options.knob_overrides.empty() ? nullptr : &options.knob_overrides,
                                true);
    if (!checked || inspect_diags.has_errors()) {
        out.diagnostics.merge_from(inspect_diags);
        return out;
    }
    const CheckedFunction* target = checked->find_function(fn_name);
    if (!target) {
        out.diagnostics.error({file_name, 1, 1, 0, 0},
                              "compile_vjp: function '" + std::string(fn_name) + "' not found");
        return out;
    }

    bool scalar_mode = target->return_type.is_f32();
    bool step_mode = target->return_type.is_void();
    if (!scalar_mode && !step_mode) {
        out.diagnostics.error(target->span,
                              "compile_vjp: target function must return 'f32' or 'void' (with write_store outputs), got '" +
                                  target->return_type.to_string() + "'");
        return out;
    }

    uint32_t gdim = opts.grid_dim;
    bool has_grid_param = false;
    for (const auto& p : target->params) {
        if (p.role == ParamRole::Grid) {
            has_grid_param = true;
            if (gdim == 0) gdim = p.type.dimension;
            else if (p.type.dimension != gdim) {
                out.diagnostics.error(p.span, "compile_vjp: grid_dim does not match target function's grid<D>");
                return out;
            }
            break;
        }
    }
    if (gdim == 0) gdim = 1;
    if (gdim > 3) {
        out.diagnostics.error(target->span, "compile_vjp: grid_dim must be 1, 2, or 3");
        return out;
    }

    VjpBuilder builder(*checked, out.diagnostics);

    // Validate requested store_params
    std::vector<const CheckedParam*> diff_store_order;
    for (const std::string& sp_name : opts.store_params) {
        const CheckedParam* found = nullptr;
        for (const auto& p : target->params) {
            if (p.name == sp_name) { found = &p; break; }
        }
        if (!found || found->role != ParamRole::Store || !found->type.element_type().is_f32() ||
            found->access == AccessMode::Write) {
            out.diagnostics.error(target->span,
                                  "compile_vjp: store_param '" + sp_name + "' must be a readable f32 store parameter");
            return out;
        }
        builder.diff_stores[sp_name] = found->type.dimension;
        diff_store_order.push_back(found);
    }

    // Validate requested knob_names
    for (const std::string& kname : opts.knob_names) {
        const ConstInfo* ki = find_vjp_knob(*checked, kname);
        if (!ki || !ki->type.is_float() || ki->type.scalar != ScalarKind::F32 ||
            (!ki->type.is_scalar() && !ki->type.is_vector())) {
            out.diagnostics.error(target->span,
                                  "compile_vjp: @knob '" + kname + "' not found or not f32/vec<f32>");
            return out;
        }
        std::string canonical = ki->module.empty() ? ki->name : (ki->module + "::" + ki->name);
        int kidx = static_cast<int>(builder.knob_list.size());
        builder.diff_knobs[canonical] = kidx;
        builder.diff_knobs[ki->name] = kidx;
        builder.knob_list.push_back(ki);
    }

    // Map write_store outputs in step mode
    bool any_write_store = false;
    for (const auto& p : target->params) {
        if (p.role == ParamRole::Store && p.access == AccessMode::Write) {
            if (!p.type.element_type().is_f32()) {
                out.diagnostics.error(p.span, "compile_vjp: write_store outputs must be f32");
                return out;
            }
            builder.write_store_cotangents[p.name] = "_d_" + p.name;
            any_write_store = true;
        }
    }
    if (step_mode && !any_write_store) {
        out.diagnostics.error(target->span, "compile_vjp: void kernel has no write_store<f32, D> output parameters");
        return out;
    }

    VjpBuilder::Env root_env;
    for (const auto& p : target->params) {
        if (p.role == ParamRole::Scalar || p.role == ParamRole::Vector) {
            root_env.raw_vars[p.name] = p.name;
        }
    }
    for (const auto& s : target->body) {
        builder.lower_stmt(s.get(), root_env, true);
        if (builder.failed) return out;
    }

    std::ostringstream bwd;
    builder.emit_backward(bwd);

    const std::string synth_name = "vjp_" + sanitize_vjp_ident(std::string(fn_name));
    std::ostringstream synth_src;
    synth_src << source << "\n";
    if (target->cpu_only) synth_src << "@cpu ";
    synth_src << "@kernel @grid(" << gdim << ") pub fn " << synth_name << "(";
    bool comma = false;
    auto put_param = [&](const std::string& decl) {
        if (comma) synth_src << ", ";
        synth_src << decl;
        comma = true;
    };
    if (!has_grid_param) {
        put_param("_gg: grid<" + std::to_string(gdim) + ">");
    }
    for (const auto& p : target->params) {
        if (step_mode && p.role == ParamRole::Store && p.access == AccessMode::Write) {
            put_param("_d_" + p.name + ": " + store_type_str(p.type, "read_store"));
        } else {
            put_param(p.name + ": " + p.type.to_string());
        }
    }
    if (scalar_mode) {
        put_param("__seed: f32");
    }
    for (const CheckedParam* sp : diff_store_order) {
        put_param("_d_" + sp->name + ": " + store_type_str(sp->type, "rw_store"));
    }
    if (!builder.knob_list.empty()) {
        put_param("__grad_knobs: rw_store<f32, 1>");
    }
    synth_src << ") {\n" << builder.fwd.str() << bwd.str() << "}\n";

    Compiler synth;
    for (const auto& sp : search_paths) synth.add_search_path(sp);
    for (const auto& [mn, ms] : loaded_modules) synth.register_module(mn, ms);
    if (module_resolver) synth.set_module_resolver(module_resolver);

    CompileOptions copts = options;
    copts.runtime_knobs = true;
    copts.entry_name = synth_name;
    copts.compile_all_functions = false;
    CompileResult vjp_res = synth.compile_source(synth_src.str(), file_name, copts);
    if (vjp_res.ok) {
        for (const auto& src_k : kernels) {
            for (const auto& dst_k : vjp_res.kernels) {
                dst_k.adopt_knob_values(src_k);
            }
        }
    }
    return vjp_res;
}

} // namespace brokernel
