// Hints over a parsed module (hints.h).
#include "brokernel/hints.h"

#include <algorithm>
#include <cctype>
#include <set>
#include <string>
#include <unordered_set>
#include <vector>

namespace brokernel {

namespace {

constexpr size_t kManyScalars = 12;
constexpr size_t kFixedReads = 4;

bool isScalarOrVector(const TypeExpr* t) {
    if (!t) return false;
    static const std::unordered_set<std::string> names = {
        "f32", "f64", "i32", "u32", "i64", "u64", "bool", "df32",
        "vec", "vec2", "vec3", "vec4", "ivec2", "ivec3", "ivec4", "uvec2", "uvec3", "uvec4",
    };
    return names.count(t->name) != 0;
}

// read_store / rw_store<f32 | i32 | u32, 1>.
bool isScalarStore1(const TypeExpr* t) {
    if (!t || (t->name != "read_store" && t->name != "rw_store")) return false;
    if (t->args.size() != 2 || !t->args[0].type_arg || !t->args[1].int_arg || *t->args[1].int_arg != 1) return false;
    const std::string& e = t->args[0].type_arg->name;
    return e == "f32" || e == "i32" || e == "u32";
}

// A name in capitals (a constant, declared here or imported).
bool looksConstant(const std::string& name) {
    bool letter = false;
    for (char c : name) {
        if (std::islower(static_cast<unsigned char>(c))) return false;
        if (std::isupper(static_cast<unsigned char>(c))) letter = true;
    }
    return letter;
}

struct StoreUse {
    std::string name;
    size_t fixed = 0;      // reads at a constant index
    bool other = false;    // any other use but being passed whole to a call
    std::set<std::string> labels;
};

class Walker {
public:
    Walker(const std::unordered_set<std::string>& consts, std::vector<StoreUse>& uses) : consts_(consts), uses_(uses) {}

    bool constantIndex(const Expr* e) const {
        if (!e) return false;
        switch (e->kind) {
            case Expr::Kind::IntLit: return true;
            case Expr::Kind::Ident: return consts_.count(e->name) != 0 || looksConstant(e->name);
            case Expr::Kind::Path: return !e->path.empty() && looksConstant(e->path.back());
            case Expr::Kind::Binary:
                return (e->binary_op == BinaryOp::Add || e->binary_op == BinaryOp::Sub) &&
                       constantIndex(e->lhs.get()) && constantIndex(e->rhs.get());
            default: return false;
        }
    }

    // The name of the constant an index starts from, for the note.
    static std::string label(const Expr* e) {
        if (!e) return {};
        if (e->kind == Expr::Kind::Ident) return e->name;
        if (e->kind == Expr::Kind::Path && !e->path.empty()) return e->path.back();
        if (e->kind == Expr::Kind::Binary) return label(e->lhs.get());
        return {};
    }

    StoreUse* useOf(const Expr* e) {
        if (!e || e->kind != Expr::Kind::Ident) return nullptr;
        for (auto& u : uses_) if (u.name == e->name) return &u;
        return nullptr;
    }

    void expr(const Expr* e) {
        if (!e) return;
        if (e->kind == Expr::Kind::Index) {
            if (StoreUse* u = useOf(e->lhs.get())) {
                if (e->args.size() == 1 && constantIndex(e->args[0].get())) {
                    u->fixed++;
                    if (std::string l = label(e->args[0].get()); !l.empty()) u->labels.insert(l);
                } else {
                    u->other = true;
                }
                for (const auto& a : e->args) expr(a.get());
                return;
            }
        }
        if (e->kind == Expr::Kind::Call) {
            // Passed whole to a helper: neither a fixed read nor another use.
            for (const auto& a : e->args) {
                if (!useOf(a.get())) expr(a.get());
            }
            return;
        }
        if (e->kind == Expr::Kind::Ident) {
            if (StoreUse* u = useOf(e)) u->other = true;
            return;
        }
        expr(e->lhs.get());
        expr(e->rhs.get());
        expr(e->cond.get());
        for (const auto& a : e->args) expr(a.get());
        for (const auto& f : e->fields) expr(f.value.get());
    }

    void stmt(const Stmt* s) {
        if (!s) return;
        expr(s->init_expr.get());
        expr(s->assign_target.get());
        expr(s->assign_value.get());
        expr(s->cond.get());
        expr(s->range_start.get());
        expr(s->range_end.get());
        expr(s->range_step.get());
        expr(s->expr.get());
        stmt(s->for_init.get());
        stmt(s->for_step.get());
        for (const auto& b : s->body) stmt(b.get());
        for (const auto& b : s->else_body) stmt(b.get());
    }

private:
    const std::unordered_set<std::string>& consts_;
    std::vector<StoreUse>& uses_;
};

std::string joined(const std::set<std::string>& names, size_t most) {
    std::string out;
    size_t n = 0;
    for (const auto& s : names) {
        if (n == most) { out += ", ..."; break; }
        if (n++) out += ", ";
        out += s;
    }
    return out;
}

} // namespace

void add_module_hints(const ModuleAst& module, DiagnosticBag& out) {
    std::unordered_set<std::string> consts;
    for (const auto& c : module.consts) consts.insert(c.name);

    for (const auto& fn : module.functions) {
        if (fn.is_entry_kernel()) {
            std::vector<std::string> scalars;
            for (const auto& p : fn.params) if (isScalarOrVector(p.type.get())) scalars.push_back(p.name);
            if (scalars.size() >= kManyScalars) {
                out.note(fn.span, "'" + fn.name + "' takes " + std::to_string(scalars.size()) +
                                      " scalar and vector arguments: from JS, pass them by name (" + fn.name +
                                      ".dispatch(grid, { " + scalars[0] + ", " + scalars[1] +
                                      ", ... })), or gather the settings in a struct parameter");
            }
        }

        std::vector<StoreUse> uses;
        std::vector<const ParamDecl*> params;
        for (const auto& p : fn.params) {
            if (isScalarStore1(p.type.get())) {
                uses.push_back({p.name});
                params.push_back(&p);
            }
        }
        if (uses.empty()) continue;
        Walker w(consts, uses);
        for (const auto& s : fn.body) w.stmt(s.get());
        for (size_t i = 0; i < uses.size(); ++i) {
            const StoreUse& u = uses[i];
            if (u.other || u.fixed < kFixedReads) continue;
            out.note(params[i]->span,
                     "'" + u.name + "' is read only at fixed indices (" + joined(u.labels, 4) +
                         "): a struct (pub struct, passed by value from a JS object of its fields) "
                         "names each setting and its type");
        }
    }
}

} // namespace brokernel
