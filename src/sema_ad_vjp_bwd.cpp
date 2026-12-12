// Reverse-mode pullback emission for CompileResult::compile_vjp.
#include "sema_ad_vjp_internal.h"

#include <iomanip>

namespace brokernel::detail {

std::string vjp_fmt_float(double v, ScalarKind sk) {
    std::ostringstream oss;
    oss << std::setprecision(9) << v;
    std::string s = oss.str();
    if (s.find('.') == std::string::npos && s.find('e') == std::string::npos && s.find('E') == std::string::npos) {
        s += ".0";
    }
    if (sk == ScalarKind::F64) s += "f64";
    return s;
}

std::string vjp_zero_literal(const Type& t) {
    if (t.is_scalar()) {
        if (t.is_float()) return vjp_fmt_float(0.0, t.scalar);
        if (t.is_bool()) return "false";
        if (t.scalar == ScalarKind::U32) return "0u";
        return "0";
    }
    if (t.is_vector()) {
        return t.to_string() + "(" + vjp_zero_literal(Type::scalar_type(t.scalar)) + ")";
    }
    return "0.0";
}

void emit_vjp_backward(const std::vector<VjpTapeNode>& tape,
                       const std::vector<VjpOutputSeed>& seeds,
                       const std::vector<const ConstInfo*>& knob_list,
                       std::ostringstream& bwd) {
    for (size_t i = 0; i < tape.size(); ++i) {
        if (!tape[i].active) continue;
        bwd << "    var _adj_" << i << ": " << tape[i].type.to_string() << " = " << vjp_zero_literal(tape[i].type) << ";\n";
    }
    for (size_t k = 0; k < knob_list.size(); ++k) {
        bwd << "    var _ak_" << k << ": " << knob_list[k]->type.to_string() << " = " << vjp_zero_literal(knob_list[k]->type) << ";\n";
    }

    for (const auto& sd : seeds) {
        if (sd.val_id < 0 || !tape[static_cast<size_t>(sd.val_id)].active) continue;
        if (sd.mask_var.empty()) {
            bwd << "    _adj_" << sd.val_id << " += " << sd.seed_expr << ";\n";
        } else {
            bwd << "    if (" << sd.mask_var << ") { _adj_" << sd.val_id << " += " << sd.seed_expr << "; }\n";
        }
    }

    auto add_adj = [&](int id, const std::string& expr) {
        if (id >= 0 && tape[static_cast<size_t>(id)].active) {
            bwd << "    _adj_" << id << " += " << expr << ";\n";
        }
    };

    for (int idx = static_cast<int>(tape.size()) - 1; idx >= 0; --idx) {
        const VjpTapeNode& n = tape[static_cast<size_t>(idx)];
        if (!n.active) continue;
        const std::string g = "_adj_" + std::to_string(idx);
        const std::string y = n.name;

        switch (n.op) {
            case VjpTapeNode::Op::Const:
                break;

            case VjpTapeNode::Op::StoreRead: {
                std::string coords;
                for (size_t c = 0; c < n.coord_exprs.size(); ++c) {
                    if (c > 0) coords += ", ";
                    coords += n.coord_exprs[c];
                }
                if (n.mask_var.empty()) {
                    bwd << "    if (" << g << " != 0.0) { _d_" << n.aux_name << ".atomic_add(" << coords << ", " << g << "); }\n";
                } else {
                    bwd << "    if (" << n.mask_var << " && " << g << " != 0.0) { _d_" << n.aux_name << ".atomic_add(" << coords << ", " << g << "); }\n";
                }
                break;
            }

            case VjpTapeNode::Op::KnobRead:
                if (n.knob_idx >= 0) {
                    if (n.mask_var.empty()) {
                        bwd << "    _ak_" << n.knob_idx << " += " << g << ";\n";
                    } else {
                        bwd << "    if (" << n.mask_var << ") { _ak_" << n.knob_idx << " += " << g << "; }\n";
                    }
                }
                break;

            case VjpTapeNode::Op::UnaryNeg:
                add_adj(n.args[0], "-" + g);
                break;

            case VjpTapeNode::Op::Add:
                add_adj(n.args[0], g);
                add_adj(n.args[1], g);
                break;

            case VjpTapeNode::Op::Sub:
                add_adj(n.args[0], g);
                add_adj(n.args[1], "-" + g);
                break;

            case VjpTapeNode::Op::Mul: {
                const std::string& a = tape[static_cast<size_t>(n.args[0])].name;
                const std::string& b = tape[static_cast<size_t>(n.args[1])].name;
                add_adj(n.args[0], g + " * " + b);
                add_adj(n.args[1], g + " * " + a);
                break;
            }

            case VjpTapeNode::Op::Div: {
                const std::string& a = tape[static_cast<size_t>(n.args[0])].name;
                const std::string& b = tape[static_cast<size_t>(n.args[1])].name;
                add_adj(n.args[0], g + " / " + b);
                add_adj(n.args[1], "-(" + g + " * " + a + ") / (" + b + " * " + b + ")");
                break;
            }

            case VjpTapeNode::Op::Select: {
                std::string z = vjp_zero_literal(n.type);
                add_adj(n.args[0], "(" + n.aux_name + " ? " + g + " : " + z + ")");
                add_adj(n.args[1], "(" + n.aux_name + " ? " + z + " : " + g + ")");
                break;
            }

            case VjpTapeNode::Op::CastFloat: {
                const Type& st = tape[static_cast<size_t>(n.args[0])].type;
                add_adj(n.args[0], "(" + g + " as " + st.to_string() + ")");
                break;
            }

            case VjpTapeNode::Op::VecMake: {
                static const char* kC[4] = {"x", "y", "z", "w"};
                uint32_t lane = 0;
                for (size_t i = 0; i < n.args.size(); ++i) {
                    int aid = n.args[i];
                    const Type& at = tape[static_cast<size_t>(aid)].type;
                    if (at.is_scalar()) {
                        add_adj(aid, g + "." + kC[lane]);
                        lane += 1;
                    } else if (at.is_vector()) {
                        std::string sw;
                        for (uint32_t c = 0; c < at.dimension; ++c) sw += kC[lane + c];
                        add_adj(aid, g + "." + sw);
                        lane += at.dimension;
                    }
                }
                break;
            }

            case VjpTapeNode::Op::FieldRead: {
                int aid = n.args[0];
                if (aid >= 0 && tape[static_cast<size_t>(aid)].active) {
                    bwd << "    _adj_" << aid << "." << n.aux_name << " += " << g << ";\n";
                }
                break;
            }

            case VjpTapeNode::Op::Builtin: {
                const std::string& fn = n.aux_name;
                if (n.args.size() == 1) {
                    int ia = n.args[0];
                    const std::string& x = tape[static_cast<size_t>(ia)].name;
                    if (fn == "fract") add_adj(ia, g);
                    else if (fn == "sin") add_adj(ia, g + " * cos(" + x + ")");
                    else if (fn == "cos") add_adj(ia, "-" + g + " * sin(" + x + ")");
                    else if (fn == "tan") add_adj(ia, g + " / (cos(" + x + ") * cos(" + x + "))");
                    else if (fn == "asin") add_adj(ia, g + " / sqrt(max(1.0 - " + x + " * " + x + ", 1e-12))");
                    else if (fn == "acos") add_adj(ia, "-" + g + " / sqrt(max(1.0 - " + x + " * " + x + ", 1e-12))");
                    else if (fn == "atan") add_adj(ia, g + " / (1.0 + " + x + " * " + x + ")");
                    else if (fn == "sinh") add_adj(ia, g + " * cosh(" + x + ")");
                    else if (fn == "cosh") add_adj(ia, g + " * sinh(" + x + ")");
                    else if (fn == "tanh") add_adj(ia, g + " * (1.0 - " + y + " * " + y + ")");
                    else if (fn == "exp") add_adj(ia, g + " * " + y);
                    else if (fn == "exp2") add_adj(ia, g + " * " + y + " * 0.69314718");
                    else if (fn == "log") add_adj(ia, g + " / " + x);
                    else if (fn == "log2") add_adj(ia, g + " * 1.44269504 / " + x);
                    else if (fn == "sqrt") add_adj(ia, g + " / max(2.0 * " + y + ", 1e-12)");
                    else if (fn == "inversesqrt") add_adj(ia, "-0.5 * " + g + " * " + y + " / " + x);
                    else if (fn == "abs") add_adj(ia, g + " * sign(" + x + ")");
                    else if (fn == "length") add_adj(ia, "(" + x + " / max(" + y + ", 1e-12)) * " + g);
                    else if (fn == "normalize") {
                        std::string invl = "1.0 / max(length(" + x + "), 1e-12)";
                        add_adj(ia, "(" + g + " - " + y + " * dot(" + y + ", " + g + ")) * (" + invl + ")");
                    }
                } else if (n.args.size() == 2) {
                    int ia = n.args[0], ib = n.args[1];
                    const std::string& a = tape[static_cast<size_t>(ia)].name;
                    const std::string& b = tape[static_cast<size_t>(ib)].name;
                    if (fn == "pow") {
                        add_adj(ia, g + " * " + b + " * pow(max(" + a + ", 1e-12), " + b + " - 1.0)");
                        if (tape[static_cast<size_t>(ib)].active) {
                            add_adj(ib, g + " * " + y + " * log(max(" + a + ", 1e-12))");
                        }
                    } else if (fn == "atan" || fn == "atan2") {
                        std::string den = "(" + a + " * " + a + " + " + b + " * " + b + ")";
                        add_adj(ia, g + " * " + b + " / " + den);
                        add_adj(ib, "-" + g + " * " + a + " / " + den);
                    } else if (fn == "min") {
                        std::string m = "step(" + a + ", " + b + ")";
                        add_adj(ia, g + " * " + m);
                        add_adj(ib, g + " * (1.0 - " + m + ")");
                    } else if (fn == "max") {
                        std::string m = "step(" + a + ", " + b + ")";
                        add_adj(ia, g + " * (1.0 - " + m + ")");
                        add_adj(ib, g + " * " + m);
                    } else if (fn == "dot") {
                        add_adj(ia, b + " * " + g);
                        add_adj(ib, a + " * " + g);
                    } else if (fn == "cross") {
                        add_adj(ia, "cross(" + b + ", " + g + ")");
                        add_adj(ib, "cross(" + g + ", " + a + ")");
                    } else if (fn == "distance") {
                        std::string dir = "((" + a + " - " + b + ") / max(" + y + ", 1e-12)) * " + g;
                        add_adj(ia, dir);
                        add_adj(ib, "-(" + dir + ")");
                    }
                } else if (n.args.size() == 3) {
                    int ia = n.args[0], ib = n.args[1], ic = n.args[2];
                    const std::string& a = tape[static_cast<size_t>(ia)].name;
                    const std::string& b = tape[static_cast<size_t>(ib)].name;
                    const std::string& c = tape[static_cast<size_t>(ic)].name;
                    if (fn == "fma") {
                        add_adj(ia, g + " * " + b);
                        add_adj(ib, g + " * " + a);
                        add_adj(ic, g);
                    } else if (fn == "mix") {
                        add_adj(ia, g + " * (1.0 - " + c + ")");
                        add_adj(ib, g + " * " + c);
                        if (tape[static_cast<size_t>(ic)].active) {
                            const Type& ct = tape[static_cast<size_t>(ic)].type;
                            if (ct.is_scalar() && n.type.is_vector()) {
                                add_adj(ic, "dot(" + g + ", " + b + " - " + a + ")");
                            } else {
                                add_adj(ic, g + " * (" + b + " - " + a + ")");
                            }
                        }
                    } else if (fn == "clamp") {
                        std::string above_lo = "step(" + b + ", " + a + ")";
                        std::string below_hi = "step(" + a + ", " + c + ")";
                        std::string in_mid = "(" + above_lo + " * " + below_hi + ")";
                        add_adj(ia, g + " * " + in_mid);
                        add_adj(ib, g + " * (1.0 - " + above_lo + ")");
                        add_adj(ic, g + " * (" + above_lo + " * (1.0 - " + below_hi + "))");
                    } else if (fn == "smoothstep") {
                        std::string span = "(" + b + " - " + a + ")";
                        std::string raw_u = "((" + c + " - " + a + ") / " + span + ")";
                        std::string u = "clamp(" + raw_u + ", 0.0, 1.0)";
                        std::string mask = "(step(0.0, " + raw_u + ") * step(" + raw_u + ", 1.0))";
                        std::string du = "(" + g + " * 6.0 * " + u + " * (1.0 - " + u + ") * " + mask + " / " + span + ")";
                        add_adj(ic, du);
                        add_adj(ia, "-" + du + " * (1.0 - " + u + ")");
                        add_adj(ib, "-" + du + " * " + u);
                    }
                }
                break;
            }
        }
    }

    static const char* kC[4] = {"x", "y", "z", "w"};
    uint32_t slot = 0;
    for (size_t k = 0; k < knob_list.size(); ++k) {
        const Type& kt = knob_list[k]->type;
        if (kt.is_scalar()) {
            bwd << "    if (_ak_" << k << " != 0.0) { __grad_knobs.atomic_add(" << slot << ", _ak_" << k << "); }\n";
            slot += 1;
        } else {
            for (uint32_t c = 0; c < kt.dimension; ++c) {
                bwd << "    if (_ak_" << k << "." << kC[c] << " != 0.0) { __grad_knobs.atomic_add("
                    << (slot + c) << ", _ak_" << k << "." << kC[c] << "); }\n";
            }
            slot += kt.dimension;
        }
    }
}

} // namespace brokernel::detail
