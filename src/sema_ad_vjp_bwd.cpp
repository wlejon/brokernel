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

namespace {

void emit_tape_reverse(const std::vector<VjpTapeNode>& tape,
                       const std::string& adj_prefix,
                       const std::string& outer_adj_prefix,
                       const std::string& loop_next_prefix,
                       const std::string& indent,
                       std::ostringstream& bwd) {
    auto add_adj = [&](int id, const std::string& expr) {
        if (id >= 0 && tape[static_cast<size_t>(id)].active) {
            bwd << indent << adj_prefix << id << " += " << expr << ";\n";
        }
    };

    for (int idx = static_cast<int>(tape.size()) - 1; idx >= 0; --idx) {
        const VjpTapeNode& n = tape[static_cast<size_t>(idx)];
        if (!n.active) continue;
        const std::string g = adj_prefix + std::to_string(idx);
        const std::string y = n.name;

        switch (n.op) {
            case VjpTapeNode::Op::Const:
            case VjpTapeNode::Op::LoopOut:
                break;

            case VjpTapeNode::Op::LoopVarIn:
                if (!loop_next_prefix.empty() && n.loop_var_idx >= 0) {
                    bwd << indent << loop_next_prefix << n.loop_var_idx << " += " << g << ";\n";
                }
                break;

            case VjpTapeNode::Op::LoopOuterRef:
                if (!outer_adj_prefix.empty() && n.loop_var_idx >= 0) {
                    bwd << indent << outer_adj_prefix << n.loop_var_idx << " += " << g << ";\n";
                }
                break;

            case VjpTapeNode::Op::DynamicLoop: {
                if (!n.dyn_loop) break;
                const VjpDynamicLoop& dl = *n.dyn_loop;
                const std::string lid = std::to_string(dl.loop_id);
                const std::string ladj_pfx = "_ladj_" + lid + "_";
                const std::string lnext_pfx = "_lnxt_" + lid + "_";
                const std::string badj_pfx = "_badj_" + lid + "_";
                const std::string ind2 = indent + "    ";

                for (size_t m = 0; m < dl.diff_vars.size(); ++m) {
                    const auto& dv = dl.diff_vars[m];
                    std::string init_expr = (dv.out_outer_id >= 0 && tape[static_cast<size_t>(dv.out_outer_id)].active)
                                                ? (adj_prefix + std::to_string(dv.out_outer_id))
                                                : vjp_zero_literal(dv.type);
                    bwd << indent << "var " << ladj_pfx << m << ": " << dv.type.to_string()
                        << " = " << init_expr << ";\n";
                }

                std::string loop_ind = indent;
                if (!dl.mask_var.empty()) {
                    bwd << indent << "if (" << dl.mask_var << ") {\n";
                    loop_ind = indent + "    ";
                }
                const std::string inner_ind = loop_ind + "    ";
                bwd << loop_ind << "for (var _rk_" << lid << ": i32 = " << dl.count_var
                    << " - 1; _rk_" << lid << " >= 0; _rk_" << lid << " -= 1) {\n";

                // Restore per-iteration checkpointed loop-carried state.
                for (const auto& dv : dl.diff_vars) {
                    bwd << inner_ind << dv.state_var << " = " << dv.tape_var << "[_rk_" << lid << "];\n";
                }
                for (const auto& rv : dl.raw_vars) {
                    bwd << inner_ind << rv.state_var << " = " << rv.tape_var << "[_rk_" << lid << "];\n";
                }

                // Recompute this single iteration's forward intermediates in registers.
                bwd << dl.body_fwd_code;

                // Allocate local adjoints for this iteration's body tape.
                for (size_t bi = 0; bi < dl.body_tape.size(); ++bi) {
                    if (!dl.body_tape[bi].active) continue;
                    bwd << inner_ind << "var " << badj_pfx << bi << ": " << dl.body_tape[bi].type.to_string()
                        << " = " << vjp_zero_literal(dl.body_tape[bi].type) << ";\n";
                }
                for (size_t m = 0; m < dl.diff_vars.size(); ++m) {
                    const auto& dv = dl.diff_vars[m];
                    bwd << inner_ind << "var " << lnext_pfx << m << ": " << dv.type.to_string()
                        << " = " << vjp_zero_literal(dv.type) << ";\n";
                    if (dv.body_end_id >= 0 && dl.body_tape[static_cast<size_t>(dv.body_end_id)].active) {
                        bwd << inner_ind << badj_pfx << dv.body_end_id << " += " << ladj_pfx << m << ";\n";
                    }
                }
                for (const auto& sd : dl.body_seeds) {
                    if (sd.val_id < 0 || !dl.body_tape[static_cast<size_t>(sd.val_id)].active) continue;
                    if (sd.mask_var.empty()) {
                        bwd << inner_ind << badj_pfx << sd.val_id << " += " << sd.seed_expr << ";\n";
                    } else {
                        bwd << inner_ind << "if (" << sd.mask_var << ") { "
                            << badj_pfx << sd.val_id << " += " << sd.seed_expr << "; }\n";
                    }
                }

                // Reverse sweep of this single iteration.
                emit_tape_reverse(dl.body_tape, badj_pfx, adj_prefix, lnext_pfx, inner_ind, bwd);

                for (size_t m = 0; m < dl.diff_vars.size(); ++m) {
                    bwd << inner_ind << ladj_pfx << m << " = " << lnext_pfx << m << ";\n";
                }
                bwd << loop_ind << "}\n";
                if (!dl.mask_var.empty()) {
                    bwd << indent << "}\n";
                }

                // Propagate final pre-loop carried adjoints back to pre-loop outer nodes.
                for (size_t m = 0; m < dl.diff_vars.size(); ++m) {
                    const auto& dv = dl.diff_vars[m];
                    add_adj(dv.pre_outer_id, ladj_pfx + std::to_string(m));
                }
                (void)ind2;
                break;
            }

            case VjpTapeNode::Op::StoreRead: {
                std::string coords;
                for (size_t c = 0; c < n.coord_exprs.size(); ++c) {
                    if (c > 0) coords += ", ";
                    coords += n.coord_exprs[c];
                }
                if (n.mask_var.empty()) {
                    bwd << indent << "if (" << g << " != 0.0) { _d_" << n.aux_name
                        << ".atomic_add(" << coords << ", " << g << "); }\n";
                } else {
                    bwd << indent << "if (" << n.mask_var << " && " << g << " != 0.0) { _d_" << n.aux_name
                        << ".atomic_add(" << coords << ", " << g << "); }\n";
                }
                break;
            }

            case VjpTapeNode::Op::KnobRead:
                if (n.knob_idx >= 0) {
                    if (n.mask_var.empty()) {
                        bwd << indent << "_ak_" << n.knob_idx << " += " << g << ";\n";
                    } else {
                        bwd << indent << "if (" << n.mask_var << ") { _ak_" << n.knob_idx << " += " << g << "; }\n";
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
                    bwd << indent << adj_prefix << aid << "." << n.aux_name << " += " << g << ";\n";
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
}

} // namespace

void emit_vjp_backward(const std::vector<VjpTapeNode>& tape,
                       const std::vector<VjpOutputSeed>& seeds,
                       const std::vector<const ConstInfo*>& knob_list,
                       std::ostringstream& bwd,
                       bool subgroup_reduce_knobs) {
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

    emit_tape_reverse(tape, "_adj_", "", "", "    ", bwd);

    static const char* kC[4] = {"x", "y", "z", "w"};
    uint32_t slot = 0;
    if (subgroup_reduce_knobs && !knob_list.empty()) {
        bwd << "    let _vsg_lane: i32 = subgroup_invocation_id();\n";
        bwd << "    let _vsg_elect: bool = (_vsg_lane == subgroup_broadcast_first(_vsg_lane));\n";
        for (size_t k = 0; k < knob_list.size(); ++k) {
            const Type& kt = knob_list[k]->type;
            if (kt.is_scalar()) {
                bwd << "    let _vsg_k" << slot << ": f32 = subgroup_add(_ak_" << k << ");\n";
                bwd << "    if (_vsg_elect && _vsg_k" << slot << " != 0.0) { __grad_knobs.atomic_add("
                    << slot << ", _vsg_k" << slot << "); }\n";
                slot += 1;
            } else {
                for (uint32_t c = 0; c < kt.dimension; ++c) {
                    const uint32_t sidx = slot + c;
                    bwd << "    let _vsg_k" << sidx << ": f32 = subgroup_add(_ak_" << k << "." << kC[c] << ");\n";
                    bwd << "    if (_vsg_elect && _vsg_k" << sidx << " != 0.0) { __grad_knobs.atomic_add("
                        << sidx << ", _vsg_k" << sidx << "); }\n";
                }
                slot += kt.dimension;
            }
        }
    } else {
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
}

} // namespace brokernel::detail
