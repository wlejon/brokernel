#include "lowering_internal.h"
#include <algorithm>
#include <brass/target/host_cpu.hpp>
namespace brokernel {
namespace detail {
static brass::BasicBlock* new_block(brass::Builder& b, std::string_view name) {
    brass::BasicBlock* prev = b.current_block();
    brass::BasicBlock* bb = b.append_block(name);
    if (prev) b.position_at_end(prev);
    return bb;
}
static bool stmt_is_heavy_for_vbranch(const Stmt* s) {
    if (!s) return false;
    switch (s->kind) {
        case Stmt::Kind::ForRange:
        case Stmt::Kind::ForC:
        case Stmt::Kind::While:
            return true;
        case Stmt::Kind::If:
            for (const auto& c : s->body) if (stmt_is_heavy_for_vbranch(c.get())) return true;
            for (const auto& c : s->else_body) if (stmt_is_heavy_for_vbranch(c.get())) return true;
            return false;
        case Stmt::Kind::Block:
            for (const auto& c : s->body) if (stmt_is_heavy_for_vbranch(c.get())) return true;
            return false;
        default:
            return false;
    }
}
static bool stmts_are_heavy_for_vbranch(const std::vector<StmtPtr>& stmts) {
    if (stmts.size() >= 12) return true;
    for (const auto& s : stmts) if (stmt_is_heavy_for_vbranch(s.get())) return true;
    return false;
}
void MirBodyLowerer::lower_stmt_list(const std::vector<StmtPtr>& stmts) {
    lower_stmt_span(std::span<const StmtPtr>(stmts));
}
void MirBodyLowerer::lower_stmt_span(std::span<const StmtPtr> stmts) {
    for (size_t i = 0; i < stmts.size(); ++i) {
        const Stmt* s = stmts[i].get();
        if (!s) continue;
        lower_stmt(s);
        if (s->kind == Stmt::Kind::Return || s->kind == Stmt::Kind::Break || s->kind == Stmt::Kind::Continue) {
            break;
        }
        // If `s` could have executed an early return inside a branch and there are more statements in this block,
        // guard the rest of the statements with `if (!__has_returned) { ... }` without cloning AST subtrees.
        if (i + 1 < stmts.size() && stmt_has_return(s) && has_returned_var_id >= 0) {
            brass::Value* has_ret = var_values[has_returned_var_id][0];
            brass::Value* not_ret = b.build_eq(has_ret, b.build_iconst_i32(0));
            if (!loop_stack.empty()) {
                const auto& lctx = loop_stack.back();
                not_ret = b.build_and(not_ret, b.build_eq(var_values[lctx.broke_var_id][0], b.build_iconst_i32(0)));
                not_ret = b.build_and(not_ret, b.build_eq(var_values[lctx.cont_var_id][0], b.build_iconst_i32(0)));
            }
            const auto rest = stmts.subspan(i + 1);
            lower_branch(not_ret, [&] { lower_stmt_span(rest); }, nullptr, /*guard_heavy_arms=*/rest.size() >= 6);
            break;
        }
    }
}
void MirBodyLowerer::lower_branch(brass::Value* cond, const std::function<void()>& then_arm,
                                  const std::function<void()>& else_arm, bool guard_heavy_arms) {
    if (const brass::Instruction* def = cond->is_instruction() ? cond->defining_instruction() : nullptr;
        def && def->opcode() == brass::Opcode::iconst_i32) {
        if (def->imm_i32() != 0) {
            then_arm();
        } else if (else_arm) {
            else_arm();
        }
        return;
    }
    auto vars_before = var_values;
    auto live_ids = sorted_live_var_ids();
    if (Ops::is_varying(cond)) {
        brass::Value* outer = b.mask;
        auto run_guarded_arm = [&](brass::Value* arm_mask, const std::function<void()>& arm) {
            if (!guard_heavy_arms) {
                b.mask = arm_mask;
                arm();
                return;
            }
            brass::BasicBlock* run_bb = new_block(b, "varm_run");
            brass::BasicBlock* done_bb = new_block(b, "varm_done");
            brass::BasicBlock* skip_from = b.current_block();
            auto before_arm = var_values;
            b.build_br_if(b.any(arm_mask), run_bb, done_bb);
            b.position_at_end(run_bb);
            b.mask = arm_mask;
            arm();
            brass::BasicBlock* run_end = b.current_block();
            auto after_arm = var_values;
            struct Join { int id; size_t k; brass::Value* phi; brass::Value* merged; };
            std::vector<Join> joins;
            b.position_at_end(run_end);
            var_values = before_arm;
            for (int id : live_ids) {
                auto& vb = before_arm[id];
                auto& va = after_arm[id];
                for (size_t k = 0; k < vb.size() && k < va.size(); ++k) {
                    if (va[k] != vb[k]) {
                        brass::Value* merged = b.build_select(arm_mask, va[k], vb[k]);
                        brass::Value* phi = b.add_block_param(done_bb, merged->type());
                        joins.push_back({id, k, phi, merged});
                        var_values[id][k] = phi;
                    }
                }
            }
            if (!joins.empty()) {
                // Rewrite skip edge of br_if in skip_from to pass pre-arm values.
                brass::Instruction* br = skip_from->terminator();
                if (br && br->opcode() == brass::Opcode::br_if) {
                    std::vector<brass::Value*> skip_args;
                    b.position_at_end(skip_from);
                    // Insert any widening before the terminator.
                    for (const Join& j : joins) {
                        brass::Value* sv = before_arm[j.id][j.k];
                        if (sv->type() != j.phi->type()) {
                            b.builder().position_before(br);
                            sv = b.coerce(sv, j.phi->type());
                        }
                        skip_args.push_back(sv);
                    }
                    br->false_target().args = std::move(skip_args);
                }
            }
            b.position_at_end(run_end);
            std::vector<brass::Value*> run_args;
            run_args.reserve(joins.size());
            for (const Join& j : joins) {
                run_args.push_back(j.merged);
            }
            b.build_br(done_bb, run_args);
            b.position_at_end(done_bb);
        };
        brass::Value* then_mask = outer ? b.build_and(outer, cond) : cond;
        if (guard_heavy_arms) {
            run_guarded_arm(then_mask, then_arm);
            if (else_arm) {
                brass::Value* inv = b.build_not(cond);
                brass::Value* else_mask = outer ? b.build_and(outer, inv) : inv;
                run_guarded_arm(else_mask, else_arm);
            }
            b.mask = outer;
            return;
        }
        b.mask = then_mask;
        then_arm();
        auto vars_then = var_values;
        var_values = vars_before;
        if (else_arm) {
            brass::Value* inv = b.build_not(cond);
            b.mask = outer ? b.build_and(outer, inv) : inv;
            else_arm();
        }
        auto vars_else = var_values;
        b.mask = outer;
        var_values = vars_before;
        for (int id : live_ids) {
            auto& vt = vars_then[id];
            auto& ve = vars_else[id];
            for (size_t k = 0; k < vt.size() && k < ve.size(); ++k) {
                if (vt[k] != ve[k]) var_values[id][k] = b.build_select(cond, vt[k], ve[k]);
            }
        }
        return;
    }
    brass::BasicBlock* then_bb = new_block(b, "if_then");
    brass::BasicBlock* merge_bb = new_block(b, "if_merge");
    if (!else_arm) {
        brass::Instruction* br = b.build_br_if(cond, then_bb, merge_bb);
        b.position_at_end(then_bb);
        // var_values already equals vars_before on entry to then_arm.
        then_arm();
        brass::BasicBlock* then_end = b.current_block();
        auto vars_then = std::move(var_values);
        var_values = std::move(vars_before);
        // A value varying on one side is varying after the merge: the uniform
        // side is broadcast at the end of its arm.
        struct Join { int id; size_t k; brass::Value* phi; brass::Value* then_v; brass::Value* else_v; };
        std::vector<Join> joins;
        for (int id : live_ids) {
            const auto& vt = vars_then.at(id);
            const auto& ve = var_values.at(id);
            for (size_t k = 0; k < vt.size() && k < ve.size(); ++k) {
                if (vt[k] != ve[k]) {
                    brass::Value* phi = b.add_block_param(merge_bb, Ops::merge_type(vt[k], ve[k]));
                    joins.push_back({id, k, phi, vt[k], ve[k]});
                    var_values[id][k] = phi;
                }
            }
        }
        std::vector<brass::Value*> args;
        args.reserve(joins.size());
        b.position_at_end(then_end);
        for (const Join& j : joins) args.push_back(b.coerce(j.then_v, j.phi->type()));
        b.build_br(merge_bb, args);
        if (!joins.empty()) {
            args.clear();
            for (const Join& j : joins) {
                brass::Value* ev = j.else_v;
                if (ev->type() != j.phi->type()) {
                    b.builder().position_before(br);
                    ev = b.coerce(ev, j.phi->type());
                }
                args.push_back(ev);
            }
            br->false_target().args = std::move(args);
        }
        b.position_at_end(merge_bb);
        return;
    }
    brass::BasicBlock* else_bb = new_block(b, "if_else");
    b.build_br_if(cond, then_bb, else_bb);
    b.position_at_end(then_bb);
    // var_values already equals vars_before on entry to then_arm.
    then_arm();
    brass::BasicBlock* then_end = b.current_block();
    auto vars_then = std::move(var_values);
    b.position_at_end(else_bb);
    var_values = vars_before;
    else_arm();
    brass::BasicBlock* else_end = b.current_block();
    auto vars_else = std::move(var_values);
    var_values = std::move(vars_before);
    // A value varying on one side is varying after the merge: the uniform
    // side is broadcast at the end of its arm.
    struct Join { int id; size_t k; brass::Value* phi; brass::Value* then_v; brass::Value* else_v; };
    std::vector<Join> joins;
    for (int id : live_ids) {
        const auto& vt = vars_then.at(id);
        const auto& ve = vars_else.at(id);
        for (size_t k = 0; k < vt.size() && k < ve.size(); ++k) {
            if (vt[k] != ve[k]) {
                brass::Value* phi = b.add_block_param(merge_bb, Ops::merge_type(vt[k], ve[k]));
                joins.push_back({id, k, phi, vt[k], ve[k]});
                var_values[id][k] = phi;
            }
        }
    }
    std::vector<brass::Value*> args;
    args.reserve(joins.size());
    b.position_at_end(then_end);
    for (const Join& j : joins) args.push_back(b.coerce(j.then_v, j.phi->type()));
    b.build_br(merge_bb, args);
    args.clear();
    b.position_at_end(else_end);
    for (const Join& j : joins) args.push_back(b.coerce(j.else_v, j.phi->type()));
    b.build_br(merge_bb, args);
    b.position_at_end(merge_bb);
}
static void collect_mut_borrows(const Expr* e, std::set<std::string>& out) {
    if (!e) return;
    if (e->kind == Expr::Kind::Borrow && e->is_mut && e->lhs) {
        const Expr* t = e->lhs.get();
        while (t && (t->kind == Expr::Kind::Field || t->kind == Expr::Kind::Index) &&
               !(t->kind == Expr::Kind::Index && t->lhs->resolved_type.is_store()) &&
               !t->lhs->resolved_type.is_block()) {
            t = t->lhs.get();
        }
        if (t && t->kind == Expr::Kind::Ident) out.insert(t->name);
    }
    collect_mut_borrows(e->lhs.get(), out);
    collect_mut_borrows(e->rhs.get(), out);
    collect_mut_borrows(e->cond.get(), out);
    for (const auto& a : e->args) collect_mut_borrows(a.get(), out);
    for (const auto& f : e->fields) collect_mut_borrows(f.value.get(), out);
}

// The names of the variables `s` assigns (a store's or a buffer's elements
// are not variables).
void collect_assigned_names(const Stmt* s, std::set<std::string>& out) {
    if (!s) return;
    if (s->kind == Stmt::Kind::Assign) {
        const Expr* t = s->assign_target.get();
        while (t && (t->kind == Expr::Kind::Field || t->kind == Expr::Kind::Index) &&
               !(t->kind == Expr::Kind::Index && t->lhs->resolved_type.is_store()) &&
               !t->lhs->resolved_type.is_block()) {
            t = t->lhs.get();
        }
        if (t && t->kind == Expr::Kind::Ident) out.insert(t->name);
    }
    collect_mut_borrows(s->init_expr.get(), out);
    collect_mut_borrows(s->assign_target.get(), out);
    collect_mut_borrows(s->assign_value.get(), out);
    collect_mut_borrows(s->cond.get(), out);
    collect_mut_borrows(s->range_start.get(), out);
    collect_mut_borrows(s->range_end.get(), out);
    collect_mut_borrows(s->expr.get(), out);
    for (const auto& c : s->body) collect_assigned_names(c.get(), out);
    for (const auto& c : s->else_body) collect_assigned_names(c.get(), out);
    collect_assigned_names(s->for_init.get(), out);
    collect_assigned_names(s->for_step.get(), out);
}

static std::vector<const Stmt*> loop_writers(const Stmt* s) {
    std::vector<const Stmt*> w;
    for (const auto& c : s->body) w.push_back(c.get());
    if (s->for_step) w.push_back(s->for_step.get());
    return w;
}

void MirBodyLowerer::lower_loop(int broke_var_id, int cont_var_id, int counter_var_id,
                                const std::vector<const Stmt*>& writers,
                                const std::function<brass::Value*()>& cond_fn,
                                const std::function<void()>& body_fn, const std::function<void()>& step_fn) {
    const int seq = loop_seq++;
    std::set<int> carried = {broke_var_id, cont_var_id, counter_var_id, has_returned_var_id, ret_val_var_id};
    {
        std::set<std::string> names;
        for (const Stmt* w : writers) collect_assigned_names(w, names);
        for (const auto& n : names) {
            int vid = lookup_var_id(n);
            if (vid >= 0 && !shared_places.count(vid) && !block_places.count(vid) && !local_places.count(vid)) {
                carried.insert(vid);
            }
        }
    }
    std::vector<int> live_ids;
    for (int id : sorted_live_var_ids()) {
        if (carried.count(id)) live_ids.push_back(id);
    }
    if (vplan) {
        for (int id : live_ids) {
            auto& leaves = var_values[id];
            for (size_t k = 0; k < leaves.size(); ++k) {
                if (vplan->widen.count({seq, id, k})) leaves[k] = b.widen(leaves[k]);
            }
        }
    }
    std::vector<brass::Value*> init_args = pack_var_ids(live_ids);
    brass::BasicBlock* head_bb = new_block(b, "loop_head");
    brass::BasicBlock* body_bb = new_block(b, "loop_body");
    brass::BasicBlock* exit_bb = new_block(b, "loop_exit");
    b.build_br(head_bb, init_args);
    for (int id : live_ids) {
        for (auto& leaf : var_values[id]) {
            leaf = b.add_block_param(head_bb, leaf->type());
        }
    }
    auto vars_at_head = var_values;
    b.position_at_end(head_bb);
    brass::Value* cond = cond_fn();
    brass::Value* go = b.build_eq(var_values[broke_var_id][0], b.build_iconst_i32(0));
    if (has_returned_var_id >= 0) {
        go = b.build_and(go, b.build_eq(var_values[has_returned_var_id][0], b.build_iconst_i32(0)));
    }
    cond = b.build_and(go, cond);
    // A varying condition: lanes leave at different iterations. The loop runs
    // while any lane of the enclosing ones is still in it, its body under
    // those lanes, and a lane that has left keeps its values.
    const bool varying = Ops::is_varying(cond);
    brass::Value* outer = b.mask;
    brass::Value* active = (varying && outer) ? b.build_and(outer, cond) : cond;
    b.build_br_if(varying ? b.any(active) : cond, body_bb, exit_bb);
    b.position_at_end(body_bb);
    var_values[cont_var_id] = {b.build_iconst_i32(0)};
    loop_stack.push_back(LoopLoweringCtx{head_bb, exit_bb, broke_var_id, cont_var_id});
    if (varying) b.mask = active;
    body_fn();
    loop_stack.pop_back();
    step_fn();
    b.mask = outer;
    std::vector<brass::Value*> next;
    for (int id : live_ids) {
        const auto& head_leaves = vars_at_head[id];
        const auto& cur = var_values[id];
        for (size_t k = 0; k < head_leaves.size(); ++k) {
            brass::Value* h = head_leaves[k];
            brass::Value* v = k < cur.size() ? cur[k] : h;
            if (Ops::is_varying(h)) {
                v = varying ? b.build_select(active, v, h) : b.coerce(v, h->type());
            } else if (v != h && (Ops::is_varying(v) || (varying && id != counter_var_id))) {
                if (vplan) {
                    vplan->widen.insert({seq, id, k});
                    vplan->redo = true;
                }
                v = h;
            }
            next.push_back(v);
        }
    }
    b.build_br(head_bb, next);
    b.position_at_end(exit_bb);
    var_values = vars_at_head;
}
void MirBodyLowerer::lower_stmt(const Stmt* s) {
    if (!s) return;
    LocScope loc_scope(*this, s->span);
    switch (s->kind) {
        case Stmt::Kind::Block:
            push_scope();
            lower_stmt_list(s->body);
            pop_scope();
            break;
        case Stmt::Kind::Let:
        case Stmt::Kind::Var: {
            if (s->is_shared) {
                int id = alloc_var(s->var_name, {});
                auto it = shared_vars.find("l:" + active_fn_name + ":" + s->var_name);
                if (it != shared_vars.end()) {
                    shared_places[id] = SharedPlace{&it->second, b.build_iconst_i32(0), s->resolved_var_type, {}};
                }
                break;
            }
            if (s->kind == Stmt::Kind::Let && s->init_expr &&
                (s->resolved_var_type.is_struct() || s->resolved_var_type.is_array())) {
                BlockPlace bp;
                if (is_block_path(s->init_expr.get()) && block_place(s->init_expr.get(), bp)) {
                    int id = alloc_var(s->var_name, {});
                    block_places[id] = std::move(bp);
                    break;
                }
            }
            if ((s->resolved_var_type.is_array() || s->resolved_var_type.is_struct()) &&
                dyn_indexed_vars.count(s->var_name)) {
                ValueList init = (s->init_expr || !is_gpu) ? (s->init_expr ? lower_expr(s->init_expr.get())
                                                                           : make_zero_leaves(s->resolved_var_type))
                                                           : ValueList{};
                alloc_local_place_var(s->var_name, s->resolved_var_type, init, s->kind == Stmt::Kind::Let);
                break;
            }
            ValueList init = s->init_expr ? lower_expr(s->init_expr.get())
                                          : make_zero_leaves(s->resolved_var_type);
            alloc_var(s->var_name, std::move(init));
            break;
        }
        case Stmt::Kind::Assign: {
            ValueList rhs = lower_expr(s->assign_value.get());
            // 0. A place in a storage buffer at a descriptor, in shared memory, in a local array slot, or a structured store sub-element.
            if (try_block_assign(s, rhs) || try_shared_assign(s, rhs) || try_local_assign(s, rhs) || try_store_place_assign(s, rhs)) return;
            // 1. Store indexing assignment: `st[x, y] = val` or `st[x, y] += val`
            if (s->assign_target->kind == Expr::Kind::Index &&
                s->assign_target->lhs->resolved_type.is_store()) {
                const Type& st_t = s->assign_target->lhs->resolved_type;
                Type elem_t = st_t.element_type();
                ValueList base = lower_expr(s->assign_target->lhs.get());
                uint32_t dim = st_t.dimension;
                ValueList x = dim >= 1 ? lower_expr(s->assign_target->args[0].get()) : ValueList{b.build_iconst_i32(0)};
                ValueList y = dim >= 2 ? lower_expr(s->assign_target->args[1].get()) : ValueList{b.build_iconst_i32(0)};
                ValueList z = dim >= 3 ? lower_expr(s->assign_target->args[2].get()) : ValueList{b.build_iconst_i32(0)};
                brass::Value* lin = compute_linear_index(dim, x[0], y[0], z[0]);
                base = store_access(base, dim, x[0], y[0], z[0]);
                if (s->compound_op.has_value()) {
                    ValueList old_v = load_element_from_buffer(elem_t, base, lin);
                    for (size_t k = 0; k < old_v.size() && k < rhs.size(); ++k) {
                        rhs[k] = lower_scalar_binary(*s->compound_op, old_v[k], rhs[k], elem_t.scalar);
                    }
                }
                store_element_to_buffer(elem_t, base, lin, rhs);
                return;
            }
            // 2. Local variable (or nested field / vector swizzle / vector or array element of local variable)
            assign_local_lvalue(s, rhs);
            break;
        }
        case Stmt::Kind::If: {
            ValueList cv = lower_expr(s->cond.get());
            brass::Value* cond = cv.empty() ? b.build_iconst_i32(0) : cv[0];
            std::function<void()> else_arm;
            if (!s->else_body.empty()) {
                else_arm = [&] { push_scope(); lower_stmt_list(s->else_body); pop_scope(); };
            }
            const bool heavy = stmts_are_heavy_for_vbranch(s->body) || stmts_are_heavy_for_vbranch(s->else_body);
            lower_branch(cond, [&] { push_scope(); lower_stmt_list(s->body); pop_scope(); }, else_arm, heavy);
            break;
        }
        case Stmt::Kind::ForRange: {
            ValueList start_v = lower_expr(s->range_start.get());
            ValueList end_v = lower_expr(s->range_end.get());
            push_scope();
            int loop_var_id = alloc_var(s->var_name, start_v);
            int broke_var_id = alloc_var("__loop_broke_" + std::to_string(loop_var_id), {b.build_iconst_i32(0)});
            int cont_var_id = alloc_var("__loop_cont_" + std::to_string(loop_var_id), {b.build_iconst_i32(0)});
            lower_loop(
                broke_var_id, cont_var_id, loop_var_id, loop_writers(s),
                [&] {
                    brass::Value* cur_i = var_values[loop_var_id][0];
                    return s->inclusive_range ? b.build_sle(cur_i, end_v[0]) : b.build_slt(cur_i, end_v[0]);
                },
                [&] { push_scope(); lower_stmt_list(s->body); pop_scope(); },
                [&] {
                    brass::Value* step_one = (s->resolved_var_type.scalar == ScalarKind::I64 ||
                                              s->resolved_var_type.scalar == ScalarKind::U64)
                                                 ? b.build_iconst_i64(1)
                                                 : b.build_iconst_i32(1);
                    var_values[loop_var_id][0] = b.build_add(var_values[loop_var_id][0], step_one);
                });
            pop_scope();
            break;
        }
        case Stmt::Kind::ForC:
        case Stmt::Kind::While: {
            push_scope();
            if (s->kind == Stmt::Kind::ForC && s->for_init) lower_stmt(s->for_init.get());
            int broke_var_id = alloc_var("__loop_broke_" + std::to_string(next_var_id), {b.build_iconst_i32(0)});
            int cont_var_id = alloc_var("__loop_cont_" + std::to_string(next_var_id), {b.build_iconst_i32(0)});
            lower_loop(
                broke_var_id, cont_var_id, -1, loop_writers(s),
                [&]() -> brass::Value* {
                    if (!s->cond) return b.true_value();
                    ValueList cv = lower_expr(s->cond.get());
                    return cv.empty() ? b.true_value() : cv[0];
                },
                // (Its own scope: a name the body declares again is not the one the step moves.)
                [&] { push_scope(); lower_stmt_list(s->body); pop_scope(); },
                [&] { if (s->kind == Stmt::Kind::ForC && s->for_step) lower_stmt(s->for_step.get()); });
            pop_scope();
            break;
        }
        case Stmt::Kind::Break:
            if (!loop_stack.empty()) var_values[loop_stack.back().broke_var_id] = {b.true_value()};
            break;
        case Stmt::Kind::Continue:
            if (!loop_stack.empty()) var_values[loop_stack.back().cont_var_id] = {b.true_value()};
            break;
        case Stmt::Kind::Return:
            if (s->expr && ret_val_var_id >= 0) var_values[ret_val_var_id] = lower_expr(s->expr.get());
            if (has_returned_var_id >= 0) var_values[has_returned_var_id] = {b.true_value()};
            break;
        case Stmt::Kind::Expr:
            lower_expr(s->expr.get());
            break;
    }
}

} // namespace detail
using namespace detail;
LoweredKernelMir lower_kernel_to_mir(
    const CheckedModule& mod,
    const CheckedFunction& fn,
    DiagnosticBag& diags) {
    LoweredKernelMir out;
    out.gpu_module = std::make_unique<brass::Module>(fn.name + "_gpu");
    // -----------------------------------------------------------------------
    // 1. Build GPU MIR Function (`gpu_function`)
    // -----------------------------------------------------------------------
    out.gpu_function = out.gpu_module->create_function(fn.name, brass::Type::void_type());
    {
        brass::codegen::KernelBuilder kb(*out.gpu_module, out.gpu_function);
        brass::Builder& b = kb.builder();
        brass::BasicBlock* entry = b.append_block("entry");
        b.position_at_end(entry);
        MirBodyLowerer lowerer(mod, fn, diags, kb, /*is_gpu=*/true);
        lowerer.check_labels = fn.check_labels;
        lowerer.collect_dyn_indexed_vars(fn.body);
        lowerer.push_scope();
        lowerer.active_return_type = fn.return_type;
        lowerer.has_returned_var_id = lowerer.alloc_var("__has_returned", {b.build_iconst_i32(0)});
        if (!fn.return_type.is_void()) {
            lowerer.ret_val_var_id = lowerer.alloc_var("__ret_val", lowerer.make_zero_leaves(fn.return_type));
        }
        uint32_t mir_idx = 0;
        for (const auto& cp : fn.params) {
            KernelParamInfo pinfo;
            pinfo.name = cp.name;
            pinfo.type = cp.type;
            pinfo.role = cp.role;
            pinfo.access = cp.access;
            pinfo.dimension = cp.type.dimension;
            pinfo.declared_radius = cp.declared_radius;
            pinfo.inferred_radius = cp.inferred_radius;
            pinfo.halo[0] = cp.halo[0];
            pinfo.halo[1] = cp.halo[1];
            pinfo.halo[2] = cp.halo[2];
            pinfo.stencil_offsets = cp.stencil_offsets;
            pinfo.descriptor_set = cp.descriptor_set;
            pinfo.descriptor_binding = cp.descriptor_binding;
            pinfo.mir_param_index = mir_idx;
            if (cp.role == ParamRole::Grid) {
                pinfo.mir_param_count = 0;
                lowerer.alloc_var(cp.name, {b.build_iconst_i32(0)});
            } else if (cp.role == ParamRole::Store || cp.role == ParamRole::Stencil) {
                // Its address and its element count (the bound of every access).
                pinfo.mir_param_count = 2;
                pinfo.element_bytes = mod.types.byte_size(cp.type.element_type());
                brass::Value* ptr_p = b.add_param(brass::Type::ptr());
                brass::Value* count_p = b.add_param(brass::Type::i64());
                lowerer.alloc_var(cp.name, {ptr_p, count_p});
                lowerer.bind_store_param(out.param_infos.size(), {ptr_p, count_p});
                mir_idx += 2;
            } else if (cp.role == ParamRole::Image || cp.role == ParamRole::Sampler ||
                       cp.role == ParamRole::AccelStruct) {
                pinfo.mir_param_count = 0;
                pinfo.image_format = cp.image_format;
                brass::Value* placeholder =
                    b.build_iconst_i32(static_cast<int32_t>((cp.descriptor_set << 16) | cp.descriptor_binding));
                lowerer.texture_param[placeholder] = out.param_infos.size();
                lowerer.alloc_var(cp.name, {placeholder});
            } else if (cp.role == ParamRole::Uniform || cp.role == ParamRole::Buffer) {
                pinfo.mir_param_count = 0;
                brass::Value* placeholder =
                    b.build_iconst_i32(static_cast<int32_t>((cp.descriptor_set << 16) | cp.descriptor_binding));
                lowerer.block_param[placeholder] = out.param_infos.size();
                lowerer.alloc_var(cp.name, {placeholder});
            } else if (cp.role == ParamRole::StageInput) {
                pinfo.mir_param_count = 0;
                const uint32_t lanes = cp.type.is_vector() ? cp.type.dimension : 1;
                const bool integer = cp.type.scalar != ScalarKind::F32;
                ValueList leaves;
                for (uint32_t i = 0; i < lanes; ++i) {
                    leaves.push_back(kb.stage_input(cp.location, lanes, i, integer,
                                                    cp.flat ? brass::target::kSpirvStageFlat : 0u));
                }
                lowerer.alloc_var(cp.name, std::move(leaves));
            } else {
                auto kinds = mod.types.flatten_scalars(cp.type);
                pinfo.mir_param_count = static_cast<uint32_t>(kinds.size());
                ValueList leaves;
                leaves.reserve(kinds.size());
                for (ScalarKind sk : kinds) {
                    leaves.push_back(b.add_param(to_mir_scalar_type(sk)));
                }
                if ((cp.type.is_array() || cp.type.is_struct()) && lowerer.dyn_indexed_vars.count(cp.name)) {
                    lowerer.alloc_local_place_var(cp.name, cp.type, leaves);
                } else {
                    lowerer.alloc_var(cp.name, std::move(leaves));
                }
                mir_idx += pinfo.mir_param_count;
            }
            out.param_infos.push_back(std::move(pinfo));
        }
        if (fn.grid_dim > 0) {
            out.grid_dim_mir_index = mir_idx;
            lowerer.gw = b.add_param(brass::Type::i32());
            mir_idx += 1;
            lowerer.gh = fn.grid_dim >= 2 ? (mir_idx += 1, b.add_param(brass::Type::i32())) : b.build_iconst_i32(1);
            lowerer.gd = fn.grid_dim >= 3 ? (mir_idx += 1, b.add_param(brass::Type::i32())) : b.build_iconst_i32(1);
        } else {
            lowerer.gw = b.build_iconst_i32(1);
            lowerer.gh = b.build_iconst_i32(1);
            lowerer.gd = b.build_iconst_i32(1);
        }
        brass::Value* gpu_out_ptr = nullptr;
        if (!fn.return_type.is_void()) {
            out.return_out_mir_index = mir_idx;
            gpu_out_ptr = b.add_param(brass::Type::ptr());
            mir_idx += 1;
        }
        if (mod.enable_probes && fn.stage == Stage::Compute && fn.has_unconditional_probes()) {
            out.probe_out_mir_index = mir_idx;
            lowerer.gpu_probe_ptr = b.add_param(brass::Type::ptr());
            mir_idx += 1;
        }
        if (!mod.runtime_knobs.empty()) {
            out.runtime_knob_mir_index = mir_idx;
            for (uint32_t rk_idx = 0; rk_idx < mod.runtime_knobs.size(); ++rk_idx) {
                auto kinds = mod.types.flatten_scalars(mod.runtime_knobs[rk_idx].type);
                ValueList leaves;
                leaves.reserve(kinds.size());
                for (ScalarKind sk : kinds) {
                    leaves.push_back(b.add_param(to_mir_scalar_type(sk)));
                    mir_idx += 1;
                }
                lowerer.gpu_knob_values[rk_idx] = std::move(leaves);
            }
        }
        if (mod.telemetry_slots > 0 && fn.uses_telemetry) {
            lowerer.gpu_telemetry_ptr = b.add_param(brass::Type::ptr());
            lowerer.gpu_telemetry_cap = b.add_param(brass::Type::i32());
            mir_idx += 2;
        }
        lowerer.bind_diagnostic_gpu_params(out, mir_idx);
        {
            std::vector<brass::Type> ptypes;
            ptypes.reserve(entry->params().size());
            for (brass::Value* p : entry->params()) ptypes.push_back(p->type());
            out.gpu_function->set_param_types(std::move(ptypes));
        }
        if (fn.stage == Stage::Compute) {
            lowerer.gx = kb.global_tid_x();
            if (fn.grid_dim >= 2) {
                brass::Value* cy = kb.ctaid_y();
                brass::Value* ny = kb.ntid_y();
                brass::Value* base_y = b.build_mul(cy, ny);
                brass::Value* ty = kb.tid_y();
                lowerer.gy = b.build_add(base_y, ty);
            } else {
                lowerer.gy = b.build_iconst_i32(0);
            }
            if (fn.grid_dim >= 3) {
                brass::Value* cz = kb.ctaid_z();
                brass::Value* nz = kb.ntid_z();
                brass::Value* base_z = b.build_mul(cz, nz);
                brass::Value* tz = kb.tid_z();
                lowerer.gz = b.build_add(base_z, tz);
            } else {
                lowerer.gz = b.build_iconst_i32(0);
            }
        } else {
            lowerer.gx = b.build_iconst_i32(0);
            lowerer.gy = b.build_iconst_i32(0);
            lowerer.gz = b.build_iconst_i32(0);
        }
        lowerer.init_shared_memory();
        brass::BasicBlock* done_bb = nullptr;
        if (fn.stage == Stage::Compute && fn.grid_dim > 0 && !fn.uses_barriers_or_shared) {
            brass::Value* in_bounds = b.build_ult(lowerer.gx, lowerer.gw);
            if (fn.grid_dim >= 2) in_bounds = b.build_and(in_bounds, b.build_ult(lowerer.gy, lowerer.gh));
            if (fn.grid_dim >= 3) in_bounds = b.build_and(in_bounds, b.build_ult(lowerer.gz, lowerer.gd));
            brass::BasicBlock* body_bb = new_block(b, "in_bounds");
            done_bb = new_block(b, "done");
            b.build_br_if(in_bounds, body_bb, done_bb);
            b.position_at_end(body_bb);
        }
        brass::Value* prof_start = nullptr;
        if (mod.profile && fn.stage == Stage::Fragment) {
            lowerer.profiling = true;
            lowerer.profile_names = &out.profile_functions;
            lowerer.profile_mem = lowerer.alloc_entry_slot(kMaxProfileSlots * 3 * 4, 4);
            lowerer.profile_active = lowerer.profile_slot(fn.source_name.empty() ? fn.name : fn.source_name);
            prof_start = lowerer.profile_clock();
        }
        lowerer.lower_stmt_list(fn.body);
        if (prof_start) {
            lowerer.profile_add(0, -1, prof_start);
            lowerer.profile_flush();
        }
        for (size_t i = 0; i < out.param_infos.size(); ++i) {
            out.param_infos[i].grid_cover_dim = lowerer.grid_cover[i];
            out.param_infos[i].atomic_only_writes =
                (out.param_infos[i].role == ParamRole::Store &&
                 out.param_infos[i].access == AccessMode::ReadWrite &&
                 lowerer.store_atomic_access[i] != 0 &&
                 lowerer.store_nonatomic_access[i] == 0);
        }
        out.uses_barriers_or_shared = fn.uses_barriers_or_shared;
        auto make_block_info = [&](const CheckedParam& cp, size_t idx) {
            KernelParamInfo bi;
            bi.name = cp.name;
            bi.type = cp.type;
            bi.role = cp.role;
            bi.access = cp.access;
            bi.descriptor_set = cp.descriptor_set;
            bi.descriptor_binding = cp.descriptor_binding;
            bi.mir_param_index = static_cast<uint32_t>(idx);
            bi.element_bytes = mod.types.block_stride(cp.type.element_type(), cp.type.is_uniform());
            return bi;
        };
        for (size_t i = 0; i < fn.params.size(); ++i) {
            if (fn.params[i].role == ParamRole::Uniform || fn.params[i].role == ParamRole::Buffer) {
                out.block_bindings.push_back(make_block_info(fn.params[i], i));
            }
        }
        std::vector<size_t> used_globals;
        for (size_t idx : lowerer.used_block_params) {
            if (idx >= fn.params.size()) used_globals.push_back(idx);
        }
        std::sort(used_globals.begin(), used_globals.end(), [&](size_t a, size_t b_idx) {
            const auto& ga = mod.globals[a - fn.params.size()];
            const auto& gb = mod.globals[b_idx - fn.params.size()];
            if (ga.descriptor_set != gb.descriptor_set) return ga.descriptor_set < gb.descriptor_set;
            return ga.descriptor_binding < gb.descriptor_binding;
        });
        for (size_t idx : used_globals) {
            out.block_bindings.push_back(make_block_info(mod.globals[idx - fn.params.size()], idx));
        }
        if (gpu_out_ptr && lowerer.ret_val_var_id >= 0) {
            lowerer.trap_non_finite_return(fn.return_type, lowerer.var_values[lowerer.ret_val_var_id]);
            brass::Value* lin = (fn.grid_dim > 0)
                                    ? lowerer.compute_linear_index(fn.grid_dim, lowerer.gx, lowerer.gy, lowerer.gz)
                                    : b.build_iconst_i32(0);
            lowerer.store_element_to_buffer(fn.return_type, {gpu_out_ptr}, lin, lowerer.var_values[lowerer.ret_val_var_id]);
        }
        if (done_bb) {
            b.build_br(done_bb);
            b.position_at_end(done_bb);
        }
        b.build_ret_void();
        out.check_labels = std::move(lowerer.check_labels);
    }
    return out;
}
} // namespace brokernel
