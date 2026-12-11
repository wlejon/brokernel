// MIR lowering for SPV_KHR_ray_query (`accel_struct` & `ray_query`).
#include "lowering_internal.h"

namespace brokernel::detail {

ValueList MirBodyLowerer::lower_ray_query_method(const Expr* e) {
    brass::Builder& mb = kb.builder();
    const std::string& m = e->name;
    ValueList recv = lower_expr(e->lhs.get());
    if (recv.empty() || !recv[0]) {
        diags.error(e->span, "internal error: ray_query handle lowered to no value");
        return make_zero_leaves(e->resolved_type);
    }
    brass::Value* rq = recv[0];

    auto lanes_of = [&](brass::Value* v, uint32_t lanes) -> ValueList {
        ValueList out;
        out.reserve(lanes);
        for (uint32_t i = 0; i < lanes; ++i) {
            out.push_back(mb.build_vextract_lane(v, i));
        }
        return out;
    };

    if (m == "init") {
        ValueList tlas = lower_expr(e->args[0].get());
        auto found = tlas.empty() ? texture_param.end() : texture_param.find(tlas[0]);
        if (found == texture_param.end()) {
            diags.error(e->args[0]->span, "an accel_struct must be a kernel parameter or @binding global to be used");
            return {};
        }
        const CheckedParam& tparam = bound_param(found->second);
        brass::Value* flags = lower_expr(e->args[1].get())[0];
        brass::Value* mask = lower_expr(e->args[2].get())[0];
        ValueList orig = lower_expr(e->args[3].get());
        brass::Value* tmin = lower_expr(e->args[4].get())[0];
        ValueList dir = lower_expr(e->args[5].get());
        brass::Value* tmax = lower_expr(e->args[6].get())[0];
        kb.rq_init(rq, tparam.descriptor_set, tparam.descriptor_binding, flags, mask,
                   orig[0], orig[1], orig[2], tmin, dir[0], dir[1], dir[2], tmax);
        return {};
    }

    if (m == "proceed") return {kb.rq_proceed(rq)};
    if (m == "terminate") { kb.rq_terminate(rq); return {}; }
    if (m == "confirm") { kb.rq_confirm(rq); return {}; }
    if (m == "generate") {
        brass::Value* hit_t = lower_expr(e->args[0].get())[0];
        kb.rq_generate(rq, hit_t);
        return {};
    }

    const bool committed = m.rfind("committed_", 0) == 0;
    const std::string_view tail = committed
                                      ? std::string_view(m).substr(10)
                                      : (m.rfind("candidate_", 0) == 0 ? std::string_view(m).substr(10)
                                                                       : std::string_view(m));

    if (tail == "type") return {kb.rq_type(rq, committed)};
    if (tail == "t") return {kb.rq_t(rq, committed)};
    if (tail == "instance_custom_index") return {kb.rq_instance_custom_index(rq, committed)};
    if (tail == "instance_id") return {kb.rq_instance_id(rq, committed)};
    if (tail == "geometry_index") return {kb.rq_geometry_index(rq, committed)};
    if (tail == "primitive_index") return {kb.rq_primitive_index(rq, committed)};
    if (tail == "barycentrics") return lanes_of(kb.rq_barycentrics(rq, committed), 2);
    if (tail == "front_face") return {kb.rq_front_face(rq, committed)};
    if (m == "candidate_aabb_opaque") return {kb.rq_candidate_aabb_opaque(rq)};
    if (tail == "object_ray_origin") return lanes_of(kb.rq_object_ray_origin(rq, committed), 3);
    if (tail == "object_ray_direction") return lanes_of(kb.rq_object_ray_direction(rq, committed), 3);
    if (tail == "object_to_world_col") {
        const uint32_t col = static_cast<uint32_t>(e->args[0]->int_val);
        return lanes_of(kb.rq_object_to_world_col(rq, committed, col), 3);
    }
    if (tail == "world_to_object_col") {
        const uint32_t col = static_cast<uint32_t>(e->args[0]->int_val);
        return lanes_of(kb.rq_world_to_object_col(rq, committed, col), 3);
    }

    diags.error(e->span, "type 'ray_query' has no method '" + m + "'");
    return make_zero_leaves(e->resolved_type);
}

} // namespace brokernel::detail
