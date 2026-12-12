#pragma once
// Internal tape types and reverse-mode pullback emission shared by
// sema_ad_vjp.cpp and sema_ad_vjp_bwd.cpp.

#include "sema_internal.h"
#include "brokernel/brokernel.h"

#include <sstream>
#include <string>
#include <vector>

namespace brokernel::detail {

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
    };
    Op op = Op::Const;
    Type type = Type::f32();
    std::string name;      // temp name `_vtK`
    std::string aux_name;  // store name, builtin name, field/swizzle, or knob key
    int knob_idx = -1;
    std::string mask_var;  // active bool guard temp (empty = always true)
    std::vector<int> args; // input tape node ids (or -1 for inactive)
    std::vector<std::string> coord_exprs; // integer coord exprs for StoreRead
    bool active = false;
};

struct VjpOutputSeed {
    std::string seed_expr; // `__seed` or `_d_out[c0, ...]`
    int val_id = -1;
    std::string mask_var;
};

std::string vjp_fmt_float(double v, ScalarKind sk);
std::string vjp_zero_literal(const Type& t);
void emit_vjp_backward(const std::vector<VjpTapeNode>& tape,
                       const std::vector<VjpOutputSeed>& seeds,
                       const std::vector<const ConstInfo*>& knob_list,
                       std::ostringstream& bwd);

} // namespace brokernel::detail
