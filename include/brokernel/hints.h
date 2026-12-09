// Hints: notes on a parsed module where a language feature would say more
// than what is written (brokernel-check prints them). They read only the
// syntax, change no compile and are never errors.
//
// - An entry kernel taking 12 or more scalar or vector parameters: from JS,
//   name its arguments ({ name: value }), or gather its settings in a
//   struct parameter.
// - A store of scalars (read_store / rw_store<f32 | i32 | u32, 1>) read
//   only at constant indices, four or more of them, as a block of settings
//   indexed by `P_*` constants: a struct names each field and its type.
#pragma once

#include "brokernel/ast.h"
#include "brokernel/diagnostics.h"

namespace brokernel {

void add_module_hints(const ModuleAst& module, DiagnosticBag& out);

} // namespace brokernel
