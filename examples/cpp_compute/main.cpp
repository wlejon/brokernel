#include "brokernel/brokernel.h"

#include <iostream>
#include <string>
#include <vector>

int main() {
    const char* src = R"(
        fn poly(x: f32) -> f32 {
            return x * x * x + 2.0 * x;
        }

        @kernel fn eval_deriv(x: f32) -> f32 {
            return grad(poly, x);
        }
    )";

    auto res = brokernel::compile_source(src, "autodiff.bk");
    if (!res.ok) {
        std::cerr << "compile failed: " << res.error_message() << "\n";
        return 1;
    }

    const auto* k = res.find_kernel("eval_deriv");
    float d = k->eval_f32({brokernel::KernelArg(3.0f)});
    std::string mslErr;
    const auto& msl = k->ensure_msl(&mslErr);

    std::cout << "d/dx(x^3 + 2x) at x=3 => " << d << "\n";
    std::cout << "SPIR-V words: " << k->spirv.words.size()
              << ", MSL bytes: " << msl.source.size() << "\n";
    return 0;
}
