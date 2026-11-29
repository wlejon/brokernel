#include "brokernel/brokernel_c.h"

#include <stdio.h>
#include <stdlib.h>

int main(void) {
    brokernel_compiler_t* compiler = brokernel_compiler_create();
    const char* src =
        "@kernel fn axpy(g: grid1d, a: f32, x: read_store<f32, 1>, y: write_store<f32, 1>) {\n"
        "    y[g.x()] = a * x[g.x()] + 1.0;\n"
        "}\n";

    brokernel_compile_options_t opts;
    brokernel_compile_options_init(&opts);
    opts.emit_spirv = true;
    opts.compile_cpu = true;

    brokernel_module_t* mod = brokernel_compiler_compile_source(compiler, src, "axpy.bk", &opts);
    if (!mod || !brokernel_module_ok(mod)) {
        fprintf(stderr, "compile failed: %s\n", mod ? brokernel_module_error(mod) : "OOM");
        brokernel_module_destroy(mod);
        brokernel_compiler_destroy(compiler);
        return 1;
    }

    brokernel_kernel_t* k = brokernel_module_find_kernel(mod, "axpy");
    size_t spirv_words = 0;
    const uint32_t* words = brokernel_kernel_spirv_words(k, &spirv_words);

    float x[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    float y[8] = {0};
    brokernel_arg_t args[3] = {
        brokernel_arg_f32(2.5f),
        brokernel_arg_const_buffer(x, sizeof(x)),
        brokernel_arg_buffer(y, sizeof(y))
    };
    brokernel_grid_t shape = {8, 1, 1};
    char err[256] = {0};
    if (!brokernel_kernel_dispatch_cpu(k, shape, args, 3, NULL, err, sizeof(err))) {
        fprintf(stderr, "dispatch failed: %s\n", err);
        brokernel_module_destroy(mod);
        brokernel_compiler_destroy(compiler);
        return 1;
    }

    printf("brokernel %s | spirv_words=%zu | magic=0x%08x\n",
           brokernel_version_string(), spirv_words, words ? words[0] : 0u);
    printf("y = [%.1f, %.1f, %.1f, %.1f]\n", y[0], y[1], y[2], y[3]);

    brokernel_module_destroy(mod);
    brokernel_compiler_destroy(compiler);
    return 0;
}
