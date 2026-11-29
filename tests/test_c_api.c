#include "brokernel/brokernel_c.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_checks = 0;

static void check(int cond, const char* msg) {
    if (!cond) {
        fprintf(stderr, "FAIL: %s\n", msg);
        exit(1);
    }
    ++g_checks;
}

static int approx(float a, float b) {
    return fabsf(a - b) < 1e-4f;
}

int main(void) {
    check(brokernel_version_major() == BROKERNEL_VERSION_MAJOR, "version major matches");
    check(strlen(brokernel_version_string()) > 0, "version string non-empty");

    brokernel_compiler_t* compiler = brokernel_compiler_create();
    check(compiler != NULL, "create compiler");

    /* Custom module import */
    brokernel_compiler_register_module(compiler, "mathx",
        "pub fn lerp_f32(a: f32, b: f32, t: f32) -> f32 { return a + (b - a) * t; }");

    const char* src =
        "import mathx::lerp_f32;\n"
        "@knob const SCALE: f32 = 2.0;\n"
        "@kernel fn eval_point(x: f32, y: f32) -> f32 {\n"
        "    return lerp_f32(x, y, 0.5) * SCALE;\n"
        "}\n"
        "@kernel fn saxpy(g: grid1d, a: f32, src: read_store<f32, 1>, dst: write_store<f32, 1>) {\n"
        "    dst[g.x()] = a * src[g.x()] * SCALE;\n"
        "}\n";

    brokernel_compile_options_t opts;
    brokernel_compile_options_init(&opts);
    opts.emit_spirv = true;
    opts.compile_cpu = true;
    opts.runtime_knobs = true;

    brokernel_module_t* mod = brokernel_compiler_compile_source(compiler, src, "sample.bk", &opts);
    if (mod && !brokernel_module_ok(mod)) {
        fprintf(stderr, "compile error: %s\n", brokernel_module_error(mod));
    }
    check(mod != NULL && brokernel_module_ok(mod), "compile source ok");
    check(brokernel_module_kernel_count(mod) == 2, "compiled 2 kernels");

    /* Point kernel eval on CPU + SPIR-V + MSL */
    brokernel_kernel_t* pt = brokernel_module_find_kernel(mod, "eval_point");
    check(pt != NULL, "find eval_point");
    check(strcmp(brokernel_kernel_name(pt), "eval_point") == 0, "kernel name matches");
    check(brokernel_kernel_stage(pt) == BROKERNEL_STAGE_COMPUTE, "compute stage");
    check(brokernel_kernel_grid_dim(pt) == 0, "point kernel grid_dim == 0");
    check(brokernel_kernel_param_count(pt) == 2, "point kernel param_count == 2");
    check(strcmp(brokernel_kernel_param_name(pt, 0), "x") == 0, "param 0 name");
    check(brokernel_kernel_has_cpu(pt), "has CPU build");
    check(brokernel_kernel_return_byte_size(pt) == 4, "f32 return size == 4");
    check(brokernel_kernel_code_hash(pt) != 0, "code hash non-zero");

    size_t spv_words = 0;
    const uint32_t* words = brokernel_kernel_spirv_words(pt, &spv_words);
    check(words != NULL && spv_words > 5 && words[0] == 0x07230203u,
          "valid SPIR-V magic word");

    char err[512] = {0};
    const char* msl = brokernel_kernel_ensure_msl(pt, err, sizeof(err));
    check(msl != NULL && strstr(msl, "kernel ") != NULL, "MSL emitted");
    check(strlen(brokernel_kernel_msl_entry(pt)) > 0, "MSL entry non-empty");

    float pt_out = 0.0f;
    brokernel_arg_t pt_args[2] = {
        brokernel_arg_f32(10.0f),
        brokernel_arg_f32(20.0f)
    };
    check(brokernel_kernel_eval_cpu(pt, pt_args, 2, &pt_out, err, sizeof(err)), "eval_cpu point");
    /* lerp(10, 20, 0.5) * 2.0 = 15 * 2 = 30 */
    check(approx(pt_out, 30.0f), "point kernel result == 30");

    /* 1D Grid kernel dispatch + runtime knob override */
    brokernel_kernel_t* gx = brokernel_module_find_kernel(mod, "saxpy");
    check(gx != NULL, "find saxpy");
    check(brokernel_kernel_grid_dim(gx) == 1, "saxpy grid_dim == 1");
    check(brokernel_kernel_knob_count(gx) >= 1, "has SCALE knob");

    float src_buf[8];
    float dst_buf[8];
    for (int i = 0; i < 8; ++i) {
        src_buf[i] = (float)(i + 1);
        dst_buf[i] = 0.0f;
    }

    brokernel_arg_t grid_args[3] = {
        brokernel_arg_f32(3.0f),
        brokernel_arg_const_buffer(src_buf, sizeof(src_buf)),
        brokernel_arg_buffer(dst_buf, sizeof(dst_buf))
    };
    brokernel_grid_t shape = {8, 1, 1};
    check(brokernel_kernel_dispatch_cpu(gx, shape, grid_args, 3, NULL, err, sizeof(err)),
          "dispatch_cpu saxpy");
    for (int i = 0; i < 8; ++i) {
        check(approx(dst_buf[i], 3.0f * (float)(i + 1) * 2.0f), "saxpy output matches default knob");
    }

    check(brokernel_kernel_set_knob_f32(gx, "SCALE", 5.0f), "update SCALE knob to 5");
    check(brokernel_kernel_dispatch_cpu(gx, shape, grid_args, 3, NULL, err, sizeof(err)),
          "re-dispatch saxpy after knob update");
    for (int i = 0; i < 8; ++i) {
        check(approx(dst_buf[i], 3.0f * (float)(i + 1) * 5.0f), "saxpy output reflects updated knob");
    }

    /* Invalid source produces error cleanly */
    brokernel_module_t* bad = brokernel_compiler_compile_source(
        compiler, "@kernel fn broken( { ??? }", "bad.bk", &opts);
    check(bad != NULL && !brokernel_module_ok(bad), "invalid source reports !ok");
    check(strlen(brokernel_module_error(bad)) > 0, "invalid source produces diagnostic");
    brokernel_module_destroy(bad);

    brokernel_module_destroy(mod);
    brokernel_compiler_destroy(compiler);

    printf("brokernel C API test passed (%d checks)\n", g_checks);
    return 0;
}
