#ifndef BROKERNEL_BROKERNEL_C_H
#define BROKERNEL_BROKERNEL_C_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#  if defined(BROKERNEL_BUILDING_SHARED)
#    define BROKERNEL_API __declspec(dllexport)
#  elif defined(BROKERNEL_SHARED)
#    define BROKERNEL_API __declspec(dllimport)
#  else
#    define BROKERNEL_API
#  endif
#elif defined(BROKERNEL_BUILDING_SHARED) || defined(BROKERNEL_SHARED)
#  define BROKERNEL_API __attribute__((visibility("default")))
#else
#  define BROKERNEL_API
#endif

#define BROKERNEL_VERSION_MAJOR 0
#define BROKERNEL_VERSION_MINOR 1
#define BROKERNEL_VERSION_PATCH 0

#ifdef __cplusplus
extern "C" {
#endif

BROKERNEL_API const char* brokernel_version_string(void);
BROKERNEL_API int brokernel_version_major(void);
BROKERNEL_API int brokernel_version_minor(void);
BROKERNEL_API int brokernel_version_patch(void);

typedef enum brokernel_stage_t {
    BROKERNEL_STAGE_COMPUTE  = 0,
    BROKERNEL_STAGE_VERTEX   = 1,
    BROKERNEL_STAGE_FRAGMENT = 2
} brokernel_stage_t;

typedef struct brokernel_grid_t {
    uint32_t width;
    uint32_t height;
    uint32_t depth;
} brokernel_grid_t;

typedef struct brokernel_compile_options_t {
    const char* entry_name;
    bool compile_all_functions;
    brokernel_stage_t default_stage;
    uint32_t local_size[3];
    bool emit_spirv;
    bool emit_spirv_disassembly;
    bool emit_ptx;
    bool emit_msl;
    bool compile_cpu;
    bool optimize_gpu_mir;
    int opt_level;
    bool runtime_knobs;
    bool harden_sandbox;
} brokernel_compile_options_t;

typedef enum brokernel_arg_kind_t {
    BROKERNEL_ARG_I32 = 0,
    BROKERNEL_ARG_U32 = 1,
    BROKERNEL_ARG_I64 = 2,
    BROKERNEL_ARG_U64 = 3,
    BROKERNEL_ARG_F32 = 4,
    BROKERNEL_ARG_F64 = 5,
    BROKERNEL_ARG_BUFFER = 6,
    BROKERNEL_ARG_CONST_BUFFER = 7,
    BROKERNEL_ARG_VEC2F = 8,
    BROKERNEL_ARG_VEC3F = 9,
    BROKERNEL_ARG_VEC4F = 10,
    BROKERNEL_ARG_VEC2D = 11,
    BROKERNEL_ARG_VEC3D = 12,
    BROKERNEL_ARG_VEC4D = 13,
    BROKERNEL_ARG_VEC2I = 14,
    BROKERNEL_ARG_VEC3I = 15,
    BROKERNEL_ARG_VEC4I = 16
} brokernel_arg_kind_t;

typedef struct brokernel_arg_t {
    brokernel_arg_kind_t kind;
    int64_t i64;
    uint64_t u64;
    double f64[4];
    float f32[4];
    int32_t i32[4];
    void* ptr;
    const void* cptr;
    size_t byte_size;
} brokernel_arg_t;

static inline brokernel_arg_t brokernel_arg_i32(int32_t v) {
    brokernel_arg_t a = {BROKERNEL_ARG_I32, v, 0, {0}, {0}, {0}, NULL, NULL, 0};
    return a;
}
static inline brokernel_arg_t brokernel_arg_u32(uint32_t v) {
    brokernel_arg_t a = {BROKERNEL_ARG_U32, 0, v, {0}, {0}, {0}, NULL, NULL, 0};
    return a;
}
static inline brokernel_arg_t brokernel_arg_i64(int64_t v) {
    brokernel_arg_t a = {BROKERNEL_ARG_I64, v, 0, {0}, {0}, {0}, NULL, NULL, 0};
    return a;
}
static inline brokernel_arg_t brokernel_arg_u64(uint64_t v) {
    brokernel_arg_t a = {BROKERNEL_ARG_U64, 0, v, {0}, {0}, {0}, NULL, NULL, 0};
    return a;
}
static inline brokernel_arg_t brokernel_arg_f32(float v) {
    brokernel_arg_t a = {BROKERNEL_ARG_F32, 0, 0, {v, 0, 0, 0}, {0}, {0}, NULL, NULL, 0};
    return a;
}
static inline brokernel_arg_t brokernel_arg_f64(double v) {
    brokernel_arg_t a = {BROKERNEL_ARG_F64, 0, 0, {v, 0, 0, 0}, {0}, {0}, NULL, NULL, 0};
    return a;
}
static inline brokernel_arg_t brokernel_arg_buffer(void* data, size_t byte_size) {
    brokernel_arg_t a = {BROKERNEL_ARG_BUFFER, 0, 0, {0}, {0}, {0}, data, NULL, byte_size};
    return a;
}
static inline brokernel_arg_t brokernel_arg_const_buffer(const void* data, size_t byte_size) {
    brokernel_arg_t a = {BROKERNEL_ARG_CONST_BUFFER, 0, 0, {0}, {0}, {0}, NULL, data, byte_size};
    return a;
}
static inline brokernel_arg_t brokernel_arg_vec2f(float x, float y) {
    brokernel_arg_t a = {BROKERNEL_ARG_VEC2F, 0, 0, {0}, {x, y, 0, 0}, {0}, NULL, NULL, 0};
    return a;
}
static inline brokernel_arg_t brokernel_arg_vec3f(float x, float y, float z) {
    brokernel_arg_t a = {BROKERNEL_ARG_VEC3F, 0, 0, {0}, {x, y, z, 0}, {0}, NULL, NULL, 0};
    return a;
}
static inline brokernel_arg_t brokernel_arg_vec4f(float x, float y, float z, float w) {
    brokernel_arg_t a = {BROKERNEL_ARG_VEC4F, 0, 0, {0}, {x, y, z, w}, {0}, NULL, NULL, 0};
    return a;
}
static inline brokernel_arg_t brokernel_arg_vec2i(int32_t x, int32_t y) {
    brokernel_arg_t a = {BROKERNEL_ARG_VEC2I, 0, 0, {0}, {0}, {x, y, 0, 0}, NULL, NULL, 0};
    return a;
}
static inline brokernel_arg_t brokernel_arg_vec3i(int32_t x, int32_t y, int32_t z) {
    brokernel_arg_t a = {BROKERNEL_ARG_VEC3I, 0, 0, {0}, {0}, {x, y, z, 0}, NULL, NULL, 0};
    return a;
}
static inline brokernel_arg_t brokernel_arg_vec4i(int32_t x, int32_t y, int32_t z, int32_t w) {
    brokernel_arg_t a = {BROKERNEL_ARG_VEC4I, 0, 0, {0}, {0}, {x, y, z, w}, NULL, NULL, 0};
    return a;
}

typedef struct brokernel_compiler_t brokernel_compiler_t;
typedef struct brokernel_module_t brokernel_module_t;
typedef struct brokernel_kernel_t brokernel_kernel_t;

BROKERNEL_API void brokernel_compile_options_init(brokernel_compile_options_t* opts);

/* Compiler & module management */
BROKERNEL_API brokernel_compiler_t* brokernel_compiler_create(void);
BROKERNEL_API void brokernel_compiler_destroy(brokernel_compiler_t* compiler);
BROKERNEL_API void brokernel_compiler_register_module(brokernel_compiler_t* compiler,
                                                    const char* name,
                                                    const char* source);
BROKERNEL_API void brokernel_compiler_add_search_path(brokernel_compiler_t* compiler,
                                                    const char* dir_path);

BROKERNEL_API brokernel_module_t* brokernel_compiler_compile_source(
    brokernel_compiler_t* compiler,
    const char* source,
    const char* file_name,
    const brokernel_compile_options_t* opts);

BROKERNEL_API brokernel_module_t* brokernel_compiler_compile_file(
    brokernel_compiler_t* compiler,
    const char* file_path,
    const brokernel_compile_options_t* opts);

BROKERNEL_API void brokernel_module_destroy(brokernel_module_t* mod);
BROKERNEL_API bool brokernel_module_ok(const brokernel_module_t* mod);
BROKERNEL_API const char* brokernel_module_error(const brokernel_module_t* mod);

BROKERNEL_API size_t brokernel_module_kernel_count(const brokernel_module_t* mod);
BROKERNEL_API brokernel_kernel_t* brokernel_module_kernel_at(brokernel_module_t* mod, size_t index);
BROKERNEL_API brokernel_kernel_t* brokernel_module_find_kernel(brokernel_module_t* mod, const char* name);

/* Kernel reflection & target artifacts */
BROKERNEL_API const char* brokernel_kernel_name(const brokernel_kernel_t* kernel);
BROKERNEL_API brokernel_stage_t brokernel_kernel_stage(const brokernel_kernel_t* kernel);
BROKERNEL_API uint32_t brokernel_kernel_grid_dim(const brokernel_kernel_t* kernel);
BROKERNEL_API size_t brokernel_kernel_param_count(const brokernel_kernel_t* kernel);
BROKERNEL_API const char* brokernel_kernel_param_name(const brokernel_kernel_t* kernel, size_t index);
BROKERNEL_API uint32_t brokernel_kernel_return_byte_size(const brokernel_kernel_t* kernel);
BROKERNEL_API bool brokernel_kernel_has_cpu(const brokernel_kernel_t* kernel);
BROKERNEL_API uint64_t brokernel_kernel_code_hash(const brokernel_kernel_t* kernel);

BROKERNEL_API const uint32_t* brokernel_kernel_spirv_words(const brokernel_kernel_t* kernel,
                                                           size_t* out_word_count);
BROKERNEL_API const char* brokernel_kernel_spirv_disassembly(const brokernel_kernel_t* kernel);
BROKERNEL_API const char* brokernel_kernel_ensure_msl(brokernel_kernel_t* kernel,
                                                      char* err_buf, size_t err_cap);
BROKERNEL_API const char* brokernel_kernel_msl_entry(const brokernel_kernel_t* kernel);
BROKERNEL_API const char* brokernel_kernel_ensure_ptx(brokernel_kernel_t* kernel,
                                                      char* err_buf, size_t err_cap);

/* CPU & GPU execution */
BROKERNEL_API bool brokernel_kernel_eval_cpu(const brokernel_kernel_t* kernel,
                                             const brokernel_arg_t* args, size_t arg_count,
                                             void* out_return,
                                             char* err_buf, size_t err_cap);

BROKERNEL_API bool brokernel_kernel_eval_grid_point_cpu(const brokernel_kernel_t* kernel,
                                                        int32_t gx, int32_t gy, int32_t gz,
                                                        brokernel_grid_t shape,
                                                        const brokernel_arg_t* args, size_t arg_count,
                                                        void* out_return,
                                                        char* err_buf, size_t err_cap);

BROKERNEL_API bool brokernel_kernel_dispatch_cpu(const brokernel_kernel_t* kernel,
                                                 brokernel_grid_t shape,
                                                 const brokernel_arg_t* args, size_t arg_count,
                                                 void* return_store_out,
                                                 char* err_buf, size_t err_cap);

BROKERNEL_API bool brokernel_kernel_eval_gpu(const brokernel_kernel_t* kernel,
                                             const brokernel_arg_t* args, size_t arg_count,
                                             void* out_return,
                                             char* err_buf, size_t err_cap);

BROKERNEL_API bool brokernel_kernel_dispatch_gpu(const brokernel_kernel_t* kernel,
                                                 brokernel_grid_t shape,
                                                 const brokernel_arg_t* args, size_t arg_count,
                                                 void* return_store_out,
                                                 char* err_buf, size_t err_cap);

/* Runtime @knob support */
BROKERNEL_API size_t brokernel_kernel_knob_count(const brokernel_kernel_t* kernel);
BROKERNEL_API const char* brokernel_kernel_knob_name(const brokernel_kernel_t* kernel, size_t index);
BROKERNEL_API bool brokernel_kernel_set_knob_f32(brokernel_kernel_t* kernel, const char* name, float val);
BROKERNEL_API bool brokernel_kernel_set_knob_i32(brokernel_kernel_t* kernel, const char* name, int32_t val);

#ifdef __cplusplus
}
#endif

#endif /* BROKERNEL_BROKERNEL_C_H */
