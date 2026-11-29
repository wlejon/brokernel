#include "brokernel/brokernel_c.h"
#include "brokernel/brokernel.h"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

void copy_str(const std::string& src, char* dst, size_t cap) {
    if (dst && cap > 0) {
        size_t n = std::min(src.size(), cap - 1);
        if (n > 0) std::memcpy(dst, src.data(), n);
        dst[n] = '\0';
    }
}

brokernel::CompileOptions to_cpp_opts(const brokernel_compile_options_t* opts) {
    brokernel::CompileOptions out;
    if (!opts) return out;
    if (opts->entry_name) out.entry_name = opts->entry_name;
    out.compile_all_functions = opts->compile_all_functions;
    out.default_stage = static_cast<brokernel::Stage>(opts->default_stage);
    for (int i = 0; i < 3; ++i) {
        if (opts->local_size[i] > 0) out.local_size[i] = opts->local_size[i];
    }
    out.emit_spirv = opts->emit_spirv;
    out.emit_spirv_disassembly = opts->emit_spirv_disassembly;
    out.emit_ptx = opts->emit_ptx;
    out.emit_msl = opts->emit_msl;
    out.compile_cpu = opts->compile_cpu;
    out.optimize_gpu_mir = opts->optimize_gpu_mir;
    out.opt_level = opts->opt_level;
    out.runtime_knobs = opts->runtime_knobs;
    out.harden_sandbox = opts->harden_sandbox;
    return out;
}

std::vector<brokernel::KernelArg> to_cpp_args(const brokernel_arg_t* args, size_t count) {
    std::vector<brokernel::KernelArg> out;
    if (!args || count == 0) return out;
    out.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        const auto& a = args[i];
        switch (a.kind) {
            case BROKERNEL_ARG_I32:
                out.emplace_back(static_cast<int32_t>(a.i64));
                break;
            case BROKERNEL_ARG_U32:
                out.emplace_back(static_cast<uint32_t>(a.u64));
                break;
            case BROKERNEL_ARG_I64:
                out.emplace_back(a.i64);
                break;
            case BROKERNEL_ARG_U64:
                out.emplace_back(a.u64);
                break;
            case BROKERNEL_ARG_F32:
                out.emplace_back(static_cast<float>(a.f64[0]));
                break;
            case BROKERNEL_ARG_F64:
                out.emplace_back(a.f64[0]);
                break;
            case BROKERNEL_ARG_BUFFER:
                out.push_back(brokernel::KernelArg::buffer(a.ptr, a.byte_size));
                break;
            case BROKERNEL_ARG_CONST_BUFFER:
                out.push_back(brokernel::KernelArg::buffer(a.cptr, a.byte_size));
                break;
            case BROKERNEL_ARG_VEC2F:
                out.push_back(brokernel::KernelArg::vec2f(a.f32[0], a.f32[1]));
                break;
            case BROKERNEL_ARG_VEC3F:
                out.push_back(brokernel::KernelArg::vec3f(a.f32[0], a.f32[1], a.f32[2]));
                break;
            case BROKERNEL_ARG_VEC4F:
                out.push_back(brokernel::KernelArg::vec4f(a.f32[0], a.f32[1], a.f32[2], a.f32[3]));
                break;
            case BROKERNEL_ARG_VEC2D:
                out.push_back(brokernel::KernelArg::vec2d(a.f64[0], a.f64[1]));
                break;
            case BROKERNEL_ARG_VEC3D:
                out.push_back(brokernel::KernelArg::vec3d(a.f64[0], a.f64[1], a.f64[2]));
                break;
            case BROKERNEL_ARG_VEC4D:
                out.push_back(brokernel::KernelArg::vec4d(a.f64[0], a.f64[1], a.f64[2], a.f64[3]));
                break;
            case BROKERNEL_ARG_VEC2I:
                out.push_back(brokernel::KernelArg::vec2i(a.i32[0], a.i32[1]));
                break;
            case BROKERNEL_ARG_VEC3I:
                out.push_back(brokernel::KernelArg::vec3i(a.i32[0], a.i32[1], a.i32[2]));
                break;
            case BROKERNEL_ARG_VEC4I:
                out.push_back(brokernel::KernelArg::vec4i(a.i32[0], a.i32[1], a.i32[2], a.i32[3]));
                break;
        }
    }
    return out;
}

} // namespace

struct brokernel_compiler_t {
    brokernel::Compiler compiler;
};

struct brokernel_kernel_t {
    brokernel::CompiledKernel* kernel = nullptr;
    std::string cached_msl_entry;
};

struct brokernel_module_t {
    brokernel::CompileResult result;
    std::string error_msg;
    std::vector<std::unique_ptr<brokernel_kernel_t>> kernel_wrappers;

    void init_wrappers() {
        error_msg = result.error_message();
        kernel_wrappers.clear();
        kernel_wrappers.reserve(result.kernels.size());
        for (auto& k : result.kernels) {
            auto w = std::make_unique<brokernel_kernel_t>();
            w->kernel = &k;
            kernel_wrappers.push_back(std::move(w));
        }
    }
};

extern "C" {

BROKERNEL_API const char* brokernel_version_string(void) {
    return brokernel::version();
}

BROKERNEL_API int brokernel_version_major(void) { return BROKERNEL_VERSION_MAJOR; }
BROKERNEL_API int brokernel_version_minor(void) { return BROKERNEL_VERSION_MINOR; }
BROKERNEL_API int brokernel_version_patch(void) { return BROKERNEL_VERSION_PATCH; }

BROKERNEL_API void brokernel_compile_options_init(brokernel_compile_options_t* opts) {
    if (!opts) return;
    std::memset(opts, 0, sizeof(*opts));
    opts->default_stage = BROKERNEL_STAGE_COMPUTE;
    opts->local_size[0] = 64;
    opts->local_size[1] = 1;
    opts->local_size[2] = 1;
    opts->emit_spirv = true;
    opts->compile_cpu = true;
    opts->optimize_gpu_mir = true;
    opts->opt_level = 2;
}

BROKERNEL_API brokernel_compiler_t* brokernel_compiler_create(void) {
    try {
        return new brokernel_compiler_t();
    } catch (...) {
        return nullptr;
    }
}

BROKERNEL_API void brokernel_compiler_destroy(brokernel_compiler_t* compiler) {
    delete compiler;
}

BROKERNEL_API void brokernel_compiler_register_module(brokernel_compiler_t* compiler,
                                                    const char* name,
                                                    const char* source) {
    if (!compiler || !name || !source) return;
    try {
        compiler->compiler.register_module(std::string(name), std::string(source));
    } catch (...) {
    }
}

BROKERNEL_API void brokernel_compiler_add_search_path(brokernel_compiler_t* compiler,
                                                    const char* dir_path) {
    if (!compiler || !dir_path) return;
    try {
        compiler->compiler.add_search_path(std::filesystem::path(dir_path));
    } catch (...) {
    }
}

BROKERNEL_API brokernel_module_t* brokernel_compiler_compile_source(
    brokernel_compiler_t* compiler,
    const char* source,
    const char* file_name,
    const brokernel_compile_options_t* opts) {
    if (!compiler || !source) return nullptr;
    try {
        auto mod = std::make_unique<brokernel_module_t>();
        mod->result = compiler->compiler.compile_source(
            std::string_view(source),
            file_name ? std::string(file_name) : std::string("kernel.bk"),
            to_cpp_opts(opts));
        mod->init_wrappers();
        return mod.release();
    } catch (const std::exception& e) {
        try {
            auto mod = std::make_unique<brokernel_module_t>();
            mod->result.ok = false;
            mod->error_msg = e.what();
            return mod.release();
        } catch (...) {
            return nullptr;
        }
    } catch (...) {
        return nullptr;
    }
}

BROKERNEL_API brokernel_module_t* brokernel_compiler_compile_file(
    brokernel_compiler_t* compiler,
    const char* file_path,
    const brokernel_compile_options_t* opts) {
    if (!compiler || !file_path) return nullptr;
    try {
        auto mod = std::make_unique<brokernel_module_t>();
        mod->result = compiler->compiler.compile_file(
            std::filesystem::path(file_path),
            to_cpp_opts(opts));
        mod->init_wrappers();
        return mod.release();
    } catch (const std::exception& e) {
        try {
            auto mod = std::make_unique<brokernel_module_t>();
            mod->result.ok = false;
            mod->error_msg = e.what();
            return mod.release();
        } catch (...) {
            return nullptr;
        }
    } catch (...) {
        return nullptr;
    }
}

BROKERNEL_API void brokernel_module_destroy(brokernel_module_t* mod) {
    delete mod;
}

BROKERNEL_API bool brokernel_module_ok(const brokernel_module_t* mod) {
    return mod ? mod->result.ok : false;
}

BROKERNEL_API const char* brokernel_module_error(const brokernel_module_t* mod) {
    return mod ? mod->error_msg.c_str() : "null module";
}

BROKERNEL_API size_t brokernel_module_kernel_count(const brokernel_module_t* mod) {
    return mod ? mod->kernel_wrappers.size() : 0;
}

BROKERNEL_API brokernel_kernel_t* brokernel_module_kernel_at(brokernel_module_t* mod, size_t index) {
    if (!mod || index >= mod->kernel_wrappers.size()) return nullptr;
    return mod->kernel_wrappers[index].get();
}

BROKERNEL_API brokernel_kernel_t* brokernel_module_find_kernel(brokernel_module_t* mod, const char* name) {
    if (!mod || !name) return nullptr;
    for (auto& w : mod->kernel_wrappers) {
        if (w->kernel && w->kernel->name == name) return w.get();
    }
    return nullptr;
}

BROKERNEL_API const char* brokernel_kernel_name(const brokernel_kernel_t* kernel) {
    return (kernel && kernel->kernel) ? kernel->kernel->name.c_str() : "";
}

BROKERNEL_API brokernel_stage_t brokernel_kernel_stage(const brokernel_kernel_t* kernel) {
    return (kernel && kernel->kernel)
        ? static_cast<brokernel_stage_t>(kernel->kernel->stage)
        : BROKERNEL_STAGE_COMPUTE;
}

BROKERNEL_API uint32_t brokernel_kernel_grid_dim(const brokernel_kernel_t* kernel) {
    return (kernel && kernel->kernel) ? kernel->kernel->grid_dim : 0;
}

BROKERNEL_API size_t brokernel_kernel_param_count(const brokernel_kernel_t* kernel) {
    return (kernel && kernel->kernel) ? kernel->kernel->params.size() : 0;
}

BROKERNEL_API const char* brokernel_kernel_param_name(const brokernel_kernel_t* kernel, size_t index) {
    if (!kernel || !kernel->kernel || index >= kernel->kernel->params.size()) return nullptr;
    return kernel->kernel->params[index].name.c_str();
}

BROKERNEL_API uint32_t brokernel_kernel_return_byte_size(const brokernel_kernel_t* kernel) {
    return (kernel && kernel->kernel) ? kernel->kernel->return_byte_size : 0;
}

BROKERNEL_API bool brokernel_kernel_has_cpu(const brokernel_kernel_t* kernel) {
    return (kernel && kernel->kernel) ? kernel->kernel->has_cpu_build() : false;
}

BROKERNEL_API uint64_t brokernel_kernel_code_hash(const brokernel_kernel_t* kernel) {
    return (kernel && kernel->kernel) ? kernel->kernel->code_hash : 0;
}

BROKERNEL_API const uint32_t* brokernel_kernel_spirv_words(const brokernel_kernel_t* kernel,
                                                           size_t* out_word_count) {
    if (!kernel || !kernel->kernel || kernel->kernel->spirv.words.empty()) {
        if (out_word_count) *out_word_count = 0;
        return nullptr;
    }
    if (out_word_count) *out_word_count = kernel->kernel->spirv.words.size();
    return kernel->kernel->spirv.words.data();
}

BROKERNEL_API const char* brokernel_kernel_spirv_disassembly(const brokernel_kernel_t* kernel) {
    if (!kernel || !kernel->kernel) return "";
    return kernel->kernel->spirv_disassembly.c_str();
}

BROKERNEL_API const char* brokernel_kernel_ensure_msl(brokernel_kernel_t* kernel,
                                                      char* err_buf, size_t err_cap) {
    if (!kernel || !kernel->kernel) {
        copy_str("null kernel", err_buf, err_cap);
        return nullptr;
    }
    try {
        std::string err;
        const auto& art = kernel->kernel->ensure_msl(&err);
        if (!err.empty() || art.source.empty()) {
            copy_str(err.empty() ? "failed to emit MSL" : err, err_buf, err_cap);
            return nullptr;
        }
        kernel->cached_msl_entry = art.entry_name;
        copy_str(std::string{}, err_buf, err_cap);
        return art.source.c_str();
    } catch (const std::exception& e) {
        copy_str(e.what(), err_buf, err_cap);
        return nullptr;
    } catch (...) {
        copy_str("unknown exception generating MSL", err_buf, err_cap);
        return nullptr;
    }
}

BROKERNEL_API const char* brokernel_kernel_msl_entry(const brokernel_kernel_t* kernel) {
    if (!kernel || !kernel->kernel) return "";
    if (!kernel->cached_msl_entry.empty()) return kernel->cached_msl_entry.c_str();
    return kernel->kernel->msl_entry.c_str();
}

BROKERNEL_API const char* brokernel_kernel_ensure_ptx(brokernel_kernel_t* kernel,
                                                      char* err_buf, size_t err_cap) {
    if (!kernel || !kernel->kernel) {
        copy_str("null kernel", err_buf, err_cap);
        return nullptr;
    }
    try {
        std::string err;
        const auto& ptx = kernel->kernel->ensure_ptx(&err);
        if (!err.empty() || ptx.empty()) {
            copy_str(err.empty() ? "failed to emit PTX" : err, err_buf, err_cap);
            return nullptr;
        }
        copy_str(std::string{}, err_buf, err_cap);
        return ptx.c_str();
    } catch (const std::exception& e) {
        copy_str(e.what(), err_buf, err_cap);
        return nullptr;
    } catch (...) {
        copy_str("unknown exception generating PTX", err_buf, err_cap);
        return nullptr;
    }
}

BROKERNEL_API bool brokernel_kernel_eval_cpu(const brokernel_kernel_t* kernel,
                                             const brokernel_arg_t* args, size_t arg_count,
                                             void* out_return,
                                             char* err_buf, size_t err_cap) {
    if (!kernel || !kernel->kernel) {
        copy_str("null kernel", err_buf, err_cap);
        return false;
    }
    try {
        std::string err;
        auto cpp_args = to_cpp_args(args, arg_count);
        bool ok = kernel->kernel->eval_cpu(cpp_args, out_return, &err);
        copy_str(err, err_buf, err_cap);
        return ok;
    } catch (const std::exception& e) {
        copy_str(e.what(), err_buf, err_cap);
        return false;
    } catch (...) {
        copy_str("unknown exception in eval_cpu", err_buf, err_cap);
        return false;
    }
}

BROKERNEL_API bool brokernel_kernel_eval_grid_point_cpu(const brokernel_kernel_t* kernel,
                                                        int32_t gx, int32_t gy, int32_t gz,
                                                        brokernel_grid_t shape,
                                                        const brokernel_arg_t* args, size_t arg_count,
                                                        void* out_return,
                                                        char* err_buf, size_t err_cap) {
    if (!kernel || !kernel->kernel) {
        copy_str("null kernel", err_buf, err_cap);
        return false;
    }
    try {
        std::string err;
        auto cpp_args = to_cpp_args(args, arg_count);
        bool ok = kernel->kernel->eval_grid_point_cpu(
            gx, gy, gz,
            brokernel::GridShape(shape.width, shape.height, shape.depth),
            cpp_args, out_return, &err);
        copy_str(err, err_buf, err_cap);
        return ok;
    } catch (const std::exception& e) {
        copy_str(e.what(), err_buf, err_cap);
        return false;
    } catch (...) {
        copy_str("unknown exception in eval_grid_point_cpu", err_buf, err_cap);
        return false;
    }
}

BROKERNEL_API bool brokernel_kernel_dispatch_cpu(const brokernel_kernel_t* kernel,
                                                 brokernel_grid_t shape,
                                                 const brokernel_arg_t* args, size_t arg_count,
                                                 void* return_store_out,
                                                 char* err_buf, size_t err_cap) {
    if (!kernel || !kernel->kernel) {
        copy_str("null kernel", err_buf, err_cap);
        return false;
    }
    try {
        std::string err;
        auto cpp_args = to_cpp_args(args, arg_count);
        bool ok = kernel->kernel->dispatch_cpu(
            brokernel::GridShape(shape.width, shape.height, shape.depth),
            cpp_args, return_store_out, &err);
        copy_str(err, err_buf, err_cap);
        return ok;
    } catch (const std::exception& e) {
        copy_str(e.what(), err_buf, err_cap);
        return false;
    } catch (...) {
        copy_str("unknown exception in dispatch_cpu", err_buf, err_cap);
        return false;
    }
}

BROKERNEL_API bool brokernel_kernel_eval_gpu(const brokernel_kernel_t* kernel,
                                             const brokernel_arg_t* args, size_t arg_count,
                                             void* out_return,
                                             char* err_buf, size_t err_cap) {
    if (!kernel || !kernel->kernel) {
        copy_str("null kernel", err_buf, err_cap);
        return false;
    }
    try {
        std::string err;
        auto cpp_args = to_cpp_args(args, arg_count);
        bool ok = kernel->kernel->eval_gpu(cpp_args, out_return, &err);
        copy_str(err, err_buf, err_cap);
        return ok;
    } catch (const std::exception& e) {
        copy_str(e.what(), err_buf, err_cap);
        return false;
    } catch (...) {
        copy_str("unknown exception in eval_gpu", err_buf, err_cap);
        return false;
    }
}

BROKERNEL_API bool brokernel_kernel_dispatch_gpu(const brokernel_kernel_t* kernel,
                                                 brokernel_grid_t shape,
                                                 const brokernel_arg_t* args, size_t arg_count,
                                                 void* return_store_out,
                                                 char* err_buf, size_t err_cap) {
    if (!kernel || !kernel->kernel) {
        copy_str("null kernel", err_buf, err_cap);
        return false;
    }
    try {
        std::string err;
        auto cpp_args = to_cpp_args(args, arg_count);
        bool ok = kernel->kernel->dispatch_gpu(
            brokernel::GridShape(shape.width, shape.height, shape.depth),
            cpp_args, return_store_out, &err);
        copy_str(err, err_buf, err_cap);
        return ok;
    } catch (const std::exception& e) {
        copy_str(e.what(), err_buf, err_cap);
        return false;
    } catch (...) {
        copy_str("unknown exception in dispatch_gpu", err_buf, err_cap);
        return false;
    }
}

BROKERNEL_API size_t brokernel_kernel_knob_count(const brokernel_kernel_t* kernel) {
    return (kernel && kernel->kernel) ? kernel->kernel->runtime_knobs.size() : 0;
}

BROKERNEL_API const char* brokernel_kernel_knob_name(const brokernel_kernel_t* kernel, size_t index) {
    if (!kernel || !kernel->kernel || index >= kernel->kernel->runtime_knobs.size()) return nullptr;
    return kernel->kernel->runtime_knobs[index].name.c_str();
}

BROKERNEL_API bool brokernel_kernel_set_knob_f32(brokernel_kernel_t* kernel, const char* name, float val) {
    if (!kernel || !kernel->kernel || !name) return false;
    try {
        std::unordered_map<std::string, brokernel::ConstValue> overrides;
        overrides.emplace(std::string(name), brokernel::ConstValue::from_f32(val));
        return kernel->kernel->set_knobs(overrides);
    } catch (...) {
        return false;
    }
}

BROKERNEL_API bool brokernel_kernel_set_knob_i32(brokernel_kernel_t* kernel, const char* name, int32_t val) {
    if (!kernel || !kernel->kernel || !name) return false;
    try {
        std::unordered_map<std::string, brokernel::ConstValue> overrides;
        overrides.emplace(std::string(name), brokernel::ConstValue::from_i32(val));
        return kernel->kernel->set_knobs(overrides);
    } catch (...) {
        return false;
    }
}

} // extern "C"
