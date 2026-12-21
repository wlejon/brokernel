#include "api_internal.h"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace brokernel::api {

namespace {

Value constValueToJs(const ConstValue& cv) {
    if (!cv.elements.empty()) {
        ev::Persistent arr(ev::makeArray(static_cast<uint32_t>(cv.elements.size())));
        for (size_t i = 0; i < cv.elements.size(); ++i) {
            ev::Persistent elem(constValueToJs(cv.elements[i]));
            arr.set(ev::setElement(arr.get(), static_cast<uint32_t>(i), elem.get()));
        }
        return arr.get();
    }
    if (cv.type.is_bool()) return ev::fromBool(cv.bool_val);
    if (cv.type.is_float()) return ev::fromDouble(cv.float_val);
    return ev::fromDouble(static_cast<double>(cv.int_val));
}

ConstValue jsToConstValue(Value v, const std::string& what) {
    if (ev::isBool(v)) return ConstValue::from_bool(ev::toBool(v));
    if (ev::isNumber(v)) return ConstValue::from_f64(ev::toDouble(v));
    if (ev::isBigInt(v)) {
        ConstValue c;
        c.type = Type::i64();
        c.int_val = ev::toInt64(v);
        return c;
    }
    if (ev::isObject(v)) {
        const uint32_t n = static_cast<uint32_t>(ev::toDouble(ev::getProperty(v, "length")));
        if (n >= 1) {
            ConstValue cv;
            cv.type = (n >= 2 && n <= 4) ? Type::vec(ScalarKind::F32, n)
                                         : Type::array_of(Type::f32(), n);
            cv.elements.reserve(n);
            for (uint32_t i = 0; i < n; ++i) {
                cv.elements.push_back(jsToConstValue(ev::getElement(v, i), what));
            }
            return cv;
        }
    }
    ev::throwTypeError(what + ": knob value must be a number, boolean, or array");
    return ConstValue::from_f32(0.0f);
}

std::unordered_map<std::string, ConstValue> parseKnobOverridesImpl(Value obj, const std::string& what) {
    std::unordered_map<std::string, ConstValue> out;
    if (!ev::isObject(obj)) {
        ev::throwTypeError(what + ": expected an object of knob overrides");
    }
    ev::Persistent heldObj(obj);
    auto object = ev::globalValue("Object");
    if (!object.found) ev::throwError(what + ": no Object global");
    ev::Persistent keysFn(ev::getProperty(object.value, "keys"));
    const Value oarg = heldObj.get();
    auto keys = ev::call(keysFn.get(), ev::undefined(), std::span<const Value>(&oarg, 1));
    if (keys.thrown) ev::throwValue(keys.value);
    ev::Persistent names(keys.value);
    const uint32_t n = static_cast<uint32_t>(ev::toDouble(ev::getProperty(names.get(), "length")));
    for (uint32_t i = 0; i < n; ++i) {
        const std::string k = ev::toUtf8(ev::getElement(names.get(), i));
        const Value v = ev::getProperty(heldObj.get(), k);
        out[k] = jsToConstValue(v, what);
    }
    return out;
}

Value formatProbeSamples(const std::vector<ProbeSample>& samples) {
    ev::ObjectBuilder b;
    for (const auto& s : samples) {
        if (!s.hit) continue;
        if (s.lanes <= 1) {
            if (s.type.is_bool()) {
                b.set(s.name, ev::fromBool(s.values[0] != 0.0f));
            } else {
                b.set(s.name, ev::fromDouble(s.values[0]));
            }
        } else {
            ev::Persistent arr(ev::makeArray(s.lanes));
            for (uint32_t i = 0; i < s.lanes && i < 4; ++i) {
                ev::Persistent elem(ev::fromDouble(s.values[i]));
                arr.set(ev::setElement(arr.get(), i, elem.get()));
            }
            b.set(s.name, arr.get());
        }
    }
    return b.get();
}

void parseCellCoord(Value v, int32_t& gx, int32_t& gy, int32_t& gz, const std::string& what) {
    gx = 0;
    gy = 0;
    gz = 0;
    if (ev::isNumber(v)) {
        gx = static_cast<int32_t>(ev::toDouble(v));
    } else if (ev::isObject(v)) {
        const uint32_t n = static_cast<uint32_t>(ev::toDouble(ev::getProperty(v, "length")));
        if (n < 1 || n > 3) ev::throwTypeError(what + ": cell coordinate must be a number or [x, y, z]");
        gx = static_cast<int32_t>(ev::toDouble(ev::getElement(v, 0)));
        if (n >= 2) gy = static_cast<int32_t>(ev::toDouble(ev::getElement(v, 1)));
        if (n >= 3) gz = static_cast<int32_t>(ev::toDouble(ev::getElement(v, 2)));
    } else {
        ev::throwTypeError(what + ": cell coordinate must be a number or [x, y, z]");
    }
}

bool probeOnDevice(
    GpuDevice& dev,
    const CompiledKernel& k,
    int32_t gx, int32_t gy, int32_t gz,
    GridShape shape,
    std::span<const KernelArg> gpu_args,
    std::vector<ProbeSample>& out,
    std::string* err) {
    out.clear();
    std::shared_ptr<const CompiledKernel> probed_holder;
    const CompiledKernel* pk = &k;
    if (!k.probes_compiled && !k.probes.empty() && k.build_probed_variant) {
        probed_holder = k.build_probed_variant();
        if (probed_holder) pk = probed_holder.get();
    }
    if (pk->probes.empty()) return true;

    std::shared_ptr<GpuProgram> prog = dev.createProgram(*pk, err);
    if (!prog) return false;

    std::shared_ptr<GpuBuffer> returns;
    if (const size_t rbytes = pk->gpu_return_bytes(shape)) {
        returns = allocateBuffer(rbytes, err);
        if (!returns) return false;
    }

    uint32_t max_idx = 0;
    for (const auto& p : pk->probes) max_idx = std::max(max_idx, p.index + 1);
    const size_t probe_words = 4 + static_cast<size_t>(max_idx) * 5;
    std::vector<uint32_t> host_probe(probe_words, 0);
    host_probe[0] = static_cast<uint32_t>(gx);
    host_probe[1] = static_cast<uint32_t>(gy);
    host_probe[2] = static_cast<uint32_t>(gz);

    std::shared_ptr<GpuBuffer> probe_buf = allocateBuffer(probe_words * sizeof(uint32_t), err);
    if (!probe_buf) return false;
    if (!probe_buf->write(0, host_probe.data(), probe_words * sizeof(uint32_t), err)) return false;

    GpuLaunch launch;
    if (!pk->gpu_launch(shape, gpu_args, returns ? returns->address() : 0, launch, err)) return false;
    if (pk->probes_compiled && pk->stage == Stage::Compute && !pk->probes.empty() &&
        launch.probe_arg_index < launch.args.size()) {
        launch.args[launch.probe_arg_index] = brass::gpu::VulkanArg(probe_buf->address());
    }
    if (!dev.dispatch(*prog, *pk, launch, err)) return false;
    if (!probe_buf->read(0, host_probe.data(), probe_words * sizeof(uint32_t), err)) return false;

    out.reserve(pk->probes.size());
    for (const auto& p : pk->probes) {
        ProbeSample s;
        s.name = p.name;
        s.type = p.type;
        s.lanes = p.type.is_vector() ? p.type.dimension : 1;
        const size_t base = 4 + static_cast<size_t>(p.index) * 5;
        if (base + 5 <= host_probe.size()) {
            float hit_f = 0.0f;
            std::memcpy(&hit_f, &host_probe[base], sizeof(float));
            s.hit = (hit_f != 0.0f);
            for (int i = 0; i < 4; ++i) {
                std::memcpy(&s.values[i], &host_probe[base + 1 + i], sizeof(float));
            }
        }
        out.push_back(std::move(s));
    }
    return true;
}

Value js_kernelProbe(Value self, std::span<const Value> args) {
    KernelHandle* h = kernelHandle(self);
    if (!h || !h->kernel) return ev::throwTypeError("Kernel.probe: invalid receiver");
    const CompiledKernel& k = *h->kernel;

    if (k.grid_dim == 0) {
        ArgPack pack(k, args, "Kernel.probe");
        std::vector<ProbeSample> samples;
        std::string err;
        if (!k.probe_cpu(0, 0, 0, GridShape(1, 1, 1), pack.bind(args), samples, &err)) {
            return ev::throwError("Kernel.probe: " + err);
        }
        return formatProbeSamples(samples);
    }

    if (args.size() < 2) {
        return ev::throwTypeError("Kernel.probe: grid kernel requires (cellCoord, gridShape, ...args)");
    }
    int32_t gx = 0, gy = 0, gz = 0;
    parseCellCoord(args[0], gx, gy, gz, "Kernel.probe");
    const GridShape shape = shapeArg(args[1], k, "Kernel.probe");
    const std::span<const Value> kargs = args.subspan(2);

    bool has_gpu_buffers = false;
    for (Value v : kargs) {
        if (g_bufferClass.unwrap(v) != nullptr) {
            has_gpu_buffers = true;
            break;
        }
    }

    std::vector<ProbeSample> samples;
    std::string err;
    if (has_gpu_buffers || (!k.has_cpu_build() && currentDevice())) {
        ArgPack pack(k, kargs, "Kernel.probe", /*gpu=*/true);
        if (GpuDevice* dev = currentDevice()) {
            if (!probeOnDevice(*dev, k, gx, gy, gz, shape, pack.gpuArgs(), samples, &err)) {
                return ev::throwError("Kernel.probe: " + err);
            }
        } else {
            if (!k.probe_gpu(gx, gy, gz, shape, pack.gpuArgs(), samples, &err)) {
                return ev::throwError("Kernel.probe: " + err);
            }
        }
    } else {
        ArgPack pack(k, kargs, "Kernel.probe", /*gpu=*/false);
        if (!k.probe_cpu(gx, gy, gz, shape, pack.bind(kargs), samples, &err)) {
            return ev::throwError("Kernel.probe: " + err);
        }
    }
    return formatProbeSamples(samples);
}

Value js_kernelKnobs(Value self, std::span<const Value> args) {
    KernelHandle* h = kernelHandle(self);
    if (!h || !h->kernel || !h->module_result) {
        return ev::throwTypeError("Kernel.knobs: invalid receiver");
    }
    if (args.empty()) return self;
    auto overrides = parseKnobOverrides(args[0], "Kernel.knobs");
    if (!h->kernel->runtime_knobs.empty()) {
        if (!h->kernel->set_knobs(overrides)) {
            return ev::throwError("Kernel.knobs: unknown knob or incompatible type");
        }
        for (const auto& [k, v] : overrides) h->knobs[k] = v;
        return self;
    }
    auto next_res = compileOff([&] { return h->module_result->with_knobs(overrides); });
    if (!next_res->ok) throwCompileError(*next_res);
    for (const auto& [k, v] : overrides) h->knobs[k] = v;
    const CompiledKernel* nk = next_res->find_kernel(h->kernel->name);
    if (!nk) return ev::throwError("Kernel.knobs: kernel '" + h->kernel->name + "' not found after recompilation");
    h->module_result = next_res;
    h->kernel = std::shared_ptr<const CompiledKernel>(next_res, nk);
    h->fast_eval.reset();
    h->program.reset();
    bumpReloadEpoch();
    if (nk->grid_dim > 0 && !nk->spirv.words.empty()) {
        if (GpuDevice* dev = currentDevice()) {
            std::string err;
            h->program = dev->createProgram(*nk, &err);
        }
    }
    return self;
}

Value js_kernelStats(Value self, std::span<const Value>) {
    KernelHandle* h = kernelHandle(self);
    if (!h || !h->kernel) return ev::throwTypeError("Kernel.stats: invalid receiver");
    const auto& words = h->kernel->spirv.words;
    uint32_t instructions = 0, arithmetic = 0, samples = 0, loads = 0, stores = 0, branches = 0, loops = 0, functions = 0;
    if (words.size() >= 5 && words[0] == 0x07230203u) {
        size_t i = 5;
        while (i < words.size()) {
            const uint32_t word0 = words[i];
            const uint16_t wc = static_cast<uint16_t>(word0 >> 16);
            const uint16_t op = static_cast<uint16_t>(word0 & 0xFFFFu);
            if (wc == 0 || i + wc > words.size()) break;
            ++instructions;
            if (op == 54) ++functions;
            else if (op == 61 || op == 227) ++loads;
            else if (op == 62 || op == 228 || op == 99) ++stores;
            else if (op >= 87 && op <= 98) ++samples;
            else if ((op >= 126 && op <= 175) || (op >= 179 && op <= 209) || op == 12) ++arithmetic;
            else if (op == 246) ++loops;
            else if (op >= 249 && op <= 251) ++branches;
            i += wc;
        }
    }
    ev::ObjectBuilder out;
    out.set("spirvBytes", static_cast<double>(words.size() * 4));
    out.set("instructions", static_cast<double>(instructions));
    out.set("arithmetic", static_cast<double>(arithmetic));
    out.set("samples", static_cast<double>(samples));
    out.set("loads", static_cast<double>(loads));
    out.set("stores", static_cast<double>(stores));
    out.set("branches", static_cast<double>(branches));
    out.set("loops", static_cast<double>(loops));
    // Source functions by what each built (all of it is inlined, so the
    // SPIR-V has one function): self, total with its callees, and total's
    // share of the stage.
    (void)functions;
    const auto& costs = h->kernel->function_costs;
    const double whole = costs.empty() ? 0.0 : static_cast<double>(costs.front().total);
    ev::Persistent fnArr(ev::makeArray(static_cast<uint32_t>(costs.size())));
    for (size_t fi = 0; fi < costs.size(); ++fi) {
        ev::ObjectBuilder fb;
        fb.set("name", costs[fi].name);
        fb.set("self", static_cast<double>(costs[fi].self));
        fb.set("total", static_cast<double>(costs[fi].total));
        fb.set("share", whole > 0.0 ? costs[fi].total / whole : 0.0);
        ev::Persistent fv(fb.get());
        fnArr.set(ev::setElement(fnArr.get(), static_cast<uint32_t>(fi), fv.get()));
    }
    out.set("functions", fnArr.get());

    std::vector<ExecutableStats> execs;
    if (h->program) execs = h->program->executableStats();
    ev::Persistent execArr(ev::makeArray(static_cast<uint32_t>(execs.size())));
    for (size_t ei = 0; ei < execs.size(); ++ei) {
        ev::ObjectBuilder eb;
        eb.set("name", execs[ei].name);
        eb.set("description", execs[ei].description);
        eb.set("subgroupSize", static_cast<double>(execs[ei].subgroupSize));
        ev::ObjectBuilder sb;
        for (const auto& st : execs[ei].statistics) {
            sb.set(st.name, st.value);
        }
        ev::Persistent sv(sb.get());
        eb.set("statistics", sv.get());
        ev::Persistent evObj(eb.get());
        execArr.set(ev::setElement(execArr.get(), static_cast<uint32_t>(ei), evObj.get()));
    }
    out.set("executables", execArr.get());
    return out.get();
}

// ---------------------------------------------------------------------------
// KernelFn (`mod.fn(name)`)
// ---------------------------------------------------------------------------

struct BatchVariant {
    std::shared_ptr<const CompileResult> result;
    const CompiledKernel* kernel = nullptr;
    std::shared_ptr<GpuProgram> program;
};

struct FnHandle {
    std::shared_ptr<const CompileResult> module_result;
    std::string fn_name;
    std::shared_ptr<const CompileResult> point_result;
    const CompiledKernel* point_kernel = nullptr;
    std::unordered_map<uint64_t, BatchVariant> batch_variants;
    std::shared_ptr<ModuleCell> owner;   // the module it came from
    uint64_t generation = 0;             // the owner's, as last followed
    std::unordered_map<std::string, ConstValue> knobs;   // its own (KernelFn.knobs)
    std::shared_ptr<FastEvalPlan> fast_eval;
};

bool buildPointKernelForFn(FnHandle& h, std::string* err);

// The KernelFn behind `self`, moved onto its module's current compile first
// (as kernelHandle does for a Kernel).
FnHandle* fnHandle(Value self) {
    auto* h = static_cast<FnHandle*>(g_fnClass.unwrap(self));
    if (!h || !h->owner || h->owner->generation == h->generation) return h;
    h->generation = h->owner->generation;
    std::shared_ptr<const CompileResult> res = h->owner->result;
    if (!h->knobs.empty()) {
        auto own = compileOff([&] { return res->with_knobs(h->knobs); });
        if (!own->ok) return h;
        res = std::move(own);
    }
    FnHandle next;
    next.module_result = res;
    next.fn_name = h->fn_name;
    std::string err;
    if (!buildPointKernelForFn(next, &err)) return h;
    releaseLater(std::exchange(h->module_result, std::move(next.module_result)));
    releaseLater(std::exchange(h->point_result, std::move(next.point_result)));
    h->point_kernel = next.point_kernel;
    h->fast_eval.reset();
    for (auto& [_, bv] : h->batch_variants) releaseLater(std::move(bv.result));
    h->batch_variants.clear();
    return h;
}

bool buildPointKernelForFn(FnHandle& h, std::string* err) {
    if (const CompiledKernel* existing = h.module_result->find_kernel(h.fn_name)) {
        if (existing->grid_dim == 0) {
            h.point_result = h.module_result;
            h.point_kernel = existing;
            return true;
        }
    }
    Compiler compiler;
    for (const auto& sp : h.module_result->search_paths) compiler.add_search_path(sp);
    for (const auto& [mn, ms] : h.module_result->loaded_modules) compiler.register_module(mn, ms);
    if (h.module_result->module_resolver) compiler.set_module_resolver(h.module_result->module_resolver);

    CompileOptions opts = h.module_result->options;
    opts.entry_name = h.fn_name;
    opts.emit_spirv = false;
    opts.compile_cpu = true;
    auto res = compileOff([&] { return compiler.compile_source(h.module_result->source, h.module_result->file_name, opts); });
    if (!res->ok) {
        if (err) *err = res->error_message();
        return false;
    }
    const CompiledKernel* pk = res->find_kernel(h.fn_name);
    if (!pk) {
        if (err) *err = "no function '" + h.fn_name + "'";
        return false;
    }
    h.point_result = std::move(res);
    h.point_kernel = pk;
    return true;
}

const BatchVariant* getOrBuildBatchVariant(FnHandle& h, uint64_t batch_mask, bool need_gpu, std::string* err) {
    const uint64_t key = batch_mask | (need_gpu ? (1ull << 63) : 0ull);
    auto it = h.batch_variants.find(key);
    if (it != h.batch_variants.end()) return &it->second;

    const CompiledKernel& pk = *h.point_kernel;
    const std::string wrapper_name = "__bro_fn_batch_" + h.fn_name + "_" + std::to_string(batch_mask);

    std::ostringstream src;
    src << h.module_result->source << "\n";
    if (!need_gpu && pk.uses_f64) {
        src << "@cpu ";
    }
    src << "@kernel @grid(1)\n";
    src << "fn " << wrapper_name << "(__g: grid<1>";

    size_t passed_idx = 0;
    for (const auto& p : pk.params) {
        if (!isPassed(p)) continue;
        const bool batched = ((batch_mask >> passed_idx) & 1ull) != 0;
        src << ", __p" << passed_idx << ": ";
        if (isStore(p)) {
            src << p.type.to_string();
        } else if (batched) {
            src << "read_store<" << p.type.to_string() << ", 1>";
        } else {
            src << p.type.to_string();
        }
        ++passed_idx;
    }
    src << ")";
    if (pk.has_return_value()) {
        src << " -> " << pk.return_type.to_string();
    }
    src << " {\n    ";
    if (pk.has_return_value()) src << "return ";
    src << h.fn_name << "(";
    passed_idx = 0;
    bool first = true;
    for (const auto& p : pk.params) {
        if (!isPassed(p)) continue;
        if (!first) src << ", ";
        first = false;
        const bool batched = ((batch_mask >> passed_idx) & 1ull) != 0;
        if (!isStore(p) && batched) {
            src << "__p" << passed_idx << ".load(__g.x())";
        } else {
            src << "__p" << passed_idx;
        }
        ++passed_idx;
    }
    src << ");\n}\n";

    Compiler compiler;
    for (const auto& sp : h.module_result->search_paths) compiler.add_search_path(sp);
    for (const auto& [mn, ms] : h.module_result->loaded_modules) compiler.register_module(mn, ms);
    if (h.module_result->module_resolver) compiler.set_module_resolver(h.module_result->module_resolver);

    CompileOptions opts = h.module_result->options;
    opts.entry_name = wrapper_name;
    opts.emit_spirv = need_gpu;
    opts.compile_cpu = !need_gpu;

    const std::string wrapped = src.str();
    auto res = compileOff([&] { return compiler.compile_source(wrapped, h.module_result->file_name, opts); });
    if (!res->ok) {
        if (err) *err = res->error_message();
        return nullptr;
    }
    const CompiledKernel* bk = res->find_kernel(wrapper_name);
    if (!bk) {
        if (err) *err = "failed to compile batch wrapper for '" + h.fn_name + "'";
        return nullptr;
    }

    BatchVariant bv;
    bv.result = std::move(res);
    bv.kernel = bk;
    if (need_gpu && !bk->spirv.words.empty()) {
        if (GpuDevice* dev = currentDevice()) {
            bv.program = dev->createProgram(*bk, err);
            if (!bv.program) return nullptr;
        }
    }
    auto [ins_it, _] = h.batch_variants.emplace(key, std::move(bv));
    return &ins_it->second;
}

Value js_fnEval(Value self, std::span<const Value> args) {
    FnHandle* h = fnHandle(self);
    if (!h || !h->point_kernel) return ev::throwTypeError("KernelFn.eval: invalid receiver");
    const CompiledKernel& k = *h->point_kernel;
    ensureCpuBuilt(k);
    Value fastOut;
    if (tryFastEvalKernel(k, h->fast_eval, args, fastOut)) return fastOut;
    if (!k.cpu_point_fn().is_valid()) {
        return ev::throwTypeError("KernelFn.eval: '" + h->fn_name + "' has no CPU build");
    }
    ArgPack pack(k, args, "KernelFn.eval");
    alignas(16) uint8_t ret[256] = {};
    std::string err;
    const bool ok = k.eval_cpu(pack.bind(args), k.return_byte_size <= sizeof ret ? ret : nullptr, &err);
    if (!ok) return ev::throwError("KernelFn.eval: " + err);
    if (!k.has_return_value() || k.return_byte_size > sizeof ret) return ev::undefined();
    return decodeLeaves(k, ret);
}

Value js_fnProbe(Value self, std::span<const Value> args) {
    FnHandle* h = fnHandle(self);
    if (!h || !h->point_kernel) return ev::throwTypeError("KernelFn.probe: invalid receiver");
    const CompiledKernel& k = *h->point_kernel;
    ArgPack pack(k, args, "KernelFn.probe");
    std::vector<ProbeSample> samples;
    std::string err;
    if (!k.probe_cpu(0, 0, 0, GridShape(1, 1, 1), pack.bind(args), samples, &err)) {
        return ev::throwError("KernelFn.probe: " + err);
    }
    return formatProbeSamples(samples);
}

// A batch wrapper's parameters are __p0.., so arguments by name are resolved
// against the function itself into positional ones first. They are held:
// building the wrapper compiles, and a collection may move what they point
// at; at() gives them as they are now.
class FnArgs {
public:
    FnArgs(const CompiledKernel& pk, std::span<const Value> js, const char* what) : js_(js) {
        if (isNamedArgs(pk, js)) resolveNamedArgs(pk, js[0], what, /*allowMissing=*/false, held_);
    }
    std::span<const Value> at() {
        if (held_.empty()) return js_;
        now_.clear();
        for (const auto& p : held_) now_.push_back(p.get());
        return now_;
    }

private:
    std::span<const Value> js_;
    std::vector<ev::Persistent> held_;
    std::vector<Value> now_;
};

Value js_fnRun(Value self, std::span<const Value> args) {
    FnHandle* h = fnHandle(self);
    if (!h || !h->point_kernel) return ev::throwTypeError("KernelFn.run: invalid receiver");
    if (args.empty()) return ev::throwTypeError("KernelFn.run: first argument must be the count");
    const GridShape shape = shapeArg(args[0], *h->point_kernel, "KernelFn.run");
    const CompiledKernel& pk = *h->point_kernel;
    FnArgs given(pk, args.subspan(1), "KernelFn.run");
    std::span<const Value> fargs = given.at();

    uint64_t batch_mask = 0;
    size_t passed_idx = 0;
    for (const auto& p : pk.params) {
        if (!isPassed(p)) continue;
        if (passed_idx < fargs.size() && !isStore(p)) {
            const Value v = fargs[passed_idx];
            if (ev::isTypedArray(v)) {
                const size_t param_bytes = p.mir_param_count * scalarBytes(p.type.scalar);
                const auto info = ev::typedArrayInfo(v);
                if (p.role == ParamRole::Scalar || shape.width == 1 || info.byteLength != param_bytes) {
                    batch_mask |= (1ull << passed_idx);
                }
            }
        }
        ++passed_idx;
    }

    std::string err;
    const BatchVariant* bv = getOrBuildBatchVariant(*h, batch_mask, /*need_gpu=*/false, &err);
    if (!bv || !bv->kernel) return ev::throwError("KernelFn.run: " + err);
    const CompiledKernel& k = *bv->kernel;
    fargs = given.at();
    ArgPack pack(k, fargs, "KernelFn.run");

    if (k.has_return_value()) {
        const auto& kinds = k.return_leaf_kinds;
        bool uniform = !kinds.empty();
        for (ScalarKind sk : kinds) uniform = uniform && sk == kinds[0];
        const auto kind = uniform ? elementKindOf(kinds[0]) : std::nullopt;
        const size_t cells = shape.total_points();
        const size_t count = kind ? cells * kinds.size() : cells * k.return_byte_size;
        if (count > 0xffffffffull) return ev::throwRangeError("KernelFn.run: the returns do not fit a typed array");
        HeldArgs held(fargs);
        ev::Persistent out(ev::createTypedArray(kind ? *kind : ev::elements::Uint8, static_cast<uint32_t>(count)));
        const std::vector<Value> current = held.current();
        std::span<const KernelArg> bound = pack.bind(current);
        const auto info = ev::typedArrayInfo(out.get());
        if (!k.dispatch_cpu(shape, bound, info.data, &err)) return ev::throwError("KernelFn.run: " + err);
        return out.get();
    }
    if (!k.dispatch_cpu(shape, pack.bind(fargs), nullptr, &err)) return ev::throwError("KernelFn.run: " + err);
    return ev::undefined();
}

Value js_fnDispatch(Value self, std::span<const Value> args) {
    FnHandle* h = fnHandle(self);
    if (!h || !h->point_kernel) return ev::throwTypeError("KernelFn.dispatch: invalid receiver");
    GpuDevice* dev = currentDevice();
    if (!dev) return ev::throwError("KernelFn.dispatch: this realm has no GPU device (bro.kernel.gpu is false)");
    if (args.empty()) return ev::throwTypeError("KernelFn.dispatch: first argument must be the count");
    const GridShape shape = shapeArg(args[0], *h->point_kernel, "KernelFn.dispatch");
    const CompiledKernel& pk = *h->point_kernel;
    FnArgs given(pk, args.subspan(1), "KernelFn.dispatch");
    std::span<const Value> fargs = given.at();

    uint64_t batch_mask = 0;
    size_t passed_idx = 0;
    for (const auto& p : pk.params) {
        if (!isPassed(p)) continue;
        if (passed_idx < fargs.size() && !isStore(p)) {
            if (g_bufferClass.unwrap(fargs[passed_idx]) != nullptr) {
                batch_mask |= (1ull << passed_idx);
            }
        }
        ++passed_idx;
    }

    std::string err;
    const BatchVariant* bv = getOrBuildBatchVariant(*h, batch_mask, /*need_gpu=*/true, &err);
    if (!bv || !bv->kernel || !bv->program) return ev::throwError("KernelFn.dispatch: " + err);
    const CompiledKernel& k = *bv->kernel;
    fargs = given.at();
    ArgPack pack(k, fargs, "KernelFn.dispatch", /*gpu=*/true);

    std::shared_ptr<GpuBuffer> returns;
    if (const size_t bytes = k.gpu_return_bytes(shape)) {
        returns = allocateBuffer(bytes, &err);
        if (!returns) return ev::throwError("KernelFn.dispatch: " + err);
    }
    GpuLaunch launch;
    if (!k.gpu_launch(shape, pack.gpuArgs(), returns ? returns->address() : 0, launch, &err) ||
        !dev->dispatch(*bv->program, k, launch, &err)) {
        return ev::throwError("KernelFn.dispatch: " + err);
    }
    return returns ? makeBuffer(std::move(returns)) : ev::undefined();
}

Value js_fnKnobs(Value self, std::span<const Value> args) {
    FnHandle* h = fnHandle(self);
    if (!h || !h->module_result) return ev::throwTypeError("KernelFn.knobs: invalid receiver");
    if (args.empty()) return self;
    auto overrides = parseKnobOverrides(args[0], "KernelFn.knobs");
    if (h->point_kernel && !h->point_kernel->runtime_knobs.empty()) {
        if (!h->point_kernel->set_knobs(overrides)) {
            return ev::throwError("KernelFn.knobs: unknown knob or incompatible type");
        }
        for (const auto& [k, v] : overrides) h->knobs[k] = v;
        return self;
    }
    auto next_res = compileOff([&] { return h->module_result->with_knobs(overrides); });
    if (!next_res->ok) throwCompileError(*next_res);
    for (const auto& [k, v] : overrides) h->knobs[k] = v;
    h->module_result = std::move(next_res);
    h->batch_variants.clear();
    std::string err;
    if (!buildPointKernelForFn(*h, &err)) return ev::throwError("KernelFn.knobs: " + err);
    return self;
}

} // namespace

std::unordered_map<std::string, ConstValue> parseKnobOverrides(Value obj, const std::string& what) {
    return parseKnobOverridesImpl(obj, what);
}

Value makeFnValueFromResult(
    std::shared_ptr<ModuleCell> cell,
    std::shared_ptr<const CompileResult> res,
    const std::string& fn_name) {
    auto fn_handle = std::make_unique<FnHandle>();
    fn_handle->module_result = std::move(res);
    fn_handle->owner = std::move(cell);
    fn_handle->generation = fn_handle->owner ? fn_handle->owner->generation : 0;
    fn_handle->fn_name = fn_name;
    std::string err;
    if (!buildPointKernelForFn(*fn_handle, &err)) {
        return ev::throwError("KernelModule.knobGrad: " + err);
    }
    return g_fnClass.createInstance(std::move(fn_handle));
}

Value js_fnProve(Value self, std::span<const Value> args) {
    FnHandle* h = fnHandle(self);
    if (!h || !h->point_kernel) return ev::throwTypeError("KernelFn.prove: invalid receiver");
    return proveKernelValue(*h->point_kernel, args);
}

void decorateFnClass(ev::ObjectBuilder& b) {
    b.def("eval", 0, js_fnEval);
    b.def("prove", 1, js_fnProve);
    b.def("probe", 0, js_fnProbe);
    b.def("run", 1, js_fnRun);
    b.def("dispatch", 1, js_fnDispatch);
    b.def("knobs", 1, js_fnKnobs);
    b.def("exportNative", 1, [](Value self, std::span<const Value> args) -> Value {
        FnHandle* h = fnHandle(self);
        if (!h || !h->point_kernel) return ev::throwTypeError("KernelFn.exportNative: invalid receiver");
        if (args.empty() || !ev::isString(args[0])) {
            return ev::throwTypeError("KernelFn.exportNative: requires a JS dotted path string");
        }
        ensureCpuBuilt(*h->point_kernel);
        std::string err;
        if (!exportKernelAsBronzeNative(*h->point_kernel, ev::toUtf8(args[0]), &err)) {
            return ev::throwError("KernelFn.exportNative: " + err);
        }
        return ev::undefined();
    });
    decorateBind(b, true);
    b.accessor("name", [](Value self, std::span<const Value>) -> Value {
        FnHandle* h = fnHandle(self);
        return h ? ev::fromUtf8(h->fn_name) : ev::undefined();
    });
    b.accessor("returns", [](Value self, std::span<const Value>) -> Value {
        FnHandle* h = fnHandle(self);
        if (!h || !h->point_kernel) return ev::undefined();
        return h->point_kernel->has_return_value()
                   ? ev::fromUtf8(h->point_kernel->return_type.to_string())
                   : ev::null();
    });
}

void decorateKernelExtras(ev::ObjectBuilder& b) {
    b.def("probe", 0, js_kernelProbe);
    b.def("knobs", 1, js_kernelKnobs);
    b.def("setKnobs", 1, js_kernelSetKnobs);
    b.def("stats", 0, js_kernelStats);
    b.def("exportNative", 1, js_kernelExportNative);
    decorateBind(b, false);
    decorateKernelTargetExtras(b);
    decorateKernelDiagExtras(b);
}

Value evalFnWithArgs(Value self, std::span<const Value> args) {
    return js_fnEval(self, args);
}

std::shared_ptr<const CompiledKernel> unwrapFnPointKernelShared(Value self) {
    FnHandle* h = fnHandle(self);
    if (!h || !h->point_result || !h->point_kernel) return nullptr;
    return std::shared_ptr<const CompiledKernel>(h->point_result, h->point_kernel);
}

std::shared_ptr<ModuleCell> fnOwnerCell(Value self) {
    FnHandle* h = fnHandle(self);
    return h ? h->owner : nullptr;
}

void decorateModuleExtras(ev::ObjectBuilder& b) {
    b.accessor("consts", [](Value self, std::span<const Value>) -> Value {
        auto* h = static_cast<ModuleHandle*>(g_moduleClass.unwrap(self));
        if (!h || !h->cell->result) return ev::undefined();
        ev::ObjectBuilder obj;
        for (const auto& c : h->cell->result->constants) {
            ev::Persistent val(constValueToJs(c.value));
            obj.set(c.name, val.get());
        }
        return obj.get();
    });
    b.accessor("file", [](Value self, std::span<const Value>) -> Value {
        auto* h = static_cast<ModuleHandle*>(g_moduleClass.unwrap(self));
        return h ? ev::fromUtf8(h->cell->result->file_name) : ev::undefined();
    });
    b.accessor("imports", [](Value self, std::span<const Value>) -> Value {
        auto* h = static_cast<ModuleHandle*>(g_moduleClass.unwrap(self));
        if (!h) return ev::undefined();
        const auto& names = h->cell->result->imports;
        ev::Persistent arr(ev::makeArray(static_cast<uint32_t>(names.size())));
        for (size_t i = 0; i < names.size(); ++i) {
            ev::Persistent s(ev::fromUtf8(names[i]));
            arr.set(ev::setElement(arr.get(), static_cast<uint32_t>(i), s.get()));
        }
        return arr.get();
    });
    b.accessor("knobs", [](Value self, std::span<const Value>) -> Value {
        auto* h = static_cast<ModuleHandle*>(g_moduleClass.unwrap(self));
        if (!h || !h->cell->result) return ev::undefined();
        ev::ObjectBuilder obj;
        for (const auto& c : h->cell->result->constants) {
            if (!c.is_knob) continue;
            ev::Persistent val(constValueToJs(c.value));
            obj.set(c.name, val.get());
        }
        return obj.get();
    });
    b.def("withKnobs", 1, [](Value self, std::span<const Value> args) -> Value {
        auto* h = static_cast<ModuleHandle*>(g_moduleClass.unwrap(self));
        if (!h || !h->cell->result) return ev::throwTypeError("KernelModule.withKnobs: invalid receiver");
        std::unordered_map<std::string, ConstValue> overrides;
        if (!args.empty() && !ev::isUndefined(args[0]) && !ev::isNull(args[0])) {
            overrides = parseKnobOverrides(args[0], "KernelModule.withKnobs");
        }
        auto next_res = compileOff([&] { return h->cell->result->with_knobs(overrides); });
        if (!next_res->ok) throwCompileError(*next_res);
        auto next_handle = std::make_unique<ModuleHandle>();
        next_handle->cell = makeModuleCell(std::move(next_res));
        return g_moduleClass.createInstance(std::move(next_handle));
    });
    b.def("structLayout", 1, [](Value self, std::span<const Value> args) -> Value {
        auto* h = static_cast<ModuleHandle*>(g_moduleClass.unwrap(self));
        if (!h || !h->cell->result) return ev::throwTypeError("KernelModule.structLayout: invalid receiver");
        if (args.empty() || !ev::isString(args[0])) {
            return ev::throwTypeError("KernelModule.structLayout: requires a struct name string");
        }
        const std::string name = ev::toUtf8(args[0]);
        const TypeRegistry& types = h->cell->result->types;
        const StructDef* sdef = types.find_struct(name);
        if (!sdef) {
            for (const auto& st : types.structs()) {
                auto pos = st.name.rfind("::");
                if (pos != std::string::npos && st.name.substr(pos + 2) == name) {
                    sdef = &st;
                    break;
                }
            }
        }
        if (!sdef) return ev::null();
        const Type st_type = Type::make_struct(sdef->id, sdef->name);
        const auto l140 = types.block_layout(st_type, true);
        const auto l430 = types.block_layout(st_type, false);

        ev::Persistent fieldsArr(ev::makeArray(static_cast<uint32_t>(sdef->fields.size())));
        uint32_t byte_off = 0;
        for (size_t i = 0; i < sdef->fields.size(); ++i) {
            const auto& f = sdef->fields[i];
            ev::ObjectBuilder fb;
            fb.set("name", f.name);
            fb.set("type", f.type.to_string());
            fb.set("byteOffset", static_cast<double>(byte_off));
            fb.set("std140Offset", static_cast<double>(types.block_field_offset(*sdef, f.name, true)));
            fb.set("std430Offset", static_cast<double>(types.block_field_offset(*sdef, f.name, false)));
            ev::Persistent fv(fb.get());
            fieldsArr.set(ev::setElement(fieldsArr.get(), static_cast<uint32_t>(i), fv.get()));
            byte_off += types.byte_size(f.type);
        }

        ev::ObjectBuilder out;
        out.set("name", name);
        out.set("byteSize", static_cast<double>(types.byte_size(st_type)));
        out.set("std140Size", static_cast<double>(l140.size));
        out.set("std140Align", static_cast<double>(l140.align));
        out.set("std430Size", static_cast<double>(l430.size));
        out.set("std430Align", static_cast<double>(l430.align));
        out.set("fields", fieldsArr.get());
        return out.get();
    });
    b.def("structView", 2, js_moduleStructView);
    b.def("knobGrad", 2, js_moduleKnobGrad);
    b.def("knobGradGrid", 3, js_moduleKnobGradGrid);
    b.def("repairKnobs", 2, js_moduleRepairKnobs);
    b.def("vjp", 2, js_moduleVjp);
    b.def("verifyAd", 1, js_moduleVerifyAd);
    b.def("fuse", 2, js_moduleFuse);
    b.def("mirHvp", 2, js_moduleMirHvp);
    b.accessor("functions", [](Value self, std::span<const Value>) -> Value {
        auto* h = static_cast<ModuleHandle*>(g_moduleClass.unwrap(self));
        if (!h || !h->cell->result) return ev::undefined();
        const auto& fns = h->cell->result->exported_functions;
        ev::Persistent arr(ev::makeArray(static_cast<uint32_t>(fns.size())));
        for (size_t i = 0; i < fns.size(); ++i) {
            ev::Persistent s(ev::fromUtf8(fns[i]));
            arr.set(ev::setElement(arr.get(), static_cast<uint32_t>(i), s.get()));
        }
        return arr.get();
    });
    b.def("fn", 1, [](Value self, std::span<const Value> args) -> Value {
        auto* h = static_cast<ModuleHandle*>(g_moduleClass.unwrap(self));
        if (!h || !h->cell->result) return ev::throwTypeError("KernelModule.fn: invalid receiver");
        if (args.empty() || !ev::isString(args[0])) {
            return ev::throwTypeError("KernelModule.fn: requires a function name string");
        }
        auto fn_handle = std::make_unique<FnHandle>();
        fn_handle->module_result = h->cell->result;
        fn_handle->owner = h->cell;
        fn_handle->generation = h->cell->generation;
        fn_handle->fn_name = ev::toUtf8(args[0]);
        std::string err;
        if (!buildPointKernelForFn(*fn_handle, &err)) {
            return ev::throwError("KernelModule.fn: " + err);
        }
        return g_fnClass.createInstance(std::move(fn_handle));
    });
    decorateModuleDiagExtras(b);
}

void decorateBroKernelExtras(ev::ObjectBuilder& b) {
    decorateModuleRegistry(b);
    decorateReload(b);
    decorateBroKernelDiagExtras(b);
    decorateBroKernelBatch(b);
}

void configureCompilerModulesAndOptions(
    std::span<const Value> args,
    Compiler& compiler,
    std::string& file,
    CompileOptions& compile_opts) {
    registerModulesInto(compiler);
    compiler.set_module_resolver([](std::string_view name) {
        return resolveRegisteredModule(name);
    });

    if (args.size() > 1 && ev::isObject(args[1])) {
        ev::Persistent opts(args[1]);
        const Value f = ev::getProperty(opts.get(), "file");
        if (ev::isString(f)) file = std::filesystem::path(ev::toUtf8(f)).filename().string();

        ev::Persistent mods(ev::getProperty(opts.get(), "modules"));
        if (ev::isObject(mods.get())) {
            auto object = ev::globalValue("Object");
            if (!object.found) ev::throwError("bro.kernel.compile: no Object global");
            ev::Persistent keysFn(ev::getProperty(object.value, "keys"));
            const Value marg = mods.get();
            auto keys = ev::call(keysFn.get(), ev::undefined(), std::span<const Value>(&marg, 1));
            if (keys.thrown) ev::throwValue(keys.value);
            ev::Persistent names(keys.value);
            const uint32_t n = static_cast<uint32_t>(ev::toDouble(ev::getProperty(names.get(), "length")));
            for (uint32_t i = 0; i < n; ++i) {
                const std::string name = ev::toUtf8(ev::getElement(names.get(), i));
                const Value src = ev::getProperty(mods.get(), name);
                if (!ev::isString(src)) ev::throwTypeError("bro.kernel.compile: module '" + name + "' is not a string");
                compiler.register_module(name, ev::toUtf8(src));
            }
        }

        const Value knobs = ev::getProperty(opts.get(), "knobs");
        if (ev::isObject(knobs)) {
            compile_opts.knob_overrides = parseKnobOverrides(knobs, "bro.kernel.compile");
        }
        const Value ep = ev::getProperty(opts.get(), "enableProbes");
        if (ev::isBool(ep)) compile_opts.enable_probes = ev::toBool(ep);
        const Value efp = ev::getProperty(opts.get(), "enableFragmentProbes");
        if (ev::isBool(efp)) compile_opts.enable_fragment_probes = ev::toBool(efp);
        const Value ec = ev::getProperty(opts.get(), "enableChecks");
        if (ev::isBool(ec)) compile_opts.enable_checks = ev::toBool(ec);
        const Value tnf = ev::getProperty(opts.get(), "trapNonFinite");
        if (ev::isBool(tnf)) compile_opts.trap_non_finite = ev::toBool(tnf);
        const Value rtk = ev::getProperty(opts.get(), "runtimeKnobs");
        if (ev::isBool(rtk)) compile_opts.runtime_knobs = ev::toBool(rtk);
        const Value tsl = ev::getProperty(opts.get(), "telemetrySlots");
        if (ev::isNumber(tsl)) {
            const double v = ev::toDouble(tsl);
            if (v < 0 || v > 1048576.0) {
                ev::throwRangeError("bro.kernel.compile: telemetrySlots must be in [0, 1048576]");
            }
            compile_opts.telemetry_slots = static_cast<uint32_t>(v);
        }
        const Value emsl = ev::getProperty(opts.get(), "emitMsl");
        if (ev::isBool(emsl)) compile_opts.emit_msl = ev::toBool(emsl);
        const Value eptx = ev::getProperty(opts.get(), "emitPtx");
        if (ev::isBool(eptx)) compile_opts.emit_ptx = ev::toBool(eptx);
        const Value edis = ev::getProperty(opts.get(), "emitSpirvDisassembly");
        if (ev::isBool(edis)) compile_opts.emit_spirv_disassembly = ev::toBool(edis);
        const Value hsb = ev::getProperty(opts.get(), "hardenSandbox");
        if (ev::isBool(hsb)) compile_opts.harden_sandbox = ev::toBool(hsb);
        const Value sml = ev::getProperty(opts.get(), "sandboxMaxLoopIterations");
        if (ev::isNumber(sml)) {
            const double v = ev::toDouble(sml);
            if (v >= 1.0 && v <= 4294967295.0) {
                compile_opts.sandbox_max_loop_iterations = static_cast<uint32_t>(v);
            }
        }
    }
}

} // namespace brokernel::api
