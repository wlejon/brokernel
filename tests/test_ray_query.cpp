// Tests for brokernel SPV_KHR_ray_query (`accel_struct`, `ray_query`, `std::ray`,
// linearity checks, SPIR-V validation, compile-cache round-trip, and RADV GPU execution).

#include "brokernel/brokernel.h"
#include "brokernel/compile_cache.h"

#undef NDEBUG
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#if defined(__linux__) && __has_include(<vulkan/vulkan.h>)
#define VK_NO_PROTOTYPES
#include <dlfcn.h>
#include <vulkan/vulkan.h>
#define BROKERNEL_TEST_HAS_VULKAN 1
#else
#define BROKERNEL_TEST_HAS_VULKAN 0
#endif

using namespace brokernel;

static bool spirv_valid(const CompiledKernel& k) {
    const std::string tool = BROKERNEL_SPIRV_VAL;
    if (tool.empty()) return true;
    auto dir = std::filesystem::temp_directory_path();
    auto spv = dir / ("brokernel_rq_" + k.name + ".spv");
    auto log = dir / ("brokernel_rq_" + k.name + ".txt");
    {
        std::ofstream out(spv, std::ios::binary);
        out.write(reinterpret_cast<const char*>(k.spirv.words.data()),
                  static_cast<std::streamsize>(k.spirv.words.size() * sizeof(uint32_t)));
    }
    std::string cmd = "\"" + tool + "\" --target-env vulkan1.3 \"" + spv.string() + "\" > \"" + log.string() + "\" 2>&1";
#ifdef _WIN32
    cmd = "\"" + cmd + "\"";   // cmd.exe takes the outermost quotes off
#endif
    if (std::system(cmd.c_str()) == 0) return true;
    std::ifstream in(log);
    std::cerr << "spirv-val rejected '" << k.name << "':\n" << in.rdbuf() << "\n";
    return false;
}

static void expect_error(const char* src, const char* substr, const char* label) {
    CompileOptions opts;
    opts.emit_spirv = true;
    opts.compile_cpu = false;
    auto res = compile_source(src, label, opts);
    if (res.ok) {
        std::cerr << "Expected error containing '" << substr << "' for " << label << ", but compilation succeeded!\n";
        assert(false);
    }
    std::string msg = res.error_message();
    if (msg.find(substr) == std::string::npos) {
        std::cerr << "Expected error containing '" << substr << "' for " << label << ", got:\n" << msg << "\n";
        assert(false);
    }
}

static void test_sema_linearity_and_errors() {
    // 1. Copy-init from another ray_query variable
    expect_error(R"(
        @kernel @workgroup_size(1, 1, 1)
        fn bad_copy(@binding(0, 0) tlas: accel_struct) {
            let rq = ray_query();
            let rq2 = rq;
        }
    )", "cannot be copied", "bad_copy.bk");

    // 2. Reassignment of ray_query
    expect_error(R"(
        @kernel @workgroup_size(1, 1, 1)
        fn bad_reassign(@binding(0, 0) tlas: accel_struct) {
            var rq = ray_query();
            rq = ray_query();
        }
    )", "cannot reassign 'ray_query'", "bad_reassign.bk");

    // 3. Uninitialized ray_query
    expect_error(R"(
        @kernel @workgroup_size(1, 1, 1)
        fn bad_uninit() {
            var rq: ray_query;
        }
    )", "must be initialized with 'ray_query()'", "bad_uninit.bk");

    // 4. ray_query in struct field
    expect_error(R"(
        struct Bad { rq: ray_query }
        @kernel @workgroup_size(1, 1, 1)
        fn bad_struct() {}
    )", "a struct field", "bad_struct.bk");

    // 5. ray_query in array
    expect_error(R"(
        @kernel @workgroup_size(1, 1, 1)
        fn bad_arr() {
            var a: array<ray_query, 2>;
        }
    )", "an array element", "bad_arr.bk");

    // 6. ray_query as function return type or parameter
    expect_error(R"(
        fn make_rq() -> ray_query { return ray_query(); }
        @kernel @workgroup_size(1, 1, 1)
        fn bad_ret() {}
    )", "a function return type", "bad_ret.bk");

    expect_error(R"(
        fn use_rq(rq: ray_query) {}
        @kernel @workgroup_size(1, 1, 1)
        fn bad_param() {}
    )", "cannot be a function parameter", "bad_param.bk");

    // 7. @cpu kernel using ray_query or accel_struct
    expect_error(R"(
        @cpu @kernel @workgroup_size(1, 1, 1)
        fn bad_cpu(@binding(0, 0) tlas: accel_struct) {
            let rq = ray_query();
        }
    )", "GPU-only", "bad_cpu.bk");

    // 8. Column index out of range
    expect_error(R"(
        @kernel @workgroup_size(1, 1, 1)
        fn bad_col(@binding(0, 0) tlas: accel_struct) {
            let rq = ray_query();
            let c = rq.committed_object_to_world_col(4);
        }
    )", "0..3", "bad_col.bk");
}

static void test_compute_and_fragment_spirv_and_cache() {
    const char* src = R"(
        import std::ray::*;

        @binding(0, 0) var scene_tlas: accel_struct;

        fn trace_shadow(tlas: accel_struct, o: vec3<f32>, d: vec3<f32>, tmax: f32) -> f32 {
            let rq = ray_query();
            rq.init(tlas, RAY_FLAG_OPAQUE | RAY_FLAG_TERMINATE_ON_FIRST_HIT, 0xFFu, o, 0.001, d, tmax);
            while rq.proceed() {
                if rq.candidate_type() == CANDIDATE_AABB {
                    if rq.candidate_aabb_opaque() {
                        rq.generate(0.5);
                    }
                } else {
                    rq.confirm();
                }
            }
            if rq.committed_type() != COMMITTED_NOTHING {
                let c0 = rq.committed_object_to_world_col(0);
                let w0 = rq.committed_world_to_object_col(3);
                let ro = rq.committed_object_ray_origin();
                let rd = rq.committed_object_ray_direction();
                return rq.committed_t() + (c0.x + w0.x + ro.x + rd.x) * 0.0;
            }
            return -1.0;
        }

        @kernel @workgroup_size(64, 1, 1)
        fn ray_compute(@binding(0, 1) out_buf: buffer<f32>) {
            let gid = global_id_x();
            let hit_t = trace_shadow(scene_tlas, vec3<f32>(0.0, 0.0, -2.0), vec3<f32>(0.0, 0.0, 1.0), 100.0);
            out_buf[gid] = hit_t;
        }

        @fragment
        fn ray_fragment(@location(0) uv: vec2<f32>) {
            let hit_t = trace_shadow(scene_tlas, vec3<f32>(uv.x, uv.y, -2.0), vec3<f32>(0.0, 0.0, 1.0), 50.0);
            set_frag_color(vec4<f32>(hit_t, 0.0, 0.0, 1.0));
        }
    )";

    CompileOptions opts;
    opts.emit_spirv = true;
    opts.emit_spirv_disassembly = true;
    opts.spirv_version = 0x00010500u;

    auto cache_dir = std::filesystem::temp_directory_path() / "brokernel_rq_cache_test";
    std::error_code ec;
    std::filesystem::remove_all(cache_dir, ec);

    set_compile_cache(CompileCacheConfig{cache_dir});
    Compiler compiler;
    auto res1 = compiler.compile_source(src, "ray_stages.bk", opts);
    if (!res1.ok) {
        std::cerr << res1.error_message() << "\n";
    }
    assert(res1.ok);
    assert(res1.cache_status == CacheStatus::Miss);
    assert(res1.kernels.size() == 2);

    for (const auto& k : res1.kernels) {
        assert(!k.spirv.words.empty());
        assert(spirv_valid(k));
        assert(!k.has_cpu_build());
        bool found_as = false;
        for (const auto& d : k.spirv.descriptors) {
            if (d.set == 0 && d.binding == 0 &&
                d.kind == brass::target::SpirvDescriptorKind::AccelerationStructure) {
                found_as = true;
            }
        }
        assert(found_as);
    }

    // Second compile must hit cache and preserve AccelerationStructure descriptor metadata.
    auto res2 = compiler.compile_source(src, "ray_stages.bk", opts);
    assert(res2.ok);
    assert(res2.cache_status == CacheStatus::Hit);
    assert(res2.kernels.size() == 2);
    for (const auto& k : res2.kernels) {
        assert(spirv_valid(k));
        bool found_as = false;
        for (const auto& d : k.spirv.descriptors) {
            if (d.set == 0 && d.binding == 0 &&
                d.kind == brass::target::SpirvDescriptorKind::AccelerationStructure) {
                found_as = true;
            }
        }
        assert(found_as);
    }
    set_compile_cache(CompileCacheConfig{});
    std::filesystem::remove_all(cache_dir, ec);
}

#if BROKERNEL_TEST_HAS_VULKAN
struct HitOut {
    uint32_t committed_type;
    float t;
    float bary_u;
    float bary_v;
    uint32_t custom_idx;
    uint32_t prim_idx;
    uint32_t front_face;
    uint32_t inst_id;
};

static bool run_vulkan_rt_hardware_test() {
    void* lib = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!lib) return false;
    auto get_inst_proc = reinterpret_cast<PFN_vkGetInstanceProcAddr>(dlsym(lib, "vkGetInstanceProcAddr"));
    if (!get_inst_proc) { dlclose(lib); return false; }

    auto vkCreateInstance = reinterpret_cast<PFN_vkCreateInstance>(get_inst_proc(nullptr, "vkCreateInstance"));
    if (!vkCreateInstance) { dlclose(lib); return false; }

    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "brokernel_rq_test";
    app.apiVersion = VK_API_VERSION_1_2;

    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;

    VkInstance inst = VK_NULL_HANDLE;
    if (vkCreateInstance(&ici, nullptr, &inst) != VK_SUCCESS) { dlclose(lib); return false; }

#define LOAD_INST(fn) auto fn = reinterpret_cast<PFN_##fn>(get_inst_proc(inst, #fn))
    LOAD_INST(vkDestroyInstance);
    LOAD_INST(vkEnumeratePhysicalDevices);
    LOAD_INST(vkEnumerateDeviceExtensionProperties);
    LOAD_INST(vkGetPhysicalDeviceFeatures2);
    LOAD_INST(vkGetPhysicalDeviceQueueFamilyProperties);
    LOAD_INST(vkGetPhysicalDeviceMemoryProperties);
    LOAD_INST(vkCreateDevice);
    LOAD_INST(vkGetDeviceProcAddr);
#undef LOAD_INST

    uint32_t pd_count = 0;
    vkEnumeratePhysicalDevices(inst, &pd_count, nullptr);
    if (pd_count == 0) { vkDestroyInstance(inst, nullptr); dlclose(lib); return false; }
    std::vector<VkPhysicalDevice> pds(pd_count);
    vkEnumeratePhysicalDevices(inst, &pd_count, pds.data());

    VkPhysicalDevice pd = VK_NULL_HANDLE;
    uint32_t qfam = UINT32_MAX;
    for (VkPhysicalDevice cand : pds) {
        uint32_t ext_cnt = 0;
        vkEnumerateDeviceExtensionProperties(cand, nullptr, &ext_cnt, nullptr);
        std::vector<VkExtensionProperties> exts(ext_cnt);
        vkEnumerateDeviceExtensionProperties(cand, nullptr, &ext_cnt, exts.data());
        auto has_ext = [&](const char* name) {
            for (const auto& e : exts) if (std::strcmp(e.extensionName, name) == 0) return true;
            return false;
        };
        if (!has_ext(VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME) ||
            !has_ext(VK_KHR_RAY_QUERY_EXTENSION_NAME) ||
            !has_ext(VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME)) {
            continue;
        }
        VkPhysicalDeviceRayQueryFeaturesKHR rq_f{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
        VkPhysicalDeviceAccelerationStructureFeaturesKHR as_f{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR, &rq_f};
        VkPhysicalDeviceVulkan12Features v12_f{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &as_f};
        VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &v12_f};
        vkGetPhysicalDeviceFeatures2(cand, &f2);
        if (!rq_f.rayQuery || !as_f.accelerationStructure || !v12_f.bufferDeviceAddress) continue;

        uint32_t qcnt = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(cand, &qcnt, nullptr);
        std::vector<VkQueueFamilyProperties> qprops(qcnt);
        vkGetPhysicalDeviceQueueFamilyProperties(cand, &qcnt, qprops.data());
        for (uint32_t i = 0; i < qcnt; ++i) {
            if (qprops[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
                pd = cand;
                qfam = i;
                break;
            }
        }
        if (pd != VK_NULL_HANDLE) break;
    }
    if (pd == VK_NULL_HANDLE) {
        vkDestroyInstance(inst, nullptr);
        dlclose(lib);
        return false;
    }

    float qprio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = qfam;
    qci.queueCount = 1;
    qci.pQueuePriorities = &qprio;

    const char* req_exts[] = {
        VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME,
        VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,
        VK_KHR_RAY_QUERY_EXTENSION_NAME,
    };
    VkPhysicalDeviceRayQueryFeaturesKHR rq_en{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
    rq_en.rayQuery = VK_TRUE;
    VkPhysicalDeviceAccelerationStructureFeaturesKHR as_en{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR, &rq_en};
    as_en.accelerationStructure = VK_TRUE;
    VkPhysicalDeviceVulkan12Features v12_en{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &as_en};
    v12_en.bufferDeviceAddress = VK_TRUE;

    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &v12_en};
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = 3;
    dci.ppEnabledExtensionNames = req_exts;

    VkDevice dev = VK_NULL_HANDLE;
    assert(vkCreateDevice(pd, &dci, nullptr, &dev) == VK_SUCCESS);

#define LOAD_DEV(fn) auto fn = reinterpret_cast<PFN_##fn>(vkGetDeviceProcAddr(dev, #fn))
    LOAD_DEV(vkDestroyDevice);
    LOAD_DEV(vkGetDeviceQueue);
    LOAD_DEV(vkCreateBuffer);
    LOAD_DEV(vkDestroyBuffer);
    LOAD_DEV(vkGetBufferMemoryRequirements);
    LOAD_DEV(vkAllocateMemory);
    LOAD_DEV(vkFreeMemory);
    LOAD_DEV(vkBindBufferMemory);
    LOAD_DEV(vkMapMemory);
    LOAD_DEV(vkUnmapMemory);
    LOAD_DEV(vkGetBufferDeviceAddress);
    LOAD_DEV(vkCreateAccelerationStructureKHR);
    LOAD_DEV(vkDestroyAccelerationStructureKHR);
    LOAD_DEV(vkGetAccelerationStructureBuildSizesKHR);
    LOAD_DEV(vkGetAccelerationStructureDeviceAddressKHR);
    LOAD_DEV(vkCmdBuildAccelerationStructuresKHR);
    LOAD_DEV(vkCreateCommandPool);
    LOAD_DEV(vkDestroyCommandPool);
    LOAD_DEV(vkAllocateCommandBuffers);
    LOAD_DEV(vkBeginCommandBuffer);
    LOAD_DEV(vkEndCommandBuffer);
    LOAD_DEV(vkCmdPipelineBarrier);
    LOAD_DEV(vkQueueSubmit);
    LOAD_DEV(vkQueueWaitIdle);
    LOAD_DEV(vkCreateShaderModule);
    LOAD_DEV(vkDestroyShaderModule);
    LOAD_DEV(vkCreateDescriptorSetLayout);
    LOAD_DEV(vkDestroyDescriptorSetLayout);
    LOAD_DEV(vkCreatePipelineLayout);
    LOAD_DEV(vkDestroyPipelineLayout);
    LOAD_DEV(vkCreateComputePipelines);
    LOAD_DEV(vkDestroyPipeline);
    LOAD_DEV(vkCreateDescriptorPool);
    LOAD_DEV(vkDestroyDescriptorPool);
    LOAD_DEV(vkAllocateDescriptorSets);
    LOAD_DEV(vkUpdateDescriptorSets);
    LOAD_DEV(vkCmdBindPipeline);
    LOAD_DEV(vkCmdBindDescriptorSets);
    LOAD_DEV(vkCmdDispatch);
#undef LOAD_DEV

    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(dev, qfam, 0, &queue);

    VkPhysicalDeviceMemoryProperties mprops{};
    vkGetPhysicalDeviceMemoryProperties(pd, &mprops);
    auto find_mem = [&](uint32_t bits, VkMemoryPropertyFlags flags) -> uint32_t {
        for (uint32_t i = 0; i < mprops.memoryTypeCount; ++i) {
            if ((bits & (1u << i)) && (mprops.memoryTypes[i].propertyFlags & flags) == flags) return i;
        }
        assert(false);
        return 0;
    };

    struct Buf {
        VkBuffer buf = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        VkDeviceAddress addr = 0;
        void* mapped = nullptr;
    };
    std::vector<Buf> bufs;
    auto make_buf = [&](VkDeviceSize sz, VkBufferUsageFlags usage, bool host_visible) -> Buf {
        Buf b{};
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = sz;
        bci.usage = usage | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        assert(vkCreateBuffer(dev, &bci, nullptr, &b.buf) == VK_SUCCESS);
        VkMemoryRequirements mr{};
        vkGetBufferMemoryRequirements(dev, b.buf, &mr);
        VkMemoryAllocateFlagsInfo afi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
        afi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &afi};
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = find_mem(mr.memoryTypeBits,
            host_visible ? (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
                         : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        assert(vkAllocateMemory(dev, &mai, nullptr, &b.mem) == VK_SUCCESS);
        assert(vkBindBufferMemory(dev, b.buf, b.mem, 0) == VK_SUCCESS);
        VkBufferDeviceAddressInfo bdai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
        bdai.buffer = b.buf;
        b.addr = vkGetBufferDeviceAddress(dev, &bdai);
        if (host_visible) {
            assert(vkMapMemory(dev, b.mem, 0, sz, 0, &b.mapped) == VK_SUCCESS);
        }
        bufs.push_back(b);
        return b;
    };

    // Triangle at z = 2.0 covering [-1, 1] x [-1, 1] (CCW facing -Z -> front face when ray goes +Z).
    const float tri_verts[9] = {
        -1.0f, -1.0f, 2.0f,
         1.0f, -1.0f, 2.0f,
         0.0f,  1.0f, 2.0f,
    };
    Buf vb = make_buf(sizeof(tri_verts), VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR, true);
    std::memcpy(vb.mapped, tri_verts, sizeof(tri_verts));

    // Procedural AABB for sphere at (4.0, 0.0, 3.0) with radius 1.0 -> [3,-1,2]..[5,1,4].
    const VkAabbPositionsKHR aabb{3.0f, -1.0f, 2.0f, 5.0f, 1.0f, 4.0f};
    Buf aabb_buf = make_buf(sizeof(aabb), VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR, true);
    std::memcpy(aabb_buf.mapped, &aabb, sizeof(aabb));

    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pci.queueFamilyIndex = qfam;
    assert(vkCreateCommandPool(dev, &pci, nullptr, &pool) == VK_SUCCESS);

    auto run_once = [&](auto&& record) {
        VkCommandBuffer cb = VK_NULL_HANDLE;
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cbai.commandPool = pool;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1;
        assert(vkAllocateCommandBuffers(dev, &cbai, &cb) == VK_SUCCESS);
        VkCommandBufferBeginInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        cbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        assert(vkBeginCommandBuffer(cb, &cbi) == VK_SUCCESS);
        record(cb);
        assert(vkEndCommandBuffer(cb) == VK_SUCCESS);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb;
        assert(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE) == VK_SUCCESS);
        assert(vkQueueWaitIdle(queue) == VK_SUCCESS);
    };

    std::vector<VkAccelerationStructureKHR> all_as;
    auto build_as = [&](VkAccelerationStructureTypeKHR type,
                        const VkAccelerationStructureGeometryKHR& geom,
                        uint32_t prim_count) -> std::pair<VkAccelerationStructureKHR, VkDeviceAddress> {
        VkAccelerationStructureBuildGeometryInfoKHR bgi{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
        bgi.type = type;
        bgi.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
        bgi.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
        bgi.geometryCount = 1;
        bgi.pGeometries = &geom;

        VkAccelerationStructureBuildSizesInfoKHR bsi{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
        vkGetAccelerationStructureBuildSizesKHR(dev, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                                                &bgi, &prim_count, &bsi);

        Buf as_buf = make_buf(bsi.accelerationStructureSize, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR, false);
        Buf scratch = make_buf(bsi.buildScratchSize + 256, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);

        VkAccelerationStructureCreateInfoKHR asci{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
        asci.buffer = as_buf.buf;
        asci.size = bsi.accelerationStructureSize;
        asci.type = type;
        VkAccelerationStructureKHR as = VK_NULL_HANDLE;
        assert(vkCreateAccelerationStructureKHR(dev, &asci, nullptr, &as) == VK_SUCCESS);
        all_as.push_back(as);

        bgi.dstAccelerationStructure = as;
        bgi.scratchData.deviceAddress = (scratch.addr + 255u) & ~VkDeviceAddress{255u};
        VkAccelerationStructureBuildRangeInfoKHR bri{};
        bri.primitiveCount = prim_count;
        const VkAccelerationStructureBuildRangeInfoKHR* p_bri = &bri;

        run_once([&](VkCommandBuffer cb) {
            vkCmdBuildAccelerationStructuresKHR(cb, 1, &bgi, &p_bri);
            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            mb.srcAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
            mb.dstAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_SHADER_READ_BIT;
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                                 VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0, 1, &mb, 0, nullptr, 0, nullptr);
        });

        VkAccelerationStructureDeviceAddressInfoKHR adai{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR};
        adai.accelerationStructure = as;
        VkDeviceAddress addr = vkGetAccelerationStructureDeviceAddressKHR(dev, &adai);
        return {as, addr};
    };

    VkAccelerationStructureGeometryKHR tri_geom{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
    tri_geom.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
    tri_geom.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
    tri_geom.geometry.triangles.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
    tri_geom.geometry.triangles.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
    tri_geom.geometry.triangles.vertexData.deviceAddress = vb.addr;
    tri_geom.geometry.triangles.vertexStride = 12;
    tri_geom.geometry.triangles.maxVertex = 2;
    tri_geom.geometry.triangles.indexType = VK_INDEX_TYPE_NONE_KHR;
    auto [tri_blas, tri_addr] = build_as(VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR, tri_geom, 1);
    (void)tri_blas;

    VkAccelerationStructureGeometryKHR aabb_geom{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
    aabb_geom.geometryType = VK_GEOMETRY_TYPE_AABBS_KHR;
    aabb_geom.flags = 0; // non-opaque procedural AABB
    aabb_geom.geometry.aabbs.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_AABBS_DATA_KHR;
    aabb_geom.geometry.aabbs.data.deviceAddress = aabb_buf.addr;
    aabb_geom.geometry.aabbs.stride = sizeof(VkAabbPositionsKHR);
    auto [aabb_blas, aabb_addr] = build_as(VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR, aabb_geom, 1);
    (void)aabb_blas;

    VkAccelerationStructureInstanceKHR instances[2]{};
    auto set_id_xform = [](VkTransformMatrixKHR& m) {
        std::memset(&m, 0, sizeof(m));
        m.matrix[0][0] = 1.0f; m.matrix[1][1] = 1.0f; m.matrix[2][2] = 1.0f;
    };
    set_id_xform(instances[0].transform);
    instances[0].instanceCustomIndex = 101;
    instances[0].mask = 0xFF;
    instances[0].flags = 0;
    instances[0].accelerationStructureReference = tri_addr;

    set_id_xform(instances[1].transform);
    instances[1].instanceCustomIndex = 202;
    instances[1].mask = 0xFF;
    instances[1].flags = 0;
    instances[1].accelerationStructureReference = aabb_addr;

    Buf inst_buf = make_buf(sizeof(instances), VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR, true);
    std::memcpy(inst_buf.mapped, instances, sizeof(instances));

    VkAccelerationStructureGeometryKHR inst_geom{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
    inst_geom.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
    inst_geom.geometry.instances.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
    inst_geom.geometry.instances.data.deviceAddress = inst_buf.addr;
    auto [tlas, tlas_addr] = build_as(VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR, inst_geom, 2);
    (void)tlas_addr;

    // Compile brokernel compute shader with triangle + procedural AABB sphere intersection.
    const char* kernel_src = R"(
        import std::ray::*;

        struct HitOut {
            committed_type: u32,
            t: f32,
            bary_u: f32,
            bary_v: f32,
            custom_idx: u32,
            prim_idx: u32,
            front_face: u32,
            inst_id: u32,
        }

        @kernel @workgroup_size(1, 1, 1)
        fn trace_3_rays(@binding(0, 0) tlas: accel_struct,
                        @binding(0, 1) out_hits: buffer<HitOut>) {
            let gid = global_id_x();
            var orig = vec3<f32>(0.0, 0.0, 0.0);
            if gid == 1 {
                orig = vec3<f32>(4.0, 0.0, 0.0);
            } else if gid == 2 {
                orig = vec3<f32>(-10.0, 0.0, 0.0);
            }
            let dir = vec3<f32>(0.0, 0.0, 1.0);
            let rq = ray_query();
            rq.init(tlas, RAY_FLAG_NONE, 0xFFu, orig, 0.001, dir, 100.0);
            while rq.proceed() {
                if rq.candidate_type() == CANDIDATE_AABB {
                    // Sphere at (4, 0, 3), radius 1.0
                    let center = vec3<f32>(4.0, 0.0, 3.0);
                    let oc = orig - center;
                    let b = dot(oc, dir);
                    let c = dot(oc, oc) - 1.0;
                    let disc = b * b - c;
                    if disc >= 0.0 {
                        let t_hit = -b - sqrt(disc);
                        // Within the ray's [tmin, tmax]; generate() itself keeps
                        // the nearer of this and anything committed. (The
                        // committed T is not defined before a commit.)
                        if t_hit >= 0.001 && t_hit <= 100.0 {
                            rq.generate(t_hit);
                        }
                    }
                }
            }
            // The committed intersection's values are defined only when
            // there is one, and barycentrics and the face only for a
            // triangle (llvmpipe crashes reading them on a miss).
            let ctype = rq.committed_type();
            var t: f32 = 0.0;
            var bary_u: f32 = 0.0;
            var bary_v: f32 = 0.0;
            var custom_idx: u32 = 0u;
            var prim_idx: u32 = 0u;
            var ff: u32 = 0u;
            var inst_id: u32 = 0u;
            if ctype != 0u {
                t = rq.committed_t();
                custom_idx = rq.committed_instance_custom_index();
                prim_idx = rq.committed_primitive_index();
                inst_id = rq.committed_instance_id();
            }
            if ctype == 1u {
                let bary = rq.committed_barycentrics();
                bary_u = bary.x;
                bary_v = bary.y;
                ff = rq.committed_front_face() ? 1u : 0u;
            }
            out_hits[gid] = HitOut {
                committed_type: ctype,
                t: t,
                bary_u: bary_u,
                bary_v: bary_v,
                custom_idx: custom_idx,
                prim_idx: prim_idx,
                front_face: ff,
                inst_id: inst_id,
            };
        }
    )";

    CompileOptions opts;
    opts.emit_spirv = true;
    opts.spirv_version = 0x00010500u;
    auto cres = compile_source(kernel_src, "trace_3_rays.bk", opts);
    if (!cres.ok) {
        std::cerr << cres.error_message() << "\n";
    }
    assert(cres.ok);
    const CompiledKernel* ck = cres.default_kernel();
    assert(ck && spirv_valid(*ck));

    Buf out_buf = make_buf(sizeof(HitOut) * 3, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true);
    std::memset(out_buf.mapped, 0, sizeof(HitOut) * 3);

    VkShaderModule sm = VK_NULL_HANDLE;
    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smci.codeSize = ck->spirv.words.size() * sizeof(uint32_t);
    smci.pCode = ck->spirv.words.data();
    assert(vkCreateShaderModule(dev, &smci, nullptr, &sm) == VK_SUCCESS);

    VkDescriptorSetLayoutBinding bindings[2]{};
    bindings[0].binding = 0;
    bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
    bindings[0].descriptorCount = 1;
    bindings[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    bindings[1].binding = 1;
    bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    bindings[1].descriptorCount = 1;
    bindings[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dslci.bindingCount = 2;
    dslci.pBindings = bindings;
    assert(vkCreateDescriptorSetLayout(dev, &dslci, nullptr, &dsl) == VK_SUCCESS);

    VkPipelineLayout pl = VK_NULL_HANDLE;
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &dsl;
    assert(vkCreatePipelineLayout(dev, &plci, nullptr, &pl) == VK_SUCCESS);

    VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = sm;
    cpci.stage.pName = ck->spirv.entry.c_str();
    cpci.layout = pl;
    VkPipeline pipe = VK_NULL_HANDLE;
    assert(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipe) == VK_SUCCESS);

    VkDescriptorPoolSize dps[2]{
        {VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1},
    };
    VkDescriptorPool dpool = VK_NULL_HANDLE;
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.maxSets = 1;
    dpci.poolSizeCount = 2;
    dpci.pPoolSizes = dps;
    assert(vkCreateDescriptorPool(dev, &dpci, nullptr, &dpool) == VK_SUCCESS);

    VkDescriptorSet ds = VK_NULL_HANDLE;
    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dsai.descriptorPool = dpool;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &dsl;
    assert(vkAllocateDescriptorSets(dev, &dsai, &ds) == VK_SUCCESS);

    VkWriteDescriptorSetAccelerationStructureKHR as_write{
        VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR};
    as_write.accelerationStructureCount = 1;
    as_write.pAccelerationStructures = &tlas;

    VkDescriptorBufferInfo dbi{out_buf.buf, 0, sizeof(HitOut) * 3};
    VkWriteDescriptorSet writes[2]{};
    writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[0].pNext = &as_write;
    writes[0].dstSet = ds;
    writes[0].dstBinding = 0;
    writes[0].descriptorCount = 1;
    writes[0].descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
    writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[1].dstSet = ds;
    writes[1].dstBinding = 1;
    writes[1].descriptorCount = 1;
    writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[1].pBufferInfo = &dbi;
    vkUpdateDescriptorSets(dev, 2, writes, 0, nullptr);

    run_once([&](VkCommandBuffer cb) {
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, nullptr);
        vkCmdDispatch(cb, 3, 1, 1);
    });

    const auto* hits = static_cast<const HitOut*>(out_buf.mapped);
    // Ray 0: hits triangle at (0,0,2) -> t=2.0, custom_idx=101, prim=0, bary=(0.25, 0.5)
    assert(hits[0].committed_type == 1u);
    assert(std::fabs(hits[0].t - 2.0f) < 1e-4f);
    assert(std::fabs(hits[0].bary_u - 0.25f) < 1e-4f);
    assert(std::fabs(hits[0].bary_v - 0.5f) < 1e-4f);
    assert(hits[0].custom_idx == 101u);
    assert(hits[0].prim_idx == 0u);
    assert(hits[0].inst_id == 0u);

    // Ray 1: hits procedural AABB sphere at (4,0,2) -> t=2.0, custom_idx=202, inst_id=1
    assert(hits[1].committed_type == 2u);
    assert(std::fabs(hits[1].t - 2.0f) < 1e-4f);
    assert(hits[1].custom_idx == 202u);
    assert(hits[1].prim_idx == 0u);
    assert(hits[1].inst_id == 1u);

    // Ray 2: misses everything -> committed_type == 0
    assert(hits[2].committed_type == 0u);

    std::cout << "[test_ray_query] Vulkan hardware RT verified: tri t=" << hits[0].t
              << " bary=(" << hits[0].bary_u << "," << hits[0].bary_v << "), "
              << "aabb sphere t=" << hits[1].t << ", miss=" << hits[2].committed_type << "\n";

    vkDestroyDescriptorPool(dev, dpool, nullptr);
    vkDestroyPipeline(dev, pipe, nullptr);
    vkDestroyPipelineLayout(dev, pl, nullptr);
    vkDestroyDescriptorSetLayout(dev, dsl, nullptr);
    vkDestroyShaderModule(dev, sm, nullptr);
    vkDestroyCommandPool(dev, pool, nullptr);
    for (auto as : all_as) vkDestroyAccelerationStructureKHR(dev, as, nullptr);
    for (const auto& b : bufs) {
        if (b.mapped) vkUnmapMemory(dev, b.mem);
        vkDestroyBuffer(dev, b.buf, nullptr);
        vkFreeMemory(dev, b.mem, nullptr);
    }
    vkDestroyDevice(dev, nullptr);
    vkDestroyInstance(inst, nullptr);
    dlclose(lib);
    return true;
}
#endif

int main() {
    test_sema_linearity_and_errors();
    test_compute_and_fragment_spirv_and_cache();
#if BROKERNEL_TEST_HAS_VULKAN
    if (!run_vulkan_rt_hardware_test()) {
        std::cout << "[test_ray_query] No Vulkan VK_KHR_ray_query device; skipping GPU execution (77)\n";
        return 77;
    }
#endif
    std::cout << "[test_ray_query] All tests passed.\n";
    return 0;
}
