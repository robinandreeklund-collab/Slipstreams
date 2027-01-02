// The Vulkan base: one device, one compute queue, memory the shaders reach by address, kernels, and recorded command
// buffers. vulkan-1.dll comes with the graphics driver and is loaded by hand, so a program needs nothing else installed.
//
// Kernels get their arguments as push constants (buffer addresses and integers); there are no descriptor sets. Every
// kernel runs with subgroups of 32 that are full, so a subgroup is what a warp is in the CUDA engine.
#pragma once
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan_core.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define VKI(X) X(vkEnumeratePhysicalDevices) X(vkGetPhysicalDeviceProperties2) X(vkGetPhysicalDeviceFeatures2) X(vkGetPhysicalDeviceMemoryProperties) \
    X(vkGetPhysicalDeviceQueueFamilyProperties) X(vkEnumerateDeviceExtensionProperties) X(vkCreateDevice) X(vkGetDeviceProcAddr) X(vkDestroyInstance)
#define VKD(X) X(vkDestroyDevice) X(vkGetDeviceQueue) X(vkCreateBuffer) X(vkDestroyBuffer) X(vkGetBufferMemoryRequirements) X(vkAllocateMemory) X(vkFreeMemory) \
    X(vkBindBufferMemory) X(vkMapMemory) X(vkGetBufferDeviceAddress) X(vkCreateShaderModule) X(vkDestroyShaderModule) X(vkCreatePipelineLayout) \
    X(vkDestroyPipelineLayout) X(vkCreateComputePipelines) X(vkDestroyPipeline) X(vkCreateCommandPool) X(vkDestroyCommandPool) X(vkAllocateCommandBuffers) \
    X(vkFreeCommandBuffers) X(vkBeginCommandBuffer) X(vkEndCommandBuffer) X(vkCmdBindPipeline) X(vkCmdPushConstants) X(vkCmdDispatch) X(vkCmdDispatchIndirect) \
    X(vkCmdPipelineBarrier) X(vkCmdCopyBuffer) X(vkCmdResetQueryPool) X(vkCmdWriteTimestamp) X(vkCreateQueryPool) X(vkDestroyQueryPool) X(vkGetQueryPoolResults) \
    X(vkCreateFence) X(vkDestroyFence) X(vkResetFences) X(vkWaitForFences) X(vkQueueSubmit) X(vkDeviceWaitIdle)
#define X(f) static PFN_##f f;
VKI(X) VKD(X)
#undef X

static void vk_fail(const char *what, int r, int line) { fprintf(stderr, "vulkan: %s gave %d (line %d)\n", what, r, line); exit(1); }
#define VK(e) do { const VkResult r_ = (e); if (r_ != VK_SUCCESS) vk_fail(#e, (int)r_, __LINE__); } while (0)

struct Buf { VkBuffer b = VK_NULL_HANDLE; VkDeviceMemory m = VK_NULL_HANDLE; VkDeviceAddress a = 0; void *p = nullptr; size_t n = 0; bool local = false; };
struct Kernel { VkPipeline p = VK_NULL_HANDLE; VkPipelineLayout l = VK_NULL_HANDLE; uint32_t push = 0; };

struct Gpu {
    VkInstance inst = VK_NULL_HANDLE; VkPhysicalDevice pd = VK_NULL_HANDLE; VkDevice dev = VK_NULL_HANDLE; VkQueue q = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE; uint32_t fam = 0; double ns_tick = 1; std::string name, driver;
    VkPhysicalDeviceProperties2 prop = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    VkPhysicalDeviceVulkan11Properties p11 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES};
    VkPhysicalDeviceVulkan12Properties p12 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES};
    VkPhysicalDeviceVulkan13Properties p13 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES};
    VkPhysicalDeviceMemoryProperties mem = {}; bool ask = false; PFN_vkGetShaderInfoAMD info = nullptr;     // ask, before open(): for what the driver says of a kernel it compiled

    // want: a part of the device's name, or null for the first Radeon (then the first device).
    void open(const char *want) {
        const HMODULE dll = LoadLibraryExA("vulkan-1.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (!dll) { fprintf(stderr, "vulkan-1.dll is missing: install the graphics driver\n"); exit(1); }
        const auto gip = (PFN_vkGetInstanceProcAddr)GetProcAddress(dll, "vkGetInstanceProcAddr");
        const auto mk = (PFN_vkCreateInstance)gip(nullptr, "vkCreateInstance");
        VkApplicationInfo ai = {VK_STRUCTURE_TYPE_APPLICATION_INFO}; ai.apiVersion = VK_API_VERSION_1_3; ai.pEngineName = "slipstream";
        VkInstanceCreateInfo ic = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO}; ic.pApplicationInfo = &ai;
        VK(mk(&ic, nullptr, &inst));
#define X(f) f = (PFN_##f)gip(inst, #f); if (!f) { fprintf(stderr, "vulkan: no " #f "\n"); exit(1); }
        VKI(X)
#undef X
        uint32_t n = 0; VK(vkEnumeratePhysicalDevices(inst, &n, nullptr)); std::vector<VkPhysicalDevice> all(n); VK(vkEnumeratePhysicalDevices(inst, &n, all.data()));
        for (int pass = 0; pass < 2 && !pd; ++pass) for (auto d : all) {
            VkPhysicalDeviceProperties2 p = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2}; vkGetPhysicalDeviceProperties2(d, &p);
            if (want ? strstr(p.properties.deviceName, want) != nullptr : pass || p.properties.vendorID == 0x1002) { pd = d; break; }
        }
        if (!pd) { fprintf(stderr, "no Vulkan device%s%s\n", want ? " named " : "", want ? want : ""); exit(1); }
        prop.pNext = &p11; p11.pNext = &p12; p12.pNext = &p13; vkGetPhysicalDeviceProperties2(pd, &prop); vkGetPhysicalDeviceMemoryProperties(pd, &mem);
        name = prop.properties.deviceName; driver = std::string(p12.driverName) + " " + p12.driverInfo; ns_tick = prop.properties.limits.timestampPeriod;
        VkPhysicalDeviceVulkan13Features h13 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
        VkPhysicalDeviceVulkan12Features h12 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES}; h12.pNext = &h13;
        VkPhysicalDeviceFeatures2 h = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2}; h.pNext = &h12; vkGetPhysicalDeviceFeatures2(pd, &h);
        if (prop.properties.apiVersion < VK_API_VERSION_1_3 || !h12.bufferDeviceAddress || !h13.subgroupSizeControl || !h13.computeFullSubgroups || !h13.shaderIntegerDotProduct
            || p13.minSubgroupSize > 32 || p13.maxSubgroupSize < 32) { fprintf(stderr, "%s lacks something the engine needs (Vulkan 1.3, buffer addresses, subgroups of 32, integer dot products)\n", name.c_str()); exit(1); }
        uint32_t nf = 0; vkGetPhysicalDeviceQueueFamilyProperties(pd, &nf, nullptr); std::vector<VkQueueFamilyProperties> qf(nf); vkGetPhysicalDeviceQueueFamilyProperties(pd, &nf, qf.data());
        fam = nf;
        for (uint32_t i = 0; i < nf; ++i) if ((qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && qf[i].timestampValidBits && (fam == nf || !(qf[i].queueFlags & VK_QUEUE_GRAPHICS_BIT))) { fam = i; if (!(qf[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)) break; }
        if (fam == nf) { fprintf(stderr, "no compute queue\n"); exit(1); }
        VkPhysicalDeviceVulkan13Features e13 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES}; e13.subgroupSizeControl = e13.computeFullSubgroups = e13.shaderIntegerDotProduct = e13.maintenance4 = VK_TRUE;
        VkPhysicalDeviceVulkan12Features e12 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES}; e12.pNext = &e13; e12.bufferDeviceAddress = VK_TRUE;
        e12.vulkanMemoryModel = h12.vulkanMemoryModel; e12.scalarBlockLayout = h12.scalarBlockLayout; e12.shaderFloat16 = h12.shaderFloat16; e12.shaderInt8 = h12.shaderInt8;
        VkPhysicalDeviceFeatures2 e = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2}; e.pNext = &e12; e.features.shaderInt16 = h.features.shaderInt16; e.features.shaderInt64 = h.features.shaderInt64;
        const float pr = 1; VkDeviceQueueCreateInfo qc = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO}; qc.queueFamilyIndex = fam; qc.queueCount = 1; qc.pQueuePriorities = &pr;
        VkDeviceCreateInfo dc = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO}; dc.pNext = &e; dc.queueCreateInfoCount = 1; dc.pQueueCreateInfos = &qc; const char *ext = VK_AMD_SHADER_INFO_EXTENSION_NAME;
        if (ask) { uint32_t ne = 0; VK(vkEnumerateDeviceExtensionProperties(pd, nullptr, &ne, nullptr)); std::vector<VkExtensionProperties> ep(ne); VK(vkEnumerateDeviceExtensionProperties(pd, nullptr, &ne, ep.data())); ask = false; for (auto &x : ep) ask = ask || !strcmp(x.extensionName, ext); if (ask) { dc.enabledExtensionCount = 1; dc.ppEnabledExtensionNames = &ext; } }
        VK(vkCreateDevice(pd, &dc, nullptr, &dev));
#define X(f) f = (PFN_##f)vkGetDeviceProcAddr(dev, #f); if (!f) { fprintf(stderr, "vulkan: no " #f "\n"); exit(1); }
        VKD(X)
#undef X
        if (ask) info = (PFN_vkGetShaderInfoAMD)vkGetDeviceProcAddr(dev, "vkGetShaderInfoAMD");
        vkGetDeviceQueue(dev, fam, 0, &q);
        VkCommandPoolCreateInfo pc = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}; pc.queueFamilyIndex = fam; VK(vkCreateCommandPool(dev, &pc, nullptr, &pool));
    }

    // Memory on the device that the processor can write as well, which an integrated part always has and a card has when
    // its whole memory is mapped. host: cached for the processor, for what it reads back.
    Buf alloc(size_t n, bool host = false) {
        Buf r; r.n = n;
        VkBufferCreateInfo bc = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO}; bc.size = n;
        bc.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        VK(vkCreateBuffer(dev, &bc, nullptr, &r.b));
        VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev, r.b, &mr);
        const VkMemoryPropertyFlags vis = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, odd = VK_MEMORY_PROPERTY_DEVICE_COHERENT_BIT_AMD | VK_MEMORY_PROPERTY_DEVICE_UNCACHED_BIT_AMD;
        const VkMemoryPropertyFlags order[2][2] = {{vis | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, vis}, {vis | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, vis}};
        VkMemoryAllocateFlagsInfo fi = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO}; fi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
        VkMemoryAllocateInfo ma = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO}; ma.pNext = &fi; ma.allocationSize = mr.size;
        for (int k = 0; k < 2 && !r.m; ++k) for (uint32_t i = 0; i < mem.memoryTypeCount && !r.m; ++i) {
            const VkMemoryPropertyFlags f = mem.memoryTypes[i].propertyFlags;
            if (!(mr.memoryTypeBits >> i & 1) || (f & order[host][k]) != order[host][k] || (f & odd)) continue;
            ma.memoryTypeIndex = i; if (vkAllocateMemory(dev, &ma, nullptr, &r.m) != VK_SUCCESS) { r.m = VK_NULL_HANDLE; continue; }
            r.local = f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        }
        if (!r.m) { fprintf(stderr, "no room for %.0f MB\n", n / 1e6); exit(1); }
        VK(vkBindBufferMemory(dev, r.b, r.m, 0)); VK(vkMapMemory(dev, r.m, 0, VK_WHOLE_SIZE, 0, &r.p));
        VkBufferDeviceAddressInfo da = {VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO}; da.buffer = r.b; r.a = vkGetBufferDeviceAddress(dev, &da);
        return r;
    }
    void free(Buf &b) { if (b.b) vkDestroyBuffer(dev, b.b, nullptr); if (b.m) vkFreeMemory(dev, b.m, nullptr); b = Buf{}; }

    // spec: the values of specialization constants 0, 1, 2 ...; constant 0 is the workgroup's size, a multiple of 32.
    Kernel kernel(const uint32_t *code, size_t bytes, uint32_t push, const std::vector<uint32_t> &spec) {
        Kernel k; k.push = push;
        VkShaderModuleCreateInfo mc = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO}; mc.codeSize = bytes; mc.pCode = code; VkShaderModule m; VK(vkCreateShaderModule(dev, &mc, nullptr, &m));
        VkPushConstantRange pr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, push}; VkPipelineLayoutCreateInfo lc = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        lc.pushConstantRangeCount = 1; lc.pPushConstantRanges = &pr; VK(vkCreatePipelineLayout(dev, &lc, nullptr, &k.l));
        std::vector<VkSpecializationMapEntry> me; for (uint32_t i = 0; i < spec.size(); ++i) me.push_back({i, i * 4, 4});
        VkSpecializationInfo si = {(uint32_t)me.size(), me.data(), spec.size() * 4, spec.data()};
        VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rs = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO}; rs.requiredSubgroupSize = 32;
        VkComputePipelineCreateInfo cc = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO}; cc.layout = k.l; cc.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cc.stage.flags = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT; cc.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT; cc.stage.module = m; cc.stage.pName = "main"; cc.stage.pSpecializationInfo = &si;
        if (p13.minSubgroupSize != p13.maxSubgroupSize) cc.stage.pNext = &rs;
        VK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cc, nullptr, &k.p)); vkDestroyShaderModule(dev, m, nullptr); return k;
    }
    // Registers, shared and scratch memory of a kernel as compiled; the machine code too, if a file is given.
    void describe(const std::string &name, const Kernel &k, const char *dir) {
        VkShaderStatisticsInfoAMD s; size_t n = sizeof s; if (!info || info(dev, k.p, VK_SHADER_STAGE_COMPUTE_BIT, VK_SHADER_INFO_TYPE_STATISTICS_AMD, &n, &s) != VK_SUCCESS) { printf("%-60s no information\n", name.c_str()); return; }
        printf("%-60s vector registers %3u of %3u, scalar %3u, shared %6u bytes, scratch %zu\n", name.c_str(), s.resourceUsage.numUsedVgprs, s.numAvailableVgprs, s.resourceUsage.numUsedSgprs, s.resourceUsage.ldsSizePerLocalWorkGroup, s.resourceUsage.scratchMemUsageInBytes);
        if (!dir || info(dev, k.p, VK_SHADER_STAGE_COMPUTE_BIT, VK_SHADER_INFO_TYPE_DISASSEMBLY_AMD, &n, nullptr) != VK_SUCCESS) return;
        std::vector<char> t(n); if (info(dev, k.p, VK_SHADER_STAGE_COMPUTE_BIT, VK_SHADER_INFO_TYPE_DISASSEMBLY_AMD, &n, t.data()) != VK_SUCCESS) return;
        std::string f = name; for (char &c : f) if (c == ' ') c = '-'; FILE *o = fopen((std::string(dir) + "/" + f + ".txt").c_str(), "wb"); if (o) { fwrite(t.data(), 1, n, o); fclose(o); }
    }
    void free(Kernel &k) { vkDestroyPipeline(dev, k.p, nullptr); vkDestroyPipelineLayout(dev, k.l, nullptr); k = Kernel{}; }
    void close() { vkDeviceWaitIdle(dev); vkDestroyCommandPool(dev, pool, nullptr); vkDestroyDevice(dev, nullptr); vkDestroyInstance(inst, nullptr); }
};

// A command buffer that is recorded once and submitted as often as wanted: what a captured graph is in the CUDA engine.
struct Rec {
    Gpu &g; VkCommandBuffer c = VK_NULL_HANDLE; VkFence f = VK_NULL_HANDLE; VkQueryPool qp = VK_NULL_HANDLE; uint32_t nq = 0, cap;
    explicit Rec(Gpu &gpu, uint32_t stamps = 64) : g(gpu), cap(stamps) {
        VkCommandBufferAllocateInfo a = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO}; a.commandPool = g.pool; a.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; a.commandBufferCount = 1; VK(vkAllocateCommandBuffers(g.dev, &a, &c));
        VkFenceCreateInfo fc = {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}; VK(vkCreateFence(g.dev, &fc, nullptr, &f));
        VkQueryPoolCreateInfo qc = {VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO}; qc.queryType = VK_QUERY_TYPE_TIMESTAMP; qc.queryCount = cap; VK(vkCreateQueryPool(g.dev, &qc, nullptr, &qp));
        VkCommandBufferBeginInfo b = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; VK(vkBeginCommandBuffer(c, &b)); vkCmdResetQueryPool(c, qp, 0, cap);
    }
    Rec(const Rec &) = delete;
    ~Rec() { vkDestroyQueryPool(g.dev, qp, nullptr); vkDestroyFence(g.dev, f, nullptr); vkFreeCommandBuffers(g.dev, g.pool, 1, &c); }
    template <class P> void run(const Kernel &k, const P &push, uint32_t x, uint32_t y = 1, uint32_t z = 1) {
        if (sizeof(P) != k.push) { fprintf(stderr, "push constants: %zu bytes, the kernel takes %u\n", sizeof(P), k.push); exit(1); }
        vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, k.p); vkCmdPushConstants(c, k.l, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(P), &push); vkCmdDispatch(c, x, y, z);
    }
    template <class P> void run_at(const Kernel &k, const P &push, VkBuffer b, size_t off) {      // as many workgroups as the buffer says
        if (sizeof(P) != k.push) { fprintf(stderr, "push constants: %zu bytes, the kernel takes %u\n", sizeof(P), k.push); exit(1); }
        vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, k.p); vkCmdPushConstants(c, k.l, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(P), &push); vkCmdDispatchIndirect(c, b, off);
    }
    // What came before is finished and its writes are seen by what follows. args: also by the part that reads how many
    // workgroups an indirect dispatch has, if a shader wrote that.
    void wait(bool args = false) {
        VkMemoryBarrier b = {VK_STRUCTURE_TYPE_MEMORY_BARRIER}; b.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT; b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | (args ? VK_ACCESS_INDIRECT_COMMAND_READ_BIT : 0);
        vkCmdPipelineBarrier(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | (args ? VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT : 0), 0, 1, &b, 0, nullptr, 0, nullptr);
    }
    // Copies that see what shaders wrote before and that shaders see after.
    void copies(const std::vector<std::pair<std::pair<VkBuffer, size_t>, std::pair<VkBuffer, size_t>>> &v, const std::vector<size_t> &n) {
        VkMemoryBarrier b = {VK_STRUCTURE_TYPE_MEMORY_BARRIER}; b.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT; b.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        const VkPipelineStageFlags cs = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, tr = VK_PIPELINE_STAGE_TRANSFER_BIT; vkCmdPipelineBarrier(c, cs | tr, tr, 0, 1, &b, 0, nullptr, 0, nullptr);
        for (size_t i = 0; i < v.size(); ++i) { const VkBufferCopy r = {v[i].first.second, v[i].second.second, n[i]}; vkCmdCopyBuffer(c, v[i].first.first, v[i].second.first, 1, &r); }
        b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT; b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT; vkCmdPipelineBarrier(c, tr, cs, 0, 1, &b, 0, nullptr, 0, nullptr);
    }
    uint32_t stamp() { if (nq == cap) { fprintf(stderr, "too many time stamps\n"); exit(1); } vkCmdWriteTimestamp(c, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, nq); return nq++; }
    void end() {
        VkMemoryBarrier b = {VK_STRUCTURE_TYPE_MEMORY_BARRIER}; b.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT; b.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &b, 0, nullptr, 0, nullptr); VK(vkEndCommandBuffer(c));
    }
    void go() {
        VkSubmitInfo s = {VK_STRUCTURE_TYPE_SUBMIT_INFO}; s.commandBufferCount = 1; s.pCommandBuffers = &c; VK(vkResetFences(g.dev, 1, &f)); VK(vkQueueSubmit(g.q, 1, &s, f));
        const VkResult r = vkWaitForFences(g.dev, 1, &f, VK_TRUE, 20000000000ull); if (r != VK_SUCCESS) vk_fail("the wait for a step", (int)r, __LINE__);
    }
    double us(uint32_t a, uint32_t b) {                      // time between two stamps of the last go()
        uint64_t t[2]; VK(vkGetQueryPoolResults(g.dev, qp, a, 1, 8, &t[0], 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT)); VK(vkGetQueryPoolResults(g.dev, qp, b, 1, 8, &t[1], 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
        return (double)(t[1] - t[0]) * g.ns_tick * 1e-3;
    }
};
