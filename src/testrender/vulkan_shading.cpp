// Copyright Contributors to the Open Shading Language project.
// SPDX-License-Identifier: BSD-3-Clause
// https://github.com/AcademySoftwareFoundation/OpenShadingLanguage

#include "vulkan_shading.h"

#include "vulkan_types.h"

// Built without a Vulkan SDK?  Then this is a stub that reports failure, and
// testrender simply keeps shading on the CPU.
#ifndef OSL_USE_VULKAN_HOST
#    define OSL_USE_VULKAN_HOST 0
#endif

#if !OSL_USE_VULKAN_HOST

VulkanShading::VulkanShading()
{
}
VulkanShading::~VulkanShading()
{
}
bool
VulkanShading::ready() const
{
    return false;
}
const std::string&
VulkanShading::device_name() const
{
    static std::string none("no Vulkan SDK");
    return none;
}
bool
VulkanShading::init(std::string& err)
{
    err = "testrender was built without a Vulkan SDK";
    return false;
}
int
VulkanShading::add_shader(const uint32_t*, size_t, const char*,
                          std::string& err)
{
    err = "testrender was built without a Vulkan SDK";
    return -1;
}
bool
VulkanShading::add_shaders(const uint32_t*, size_t,
                           const std::vector<const char*>&, std::vector<int>&,
                           int, std::string& err)
{
    err = "testrender was built without a Vulkan SDK";
    return false;
}
bool
VulkanShading::shade(int, void*, size_t, std::string& err)
{
    err = "testrender was built without a Vulkan SDK";
    return false;
}
bool
VulkanShading::timestamps_enabled() const
{
    return false;
}
bool
VulkanShading::record_timestamp(const char*, std::string&)
{
    return true;
}
void
VulkanShading::report_timestamps(const char*)
{
}

#else

#    include <atomic>
#    include <algorithm>
#    include <chrono>
#    include <cstdio>
#    include <cstdlib>
#    include <cstring>
#    include <filesystem>
#    include <mutex>
#    include <string>
#    include <thread>
#    include <vector>

#    ifdef _WIN32
#        include <process.h>
#    else
#        include <unistd.h>
#    endif

#    include <vulkan/vulkan.h>

namespace {

#    define VK_TRY(call, err)                           \
        do {                                            \
            VkResult _vkr = (call);                     \
            if (_vkr != VK_SUCCESS) {                   \
                err = std::string(#call) + " returned " \
                      + std::to_string((int)_vkr);      \
                return false;                           \
            }                                           \
        } while (0)

int
current_pid()
{
#    ifdef _WIN32
    return _getpid();
#    else
    return (int)getpid();
#    endif
}

/// Where the driver's compiled pipelines are kept between runs.
///
/// Empty means "do not use a file cache".  `OSL_VULKAN_PIPELINE_CACHE`
/// overrides the location; the strings "0", "off" and "none" turn it off,
/// which is what a benchmark wants when it measures cold compilation.
std::string
pipeline_cache_path()
{
    const char* env = getenv("OSL_VULKAN_PIPELINE_CACHE");
    if (env) {
        std::string v(env);
        if (v == "0" || v == "off" || v == "none")
            return std::string();
        if (!v.empty())
            return v;
    }
#    if defined(_WIN32)
    const char* base = getenv("LOCALAPPDATA");
    if (!base || !*base)
        base = getenv("TEMP");
    if (!base || !*base)
        return std::string();
    return std::string(base) + "\\OSL\\vulkan_pipeline_cache.bin";
#    else
    const char* xdg = getenv("XDG_CACHE_HOME");
    if (xdg && *xdg)
        return std::string(xdg) + "/osl/vulkan_pipeline_cache.bin";
    const char* home = getenv("HOME");
    if (!home || !*home)
        return std::string();
    return std::string(home) + "/.cache/osl/vulkan_pipeline_cache.bin";
#    endif
}

}  // namespace


// Texture region layout.  These numbers are an ABI contract with
// osl_texture() in liboslexec/vulkan_shadeops.cpp: the kernel reaches the
// table and the texels by pointer arithmetic from the ShadeBlock pointer,
// which sits at offset 0 of this buffer.  Change one side and the other breaks.
//
// They come from vulkan_types.h rather than being written twice: the table
// lives *after* FrameParams, 4 KB aligned, because FrameParams holds the
// MaterialX energy tables and is ~100 KB.  The old fixed 64 KB slot put the
// table inside the uploaded parameters, so every per-sample upload of them
// erased the table and the first texels -- which is why the textured surfaces
// rendered black.
//
//   table: kMaxTextures entries of VkTextureSlot (40 bytes each)
//   data:  texels, `channels` floats each, addressed by slot.offset
static const size_t kTextureTableOffset = osl_vk_abi::kTexTableOffset;
static const size_t kMaxTextures        = osl_vk_abi::kMaxTexturesABI;
static const size_t kTextureDataOffset  = osl_vk_abi::kTexDataOffset;

struct VulkanShading::Impl {
    VkInstance instance    = VK_NULL_HANDLE;
    VkPhysicalDevice phys  = VK_NULL_HANDLE;
    VkDevice device        = VK_NULL_HANDLE;
    VkQueue queue          = VK_NULL_HANDLE;
    uint32_t queue_family  = (uint32_t)-1;
    VkCommandPool cmdpool  = VK_NULL_HANDLE;
    VkCommandBuffer cmdbuf = VK_NULL_HANDLE;
    VkFence fence          = VK_NULL_HANDLE;

    VkBuffer buffer         = VK_NULL_HANDLE;
    VkDeviceMemory mem      = VK_NULL_HANDLE;
    void* mapped            = nullptr;
    size_t buffer_bytes     = 0;
    size_t texture_capacity = 0;  // bytes available after kTextureDataOffset
    size_t texture_used     = 0;  // bytes actually occupied by the texels

    VkDescriptorSetLayout dslayout = VK_NULL_HANDLE;
    VkDescriptorPool dspool        = VK_NULL_HANDLE;
    VkDescriptorSet dset           = VK_NULL_HANDLE;

    struct Pipeline {
        VkShaderModule module   = VK_NULL_HANDLE;
        VkPipelineLayout layout = VK_NULL_HANDLE;
        VkPipeline pipe         = VK_NULL_HANDLE;
    };
    std::vector<Pipeline> pipelines;
    /// Shared by every pipeline built from `add_shaders()`.  Created without
    /// VK_PIPELINE_CACHE_CREATE_EXTERNALLY_SYNCHRONIZED_BIT, so the
    /// implementation serialises the cache itself and several threads can
    /// compile into it at once.
    VkPipelineCache cache = VK_NULL_HANDLE;
    /// File the driver's cache is read from and written back to.  Empty when
    /// the file cache is turned off.
    std::string cache_file;
    /// Bytes handed to the driver at init, for the banner.
    size_t cache_loaded = 0;
    std::mutex pipeline_mutex;  ///< guards `pipelines` growth

    /// One shader module, one layout, one compute pipeline, built into the
    /// shared cache.  Safe to call from several threads at once as long as
    /// each one fills a different `Pipeline` slot: everything it touches
    /// belongs to the caller or to the internally synchronised cache.
    bool build_pipeline(Pipeline& p, const uint32_t* spirv, size_t word_count,
                        const char* entry, std::string& err)
    {
        if (!make_stage(p, spirv, word_count, entry, err))
            return false;
        return make_pipe(p, entry, err);
    }

    /// The pipeline itself: the driver's compiler is what makes this the
    /// expensive half, so `add_shaders()` runs it on several threads.
    bool make_pipe(Pipeline& p, const char* entry, std::string& err)
    {
        VkComputePipelineCreateInfo cpci {};
        cpci.sType  = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpci.stage  = stage_info(p, entry);
        cpci.layout = p.layout;
        if (getenv("OSL_VULKAN_PIPE_TRACE")) {
            fprintf(stderr, "[pipe] %s ...\n", entry);
            fflush(stderr);
        }
        if (vkCreateComputePipelines(device, cache, 1, &cpci, nullptr, &p.pipe)
            != VK_SUCCESS) {
            err = "vkCreateComputePipelines failed";
            return false;
        }
        if (getenv("OSL_VULKAN_PIPE_TRACE")) {
            fprintf(stderr, "[pipe] %s ok\n", entry);
            fflush(stderr);
        }
        return true;
    }

    /// The module + pipeline layout half of a pipeline: cheap, and serial-safe
    /// (Vulkan only requires external synchronisation of the device, which is
    /// not needed for these).
    bool make_stage(Pipeline& p, const uint32_t* spirv, size_t word_count,
                    const char* entry, std::string& err)
    {
        VkShaderModuleCreateInfo smci {};
        smci.sType    = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        smci.codeSize = word_count * sizeof(uint32_t);
        smci.pCode    = spirv;
        if (vkCreateShaderModule(device, &smci, nullptr, &p.module)
            != VK_SUCCESS) {
            err = "vkCreateShaderModule failed";
            return false;
        }

        VkPipelineLayoutCreateInfo plci {};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        // The module declares a storage-buffer variable, so the layout must
        // carry the matching set layout.  Leaving it empty is a validation
        // error (VUID-VkComputePipelineCreateInfo-layout-07988) and, on the
        // Intel driver, a process-level access violation at the first
        // dispatch.
        plci.setLayoutCount = 1;
        plci.pSetLayouts    = &dslayout;
        // The physical-addressing build addresses the whole arena through one
        // device address, delivered as an 8-byte push constant.
        VkPushConstantRange pcr {};
        pcr.stageFlags              = VK_SHADER_STAGE_COMPUTE_BIT;
        pcr.offset                  = 0;
        pcr.size                    = sizeof(uint64_t);
        plci.pushConstantRangeCount = 1;
        plci.pPushConstantRanges    = &pcr;
        if (vkCreatePipelineLayout(device, &plci, nullptr, &p.layout)
            != VK_SUCCESS) {
            err = "vkCreatePipelineLayout failed";
            return false;
        }
        return true;
    }

    VkPipelineShaderStageCreateInfo stage_info(const Pipeline& p,
                                               const char* entry) const
    {
        VkPipelineShaderStageCreateInfo stage {};
        stage.sType  = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stage.stage  = VK_SHADER_STAGE_COMPUTE_BIT;
        stage.module = p.module;
        stage.pName  = (entry && *entry) ? entry : "osl_kernel";
        return stage;
    }


    // Device address of the arena buffer, handed to the shader through push
    // constants: under physical addressing the kernel turns it into a
    // PhysicalStorageBuffer pointer once, in its prologue.
    uint64_t arena_addr = 0;

    std::mutex submit_mutex;
    std::string device_name;
    bool inited = false;
    // True between begin_batch() and end_batch(): the command buffer is being
    // recorded, so a one-shot dispatch() (or a host memcpy that the device is
    // expected to see in order) would corrupt it.
    bool batching         = false;
    unsigned long submits = 0;

    // ---- GPU timestamps -----------------------------------------------------
    //
    // One query pool, reset at the top of every batch and read back right after
    // the fence, so the marks of a batch always describe that batch.  The delta
    // between two consecutive marks is charged to the tag of the *later* one:
    // record_timestamp() is called after the pass it measures, so "intersect"
    // closes the region that began at the previous mark.
    VkQueryPool qpool    = VK_NULL_HANDLE;
    static const int kMaxTimestamps = 4096;
    int ts_count                    = 0;
    std::vector<std::string> ts_tags;
    std::vector<std::pair<std::string, double>> ts_totals;
    double ts_period_ns = 0.0;
    uint32_t ts_bits    = 0;
    bool ts_on          = false;

    void ts_add(const std::string& tag, double ns)
    {
        for (auto& t : ts_totals)
            if (t.first == tag) {
                t.second += ns;
                return;
            }
        ts_totals.emplace_back(tag, ns);
    }

    ~Impl() { destroy(); }

    /// Read the cache file, if any, into `blob`.  A missing or unreadable file
    /// is not an error: the first run of a scene has nothing to load, and a
    /// truncated file is caught by the driver at vkCreatePipelineCache.
    void load_cache(std::vector<unsigned char>& blob) const
    {
        blob.clear();
        if (cache_file.empty())
            return;
        namespace fs = std::filesystem;
        std::error_code ec;
        auto size = fs::file_size(cache_file, ec);
        if (ec || size == 0)
            return;
        FILE* fp = fopen(cache_file.c_str(), "rb");
        if (!fp)
            return;
        blob.resize((size_t)size);
        size_t got = fread(blob.data(), 1, blob.size(), fp);
        fclose(fp);
        blob.resize(got);
    }

    /// Ask the driver for its pipeline cache and put it on disk.
    ///
    /// The cache is what makes the second run of a scene cheap: every entry is
    /// a compiled kernel, so a hit skips the SPIR-V -> ISA work that otherwise
    /// dominates setup.  Written to a temporary name and renamed over the real
    /// one, because two testrender processes (the testsuite runs scenes in
    /// parallel) would otherwise interleave their writes.
    void save_cache()
    {
        if (cache == VK_NULL_HANDLE || cache_file.empty())
            return;
        size_t bytes = 0;
        if (vkGetPipelineCacheData(device, cache, &bytes, nullptr) != VK_SUCCESS
            || bytes == 0)
            return;
        std::vector<unsigned char> blob(bytes);
        if (vkGetPipelineCacheData(device, cache, &bytes, blob.data())
            != VK_SUCCESS)
            return;
        blob.resize(bytes);

        namespace fs = std::filesystem;
        std::error_code ec;
        fs::path target(cache_file);
        if (target.has_parent_path())
            fs::create_directories(target.parent_path(), ec);
        fs::path tmp = target;
        tmp += "." + std::to_string(current_pid()) + ".tmp";
        FILE* fp = fopen(tmp.string().c_str(), "wb");
        if (!fp)
            return;
        size_t put = fwrite(blob.data(), 1, blob.size(), fp);
        fclose(fp);
        if (put != blob.size()) {
            fs::remove(tmp, ec);
            return;
        }
        fs::remove(target, ec);  // rename() will not replace on Windows
        fs::rename(tmp, target, ec);
        if (ec) {
            fs::remove(tmp, ec);
            return;
        }
        fprintf(stderr, "[vulkan] pipeline cache: wrote %llu bytes to %s\n",
                (unsigned long long)bytes, cache_file.c_str());
    }

    void destroy()
    {
        if (device == VK_NULL_HANDLE)
            return;
        vkDeviceWaitIdle(device);
        for (auto& p : pipelines) {
            if (p.pipe != VK_NULL_HANDLE)
                vkDestroyPipeline(device, p.pipe, nullptr);
            if (p.layout != VK_NULL_HANDLE)
                vkDestroyPipelineLayout(device, p.layout, nullptr);
            if (p.module != VK_NULL_HANDLE)
                vkDestroyShaderModule(device, p.module, nullptr);
        }
        pipelines.clear();
        if (qpool != VK_NULL_HANDLE)
            vkDestroyQueryPool(device, qpool, nullptr);
        save_cache();
        if (cache != VK_NULL_HANDLE)
            vkDestroyPipelineCache(device, cache, nullptr);
        if (dspool != VK_NULL_HANDLE)
            vkDestroyDescriptorPool(device, dspool, nullptr);
        if (dslayout != VK_NULL_HANDLE)
            vkDestroyDescriptorSetLayout(device, dslayout, nullptr);
        if (buffer != VK_NULL_HANDLE)
            vkDestroyBuffer(device, buffer, nullptr);
        if (mem != VK_NULL_HANDLE)
            vkFreeMemory(device, mem, nullptr);
        if (fence != VK_NULL_HANDLE)
            vkDestroyFence(device, fence, nullptr);
        if (cmdpool != VK_NULL_HANDLE)
            vkDestroyCommandPool(device, cmdpool, nullptr);
        vkDestroyDevice(device, nullptr);
        device = VK_NULL_HANDLE;
    }
};


VulkanShading::VulkanShading() : m_impl(new Impl)
{
}


VulkanShading::~VulkanShading()
{
}


bool
VulkanShading::ready() const
{
    return m_impl && m_impl->inited;
}


const std::string&
VulkanShading::device_name() const
{
    return m_impl->device_name;
}


bool
VulkanShading::init(std::string& err)
{
    Impl& I = *m_impl;

    VkApplicationInfo app {};
    app.sType            = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "testrender";
    app.apiVersion       = VK_API_VERSION_1_2;

    VkInstanceCreateInfo ici {};
    ici.sType            = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    VK_TRY(vkCreateInstance(&ici, nullptr, &I.instance), err);

    uint32_t ndev = 0;
    VK_TRY(vkEnumeratePhysicalDevices(I.instance, &ndev, nullptr), err);
    if (ndev == 0) {
        err = "no Vulkan physical device";
        return false;
    }
    std::vector<VkPhysicalDevice> devs(ndev);
    VK_TRY(vkEnumeratePhysicalDevices(I.instance, &ndev, devs.data()), err);

    // A compute queue is the only requirement: this backend never touches a
    // swapchain or a graphics stage.
    for (auto d : devs) {
        uint32_t nfam = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(d, &nfam, nullptr);
        std::vector<VkQueueFamilyProperties> fams(nfam);
        vkGetPhysicalDeviceQueueFamilyProperties(d, &nfam, fams.data());
        for (uint32_t f = 0; f < nfam; ++f) {
            if (fams[f].queueCount > 0
                && (fams[f].queueFlags & VK_QUEUE_COMPUTE_BIT)) {
                I.phys         = d;
                I.queue_family = f;
                // 0 means this family cannot write timestamps at all; the
                // timing path then stays off instead of failing.
                I.ts_bits = fams[f].timestampValidBits;
                break;
            }
        }
        if (I.phys != VK_NULL_HANDLE)
            break;
    }
    if (I.phys == VK_NULL_HANDLE) {
        err = "no Vulkan device with a compute queue";
        return false;
    }

    VkPhysicalDeviceProperties props {};
    vkGetPhysicalDeviceProperties(I.phys, &props);
    I.device_name = props.deviceName;

    if (getenv("OSL_VULKAN_SHADE_TRACE"))
        fprintf(stderr, "[vulkan] api=%u.%u\n", props.apiVersion >> 22,
                (props.apiVersion >> 12) & 0x3ffu);

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci {};
    qci.sType            = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = I.queue_family;
    qci.queueCount       = 1;
    qci.pQueuePriorities = &prio;

    // The generated modules declare Int8/Int16/Int64 capabilities: OSL reads
    // and writes bytes and halves through the ShadeBlock (a `char` parameter
    // access is an i8 load/store in the IR, and clspv preserves that).  A
    // Vulkan device only accepts those if the matching features and storage
    // extensions are enabled at device creation -- without them the driver
    // rejects the module at pipeline bind time, which shows up as an access
    // violation a few dispatches in.  Enable whatever this device advertises.
    VkPhysicalDeviceFeatures avail {};
    vkGetPhysicalDeviceFeatures(I.phys, &avail);
    VkPhysicalDeviceFeatures want {};
    want.shaderInt64 = avail.shaderInt64;
    want.shaderInt16 = avail.shaderInt16;

    // A device that reports Vulkan 1.2 can be asked for the same facilities
    // through the core structures, which is what the modules built by the LLVM
    // SPIR-V backend declare:
    //   * Int8 -- OSL reads and writes bytes through the ShadeBlock and does
    //     arithmetic on them, so `shaderInt8` is needed (the 8-bit *storage*
    //     extension alone only allows load/store);
    //   * StorageBuffer8BitAccess / 16BitAccess;
    //   * VariablePointersStorageBuffer -- pointers into the arena are stored
    //     inside the arena (sg.Ci, the closure pool cursor), and Vulkan only
    //     allows that with this capability.
    // The KHR extension structs below say the same thing for a Vulkan 1.1
    // device; enabling both at once would duplicate the same feature.
    const bool core12 = props.apiVersion >= VK_API_VERSION_1_2;
    VkPhysicalDeviceVulkan11Features f11 {};
    VkPhysicalDeviceVulkan12Features f12 {};
    VkPhysicalDeviceFeatures2 f2 {};
    if (core12) {
        f11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
        f12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        f11.pNext = &f12;
        f2.sType  = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.pNext  = &f11;
        // Asking for exactly what the device reports: the query fills these
        // with the supported values, and enabling a feature that is advertised
        // but not supported is not possible anyway.
        vkGetPhysicalDeviceFeatures2(I.phys, &f2);
        f2.features = want;
        // The modules declare PhysicalStorageBufferAddresses (OSL's closure
        // pool keeps offsets, so the device code converts arena pointers to
        // integers), whose Vulkan name is buffer device address.  Without the
        // feature the module is invalid and the pipeline fails to build, so ask
        // for it explicitly instead of relying on what the query happened to
        // report.
        const bool bda          = f12.bufferDeviceAddress == VK_TRUE;
        f12.bufferDeviceAddress = VK_TRUE;
        if (getenv("OSL_VULKAN_SHADE_TRACE"))
            fprintf(stderr,
                    "[vulkan] core1.2: variablePointersStorageBuffer=%d "
                    "shaderInt8=%d storage8=%d storage16=%d "
                    "bufferDeviceAddress=%d\n",
                    (int)f11.variablePointersStorageBuffer, (int)f12.shaderInt8,
                    (int)f12.storageBuffer8BitAccess,
                    (int)f11.storageBuffer16BitAccess, (int)bda);
    }

    uint32_t next = 0;
    vkEnumerateDeviceExtensionProperties(I.phys, nullptr, &next, nullptr);
    std::vector<VkExtensionProperties> exts(next);
    vkEnumerateDeviceExtensionProperties(I.phys, nullptr, &next, exts.data());
    bool has_8bit  = false;
    bool has_16bit = false;
    for (auto& e : exts) {
        if (!strcmp(e.extensionName, VK_KHR_8BIT_STORAGE_EXTENSION_NAME))
            has_8bit = true;
        if (!strcmp(e.extensionName, VK_KHR_16BIT_STORAGE_EXTENSION_NAME))
            has_16bit = true;
    }
    // On a Vulkan 1.2 device those two are core; enabling the extensions as
    // well would declare the same feature twice.
    if (core12)
        has_8bit = has_16bit = false;

    std::vector<const char*> enabled_exts;
    if (has_8bit)
        enabled_exts.push_back(VK_KHR_8BIT_STORAGE_EXTENSION_NAME);
    if (has_16bit)
        enabled_exts.push_back(VK_KHR_16BIT_STORAGE_EXTENSION_NAME);

    VkPhysicalDevice8BitStorageFeatures s8 {};
    s8.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES;
    VkPhysicalDevice16BitStorageFeatures s16 {};
    s16.sType       = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
    void* dev_pnext = nullptr;
    if (has_16bit) {
        // Declaring VK_KHR_16bit_storage is not enough: its storage features
        // default to false, and the generated modules do use 16-bit storage
        // (the Int16 capability comes straight from OSL's half-sized fields).
        s16.storageBuffer16BitAccess           = VK_TRUE;
        s16.uniformAndStorageBuffer16BitAccess = VK_TRUE;
        s16.storagePushConstant16              = VK_TRUE;
        s16.storageInputOutput16               = VK_FALSE;
        s16.pNext                              = dev_pnext;
        dev_pnext                              = &s16;
    }
    if (has_8bit) {
        s8.storageBuffer8BitAccess           = VK_TRUE;
        s8.uniformAndStorageBuffer8BitAccess = VK_TRUE;
        s8.pNext                             = dev_pnext;
        dev_pnext                            = &s8;
    }

    VkDeviceCreateInfo dci {};
    dci.sType                = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos    = &qci;
    dci.pNext            = core12 ? (const void*)&f2 : (const void*)dev_pnext;
    dci.pEnabledFeatures = core12 ? nullptr : &want;
    dci.enabledExtensionCount   = (uint32_t)enabled_exts.size();
    dci.ppEnabledExtensionNames = enabled_exts.empty() ? nullptr
                                                       : enabled_exts.data();
    VK_TRY(vkCreateDevice(I.phys, &dci, nullptr, &I.device), err);
    vkGetDeviceQueue(I.device, I.queue_family, 0, &I.queue);

    if (getenv("OSL_VULKAN_SHADE_TRACE"))
        fprintf(stderr,
                "[vulkan] 8bit_storage=%d 16bit_storage=%d shaderInt64=%d "
                "shaderInt16=%d\n",
                (int)has_8bit, (int)has_16bit, (int)want.shaderInt64,
                (int)want.shaderInt16);

    // Descriptor: binding 0 is the one storage buffer holding the ShadeBlock.
    VkDescriptorSetLayoutBinding b {};
    b.binding         = 0;
    b.descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    b.descriptorCount = 1;
    b.stageFlags      = VK_SHADER_STAGE_COMPUTE_BIT;
    VkDescriptorSetLayoutCreateInfo dlci {};
    dlci.sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dlci.bindingCount = 1;
    dlci.pBindings    = &b;
    VK_TRY(vkCreateDescriptorSetLayout(I.device, &dlci, nullptr, &I.dslayout),
           err);

    VkDescriptorPoolSize psz {};
    psz.type            = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    psz.descriptorCount = 1;
    VkDescriptorPoolCreateInfo dpci {};
    dpci.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets       = 1;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes    = &psz;
    VK_TRY(vkCreateDescriptorPool(I.device, &dpci, nullptr, &I.dspool), err);

    VkDescriptorSetAllocateInfo dsai {};
    dsai.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool     = I.dspool;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts        = &I.dslayout;
    VK_TRY(vkAllocateDescriptorSets(I.device, &dsai, &I.dset), err);

    // One storage buffer, host visible + coherent: the ShadeBlock is written
    // and read back by the CPU around every dispatch, so a staging copy would
    // only add work.  Layout, from the start of the buffer:
    //
    //   [0, kBlockCapacity)                ShadeBlock (one per dispatch)
    //   [kTextureTableOffset, +16*32)      texture table, see VkTextureSlot
    //   [kTextureDataOffset, ...)          decoded RGBA32F pixels
    //
    // Keeping the texture in the same buffer means no second kernel argument
    // and no second descriptor binding: the kernel already gets a pointer to
    // the buffer, so texels are reachable as sg + kTextureDataOffset.
    // The whole-frame kernel keeps one 576-byte ShadeBlock per pixel sample,
    // so 320x240 at aa16 needs ~44 MB for the arena alone, on top of textures
    // and geometry: 64 MiB genuinely does not fit (measured 70.8 MB).  Raise
    // this only as far as the device's host-visible heap allows -- 72 MiB
    // already fails on Intel UHD ("no host-visible coherent memory type"), so
    // the real fix for full resolution is staging into DEVICE_LOCAL memory.
    I.buffer_bytes = 64 * 1024 * 1024;
    if (const char* mb = getenv("OSL_VULKAN_BUFFER_MB"))
        I.buffer_bytes = (size_t)atoi(mb) * 1024 * 1024;
    I.texture_capacity = I.buffer_bytes - kTextureDataOffset;
    VkBufferCreateInfo bci {};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size  = I.buffer_bytes;
    // INDIRECT: the material buckets are sized on the device (pass 3a writes
    // the group counts), so their dispatches go through vkCmdDispatchIndirect
    // with an argument block inside this same buffer.
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
                | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT
                // The shader turns arena pointers into integers (OSL's
                // closure pool stores offsets), which is `OpConvertPtrToU`
                // under the physical-storage-buffer addressing model: the
                // addresses it produces are device addresses, so the buffer
                // they point into has to be device-addressable.
                | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VK_TRY(vkCreateBuffer(I.device, &bci, nullptr, &I.buffer), err);

    VkMemoryRequirements req {};
    vkGetBufferMemoryRequirements(I.device, I.buffer, &req);
    VkPhysicalDeviceMemoryProperties mp {};
    vkGetPhysicalDeviceMemoryProperties(I.phys, &mp);
    uint32_t mt = (uint32_t)-1;
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        const auto flags = mp.memoryTypes[i].propertyFlags;
        if ((req.memoryTypeBits & (1u << i))
            && (flags
                & (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                   | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT))
                   == (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                       | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) {
            mt = i;
            break;
        }
    }
    if (mt == (uint32_t)-1) {
        // Say which heaps and types exist, so "does not fit" is actionable
        // instead of a bare message: the answer is usually that the only
        // mappable heap is smaller than the requested allocation.
        fprintf(
            stderr,
            "[vulkan] memory heaps (%u) / types (%u), request %llu bytes, typeBits 0x%x\n",
            mp.memoryHeapCount, mp.memoryTypeCount,
            (unsigned long long)req.size, (unsigned)req.memoryTypeBits);
        for (uint32_t h = 0; h < mp.memoryHeapCount; ++h)
            fprintf(stderr, "[vulkan]   heap %u: %llu MiB, flags 0x%x\n", h,
                    (unsigned long long)(mp.memoryHeaps[h].size >> 20),
                    (unsigned)mp.memoryHeaps[h].flags);
        for (uint32_t t = 0; t < mp.memoryTypeCount; ++t)
            fprintf(stderr, "[vulkan]   type %u: heap %u, flags 0x%x%s\n", t,
                    (unsigned)mp.memoryTypes[t].heapIndex,
                    (unsigned)mp.memoryTypes[t].propertyFlags,
                    (1u << t) & req.memoryTypeBits ? ""
                                                   : "  (not for this buffer)");
        err = "no host-visible coherent memory type for the storage buffer";
        return false;
    }
    {
        const auto f = mp.memoryTypes[mt].propertyFlags;
        fprintf(
            stderr,
            "[vulkan] storage buffer: %llu MiB in memory type %u (heap %u, "
            "flags%s%s%s), heap size %llu MiB\n",
            (unsigned long long)(req.size >> 20), mt,
            (unsigned)mp.memoryTypes[mt].heapIndex,
            (f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) ? " DEVICE_LOCAL" : "",
            (f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) ? " HOST_VISIBLE" : "",
            (f & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) ? " HOST_COHERENT" : "",
            (unsigned long long)(mp.memoryHeaps[mp.memoryTypes[mt].heapIndex].size
                                 >> 20));
    }
    // The buffer is created with SHADER_DEVICE_ADDRESS_BIT, and the spec
    // requires the matching allocation flag: without it vkBindBufferMemory is a
    // validation error and the device address handed out below is not
    // guaranteed to be usable.
    VkMemoryAllocateFlagsInfo mafi {};
    mafi.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
    mafi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    VkMemoryAllocateInfo mai {};
    mai.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.pNext           = &mafi;
    mai.allocationSize  = req.size;
    mai.memoryTypeIndex = mt;
    VK_TRY(vkAllocateMemory(I.device, &mai, nullptr, &I.mem), err);
    VK_TRY(vkBindBufferMemory(I.device, I.buffer, I.mem, 0), err);
    {
        VkBufferDeviceAddressInfo bdai {};
        bdai.sType   = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
        bdai.buffer  = I.buffer;
        I.arena_addr = vkGetBufferDeviceAddress(I.device, &bdai);
        if (getenv("OSL_VULKAN_LLVM_SPIRV_TRACE"))
            fprintf(stderr, "[vulkan] arena address = 0x%llx\n",
                    (unsigned long long)I.arena_addr);
    }
    VK_TRY(vkMapMemory(I.device, I.mem, 0, VK_WHOLE_SIZE, 0, &I.mapped), err);

    // Start from a defined image.  The allocation is host-visible coherent
    // memory, and on a unified-memory part those pages are whatever the previous
    // owner of the range left behind.  Every pass is supposed to write the range
    // it later reads, but a pass that reads one byte the frame has not written
    // yet would otherwise pick up leftovers whose value changes from run to run
    // -- which reads exactly like a pipeline that is not reproducible.  Zeroing
    // turns that class of bug into a fixed value instead of a random one.
    if (I.mapped)
        memset(I.mapped, 0, (size_t)I.buffer_bytes);

    VkDescriptorBufferInfo dbi {};
    dbi.buffer = I.buffer;
    dbi.offset = 0;
    dbi.range  = VK_WHOLE_SIZE;
    VkWriteDescriptorSet wds {};
    wds.sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    wds.dstSet          = I.dset;
    wds.dstBinding      = 0;
    wds.descriptorCount = 1;
    wds.descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    wds.pBufferInfo     = &dbi;
    vkUpdateDescriptorSets(I.device, 1, &wds, 0, nullptr);

    VkCommandPoolCreateInfo cpi {};
    cpi.sType            = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    // One command buffer, reset before every batch (begin_batch), so the pool
    // has to allow individual resets: without this flag vkResetCommandBuffer is
    // a validation error and the buffer's state is whatever the driver left.
    cpi.flags            = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpi.queueFamilyIndex = I.queue_family;
    VK_TRY(vkCreateCommandPool(I.device, &cpi, nullptr, &I.cmdpool), err);

    VkCommandBufferAllocateInfo cbai {};
    cbai.sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool        = I.cmdpool;
    cbai.level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VK_TRY(vkAllocateCommandBuffers(I.device, &cbai, &I.cmdbuf), err);

    VkFenceCreateInfo fci {};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    fci.flags = VK_FENCE_CREATE_SIGNALED_BIT;
    VK_TRY(vkCreateFence(I.device, &fci, nullptr, &I.fence), err);

    // Shared pipeline cache, seeded from the file the previous run wrote.
    // Deliberately without VK_PIPELINE_CACHE_CREATE_EXTERNALLY_SYNCHRONIZED_BIT:
    // that flag would make concurrent use of it our problem, and the driver can
    // hold the lock around its own cache bookkeeping far better than we can
    // (the compilers themselves still run in parallel).
    //
    // This is the difference between a cold and a warm start: the driver's
    // compiler is what makes setup cost a minute per scene, and a cache hit
    // skips it entirely.  The cache is keyed by the SPIR-V bytes and the
    // pipeline state, so a module that changes between runs simply misses --
    // it never produces a stale kernel.
    I.cache_file = pipeline_cache_path();
    std::vector<unsigned char> cache_blob;
    I.load_cache(cache_blob);
    VkPipelineCacheCreateInfo pcci {};
    pcci.sType           = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
    pcci.initialDataSize = cache_blob.size();
    pcci.pInitialData    = cache_blob.empty() ? nullptr : cache_blob.data();
    VkResult cache_res   = vkCreatePipelineCache(I.device, &pcci, nullptr,
                                                 &I.cache);
    if (cache_res != VK_SUCCESS && !cache_blob.empty()) {
        // The spec allows a driver to reject data it did not write, or data
        // from another driver/device.  Start empty rather than fail the run.
        fprintf(stderr,
                "[vulkan] pipeline cache: %s rejected %llu bytes (%d), "
                "starting empty\n",
                I.cache_file.c_str(), (unsigned long long)cache_blob.size(),
                (int)cache_res);
        pcci.initialDataSize = 0;
        pcci.pInitialData    = nullptr;
        cache_res = vkCreatePipelineCache(I.device, &pcci, nullptr, &I.cache);
        cache_blob.clear();
    }
    if (cache_res != VK_SUCCESS) {
        err = "vkCreatePipelineCache returned "
              + std::to_string((int)cache_res);
        return false;
    }
    I.cache_loaded = cache_blob.size();
    if (I.cache_file.empty()) {
        fprintf(stderr, "[vulkan] pipeline cache: disabled\n");
    } else if (I.cache_loaded) {
        fprintf(stderr, "[vulkan] pipeline cache: %s (%llu bytes loaded)\n",
                I.cache_file.c_str(), (unsigned long long)I.cache_loaded);
    } else {
        fprintf(stderr, "[vulkan] pipeline cache: %s (new, written on exit)\n",
                I.cache_file.c_str());
    }

    I.inited = true;

    // GPU timestamps.  Off by default: the pool plus the per-batch reset and
    // readback cost a driver round trip per batch, which is measurable when
    // the batches are as small as one wave.
    I.ts_period_ns = (double)props.limits.timestampPeriod;
    I.ts_on        = getenv("OSL_VK_TIMING") != nullptr && I.ts_bits > 0
              && I.ts_period_ns > 0.0;
    if (I.ts_on) {
        VkQueryPoolCreateInfo qpci {};
        qpci.sType      = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
        qpci.queryType  = VK_QUERY_TYPE_TIMESTAMP;
        qpci.queryCount = (uint32_t)Impl::kMaxTimestamps;
        if (vkCreateQueryPool(I.device, &qpci, nullptr, &I.qpool)
            != VK_SUCCESS) {
            I.ts_on = false;
            fprintf(stderr,
                    "[vulkan] timestamps: vkCreateQueryPool failed, disabled\n");
        } else {
            fprintf(stderr,
                    "[vulkan] timestamps: on, queue family %u, %u valid bits, "
                    "period %.3f ns\n",
                    (unsigned)I.queue_family, (unsigned)I.ts_bits,
                    I.ts_period_ns);
        }
    } else if (getenv("OSL_VK_TIMING")) {
        fprintf(stderr,
                "[vulkan] timestamps: requested but unsupported (valid bits "
                "%u, period %.3f)\n",
                (unsigned)I.ts_bits, I.ts_period_ns);
    }
    return true;
}


int
VulkanShading::add_shader(const uint32_t* spirv, size_t word_count,
                          const char* entry, std::string& err)
{
    Impl& I = *m_impl;
    if (!I.inited) {
        err = "VulkanShading::add_shader before init";
        return -1;
    }
    if (word_count == 0) {
        err = "empty SPIR-V module";
        return -1;
    }

    Impl::Pipeline p;
    if (!I.build_pipeline(p, spirv, word_count, entry, err))
        return -1;

    std::lock_guard<std::mutex> lock(I.pipeline_mutex);
    I.pipelines.push_back(p);
    return (int)I.pipelines.size() - 1;
}


bool
VulkanShading::add_shaders(const uint32_t* spirv, size_t word_count,
                           const std::vector<const char*>& entries,
                           std::vector<int>& ids, int threads, std::string& err)
{
    Impl& I = *m_impl;
    ids.assign(entries.size(), -1);
    if (!I.inited) {
        err = "VulkanShading::add_shaders before init";
        return false;
    }
    if (word_count == 0) {
        err = "empty SPIR-V module";
        return false;
    }
    if (entries.empty())
        return true;

    // Reserve every slot up front: growing the vector is the only shared
    // state the workers could race on, and filling distinct elements of a
    // vector that is not reallocating is safe.
    size_t base;
    {
        std::lock_guard<std::mutex> lock(I.pipeline_mutex);
        base = I.pipelines.size();
        I.pipelines.resize(base + entries.size());
    }

    // Modules and layouts first: cheap bookkeeping, and the pipeline call
    // below wants them already in place.
    for (size_t i = 0; i < entries.size(); ++i) {
        if (!I.make_stage(I.pipelines[base + i], spirv, word_count, entries[i],
                          err))
            return false;
    }

    // One cache, N compilers.  Without
    // VK_PIPELINE_CACHE_CREATE_EXTERNALLY_SYNCHRONIZED_BIT the implementation
    // owns the cache lock, so the only serialisation left is the driver's own
    // bookkeeping -- the SPIR-V -> ISA work overlaps.
    int nthreads = threads > 0 ? threads : 1;
    if ((size_t)nthreads > entries.size())
        nthreads = (int)entries.size();

    std::atomic<size_t> next { 0 };
    std::mutex err_mutex;
    std::string first_err;
    std::vector<std::thread> pool;
    pool.reserve(nthreads);
    for (int t = 0; t < nthreads; ++t) {
        pool.emplace_back([&]() {
            std::string local_err;
            for (size_t i = next.fetch_add(1); i < entries.size();
                 i        = next.fetch_add(1)) {
                auto t0 = std::chrono::steady_clock::now();
                bool ok = I.make_pipe(I.pipelines[base + i], entries[i],
                                      local_err);
                if (getenv("OSL_VULKAN_PIPE_TIME")) {
                    double dt = std::chrono::duration<double>(
                                    std::chrono::steady_clock::now() - t0)
                                    .count();
                    fprintf(stderr, "[pipe] %-20s %6.2f s\n", entries[i], dt);
                }
                if (!ok) {
                    std::string msg = std::string(entries[i]) + ": "
                                      + local_err;
                    std::lock_guard<std::mutex> lock(err_mutex);
                    if (first_err.empty())
                        first_err = msg;
                }
            }
        });
    }
    for (auto& t : pool)
        t.join();

    if (!first_err.empty()) {
        err = first_err;
        return false;
    }
    for (size_t i = 0; i < entries.size(); ++i)
        ids[i] = (int)(base + i);
    return true;
}



bool
VulkanShading::set_textures(const std::vector<Texture>& textures,
                            std::string& err)
{
    Impl& I = *m_impl;
    std::lock_guard<std::mutex> lock(I.submit_mutex);
    if (!I.inited) {
        err = "VulkanShading::set_textures before init";
        return false;
    }
    if (textures.size() > kMaxTextures) {
        err = "set_textures: more textures than the table holds";
        return false;
    }

    // slot layout, matching TexSlot in vulkan_shadeops.cpp byte for byte:
    //   u64 hash | i32 w | i32 h | i64 offset | i32 channels | i32 nlevels |
    //   i32 pad0 | i32 pad1
    struct Slot {
        unsigned long long hash;
        int width, height;
        long long offset;  // bytes from kTextureDataOffset
        int channels, nlevels, pad0, pad1;
    };
    static_assert(sizeof(Slot) == 40, "texture slot must stay 40 bytes");
    auto* table = (Slot*)((char*)I.mapped + kTextureTableOffset);
    memset(table, 0, kMaxTextures * sizeof(Slot));

    size_t cursor = 0;
    for (size_t i = 0; i < textures.size(); ++i) {
        const Texture& t = textures[i];
        size_t bytes     = t.rgba.size() * sizeof(float);
        if (t.width <= 0 || t.height <= 0 || t.level_width.empty()) {
            err = "set_textures: malformed image";
            return false;
        }
        // The device walks the chain itself, assuming each level is half the
        // previous one, so refuse anything that does not have that shape.
        // Texels hold `t.channels` floats each, so the chain has to match that
        // stride, not an assumed four.
        size_t expect = 0;
        int ch        = t.channels >= 1 && t.channels <= 4 ? t.channels : 4;
        for (size_t k = 0; k < t.level_width.size(); ++k) {
            expect += (size_t)t.level_width[k] * t.level_height[k] * ch * 4;
        }
        if (bytes != expect) {
            err = "set_textures: mip chain does not match its level sizes";
            return false;
        }
        if (cursor + bytes > I.texture_capacity) {
            err = "set_textures: texture data does not fit in the buffer";
            return false;
        }
        table[i].hash     = t.hash;
        table[i].width    = t.width;
        table[i].height   = t.height;
        table[i].offset   = (long long)cursor;
        table[i].channels = ch;
        table[i].nlevels  = (int)t.level_width.size();
        table[i].pad0     = 0;
        table[i].pad1     = 0;
        memcpy((char*)I.mapped + kTextureDataOffset + cursor, t.rgba.data(),
               bytes);
        cursor += bytes;
    }
    I.texture_used = cursor;
    return true;
}


size_t
VulkanShading::capacity() const
{
    return m_impl ? m_impl->buffer_bytes : 0;
}


size_t
VulkanShading::texture_end() const
{
    return m_impl ? kTextureDataOffset + m_impl->texture_used : 0;
}


bool
VulkanShading::upload(size_t offset, const void* src, size_t bytes,
                      std::string& err)
{
    Impl& I = *m_impl;
    if (!I.inited) {
        err = "VulkanShading::upload before init";
        return false;
    }
    if (I.batching) {
        err = "upload() inside a batch: the command buffer is being recorded, "
              "the copy would race with the submitted work";
        return false;
    }
    if (offset > I.buffer_bytes || bytes > I.buffer_bytes - offset) {
        err = "upload out of range (offset " + std::to_string(offset)
              + ", bytes " + std::to_string(bytes) + ", buffer "
              + std::to_string(I.buffer_bytes) + ")";
        return false;
    }
    memcpy((char*)I.mapped + offset, src, bytes);
    return true;
}


bool
VulkanShading::download(size_t offset, void* dst, size_t bytes,
                        std::string& err)
{
    Impl& I = *m_impl;
    if (!I.inited) {
        err = "VulkanShading::download before init";
        return false;
    }
    if (I.batching) {
        err = "download() inside a batch: the device work has not been "
              "submitted yet";
        return false;
    }
    if (offset > I.buffer_bytes || bytes > I.buffer_bytes - offset) {
        err = "download out of range";
        return false;
    }
    memcpy(dst, (char*)I.mapped + offset, bytes);
    return true;
}


bool
VulkanShading::begin_batch(std::string& err)
{
    Impl& I = *m_impl;
    std::lock_guard<std::mutex> lock(I.submit_mutex);
    if (!I.inited) {
        err = "VulkanShading::begin_batch before init";
        return false;
    }
    if (I.batching) {
        err = "begin_batch() while a batch is already open";
        return false;
    }
    // Everything submitted so far has been waited for (end_batch() always
    // waits), so the fence and the command buffer are both idle here.
    VK_TRY(vkResetFences(I.device, 1, &I.fence), err);
    VK_TRY(vkResetCommandBuffer(I.cmdbuf, 0), err);

    VkCommandBufferBeginInfo cbbi {};
    cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VK_TRY(vkBeginCommandBuffer(I.cmdbuf, &cbbi), err);
    I.batching = true;
    if (I.ts_on) {
        // The marks of a batch describe that batch: reset here, before the
        // first write, and read back in end_batch().
        vkCmdResetQueryPool(I.cmdbuf, I.qpool, 0,
                            (uint32_t)Impl::kMaxTimestamps);
        I.ts_count = 0;
        I.ts_tags.clear();
        // Opening mark: whatever the first record_timestamp() closes is
        // charged to that tag, so the command recording before the first
        // dispatch is not lost either.
        vkCmdWriteTimestamp(I.cmdbuf, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                            I.qpool, (uint32_t)I.ts_count);
        I.ts_tags.emplace_back("<<batch>>");
        ++I.ts_count;
    }
    return true;
}


bool
VulkanShading::timestamps_enabled() const
{
    return m_impl && m_impl->ts_on;
}


bool
VulkanShading::record_timestamp(const char* tag, std::string& err)
{
    Impl& I = *m_impl;
    if (!I.ts_on)
        return true;
    if (!I.batching) {
        err = "record_timestamp() outside a batch";
        return false;
    }
    if (I.ts_count >= Impl::kMaxTimestamps) {
        err = "record_timestamp(): query pool exhausted in this batch";
        return false;
    }
    // BOTTOM_OF_PIPE: the timestamp lands once everything recorded before it,
    // including the pass being measured, has finished executing.
    vkCmdWriteTimestamp(I.cmdbuf, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, I.qpool,
                        (uint32_t)I.ts_count);
    I.ts_tags.emplace_back(tag ? tag : "?");
    ++I.ts_count;
    return true;
}


bool
VulkanShading::record_dispatch(int id, unsigned groups, std::string& err)
{
    Impl& I = *m_impl;
    if (!I.batching) {
        err = "record_dispatch() outside a batch";
        return false;
    }
    if (id < 0 || id >= (int)I.pipelines.size()) {
        err = "record_dispatch with an unknown pipeline id";
        return false;
    }
    vkCmdBindPipeline(I.cmdbuf, VK_PIPELINE_BIND_POINT_COMPUTE,
                      I.pipelines[id].pipe);
    vkCmdBindDescriptorSets(I.cmdbuf, VK_PIPELINE_BIND_POINT_COMPUTE,
                            I.pipelines[id].layout, 0, 1, &I.dset, 0, nullptr);
    vkCmdPushConstants(I.cmdbuf, I.pipelines[id].layout,
                       VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(uint64_t),
                       &I.arena_addr);
    vkCmdDispatch(I.cmdbuf, groups ? groups : 1, 1, 1);
    return true;
}



bool
VulkanShading::record_dispatch_indirect(int id, size_t args, std::string& err)
{
    Impl& I = *m_impl;
    if (!I.batching) {
        err = "record_dispatch_indirect() outside a batch";
        return false;
    }
    if (id < 0 || id >= (int)I.pipelines.size()) {
        err = "record_dispatch_indirect with an unknown pipeline id";
        return false;
    }
    // VkDispatchIndirectCommand is three uint32, and vkCmdDispatchIndirect
    // wants a 4-byte aligned offset.
    if (args % 4 || args + 12 > I.buffer_bytes) {
        err = "record_dispatch_indirect args out of range";
        return false;
    }
    vkCmdBindPipeline(I.cmdbuf, VK_PIPELINE_BIND_POINT_COMPUTE,
                      I.pipelines[id].pipe);
    vkCmdBindDescriptorSets(I.cmdbuf, VK_PIPELINE_BIND_POINT_COMPUTE,
                            I.pipelines[id].layout, 0, 1, &I.dset, 0, nullptr);
    vkCmdPushConstants(I.cmdbuf, I.pipelines[id].layout,
                       VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(uint64_t),
                       &I.arena_addr);
    vkCmdDispatchIndirect(I.cmdbuf, I.buffer, args);
    return true;
}


bool
VulkanShading::record_barrier(std::string& err)
{
    Impl& I = *m_impl;
    if (!I.batching) {
        err = "record_barrier() outside a batch";
        return false;
    }
    // One storage buffer holds everything the passes hand to each other, so a
    // whole-buffer barrier is the honest one: the passes write disjoint ranges,
    // but the ranges are not known here, and a narrower barrier that misses one
    // of them is a race that shows up as a few wrong pixels.
    VkMemoryBarrier mb {};
    mb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT
                       | VK_ACCESS_INDIRECT_COMMAND_READ_BIT;
    // INDIRECT_COMMAND_READ is not decoration: the shading dispatches are
    // vkCmdDispatchIndirect and their argument block is a storage-buffer range
    // that a compute pass wrote moments earlier in this same command buffer.  A
    // barrier that stops at SHADER_READ leaves that read unordered against the
    // write, and the spec is explicit that the dispatch then may still see the
    // previous wave's counts -- extra lanes reading bucket slots that the tail
    // pass never filled in, i.e. pixel indices left over from the wave before.
    // The stage mask has to name DRAW_INDIRECT for the same reason.
    vkCmdPipelineBarrier(I.cmdbuf, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
                             | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
                         0, 1, &mb, 0, nullptr, 0, nullptr);
    return true;
}


bool
VulkanShading::end_batch(std::string& err)
{
    Impl& I = *m_impl;
    std::lock_guard<std::mutex> lock(I.submit_mutex);
    if (!I.batching) {
        err = "end_batch() without begin_batch()";
        return false;
    }
    I.batching = false;
    VK_TRY(vkEndCommandBuffer(I.cmdbuf), err);

    VkSubmitInfo si {};
    si.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers    = &I.cmdbuf;
    VK_TRY(vkQueueSubmit(I.queue, 1, &si, I.fence), err);
    ++I.submits;
    VK_TRY(vkWaitForFences(I.device, 1, &I.fence, VK_TRUE, UINT64_MAX), err);

    // Read the marks back now: the fence guarantees they are all resolved, and
    // doing it here keeps the pool free for the next batch's reset.
    if (I.ts_on && I.ts_count >= 2) {
        std::vector<uint64_t> ts((size_t)I.ts_count, 0);
        VkResult qr = vkGetQueryPoolResults(
            I.device, I.qpool, 0, (uint32_t)I.ts_count,
            ts.size() * sizeof(uint64_t), ts.data(), sizeof(uint64_t),
            VK_QUERY_RESULT_64_BIT);
        if (qr == VK_SUCCESS) {
            for (int i = 1; i < I.ts_count; ++i)
                I.ts_add(I.ts_tags[(size_t)i],
                         (double)(ts[(size_t)i] - ts[(size_t)i - 1])
                             * I.ts_period_ns);
        }
    }
    I.ts_tags.clear();
    I.ts_count = 0;
    return true;
}


void
VulkanShading::report_timestamps(const char* title)
{
    Impl& I = *m_impl;
    if (!I.ts_on || I.ts_totals.empty())
        return;
    double total = 0.0;
    for (const auto& t : I.ts_totals)
        total += t.second;
    auto rows = I.ts_totals;
    std::sort(rows.begin(), rows.end(),
              [](const std::pair<std::string, double>& a,
                 const std::pair<std::string, double>& b) {
                  return a.second > b.second;
              });
    fprintf(stderr, "[vulkan] timings, %s (GPU, %.2f ms accounted)\n",
            title ? title : "", total / 1e6);
    for (const auto& r : rows)
        fprintf(stderr, "[vulkan]   %-14s %9.2f ms  %5.1f%%\n",
                r.first.c_str(), r.second / 1e6,
                total > 0.0 ? 100.0 * r.second / total : 0.0);
    // Reset, so the next report covers the next frame and not the whole run.
    I.ts_totals.clear();
}


bool
VulkanShading::dispatch(int id, unsigned groups, std::string& err)
{
    Impl& I = *m_impl;
    if (!I.inited) {
        err = "VulkanShading::dispatch before init";
        return false;
    }
    // A one-shot dispatch is just a batch of one.  It must not interleave with
    // an open batch: both use the same command buffer.
    if (!begin_batch(err))
        return false;
    if (!record_dispatch(id, groups, err)) {
        I.batching = false;
        // Leave the command buffer in the executable state, not mid-recording.
        vkEndCommandBuffer(I.cmdbuf);
        return false;
    }
    return end_batch(err);
}


unsigned long
VulkanShading::submissions() const
{
    return m_impl ? m_impl->submits : 0;
}

#endif  // OSL_USE_VULKAN_HOST
