// Copyright Contributors to the Open Shading Language project.
// SPDX-License-Identifier: BSD-3-Clause
// https://github.com/AcademySoftwareFoundation/OpenShadingLanguage

#pragma once

#include <string>
#include <vector>

#include <OSL/oslconfig.h>

OSL_NAMESPACE_BEGIN

namespace pvt {

/// True when the renderer should hand the assembled device module to LLVM's
/// own SPIR-V backend instead of clspv (env OSL_VULKAN_LLVM_SPIRV=1).
OSL_DLL_EXPORT bool vulkan_llvm_spirv_enabled ();

/// True when the LLVM backend is what this process actually has to use: either
/// it was asked for explicitly, or the build has no clspv to fall back on.
///
/// Everything downstream keys off this rather than off the environment, so a
/// build configured without CLSPV_ROOT does not silently try an emitter that
/// returns "OSL was built without clspv".  With clspv present the answer is
/// still driven by OSL_VULKAN_LLVM_SPIRV, i.e. the default there is unchanged.
OSL_DLL_EXPORT bool vulkan_llvm_spirv_active ();

/// Emit Vulkan-flavor SPIR-V from the assembled device module IR text
/// (the same text that is handed to clspv `-x ir`).
///
/// LLVM's SPIR-V backend picks its flavor from the OS component of the triple:
///
///   spirv64-unknown-unknown        -> OpCapability Kernel / Physical64 (OpenCL)
///   spirv64-unknown-vulkan1.4-...  -> OpCapability Shader / Logical GLSL450
///
/// so this retargets the module at the Vulkan triple, gives the entry points
/// the attributes that flavor requires (`hlsl.shader=compute`, and
/// `hlsl.numthreads` for the local size) and runs the backend.
///
/// Returns false with the reason in @p out_log. @p out_triple lets a caller
/// override the triple (the standalone tool uses it to compare flavors).
OSL_DLL_EXPORT bool vulkan_compile_ir_via_llvm (
    const std::string& ir_text, std::vector<uint32_t>& out_spirv,
    std::string& out_log, const std::string& out_triple = std::string());

/// Summary of the pointer address spaces the module uses, as the SPIR-V backend
/// will interpret them in the Vulkan environment.  Purely diagnostic: the
/// arena ABI in this branch stores and reloads pointers, which Vulkan only
/// accepts in StorageBuffer (11) and rejects in CrossWorkgroup (1) / Generic
/// (4), so the numbers decide whether the module can be legalized at all.
struct VulkanAddressSpaceStats {
    int generic   = 0;  ///< `ptr addrspace(4)` occurrences (clspv generic)
    int global    = 0;  ///< `ptr addrspace(1)` occurrences (clspv global)
    int function  = 0;  ///< plain `ptr` occurrences (Function storage class)
    int kernels   = 0;  ///< spir_kernel definitions found
    int functions = 0;  ///< total function definitions
};
OSL_DLL_EXPORT VulkanAddressSpaceStats
vulkan_address_space_stats (const std::string& ir_text);

}  // namespace pvt

OSL_NAMESPACE_END
