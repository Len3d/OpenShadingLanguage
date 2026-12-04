// Copyright Contributors to the Open Shading Language project.
// SPDX-License-Identifier: BSD-3-Clause
// https://github.com/AcademySoftwareFoundation/OpenShadingLanguage

// Diagnostic driver for the LLVM SPIR-V (Vulkan flavor) emitter:
//
//   vulkan_llvm_test <module.ll> <out.spv> [triple]
//
// The module text is exactly what renderer hands to clspv (`-x ir`), e.g. the
// file dumped by OSL_VULKAN_DUMP_BATCH_IR.  The tool reports which storage
// classes the module uses, emits the module, and prints the backend's log, so
// a scene that does not reach a pipeline can be bisected outside testrender.

#include <OSL/oslconfig.h>

#include "vulkan_spirv_llvm.h"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

int
main (int argc, char** argv)
{
    if (argc < 3) {
        fprintf(stderr,
                "usage: %s <module.ll> <out.spv> [target-triple]\n"
                "       default triple: spirv64-vulkan1.4-compute\n",
                argv[0]);
        return 2;
    }
    std::ifstream in(argv[1], std::ios::binary);
    if (!in) {
        fprintf(stderr, "cannot read %s\n", argv[1]);
        return 2;
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    const std::string ir = ss.str();

    OSL::pvt::VulkanAddressSpaceStats st
        = OSL::pvt::vulkan_address_space_stats(ir);
    printf("module: %s (%zu bytes)\n", argv[1], ir.size());
    printf("  functions: %d, spir_kernel: %d\n", st.functions, st.kernels);
    printf("  pointers: addrspace(1)=%d addrspace(4)=%d plain=%d\n", st.global,
           st.generic, st.function);

    std::string triple = argc > 3 ? argv[3] : std::string();
    std::vector<uint32_t> spirv;
    std::string log;
    bool ok = OSL::pvt::vulkan_compile_ir_via_llvm(ir, spirv, log, triple);
    if (!ok) {
        fprintf(stderr, "emit failed: %s\n", log.c_str());
        return 1;
    }
    printf("emitted %zu SPIR-V words with '%s'\n", spirv.size(),
           triple.empty() ? "spirv64-vulkan1.4-compute" : triple.c_str());

    FILE* fp = fopen(argv[2], "wb");
    if (!fp) {
        fprintf(stderr, "cannot write %s\n", argv[2]);
        return 2;
    }
    fwrite(spirv.data(), sizeof(uint32_t), spirv.size(), fp);
    fclose(fp);
    printf("wrote %s\n", argv[2]);
    return 0;
}
