// Copyright Contributors to the Open Shading Language project.
// SPDX-License-Identifier: BSD-3-Clause
// https://github.com/AcademySoftwareFoundation/OpenShadingLanguage

#include "vulkan_spirv_llvm.h"

#include <llvm/IR/Constants.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/LegacyPassManager.h>
#include <llvm/IR/Metadata.h>
#include <llvm/IR/Module.h>
#include <llvm/IRReader/IRReader.h>
#include <llvm/MC/TargetRegistry.h>
#include <llvm/Support/MemoryBuffer.h>
#include <llvm/Support/FileSystem.h>
#include <llvm/Support/SourceMgr.h>
#include <llvm/Support/TargetSelect.h>
#include <llvm/Support/raw_ostream.h>
#include <llvm/Target/TargetMachine.h>
#include <llvm/Target/TargetOptions.h>
#include <llvm/TargetParser/Triple.h>

#include <OSL/oslconfig.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

OSL_NAMESPACE_BEGIN

namespace pvt {

// The Vulkan flavor is selected purely by the OS component of the triple:
// SPIRVSubtarget turns `getOS() == Triple::Vulkan` into the Shader
// environment, Logical addressing and the GLSL450 memory model.  A bare
// spirv64 triple instead selects the OpenCL Kernel flavor, which Vulkan
// rejects.  The environment suffix names the default execution model, and
// SPIR-V 1.4 is the first version whose pointer rules the ABI here needs.
static const char* kDefaultTriple = "spirv64-vulkan1.4-compute";

bool
vulkan_llvm_spirv_enabled ()
{
    static const bool enabled = []() {
        const char* env = getenv("OSL_VULKAN_LLVM_SPIRV");
        return env && *env && atoi(env) != 0;
    }();
    return enabled;
}


namespace {

// One-time registration of the LLVM targets.  liboslexec's LLVM_Util already
// does this for the JIT; the standalone tool has no LLVM_Util, and calling
// InitializeAllTargets twice is harmless but wasteful, so both go through this.
void
ensure_targets ()
{
    static std::once_flag once;
    std::call_once(once, []() {
        llvm::InitializeAllTargets();
        llvm::InitializeAllTargetMCs();
        llvm::InitializeAllAsmPrinters();
    });
}


// "8,1,1" is the spelling the backend parses out of hlsl.numthreads; the OpenCL
// spelling the module carries is the reqd_work_group_size *metadata*, which the
// Vulkan environment ignores.
std::string
workgroup_size_string (const llvm::Function& F)
{
    const llvm::MDNode* md = F.getMetadata("reqd_work_group_size");
    if (!md || md->getNumOperands() < 3)
        return std::string();
    std::string s;
    for (unsigned i = 0; i < 3; ++i) {
        const llvm::ConstantInt* ci
            = llvm::mdconst::dyn_extract<llvm::ConstantInt>(
                md->getOperand(i).get());
        if (!ci)
            return std::string();
        if (i)
            s += ",";
        s += std::to_string(ci->getZExtValue());
    }
    return s;
}


// Count `ptr addrspace(N)` and bare `ptr` spellings in the IR text.  The
// legalized module is text when it reaches the renderer, so this is enough to
// say which storage classes the backend will see without building a second
// LLVM module just to walk its types.
struct TextStats {
    int as1 = 0, as4 = 0, as0 = 0;
};

TextStats
scan_address_spaces (const std::string& text)
{
    TextStats st;
    for (size_t pos = 0; (pos = text.find("ptr", pos)) != std::string::npos;
         ++pos) {
        // Only the type spelling counts: "ptr addrspace(4)" / "ptr ".
        if (pos > 0) {
            char c = text[pos - 1];
            if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')
                || c == '_' || (c >= '0' && c <= '9'))
                continue;  // part of an identifier such as osl_pointer
        }
        size_t after = pos + 3;
        if (text.compare(after, 11, " addrspace(") == 0) {
            size_t n = after + 11;
            int as   = 0;
            bool ok  = false;
            while (n < text.size() && isdigit((unsigned char)text[n])) {
                as = as * 10 + (text[n] - '0');
                ++n;
                ok = true;
            }
            if (!ok || n >= text.size() || text[n] != ')')
                continue;
            if (as == 1)
                ++st.as1;
            else if (as == 4)
                ++st.as4;
        } else if (after >= text.size() || text[after] == ' '
                   || text[after] == ',' || text[after] == ')'
                   || text[after] == '*') {
            ++st.as0;
        }
    }
    return st;
}

}  // namespace


VulkanAddressSpaceStats
vulkan_address_space_stats (const std::string& ir_text)
{
    VulkanAddressSpaceStats out;
    TextStats st   = scan_address_spaces(ir_text);
    out.global     = st.as1;
    out.generic    = st.as4;
    out.function   = st.as0;
    out.kernels    = 0;
    out.functions  = 0;
    for (size_t pos = 0; (pos = ir_text.find("\ndefine ", pos)) != std::string::npos;
         ++pos) {
        ++out.functions;
        if (ir_text.compare(pos + 8, 12, "spir_kernel ") == 0)
            ++out.kernels;
    }
    // Modules that were never through clspv's entry-point rewriting mark their
    // entry points with the attribute instead.
    if (!out.kernels) {
        for (size_t pos = 0;
             (pos = ir_text.find("\"hlsl.shader\"", pos)) != std::string::npos;
             pos += 12)
            ++out.kernels;
    }
    return out;
}


bool
vulkan_compile_ir_via_llvm (const std::string& ir_text,
                            std::vector<uint32_t>& out_spirv,
                            std::string& out_log, const std::string& out_triple)
{
    out_spirv.clear();
    out_log.clear();
    if (ir_text.empty()) {
        out_log = "empty module IR";
        return false;
    }

    std::unique_ptr<llvm::MemoryBuffer> buf = llvm::MemoryBuffer::getMemBuffer(
        ir_text, "vulkan-device.ll", /*RequiresNullTerminator=*/false);
    llvm::LLVMContext ctx;
    llvm::SMDiagnostic diag;
    std::unique_ptr<llvm::Module> M = llvm::parseIR(
        buf->getMemBufferRef(), diag, ctx);
    if (!M) {
        out_log = "IR parse failed: " + diag.getMessage().str();
        return false;
    }

    const std::string triple
        = out_triple.empty() ? std::string(kDefaultTriple) : out_triple;
#if OSL_LLVM_VERSION < 210
    M->setTargetTriple(triple);
#else
    M->setTargetTriple(llvm::Triple(triple));
#endif

    // In the shader environment the backend refuses to lower an entry point
    // without "hlsl.shader", and it takes the local size from
    // "hlsl.numthreads" rather than the OpenCL metadata the module builder
    // emits for clspv.
    int kernels = 0;
    for (auto& F : *M) {
        if (F.isDeclaration())
            continue;
        // clspv's entry points are spir_kernel; the SPIR-V backend's own are
        // plain functions carrying "hlsl.shader".
        const bool is_kernel
            = F.getCallingConv() == llvm::CallingConv::SPIR_KERNEL
              || F.hasFnAttribute("hlsl.shader");
        if (!is_kernel)
            continue;
        ++kernels;
        if (!F.hasFnAttribute("hlsl.shader"))
            F.addFnAttr("hlsl.shader", "compute");
        std::string local = workgroup_size_string(F);
        if (!local.empty() && !F.hasFnAttribute("hlsl.numthreads"))
            F.addFnAttr("hlsl.numthreads", local);
    }
    if (!kernels) {
        out_log = "the module has no spir_kernel entry point to emit";
        return false;
    }

    ensure_targets();

    std::string err;
    const llvm::Triple TT(triple);
    const llvm::Target* target = llvm::TargetRegistry::lookupTarget(TT, err);
    if (!target) {
        out_log = "no target registered for '" + triple + "': " + err;
        return false;
    }
    llvm::TargetOptions opts;
    std::unique_ptr<llvm::TargetMachine> TM(target->createTargetMachine(
        TT, "generic", /*features=*/"", opts, std::nullopt));
    if (!TM) {
        out_log = "createTargetMachine failed for '" + triple + "'";
        return false;
    }

    // The module text was produced for the OpenCL triple, whose data layout
    // declares G1 (addrspace 1 = globals).  The Vulkan flavor wants the
    // backend's own layout, and a mismatched one is a fatal error inside
    // MachineFunction setup.
    M->setDataLayout(TM->createDataLayout());

    llvm::SmallString<16384> bytes;
    llvm::raw_svector_ostream os(bytes);
    llvm::legacy::PassManager pm;
    if (TM->addPassesToEmitFile(pm, os, nullptr,
                                llvm::CodeGenFileType::ObjectFile)) {
        out_log = "the SPIR-V backend cannot emit an object file for '"
                  + triple + "'";
        return false;
    }
    pm.run(*M);

    if (bytes.size() < 20 || (bytes.size() % 4) != 0) {
        out_log = "codegen produced " + std::to_string(bytes.size())
                  + " bytes, which is not a SPIR-V module";
        return false;
    }
    std::vector<uint32_t> words(bytes.size() / 4);
    memcpy(words.data(), bytes.data(), bytes.size());
    if (words[0] != 0x07230203u) {
        out_log = "codegen output does not start with the SPIR-V magic";
        return false;
    }
    out_spirv = std::move(words);
    if (getenv("OSL_VULKAN_LLVM_SPIRV_TRACE"))
        fprintf(stderr,
                "[vulkan-llvm] '%s': %d kernel(s) -> %zu SPIR-V words\n",
                triple.c_str(), kernels, out_spirv.size());
    if (const char* dump = getenv("OSL_VULKAN_LLVM_SPIRV_DUMP_IR")) {
        // Hand the retargeted, annotated module to a file so it can be compared
        // against `llc -mtriple=<same triple>`: the two differ only in who runs
        // the target's pass pipeline.
        std::error_code ec;
        llvm::raw_fd_ostream dump_os(dump, ec, llvm::sys::fs::OF_Text);
        if (!ec)
            M->print(dump_os, nullptr);
    }
    return true;
}

}  // namespace pvt

OSL_NAMESPACE_END
