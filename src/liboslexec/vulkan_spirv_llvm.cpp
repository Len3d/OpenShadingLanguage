// Copyright Contributors to the Open Shading Language project.
// SPDX-License-Identifier: BSD-3-Clause
// https://github.com/AcademySoftwareFoundation/OpenShadingLanguage

#include "vulkan_spirv_llvm.h"

#include "vulkan_legalize.h"

#include <llvm/IR/Constants.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/LegacyPassManager.h>
#include <llvm/IR/Metadata.h>
#include <llvm/IR/Module.h>
#include <llvm/IRReader/IRReader.h>
#include <llvm/MC/TargetRegistry.h>
#include <llvm/Support/CommandLine.h>
#include <llvm/Support/MemoryBuffer.h>
#include <llvm/Support/FileSystem.h>
#include <llvm/Support/SourceMgr.h>
#include <llvm/Support/TargetSelect.h>
#include <llvm/Support/raw_ostream.h>
#include <llvm/Target/TargetMachine.h>
#include <llvm/Target/TargetOptions.h>
#include <llvm/TargetParser/Triple.h>
#include <llvm/Analysis/CGSCCPassManager.h>
#include <llvm/Analysis/LoopAnalysisManager.h>
#include <llvm/Passes/PassBuilder.h>
#include <llvm/Transforms/Scalar/StructurizeCFG.h>
#include <llvm/Transforms/Utils/LowerSwitch.h>
#include <llvm/Transforms/Utils/LoopSimplify.h>
#include <llvm/Transforms/Utils/UnifyLoopExits.h>

#include <OSL/oslconfig.h>

#include "clspv_util.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <set>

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


bool
vulkan_llvm_spirv_active ()
{
    static const bool active
        = vulkan_llvm_spirv_enabled() || !clspv_available();
    return active;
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
        // The backend decides which extensions a target may use from its
        // command line option (`SPIRVSubtarget.cpp`'s "spirv-ext"), so the one
        // this module depends on has to be enabled before the target machine is
        // built: physical addressing (see use_physical_addressing) needs
        // SPV_KHR_physical_storage_buffer, and without it the backend refuses
        // the module outright ("Unable to meet SPIR-V requirements").
        //
        // This is the module's only command line parse, so the option is
        // handed over directly rather than through the environment; the
        // environment path stays available for experiments.
        const char* argv[] = { "oslexec", "-spirv-ext=+SPV_KHR_physical_storage_buffer" };
        llvm::cl::ParseCommandLineOptions(2, argv, "", nullptr, nullptr,
                                          getenv("OSL_VULKAN_LLVM_SPIRV_OPTS"));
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

/// Move every pointer out of clspv's storage-buffer class (1) into the one
/// Vulkan has (11, StorageBuffer).
///
/// The device runtime is written for clspv, so its pointers -- and the ones the
/// module builder hands the kernels -- say address space 1, which Vulkan knows
/// as CrossWorkgroup and rejects.  Doing this on the text rather than through
/// LLVM's type machinery keeps it complete by construction: the printer and the
/// parser agree on every place a type can appear, whereas walking instructions
/// has to special-case each opcode and silently leaves an `icmp` comparing a
/// translated pointer against an untranslated null.
static std::string storage_buffer_address_space (const std::string& ir)
{
    static const std::string from = "addrspace(1)";
    // What still says 1 here is what the legalizer did not rebuild: the fields
    // of an identified struct (`%struct.SceneView`, see mapType) and the
    // signatures of runtime functions it only calls.  Those are translated to
    // 11 -- the storage-buffer class -- and never to 14: a global variable in
    // the physical class needs an `OpConvertUToPtr` initialiser with the
    // buffer's device address, which the text cannot supply, and the driver
    // rejects the dispatch with VK_ERROR_DEVICE_LOST (measured).  Closing the
    // gap belongs in mapType, which is where the address space is decided for
    // everything it rebuilds.
    static const std::string to = "addrspace(11)";
    std::string out;
    out.reserve(ir.size() + ir.size() / 64);
    size_t pos = 0;
    while (true) {
        size_t hit = ir.find(from, pos);
        if (hit == std::string::npos) {
            out.append(ir, pos, std::string::npos);
            break;
        }
        out.append(ir, pos, hit - pos);
        out += to;
        pos = hit + from.size();
    }
    return out;
}

/// The backend materialises clang's module-scope constant pools as
/// `OpVariable` in the UniformConstant storage class decorated `Constant` --
/// the Kernel spelling of a module constant, which Vulkan refuses.  The pools
/// are written by front-end intrinsics that are gone by the time the module is
/// assembled, so what is left is a variable nothing reads: it is dropped here,
/// together with its decorations and its entry in the interface lists.
static int drop_constant_storage_pool_variables (std::vector<uint32_t>& words)
{
    enum : uint32_t {
        OpEntryPoint = 15,
        OpCapability = 17,
        OpName       = 5,
        OpDecorate   = 71,
        OpVariable   = 59,
        DecorationConstant = 22,
    };
    if (words.size() < 5)
        return 0;

    // Which variables are spelled as module constants.
    std::set<uint32_t> pool;
    for (size_t i = 5; i < words.size();) {
        uint32_t wc = words[i] >> 16;
        uint32_t op = words[i] & 0xffffu;
        if (wc == 0 || i + wc > words.size())
            break;
        if (op == OpDecorate && wc >= 3 && words[i + 2] == DecorationConstant)
            pool.insert(words[i + 1]);
        i += wc;
    }
    if (pool.empty())
        return 0;

    // A pool that something else reads is left alone.
    std::set<uint32_t> live;
    for (size_t i = 5; i < words.size();) {
        uint32_t wc = words[i] >> 16;
        uint32_t op = words[i] & 0xffffu;
        if (wc == 0 || i + wc > words.size())
            break;
        const bool references = op != OpDecorate && op != OpName
                                && op != OpEntryPoint && op != OpVariable;
        if (references)
            for (size_t k = 1; k < wc; ++k)
                if (pool.count(words[i + k]))
                    live.insert(words[i + k]);
        i += wc;
    }
    std::set<uint32_t> dead;
    for (uint32_t id : pool)
        if (!live.count(id))
            dead.insert(id);
    if (dead.empty())
        return 0;

    std::vector<uint32_t> out;
    out.reserve(words.size());
    out.insert(out.end(), words.begin(), words.begin() + 5);
    int n = 0;
    for (size_t i = 5; i < words.size();) {
        uint32_t wc = words[i] >> 16;
        uint32_t op = words[i] & 0xffffu;
        if (wc == 0 || i + wc > words.size()) {
            out.insert(out.end(), words.begin() + i, words.end());
            break;
        }
        const uint32_t target = wc >= 2 ? words[i + 1] : 0;
        if ((op == OpVariable || op == OpDecorate || op == OpName)
            && dead.count(target)) {
            ++n;
            i += wc;
            continue;
        }
        if (op == OpEntryPoint && wc >= 3) {
            // Execution model, function id, then the name as a literal string
            // packed into words, then the interface ids.
            size_t j = 3;
            while (j < wc) {
                uint32_t w   = words[i + j];
                bool ends    = false;
                for (int b = 0; b < 4; ++b)
                    if (((w >> (8 * b)) & 0xffu) == 0)
                        ends = true;
                ++j;
                if (ends)
                    break;
            }
            std::vector<uint32_t> iface;
            for (size_t k = j; k < wc; ++k)
                if (!dead.count(words[i + k]))
                    iface.push_back(words[i + k]);
            std::vector<uint32_t> ni;
            ni.push_back(((uint32_t)(j + iface.size()) << 16) | OpEntryPoint);
            ni.insert(ni.end(), words.begin() + i + 1, words.begin() + i + j);
            ni.insert(ni.end(), iface.begin(), iface.end());
            out.insert(out.end(), ni.begin(), ni.end());
            ++n;
            i += wc;
            continue;
        }
        out.insert(out.end(), words.begin() + i, words.begin() + i + wc);
        i += wc;
    }
    words.swap(out);
    return n;
}


/// Capabilities the backend never declares on its own but whose instructions it
/// happily emits for this module:
///
///  * `PhysicalStorageBufferAddresses` makes the pointer-to-integer casts
///    (`OpConvertPtrToU`) legal.  OSL's generated layer setup stores pointers
///    into the arena as offsets relative to another pointer, which is exactly
///    that instruction, and Vulkan has no other way to spell it.
///    It is a core Vulkan 1.2 feature (buffer device address).
///  * `VariablePointersStorageBuffer` lets pointers be stored inside the arena
///    and returned from functions.  The backend would emit it for a
///    *typed* pointer-holding variable, but this module's pointers come out
///    untyped (see below), so the declaration is made here instead.
///
/// `SPV_KHR_untyped_pointers` is deliberately *not* declared any more: it makes
/// `OpCopyMemorySized` legal, but it is an extension a Vulkan 1.2 driver need not
/// offer (the Intel UHD here does not), and a module that names it is refused
/// outright.  The runtime-length copies are lowered to byte loops in the IR
/// instead (vulkan_legalize.cpp), so nothing needs it.
/// Both the backend (from the `reqd_work_group_size` metadata it copies) and OSL's
/// own shape pass end up emitting `OpExecutionMode ... LocalSize` for the same
/// entry point, which the validator rejects outright.  Keep the first of each
/// (entry point, mode) pair.
static int dedupe_execution_modes (std::vector<uint32_t>& words)
{
    enum : uint32_t { OpExecutionMode = 16, LocalSize = 17, LocalSizeHint = 18 };
    if (words.size() < 6)
        return 0;

    std::set<std::pair<uint32_t, uint32_t>> seen;
    std::vector<uint32_t> out;
    out.reserve(words.size());
    out.insert(out.end(), words.begin(), words.begin() + 5);
    int n = 0;
    for (size_t i = 5; i < words.size();) {
        uint32_t wc = words[i] >> 16, op = words[i] & 0xffffu;
        if (!wc || i + wc > words.size()) {
            out.insert(out.end(), words.begin() + i, words.end());
            break;
        }
        if (op == OpExecutionMode && i + 2 < words.size()
            && (words[i + 2] == LocalSize || words[i + 2] == LocalSizeHint)) {
            auto key = std::make_pair(words[i + 1], words[i + 2]);
            if (!seen.insert(key).second) {
                i += wc;
                ++n;
                continue;
            }
        }
        out.insert(out.end(), words.begin() + i, words.begin() + i + wc);
        i += wc;
    }
    if (n)
        words.swap(out);
    return n;
}


/// The backend's structurizer gives up on the odd function whose CFG also holds a
/// closure-iteration loop, leaving bare `OpBranchConditional`s behind, and Vulkan
/// demands a selection header ("Selection must be structured").  Recovering one is
/// mechanical: the merge block is the immediate post-dominator of the header, and
/// when that block is already claimed by another selection, the edges that leave
/// this selection for it are rerouted through a fresh empty join block, which is
/// exactly how SPIR-V nests two selections that reconverge on the same block.
static int add_selection_merges (std::vector<uint32_t>& words)
{
    enum : uint32_t {
        OpFunction          = 54,
        OpFunctionEnd       = 56,
        OpPhi               = 245,
        OpLoopMerge         = 246,
        OpSelectionMerge    = 247,
        OpLabel             = 248,
        OpBranch            = 249,
        OpBranchConditional = 250,
        OpSwitch            = 251,
        OpKill              = 252,
        OpReturn            = 253,
        OpReturnValue       = 254,
        OpUnreachable       = 255,
        OpTerminateInvocation = 4416,
        SelectionControlNone = 0,
    };
    if (words.size() < 6)
        return 0;

    struct Block {
        uint32_t func      = 0;
        bool     has_merge = false;
        size_t   term_at   = 0;
        uint32_t term_op   = 0;
        size_t   branch_at = 0;
        uint32_t bt0       = 0;
        uint32_t bt1       = 0;
        std::vector<uint32_t> succ;
    };
    std::map<uint32_t, Block> blocks;
    std::map<uint32_t, size_t> block_at;
    std::map<uint32_t, uint32_t> func_entry;
    std::set<uint32_t> used_merges;

    uint32_t cur_func = 0, cur_block = 0;
    bool want_entry = false;
    for (size_t i = 5; i < words.size();) {
        uint32_t wc = words[i] >> 16, op = words[i] & 0xffffu;
        if (!wc || i + wc > words.size())
            break;
        if (op == OpFunction) {
            cur_func   = words[i + 2];
            cur_block  = 0;
            want_entry = true;
        } else if (op == OpLabel) {
            cur_block            = words[i + 1];
            blocks[cur_block].func = cur_func;
            block_at[cur_block] = i;
            if (want_entry) {
                func_entry[cur_func] = cur_block;
                want_entry           = false;
            }
        } else if (cur_block && (op == OpSelectionMerge || op == OpLoopMerge)) {
            blocks[cur_block].has_merge = true;
            used_merges.insert(words[i + 1]);
        } else if (cur_block
                   && (op == OpBranch || op == OpBranchConditional || op == OpSwitch
                       || op == OpReturn || op == OpReturnValue || op == OpUnreachable
                       || op == OpKill || op == OpTerminateInvocation)) {
            Block& b  = blocks[cur_block];
            b.term_at = i;
            b.term_op = op;
            if (op == OpBranch) {
                b.succ.push_back(words[i + 1]);
            } else if (op == OpBranchConditional) {
                b.branch_at = i;
                b.bt0       = words[i + 2];
                b.bt1       = words[i + 3];
                b.succ.push_back(b.bt0);
                b.succ.push_back(b.bt1);
            } else if (op == OpSwitch) {
                b.succ.push_back(words[i + 2]);
                for (size_t k = i + 4; k + 1 < i + wc; k += 2)
                    b.succ.push_back(words[k + 1]);
            }
        }
        i += wc;
    }
    if (blocks.empty())
        return 0;

    std::map<uint32_t, std::vector<uint32_t>> preds;
    for (auto& kv : blocks)
        for (uint32_t t : kv.second.succ)
            preds[t].push_back(kv.first);

    std::map<uint32_t, std::set<uint32_t>> pdom, dom;
    for (auto& kv : blocks) {
        std::set<uint32_t> all;
        for (auto& other : blocks)
            if (other.second.func == kv.second.func)
                all.insert(other.first);
        pdom[kv.first] = kv.second.succ.empty() ? std::set<uint32_t>{ kv.first } : all;
        dom[kv.first]  = all;
    }
    for (auto& kv : func_entry)
        dom[kv.second] = { kv.second };

    for (int iter = 0; iter < 64; ++iter) {
        bool changed = false;
        for (auto& kv : blocks) {
            Block& b = kv.second;
            if (!b.succ.empty()) {
                std::set<uint32_t> next = pdom[b.succ[0]];
                for (size_t k = 1; k < b.succ.size(); ++k) {
                    std::set<uint32_t> tmp;
                    std::set_intersection(next.begin(), next.end(), pdom[b.succ[k]].begin(),
                                          pdom[b.succ[k]].end(),
                                          std::inserter(tmp, tmp.begin()));
                    next.swap(tmp);
                }
                next.insert(kv.first);
                if (next != pdom[kv.first]) {
                    pdom[kv.first] = next;
                    changed        = true;
                }
            }
            if (func_entry.count(b.func) && func_entry[b.func] == kv.first)
                continue;
            std::set<uint32_t> next;
            auto it = preds.find(kv.first);
            if (it != preds.end() && !it->second.empty()) {
                next = dom[it->second[0]];
                for (size_t k = 1; k < it->second.size(); ++k) {
                    std::set<uint32_t> tmp;
                    std::set_intersection(next.begin(), next.end(), dom[it->second[k]].begin(),
                                          dom[it->second[k]].end(),
                                          std::inserter(tmp, tmp.begin()));
                    next.swap(tmp);
                }
                next.insert(kv.first);
            } else {
                next = dom[kv.first];
            }
            if (next != dom[kv.first]) {
                dom[kv.first] = next;
                changed       = true;
            }
        }
        if (!changed)
            break;
    }

    std::vector<std::pair<size_t, uint32_t>> order;   // branch offset, header block
    for (auto& kv : blocks)
        if (kv.second.branch_at && !kv.second.has_merge)
            order.push_back({ kv.second.branch_at, kv.first });
    std::sort(order.begin(), order.end());

    struct Join {
        uint32_t id;
        uint32_t target;
    };
    std::map<size_t, std::vector<Join>> joins;   // insert-before offset -> new blocks
    std::map<size_t, uint32_t> inserts;          // branch offset -> merge id
    std::map<uint32_t, uint32_t> phi_pred;       // old predecessor block -> join id

    int skipped_pdom = 0, skipped_contested = 0;
    uint32_t next_id = words[3];
    for (auto& bv : order) {
        size_t branch_at = bv.first;
        uint32_t header  = bv.second;
        Block& b         = blocks[header];
        uint32_t merge   = 0;
        size_t best_size = (size_t)-1;
        for (uint32_t cand : pdom[header]) {
            if (cand == header || blocks[cand].func != b.func)
                continue;
            auto at = block_at.find(cand);
            if (at == block_at.end() || at->second < branch_at)
                continue;
            size_t sz = pdom[cand].size();
            if (sz < best_size) {
                best_size = sz;
                merge     = cand;
            }
        }
        if (merge && merge == b.bt0 && merge == b.bt1)
            continue;
        if (!merge) {
            // `if (c) return; rest...` has no common post-dominator: the guard arm is
            // terminal, and SPIR-V merges such a selection at the surviving arm.
            auto t0 = blocks.find(b.bt0), t1 = blocks.find(b.bt1);
            bool t0_terminal = t0 != blocks.end() && t0->second.succ.empty();
            bool t1_terminal = t1 != blocks.end() && t1->second.succ.empty();
            uint32_t cand = t0_terminal && !t1_terminal ? b.bt1
                          : (t1_terminal && !t0_terminal ? b.bt0 : 0);
            if (!cand || block_at.count(cand) == 0 || block_at[cand] < branch_at) {
                ++skipped_pdom;
                continue;
            }
            merge = cand;
        }
        if (used_merges.insert(merge).second) {
            inserts[branch_at] = merge;
            continue;
        }
        // Contested merge block: sharing it is illegal and splitting it needs a phi
        // value that does not exist here, so the header is left alone.
        (void)joins;
        ++skipped_contested;
    }

    if (getenv("OSL_VULKAN_LLVM_SPIRV_TRACE"))
        fprintf(stderr,
                "[merge] headers=%zu patched=%zu no-pdom=%d contested=%d\n",
                order.size(), inserts.size(), skipped_pdom, skipped_contested);
    if (inserts.empty())
        return 0;

    // `OpPhi` in a merge block now sees the join block where the old edge used to be.
    std::set<uint32_t> merge_blocks;      // merge blocks that received new peers
    for (auto& bv : order) {
        auto ins = inserts.find(bv.first);
        if (ins == inserts.end())
            continue;
        for (auto& kv : joins)
            for (auto& j : kv.second)
                if (j.id == ins->second)
                    merge_blocks.insert(j.target);
    }
    {
        uint32_t cur_block = 0;
        for (size_t i = 5; i < words.size();) {
            uint32_t wc = words[i] >> 16, op = words[i] & 0xffffu;
            if (!wc || i + wc > words.size())
                break;
            if (op == OpLabel)
                cur_block = words[i + 1];
            else if (op == OpPhi && wc >= 5 && merge_blocks.count(cur_block)) {
                for (size_t k = i + 3; k + 1 < i + wc; k += 2) {
                    auto it = phi_pred.find(words[k + 1]);
                    if (it != phi_pred.end())
                        words[k + 1] = it->second;
                }
            }
            i += wc;
        }
    }

    std::vector<uint32_t> out;
    out.reserve(words.size() + inserts.size() * 3 + joins.size() * 12);
    out.insert(out.end(), words.begin(), words.begin() + 5);
    for (size_t i = 5; i < words.size();) {
        uint32_t wc = words[i] >> 16, op = words[i] & 0xffffu;
        if (!wc || i + wc > words.size()) {
            out.insert(out.end(), words.begin() + i, words.end());
            break;
        }
        auto jin = joins.find(i);
        if (jin != joins.end()) {
            for (auto& j : jin->second) {
                out.push_back((2u << 16) | OpLabel);
                out.push_back(j.id);
                out.push_back((2u << 16) | OpBranch);
                out.push_back(j.target);
            }
        }
        auto ins = inserts.find(i);
        if (ins != inserts.end()) {
            out.push_back((3u << 16) | OpSelectionMerge);
            out.push_back(ins->second);
            out.push_back(SelectionControlNone);
        }
        out.insert(out.end(), words.begin() + i, words.begin() + i + wc);
        i += wc;
    }
    words.swap(out);
    words[3] = next_id;
    int minted = 0;
    for (auto& kv : joins)
        minted += (int)kv.second.size();
    return (int)inserts.size() + minted;
}


static int add_uniform_memory_semantics (std::vector<uint32_t>& words)
{
    enum : uint32_t {
        OpTypeInt               = 21,
        OpConstant              = 43,
        OpFunction              = 54,
        OpMemoryBarrier         = 224,
        OpControlBarrier        = 225,
        OpAtomicLoad            = 227,
        OpAtomicStore           = 228,
        OpAtomicExchange        = 229,
        OpAtomicXor            = 241,
        OpAtomicCompareExchange = 243,
        UniformMemory           = 64,
    };
    if (words.size() < 6)
        return 0;

    uint32_t int32_type = 0;
    std::set<uint32_t> wide_types;               // 64-bit integer types, by id
    std::map<uint32_t, uint32_t> value_of;       // constant id -> its low word
    std::map<uint32_t, uint32_t> id_of_u32;      // value -> 32-bit constant id
    for (size_t i = 5; i < words.size();) {
        uint32_t wc = words[i] >> 16, op = words[i] & 0xffffu;
        if (!wc || i + wc > words.size())
            break;
        if (op == OpTypeInt && i + 2 < words.size()) {
            if (words[i + 2] == 32 && !int32_type)
                int32_type = words[i + 1];
            else if (words[i + 2] == 64)
                wide_types.insert(words[i + 1]);
        } else if (op == OpConstant && i + 3 < words.size()) {
            value_of[words[i + 2]] = words[i + 3];
            if (int32_type && words[i + 1] == int32_type)
                id_of_u32[words[i + 3]] = words[i + 2];
        }
        i += wc;
    }
    if (!int32_type)
        return 0;

    std::vector<uint32_t> pending;   // freshly minted 32-bit OpConstant instructions
    uint32_t next_id = words[3];
    auto ensure_u32 = [&](uint32_t v) -> uint32_t {
        auto have = id_of_u32.find(v);
        if (have != id_of_u32.end())
            return have->second;
        uint32_t id = next_id++;
        pending.push_back((4u << 16) | OpConstant);
        pending.push_back(int32_type);
        pending.push_back(id);
        pending.push_back(v);
        id_of_u32[v] = id;
        return id;
    };

    int n = 0;
    for (size_t i = 5; i < words.size();) {
        uint32_t wc = words[i] >> 16, op = words[i] & 0xffffu;
        if (!wc || i + wc > words.size())
            break;
        size_t sem = 0, scope = 0;
        if (op == OpMemoryBarrier) {
            scope = i + 1;
            sem   = i + 2;
        } else if (op == OpControlBarrier) {
            scope = i + 2;          // execution scope is i+1; memory scope i+2
            sem   = i + 3;
        } else if (op == OpAtomicStore) {
            scope = i + 2;
            sem   = i + 3;
        } else if (op == OpAtomicLoad) {
            scope = i + 4;
            sem   = i + 5;
        } else if (op >= OpAtomicExchange && op <= OpAtomicXor) {
            scope = i + 4;
            sem   = i + 5;
        } else if (op == OpAtomicCompareExchange) {
            scope = i + 4;
            sem   = i + 5;          // the "equal" semantics; "unequal" is i+6
        }
        auto retype = [&](size_t at, uint32_t extra) {
            auto it = value_of.find(words[at]);
            if (it == value_of.end())
                return false;
            uint32_t id = ensure_u32(it->second | extra);
            if (id != words[at]) {
                words[at] = id;
                ++n;
            }
            return true;
        };
        if (sem) {
            retype(sem, UniformMemory);
            if (op == OpAtomicCompareExchange && sem + 1 < words.size())
                retype(sem + 1, UniformMemory);
        }
        if (scope)              // a 32-bit scope is required just like the semantics
            retype(scope, 0);
        i += wc;
    }

    if (!pending.empty()) {
        size_t insert_at = words.size();
        for (size_t i = 5; i < words.size();) {
            uint32_t wc = words[i] >> 16, op = words[i] & 0xffffu;
            if (!wc || i + wc > words.size())
                break;
            if (op == OpFunction) {
                insert_at = i;
                break;
            }
            i += wc;
        }
        words.insert(words.begin() + insert_at, pending.begin(), pending.end());
        words[3] = next_id;
    }
    return n;
}


/// Vulkan requires every access through a physical pointer to carry an
/// `Aligned` memory operand (VUID-StandaloneSpirv-PhysicalStorageBuffer64-04708),
/// and the backend does not emit one: LLVM's per-instruction `align` is dropped
/// on the way to OpLoad/OpStore.  The operand has to be at least the largest
/// scalar the access touches (VUID ...-06314), so the size of the accessed type
/// is resolved from the module's own type declarations.
static int add_aligned_memory_operands (std::vector<uint32_t>& words)
{
    enum : uint32_t {
        OpLoad      = 61,
        OpStore     = 62,
        OpTypeInt   = 21,
        OpTypeFloat = 22,
        OpTypeVector = 23,
        OpTypeArray = 28,
        OpTypePointer = 32,
        OpTypeStruct = 30,
        AlignedLiteral = 2,
    };
    if (words.size() < 6)
        return 0;

    struct TypeInfo {
        uint32_t op = 0;
        std::vector<uint32_t> operands;
    };
    std::map<uint32_t, TypeInfo> types;
    std::map<uint32_t, uint32_t> value_type;  // any id -> its result type
    std::vector<size_t> starts;
    std::vector<uint32_t> ops;
    std::vector<uint32_t> wcs;

    for (size_t i = 5; i < words.size();) {
        uint32_t wc = words[i] >> 16, op = words[i] & 0xffffu;
        if (!wc || i + wc > words.size())
            break;
        if (op >= OpTypeInt && op <= OpTypePointer) {
            TypeInfo ti;
            ti.op = op;
            for (size_t k = i + 2; k < i + wc; ++k)
                ti.operands.push_back(words[k]);
            types[words[i + 1]] = ti;
        } else if (op != OpStore && wc >= 3) {
            // Every instruction that carries a result type spells it first,
            // followed by its result id.
            value_type[words[i + 2]] = words[i + 1];
        }
        starts.push_back(i);
        ops.push_back(op);
        wcs.push_back(wc);
        i += wc;
    }

    // Largest scalar (in bytes) a type is made of.
    std::function<int(uint32_t, int)> scalar_bytes = [&](uint32_t id, int depth) {
        if (depth > 8)
            return 4;
        auto it = types.find(id);
        if (it == types.end() || it->second.operands.empty())
            return 4;
        auto& ti = it->second;
        switch (ti.op) {
        case OpTypeInt:
        case OpTypeFloat: {
            int bits = (int)ti.operands[0];
            int bytes = bits / 8;
            return bytes < 1 ? 1 : (bytes > 8 ? 8 : bytes);
        }
        case OpTypeVector:
        case OpTypeArray:
            return scalar_bytes(ti.operands[0], depth + 1);
        case OpTypePointer:
            return 8;
        case OpTypeStruct: {
            int m = 4;
            for (auto m_id : ti.operands)
                m = std::max(m, scalar_bytes(m_id, depth + 1));
            return m;
        }
        default:
            return 4;
        }
    };

    std::vector<uint32_t> out;
    out.reserve(words.size() + 64);
    out.insert(out.end(), words.begin(), words.begin() + 5);

    int n = 0;
    for (size_t k = 0; k < starts.size(); ++k) {
        size_t i    = starts[k];
        uint32_t op = ops[k], wc = wcs[k];
        if (op == OpLoad || op == OpStore) {
            uint32_t typed = 0;
            if (op == OpLoad)
                typed = words[i + 1];
            else {
                auto vt = value_type.find(words[i + 2]);
                if (vt != value_type.end())
                    typed = vt->second;
            }
            int align = typed ? scalar_bytes(typed, 0) : 4;
            uint32_t nwc = wc + 2;
            out.push_back((nwc << 16) | op);
            out.insert(out.end(), words.begin() + i + 1, words.begin() + i + wc);
            out.push_back(AlignedLiteral);
            out.push_back((uint32_t)align);
            ++n;
            continue;
        }
        out.insert(out.end(), words.begin() + i, words.begin() + i + wc);
    }
    words.swap(out);
    return n;
}


/// SPIR-V forbids a null constant of the physical-storage-buffer class
/// ("OpConstantNull Result Type ... cannot have a null value"), and the backend
/// emits one for the `ptr addrspace(14) null` every `if (p)` test in the device
/// runtime used to fold to.  The IR side spells the nulls it *uses* as
/// `OpConvertUToPtr 0` instead (vulkan_legalize.cpp), which leaves only dead
/// definitions behind; rewriting those to `OpUndef` keeps the rest of the
/// module's ids untouched, which erasing the words would not.
static int neutralise_null_constants (std::vector<uint32_t>& words)
{
    enum : uint32_t {
        OpConstantNull = 46,
        OpUndef        = 1,
        OpTypePointer  = 32,
        PhysicalStorageBufferEXT = 5349,
    };
    if (words.size() < 6)
        return 0;

    std::set<uint32_t> null_types;  // OpTypePointer results in that class
    int n = 0;
    for (size_t i = 5; i < words.size();) {
        uint32_t wc = words[i] >> 16, op = words[i] & 0xffffu;
        if (!wc || i + wc > words.size())
            break;
        if (op == OpTypePointer) {
            // OpTypePointer: {op, result id, storage class, pointee}
            if (i + 2 < words.size() && words[i + 2] == PhysicalStorageBufferEXT)
                null_types.insert(words[i + 1]);
        } else if (op == OpConstantNull && i + 1 < words.size()
                   && null_types.count(words[i + 1])) {
            words[i] = (3u << 16) | OpUndef;
            ++n;
        }
        i += wc;
    }
    return n;
}


static int declare_vulkan_capabilities (std::vector<uint32_t>& words)
{
    enum : uint32_t {
        OpCapability              = 17,
        OpExtension               = 10,
        PhysicalStorageBuffer     = 5347,
        VariablePointersStorageBuffer = 4441,
        VariablePointers          = 4442,
    };
    if (words.size() < 6)
        return 0;

    static const char* kExtensions[] = { "SPV_KHR_physical_storage_buffer" };
    static const uint32_t kCaps[] = { PhysicalStorageBuffer,
                                      VariablePointersStorageBuffer };

    // What is already there.
    std::set<uint32_t> caps;
    std::set<std::string> exts;
    size_t last_cap_end = 5;
    for (size_t i = 5; i < words.size();) {
        uint32_t wc = words[i] >> 16;
        uint32_t op = words[i] & 0xffffu;
        if (wc == 0 || i + wc > words.size())
            break;
        if (op == OpCapability && wc == 2) {
            caps.insert(words[i + 1]);
            last_cap_end = i + wc;
        } else if (op == OpExtension) {
            std::string s;
            for (size_t k = 1; k < wc; ++k) {
                const char* p = reinterpret_cast<const char*>(&words[i + k]);
                for (int b = 0; b < 4 && p[b]; ++b)
                    s.push_back(p[b]);
            }
            exts.insert(s);
            last_cap_end = i + wc;
        }
        i += wc;
    }

    std::vector<uint32_t> insert;
    for (uint32_t c : kCaps)
        if (!caps.count(c)) {
            insert.push_back((2u << 16) | OpCapability);
            insert.push_back(c);
        }
    for (const char* e : kExtensions)
        if (!exts.count(e)) {
            size_t len = std::strlen(e) + 1;
            uint32_t wcount = (uint32_t)((len + 3) / 4);
            insert.push_back(((wcount + 1) << 16) | OpExtension);
            std::vector<char> buf(wcount * 4, 0);
            std::memcpy(buf.data(), e, len);
            for (uint32_t k = 0; k < wcount; ++k) {
                uint32_t w = 0;
                std::memcpy(&w, buf.data() + k * 4, 4);
                insert.push_back(w);
            }
        }
    if (insert.empty())
        return 0;

    std::vector<uint32_t> out;
    out.reserve(words.size() + insert.size());
    out.insert(out.end(), words.begin(), words.begin() + last_cap_end);
    out.insert(out.end(), insert.begin(), insert.end());
    out.insert(out.end(), words.begin() + last_cap_end, words.end());
    words.swap(out);
    return (int)insert.size();
}


/// Two marks the backend leaves behind are refused by Vulkan, and neither can
/// be turned off through the IR because they are produced while lowering:
///
///   * `OpCapability Addresses` and `OpInBoundsPtrAccessChain` -- the inbounds
///     form appears inside the helpers the backend synthesises to emulate
///     `llvm.memset`, not in the module's own GEPs (those are stripped before
///     codegen);
///   * `OpCapability Linkage` and `OpDecorate ... LinkageAttributes Export`
///     for those same helpers, which are internal functions once the module is
///     linked as a whole.
///
/// So the capability list is trimmed here, the exported decorations dropped,
/// and the inbounds chain rewritten to the plain form -- "in bounds" is a
/// promise about arena offsets that was never true to begin with.  The operand
/// layout of the two chains is identical, which is why the opcode swap is
/// enough.
static int strip_vulkan_forbidden_capabilities (std::vector<uint32_t>& words)
{
    enum : uint32_t {
        OpCapability               = 17,
        OpPtrAccessChain           = 67,
        OpInBoundsPtrAccessChain   = 70,
        OpDecorate                 = 71,
        CapAddresses               = 4,
        CapLinkage                 = 5,
        DecorationLinkageAttributes = 41,
    };

    if (words.size() < 5 || words[0] != 0x07230203u)
        return 0;

    std::vector<uint32_t> out;
    out.reserve(words.size());
    out.insert(out.end(), words.begin(), words.begin() + 5);

    int n = 0;
    size_t i = 5;
    while (i < words.size()) {
        uint32_t w0 = words[i];
        uint32_t wc = w0 >> 16;
        uint32_t op = w0 & 0xffffu;
        if (wc == 0 || i + wc > words.size()) {  // malformed: keep the rest
            out.insert(out.end(), words.begin() + i, words.end());
            break;
        }
        bool drop = false;
        if (op == OpCapability && wc >= 2
            && (words[i + 1] == CapAddresses || words[i + 1] == CapLinkage))
            drop = true;
        else if (op == OpDecorate && wc >= 3
                 && words[i + 2] == DecorationLinkageAttributes)
            drop = true;

        if (drop) {
            ++n;
        } else if (op == OpInBoundsPtrAccessChain) {
            out.push_back((wc << 16) | OpPtrAccessChain);
            out.insert(out.end(), words.begin() + i + 1, words.begin() + i + wc);
            ++n;
        } else {
            out.insert(out.end(), words.begin() + i, words.begin() + i + wc);
        }
        i += wc;
    }
    if (n)
        words.swap(out);
    return n;
}


/// `OpPtrAccessChain` brings two requirements the backend cannot meet for this
/// module: the *pointer type* of its Base has to carry an `ArrayStride`
/// (SPIRV-Tools validate_memory.cpp looks the decoration up on the Base's type,
/// not on its pointee), and the Element operand is taken in units of that
/// stride.  The device code addresses the arena byte-wise, so a chain whose
/// Base points at a scalar arrives here as "Base + N bytes" with no array type
/// anywhere the backend could decorate on its own.
///
/// So the missing decoration is added here, with the only stride that keeps the
/// instruction meaning what the IR said: the size of the pointee.  A chain that
/// really walks a `[4 x uchar]` gets 4, a chain on `uint` gets 4, and the
/// byte-wise ones get 1.  Only the pointer types actually used as a Base are
/// touched, so no other instruction changes meaning.
static int decorate_ptr_access_chain_strides (std::vector<uint32_t>& words)
{
    enum : uint32_t {
        OpTypeInt               = 21,
        OpTypeFloat             = 22,
        OpTypeVector            = 23,
        OpTypeArray             = 28,
        OpTypeRuntimeArray      = 29,
        OpTypeStruct            = 30,
        OpTypePointer           = 32,
        OpConstant              = 43,
        OpPtrAccessChain        = 67,
        OpDecorate              = 71,
        OpMemberDecorate        = 72,
        DecorationArrayStride   = 6,
        DecorationOffset        = 35,
    };

    if (words.size() < 6 || words[0] != 0x07230203u)
        return 0;

    std::map<uint32_t, std::vector<uint32_t>> type_def;  // id -> full instruction
    std::map<uint32_t, int64_t> int_const;               // id -> value
    std::map<uint32_t, uint32_t> value_type;             // value id -> type id
    std::map<std::pair<uint32_t, uint32_t>, int64_t> member_off;  // (struct, member)
    std::set<uint32_t> already_strided;

    for (size_t i = 5; i < words.size();) {
        uint32_t wc = words[i] >> 16, op = words[i] & 0xffffu;
        if (!wc || i + wc > words.size())
            break;
        if (op >= OpTypeInt && op <= OpTypePointer)
            type_def[words[i + 1]]
                = std::vector<uint32_t>(words.begin() + i, words.begin() + i + wc);
        else if (op == OpConstant && wc >= 4)
            int_const[words[i + 2]] = (int64_t)words[i + 3];
        else if (op == OpMemberDecorate && wc == 5 && words[i + 3] == DecorationOffset)
            member_off[{ words[i + 1], words[i + 2] }] = (int64_t)words[i + 4];
        else if (op == OpDecorate && wc == 4 && words[i + 2] == DecorationArrayStride)
            already_strided.insert(words[i + 1]);
        i += wc;
    }

    // Which pointer types the chains actually use, and what each value's type
    // is.  A result id that is itself a type definition is not a value, which
    // is the only test needed to keep OpTypeXXX out of the map.
    std::set<uint32_t> base_ptr_types;
    for (size_t i = 5; i < words.size();) {
        uint32_t wc = words[i] >> 16, op = words[i] & 0xffffu;
        if (!wc || i + wc > words.size())
            break;
        if (wc >= 3 && type_def.count(words[i + 1]) && !type_def.count(words[i + 2]))
            value_type[words[i + 2]] = words[i + 1];
        i += wc;
    }
    for (size_t i = 5; i < words.size();) {
        uint32_t wc = words[i] >> 16, op = words[i] & 0xffffu;
        if (!wc || i + wc > words.size())
            break;
        if (op == OpPtrAccessChain && wc >= 5) {
            auto it = value_type.find(words[i + 3]);
            if (it != value_type.end())
                base_ptr_types.insert(it->second);
        }
        i += wc;
    }

    // Size of a type in bytes, -1 when it is not statically known (a runtime
    // array).  Structs are measured from the offsets the backend already
    // decorated them with (OpMemberDecorate Offset), so their size is exactly
    // the extent the module itself uses; the result is rounded up to the 16-byte
    // alignment a storage-buffer struct is laid out with.
    std::map<uint32_t, int64_t> size_cache;
    std::function<int64_t(uint32_t, int)> size_of
        = [&](uint32_t id, int depth) -> int64_t {
        if (depth > 8)
            return -1;
        auto cached = size_cache.find(id);
        if (cached != size_cache.end())
            return cached->second;
        auto td = type_def.find(id);
        if (td == type_def.end())
            return -1;
        const std::vector<uint32_t>& t = td->second;
        int64_t result = -1;
        switch (t[0] & 0xffffu) {
        case OpTypeInt:
        case OpTypeFloat:
            result = (int64_t)(t[2] / 8);
            break;
        case OpTypeVector: {
            int64_t comp = size_of(t[2], depth + 1);
            result = comp > 0 ? comp * (int64_t)t[3] : -1;
            break;
        }
        case OpTypeArray: {
            int64_t elem = size_of(t[2], depth + 1);
            auto len = int_const.find(t[3]);
            result = (elem > 0 && len != int_const.end())
                         ? elem * len->second
                         : -1;
            break;
        }
        case OpTypeStruct: {
            int64_t end = 0;
            bool ok    = true;
            for (size_t k = 2; k < t.size(); ++k) {
                int64_t off = [&]() -> int64_t {
                    auto mo = member_off.find({ id, (uint32_t)(k - 2) });
                    return mo == member_off.end() ? -1 : mo->second;
                }();
                int64_t sz = size_of(t[k], depth + 1);
                if (off < 0 || sz < 0) {
                    ok = false;
                    break;
                }
                end = std::max(end, off + sz);
            }
            result = ok ? ((end + 15) & ~(int64_t)15) : -1;
            break;
        }
        default:
            result = -1;  // runtime array, opaque
            break;
        }
        size_cache[id] = result;
        return result;
    };

    std::set<std::pair<uint32_t, uint32_t>> decorate;  // (pointer type, stride)
    for (uint32_t pt : base_ptr_types) {
        if (already_strided.count(pt))
            continue;
        auto td = type_def.find(pt);
        if (td == type_def.end() || (td->second[0] & 0xffffu) != OpTypePointer)
            continue;
        int64_t size = size_of(td->second[3], 0);  // pointee
        if (size > 0)
            decorate.insert({ pt, (uint32_t)size });
    }
    if (decorate.empty())
        return 0;

    // Decorate instructions belong in the annotation section, which ends where
    // the first type/constant/variable instruction begins.
    size_t insert_at = words.size();
    for (size_t i = 5; i < words.size();) {
        uint32_t wc = words[i] >> 16, op = words[i] & 0xffffu;
        if (!wc || i + wc > words.size())
            break;
        bool annotation = (op == 2 || op == 3 || op == 4 || op == 5 || op == 6
                           || op == 7 || op == 10 || op == 11 || op == 14
                           || op == 15 || op == 16 || op == 17 || (op >= 71 && op <= 75)
                           || op == 330 || op == 331 || op == 332);
        if (!annotation) {
            insert_at = i;
            break;
        }
        i += wc;
    }
    if (insert_at >= words.size())
        insert_at = 5;  // nothing but annotations: decorate right after the header

    std::vector<uint32_t> insert;
    for (auto& d : decorate) {
        insert.push_back((4u << 16) | OpDecorate);
        insert.push_back(d.first);
        insert.push_back(DecorationArrayStride);
        insert.push_back(d.second);
    }

    std::vector<uint32_t> out;
    out.reserve(words.size() + insert.size());
    out.insert(out.end(), words.begin(), words.begin() + insert_at);
    out.insert(out.end(), insert.begin(), insert.end());
    out.insert(out.end(), words.begin() + insert_at, words.end());
    words.swap(out);
    return (int)decorate.size();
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

    // A Vulkan module has no CrossWorkgroup storage class, so clspv's address
    // space 1 is translated before anything else looks at the module.  The
    // string is kept alive for the lifetime of the buffer view.
    std::string shaped_ir
        = vulkan_llvm_spirv_active() ? storage_buffer_address_space(ir_text)
                                     : std::string();
    const std::string& ir
        = shaped_ir.empty() ? ir_text : shaped_ir;

    if (const char* dump = getenv("OSL_VULKAN_DUMP_SHAPED_IR")) {
        std::error_code ec;
        llvm::raw_fd_ostream dump_os(dump, ec, llvm::sys::fs::OF_Text);
        if (!ec)
            dump_os << ir;
    }

    std::unique_ptr<llvm::MemoryBuffer> buf = llvm::MemoryBuffer::getMemBuffer(
        ir, "vulkan-device.ll", /*RequiresNullTerminator=*/false);
    llvm::LLVMContext ctx;
    llvm::SMDiagnostic diag;
    std::unique_ptr<llvm::Module> M = llvm::parseIR(
        buf->getMemBufferRef(), diag, ctx);
    if (!M) {
        // The line number is the only way to tell which of the two views of the
        // buffer the parser is objecting to; the message alone names a value
        // number that means nothing outside this module.
        out_log = "IR parse failed: " + diag.getMessage().str() + " (line "
                  + std::to_string(diag.getLineNo()) + ")";
        return false;
    }

    const std::string triple
        = out_triple.empty() ? std::string(kDefaultTriple) : out_triple;
    if (const char* dump = getenv("OSL_VULKAN_LLVM_SPIRV_DUMP_IR_RAW")) {
        std::error_code ec;
        llvm::raw_fd_ostream dump_os(dump, ec, llvm::sys::fs::OF_Text);
        if (!ec)
            M->print(dump_os, nullptr);
    }
    // "spirv64-vulkan1.4-compute" does not parse as a Vulkan triple on its own:
    // with three components the parser reads it as vendor="vulkan1.4",
    // OS="compute", so `Triple::getOS()` is Unknown and the backend decides it
    // is not compiling a shader.  That quietly disables the whole Vulkan half of
    // its pipeline (LoopSimplify, RegToMem, the CFG structurizer), which is why
    // the emitted module had no OpSelectionMerge at all.  llc normalizes the
    // triple before building the target machine; do the same here.
    const llvm::Triple TT(llvm::Triple::normalize(triple));
#if OSL_LLVM_VERSION < 210
    M->setTargetTriple(TT.getTriple());
#else
    M->setTargetTriple(TT);
#endif

    // In the shader environment the backend refuses to lower an entry point
    // without "hlsl.shader", and it takes the local size from
    // "hlsl.numthreads" rather than the OpenCL metadata the module builder
    // emits for clspv.
    //
    // The ABI shaping runs first: it is the last point where the combined
    // module exists as a whole, and the entry points have to lose their
    // argument before they are marked up as shaders.
    {
        std::string legal_log;
        if (!vulkan_legalize_final_device_module(*M, legal_log)) {
            out_log = "device IR shaping failed: " + legal_log;
            return false;
        }
        if (!legal_log.empty())
            out_log += legal_log;
    }
    if (const char* dump = getenv("OSL_VULKAN_LLVM_SPIRV_DUMP_IR_PRE")) {
        std::error_code ec;
        llvm::raw_fd_ostream dump_os(dump, ec, llvm::sys::fs::OF_Text);
        if (!ec)
            M->print(dump_os, nullptr);
    }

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

    // A `switch` is the one construct the structurizer cannot always describe:
    // when a case's exit edge is also a loop's back edge, it builds a single
    // exit node and then branches back into it, which Vulkan rejects --
    // spirv-val says "back-edges can only be formed between a block and a loop
    // header", and the driver compiles the wreckage anyway, which is where the
    // grey frames and the lost devices came from.  Lowering every switch to a
    // compare chain first leaves the structurizer with nothing but diamonds and
    // loops, and the two closures a material picks per sample cost a handful of
    // compares.  Set `_NO_LOWER_SWITCH` to get the old shape back for an A/B.
    if (!getenv("OSL_VULKAN_LLVM_NO_LOWER_SWITCH")) {
        llvm::PassBuilder PB(M->getContext(), TM.get());
        llvm::LoopAnalysisManager LAM;
        llvm::FunctionAnalysisManager FAM;
        llvm::CGSCCAnalysisManager CGAM;
        llvm::ModuleAnalysisManager MAM;
        PB.registerModuleAnalyses(MAM);
        PB.registerCGSCCAnalyses(CGAM);
        PB.registerFunctionAnalyses(FAM);
        PB.registerLoopAnalyses(LAM);
        PB.crossRegisterProxies(LAM, FAM, CGAM, MAM);
        for (llvm::Function& F : *M) {
            if (F.isDeclaration())
                continue;
            llvm::LowerSwitchPass ls_pass;
            ls_pass.run(F, FAM);
        }
    }

    // A SPIR-V loop has exactly one merge block, so every edge that leaves a
    // loop has to come out of the same place.  OSL lowers a shader body as
    // nested state machines whose arms jump straight into an enclosing loop's
    // latch; StructurizeCFG cannot invent a single exit for that, and what it
    // does instead is either nothing (the backend then crashes on the
    // unstructured CFG) or control flow that never leaves the loop.  UnifyLoopExits
    // redirects every exiting edge to one dedicated block that switches on the
    // exit reason, which is the shape SPIR-V asks for, and it costs one branch
    // per loop exit rather than a state round-trip per block.
    if (!getenv("OSL_VULKAN_LLVM_NO_UNIFY_EXITS")) {
        llvm::PassBuilder PB(M->getContext(), TM.get());
        llvm::LoopAnalysisManager LAM;
        llvm::FunctionAnalysisManager FAM;
        llvm::CGSCCAnalysisManager CGAM;
        llvm::ModuleAnalysisManager MAM;
        PB.registerModuleAnalyses(MAM);
        PB.registerCGSCCAnalyses(CGAM);
        PB.registerFunctionAnalyses(FAM);
        PB.registerLoopAnalyses(LAM);
        PB.crossRegisterProxies(LAM, FAM, CGAM, MAM);
        for (llvm::Function& F : *M) {
            if (F.isDeclaration())
                continue;
            // UnifyLoopExits only accepts a loop in LoopSimplify form.
            llvm::LoopSimplifyPass ls_pass;
            ls_pass.run(F, FAM);
            llvm::UnifyLoopExitsPass ule_pass;
            ule_pass.run(F, FAM);
        }
    }

    // The SPIR-V structurizer only merges a branch when the CFG around it is
    // already in the shape it expects, and silently leaves the rest bare, which
    // Vulkan rejects ("Selection must be structured").  StructurizeCFG turns every
    // function into single-entry/single-exit region trees, which is exactly the
    // invariant the backend wants.
    //
    // It is on by default because it is what lets a function keep its own
    // control flow: without it the only alternative is flatten_to_dispatcher(),
    // and a dispatcher on the traversal costs 60x (measured on render-cornell).
    // `OSL_VULKAN_LLVM_STRUCTURIZE_CFG=0` turns it back off.
    const char* scfg_env = getenv("OSL_VULKAN_LLVM_STRUCTURIZE_CFG");
    if (!scfg_env || atoi(scfg_env) != 0) {
        llvm::PassBuilder PB(M->getContext(), TM.get());
        llvm::LoopAnalysisManager LAM;
        llvm::FunctionAnalysisManager FAM;
        llvm::CGSCCAnalysisManager CGAM;
        llvm::ModuleAnalysisManager MAM;
        PB.registerModuleAnalyses(MAM);
        PB.registerCGSCCAnalyses(CGAM);
        PB.registerFunctionAnalyses(FAM);
        PB.registerLoopAnalyses(LAM);
        PB.crossRegisterProxies(LAM, FAM, CGAM, MAM);
        // A function whose constructs the legalizer described itself must not be
        // re-structured: the pass rewrites exactly the merges it was given, and
        // on a nested state machine its output is valid SPIR-V that computes the
        // wrong thing (a kept shader body renders 1 ULP off and then stops
        // making progress on some pixels).  `OSL_VULKAN_LLVM_NO_STRUCTURIZE_MATCH`
        // names those functions by substring, comma separated.
        std::string no_struct;
        if (const char* l = getenv("OSL_VULKAN_LLVM_NO_STRUCTURIZE_MATCH"))
            no_struct = l;
        for (llvm::Function& F : *M) {
            if (F.isDeclaration())
                continue;
            if (!no_struct.empty()) {
                const std::string name = F.getName().str();
                bool hit = false;
                for (size_t pos = 0; pos <= no_struct.size();) {
                    size_t comma = no_struct.find(',', pos);
                    std::string pat = no_struct.substr(
                        pos, comma == std::string::npos ? std::string::npos
                                                        : comma - pos);
                    if (!pat.empty() && name.find(pat) != std::string::npos) {
                        hit = true;
                        break;
                    }
                    if (comma == std::string::npos)
                        break;
                    pos = comma + 1;
                }
                if (hit) {
                    if (getenv("OSL_VULKAN_LLVM_SPIRV_TRACE"))
                        fprintf(stderr, "[vulkan-llvm] keep own structure: %s\n",
                                name.c_str());
                    continue;
                }
            }
            llvm::StructurizeCFGPass scfg_pass;
            scfg_pass.run(F, FAM);
        }
    }

    // StructurizeCFG splits edges and invents phi nodes to join them, and the
    // incoming value it gives an edge it just created is `undef` -- the very
    // thing define_undef_operands() cleaned up before this pass ran.  A phi that
    // feeds a loop's exit test then reads whatever the register happened to
    // hold, which is how a kept shader body renders almost correctly and then
    // loops forever on the one pixel where the test came out wrong.
    // OSL_VULKAN_LLVM_KEEP_POST_UNDEF=1 turns this off to bisect it.
    if (!getenv("OSL_VULKAN_LLVM_KEEP_POST_UNDEF")) {
        size_t replaced = 0;
        for (llvm::Function& F : *M)
            for (llvm::BasicBlock& BB : F)
                for (llvm::Instruction& I : BB)
                    for (llvm::Use& U : I.operands()) {
                        llvm::Value* V = U.get();
                        if (!llvm::isa<llvm::UndefValue>(V)
                            && !llvm::isa<llvm::PoisonValue>(V))
                            continue;
                        llvm::Type* T = V->getType();
                        if (!T->isVoidTy() && T->isSized()) {
                            U.set(llvm::Constant::getNullValue(T));
                            ++replaced;
                        }
                    }
        if (replaced && getenv("OSL_VULKAN_LLVM_SPIRV_TRACE"))
            fprintf(stderr,
                    "[vulkan-llvm] defined %zu undef/poison operand(s) after "
                    "structuring\n",
                    replaced);
    }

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
    if (vulkan_llvm_spirv_active()) {
        int fixed = strip_vulkan_forbidden_capabilities(out_spirv);
        fixed += drop_constant_storage_pool_variables(out_spirv);
        fixed += declare_vulkan_capabilities(out_spirv);
        fixed += decorate_ptr_access_chain_strides(out_spirv);
        fixed += neutralise_null_constants(out_spirv);
        fixed += add_aligned_memory_operands(out_spirv);
        fixed += add_uniform_memory_semantics(out_spirv);
        fixed += dedupe_execution_modes(out_spirv);
        // The merge patcher exists only for the case where the backend's CFG
        // structurizer does not run (see the triple normalisation above: when
        // the triple did not resolve to Vulkan, the whole shader half of the
        // pipeline was skipped and the module came out with 1374 conditional
        // branches and no merge instruction at all).  With the structurizer
        // active it emits the merges itself, and patching on top of that only
        // conflicts: it points a header at a block that is already some other
        // header's merge, which the validator rejects.
        if (getenv("OSL_VULKAN_LLVM_SPIRV_PATCH_MERGES"))
            fixed += add_selection_merges(out_spirv);
        if (fixed && getenv("OSL_VULKAN_LLVM_SPIRV_TRACE"))
            fprintf(stderr,
                    "[vulkan-llvm] capability fixups: %d instruction(s)\n", fixed);
    }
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
    if (const char* dumpspv = getenv("OSL_VULKAN_LLVM_SPIRV_DUMP_SPV")) {
        // The binary the driver actually gets, so `spirv-val` can be pointed
        // at the in-process result instead of at whatever `llc` would produce
        // from the dumped IR.
        std::error_code ec;
        llvm::raw_fd_ostream spv_os(dumpspv, ec, llvm::sys::fs::OF_None);
        if (!ec && !out_spirv.empty())
            spv_os.write(reinterpret_cast<const char*>(out_spirv.data()),
                         (std::streamsize)out_spirv.size() * 4);
    }
    return true;
}

}  // namespace pvt

OSL_NAMESPACE_END
