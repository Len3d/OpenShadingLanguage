# LLVM changes required by OSL's Vulkan SPIR-V backend

`llvm-vulkan-spirv.patch` contains every change this branch needs in LLVM in
order to emit Vulkan-flavor SPIR-V through LLVM's own backend
(`spirv64-vulkan1.4-compute`) instead of clspv.

* Base: `llvm/llvm-project` at `aab5db6ab0702d190dbf0f3f7407d87f570c44f6`
* Touches 7 files, `+941 / -9` lines, all inside the SPIR-V target
* Verified complete: of the 99 files under `llvm/lib/Target/SPIRV/` and
  `llvm/include/llvm/Support/SPIRV*.h`, exactly these 7 differ from that
  commit; no file is added or deleted
* `sha256(llvm-vulkan-spirv.patch) = 921862eb62def1c68ee45acb66d44b3d1d340a4e86964a7ada9a9c7f09b18ee3`

## Applying

From the llvm-project root (the patch paths carry the `llvm/` component):

```sh
git apply -p1 llvm-vulkan-spirv.patch      # or: patch -p1 < llvm-vulkan-spirv.patch
```

It must go onto that exact commit; nearby revisions will have moved the
context. On Windows with `core.autocrlf=true`, add
`-c core.autocrlf=false`, otherwise the applied files come out with CRLF and
no longer match the sources the patch was generated from.

Then rebuild only what changed:

```sh
cmake --build <build-dir> --target llc
cmake --install <build-dir> --prefix <install-prefix>
```

`llvm-vulkan-spirv.patch` can also be applied partially. The structurizer work
is one self-contained file, so a build that only wants the addressing support
can drop it:

```sh
git apply -p1 --exclude='llvm/lib/Target/SPIRV/SPIRVStructurizer.cpp' llvm-vulkan-spirv.patch
```

## What each file changes, and what it unblocks

| File | Lines | Why |
|---|---|---|
| `include/llvm/Support/SPIRVAddrSpace.h` | +3 | Names address space 14 as `PhysicalStorageBuffer` so the rest of the target can refer to the buffer-device-address class instead of a magic number. |
| `SPIRVLegalizerInfo.cpp` | +6/−2 | Registers `p14` as a legal pointer type. Without it the legalizer has no rule for any `ptr addrspace(14)` operation and the module never reaches emission. |
| `SPIRVModuleAnalysis.cpp` | +23 | Makes `PhysicalStorageBufferAddressesEXT` an available capability in the Vulkan environment. Upstream only offers it when the extension was requested through the target-machine option; OSL emits the `OpExtension` line itself, so the capability has to be available unconditionally. Also adds `SPIRV_REQ_TRACE`, which prints the capability/extension/version a module is missing — the reason a Vulkan module was being rejected used to be silent. |
| `SPIRVUtils.h` / `.cpp` | +8 / +30−6 | Maps `StorageClass::PhysicalStorageBufferEXT` to the LLVM address space, and adds `GetNodeRankRelaxed`: when a block's predecessors are not all placed yet, the block takes the rank of whichever ones are, so the partial order the structurizer imposes on blocks can still make progress instead of aborting the compile. |
| `SPIRVAsmPrinter.cpp` | +29/−1 | Moves `OpSelectionMerge` / `OpLoopMerge` back in front of the terminator in `emitFunctionBodyStart`. Address lowering can append index computations after the merge instruction was chosen, and the validator rejects a merge that is not immediately followed by the branch (`OpSelectionMerge must immediately precede either an OpBranchConditional or OpSwitch`). |
| `SPIRVStructurizer.cpp` | +842 | The structurizer work. Upstream's structurizer gives up on control flow that is legal in LLVM but not describable in SPIR-V (irreducible joins, merges shared by two constructs, cycles its own rewrites create). Six fix-up steps are added after the existing pipeline's step 8: (8.5) split two constructs that ended up sharing one merge block, (8.6) describe cycles the earlier steps created as loops, (8.7) re-attach a merge instruction in front of the branch that follows it, (8.8) give a switch back the merge the splitting took away, (8.9) settle dying selections, (8.10) shrink merges to the point where the arms actually reconverge — without which the emitted module validates but the branch targets are wrong for the shader's actual control flow. Each step has its own switch (`OSL_SPIRV_NO_LOOPMERGES`, `_NO_FIXMERGEBR`, `_NO_SELMERGES`, `_NO_DYING`, `_NO_SPLIT`, `_NO_SHRINK`, `_NO_EXTRA`) and the whole stage can be traced (`OSL_SPIRV_STRUCT_TRACE`) or dumped (`OSL_SPIRV_DUMP_STRUCT`). |

## Runtime requirement

The module uses `PhysicalStorageBufferAddresses` + `VariablePointersStorageBuffer`
with the GLSL450 memory model, so the target machine must be told that the
extension is allowed before it is built:

```
-spirv-ext=+SPV_KHR_physical_storage_buffer
```

OSL passes this itself (see `vulkan_spirv_llvm.cpp`); a bare `llc` invocation
on a module from this backend otherwise fails with "Unable to meet SPIR-V
requirements".

## How this was checked

* Applied to pristine copies of the 7 files taken from the base commit, the
  result is byte-identical to the sources the working `llc` was built from
  (`git -c core.autocrlf=false apply`, then SHA-256 compared per file).
* With this `llc`, the OSL branch's `render-cornell` passes the upstream test
  suite thresholds at `-r 128 128 -aa 4` (idiff `failthresh=0.01`,
  `failpercent=1`, `hardfail=0.012`, `allowfailures=2`), and every module it
  emits validates against `spirv-val --target-env vulkan1.2`.

## Caveats

This is a bring-up patch set, not an upstream-quality contribution: the
structurizer steps are reactive fix-ups over the existing pipeline rather than a
rewrite of it, and the `SPIRV_REQ_TRACE` / `OSL_SPIRV_*` switches are debug
aids. Splitting it into "BDA addressing" (the six non-structurizer files) and
"structurizer" for separate review is the obvious next step if any of it is to
be proposed upstream.
