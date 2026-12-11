// Copyright Contributors to the Open Shading Language project.
// SPDX-License-Identifier: BSD-3-Clause
// https://github.com/AcademySoftwareFoundation/OpenShadingLanguage

#pragma once

// Device-side ABI for the Vulkan flavor of the SPIR-V backend.
//
// This header is deliberately SELF-CONTAINED: it includes nothing at all, so
// that the exact same declarations can be compiled twice --
//   * by MSVC, together with the real OSL headers, where
//     vulkan_abi_check.cpp static_asserts every offset against
//     OSL::ShaderGlobals;
//   * by `clang -target spirv64 -emit-llvm`, as part of the device runtime
//     (clspv's target has no C++ standard library, so pulling in
//     <OSL/oslcfg.h> from a device translation unit fails at <cstring>).
//
// Keeping one declaration instead of two copies means the only thing that has
// to be *proven* is that it matches OSL's host layout -- which the static
// asserts do at every build.
//
// -----------------------------------------------------------------------------
// Buffer layout (one storage buffer, std430, per dispatch)
// -----------------------------------------------------------------------------
//
//   byte 0                                  : ShadeBlock[0]
//   byte kShadeBlockStride                  : ShadeBlock[1]
//   ...
//
//   struct ShadeBlock {
//       ShaderGlobals sg;             // offsets identical to OSL::ShaderGlobals
//       char          closure_pool[kClosurePoolSize];   // bump allocator
//   };
//
// One ShadeBlock per invocation: `sg` is filled in by the host before dispatch
// (u/v/N/P/... plus surfacearea), `sg.renderstate` points at `closure_pool`,
// `sg.Ci` starts out null and the shader stores its resulting closure chain
// pointer straight into it.  Both of those are exactly what the CUDA/OptiX
// flavor does (see src/testrender/cuda/optix_raytracer.cu:sg.renderstate =
// &closure_pool[0]) -- and `sg.Ci` being a plain pointer field, not a pointer
// to storage, is what the compiled layer code assumes: the group IR contains
// `store ptr %closure, ptr %sg_plus_288`, and 288 is the offset of `Ci`.
//
// `userdata` / `output` are passed as NULL, matching the OptiX flavor: the
// optimizer proves both dead (`nocapture readnone`) for every group in this
// backend, so there is nothing to point them at.  `groupdata` is *not* null --
// it is the `groupdata` block at the tail of each invocation's ShadeBlock, see
// `kGroupDataOffset` -- and `interactive` is the group's arena parked in the
// frame buffer (see `FrameParams::iparam_offset`).

namespace osl_vk_abi {

/// Closure families a group's shaders can produce, as a compile-time bit set.
/// The device kernels are instantiated per set (`osl_vk_wave_shade<n>_<tag>`),
/// and the module builder reads the same bits off the group IR before choosing
/// the kernel, so both sides have to agree on the numbering: it lives here
/// rather than in vulkan_render.cpp for exactly that reason.
static const unsigned kClosureSetBG    = 1u << 0;  // background / emission
static const unsigned kClosureSetDiff  = 1u << 1;  // diffuse
static const unsigned kClosureSetWard  = 1u << 2;  // ward
static const unsigned kClosureSetMF    = 1u << 3;  // microfacet
static const unsigned kClosureSetDelta = 1u << 4;  // mirror / refraction /
                                                   // transparent
static const unsigned kClosureSetPhong = 1u << 5;  // phong: glossy, one lobe
static const unsigned kClosureSetON    = 1u << 6;  // oren_nayar: rough diffuse
static const unsigned kClosureSetMXC   = 1u << 7;  // MaterialX conductor
                                                   // (conductor_bsdf: GGX)
static const unsigned kClosureSetMXD   = 1u << 8;  // MaterialX dielectric
                                                   // (dielectric_bsdf: GGX)
static const unsigned kClosureSetMedium = 1u << 9;  // a volume: medium_vdf /
                                                    // anisotropic_vdf, i.e. a
                                                    // medium stack on the path
// Every family, including the ones no instantiation is tagged for: a set with
// no entry of its own resolves to the `_all` body, which is instantiated with
// this value, so `if constexpr (CS & kClosureSetPhong)` is live there.
static const unsigned kClosureSetAll   = 1023u;

/// Medium stack sizing: `MediumStack::MaxEntries` (testrender/shading.h:711)
/// and the float count of one `MediumParams` entry -- sigma_t(3), sigma_s(3),
/// medium_g, refraction_ior, priority.  Both sides size the storage with these,
/// so they live here rather than in the kernel.
static const int kMediumMaxEntries = 8;
static const int kMediumStride     = 9;

/// Flattened closure components a material can contribute, and the storage of
/// one of them in the frame buffer (see `wf_ce_f` in FrameParams).
///
/// testrender's `CompositeBSDF` holds up to `MaxEntries` = 8 weighted lobes and
/// picks, samples and MIS-blends every one of them, so a layered MaterialX
/// material (`layer(top, layer(top, base))`) needs four slots where a matte or
/// glass material needs one or two.  The device used to keep exactly two.
///
/// One slot is `ClosureEntryVK` plus the pick probability
/// `CompositeBSDF::prepare` derives from it: 39 floats (w(3), N(3), eta, U(3),
/// xalpha, yalpha, exponent, sigma, ior(3), ext(3), refl_tint(3), refr_tint(3),
/// albedo(3), pick, and the SPI thin layer's thickness, prob_clamp, anisotropy
/// and sigma_t(3)) and 5 ints (id, refract, mode, backside, off).  The
/// `off` is the closure node's arena offset, which fits in an int because it is
/// relative to the ShadeBlock pool.
static const int kClosureSlots      = 8;
static const int kClosureSlotFloats = 39;
static const int kClosureSlotInts   = 5;

struct Vec3 {
    float x, y, z;
};

/// Device flavor of testrender's BVHNode (src/testrender/bvh.h), byte for
/// byte: six floats of bounds (x,y,z pairs as lo/hi) then the child index and
/// the primitive count.  A node with nprims != 0 is a leaf whose triangles are
/// `bvh_indices[child .. child+nprims)`; otherwise `child` is the index of the
/// first of two consecutive interior children.
struct BvhNodeVK {
    float bounds[6];
    unsigned child;
    unsigned nprims;
};

/// Device flavor of OSL::ShaderGlobals.
///
/// Field-for-field identical to src/include/OSL/shaderglobals.h, except that
/// `Ci` is carried as `void*` rather than `ClosureColor*` (same size and
/// alignment) so that this header stays free of OSL types.
struct ShaderGlobals {
    Vec3 P, dPdx, dPdy;
    Vec3 dPdz;

    Vec3 I, dIdx, dIdy;

    Vec3 N;

    Vec3 Ng;

    float u, dudx, dudy;
    float v, dvdx, dvdy;

    Vec3 dPdu, dPdv;

    float time;
    float dtime;
    Vec3 dPdtime;

    Vec3 Ps, dPsdx, dPsdy;

    void* renderstate;  ///< -> closure_pool of this block
    void* tracedata;
    void* objdata;

    void* context;              ///< stand-in for the host ShadingContext
    void* shadingStateUniform;

    int thread_index;
    int shade_index;

    void* renderer;

    void* object2common;  ///< TransformationPtr on the host side
    void* shader2common;  ///< TransformationPtr on the host side

    void* Ci;  ///< ClosureColor* on the host side; written by the shader

    float surfacearea;
    int raytype;
    int flipHandedness;
    int backfacing;
};

/// Bytes reserved per invocation for the closure bump allocator.
///
/// A single `emission()` or `diffuse(N)` closure is a ClosureComponent plus a
/// small parameter array; 256 B leaves room for a handful of them (closure
/// add/mul chains included) and keeps the per-invocation footprint small
/// enough that a full frame's blocks still fit in one buffer.
///
/// 256 B is not enough for the material library the testsuite actually uses:
/// `render-background`'s `ward` spheres hand the allocator 1492 refused
/// allocations on the very first bounce (the cursor saturates at 239 and every
/// later bump returns the front of the pool, so unrelated nodes share an
/// address and the walker follows a self-referential graph).  The pool is sized
/// from that measurement with room to spare.
static const int kClosurePoolSize = 1024;

/// Bytes reserved per invocation for the group's "group data" block.
///
/// OSL materialises a layer's parameter block in memory whenever the block
/// cannot be SROA-promoted to SSA values -- which happens as soon as a layer
/// body has more than straight-line code, e.g. checkerboard's
/// `if (int(cs) ^ int(ct))`.  That block is the second argument of
/// `osl_layer_...` / `osl_init_group_...`, and its first word is an
/// "already initialised" flag that `osl_init_group_*` clears.  Any shader
/// compiled that way must be handed real memory: with a null pointer the flag
/// reads whatever sits at buffer offset 0 and the parameter stores land on the
/// frame header, so the layer either skips its initialisation or feeds a
/// garbage weight to the closure allocator (which then returns null and the
/// material renders black, with no diagnostic at all).
static const int kGroupDataSize = 64;

/// Invocations per workgroup.  Must also be declared to clspv through
/// `__attribute__((reqd_work_group_size(N,1,1)))` on the kernel, otherwise the
/// SPIR-V has no workgroup size and Vulkan rejects the pipeline.
static const int kWorkgroupSize = 64;

struct ShadeBlock {
    ShaderGlobals sg;
    /// Padding to put the pool on a 16-byte boundary.
    ///
    /// The pool has to *start* aligned, because the allocator no longer rounds
    /// the cursor up: rounding a pointer means going through an integer
    /// (`ptrtoint`/`inttoptr`), and SPIR-V has no integer-to-pointer conversion
    /// for logical storage classes -- it only exists for physical (buffer
    /// device address) pointers.  Instead every allocation size is rounded up
    /// to 16 and the base is 16-aligned, so the cursor never needs fixing up.
    /// sizeof(ShaderGlobals) == 312, so 8 bytes of padding land the pool at 320.
    char pad[8];
    char closure_pool[kClosurePoolSize];
    /// The layer parameter block the shader is handed as its `groupdata`
    /// argument.  It sits *after* the pool on purpose: the bump allocator only
    /// ever grows upward from `closure_pool`, so it can never overlap this.
    char groupdata[kGroupDataSize];
    /// Bump-allocator accounting, read back by the host after a frame.
    ///
    /// `arena_high` is the deepest the cursor ever went in this block, so the
    /// host can size the pool from measurements instead of from a guess.
    /// `arena_over` counts the allocations `arena_bump` had to refuse because
    /// they would have left the block -- which, since blocks are adjacent, means
    /// landing in the *next* pixel's `ShaderGlobals.P` and corrupting an
    /// invocation that is running concurrently.  Both stay at zero for a block
    /// whose pool is big enough.
    int arena_high;
    int arena_over;
    /// Number of closure-graph walks that hit the step bound and gave up.
    ///
    /// A graph that revisits a node (a self-referential pool, or a composite
    /// whose `next` points back into the chain) makes the walker loop forever,
    /// and an unbounded loop on this driver surfaces as a lost device rather
    /// than as a wrong frame.  The bound turns that into a counted bail-out.
    int walker_bail;
};

/// Bytes an invocation may bump out of `closure_pool`.
///
/// Deliberately *not* pool + groupdata: `groupdata` is live layer-parameter
/// storage, so the arena must stop before it.  `arena_bump` enforces this.
static const int kArenaCapacity = kClosurePoolSize;

/// Offsets of the accounting fields above, for the device runtime (which reaches
/// them through the block base rather than through a `ShadeBlock*`).
/// Defined below, next to the offsets they are derived from.

/// Offset of the group-data block inside a ShadeBlock; the module builder hands
/// exactly this address to every group entry point.  Spelled out instead of
/// `offsetof` because this header includes nothing at all.
static const int kGroupDataOffset =
    (int)sizeof(ShaderGlobals) + 8 + kClosurePoolSize;

/// Offsets of `ShadeBlock::arena_high` / `arena_over`.  The device runtime
/// reaches them through the block base, because it only ever holds a
/// `ShaderGlobals*` (see kOffPool in vulkan_shadeops.cpp).
static const int kArenaHighOffset = kGroupDataOffset + kGroupDataSize;
static const int kArenaOverOffset = kArenaHighOffset + 4;
static const int kArenaWalkOffset = kArenaOverOffset + 4;

/// Distance between consecutive ShadeBlocks, rounded up so every block starts
/// on a 16-byte boundary (storage-buffer friendly, and keeps `sg` -- which
/// contains Vec3 arrays -- naturally aligned).
static const int kShadeBlockStride = ((int)sizeof(ShadeBlock) + 15) & ~15;

/// Per-pixel block for the BVH traversal stack: 64 entries of {int node, float
/// dist}.  Kept in this buffer rather than in a local array, see `wf_stack`.
static const int kTraversalStackDepth  = 64;
static const int kTraversalStackStride = kTraversalStackDepth * 8;

/// Per-invocation block for the stack objects of a runtime *kernel*.
///
/// A kernel has no shader-globals pointer: its first argument is the whole
/// storage buffer.  The legalizer turns every `alloca` into an allocation out of
/// the per-invocation arena it is given, which is right for a shader body
/// (`sg` is that body's own ShadeBlock) and catastrophic for a kernel -- every
/// invocation would bump the same cursor and share the same storage, so the
/// SceneView and Ray of all three intersection slots would land on top of one
/// another, and the cursor itself would be written over FrameParams.  Kernels
/// therefore get their own slice instead: `gid * kKernelScratchStride` bytes
/// into `wf_scratch`, with the objects' offsets fixed at build time.
///
/// The size is driven by `wave_shade_body` rather than by the wave kernels: a
/// shader body has the whole OSL layer chain inlined into it, and its stack
/// objects (locals, closures, parameter temporaries) currently need 960 bytes
/// for the Cornell scene.  Anything less lets one invocation's scratch run into
/// the next one's, which shows up as scattered pixels that silently produce no
/// closures at all.
static const int kKernelScratchStride = 12288;

/// Ints of `FrameParams::wf_dbg` per pixel.
///
/// 0..3 are the four floats the flattened traversal publishes at its exit
/// (direction, origin, hit id, node visits), 4..6 the material the shading pass
/// ran, 7 the traversal's defensive-exit counter, 8..10 the NEE hand-off, and
/// 12..15 the same four floats for the shadow slots, which must not publish
/// into the frame buffer: those slots share a pixel with the path slot and
/// would overwrite the radiance it has accumulated.
static const int kDbgIntsPerPixel = 16;

// -----------------------------------------------------------------------------
// Whole-frame render layout (the Vulkan equivalent of cuda/optix_raytracer.cu)
// -----------------------------------------------------------------------------
//
// The CUDA flavor compiles SimpleRaytracer itself into the module and gets the
// shader through an OptiX direct-call table.  Vulkan cannot call through a
// function pointer, so the frame kernel calls `osl_vk_shade_dispatch(sg, id)`
// instead, a switch over every material of the scene that the module builder
// synthesises once all the groups are linked into one module.
//
// Everything the kernel needs lives in the same one storage buffer:
//
//   byte 0                 : FrameParams
//   params.tex_table_offset : texture table (after FrameParams, 4 KB aligned)
//   params.tex_table_offset + 16*40 : texture pixels, mip chains back to back
//   params.tri_offset      : TriangleIndices per primitive
//   params.vert_offset     : Vec3 per vertex
//   params.uv_offset       : Vec2 per vertex
//   params.tri_uv_offset   : TriangleIndices into uvs (the .oso "uv" corners)
//   params.tri_shader_off  : int per primitive -> material id
//   params.out_offset      : float4 per pixel, row major
//   params.arena_offset    : ShadeBlock per invocation (stride arena_stride)
//   params.wf_*_offset     : the wavefront ray and hit buffers (SoA)
//
// Offsets are byte offsets into the buffer; the kernel derives every pointer
// from `gep(base, offset)`, which is the only form clspv can attribute to the
// storage buffer resource.
struct TriangleIndices {
    int a, b, c;
};

struct FrameParams {
    int width, height, aa, max_bounces;
    float eye[3];
    float dir[3];
    float up[3];
    float fov;
    int num_triangles, num_vertices;
    int bg_shader_id;  ///< -1 = no background shader
    int pad0;
    float bg_color[3];
    int pad1;
    long long tri_offset;
    long long vert_offset;
    long long uv_offset;
    long long tri_uv_offset;
    long long normal_offset;   ///< Vec3 per vertex
    long long tri_n_offset;    ///< TriangleIndices into normals (-1 = none)
    long long tri_shader_offset;
    long long out_offset;
    long long arena_offset;
    long long arena_stride;
    /// Light-emitting primitives: triangle ids, one int each, exactly the list
    /// testrender keeps in SimpleRaytracer::m_lightprims.  Explicit light
    /// sampling (NEE) walks this list the same way the CPU tracer does.
    long long lightprim_offset;
    int num_lightprims;
    int pad_light;  ///< padding to the next 8-byte member; always 0
    /// One float per primitive: the surface area of the mesh that primitive
    /// belongs to.  testrender puts this into sg->surfacearea
    /// (simpleraytracer.cpp:945) and emitter.osl divides the light power by it,
    /// so leaving it at zero turns every emitter into 0 radiance.
    long long area_offset;
    /// Which aa sample this dispatch covers, and how many there are in total.
    /// The host may split the frame into one dispatch per sample; with
    /// sample_count == 0 the kernel falls back to doing aa*aa samples itself
    /// (the per-point and probe paths use that).
    int sample_index;
    int sample_count;
    /// How many samples one dispatch shades (0 or 1 = one).  Batching trims the
    /// per-dispatch round trip, but a thread must not shade too many: reusing a
    /// single ShadeBlock across samples is what produced the black striping,
    /// so the host keeps the batch small and verified.
    int sample_batch;
    /// The CPU BVH, uploaded as its own two flat arrays (bvh.h): nodes are
    /// `BvhNodeVK` (32 B, same layout as the CPU's BVHNode) and the triangle
    /// ids the leaves point at.  Zero nodes means "no BVH": the kernel then
    /// falls back to the linear sweep, which is what the old code did.
    long long bvh_offset;
    long long bvh_index_offset;
    int num_bvh_nodes;
    int num_bvh_indices;
    /// Texture filter variant, set from the host so the two paths can be
    /// compared without rebuilding: 0 = mip level estimate plus a trilinear
    /// blend, 1 = mip 0 with bilinear only, 2 = nearest mip level with
    /// bilinear, 3 = finest level, no mip chain at all.
    int tex_mode;
    /// Russian roulette depth.  testrender's CompositeBSDF::prepare()
    /// (shading.h:356-386) only normalises the closure probabilities when
    /// `absorb` is false, and the tracer passes `absorb = (b >= rr_depth)`
    /// (simpleraytracer.cpp:1092).  Past that depth a closure whose sampled
    /// probability is < 1 therefore leaves part of the sample space unselected,
    /// and `sample()` returns an empty sample there -- that *is* the CPU's
    /// roulette.  Without it the device keeps every deep path alive at full
    /// weight, which is exactly what makes its firefly tail longer than the
    /// CPU's.
    int rr_depth;
    /// The camera basis, uploaded straight from testrender's own Camera
    /// (raytracer.h:106-160 Camera::finalize) instead of being recomputed on the
    /// device.  finalize() uses OIIO::fast_tan, a polynomial approximation of
    /// tan, so a device-side tanf() would aim every camera ray a hair off the
    /// CPU's -- enough to move a sample onto a different triangle near an edge,
    /// which is exactly the kind of difference that survives as a stray firefly.
    float cx[3];
    float cy[3];
    float invw, invh;
    /// Constants of the device-side mip selector, which now follows OIIO's
    /// ellipse + log2 rule (see osl_texture in vulkan_shadeops.cpp):
    ///   footprint (texels) = major axis of the (s,t)-vs-(x,y) Jacobian ellipse
    ///                        * tex_foot_scale
    ///   level              = log2(footprint) + tex_lod_bias
    /// OIIO multiplies the axis by a filter-width factor and folds the
    /// sblur/tblur terms in, so both constants are exposed as host overrides
    /// (OSL_VULKAN_TEX_FOOT_SCALE / OSL_VULKAN_TEX_LOD_BIAS) to be calibrated
    /// against the CPU path without rebuilding the device shaders.
    float tex_foot_scale;
    float tex_lod_bias;
    /// Background importance table, uploaded from testrender's Background
    /// (src/testrender/background.h Background::prepare): `values` is res*res
    /// Vec3 already divided by the entry's own pdf, `rows` is res floats and
    /// `cols` is res*res floats.  Indirect rays that miss the scene go through
    /// it exactly like the CPU's Background::eval() -- including the MIS weight
    /// against the bsdf pdf -- because evaluating the shader directly there
    /// gives the right mean but the wrong weight, which lights every path up by
    /// 1/mis.  bg_res == 0 means the scene has no importance table.
    int bg_res;
    float bg_invjacobian;
    int bg_pad0, bg_pad1;
    long long bg_values_offset;
    long long bg_rows_offset;
    long long bg_cols_offset;
    // ---------------------------------------------------------------------
    // Wavefront (SoA) buffers.  One array per component, each holding
    // width*height entries, so a pass walks every array linearly instead of
    // striding a per-ray struct:
    //
    //   ray buffer : origin (x,y,z), direction (x,y,z), radius, spread,
    //                path roughness, throughput (r,g,b), sampler seed/index,
    //                depth, previous primitive, liveness, bsdf pdf
    //   hit buffer : t, u, v, primitive id, "did it hit" flag
    //
    // The shading pass reads the ray buffer, the intersect pass reads it and
    // writes the hit buffer, and the shading pass writes the *next* wave's ray
    // entry -- so the buffers ping-pong by being overwritten in place once the
    // intersect pass of that wave has already consumed them.
    long long wf_org_x, wf_org_y, wf_org_z;
    long long wf_dir_x, wf_dir_y, wf_dir_z;
    long long wf_radius, wf_spread;
    /// Path roughness of the ray (`RsdfGlobals::path_roughness` on the CPU side:
    /// the alpha of the lobe the previous bounce sampled, which
    /// `regularize_roughness()` widens the next lobe by).
    long long wf_rough;
    long long wf_thr_r, wf_thr_g, wf_thr_b;
    long long wf_seed, wf_sindex;  ///< sampler state (int arrays)
    long long wf_depth, wf_prev;   ///< int arrays
    long long wf_active;           ///< int array, 0 when the path died
    long long wf_bpdf;             ///< float array, bsdf pdf of the ray
    long long wf_hit_t, wf_hit_u, wf_hit_v;
    long long wf_hit_id, wf_hit_ok;  ///< int arrays
    /// Scratch for the BVH traversal stack, one `kTraversalStackStride` block
    /// per pixel.  It has to live in this buffer and not in a local array:
    /// clspv lowers a runtime index into a private alloca to an
    /// `OpPtrAccessChain` on a *Function* pointer, and the Intel compiler
    /// segfaults inside vkCreateComputePipelines on that instruction (its
    /// storage-buffer flavour is fine, the old megakernel module had 251).
    long long wf_stack;
    /// One `kKernelScratchStride` block per kernel invocation, freed and reused
    /// by the next wave: the storage of the stack objects a *kernel* declares
    /// (its SceneView, its Ray, its Hit).  See `kKernelScratchStride`.
    long long wf_scratch;
    /// Bring-up counters, `npix * 8` ints.  Written only when
    /// `OSL_VK_DBG_COUNTS` is set, so a release frame never touches it.
    long long wf_dbg;
    /// NEE shadow rays.  The shading pass cannot traverse the BVH itself: it
    /// would inline a second and a third copy of the walk (about 10.7k SPIR-V
    /// words each).  It publishes the rays it wants to shoot here instead, and
    /// the next intersection wave traces them -- that pass already carries the
    /// traversal, so the module keeps a single copy of it.
    long long wf_nee_pending;      ///< int array, bit 0 = bg, bit 1 = light
    long long wf_p_x, wf_p_y, wf_p_z;  ///< float, shadow ray origin
    long long wf_bgdir_x, wf_bgdir_y, wf_bgdir_z;
    long long wf_bgc_r, wf_bgc_g, wf_bgc_b;  ///< float, bg NEE contribution
    long long wf_ldir_x, wf_ldir_y, wf_ldir_z;
    long long wf_lc_r, wf_lc_g, wf_lc_b;  ///< float, light NEE contribution
    long long wf_l_tmax, wf_l_u, wf_l_v;   ///< float, light distance and uv
    long long wf_l_lid;                   ///< int, light primitive
    long long wf_s_skip1;                 ///< int, the surface both rays left
    long long wf_vis_bg, wf_vis_l;        ///< int, 1 when the ray got through
    /// Material buckets.  The *device* sorts the wave by material (see
    /// osl_vk_wave_compact in vulkan_render.cpp) and dispatches one bucket per
    /// material, so a shading kernel only ever sees its own shader.
    /// `wf_bucket_index` is the int array holding every material's list, and
    /// the list of material `m` starts at `m * (npix + kWorkgroupSize)` ints
    /// into it.  The kernel derives that base from the material its entry
    /// point was instantiated for, so the host does not rewrite FrameParams
    /// between the per-material dispatches -- which is what lets it record
    /// them all into one command buffer.
    long long wf_bucket_index;
    /// The compaction state, also device-side: one int counter per material
    /// (always zero at the start of a wave -- osl_vk_wave_bucket_tail resets
    /// it once it has used it), and the `uint[3]` group-count triple per
    /// material that vkCmdDispatchIndirect reads, so the host never has to
    /// learn how many pixels each bucket ended up with.
    long long wf_mat_count;
    long long wf_dispatch_args;
    /// Material count and the material a wave falls back to when a pixel has
    /// no hit (a miss or a dead path).  Every shading kernel can shade the
    /// light, so misses go to the light group -- exactly what the host used to
    /// decide while it owned the sort.
    int num_materials;
    int fallback_mat;
    /// `MiniMicrofacetGGX`'s energy-compensation table (Nf*Nr*Nc = 1*16*16
    /// floats: 16 roughness rows of 16 cosines), uploaded by testrender
    /// straight from BSDL's generated `BSDL/SPI/microfacet_tools_luts.h`.  The
    /// MaterialX conductor's Turquin lobe multiplies in the multiple-scattering
    /// energy E_ms, which is a lookup in this table.
    ///
    /// It used to be a module-scope `static const float[256]` inside the
    /// kernel, indexed dynamically.  clspv turned that into a private array
    /// with a runtime access chain, and Intel's driver aborted at
    /// vkCreateComputePipelines (0xC0000005) for `osl_kernel_shade1` -- A/B
    /// verified: with the lookup stubbed out the same module created every
    /// pipeline.  In the storage buffer a dynamic index is the ordinary case
    /// (the background importance table already does it), so the table rides
    /// with the frame parameters instead.
    float mx_energy[256];
    /// `mtx::DielectricReflFront`'s energy-compensation table (Nf*Nr*Nc =
    /// 32*16*16 floats: 32 fresnel rows, 16 roughness rows, 16 cosines),
    /// uploaded by testrender from BSDL's generated
    /// `BSDL/MTX/bsdf_dielectric_reflfront_luts.h`.  This is the table
    /// `DielectricLobe::E_ms` comes from (bsdf_dielectric_impl.h:262-266), i.e.
    /// the one `albedo_impl()` and `filter_o()` read -- so it drives the
    /// dielectric's mixture weight and the opacity of a `layer(top, base)`
    /// whose top is a dielectric.  The *other* dielectric E_ms, the one the
    /// Turquin lobe itself multiplies in, is the mini-GGX table above.
    float mx_dielec_energy[32 * 16 * 16];
    /// `mtx::DielectricBothFront` / `DielectricBothBack` energy tables, same
    /// layout (32 fresnel rows, 16 roughness rows, 16 cosines) and same source
    /// (`BSDL/MTX/bsdf_dielectric_both{front,back}_luts.h`).  A transmissive
    /// dielectric lobe is the *combination* of a reflection and a refraction
    /// half, so the table that drives its `1/(1-E_ms)` renormalisation is
    /// tabulated over both halves, per side of the surface.  They are only
    /// read for `Ct != 0` (bsdf_dielectric_impl.h:266-276).
    float mx_dielec_bothfront[32 * 16 * 16];
    float mx_dielec_bothback[32 * 16 * 16];
    /// `spi::Thinlayer`'s energy-compensation table, same layout again (32
    /// fresnel rows, 16 roughness rows, 16 cosines) and uploaded from
    /// `BSDL/SPI/bsdf_thinlayer_luts.h`.  `ThinLayerLobe` puts whatever energy
    /// the micro-facet series does not return into a cosine lobe of weight
    /// `Eo = Emiss_eval(cosNO)` (bsdf_thinlayer_impl.h:355-360), so the table is
    /// what keeps the thin layer's albedo at one.  Same reasoning as `mx_energy`
    /// for keeping it in the buffer: a dynamic index into a module-scope array
    /// is an `OpPtrAccessChain` on a private alloca, which Intel's compiler
    /// aborts on.
    float tl_energy[32 * 16 * 16];
    /// `mtx::ZeltnerBurleySheen`'s LTC coefficient table (its `Param`,
    /// `bsdf_zeltnersheen_param.h`): 32 roughness rows of 32 cosines, each a
    /// (A, B, R) triple -- 12 KB.  This is the table `fetch_coeffs`
    /// (bsdf_sheen_impl.h:320-341) bilinearly interpolates for the Zeltner
    /// sheen (`sheen_bsdf(..., "mode", 1)`); its R channel doubles as that
    /// lobe's directional albedo, so it is also what its `Emiss` / `filter_o`
    /// are built from.  Uploaded by testrender straight from BSDL.  It lives in
    /// the frame parameters for the same reason `mx_energy` does: a dynamic
    /// index into a module-scope array becomes a private-alloca access chain,
    /// which Intel's compiler aborts on at pipeline creation.
    float sheen_ltc[32 * 32 * 3];
    /// The medium stack (testrender/shading.h:458-725), one per pixel -- a
    /// wavefront path crosses one surface per wave, so the stack has to live in
    /// the frame buffer instead of a local.  Layout, all `npix`-long arrays:
    ///
    ///   wf_med_pool   float[kMediumMaxEntries * kMediumStride] per pixel,
    ///                 one `MediumParams` each: sigma_t(3), sigma_s(3), g,
    ///                 refraction_ior, priority (see `kMediumStride`)
    ///   wf_med_order  int[kMediumMaxEntries]: pool indices sorted by
    ///                 descending priority (the CPU's `mediums[]`)
    ///   wf_med_entry  int[kMediumMaxEntries]: LIFO order (its `entry_order[]`)
    ///   wf_med_depth  int: stack depth (its `depth`)
    ///   wf_med_size   int: high-water mark of the pool (its `pool_size`)
    ///
    /// The merged "current" parameters, the overlap cdf and the overlap indices
    /// are *derived*: the kernel recomputes them from the five arrays above
    /// every time it needs them, the way `compute_current_params()` does, so
    /// there is nothing to keep consistent across a write and a read.
    long long wf_med_pool;
    long long wf_med_order;
    long long wf_med_entry;
    long long wf_med_depth;
    long long wf_med_size;
    /// The flattened closure components of the surface being shaded, one
    /// `kClosureSlots`-long block per pixel, the device's stand-in for the
    /// `CompositeBSDF` testrender builds (shading.h:319-437).
    ///
    /// They cannot live in a local array: a runtime index into private memory
    /// is an `OpPtrAccessChain` on a *Function* pointer, which only exists with
    /// `CapabilityVariablePointers`, and Intel's compiler aborts inside
    /// `vkCreateComputePipelines` on any module carrying that capability (the
    /// same reason `wf_stack` is here).  A computed index into this buffer is
    /// the ordinary storage-buffer case, which clspv handles natively.
    ///
    ///   wf_ce_f  float[kClosureSlots * kClosureSlotFloats] per pixel
    ///   wf_ce_i  int[kClosureSlots * kClosureSlotInts] per pixel
    ///
    /// See the CEF_*/CEI_* indices in vulkan_render.cpp for the field order.
    long long wf_ce_f;
    long long wf_ce_i;
    /// Where the texture table starts, in bytes from the buffer base.  It sits
    /// *after* this struct, 4 KB aligned -- it used to be a hard-coded 64 KB,
    /// which was safe until FrameParams grew past it: the three MaterialX
    /// energy tables (`mx_dielec_energy` / `mx_dielec_bothfront` /
    /// `mx_dielec_bothback`, 32x16x16 floats each) took the struct from ~2 KB
    /// to ~100 KB, so every per-sample upload of FrameParams landed on top of
    /// the table and of the first texels.  Every `texture()` then missed its
    /// slot and returned black (which zeroes the closure weight, so the
    /// textured surfaces rendered as "no shading at all").  The kernel reads
    /// this field instead of a constant so the two sides cannot drift again.
    long long tex_table_offset;
    /// Interactive (re)parameter block, one arena per material.
    ///
    /// OSL keeps `[[ int interactive=1 ]]` parameters out of the layer's own
    /// parameter block and in a per-group arena
    /// (`ShaderGroup::m_interactive_arena`, filled by runtimeoptimize.cpp:3288
    /// from the instance values and rewritten in place by ReParameter), and the
    /// layer code reads them through the *sixth* argument of the group entry
    /// point (`BackendLLVM::getLLVMSymbolBase`, backendllvm.cpp:237-244:
    /// `offset_ptr(interactive_params_ptr, offset)`).
    ///
    /// The module builder used to hand that argument `null` on the strength of
    /// "the optimizer proved it dead" -- which holds only for shaders without
    /// an interactive symbol.  With one, the group entry does read it (and a
    /// reparameterised value has to come from there, by definition), so a null
    /// pointer turned the load into an out-of-bounds read of the frame header:
    /// `vkQueueSubmit` came back with -4 (VK_ERROR_DEVICE_LOST) on
    /// testoptix-reparam before the frame even finished.
    ///
    /// `iparam_offset` is the byte offset of `num_materials` blocks of
    /// `iparam_stride` bytes, one block per dispatch id, each holding that
    /// group's arena zero-padded to the stride; 0 means "no interactive
    /// parameters in this scene" and the dispatcher keeps passing null.
    long long iparam_offset;
    int iparam_stride;
    int pad_iparam;
    /// Albedo visualization: testrender's `-albedo SCALE` (testrender.cpp:184)
    /// makes the CPU stop at the first shaded surface and write
    /// `path_weight * bsdf.get_albedo(-I) * SCALE` instead of continuing the
    /// path (simpleraytracer.cpp:1130-1137).  0 keeps ordinary path tracing.
    float show_albedo_scale;
    float pad_albedo[3];
};

/// Where FrameParams sits: the first bytes of the buffer, so the kernel can
/// find it from the raw argument without a second descriptor.
static const long long kFrameParamsOffset = 0;

/// Texture region: 16 slots of 40 bytes right after FrameParams, then the
/// decoded texels, addressed by slot.offset.  Both sides derive these from
/// sizeof(FrameParams), so a table that grows moves the region instead of
/// silently overlapping it.
static const long long kTexTableOffset
    = (long long)((sizeof(FrameParams) + 4095ull) & ~4095ull);
static const long long kMaxTexturesABI = 16;
static const long long kTexDataOffset  = kTexTableOffset + kMaxTexturesABI * 40;
static_assert(kTexTableOffset >= sizeof(FrameParams),
              "the texture region has to start past FrameParams");

}  // namespace osl_vk_abi
