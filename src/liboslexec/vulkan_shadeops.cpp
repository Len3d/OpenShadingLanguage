// Copyright Contributors to the Open Shading Language project.
// SPDX-License-Identifier: BSD-3-Clause
// https://github.com/AcademySoftwareFoundation/OpenShadingLanguage

// Device-side runtime (shadeops) for the Vulkan flavor of the SPIR-V backend.
//
// This translation unit is compiled to LLVM bitcode at build time by
//
//     clang -target spirv64 -emit-llvm -c -O2 -fno-rtti -fno-exceptions
//
// and the bitcode is linked into each group's module right before the Vulkan
// legalization pass rewrites the pointers from address space 0 to the generic
// address space clspv wants.  It therefore has to stay SELF-CONTAINED: no OSL
// headers (clang's spirv64 target has no C++ standard library, so pulling in
// <OSL/oslconfig.h> dies at <cstring>), and layout knowledge comes only from
// vulkan_types.h, which is checked against the real OSL layout by
// vulkan_abi_check.cpp on the host side.
//
// Only the symbols the render-uv groups actually call are defined here.  The
// list was taken from the unresolved declarations in a real group module:
//
//     osl_allocate_weighted_closure_component(osl, int, int, osl)
//     osl_init_texture_options(osl, osl)
//     osl_texture(osl, uint64, osl, osl, float x6, int, osl x7)
//
// Anything else the module needs must be added here *and* asserted to exist by
// vulkan_shadeops_link_check (see llvm_instance.cpp).

#include "vulkan_types.h"

namespace {

using namespace osl_vk_abi;

// clspv cannot use a Private (AS0) pointer to reach the storage buffer, and a
// plain `void*` in C++ mode *is* AS0.  Then every write the runtime performs
// lands in a private copy of the ShadeBlock: the closure pool stays zero and
// sg.Ci reads back 0 even though the shader stored a real closure offset.
// So all of these parameters are explicitly in the OpenCL Global space (AS1),
// the same treatment vulkan_render.cpp uses for its GlobalPtr.
#define VK_GLOBAL __attribute__((opencl_global))
typedef VK_GLOBAL unsigned char* GlobalPtr;
typedef VK_GLOBAL const unsigned char* GlobalCPtr;

// Closure representation.  Mirrors OSL::ClosureColor / ClosureComponent /
// ClosureMul / ClosureAdd from src/include/OSL/oslclosure.h:
//
//   ClosureColor     { int id }                    id: >=0 component, -1 mul, -2 add
//   ClosureComponent { int id; Vec3 w }            sizeof 16, w at +4
//   ClosureMul       { int id; Vec3 weight; ptr }  sizeof 32
//   ClosureAdd       { int id; ptr; ptr }          sizeof 24
//
// ClosureComponent is 16-byte aligned here: the CUDA flavor uses 8 only to
// match its memory pool, while our ShadeBlocks are laid out on 16-byte
// boundaries anyway (kShadeBlockStride).

const int kClosureMulID = -1;
const int kClosureAddID = -2;

struct alignas(16) ClosureComponent {
    int id;
    Vec3 w;
};

struct ClosureMul {
    int id;
    Vec3 weight;
    GlobalPtr closure;
};

struct ClosureAdd {
    int id;
    GlobalPtr closureA;
    GlobalPtr closureB;
};

typedef VK_GLOBAL ClosureComponent* GlobalComponentPtr;
typedef VK_GLOBAL const Vec3* GlobalVec3CPtr;
typedef VK_GLOBAL long long* GlobalI64Ptr;
typedef VK_GLOBAL const long long* GlobalI64CPtr;
typedef VK_GLOBAL float* GlobalFloatPtr;
typedef VK_GLOBAL const float* GlobalFloatCPtr;
typedef VK_GLOBAL int* GlobalIntPtr;
typedef VK_GLOBAL const int* GlobalIntCPtr;
// (TexSlot lives further down; its global pointer typedef is declared there.)

static_assert(sizeof(ClosureComponent) == 16, "ClosureComponent must be 16 bytes");
static_assert(sizeof(ClosureAdd) == 24, "ClosureAdd must be 24 bytes");

// ---------------------------------------------------------------------------
// The arena is addressed by *offset*, never by pointer
// ---------------------------------------------------------------------------
//
// clspv refuses to compile a module in which a pointer-typed value is ever
// stored into, or loaded out of, memory: its GetArgKindForType() reaches
// llvm_unreachable on a `ptr` type (the minimal reproducer prints a bare
// `ptr addrspace(1)` and dies with a breakpoint exception), and the
// logical-pointer lowering turns the same shape into `store i1 true, ptr poison`
// in a larger module.  SPIR-V has no variable pointers, so this is not
// something a flag can fix.
//
// The whole arena therefore lives behind three constant byte offsets in the
// ShadeBlock, and every pointer the shader sees is computed here with a
// getelementptr -- which is an ordinary instruction, legal in any storage
// class:
//
//   sg + 216  `renderstate` : i64 offset of the bump cursor (NOT a pointer)
//   sg + 288  `Ci`          : i64 offset of the shader's output closure
//                             (written by the shader's own `Ci = ...`)
//   sg + 312  padding       : arena root hint for the codegen (kOffArenaRoot)
//   sg + 320  closure_pool  : start of the arena
//
// The offsets are the ones asserted in vulkan_abi_check.cpp, so the host ABI
// cannot drift away from this file silently.
static const unsigned long long kOffRenderstate = 216ull;
static const unsigned long long kOffCi          = 288ull;
static const unsigned long long kOffPool        = 320ull;

/// Bytes at the front of the closure pool that the allocator never hands out.
///
/// The kernel parks two facts there that the runtime cannot derive from `sg`
/// alone (`vulkan_render.cpp`, the shading prologue): this block's absolute
/// offset in the storage buffer, and the texture-table offset.  `osl_texture`
/// reads the first of those to find the buffer base, so an allocation that
/// overwrote it would point every later texture call at an arbitrary address.
static const unsigned long long kArenaHeaderBytes = 16ull;

/// Where the runtime publishes the offset of the component it just allocated.
///
/// This is NOT the shader's `Ci` (kOffCi above).  The shader writes `Ci` itself
/// -- the legalizer turns every pointer store into that field into an i64
/// arena offset (vulkan_legalize.cpp) -- and an allocation that happens between
/// an assignment to `Ci` and a later read of it (a `layer(Ci, ...)` whose other
/// operand is allocated afterwards, for instance) must not clobber what the
/// shader stored: the node would end up pointing at itself and the device
/// walker (`collect_closure_entries` in vulkan_render.cpp) would follow it
/// forever, which the driver reports as a lost device.  The published root is
/// a hint for the codegen only; park it in the ShadeBlock's padding so nothing
/// reads it by accident.
static const unsigned long long kOffArenaRoot = 312ull;

inline long long arena_cursor(const GlobalPtr sg)
{
    return *(GlobalI64CPtr)((const GlobalCPtr)sg + kOffRenderstate);
}

inline void arena_set_cursor(GlobalPtr sg, long long off)
{
    *(GlobalI64Ptr)((GlobalPtr)sg + kOffRenderstate) = off;
}

/// Publish the offset of the component just built, for the codegen's
/// bookkeeping (see kOffArenaRoot: this is deliberately not the shader's
/// `Ci`).
inline void arena_set_root(GlobalPtr sg, long long off)
{
    *(GlobalI64Ptr)((GlobalPtr)sg + kOffArenaRoot) = off;
}

/// Bump `size` bytes out of the arena and return the pointer to them.  The
/// base is 16-byte aligned (vulkan_types.h) and every caller rounds its size
/// to 16, so no alignment fixup is ever needed -- that fixup is exactly the
/// pointer-to-integer arithmetic Vulkan cannot express.
inline GlobalPtr arena_bump(GlobalPtr sg, long long size, long long* off_out)
{
    long long off = arena_cursor(sg);
    long long end = off + size;
    // The pool lives inside a per-invocation block and the blocks are adjacent,
    // so a bump that walks past `kArenaCapacity` does not land in slack: it
    // lands in the next pixel's `ShaderGlobals.P` (block offset 0) or in this
    // block's own live `groupdata` (block offset kGroupDataOffset).  Refuse the
    // allocation and count it instead of writing there.  Handing back the front
    // of the pool keeps the damage inside this invocation, which makes the frame
    // wrong but reproducible; the host reports `arena_over` so the pool gets
    // sized from data rather than from hope.
    // `off > end` catches a cursor that arrived here malformed (a truncated or
    // stale value: `arena_cursor` reads it back out of the block, and the frame
    // buffer is not clean on the first bounce), which would otherwise pass the
    // bound test and hand back a pointer *before* the pool -- in this block's
    // `ShaderGlobals`, or in the previous pixel's.
    if (end > (long long)kArenaCapacity || off < (long long)kArenaHeaderBytes
        || end < off) {
        *(GlobalIntPtr)((GlobalPtr)sg + kArenaOverOffset)
            = *(GlobalIntPtr)((GlobalPtr)sg + kArenaOverOffset) + 1;
        if (off_out)
            *off_out = (long long)kArenaHeaderBytes;
        // Hand back the first *allocatable* slot, not the front of the pool:
        // the pool's first `kArenaHeaderBytes` are the header the kernel parks
        // (this block's absolute buffer offset and the texture-table offset),
        // and `osl_texture` derives the whole texture base from it.  Writing a
        // refused closure there corrupts that header, and the next texture call
        // then forms a pointer outside the storage buffer -- a lost device, not
        // just a wrong pixel.
        return (GlobalPtr)sg + kOffPool + kArenaHeaderBytes;
    }
    GlobalPtr p = (GlobalPtr)sg + kOffPool + off;
    if (off_out)
        *off_out = off;
    if ((int)end > *(GlobalIntPtr)((GlobalPtr)sg + kArenaHighOffset))
        *(GlobalIntPtr)((GlobalPtr)sg + kArenaHighOffset) = (int)end;
    arena_set_cursor(sg, end);
    return p;
}

/// Lay a closure component down at the front of a fresh arena block.
inline GlobalPtr closure_component_allot(GlobalPtr sg, int id, long long prim_size,
                                     const Vec3 w, bool is_root)
{
    long long needed = (long long)(sizeof(ClosureComponent)
                                   + (unsigned long long)prim_size + 15ull)
                       & ~15ll;
    long long off = 0;
    GlobalPtr p    = arena_bump(sg, needed, &off);

    GlobalComponentPtr comp = (GlobalComponentPtr)p;
    comp->id               = id;
    comp->w.x              = w.x;
    comp->w.y              = w.y;
    comp->w.z              = w.z;
    if (is_root)
        arena_set_root(sg, off);
    return p;
}

// ---------------------------------------------------------------------------
// Perlin noise with derivatives
// ---------------------------------------------------------------------------
//
// A shader that feeds `noise()` into `calculatenormal()` -- the render-bumptest
// materials -- is emitted as a call to `osl_noise_dfdv(char*, char*)`: a
// Dual2<float> result and a Dual2<Vec3> input.  The host implementation lives in
// <OSL/oslnoise.h>, which a spirv64 translation unit cannot include (that target
// has no C++ standard library, and the very first header dies at
// <initializer_list>), so the scalar non-SIMD path of oslnoise.h is reproduced
// here with a hand written dual.
//
// Provenance of each piece, because the lattice hashes have to match the CPU
// bit for bit:
//   * `bjmix`/`bjfinal` -- OIIO's bjhash (Bob Jenkins lookup3),
//     OpenImageIO/hash.h:167-189.
//   * `inthash(k0,k1,k2)` -- oslnoise.h:251.
//   * `grad(hash,x,y,z)` -- oslnoise.h:954, gradients pointing at the cube
//     edges, `select`/`negate_if` already flattened into ternaries because both
//     pick a whole component rather than a lane.
//   * `fade` -- oslnoise.h:909.
//   * the 3D lattice and its interpolation order -- oslnoise.h:1637 (trilerp
//     from OpenImageIO/fmath.h:469) followed by `scale3` = 0.9820f.
// The derivative arithmetic mirrors OSL/dual.h's chain rule, whose dual product
// is `a.val*b.d + a.d*b.val` -- the same order is kept below.

struct VKDual {
    float val, dx, dy;
};

// The dual is a plain three-float value; the helpers below only stay scalar
// (and inside registers) when clang inlines them all the way into the
// shadeop.  A dual that survives as a struct argument or return value gets a
// byval/sret slot instead, i.e. an `alloca`, and the legalizer rewrites every
// alloca in this translation unit into `osl_vk_arena_alloc(<first argument of
// the enclosing function>, ...)` -- which for a shadeop is its data pointer,
// not the ShaderGlobals.  Measured: the arena pointer and the noise lattice
// corners then alias the shader's constant data and the noise output changes
// with the pixel.
#define VK_NOISE_INLINE __attribute__((always_inline)) inline

VK_NOISE_INLINE VKDual
vk_dual (float val, float dx, float dy)
{
    VKDual d;
    d.val = val;
    d.dx  = dx;
    d.dy  = dy;
    return d;
}

VK_NOISE_INLINE VKDual
vk_dual_add (VKDual a, VKDual b)
{
    return vk_dual (a.val + b.val, a.dx + b.dx, a.dy + b.dy);
}

VK_NOISE_INLINE VKDual
vk_dual_sub (VKDual a, VKDual b)
{
    return vk_dual (a.val - b.val, a.dx - b.dx, a.dy - b.dy);
}

VK_NOISE_INLINE VKDual
vk_dual_mul (VKDual a, VKDual b)
{
    return vk_dual (a.val * b.val, a.val * b.dx + a.dx * b.val,
                    a.val * b.dy + a.dy * b.val);
}

// Multiplication by a non-dual scalar: every component is scaled, as
// Dual2::operator*(Dual, T) does.
VK_NOISE_INLINE VKDual
vk_dual_mulf (VKDual a, float k)
{
    return vk_dual (a.val * k, a.dx * k, a.dy * k);
}

VK_NOISE_INLINE VKDual
vk_dual_neg (VKDual a)
{
    return vk_dual (-a.val, -a.dx, -a.dy);
}

// Dual minus a non-dual scalar: only the value moves.
VK_NOISE_INLINE VKDual
vk_dual_subf (VKDual a, float k)
{
    return vk_dual (a.val - k, a.dx, a.dy);
}

VK_NOISE_INLINE VKDual
vk_dual_addf (VKDual a, float k)
{
    return vk_dual (a.val + k, a.dx, a.dy);
}

// Non-dual scalar minus a dual: the derivatives flip sign.
VK_NOISE_INLINE VKDual
vk_dual_fsub (float k, VKDual a)
{
    return vk_dual (k - a.val, -a.dx, -a.dy);
}

// OIIO::ifloor without libm.
VK_NOISE_INLINE int
vk_ifloor (float x)
{
    int i = (int)x;
    return (x < (float)i) ? i - 1 : i;
}

// imod (oslnoise.h:847-859), with a non-positive period meaning "no period".
// That is what lets the non-periodic entry points reuse the periodic lattice
// kernels below instead of carrying a second copy of each.
VK_NOISE_INLINE int
vk_imod_or_identity (int a, int p)
{
    if (p <= 0)
        return a;
    int r = a % p;
    if (r < 0)
        r += p;
    return r;
}

// PeriodicAdaptionOf::wrap (oslnoise.h:532-539), which is also OIIO::wrap: floor
// the period, clamp it to one, then subtract the whole multiples.  The host
// divides in float and floors the quotient, so the division has to stay a float
// division here -- folding it into an integer modulo would round differently for
// non-integer coordinates.
VK_NOISE_INLINE float
vk_period_wrap (float s, float p)
{
    p = __builtin_floorf (p);
    if (p < 1.0f)
        p = 1.0f;
    return s - p * __builtin_floorf (s / p);
}

// HashScalarPeriodic's constructor (oslnoise.h:1163-1180): the period as an
// integer, at least one.  Used where the coordinate itself is not wrapped -- the
// perlin fields reduce only the lattice keys.
VK_NOISE_INLINE int
vk_period_int (float p)
{
    int pi = vk_ifloor (p);
    return pi < 1 ? 1 : pi;
}

VK_NOISE_INLINE unsigned
vk_rotl32 (unsigned x, int k)
{
    return (x << k) | (x >> (32 - k));
}

VK_NOISE_INLINE unsigned
vk_bjfinal (unsigned a, unsigned b, unsigned c)
{
    c ^= b;
    c -= vk_rotl32 (b, 14);
    a ^= c;
    a -= vk_rotl32 (c, 11);
    b ^= a;
    b -= vk_rotl32 (a, 25);
    c ^= b;
    c -= vk_rotl32 (b, 16);
    a ^= c;
    a -= vk_rotl32 (c, 4);
    b ^= a;
    b -= vk_rotl32 (a, 14);
    c ^= b;
    c -= vk_rotl32 (b, 24);
    return c;
}

// HashScalar::operator()(int,int,int) on top of the hand-unrolled 3-key inthash.
VK_NOISE_INLINE int
vk_lattice_hash (int x, int y, int z)
{
    unsigned start_val = 0xdeadbeefu + (3u << 2) + 13u;
    unsigned a         = start_val + (unsigned)x;
    unsigned b         = start_val + (unsigned)y;
    unsigned c         = start_val + (unsigned)z;
    return (int)vk_bjfinal (a, b, c);
}

VK_NOISE_INLINE VKDual
vk_noise_grad (int hash, VKDual x, VKDual y, VKDual z)
{
    int h    = hash & 15;
    VKDual u = (h < 8) ? x : y;
    VKDual v = (h < 4) ? y : (((h == 12) || (h == 14)) ? x : z);
    VKDual uu = (h & 1) ? vk_dual_neg (u) : u;
    VKDual vv = (h & 2) ? vk_dual_neg (v) : v;
    return vk_dual_add (uu, vv);
}

VK_NOISE_INLINE VKDual
vk_noise_fade (VKDual t)
{
    VKDual t2    = vk_dual_mul (t, t);
    VKDual t3    = vk_dual_mul (t2, t);
    VKDual inner = vk_dual_addf (
        vk_dual_mul (t, vk_dual_subf (vk_dual_mulf (t, 6.0f), 15.0f)), 10.0f);
    return vk_dual_mul (t3, inner);
}

// OIIO::trilerp, verbatim in its float order.
VK_NOISE_INLINE VKDual
vk_noise_trilerp (VKDual v0, VKDual v1, VKDual v2, VKDual v3, VKDual v4,
                  VKDual v5, VKDual v6, VKDual v7, VKDual s, VKDual t,
                  VKDual r)
{
    VKDual s1 = vk_dual_fsub (1.0f, s);
    VKDual t1 = vk_dual_fsub (1.0f, t);
    VKDual r1 = vk_dual_fsub (1.0f, r);
    VKDual f0 = vk_dual_add (vk_dual_mul (v0, s1), vk_dual_mul (v1, s));
    VKDual f1 = vk_dual_add (vk_dual_mul (v2, s1), vk_dual_mul (v3, s));
    VKDual f2 = vk_dual_add (vk_dual_mul (v4, s1), vk_dual_mul (v5, s));
    VKDual f3 = vk_dual_add (vk_dual_mul (v6, s1), vk_dual_mul (v7, s));
    VKDual a  = vk_dual_add (vk_dual_mul (t1, f0), vk_dual_mul (t, f1));
    VKDual b  = vk_dual_add (vk_dual_mul (t1, f2), vk_dual_mul (t, f3));
    return vk_dual_add (vk_dual_mul (r1, a), vk_dual_mul (r, b));
}

// HashScalar::operator()(int,int,int) reduced to one of the three 8-bit keys
// HashVector slices out of the same 32-bit hash (sliceup, oslnoise.h:1096).
// Channel 0 is handed the unmasked hash exactly as oslnoise.h:1911 does --
// grad() only looks at the low 4 bits, so masking it to 0xFF would be a no-op.
// `ch < 0` asks for HashScalar's whole hash (the scalar-result entry points);
// 0..2 are the three byte slices, channel 0 being the unmasked hash because
// grad() only reads its low bits.
VK_NOISE_INLINE int
vk_lattice_hash_ch (int x, int y, int z, int ch)
{
    int h = vk_lattice_hash (x, y, z);
    return ch <= 0 ? h : (int)(((unsigned)h >> (8 * ch)) & 0xFFu);
}

// The same with the keys taken modulo the periods first -- PeriodicNoise's
// lattice (HashScalarPeriodic / HashVectorPeriodic, oslnoise.h:1197-1203 and
// 1273-1277).  A non-positive period means "no period" (see vk_imod_or_identity).
VK_NOISE_INLINE int
vk_lattice_hash3_pch (int x, int y, int z, int px, int py, int pz, int ch)
{
    return vk_lattice_hash_ch (vk_imod_or_identity (x, px),
                               vk_imod_or_identity (y, py),
                               vk_imod_or_identity (z, pz), ch);
}

// The 3D perlin kernel of NoiseImpl, i.e. oslnoise.h:1631-1646, for output
// channel `ch`.  ch == 0 is the scalar field (`osl_noise_fv`); ch 1 and 2 are
// the other two channels of the vector-valued field (oslnoise.h:1911-1941),
// which grade the same lattice corners with their own 8-bit hash keys.
// `px`/`py`/`pz` reduce the corners modulo the periods when they are positive;
// zero means the ordinary, non-periodic field.
VK_NOISE_INLINE VKDual
vk_noise_perlin3_ch (VKDual x, VKDual y, VKDual z, int px, int py, int pz,
                     int ch)
{
    int X          = vk_ifloor (x.val);
    int Y          = vk_ifloor (y.val);
    int Z          = vk_ifloor (z.val);
    VKDual fx      = vk_dual (x.val - (float)X, x.dx, x.dy);
    VKDual fy      = vk_dual (y.val - (float)Y, y.dx, y.dy);
    VKDual fz      = vk_dual (z.val - (float)Z, z.dx, z.dy);
    VKDual fx1     = vk_dual_subf (fx, 1.0f);
    VKDual fy1     = vk_dual_subf (fy, 1.0f);
    VKDual fz1     = vk_dual_subf (fz, 1.0f);
    VKDual u       = vk_noise_fade (fx);
    VKDual v       = vk_noise_fade (fy);
    VKDual w       = vk_noise_fade (fz);

    VKDual v000
        = vk_noise_grad (vk_lattice_hash3_pch (X, Y, Z, px, py, pz, ch), fx,
                         fy, fz);
    VKDual v100
        = vk_noise_grad (vk_lattice_hash3_pch (X + 1, Y, Z, px, py, pz, ch),
                         fx1, fy, fz);
    VKDual v010
        = vk_noise_grad (vk_lattice_hash3_pch (X, Y + 1, Z, px, py, pz, ch), fx,
                         fy1, fz);
    VKDual v110
        = vk_noise_grad (vk_lattice_hash3_pch (X + 1, Y + 1, Z, px, py, pz, ch),
                         fx1, fy1, fz);
    VKDual v001
        = vk_noise_grad (vk_lattice_hash3_pch (X, Y, Z + 1, px, py, pz, ch), fx,
                         fy, fz1);
    VKDual v101
        = vk_noise_grad (vk_lattice_hash3_pch (X + 1, Y, Z + 1, px, py, pz, ch),
                         fx1, fy, fz1);
    VKDual v011
        = vk_noise_grad (vk_lattice_hash3_pch (X, Y + 1, Z + 1, px, py, pz, ch),
                         fx, fy1, fz1);
    VKDual v111 = vk_noise_grad (
        vk_lattice_hash3_pch (X + 1, Y + 1, Z + 1, px, py, pz, ch), fx1, fy1,
        fz1);

    return vk_dual_mulf (
        vk_noise_trilerp (v000, v100, v010, v110, v001, v101, v011, v111, u,
                          v, w),
        0.9820f);
}

// The scalar (one-channel) 3D perlin field, i.e. channel 0.
VK_NOISE_INLINE VKDual
vk_noise_perlin3 (VKDual x, VKDual y, VKDual z)
{
    return vk_noise_perlin3_ch (x, y, z, 0, 0, 0, 0);
}

// ---------------------------------------------------------------------------
// The two-argument (2D) noise lattices
// ---------------------------------------------------------------------------
//
// `noise ("uperlin", s, t)` and `noise ("simplex", s, t)` -- the two-float
// forms -- are emitted as `osl_<type>noise_vff`: a Vec3 result, two float
// inputs.  They are a *separate* lattice from the 3D one above, and the
// constants differ, so they cannot reuse vk_noise_perlin3:
//
//   * perlin -- oslnoise.h:1338 (scalar) / 1363 (grad only).  The two lattice
//     keys hash as `inthash (k0, k1)` (oslnoise.h:239, whose start_val encodes
//     len = 2), the corners blend with OIIO::bilerp (fmath.h:417) instead of
//     trilerp, and the result is scaled by 0.6616f (scale2) instead of 0.9820f
//     (oslnoise.h:1035-1039).
//   * the vector-valued forms go through HashVector (oslnoise.h:1105): one
//     32-bit hash per lattice corner, sliced up by `sliceup` into three
//     8-bit keys, one per output channel.  So channel `c` of the result is the
//     same perlin field hashed with `(h >> (8*c)) & 0xFF`.
//   * cell -- oslnoise.h:462 with IntHashNoiseBase::hashFloat (oslnoise.h:377):
//     `bits_to_01 (inthash (ifloor(x), ifloor(y)))`.  The vector form appends
//     the channel index as a third key, i.e. `inthash (k0, k1, channel)`.
//   * simplex -- sfm_simplex.h:619 (simplexnoise2), with `scramble` (sfm_simplex.h:355)
//     as its per-corner hash and the 8-entry 2D gradient table
//     (sfm_simplex.h:84) written out as the bit masks that grad2 builds
//     (sfm_simplex.h:390-406), since a static table would be a global
//     initializer this translation unit cannot have.
//   * `snoise` is the signed perlin field (no 0.5*(x+1)) and `usimplex` is
//     0.5*(simplex+1) (oslnoise.h:2993).

// Two-key inthash: oslnoise.h:239-248 with len = 2.
VK_NOISE_INLINE int
vk_lattice_hash2 (int x, int y)
{
    unsigned start_val = 0xdeadbeefu + (2u << 2) + 13u;
    unsigned a         = start_val + (unsigned)x;
    unsigned b         = start_val + (unsigned)y;
    return (int)vk_bjfinal (a, b, start_val);
}

// The per-corner hash of a 2D lattice cell: HashScalar (oslnoise.h:1052) when
// `ch` is negative, else channel `ch` of HashVector (oslnoise.h:1112-1115 /
// sliceup at 1096, which keeps the low three bytes).
VK_NOISE_INLINE int
vk_lattice_hash2_ch (int x, int y, int ch)
{
    unsigned h = (unsigned)vk_lattice_hash2 (x, y);
    if (ch < 0)
        return (int)h;
    return (int)((h >> (unsigned)(8 * ch)) & 0xFFu);
}

// The same with the keys reduced modulo the periods first (HashScalarPeriodic
// / HashVectorPeriodic, oslnoise.h:1190-1195 and 1268-1271).
VK_NOISE_INLINE int
vk_lattice_hash2_pch (int x, int y, int px, int py, int ch)
{
    return vk_lattice_hash2_ch (vk_imod_or_identity (x, px),
                                vk_imod_or_identity (y, py), ch);
}

// bits_to_01 (oslnoise.h:135): a full 32-bit hash mapped onto [0,1].
VK_NOISE_INLINE float
vk_bits_to_01 (unsigned bits)
{
    const float convert
        = (float)(1.0 / 4294967295.0);  // 1 / (2^32 - 1), same rounding as the
                                        // host's double-precision constant
    return (float)bits * convert;
}

// `fade` on a plain float: oslnoise.h:909 with `t * t * t * (t * (t*6 - 15) + 10)`
// evaluated left to right, which is what the host's float expression does.
VK_NOISE_INLINE float
vk_noise_fade1 (float t)
{
    float t2 = t * t;
    return t2 * t * (t * (t * 6.0f - 15.0f) + 10.0f);
}

// OIIO::bilerp, fmath.h:417, in its exact float order.
VK_NOISE_INLINE float
vk_noise_bilerp (float v0, float v1, float v2, float v3, float s, float t)
{
    float s1 = 1.0f - s;
    return (1.0f - t) * (v0 * s1 + v1 * s) + t * (v2 * s1 + v3 * s);
}

// grad(hash,x,y) -- oslnoise.h:934.  (x,y) chooses between the two
// components, then the low two hash bits pick the signs.
VK_NOISE_INLINE float
vk_noise_grad2 (int hash, float x, float y)
{
    int h    = hash & 7;
    float u  = (h < 4) ? x : y;
    float v  = 2.0f * ((h < 4) ? y : x);
    float uu = (h & 1) ? -u : u;
    float vv = (h & 2) ? -v : v;
    return uu + vv;
}

// perlin (float&, HashScalar|HashVector, x, y): oslnoise.h:1338-1376.
VK_NOISE_INLINE float
vk_noise_perlin2 (float x, float y, int px, int py, int ch)
{
    int X    = vk_ifloor (x);
    int Y    = vk_ifloor (y);
    float fx = x - (float)X;
    float fy = y - (float)Y;

    float u = vk_noise_fade1 (fx);
    float v = vk_noise_fade1 (fy);

    float v00 = vk_noise_grad2 (vk_lattice_hash2_pch (X, Y, px, py, ch), fx, fy);
    float v10 = vk_noise_grad2 (vk_lattice_hash2_pch (X + 1, Y, px, py, ch),
                                fx - 1.0f, fy);
    float v01 = vk_noise_grad2 (vk_lattice_hash2_pch (X, Y + 1, px, py, ch), fx,
                                fy - 1.0f);
    float v11 = vk_noise_grad2 (vk_lattice_hash2_pch (X + 1, Y + 1, px, py, ch),
                                fx - 1.0f, fy - 1.0f);

    return 0.6616f * vk_noise_bilerp (v00, v10, v01, v11, u, v);
}

// CellNoise / HashNoise on two floats: oslnoise.h:377-386.  Channel `ch`
// appends it as a third hash key; `ch < 0` is the scalar form.
VK_NOISE_INLINE float
vk_noise_cell2 (float x, float y, int ch)
{
    int X = vk_ifloor (x);
    int Y = vk_ifloor (y);
    unsigned h
        = ch < 0 ? (unsigned)vk_lattice_hash2 (X, Y)
                 : (unsigned)vk_lattice_hash (X, Y, ch);
    return vk_bits_to_01 (h);
}

// 2D simplex gradients: fast_simplex::grad2 (sfm_simplex.h:383-407) with the
// eight directions of fast_grad2::lut_wide (sfm_simplex.h:85-87) expressed as
// the masks that lut was compiled into.
VK_NOISE_INLINE float
vk_simplex_grad2_x (int idx)
{
    int bit = 1 << idx;
    float g = 0.0f;
    if (bit & 0x8A)  // indices 1, 3, 7
        g = 1.0f;
    if (bit & 0x15)  // indices 0, 2, 4
        g = -1.0f;
    return g;
}

VK_NOISE_INLINE float
vk_simplex_grad2_y (int idx)
{
    int bit = 1 << idx;
    float g = 0.0f;
    if (bit & 0x58)  // indices 3, 4, 6
        g = 1.0f;
    if (bit & 0xA1)  // indices 0, 5, 7
        g = -1.0f;
    return g;
}

// simplexnoise2 -- sfm_simplex.h:619-736, scalar path with the analytic
// derivative dropped (the value-only entry points never ask for it).
VK_NOISE_INLINE float
vk_noise_simplex2 (float x, float y, int seed)
{
    const float F2 = 0.366025403f;   // 0.5*(sqrt(3)-1)
    const float G2 = 0.211324865f;   // (3-sqrt(3))/6

    float s  = (x + y) * F2;
    float xs = x + s;
    float ys = y + s;
    int i    = vk_ifloor (xs);
    int j    = vk_ifloor (ys);

    float t  = (float)(i + j) * G2;
    float X0 = (float)i - t;
    float Y0 = (float)j - t;
    float x0 = x - X0;
    float y0 = y - Y0;

    int i1 = (x0 > y0) ? 1 : 0;
    int j1 = i1 ? 0 : 1;

    float x1 = x0 - (float)i1 + G2;
    float y1 = y0 - (float)j1 + G2;
    float x2 = x0 - 1.0f + 2.0f * G2;
    float y2 = y0 - 1.0f + 2.0f * G2;

    // scramble (i, j, seed) then h & 7: sfm_simplex.h:355-359 and 383-407.
    unsigned s0 = vk_bjfinal ((unsigned)i, (unsigned)j,
                              (unsigned)seed ^ 0xdeadbeefu);
    unsigned s1 = vk_bjfinal ((unsigned)(i + i1), (unsigned)(j + j1),
                              (unsigned)seed ^ 0xdeadbeefu);
    unsigned s2 = vk_bjfinal ((unsigned)(i + 1), (unsigned)(j + 1),
                              (unsigned)seed ^ 0xdeadbeefu);
    int idx0 = (int)(s0 & 7u);
    int idx1 = (int)(s1 & 7u);
    int idx2 = (int)(s2 & 7u);

    float t0 = 0.5f - x0 * x0 - y0 * y0;
    float t20 = t0 * t0;
    float t40 = t20 * t20;
    float n0 = t40 * (vk_simplex_grad2_x (idx0) * x0
                      + vk_simplex_grad2_y (idx0) * y0);
    if (t0 < 0.0f)
        n0 = 0.0f;

    float t1 = 0.5f - x1 * x1 - y1 * y1;
    float t21 = t1 * t1;
    float t41 = t21 * t21;
    float n1 = t41 * (vk_simplex_grad2_x (idx1) * x1
                      + vk_simplex_grad2_y (idx1) * y1);
    if (t1 < 0.0f)
        n1 = 0.0f;

    float t2 = 0.5f - x2 * x2 - y2 * y2;
    float t22 = t2 * t2;
    float t42 = t22 * t22;
    float n2 = t42 * (vk_simplex_grad2_x (idx2) * x2
                      + vk_simplex_grad2_y (idx2) * y2);
    if (t2 < 0.0f)
        n2 = 0.0f;

    return 64.0f * (n0 + n1 + n2);
}

// ---------------------------------------------------------------------------
// The rest of the lattice: 1D and 4D perlin, the 4-key hash, and the
// integer-hash family (cell / hash / null)
// ---------------------------------------------------------------------------
//
// The kernels above only cover the two-argument and point forms.  The other
// rows of opnoise.cpp's NOISE_IMPL matrix need three more pieces of the
// host's machinery:
//
//   * inthash over one key and over four keys (oslnoise.h:230-238, 262-274).
//     Four or more keys mix with bjmix before the final bjfinal, which is why
//     the 4D lattice is not a longer 3D lattice.
//   * IntHashNoiseBase::inthashVec (oslnoise.h:414-458): the vector result of
//     CellNoise/HashNoise does NOT slice one hash into bytes the way perlin's
//     HashVector does (oslnoise.h:1096-1127) -- it appends the channel as an
//     extra hash key, and for 3 and 4 keys uses specializations that reuse the
//     shared bjmix across the three channels.
//   * gradient tables for the 1D (oslnoise.h:927) and 4D (oslnoise.h:970) fields.

// bjmix (OIIO hash.h:167), Bob Jenkins' lookup3 mix, in place.
VK_NOISE_INLINE void
vk_bjmix (unsigned &a, unsigned &b, unsigned &c)
{
    a -= c;  a ^= vk_rotl32 (c, 4);  c += b;
    b -= a;  b ^= vk_rotl32 (a, 6);  a += c;
    c -= b;  c ^= vk_rotl32 (b, 8);  b += a;
    a -= c;  a ^= vk_rotl32 (c, 16); c += b;
    b -= a;  b ^= vk_rotl32 (a, 19); a += c;
    c -= b;  c ^= vk_rotl32 (b, 4);  b += a;
}

// inthash of one key (oslnoise.h:230-238): the seed rides in bjfinal's second
// and third argument rather than in a key.
VK_NOISE_INLINE unsigned
vk_lattice_hash1 (int x)
{
    unsigned start = 0xdeadbeefu + (1u << 2) + 13u;
    unsigned a     = start + (unsigned)x;
    return vk_bjfinal (a, start, start);
}

// inthash of four keys (oslnoise.h:262-274): mix, then fold the fourth key
// into `a` before the final.
VK_NOISE_INLINE unsigned
vk_lattice_hash4 (int x, int y, int z, int w)
{
    unsigned start = 0xdeadbeefu + (4u << 2) + 13u;
    unsigned a     = start + (unsigned)x;
    unsigned b     = start + (unsigned)y;
    unsigned c     = start + (unsigned)z;
    vk_bjmix (a, b, c);
    a += (unsigned)w;
    return vk_bjfinal (a, b, c);
}

// HashVector of a three-key lattice (oslnoise.h:419-437): one bjmix shared by
// all three channels, then the channel folded into `a`.
VK_NOISE_INLINE unsigned
vk_intnoise_key3 (int x, int y, int z, int ch)
{
    unsigned start = 0xdeadbeefu + (4u << 2) + 13u;
    unsigned a     = start + (unsigned)x;
    unsigned b     = start + (unsigned)y;
    unsigned c     = start + (unsigned)z;
    vk_bjmix (a, b, c);
    return vk_bjfinal (a + (unsigned)ch, b, c);
}

// HashVector of a four-key lattice (oslnoise.h:439-458): the channel folds
// into `b`, the fourth key into `a`.
VK_NOISE_INLINE unsigned
vk_intnoise_key4 (int x, int y, int z, int w, int ch)
{
    unsigned start = 0xdeadbeefu + (5u << 2) + 13u;
    unsigned a     = start + (unsigned)x;
    unsigned b     = start + (unsigned)y;
    unsigned c     = start + (unsigned)z;
    vk_bjmix (a, b, c);
    unsigned a2 = a + (unsigned)w;
    return vk_bjfinal (a2, b + (unsigned)ch, c);
}

// Channel `ch` of HashVector's byte slice (sliceup, oslnoise.h:1096-1103),
// for the perlin fields.  `ch < 0` is HashScalar, i.e. the whole hash.
VK_NOISE_INLINE int
vk_lattice_hash1_ch (int x, int ch)
{
    unsigned h = vk_lattice_hash1 (x);
    return ch < 0 ? (int)h : (int)((h >> (unsigned)(8 * ch)) & 0xFFu);
}

// The same with the keys reduced modulo the periods first.
VK_NOISE_INLINE int
vk_lattice_hash1_pch (int x, int px, int ch)
{
    return vk_lattice_hash1_ch (vk_imod_or_identity (x, px), ch);
}

VK_NOISE_INLINE int
vk_lattice_hash4_ch (int x, int y, int z, int w, int ch)
{
    unsigned h = vk_lattice_hash4 (x, y, z, w);
    return ch < 0 ? (int)h : (int)((h >> (unsigned)(8 * ch)) & 0xFFu);
}

VK_NOISE_INLINE int
vk_lattice_hash4_pch (int x, int y, int z, int w, int px, int py, int pz, int pw,
                      int ch)
{
    unsigned h = vk_lattice_hash4 (vk_imod_or_identity (x, px),
                                   vk_imod_or_identity (y, py),
                                   vk_imod_or_identity (z, pz),
                                   vk_imod_or_identity (w, pw));
    return ch < 0 ? (int)h : (int)((h >> (unsigned)(8 * ch)) & 0xFFu);
}

// HashNoise::transformToUint (oslnoise.h:477-483): the float's bit pattern,
// not its floor.  The int round trip below is exact in both directions --
// int -> unsigned is defined modulo 2^32, and clang's unsigned -> int on this
// target keeps the bits.
VK_NOISE_INLINE int
vk_float_bits (float x)
{
    return (int)__builtin_bit_cast (unsigned, x);
}

// CellNoise / HashNoise, one value out of one output channel.
// `ch < 0` is the scalar form (`osl_cellnoise_ff` and friends); 0..2 are the
// channels of the vector form, each with its own hash key.
VK_NOISE_INLINE float
vk_noise_cell1 (float x, int ch)
{
    int X      = vk_ifloor (x);
    unsigned h = ch < 0 ? vk_lattice_hash1 (X) : vk_lattice_hash2 (X, ch);
    return vk_bits_to_01 (h);
}

VK_NOISE_INLINE float
vk_noise_hash1 (float x, int ch)
{
    int X      = vk_float_bits (x);
    unsigned h = ch < 0 ? vk_lattice_hash1 (X) : vk_lattice_hash2 (X, ch);
    return vk_bits_to_01 (h);
}

VK_NOISE_INLINE float
vk_noise_cell3 (float x, float y, float z, int ch)
{
    int X      = vk_ifloor (x);
    int Y      = vk_ifloor (y);
    int Z      = vk_ifloor (z);
    unsigned h = ch < 0 ? (unsigned)vk_lattice_hash (X, Y, Z)
                        : vk_intnoise_key3 (X, Y, Z, ch);
    return vk_bits_to_01 (h);
}

VK_NOISE_INLINE float
vk_noise_hash3 (float x, float y, float z, int ch)
{
    int X      = vk_float_bits (x);
    int Y      = vk_float_bits (y);
    int Z      = vk_float_bits (z);
    unsigned h = ch < 0 ? (unsigned)vk_lattice_hash (X, Y, Z)
                        : vk_intnoise_key3 (X, Y, Z, ch);
    return vk_bits_to_01 (h);
}

VK_NOISE_INLINE float
vk_noise_cell4 (float x, float y, float z, float w, int ch)
{
    int X      = vk_ifloor (x);
    int Y      = vk_ifloor (y);
    int Z      = vk_ifloor (z);
    int W      = vk_ifloor (w);
    unsigned h = ch < 0 ? vk_lattice_hash4 (X, Y, Z, W)
                        : vk_intnoise_key4 (X, Y, Z, W, ch);
    return vk_bits_to_01 (h);
}

VK_NOISE_INLINE float
vk_noise_hash4 (float x, float y, float z, float w, int ch)
{
    int X      = vk_float_bits (x);
    int Y      = vk_float_bits (y);
    int Z      = vk_float_bits (z);
    int W      = vk_float_bits (w);
    unsigned h = ch < 0 ? vk_lattice_hash4 (X, Y, Z, W)
                        : vk_intnoise_key4 (X, Y, Z, W, ch);
    return vk_bits_to_01 (h);
}

// grad(hash,x): oslnoise.h:927-932, eight slopes of magnitude 1..8.
VK_NOISE_INLINE float
vk_noise_grad1 (int hash, float x)
{
    int h    = hash & 15;
    float g  = 1.0f + (float)(h & 7);
    if (h & 8)
        g = -g;
    return g * x;
}

// grad(hash,x,y,z,w): oslnoise.h:970-977, four of the hypercube's edges.
VK_NOISE_INLINE float
vk_noise_grad4 (int hash, float x, float y, float z, float w)
{
    int h    = hash & 31;
    float u  = (h < 24) ? x : y;
    float v  = (h < 16) ? y : z;
    float s  = (h < 8) ? z : w;
    float uu = (h & 1) ? -u : u;
    float vv = (h & 2) ? -v : v;
    float ss = (h & 4) ? -s : s;
    return uu + vv + ss;
}

// OIIO::trilerp on plain floats, same order as vk_noise_trilerp above.
VK_NOISE_INLINE float
vk_noise_trilerp1 (float v0, float v1, float v2, float v3, float v4, float v5,
                   float v6, float v7, float s, float t, float r)
{
    float s1 = 1.0f - s;
    float t1 = 1.0f - t;
    float r1 = 1.0f - r;
    float f0 = v0 * s1 + v1 * s;
    float f1 = v2 * s1 + v3 * s;
    float f2 = v4 * s1 + v5 * s;
    float f3 = v6 * s1 + v7 * s;
    float a  = t1 * f0 + t * f1;
    float b  = t1 * f2 + t * f3;
    return r1 * a + r * b;
}

// perlin (float&, HashScalar|HashVector, x): oslnoise.h:1327-1335 with
// grad at 927-932 and scale1 = 0.2500 (oslnoise.h:1035).
VK_NOISE_INLINE float
vk_noise_perlin1 (float x, int px, int ch)
{
    int X    = vk_ifloor (x);
    float fx = x - (float)X;
    float u  = vk_noise_fade1 (fx);

    float g0 = vk_noise_grad1 (vk_lattice_hash1_pch (X, px, ch), fx);
    float g1 = vk_noise_grad1 (vk_lattice_hash1_pch (X + 1, px, ch), fx - 1.0f);

    // OIIO::lerp is v0*(1-x) + v1*x (fmath.h:404-409), not v0+x*(v1-v0).
    return 0.25f * (g0 * (1.0f - u) + g1 * u);
}

// perlin (float&, hash, x, y, z, w): oslnoise.h:1504-1537 with grad at
// 970-977 and scale4 = 0.8344 (oslnoise.h:1041).  Sixteen lattice corners,
// trilinear in the first three axes, linear in the fourth.
VK_NOISE_INLINE float
vk_noise_perlin4 (float x, float y, float z, float w, int px, int py, int pz,
                  int pw, int ch)
{
    int X     = vk_ifloor (x);
    int Y     = vk_ifloor (y);
    int Z     = vk_ifloor (z);
    int W     = vk_ifloor (w);
    float fx  = x - (float)X;
    float fy  = y - (float)Y;
    float fz  = z - (float)Z;
    float fw  = w - (float)W;
    float u   = vk_noise_fade1 (fx);
    float v   = vk_noise_fade1 (fy);
    float t   = vk_noise_fade1 (fz);
    float s   = vk_noise_fade1 (fw);
    float fx1 = fx - 1.0f;
    float fy1 = fy - 1.0f;
    float fz1 = fz - 1.0f;
    float fw1 = fw - 1.0f;

    float a = vk_noise_trilerp1 (
        vk_noise_grad4 (vk_lattice_hash4_pch (X, Y, Z, W, px, py, pz, pw, ch), fx, fy, fz, fw),
        vk_noise_grad4 (vk_lattice_hash4_pch (X + 1, Y, Z, W, px, py, pz, pw, ch), fx1, fy, fz, fw),
        vk_noise_grad4 (vk_lattice_hash4_pch (X, Y + 1, Z, W, px, py, pz, pw, ch), fx, fy1, fz, fw),
        vk_noise_grad4 (vk_lattice_hash4_pch (X + 1, Y + 1, Z, W, px, py, pz, pw, ch), fx1, fy1, fz, fw),
        vk_noise_grad4 (vk_lattice_hash4_pch (X, Y, Z + 1, W, px, py, pz, pw, ch), fx, fy, fz1, fw),
        vk_noise_grad4 (vk_lattice_hash4_pch (X + 1, Y, Z + 1, W, px, py, pz, pw, ch), fx1, fy, fz1, fw),
        vk_noise_grad4 (vk_lattice_hash4_pch (X, Y + 1, Z + 1, W, px, py, pz, pw, ch), fx, fy1, fz1, fw),
        vk_noise_grad4 (vk_lattice_hash4_pch (X + 1, Y + 1, Z + 1, W, px, py, pz, pw, ch), fx1, fy1, fz1, fw),
        u, v, t);

    float b = vk_noise_trilerp1 (
        vk_noise_grad4 (vk_lattice_hash4_pch (X, Y, Z, W + 1, px, py, pz, pw, ch), fx, fy, fz, fw1),
        vk_noise_grad4 (vk_lattice_hash4_pch (X + 1, Y, Z, W + 1, px, py, pz, pw, ch), fx1, fy, fz, fw1),
        vk_noise_grad4 (vk_lattice_hash4_pch (X, Y + 1, Z, W + 1, px, py, pz, pw, ch), fx, fy1, fz, fw1),
        vk_noise_grad4 (vk_lattice_hash4_pch (X + 1, Y + 1, Z, W + 1, px, py, pz, pw, ch), fx1, fy1, fz, fw1),
        vk_noise_grad4 (vk_lattice_hash4_pch (X, Y, Z + 1, W + 1, px, py, pz, pw, ch), fx, fy, fz1, fw1),
        vk_noise_grad4 (vk_lattice_hash4_pch (X + 1, Y, Z + 1, W + 1, px, py, pz, pw, ch), fx1, fy, fz1, fw1),
        vk_noise_grad4 (vk_lattice_hash4_pch (X, Y + 1, Z + 1, W + 1, px, py, pz, pw, ch), fx, fy1, fz1, fw1),
        vk_noise_grad4 (vk_lattice_hash4_pch (X + 1, Y + 1, Z + 1, W + 1, px, py, pz, pw, ch), fx1, fy1, fz1, fw1),
        u, v, t);

    return 0.8344f * (a * (1.0f - s) + b * s);
}

// grad1 of the simplex fields: scramble (i, seed) then the 1..8 magnitude ladder
// (sfm_simplex.h:343-371).
VK_NOISE_INLINE float
vk_simplex_grad1 (int i, int seed)
{
    unsigned h = vk_bjfinal ((unsigned)i, (unsigned)seed, 0xdeadbeefu);
    float g    = 1.0f + (float)(h & 7u);
    if (h & 8u)
        g = -g;
    return g;
}

// 1D simplex, sfm_simplex.h:569-612 (scale 0.36, two corners, no clamping
// because |x0| <= 1 always puts both radii inside the kernel).
VK_NOISE_INLINE float
vk_noise_simplex1 (float x, int seed)
{
    int i0 = vk_ifloor (x);
    int i1 = i0 + 1;
    float x0 = x - (float)i0;
    float x1 = x0 - 1.0f;

    float x20 = x0 * x0;
    float t0  = 1.0f - x20;
    float t20 = t0 * t0;
    float t40 = t20 * t20;
    float n0  = t40 * vk_simplex_grad1 (i0, seed) * x0;

    float x21 = x1 * x1;
    float t1  = 1.0f - x21;
    float t21 = t1 * t1;
    float t41 = t21 * t21;
    float n1  = t41 * vk_simplex_grad1 (i1, seed) * x1;

    return 0.36f * (n0 + n1);
}

// 3D simplex gradients: fast_simplex::grad3 (sfm_simplex.h:409-444) with
// fast_grad3::lut_wide (sfm_simplex.h:131-139) folded into the masks clang
// derives for it.  Sixteen directions, one component at a time.
VK_NOISE_INLINE float
vk_simplex_grad3_x (int idx)
{
    int bit = 1 << idx;
    float g = 0.0f;
    if (bit & 0x1311)  // indices 0, 4, 8, 9, 12
        g = 1.0f;
    if (bit & 0x2C44)  // indices 2, 6, 10, 11, 13
        g = -1.0f;
    return g;
}

VK_NOISE_INLINE float
vk_simplex_grad3_y (int idx)
{
    int bit = 1 << idx;
    float g = 0.0f;
    if (bit & 0x4622)  // indices 1, 5, 9, 10, 14
        g = 1.0f;
    if (bit & 0x8988)  // indices 3, 7, 8, 11, 15
        g = -1.0f;
    return g;
}

VK_NOISE_INLINE float
vk_simplex_grad3_z (int idx)
{
    int bit = 1 << idx;
    float g = 0.0f;
    if (bit & 0x300F)  // indices 0, 1, 2, 3, 12, 13
        g = 1.0f;
    if (bit & 0xC0F0)  // indices 4, 5, 6, 7, 14, 15
        g = -1.0f;
    return g;
}

// 3D simplex, sfm_simplex.h:741-901, value only.  The tetrahedron corner
// choice is the bit logic the host uses (sfm_simplex.h:775-786); scale 68.
VK_NOISE_INLINE float
vk_noise_simplex3 (float x, float y, float z, int seed)
{
    const float F3 = 0.333333333f;  // 1/3
    const float G3 = 0.166666667f;  // 1/6

    float s  = (x + y + z) * F3;
    float xs = x + s;
    float ys = y + s;
    float zs = z + s;

    int i = vk_ifloor (xs);
    int j = vk_ifloor (ys);
    int k = vk_ifloor (zs);

    float t  = (float)(i + j + k) * G3;
    float X0 = (float)i - t;
    float Y0 = (float)j - t;
    float Z0 = (float)k - t;

    float x0 = x - X0;
    float y0 = y - Y0;
    float z0 = z - Z0;

    int bg0  = (x0 >= y0) ? 1 : 0;
    int bg1  = (y0 >= z0) ? 1 : 0;
    int bg2  = (x0 >= z0) ? 1 : 0;
    int nbg0 = 1 - bg0;
    int nbg1 = 1 - bg1;
    int nbg2 = 1 - bg2;
    int i1   = bg0 & (bg1 | bg2);
    int j1   = nbg0 & bg1;
    int k1   = nbg1 & ((bg0 & nbg2) | nbg0);
    int i2   = bg0 | (bg1 & bg2);
    int j2   = bg1 | nbg0;
    int k2   = (bg0 & nbg1) | (nbg0 & (nbg1 | nbg2));

    float x1 = x0 - (float)i1 + G3;
    float y1 = y0 - (float)j1 + G3;
    float z1 = z0 - (float)k1 + G3;
    float x2 = x0 - (float)i2 + 2.0f * G3;
    float y2 = y0 - (float)j2 + 2.0f * G3;
    float z2 = z0 - (float)k2 + 2.0f * G3;
    float x3 = x0 - 1.0f + 3.0f * G3;
    float y3 = y0 - 1.0f + 3.0f * G3;
    float z3 = z0 - 1.0f + 3.0f * G3;

    // grad3 (i,j,k) is scramble(i, j, scramble(k, seed)); the inner scramble
    // feeds the outer's third argument (sfm_simplex.h:355-359, 411-413).
    unsigned inner0 = vk_bjfinal ((unsigned)k, (unsigned)seed, 0xdeadbeefu);
    unsigned inner1 = vk_bjfinal ((unsigned)(k + k1), (unsigned)seed, 0xdeadbeefu);
    unsigned inner2 = vk_bjfinal ((unsigned)(k + k2), (unsigned)seed, 0xdeadbeefu);
    unsigned inner3 = vk_bjfinal ((unsigned)(k + 1), (unsigned)seed, 0xdeadbeefu);
    int idx0 = (int)(vk_bjfinal ((unsigned)i, (unsigned)j, inner0 ^ 0xdeadbeefu) & 15u);
    int idx1 = (int)(vk_bjfinal ((unsigned)(i + i1), (unsigned)(j + j1),
                                 inner1 ^ 0xdeadbeefu) & 15u);
    int idx2 = (int)(vk_bjfinal ((unsigned)(i + i2), (unsigned)(j + j2),
                                 inner2 ^ 0xdeadbeefu) & 15u);
    int idx3 = (int)(vk_bjfinal ((unsigned)(i + 1), (unsigned)(j + 1),
                                 inner3 ^ 0xdeadbeefu) & 15u);

    float t0 = 0.5f - x0 * x0 - y0 * y0 - z0 * z0;
    float t20 = t0 * t0;
    float t40 = t20 * t20;
    float n0 = t40 * (vk_simplex_grad3_x (idx0) * x0
                      + vk_simplex_grad3_y (idx0) * y0
                      + vk_simplex_grad3_z (idx0) * z0);
    if (t0 < 0.0f)
        n0 = 0.0f;

    float t1 = 0.5f - x1 * x1 - y1 * y1 - z1 * z1;
    float t21 = t1 * t1;
    float t41 = t21 * t21;
    float n1 = t41 * (vk_simplex_grad3_x (idx1) * x1
                      + vk_simplex_grad3_y (idx1) * y1
                      + vk_simplex_grad3_z (idx1) * z1);
    if (t1 < 0.0f)
        n1 = 0.0f;

    float t2 = 0.5f - x2 * x2 - y2 * y2 - z2 * z2;
    float t22 = t2 * t2;
    float t42 = t22 * t22;
    float n2 = t42 * (vk_simplex_grad3_x (idx2) * x2
                      + vk_simplex_grad3_y (idx2) * y2
                      + vk_simplex_grad3_z (idx2) * z2);
    if (t2 < 0.0f)
        n2 = 0.0f;

    float t3 = 0.5f - x3 * x3 - y3 * y3 - z3 * z3;
    float t23 = t3 * t3;
    float t43 = t23 * t23;
    float n3 = t43 * (vk_simplex_grad3_x (idx3) * x3
                      + vk_simplex_grad3_y (idx3) * y3
                      + vk_simplex_grad3_z (idx3) * z3);
    if (t3 < 0.0f)
        n3 = 0.0f;

    return 68.0f * (n0 + n1 + n2 + n3);
}

// HashNoise on two floats: HashNoise::operator()(Vec3&, float, float) is
// CellNoise's hash path with the bits of the floats as keys (oslnoise.h:370-372,
// 477-483), so only the key derivation differs from vk_noise_cell2.
VK_NOISE_INLINE float
vk_noise_hash2 (float x, float y, int ch)
{
    int X      = vk_float_bits (x);
    int Y      = vk_float_bits (y);
    unsigned h = ch < 0 ? (unsigned)vk_lattice_hash2 (X, Y)
                        : (unsigned)vk_lattice_hash (X, Y, ch);
    return vk_bits_to_01 (h);
}

// 4D simplex gradients: fast_simplex::grad4 (sfm_simplex.h:446-486) with
// fast_grad4::lut_wide (sfm_simplex.h:185-193) folded into its masks -- the
// tesseract's 32 edge directions.
VK_NOISE_INLINE float
vk_simplex_grad4_x (int idx)
{
    unsigned bit = 1u << (unsigned)idx;
    float g      = 0.0f;
    if (bit & 0x0F0F0F00u)
        g = 1.0f;
    if (bit & 0xF0F0F000u)
        g = -1.0f;
    return g;
}

VK_NOISE_INLINE float
vk_simplex_grad4_y (int idx)
{
    unsigned bit = 1u << (unsigned)idx;
    float g      = 0.0f;
    if (bit & 0x3333000Fu)
        g = 1.0f;
    if (bit & 0xCCCC00F0u)
        g = -1.0f;
    return g;
}

VK_NOISE_INLINE float
vk_simplex_grad4_z (int idx)
{
    unsigned bit = 1u << (unsigned)idx;
    float g      = 0.0f;
    if (bit & 0x55003333u)
        g = 1.0f;
    if (bit & 0xAA00CCCCu)
        g = -1.0f;
    return g;
}

VK_NOISE_INLINE float
vk_simplex_grad4_w (int idx)
{
    unsigned bit = 1u << (unsigned)idx;
    float g      = 0.0f;
    if (bit & 0x00555555u)
        g = 1.0f;
    if (bit & 0x00AAAAAAu)
        g = -1.0f;
    return g;
}

// 4D simplex, sfm_simplex.h:968-1145, value only.  The fifth corner carries
// all-ones offsets, so only three corners are ranked.  Ranking by counting
// "how many coordinates is this bigger than" is equivalent to the host's
// 64-bit LUT masks (sfm_simplex.h:1054-1070): both pick the same three
// permutations, and the offsets themselves are integers, so the float results
// are identical.
VK_NOISE_INLINE float
vk_noise_simplex4 (float x, float y, float z, float w, int seed)
{
    const float F4 = 0.309016994f;  // (sqrt(5)-1)/4
    const float G4 = 0.138196601f;  // (5-sqrt(5))/20

    float s  = (x + y + z + w) * F4;
    float xs = x + s;
    float ys = y + s;
    float zs = z + s;
    float ws = w + s;

    int i = vk_ifloor (xs);
    int j = vk_ifloor (ys);
    int k = vk_ifloor (zs);
    int l = vk_ifloor (ws);

    float t  = (float)(i + j + k + l) * G4;
    float X0 = (float)i - t;
    float Y0 = (float)j - t;
    float Z0 = (float)k - t;
    float W0 = (float)l - t;

    float x0 = x - X0;
    float y0 = y - Y0;
    float z0 = z - Z0;
    float w0 = w - W0;

    int rankx = 0;
    int ranky = 0;
    int rankz = 0;
    int rankw = 0;
    if (x0 > y0)
        ++rankx;
    else
        ++ranky;
    if (x0 > z0)
        ++rankx;
    else
        ++rankz;
    if (x0 > w0)
        ++rankx;
    else
        ++rankw;
    if (y0 > z0)
        ++ranky;
    else
        ++rankz;
    if (y0 > w0)
        ++ranky;
    else
        ++rankw;
    if (z0 > w0)
        ++rankz;
    else
        ++rankw;

    int i1 = (rankx >= 3) ? 1 : 0;
    int j1 = (ranky >= 3) ? 1 : 0;
    int k1 = (rankz >= 3) ? 1 : 0;
    int l1 = (rankw >= 3) ? 1 : 0;
    int i2 = (rankx >= 2) ? 1 : 0;
    int j2 = (ranky >= 2) ? 1 : 0;
    int k2 = (rankz >= 2) ? 1 : 0;
    int l2 = (rankw >= 2) ? 1 : 0;
    int i3 = (rankx >= 1) ? 1 : 0;
    int j3 = (ranky >= 1) ? 1 : 0;
    int k3 = (rankz >= 1) ? 1 : 0;
    int l3 = (rankw >= 1) ? 1 : 0;

    float x1 = x0 - (float)i1 + G4;
    float y1 = y0 - (float)j1 + G4;
    float z1 = z0 - (float)k1 + G4;
    float w1 = w0 - (float)l1 + G4;
    float x2 = x0 - (float)i2 + 2.0f * G4;
    float y2 = y0 - (float)j2 + 2.0f * G4;
    float z2 = z0 - (float)k2 + 2.0f * G4;
    float w2 = w0 - (float)l2 + 2.0f * G4;
    float x3 = x0 - (float)i3 + 3.0f * G4;
    float y3 = y0 - (float)j3 + 3.0f * G4;
    float z3 = z0 - (float)k3 + 3.0f * G4;
    float w3 = w0 - (float)l3 + 3.0f * G4;
    float x4 = x0 - 1.0f + 4.0f * G4;
    float y4 = y0 - 1.0f + 4.0f * G4;
    float z4 = z0 - 1.0f + 4.0f * G4;
    float w4 = w0 - 1.0f + 4.0f * G4;

    // grad4 (i,j,k,l) is scramble(i, j, scramble(k, l, seed)) (sfm_simplex.h:447-450).
    unsigned inner0 = vk_bjfinal ((unsigned)k, (unsigned)l, (unsigned)seed ^ 0xdeadbeefu);
    unsigned inner1 = vk_bjfinal ((unsigned)(k + k1), (unsigned)(l + l1), (unsigned)seed ^ 0xdeadbeefu);
    unsigned inner2 = vk_bjfinal ((unsigned)(k + k2), (unsigned)(l + l2), (unsigned)seed ^ 0xdeadbeefu);
    unsigned inner3 = vk_bjfinal ((unsigned)(k + k3), (unsigned)(l + l3), (unsigned)seed ^ 0xdeadbeefu);
    unsigned inner4 = vk_bjfinal ((unsigned)(k + 1), (unsigned)(l + 1), (unsigned)seed ^ 0xdeadbeefu);
    int idx0 = (int)(vk_bjfinal ((unsigned)i, (unsigned)j, inner0 ^ 0xdeadbeefu) & 31u);
    int idx1 = (int)(vk_bjfinal ((unsigned)(i + i1), (unsigned)(j + j1), inner1 ^ 0xdeadbeefu) & 31u);
    int idx2 = (int)(vk_bjfinal ((unsigned)(i + i2), (unsigned)(j + j2), inner2 ^ 0xdeadbeefu) & 31u);
    int idx3 = (int)(vk_bjfinal ((unsigned)(i + i3), (unsigned)(j + j3), inner3 ^ 0xdeadbeefu) & 31u);
    int idx4 = (int)(vk_bjfinal ((unsigned)(i + 1), (unsigned)(j + 1), inner4 ^ 0xdeadbeefu) & 31u);

    float t0 = 0.5f - x0 * x0 - y0 * y0 - z0 * z0 - w0 * w0;
    float t20 = t0 * t0;
    float t40 = t20 * t20;
    float n0 = t40 * (vk_simplex_grad4_x (idx0) * x0 + vk_simplex_grad4_y (idx0) * y0
                      + vk_simplex_grad4_z (idx0) * z0 + vk_simplex_grad4_w (idx0) * w0);
    if (t0 < 0.0f)
        n0 = 0.0f;

    float t1 = 0.5f - x1 * x1 - y1 * y1 - z1 * z1 - w1 * w1;
    float t21 = t1 * t1;
    float t41 = t21 * t21;
    float n1 = t41 * (vk_simplex_grad4_x (idx1) * x1 + vk_simplex_grad4_y (idx1) * y1
                      + vk_simplex_grad4_z (idx1) * z1 + vk_simplex_grad4_w (idx1) * w1);
    if (t1 < 0.0f)
        n1 = 0.0f;

    float t2 = 0.5f - x2 * x2 - y2 * y2 - z2 * z2 - w2 * w2;
    float t22 = t2 * t2;
    float t42 = t22 * t22;
    float n2 = t42 * (vk_simplex_grad4_x (idx2) * x2 + vk_simplex_grad4_y (idx2) * y2
                      + vk_simplex_grad4_z (idx2) * z2 + vk_simplex_grad4_w (idx2) * w2);
    if (t2 < 0.0f)
        n2 = 0.0f;

    float t3 = 0.5f - x3 * x3 - y3 * y3 - z3 * z3 - w3 * w3;
    float t23 = t3 * t3;
    float t43 = t23 * t23;
    float n3 = t43 * (vk_simplex_grad4_x (idx3) * x3 + vk_simplex_grad4_y (idx3) * y3
                      + vk_simplex_grad4_z (idx3) * z3 + vk_simplex_grad4_w (idx3) * w3);
    if (t3 < 0.0f)
        n3 = 0.0f;

    float t4 = 0.5f - x4 * x4 - y4 * y4 - z4 * z4 - w4 * w4;
    float t24 = t4 * t4;
    float t44 = t24 * t24;
    float n4 = t44 * (vk_simplex_grad4_x (idx4) * x4 + vk_simplex_grad4_y (idx4) * y4
                      + vk_simplex_grad4_z (idx4) * z4 + vk_simplex_grad4_w (idx4) * w4);
    if (t4 < 0.0f)
        n4 = 0.0f;

    return 54.0f * (n0 + n1 + n2 + n3 + n4);
}

}  // namespace


extern "C" {

// ---------------------------------------------------------------------------
// Per-invocation arena
// ---------------------------------------------------------------------------

/// Backing store for locals that the Vulkan legalizer turned from `alloca`
/// into a call.
///
/// An `alloca` produces a pointer in the Private address space, and the shader
/// body keeps every pointer in address space 1 (the one storage buffer), so a
/// stack object could never be handed to anything without an address-space
/// cast -- which Vulkan SPIR-V has no instruction for.  Allocating the object
/// out of the same per-invocation arena as the closures sidesteps that
/// entirely: the pointer it returns is in the storage buffer like every other
/// pointer in the shader.
///
/// The arena is a plain bump allocator.  The base is 16-byte aligned
/// (vulkan_types.h) and every allocation size is rounded to 16, so the cursor
/// never needs rounding up, and no pointer is ever converted to an integer.
GlobalPtr
osl_vk_arena_alloc(GlobalPtr sg_, long long size, long long /*align*/)
{
    if (size < 16)
        size = 16;
    size = (size + 15) & ~15ll;

    return arena_bump(sg_, size, (long long*)0);
}


// ---------------------------------------------------------------------------
// Closure allocation
// ---------------------------------------------------------------------------

/// Allocate a closure component with an explicit weight.
///
/// A black weight still gets a component, carrying a zero weight.  It used to
/// return a null pointer (the CPU does that, and OSL's front end then emits
/// `if (comp) { ... }` around the result), but a null test on a device pointer
/// is an `OpPtrNotEqual`, and SPIR-V only allows one with
/// `CapabilityVariablePointers` -- exactly the capability Intel's driver aborts
/// on at pipeline creation.  So the device module keeps the invariant that no
/// pointer is ever null: a black weight becomes a zero-weight component that
/// contributes nothing.  vulkan_module.cpp folds the now-constant null tests
/// away on the strength of that invariant.
GlobalPtr
osl_allocate_weighted_closure_component(GlobalPtr sg_, int id, int size,
                                        const GlobalPtr w)
{
    GlobalVec3CPtr wc = (GlobalVec3CPtr)w;

    if (size < 4)
        size = 4;

    // A Vec3 cannot be copy-constructed across address spaces (its constructor
    // would have to bind a reference into the storage buffer), so copy by field.
    Vec3 wv;
    wv.x = wc->x;
    wv.y = wc->y;
    wv.z = wc->z;
    return closure_component_allot(sg_, id, (long long)size, wv, true);
}


/// Unweighted variant: the component is implicitly weighted (1,1,1).
GlobalPtr
osl_allocate_closure_component(GlobalPtr sg_, int id, int size)
{
    if (size < 4)
        size = 4;

    Vec3 w = { 1.0f, 1.0f, 1.0f };
    return closure_component_allot(sg_, id, (long long)size, w, true);
}


// ---------------------------------------------------------------------------
// Closure multiplication by a color
// ---------------------------------------------------------------------------

/// A closure tree scaled by a weight.  The CPU's `ClosureMul` layout (id at 0,
/// Color3 weight at +4, child pointer at +16) with an arena *offset* where the
/// pointer would be -- the same trick the ADD node below uses, and the only
/// shape clspv can compile.
struct ClosureMulVK {
    int id;
    Vec3 weight;        // 12 bytes at +4, so the child lands at +16
    long long closure;  // arena offset, not a pointer
};
static_assert(sizeof(ClosureMulVK) == 24, "mul node keeps the CPU layout");

/// Lay a MUL node down and publish it as the arena root.  `arena_bump()`
/// assumes allocations are multiples of 16, so 24 bytes are rounded to 32.
/// The weight is passed as three scalars rather than a `Vec3&`: binding a
/// reference into the storage buffer is exactly what the component alloter
/// avoids above.
static GlobalPtr
closure_mul_allot(GlobalPtr sg, GlobalPtr a, float wx, float wy, float wz)
{
    long long off      = 0;
    GlobalPtr p        = arena_bump(sg, (24 + 15) & ~15ll, &off);
    ClosureMulVK* node = (ClosureMulVK*)p;
    node->id           = kClosureMulID;
    node->weight.x     = wx;
    node->weight.y     = wy;
    node->weight.z     = wz;
    node->closure      = (long long)((GlobalPtr)a - ((GlobalPtr)sg + kOffPool));
    arena_set_root(sg, off);
    return p;
}

/// Scale a closure tree by a color.
///
/// Mirrors osl_mul_closure_color() in src/testrender/cuda/rend_lib.cu, except
/// that the CUDA version pushes a ClosureMul node holding a pointer to the
/// subtree.  A node like that is a pointer stored in memory, which is the one
/// thing clspv cannot compile (see the arena comment above), so the node keeps
/// an arena *offset* instead -- exactly the encoding `osl_add_closure_closure`
/// uses for its two children.
///
/// A single component still folds the weight in place (cheap, and the result is
/// indistinguishable from a MUL node).  A closure tree (id < 0) gets a real
/// MUL node: folding the weight into its leaves would mutate components the
/// shader may well use again unscaled (`closure color c = a + b; Ci = 0.5*c +
/// c;` would then come back with both terms scaled), and returning the tree
/// unchanged -- which is what this used to do -- silently drops the weight, so
/// `Ci = 0.5 * (transparent() + anisotropic_vdf(...))` behaved like
/// `1.0 * (...)` on the device.  Every evaluator on this side
/// (`med_data_vk`, `collect_closure_entries`, `layer_alpha_vk` and the
/// background walk) already walks a MUL node.
GlobalPtr
osl_mul_closure_color(GlobalPtr sg_, GlobalPtr a, const GlobalPtr w)
{
    GlobalVec3CPtr wc = (GlobalVec3CPtr)w;

    if (wc->x == 1.0f && wc->y == 1.0f && wc->z == 1.0f)
        return a;

    GlobalComponentPtr comp = (GlobalComponentPtr)a;
    if (comp->id < 0)
        return closure_mul_allot(sg_, a, wc->x, wc->y, wc->z);

    comp->w.x *= wc->x;
    comp->w.y *= wc->y;
    comp->w.z *= wc->z;
    // Re-publish this component as the root closure.
    //
    // The last operation of a shader like `Ci = Cs * diffuse(N)` is *this* call,
    // so its return value is what ends up in Ci.  OSL materialises that store
    // as "record the offset of the pointer being stored", and a pointer that
    // came out of a function call has no traceable offset in the IR -- the
    // legalizer then has nothing to store and the shader is left with no
    // closure at all.  Recomputing the offset here (pointer difference inside
    // the same arena is legal in address space 1) and publishing it makes the
    // store a no-op instead of a miss.
    arena_set_root(sg_, (long long)((GlobalPtr)a
                                    - ((GlobalPtr)sg_ + kOffPool)));
    return a;
}


/// Scalar variant: `closure * float`, which OSL emits for `Ci = ward(...)*0.8` /
/// `Ci = 2.0 * diffuse(N)`.  Same rule as the color version -- a component folds
/// its weight in place, a closure tree gets a real MUL node.
GlobalPtr
osl_mul_closure_float(GlobalPtr sg_, GlobalPtr a, float w)
{
    if (w == 1.0f)
        return a;

    GlobalComponentPtr comp = (GlobalComponentPtr)a;
    if (comp->id < 0)
        return closure_mul_allot(sg_, a, w, w, w);

    comp->w.x *= w;
    comp->w.y *= w;
    comp->w.z *= w;
    arena_set_root(sg_, (long long)((GlobalPtr)a
                                    - ((GlobalPtr)sg_ + kOffPool)));
    return a;
}


// ---------------------------------------------------------------------------
// Closure addition
// ---------------------------------------------------------------------------
//
// `a + b` for closures, which OSL emits for every shader that builds more than
// one closure (envmap's `Kb*c*color(1,1,0)*background() + Kb*c*color(0,0,1)*
// background()` is the shortest example).
//
// The CPU version (opclosure.cpp:19) allocates a ClosureAdd node holding two
// `ClosureColor*`.  That shape -- a pointer stored in memory -- is exactly what
// clspv cannot compile (see the arena comment above), so the node keeps the two
// *arena offsets* instead.  Nothing outside this file and vulkan_render.cpp ever
// looks inside an ADD node, so the encoding stays internal: the kernel's
// background evaluator walks it with offsets, the same way it walks a
// component.  The node keeps the CPU's 24-byte layout (id at 0, then the two
// 8-byte fields) so an offset is stored exactly where a pointer would be.
struct ClosureAddVK {
    int id;
    long long closureA;  // arena offset, not a pointer
    long long closureB;  // arena offset, not a pointer
};
static_assert(sizeof(ClosureAddVK) == 24, "add node keeps the CPU layout");

GlobalPtr
osl_add_closure_closure(GlobalPtr sg_, GlobalPtr a, GlobalPtr b)
{
    // 24 bytes rounded up to 32: arena_bump() assumes every allocation is a
    // multiple of 16 so the next component keeps its 16-byte alignment.
    long long off       = 0;
    GlobalPtr p         = arena_bump(sg_, (24 + 15) & ~15ll, &off);
    ClosureAddVK* node  = (ClosureAddVK*)p;
    node->id            = kClosureAddID;
    node->closureA = (long long)((GlobalPtr)a - ((GlobalPtr)sg_ + kOffPool));
    node->closureB = (long long)((GlobalPtr)b - ((GlobalPtr)sg_ + kOffPool));
    // Same root re-publish as the MUL paths: this call is typically the last
    // operation before the shader stores its Ci, and the offset of a value
    // returned by a call is otherwise untraceable in the IR.
    arena_set_root(sg_, off);
    return p;
}


// ---------------------------------------------------------------------------
// normalize(vector)
// ---------------------------------------------------------------------------

/// llvm_ops.cpp:888 osl_normalize_vv, verbatim apart from the address space.
/// A zero-length vector normalises to zero rather than to a NaN, which is what
/// keeps `normalize(dPdu)` harmless on geometry with no parametric derivative
/// (a quad's dPdu is fine, a sphere's is tangent, a triangle soup's may be 0).
void
osl_normalize_vv(GlobalPtr result, GlobalPtr a)
{
    GlobalVec3CPtr src = (GlobalVec3CPtr)a;
    float x = src->x, y = src->y, z = src->z;
    float len = __builtin_sqrtf(x * x + y * y + z * z);
    if (len > 0.0f) {
        float invlen = 1.0f / len;
        x *= invlen;
        y *= invlen;
        z *= invlen;
    } else {
        x = y = z = 0.0f;
    }
    GlobalFloatPtr dst = (GlobalFloatPtr)result;
    dst[0] = x;
    dst[1] = y;
    dst[2] = z;
}


/// llvm_ops.cpp:674 (MAKE_BINARY_PERCOMPONENT_OP(fmod, safe_fmod, safe_fmod))
/// resolves `a % b` on floats to this.  The body is OIIO::safe_fmod
/// (fmath.h): truncate a/b to an int and subtract, with 0 on a zero divisor --
/// *not* `fmodf`, which rounds differently for negatives.
float
osl_fmod_fff(float a, float b)
{
    if (b != 0.0f) {
        int n = (int)(a / b);
        return a - (float)n * b;
    }
    return 0.0f;
}


// ---------------------------------------------------------------------------
// safe division
// ---------------------------------------------------------------------------

/// `x / y` with the convention that a zero denominator yields zero.
///
/// OSL normally emits this inline from its code generator, but the Vulkan
/// pipeline compiles the group IR as-is, so the call has to resolve to a real
/// definition here (same convention as osl_safe_div_fff in llvm_ops.cpp).
float
osl_safe_div_fff(float a, float b)
{
    return (b == 0.0f) ? 0.0f : a / b;
}


// ---------------------------------------------------------------------------
// Texture options
// ---------------------------------------------------------------------------

// The texture path is not wired to a device image yet (see the note at
// osl_texture below), so nothing ever reads the options struct back.  Going
// through the setters would still be pointless work, but the call has to exist
// so the module links; it is deliberately a no-op rather than a memset over a
// struct whose size we cannot see from here.
void
osl_init_texture_options(GlobalPtr opt, GlobalPtr sg)
{
    (void)opt;
    (void)sg;
}


// ---------------------------------------------------------------------------
// Texture lookup
// ---------------------------------------------------------------------------
//
// Textures live in the same storage buffer as the ShadeBlock, at fixed offsets,
// so the kernel needs no second argument and no second descriptor: the host
// uploads a table plus decoded RGBA32F pixels, and this function reaches them
// by pointer arithmetic from the block it was handed.  The three constants
// below are an ABI contract with VulkanShading::set_textures() in
// src/testrender/vulkan_shading.cpp.
//
//   [fp.tex_table_offset, +16*40)   slots: { u64 hash | i32 w | i32 h | i64 off |
//                                        i32 channels | i32 nlevels | pad }
//   [fp.tex_table_offset + 16*40, ...)  texels, addressed by slot.offset
//
// What this does NOT do, and therefore diverges from the CPU render: it does
// not build OIIO's anisotropy ellipse (it uses the s and t footprints only),
// and it only honours clamp wrap.  `texture(filename, u, v)` in the test scenes
// stays inside [0,1], so clamp is the right boundary behaviour there.

const int kMaxTextures    = 16;

// One slot per texture.  The mip chain length is in nlevels; level k starts at
// offset + sum of the byte sizes of levels 0..k-1, with level k being
// max(1, width >> k) x max(1, height >> k), which is how the host uploads it.
struct alignas(8) TexSlot {
    unsigned long long hash;
    int width;
    int height;
    long long offset;
    int channels;
    int nlevels;
    int pad0;
    int pad1;
};

typedef VK_GLOBAL const TexSlot* GlobalTexSlotCPtr;

static_assert(sizeof(TexSlot) == 40, "TexSlot must stay 40 bytes");

/// Upper bound on the decoded-texel area.  The frame buffer is sized from the
/// scene, so this does not describe it: it only has to be far larger than any
/// real mip chain and far smaller than an address, so that a slot whose
/// `offset` was never written is rejected instead of turned into a pointer past
/// the end of the buffer.
const long long kTexDataBytesMax = 512ll << 20;

/// Number of levels a `w`x`h` chain can have, i.e. the point at which both
/// dimensions have been halved down to one.
static int
tex_chain_levels(int w, int h)
{
    int n = 1;
    while ((w > 1 || h > 1) && n < 32) {
        w = w > 1 ? w >> 1 : 1;
        h = h > 1 ? h >> 1 : 1;
        ++n;
    }
    return n;
}

/// Address of level `lv` of a chain stored at `data_off` bytes into the buffer,
/// or null when that level is not part of the chain.
///
/// The level a lookup lands on is chosen from the derivatives, and the chain
/// length comes from the host-written slot, so this is the one place where a
/// mismatch between the two would otherwise form an address outside the decoded
/// texels: on the device that is not a wrong pixel, it is a lost device.  A
/// caller that gets null falls back to level 0, which is always present.
static GlobalFloatCPtr
tex_level_ptr(GlobalCPtr block, long long data_off, int w, int h, int tch,
              int nlv, int lv, int* lw_out, int* lh_out)
{
    if (lv < 0 || lv >= nlv || tch < 1 || tch > 4)
        return 0;
    long long rel = 0;
    int lw = w, lh = h;
    for (int k = 0; k < lv; ++k) {
        rel += (long long)lw * (long long)lh * (long long)tch * 4ll;
        lw = lw > 1 ? lw >> 1 : 1;
        lh = lh > 1 ? lh >> 1 : 1;
    }
    *lw_out = lw;
    *lh_out = lh;
    if (data_off < 0 || data_off + rel >= kTexDataBytesMax)
        return 0;
    return (GlobalFloatCPtr)(block + data_off + rel);
}

static int
floori(float v)
{
    // Saturate before converting.  A tap coordinate is `s + pos * major`, and
    // `major` is capped at 1000 texels, so a grazing footprint legitimately
    // asks for a coordinate far outside the image -- but never for one outside
    // the range an int can hold, and a float-to-int conversion out of range is
    // undefined: on the device it comes back as the integer's sign bit, and
    // `x0 + 1` on top of that is what the tap code then indexes with.
    if (!(v == v))
        return 0;  // NaN
    if (v <= -1.0e7f)
        return -10000000;
    if (v >= 1.0e7f)
        return 10000000;
    int i = (int)v;
    return (v < (float)i) ? i - 1 : i;
}


/// True for a value that is neither NaN nor large enough to overflow a square.
///
/// Written as a pair of comparisons rather than `isfinite()` on purpose: this
/// translation unit is compiled by clspv, where the builtin's lowering is not
/// guaranteed, while `a < b && a > -b` is two selects.  NaN fails both
/// comparisons, so it reads as "not usable" without a separate test.
///
/// The bound is 1e15, not the float maximum: ellipse_axes() squares each
/// derivative, and a magnitude past ~1.8e19 squares to Inf, after which
/// `A + C - root` is Inf - Inf = NaN and the whole lookup is NaN.  The
/// reference computes A/B/C in double (texturesys.cpp:2167-2176) so it never
/// overflows there, and it then caps both axis lengths at 1000 anyway, so any
/// derivative this large describes a footprint that is clamped either way.
static bool
vk_finite(float x)
{
    return x < 1.0e15f && x > -1.0e15f;
}


/// sqrt() that maps a negative argument to zero, mirroring OIIO's safe_sqrt().
/// `0.5*(A + C - root)` can land a hair below zero in float after the two
/// squares round, and a plain sqrt() would turn that into NaN.
static float
vk_safe_sqrt(float x)
{
    return __builtin_sqrtf(x > 0.0f ? x : 0.0f);
}


/// Position of tap `i` of `n`, in [-1,1), exactly as
/// compute_ellipse_sampling() spaces them: `p_i = 2*(i+0.5)/n - 1`.
static float
tap_position(int i, int n)
{
    return 2.0f * ((float)i + 0.5f) / (float)n - 1.0f;
}


/// One texel of a tap, with OIIO's default *black* wrap.
///
/// The CPU samples through `sample_bilinear` / `sample_bicubic` with
/// `WrapBlack`: each texel is tested against the image bounds (`wrap_black`
/// returns false outside), a texel that falls outside contributes zero, and the
/// weights are **not** renormalised (texturesys.cpp: the `none(stvalid)`
/// early-out and the `texel_simd[j][i].clear()` that blanks the out-of-range
/// corners).  A lookup that stays inside the image is unaffected, because the
/// weights already sum to one.
///
/// This matters as soon as the level becomes coarse: at a 1x1 level the texel
/// centre sits in the middle of the image, so any point in the lower-left half
/// averages in black.  render-shaderball's walls span the whole image and their
/// second-bounce footprints are wall-sized, so the reference loses a large
/// share of their radiance there; a device that clamps to the edge texel
/// instead comes out brighter.
///
/// Branch-free on purpose: the address is clamped to a real texel so nothing
/// reads out of bounds, and an out-of-bounds texel's weight is multiplied by
/// zero.  Written as selects rather than `if`s because a branchy tap loop
/// makes clspv's optimizer emit a predicated vector loop whose
/// `llvm.experimental.cttz.elts.i64.v4i1` has no SPIR-V lowering, and the
/// module then fails to compile at render setup.
static float
texel_black(int lw, int lh, GlobalFloatCPtr lvl, int tch, int c, int x, int y,
            float weight)
{
    const int cx    = x < 0 ? 0 : (x >= lw ? lw - 1 : x);
    const int cy    = y < 0 ? 0 : (y >= lh ? lh - 1 : y);
    const float in  = (x >= 0 && x < lw && y >= 0 && y < lh) ? 1.0f : 0.0f;
    // A channel the file does not carry reads as one (the host's RGBA
    // expansion filled alpha that way), but only inside the image.
    const bool carry = c < tch;
    return in * weight * (carry ? lvl[(cy * lw + cx) * tch + c] : 1.0f);
}


/// One of `sample_bicubic`'s four B-spline weights
/// (evalBSplineWeights, texturesys.cpp:2941).  All four are non-negative and
/// sum to one, so an in-bounds lookup matches bilinear; the wider 4x4 support
/// is what makes black wrap cost more energy near the edges, which is what the
/// reference sees on the wall-sized footprints.
static float
bspline_weight(int k, float f)
{
    const float o  = 1.0f - f;
    const float w0 = (k == 0) ? (1.0f / 6.0f) * o * o * o : 0.0f;
    const float w1 = (k == 1) ? 2.0f / 3.0f - 0.5f * f * f * (2.0f - f) : 0.0f;
    const float w2 = (k == 2) ? 2.0f / 3.0f - 0.5f * o * o * (2.0f - o) : 0.0f;
    const float w3 = (k == 3) ? (1.0f / 6.0f) * f * f * f : 0.0f;
    return w0 + w1 + w2 + w3;
}


/// Bicubic tap: `sample_bicubic`'s 4x4 gather in black wrap.  The texels run
/// from `x0-1` to `x0+2` because the sample sits between the middle two
/// (texturesys.cpp:3096-3103).
static float
bicubic_tap_black(int lw, int lh, GlobalFloatCPtr lvl, int tch, int c, float s,
                  float t)
{
    float x  = s * (float)lw - 0.5f;
    float y  = t * (float)lh - 0.5f;
    int x0   = floori(x);
    int y0   = floori(y);
    float fx = x - (float)x0;
    float fy = y - (float)y0;

    float acc = 0.0f;
    for (int j = 0; j < 4; ++j) {
        const float wy = bspline_weight(j, fy);
        for (int i = 0; i < 4; ++i)
            acc += texel_black(lw, lh, lvl, tch, c, x0 - 1 + i, y0 - 1 + j,
                               bspline_weight(i, fx) * wy);
    }
    return acc;
}


/// One channel of a bilinear tap at a level, with OIIO's default *black* wrap.
///
/// The CPU samples through TextureSystemImpl::sample_bilinear with
/// `WrapBlack`: each of the four texels is tested against the image bounds
/// (wrap_black returns false outside), a texel that falls outside contributes
/// zero, and the bilinear weights are **not** renormalised (texturesys.cpp:
/// the `none(stvalid)` early-out plus the `texel_simd[j][i].clear()` that blanks
/// the out-of-range corners).  A lookup that stays inside the image is
/// unaffected, because the four weights already sum to one.
///
/// This matters as soon as the level becomes coarse: at a 1x1 level the texel
/// centre sits at the middle of the image, so a point anywhere in the
/// lower-left half of the surface averages in black.  render-shaderball's walls
/// span the whole image and their second-bounce footprints are wall-sized, so
/// the CPU darkens them by ~14% of the frame's radiance and the device, which
/// always clamped to the edge texel, came out that much brighter.
///
/// Returns the interpolated value of channel `c` at (s,t) on level `lw`x`lh`;
/// a channel the file does not carry reads as one (the host's RGBA expansion
/// filled alpha that way), but only where that texel is inside the image.
static float
bilinear_tap_black(int lw, int lh, GlobalFloatCPtr lvl, int tch, int c, float s,
                   float t)
{
    // OIIO's texture coordinates put t=0 at the *bottom* of the image, and the
    // order the host stores the rows in already matches that, so t indexes
    // them directly (flipping t here mirrors the environment map).
    float x  = s * (float)lw - 0.5f;
    float y  = t * (float)lh - 0.5f;
    int x0   = floori(x);
    int y0   = floori(y);
    float fx = x - (float)x0;
    float fy = y - (float)y0;

    const int xa = x0, xb = x0 + 1;
    return texel_black(lw, lh, lvl, tch, c, xa, y0, (1.0f - fx) * (1.0f - fy))
           + texel_black(lw, lh, lvl, tch, c, xb, y0, fx * (1.0f - fy))
           + texel_black(lw, lh, lvl, tch, c, xa, y0 + 1, (1.0f - fx) * fy)
           + texel_black(lw, lh, lvl, tch, c, xb, y0 + 1, fx * fy);
}


int
osl_texture(GlobalPtr sg, unsigned long long namehash, GlobalPtr opt,
            GlobalPtr sg2,
            float s, float t, float dsdx, float dtdx, float dsdy, float dtdy,
            int nchannels, GlobalPtr result, GlobalPtr dresultdxdy0,
            GlobalPtr dresultds, GlobalPtr dresultdt, GlobalPtr derivs,
            GlobalPtr opt2,
            GlobalPtr filter)
{
    (void)opt;
    (void)sg2;
    (void)dsdx;
    (void)dtdx;
    (void)dsdy;
    (void)dtdy;
    (void)opt2;
    (void)filter;

    // The layer code passes an alloca sized for the requested channel count,
    // so write exactly that many floats and nothing more.
    if (nchannels <= 0)
        nchannels = 1;
    if (nchannels > 4)
        nchannels = 4;
    GlobalFloatPtr out = (GlobalFloatPtr)result;
    for (int i = 0; i < nchannels; ++i)
        out[i] = 0.0f;

    // An empty filename hashes to zero and no slot can carry that hash.  The
    // scan below would reach the same answer, but a shader whose texture
    // parameter was left at its default bails out without reading the table at
    // all.
    if (namehash == 0)
        return 0;

    // The texture table and the mip pixels are addressed from the *start of the
    // storage buffer*, not from this invocation's ShadeBlock: in the whole-frame
    // kernel every pixel has its own block far past the texture area, so using
    // `sg` as the base reads unrelated pixels and every lookup comes back black
    // (which then weights the closure to zero, so the material renders as
    // "no closure at all").  The kernel parks the block's own absolute buffer
    // offset in the first 8 bytes of the closure pool for exactly this.
    const GlobalCPtr sg_c   = (const GlobalCPtr)sg;
    const long long sg_abs  = *(GlobalI64CPtr)(sg_c + kOffPool);
    // `sg_abs` is the block's own offset and has to be a sane one: a refused
    // allocation used to land on the pool header (see arena_bump), and anything
    // else that clobbers it turns `sg - sg_abs` into a pointer outside the
    // storage buffer, which the driver answers with a lost device rather than
    // with a wrong pixel.  One buffer is at most a few gigabytes, so a value
    // outside that range means "do not trust the header": sample black.
    if (sg_abs <= 0 || sg_abs >= (1ll << 34))
        return 0;
    const GlobalCPtr block  = sg_c - sg_abs;
    // Where the texture table starts comes from FrameParams (`tex_table_offset`),
    // not from a constant: the table sits after FrameParams, whose three
    // MaterialX energy tables pushed it from ~2 KB past the old hard-coded
    // 64 KB slot -- and the per-sample upload of the parameters then overwrote
    // the table, so every lookup missed and returned black.
    const VK_GLOBAL FrameParams* fp_tex
        = (const VK_GLOBAL FrameParams*)block;
    const long long tex_tab = fp_tex->tex_table_offset > 0
                                  && fp_tex->tex_table_offset < (1ll << 34)
                              ? fp_tex->tex_table_offset
                              : (long long)kTexTableOffset;
    GlobalTexSlotCPtr tab = (GlobalTexSlotCPtr)(block + tex_tab);
    int slot           = -1;
    for (int i = 0; i < kMaxTextures; ++i) {
        if (tab[i].hash == namehash) {
            slot = i;
            break;
        }
    }
    if (slot < 0 || tab[slot].width <= 0 || tab[slot].height <= 0)
        return 0;  // texture missing: black, and report it as missing

    (void)dresultdxdy0;
    (void)derivs;
    const int w      = tab[slot].width;
    const int h      = tab[slot].height;
    // The chain the host described cannot be longer than w x h implies, and its
    // offset has to start inside the decoded-texel area: both values are read
    // back out of the buffer, and a level address built from a stale one lands
    // outside it -- which on the device is a lost device, not a black texel.
    int nlv = tab[slot].nlevels > 0 ? tab[slot].nlevels : 1;
    const int chain_levels = tex_chain_levels(w, h);
    if (nlv > chain_levels)
        nlv = chain_levels;
    if (tab[slot].offset < 0 || tab[slot].offset >= kTexDataBytesMax)
        return 0;
    const long long data_off = tex_tab + kMaxTextures * 40 + tab[slot].offset;
    // Texels hold `tch` floats, not always four: the host stores only the
    // channels the file carries (three for RGB, four when it has an alpha),
    // which is how the same arena budget holds a level twice as wide.
    const int tch    = tab[slot].channels >= 1 && tab[slot].channels <= 4
                          ? tab[slot].channels
                          : 4;

    // The filter variant is chosen host-side (FrameParams::tex_mode) so the
    // alternatives can be compared on real frames without a rebuild: 0 the
    // full OIIO filter, 1 mip 0 only, 2 nearest level without blending, 3 mip 0
    // without a chain index.
    const int tex_mode = fp_tex->tex_mode;
    const int use_mips = (tex_mode == 0 || tex_mode == 2) ? 1 : 0;
    if (use_mips) {
    // How the CPU filtered this lookup.
    //
    // OSL's texture() leaves TextureOpt at its defaults (optexture.cpp:39-43:
    // swrap/twrap default, mipmode MipModeDefault, interpmode SmartBicubic,
    // anisotropic 32), so `texture()` on the CPU runs
    // TextureSystemImpl::texture_lookup (texturesys.cpp:2276), *not* the
    // trilinear helper.  That path does three things at once:
    //
    //  1. ellipse_axes() (texturesys.cpp:2164) turns the (s,t)-vs-(x,y)
    //     Jacobian into the major/minor axes of the footprint ellipse and its
    //     orientation theta -- in s/t space, not texel space.
    //  2. compute_miplevels() (texturesys.cpp:1986) walks the levels until
    //     `minorlength * minwh[level] <= 1`, then interpolates the last two
    //     levels with `2*filtwidth_ras - 1` as the blend.  So the level comes
    //     from the MINOR axis (the sharp direction), never from the major one.
    //  3. compute_ellipse_sampling() (texturesys.cpp:2217) spreads
    //     `max(1, 2*aspect - 1)` taps along the MAJOR axis -- up to 63 of them
    //     at OSL's anisotropic limit of 32 -- each with a Gaussian weight
    //     normalised over the tap set, each a bilinear/bicubic fetch with
    //     OIIO's default black wrap.
    //
    // All three are reproduced below.  The taps are what the earlier device
    // code was missing entirely: it averaged one bilinear fetch per level, so
    // a grazing, elongated footprint only saw its centre, while the CPU keeps
    // every tap but drops those that fall outside the image (black wrap).  On
    // render-shaderball the wall's second-bounce footprints are wall-sized and
    // elongated, most taps land outside the image, and that lost mass is the
    // ~14% of frame radiance the device used to be too bright by.
    // A background lookup can be handed a non-finite derivative: the camera
    // ray's dual carries an infinite pdf into the shading point, and
    // `Dx(u)/Dx(v)` then differentiates that.  The CPU never sees such a
    // number here (its reference frame is clean), and texturesys.cpp has no
    // guard either, so it must be handled on the device: squaring an Inf
    // overflows, `A + C - root` becomes Inf - Inf = NaN, and every tap after
    // that is NaN -- which is what turned all 38 rows of render-raytypes into
    // NaN.  Zeroing the offending derivative degrades that lookup to a point
    // sample, which is what the pre-filter device code effectively did.
    dsdx = vk_finite(dsdx) ? dsdx : 0.0f;
    dtdx = vk_finite(dtdx) ? dtdx : 0.0f;
    dsdy = vk_finite(dsdy) ? dsdy : 0.0f;
    dtdy = vk_finite(dtdy) ? dtdy : 0.0f;

    float ellipse_A = dtdx * dtdx + dtdy * dtdy;
    float ellipse_B = -2.0f * (dsdx * dtdx + dsdy * dtdy);
    float ellipse_C = dsdx * dsdx + dsdy * dsdy;
    float ee        = ellipse_A - ellipse_C;
    float eroot     = __builtin_sqrtf(ee * ee + ellipse_B * ellipse_B);
    // ellipse_axes() uses safe_sqrt(), which maps a negative argument to zero,
    // and then caps both axes at 1000: a footprint wider than that is clamped
    // rather than allowed to pick an arbitrarily coarse level.
    float emajor = vk_safe_sqrt(0.5f * (ellipse_A + ellipse_C + eroot));
    float eminor = vk_safe_sqrt(0.5f * (ellipse_A + ellipse_C - eroot));
    emajor       = emajor > 1000.0f ? 1000.0f : emajor;
    eminor       = eminor > 1000.0f ? 1000.0f : eminor;
    // atan2's mapping to GLSL.std.450 Atan2 goes through the same
    // llvm.atan2.f32 intrinsic path as sqrt and log2.
    float etheta = __builtin_atan2f(ellipse_B, ellipse_A - ellipse_C) * 0.5f
                   + 1.5707963267948966f;  // + pi/2
    // A footprint that collapses to a point -- dsdx = dtdx = dsdy = dtdy = 0,
    // which is what the guard above leaves behind for a non-finite dual -- gives
    // Atan2(0, 0).  The reference computes that in double, where it is 0; on the
    // device the intrinsic's 0/0 is undefined and Intel returns NaN, and
    // `cos(NaN) * spread` is NaN even when spread is 0, so every tap coordinate
    // becomes NaN and the whole lookup comes back NaN.  That is what turned
    // render-raytypes' background into a NaN frame: the camera ray's dual is
    // infinite there, all four derivatives were zeroed, and the degenerate
    // ellipse poisoned the taps.  A point footprint has no orientation, so zero
    // it and let the single tap sample (s, t) straight.
    etheta = vk_finite(etheta) ? etheta : 0.0f;

    // anisotropic_aspect() (texture_pvt.h:494) does not merely clamp the
    // reported aspect: with `conservative_filter` (the OSL default) it also
    // *widens* the minor axis so that it is `major/32`, splitting the
    // difference between over-blurring and aliasing.  It runs before the level
    // search (texturesys.cpp:2318 then 2322), and the widened minor is what the
    // level search measures, so the order matters: using the raw minor selects
    // a finer level than the reference does, and the taps then come from a
    // different level of the chain.
    float aspect = eminor > 1.0e-8f ? emajor / eminor : 1.0f;
    if (aspect < 1.0f)
        aspect = 1.0f;
    if (aspect > 1.0e6f)
        aspect = 1.0e6f;
    if (aspect > 32.0f) {
        aspect = 32.0f;
        emajor = 0.5f * (emajor + eminor * 32.0f);
        eminor = emajor * (1.0f / 32.0f);
    }

    // The level pair and its blend, straight from compute_miplevels().  `nlv`
    // levels of a `w`x`h` chain: level m is (w>>m)x(h>>m), so minwh[m] is the
    // chain's shortest side at m.  `found` is the first (finest) level whose
    // minor-axis footprint is down to one texel, or `nlv` if none is.
    //
    // Deliberately branch-free: an early `break` (the obvious way to write the
    // search) makes clspv's optimizer emit a predicated vector loop whose
    // `llvm.experimental.cttz.elts.i64.v4i1` has no SPIR-V lowering, and the
    // whole module then fails to compile.  Selects only, and the loop always
    // runs its 12 or so iterations.
    const int minwh0 = w < h ? w : h;
    int found        = nlv;
    for (int m = 0; m < nlv; ++m) {
        int minwh_m         = minwh0 >> m;
        minwh_m             = minwh_m < 1 ? 1 : minwh_m;
        float filtwidth_ras = eminor * (float)minwh_m;
        found = (found >= nlv && filtwidth_ras <= 1.0f) ? m : found;
    }
    int lv0      = 0;
    int lv1      = 0;
    float levw0  = 1.0f;
    float levw1  = 0.0f;
    {
        // Levels past the chain's end clamp to the coarsest one, exactly like
        // `miplevel[] = nmiplevels - 1` in compute_miplevels().
        const int m         = found < nlv ? found : nlv - 1;
        int minwh_m         = minwh0 >> m;
        minwh_m             = minwh_m < 1 ? 1 : minwh_m;
        float filtwidth_ras = eminor * (float)minwh_m;
        float bl            = 2.0f * filtwidth_ras - 1.0f;
        bl                  = bl < 0.0f ? 0.0f : (bl > 1.0f ? 1.0f : bl);
        // A single level, full weight: magnification (found == 0, nothing
        // finer to blend with), nothing found (coarsest), or the nearest-level
        // debug mode.
        const bool single = (found == 0) || (found >= nlv) || (tex_mode == 2)
                            || !(bl > 0.0f);
        lv0     = single ? m : m - 1;
        lv1     = single ? m : m;
        levw0   = single ? 1.0f : 1.0f - bl;
        levw1   = single ? 0.0f : bl;
    }

    // Tap set along the major axis, from compute_ellipse_sampling().  The
    // aspect ratio caps at OSL's anisotropic limit, which bounds nsamples at
    // 2*32-1 = 63.  The offsets span +-(major-minor): OIIO builds its offsets
    // from the diametric axes and then halves them, because the derivatives
    // are pixel-to-pixel.
    int nsamples = (int)(2.0f * aspect - 1.0f);
    if (nsamples < 1)
        nsamples = 1;
    const float spread  = emajor > eminor ? emajor - eminor : 0.0f;
    const float smajor  = __builtin_cosf(etheta) * spread;
    const float tmajor  = __builtin_sinf(etheta) * spread;
    // Gaussian window over the taps: exp(-2x^2) with x = position*major/LL.
    const float wscale = spread > 1.0e-8f ? emajor / (2.0f * spread) : 1.0f;
    float sumw         = 1.0f;  // the 1- and 2-tap cases divide by one
    if (nsamples > 2) {
        sumw = 0.0f;
        for (int i = 0; i < nsamples; ++i) {
            float x = tap_position(i, nsamples) * wscale;
            sumw += __builtin_expf(-2.0f * x * x);
        }
    }

    // SmartBicubic (texturesys.cpp:2401): bicubic on level 0 (magnification)
    // and on any level coarser than the natural resolution the derivatives ask
    // for, bilinear otherwise.  `naturalsres` is what texture_lookup computes
    // from the raw s and t footprints (texturesys.cpp:2290), and the test
    // halves it with *integer* division.
    const float sfilt = __builtin_fabsf(dsdx) > __builtin_fabsf(dsdy)
                            ? __builtin_fabsf(dsdx)
                            : __builtin_fabsf(dsdy);
    const float tfilt = __builtin_fabsf(dtdx) > __builtin_fabsf(dtdy)
                            ? __builtin_fabsf(dtdx)
                            : __builtin_fabsf(dtdy);
    const int nat_s = (int)(1.0f / (sfilt > 1.0e-8f ? sfilt : 1.0e-8f)) / 2;
    const int nat_t = (int)(1.0f / (tfilt > 1.0e-8f ? tfilt : 1.0e-8f)) / 2;

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    // Both levels always run (their weights sum to one, so a zero weight is a
    // no-op).  Skipping the unused one would need a branch inside the tap
    // loops, and the loop vectorizer turns a branchy tap loop into a masked
    // one whose `cttz.elts` intrinsic clspv cannot lower.
    for (int li = 0; li < 2; ++li) {
        const float levelweight = li == 0 ? levw0 : levw1;
        int lv                  = li == 0 ? lv0 : lv1;
        // Levels are stored back to back, each half the size of the one before.
        // A level the chain does not carry (a stale `nlevels`, or a chain the
        // host truncated) falls back to level 0 rather than pointing past it.
        int lw = w, lh = h;
        GlobalFloatCPtr lvl = tex_level_ptr(block, data_off, w, h, tch, nlv, lv,
                                            &lw, &lh);
        if (!lvl) {
            lv  = 0;
            lvl = tex_level_ptr(block, data_off, w, h, tch, nlv, 0, &lw, &lh);
            if (!lvl)
                return 0;
        }

        // The interpolation choice is per level, not per tap, so it is a plain
        // branch outside the tap loop.
        const bool bicubic = (lv == 0) || (lw < nat_s) || (lh < nat_t);
        if (bicubic) {
            for (int i = 0; i < nsamples; ++i) {
                float pos = nsamples > 2
                                ? tap_position(i, nsamples)
                                : (nsamples == 2 ? ((i == 0) ? -0.5f : 0.5f)
                                                 : 0.0f);
                float x   = pos * wscale;
                float wgt = nsamples > 2 ? __builtin_expf(-2.0f * x * x) / sumw
                                         : (nsamples == 2 ? 0.5f : 1.0f);
                float ts  = s + pos * smajor;
                float tt  = t + pos * tmajor;
                for (int c = 0; c < nchannels; ++c)
                    acc[c] += levelweight * wgt
                              * bicubic_tap_black(lw, lh, lvl, tch, c, ts, tt);
            }
        } else {
            for (int i = 0; i < nsamples; ++i) {
                float pos = nsamples > 2
                                ? tap_position(i, nsamples)
                                : (nsamples == 2 ? ((i == 0) ? -0.5f : 0.5f)
                                                 : 0.0f);
                float x   = pos * wscale;
                float wgt = nsamples > 2 ? __builtin_expf(-2.0f * x * x) / sumw
                                         : (nsamples == 2 ? 0.5f : 1.0f);
                float ts  = s + pos * smajor;
                float tt  = t + pos * tmajor;
                for (int c = 0; c < nchannels; ++c)
                    acc[c] += levelweight * wgt
                              * bilinear_tap_black(lw, lh, lvl, tch, c, ts, tt);
            }
        }
    }
    for (int c = 0; c < nchannels; ++c)
        out[c] = acc[c];
    } else {
        // Mip 0 only: one bilinear tap, same black wrap as the blended path.
        int lw0 = w, lh0 = h;
        GlobalFloatCPtr lvl = tex_level_ptr(block, data_off, w, h, tch, nlv, 0,
                                            &lw0, &lh0);
        if (!lvl)
            return 0;
        for (int c = 0; c < nchannels; ++c)
            out[c] = bilinear_tap_black(w, h, lvl, tch, c, s, t);
    }

    // The derivative outputs are alloca'd by the caller when it asked for
    // them.  Only the two per-channel slots can be sized from here; the
    // combined dxdy buffer is left alone rather than guessed at.
    if (dresultds) {
        GlobalFloatPtr d = (GlobalFloatPtr)dresultds;
        for (int i = 0; i < nchannels; ++i)
            d[i] = 0.0f;
    }
    if (dresultdt) {
        GlobalFloatPtr d = (GlobalFloatPtr)dresultdt;
        for (int i = 0; i < nchannels; ++i)
            d[i] = 0.0f;
    }
    (void)dresultdxdy0;
    (void)derivs;

    return 1;
}

/// `noise()` with derivatives: Dual2<float> out, Dual2<Vec3> in.  Matches
/// opnoise.cpp's NOISE_IMPL_DERIV body (`impl(DFLOAT(r), DVEC(x))`), whose
/// NoiseImpl::operator() ends with `0.5f*(perlin + 1.0f)`.
void
osl_noise_dfdv (GlobalPtr r_, GlobalPtr x_)
{
    // Dual2<Vec3> is value, dx, dy -- nine contiguous floats.
    const GlobalFloatCPtr x = (const GlobalFloatCPtr)x_;
    VKDual px = vk_dual (x[0], x[3], x[6]);
    VKDual py = vk_dual (x[1], x[4], x[7]);
    VKDual pz = vk_dual (x[2], x[5], x[8]);

    VKDual p = vk_noise_perlin3 (px, py, pz);

    GlobalFloatPtr r = (GlobalFloatPtr)r_;
    r[0]             = 0.5f * (p.val + 1.0f);
    r[1]             = 0.5f * p.dx;
    r[2]             = 0.5f * p.dy;
}


/// `noise()` value form, vec3 argument (`osl_noise_fv` in opnoise.cpp).
/// Same lattice as the derivative form, so a shader that uses both sees one
/// consistent field.
float
osl_noise_fv (GlobalPtr x_)
{
    const GlobalFloatCPtr x = (const GlobalFloatCPtr)x_;
    VKDual p = vk_noise_perlin3 (vk_dual (x[0], 0.0f, 0.0f),
                                 vk_dual (x[1], 0.0f, 0.0f),
                                 vk_dual (x[2], 0.0f, 0.0f));
    return 0.5f * (p.val + 1.0f);
}


/// `snoise()` value form, vec3 argument (`osl_snoise_fv` in opnoise.cpp):
/// the signed perlin field itself, [-1,1].
float
osl_snoise_fv (GlobalPtr x_)
{
    const GlobalFloatCPtr x = (const GlobalFloatCPtr)x_;
    VKDual p = vk_noise_perlin3 (vk_dual (x[0], 0.0f, 0.0f),
                                 vk_dual (x[1], 0.0f, 0.0f),
                                 vk_dual (x[2], 0.0f, 0.0f));
    return p.val;
}


// ---------------------------------------------------------------------------
// The Vec3-result 3D noise entry points (`osl_<type>noise_vv`)
// ---------------------------------------------------------------------------
//
// `color c = noise("perlin", P)` -- a Vec3 result computed from a Vec3 point --
// is emitted as `osl_snoise_vv` (typecode "xvv": out-pointer, point).  It is
// the vector-valued Perlin field of oslnoise.h:1868-1943, which is the same 3D
// lattice as `noise(P)` but with a different hash key per output channel
// (HashVector/sliceup, oslnoise.h:1096-1121); vk_noise_perlin3_ch already
// serves that, so this is only the packing.

/// `snoise(P)` (`noise("perlin", P)` with a Vec3 result).
void
osl_snoise_vv (GlobalPtr r_, GlobalPtr x_)
{
    const GlobalFloatCPtr x = (const GlobalFloatCPtr)x_;
    GlobalFloatPtr r        = (GlobalFloatPtr)r_;
    VKDual px = vk_dual (x[0], 0.0f, 0.0f);
    VKDual py = vk_dual (x[1], 0.0f, 0.0f);
    VKDual pz = vk_dual (x[2], 0.0f, 0.0f);
    for (int c = 0; c < 3; ++c)
        r[c] = vk_noise_perlin3_ch (px, py, pz, 0, 0, 0, c).val;
}


/// `noise(P)` (`noise("uperlin", P)` / `noise("noise", P)` with a Vec3
/// result): the same field, remapped to [0,1] per channel
/// (NoiseImpl::operator()(Vec3&, const Vec3&), oslnoise.h:2330-2335).
void
osl_noise_vv (GlobalPtr r_, GlobalPtr x_)
{
    const GlobalFloatCPtr x = (const GlobalFloatCPtr)x_;
    GlobalFloatPtr r        = (GlobalFloatPtr)r_;
    VKDual px = vk_dual (x[0], 0.0f, 0.0f);
    VKDual py = vk_dual (x[1], 0.0f, 0.0f);
    VKDual pz = vk_dual (x[2], 0.0f, 0.0f);
    for (int c = 0; c < 3; ++c)
        r[c] = 0.5f * (vk_noise_perlin3_ch (px, py, pz, 0, 0, 0, c).val + 1.0f);
}


// ---------------------------------------------------------------------------
// The two-argument noise entry points (`osl_<type>noise_vff`)
// ---------------------------------------------------------------------------
//
// opnoise.cpp's Noise / SNoise / CellNoise / SimplexNoise / USimplexNoise
// operator() (Vec3&, float, float): a Vec3 result whose three channels each
// hash with a different key (see vk_lattice_hash2_ch / vk_simplex_grad2_x).
// Nothing here takes derivatives -- the value-only form is what the generic
// `noise(type, s, t)` in a shader resolves to when the result feeds a closure
// weight.

/// `noise("uperlin", s, t)` / `noise("noise", s, t)`: unsigned perlin in [0,1].
void
osl_noise_vff (GlobalPtr r_, float x, float y)
{
    GlobalFloatPtr r = (GlobalFloatPtr)r_;
    for (int c = 0; c < 3; ++c)
        r[c] = 0.5f * (vk_noise_perlin2 (x, y, 0, 0, c) + 1.0f);
}


/// `noise("perlin", s, t)` / `noise("snoise", s, t)`: signed perlin, [-1,1].
void
osl_snoise_vff (GlobalPtr r_, float x, float y)
{
    GlobalFloatPtr r = (GlobalFloatPtr)r_;
    for (int c = 0; c < 3; ++c)
        r[c] = vk_noise_perlin2 (x, y, 0, 0, c);
}


/// `noise("cell", s, t)`: constant inside each unit cell, [0,1].
void
osl_cellnoise_vff (GlobalPtr r_, float x, float y)
{
    GlobalFloatPtr r = (GlobalFloatPtr)r_;
    for (int c = 0; c < 3; ++c)
        r[c] = vk_noise_cell2 (x, y, c);
}


/// `noise("simplex", s, t)`: signed simplex, approximately [-1,1].
void
osl_simplexnoise_vff (GlobalPtr r_, float x, float y)
{
    GlobalFloatPtr r = (GlobalFloatPtr)r_;
    for (int c = 0; c < 3; ++c)
        r[c] = vk_noise_simplex2 (x, y, c);
}


/// `noise("usimplex", s, t)`: unsigned simplex in [0,1].
void
osl_usimplexnoise_vff (GlobalPtr r_, float x, float y)
{
    GlobalFloatPtr r = (GlobalFloatPtr)r_;
    for (int c = 0; c < 3; ++c)
        r[c] = 0.5f * (vk_noise_simplex2 (x, y, c) + 1.0f);
}

// ---------------------------------------------------------------------------
// The remainder of the non-periodic NOISE_IMPL matrix
// ---------------------------------------------------------------------------
//
// opnoise.cpp's NOISE_IMPL emits eight entry points per noise type:
//
//   _ff   float <- float             scalar, 1D
//   _fff  float <- float, float      scalar, 2D
//   _fv   float <- point             scalar, 3D
//   _fvf  float <- point, float      scalar, 4D
//   _vf   color <- float             vector, 1D
//   _vff  color <- float, float      vector, 2D
//   _vv   color <- point             vector, 3D
//   _vvf  color <- point, float      vector, 4D
//
// The device carried the `_vff` row plus the 3D perlin forms only, which is
// why a shader that asked for `color c = noise("cell", P)` stopped at link
// time with `1 unresolved device function(s)`.  Everything below closes the
// rest of that matrix for the non-periodic types; the periodic family
// (`pnoise`/`psnoise`/`pcellnoise`/`phashnoise`) still has only the host's
// implementation.

// ---- perlin: "noise"/"uperlin" (unsigned) and "snoise"/"perlin" (signed) ---

/// `noise("uperlin", s)`: unsigned 1D perlin, [0,1].
float
osl_noise_ff (float x)
{
    return 0.5f * (vk_noise_perlin1 (x, 0, -1) + 1.0f);
}

/// `snoise("perlin", s)`: signed 1D perlin, [-1,1].
float
osl_snoise_ff (float x)
{
    return vk_noise_perlin1 (x, 0, -1);
}

/// `noise("uperlin", s, t)`.
float
osl_noise_fff (float x, float y)
{
    return 0.5f * (vk_noise_perlin2 (x, y, 0, 0, -1) + 1.0f);
}

/// `snoise("perlin", s, t)`.
float
osl_snoise_fff (float x, float y)
{
    return vk_noise_perlin2 (x, y, 0, 0, -1);
}

/// `noise("uperlin", P, t)`: 4D unsigned perlin.
float
osl_noise_fvf (GlobalPtr x_, float w)
{
    const GlobalFloatCPtr x = (const GlobalFloatCPtr)x_;
    return 0.5f * (vk_noise_perlin4 (x[0], x[1], x[2], w, 0, 0, 0, 0, -1) + 1.0f);
}

/// `snoise("perlin", P, t)`.
float
osl_snoise_fvf (GlobalPtr x_, float w)
{
    const GlobalFloatCPtr x = (const GlobalFloatCPtr)x_;
    return vk_noise_perlin4 (x[0], x[1], x[2], w, 0, 0, 0, 0, -1);
}

/// `noise("uperlin", s)` with a color result.
void
osl_noise_vf (GlobalPtr r_, float x)
{
    GlobalFloatPtr r = (GlobalFloatPtr)r_;
    for (int c = 0; c < 3; ++c)
        r[c] = 0.5f * (vk_noise_perlin1 (x, 0, c) + 1.0f);
}

/// `snoise("perlin", s)` with a color result.
void
osl_snoise_vf (GlobalPtr r_, float x)
{
    GlobalFloatPtr r = (GlobalFloatPtr)r_;
    for (int c = 0; c < 3; ++c)
        r[c] = vk_noise_perlin1 (x, 0, c);
}

/// `noise("uperlin", P, t)` with a color result: 4D perlin.
void
osl_noise_vvf (GlobalPtr r_, GlobalPtr x_, float w)
{
    const GlobalFloatCPtr x = (const GlobalFloatCPtr)x_;
    GlobalFloatPtr r        = (GlobalFloatPtr)r_;
    for (int c = 0; c < 3; ++c)
        r[c] = 0.5f * (vk_noise_perlin4 (x[0], x[1], x[2], w, 0, 0, 0, 0, c) + 1.0f);
}

/// `snoise("perlin", P, t)` with a color result.
void
osl_snoise_vvf (GlobalPtr r_, GlobalPtr x_, float w)
{
    const GlobalFloatCPtr x = (const GlobalFloatCPtr)x_;
    GlobalFloatPtr r        = (GlobalFloatPtr)r_;
    for (int c = 0; c < 3; ++c)
        r[c] = vk_noise_perlin4 (x[0], x[1], x[2], w, 0, 0, 0, 0, c);
}

// ---- CellNoise (oslnoise.h:462-469): floor, hash, [0,1] -------------------

/// `noise("cell", s)`.
float
osl_cellnoise_ff (float x)
{
    return vk_noise_cell1 (x, -1);
}

/// `noise("cell", s, t)`.
float
osl_cellnoise_fff (float x, float y)
{
    return vk_noise_cell2 (x, y, -1);
}

/// `noise("cell", P)`.
float
osl_cellnoise_fv (GlobalPtr x_)
{
    const GlobalFloatCPtr x = (const GlobalFloatCPtr)x_;
    return vk_noise_cell3 (x[0], x[1], x[2], -1);
}

/// `noise("cell", P, t)`.
float
osl_cellnoise_fvf (GlobalPtr x_, float w)
{
    const GlobalFloatCPtr x = (const GlobalFloatCPtr)x_;
    return vk_noise_cell4 (x[0], x[1], x[2], w, -1);
}

/// `noise("cell", s)` with a color result.
void
osl_cellnoise_vf (GlobalPtr r_, float x)
{
    GlobalFloatPtr r = (GlobalFloatPtr)r_;
    for (int c = 0; c < 3; ++c)
        r[c] = vk_noise_cell1 (x, c);
}

/// `noise("cell", P)` with a color result.
void
osl_cellnoise_vv (GlobalPtr r_, GlobalPtr x_)
{
    const GlobalFloatCPtr x = (const GlobalFloatCPtr)x_;
    GlobalFloatPtr r        = (GlobalFloatPtr)r_;
    for (int c = 0; c < 3; ++c)
        r[c] = vk_noise_cell3 (x[0], x[1], x[2], c);
}

/// `noise("cell", P, t)` with a color result.
void
osl_cellnoise_vvf (GlobalPtr r_, GlobalPtr x_, float w)
{
    const GlobalFloatCPtr x = (const GlobalFloatCPtr)x_;
    GlobalFloatPtr r        = (GlobalFloatPtr)r_;
    for (int c = 0; c < 3; ++c)
        r[c] = vk_noise_cell4 (x[0], x[1], x[2], w, c);
}

// ---- HashNoise (oslnoise.h:472-479): raw float bits, hash, [0,1] ----------

/// `noise("hash", s)`.
float
osl_hashnoise_ff (float x)
{
    return vk_noise_hash1 (x, -1);
}

/// `noise("hash", s, t)`.
float
osl_hashnoise_fff (float x, float y)
{
    return vk_noise_hash2 (x, y, -1);
}

/// `noise("hash", P)`.
float
osl_hashnoise_fv (GlobalPtr x_)
{
    const GlobalFloatCPtr x = (const GlobalFloatCPtr)x_;
    return vk_noise_hash3 (x[0], x[1], x[2], -1);
}

/// `noise("hash", P, t)`.
float
osl_hashnoise_fvf (GlobalPtr x_, float w)
{
    const GlobalFloatCPtr x = (const GlobalFloatCPtr)x_;
    return vk_noise_hash4 (x[0], x[1], x[2], w, -1);
}

/// `noise("hash", s)` with a color result.
void
osl_hashnoise_vf (GlobalPtr r_, float x)
{
    GlobalFloatPtr r = (GlobalFloatPtr)r_;
    for (int c = 0; c < 3; ++c)
        r[c] = vk_noise_hash1 (x, c);
}

/// `noise("hash", s, t)` with a color result.
void
osl_hashnoise_vff (GlobalPtr r_, float x, float y)
{
    GlobalFloatPtr r = (GlobalFloatPtr)r_;
    for (int c = 0; c < 3; ++c)
        r[c] = vk_noise_hash2 (x, y, c);
}

/// `noise("hash", P)` with a color result.
void
osl_hashnoise_vv (GlobalPtr r_, GlobalPtr x_)
{
    const GlobalFloatCPtr x = (const GlobalFloatCPtr)x_;
    GlobalFloatPtr r        = (GlobalFloatPtr)r_;
    for (int c = 0; c < 3; ++c)
        r[c] = vk_noise_hash3 (x[0], x[1], x[2], c);
}

/// `noise("hash", P, t)` with a color result.
void
osl_hashnoise_vvf (GlobalPtr r_, GlobalPtr x_, float w)
{
    const GlobalFloatCPtr x = (const GlobalFloatCPtr)x_;
    GlobalFloatPtr r        = (GlobalFloatPtr)r_;
    for (int c = 0; c < 3; ++c)
        r[c] = vk_noise_hash4 (x[0], x[1], x[2], w, c);
}

// ---- SimplexNoise (oslnoise.h:2765-2806) and USimplexNoise ----------------

/// `noise("simplex", s)`: signed 1D simplex.
float
osl_simplexnoise_ff (float x)
{
    return vk_noise_simplex1 (x, 0);
}

/// `noise("usimplex", s)`: unsigned 1D simplex.
float
osl_usimplexnoise_ff (float x)
{
    return 0.5f * (vk_noise_simplex1 (x, 0) + 1.0f);
}

/// `noise("simplex", s, t)`.
float
osl_simplexnoise_fff (float x, float y)
{
    return vk_noise_simplex2 (x, y, 0);
}

/// `noise("usimplex", s, t)`.
float
osl_usimplexnoise_fff (float x, float y)
{
    return 0.5f * (vk_noise_simplex2 (x, y, 0) + 1.0f);
}

/// `noise("simplex", P)`.
float
osl_simplexnoise_fv (GlobalPtr x_)
{
    const GlobalFloatCPtr x = (const GlobalFloatCPtr)x_;
    return vk_noise_simplex3 (x[0], x[1], x[2], 0);
}

/// `noise("usimplex", P)`.
float
osl_usimplexnoise_fv (GlobalPtr x_)
{
    const GlobalFloatCPtr x = (const GlobalFloatCPtr)x_;
    return 0.5f * (vk_noise_simplex3 (x[0], x[1], x[2], 0) + 1.0f);
}

/// `noise("simplex", P, t)`: 4D simplex.
float
osl_simplexnoise_fvf (GlobalPtr x_, float w)
{
    const GlobalFloatCPtr x = (const GlobalFloatCPtr)x_;
    return vk_noise_simplex4 (x[0], x[1], x[2], w, 0);
}

/// `noise("usimplex", P, t)`: 4D simplex, [0,1].
float
osl_usimplexnoise_fvf (GlobalPtr x_, float w)
{
    const GlobalFloatCPtr x = (const GlobalFloatCPtr)x_;
    return 0.5f * (vk_noise_simplex4 (x[0], x[1], x[2], w, 0) + 1.0f);
}

/// `noise("simplex", s)` with a color result.
void
osl_simplexnoise_vf (GlobalPtr r_, float x)
{
    GlobalFloatPtr r = (GlobalFloatPtr)r_;
    for (int c = 0; c < 3; ++c)
        r[c] = vk_noise_simplex1 (x, c);
}

/// `noise("usimplex", s)` with a color result.
void
osl_usimplexnoise_vf (GlobalPtr r_, float x)
{
    GlobalFloatPtr r = (GlobalFloatPtr)r_;
    for (int c = 0; c < 3; ++c)
        r[c] = 0.5f * (vk_noise_simplex1 (x, c) + 1.0f);
}

/// `noise("simplex", P)` with a color result.
void
osl_simplexnoise_vv (GlobalPtr r_, GlobalPtr x_)
{
    const GlobalFloatCPtr x = (const GlobalFloatCPtr)x_;
    GlobalFloatPtr r        = (GlobalFloatPtr)r_;
    for (int c = 0; c < 3; ++c)
        r[c] = vk_noise_simplex3 (x[0], x[1], x[2], c);
}

/// `noise("usimplex", P)` with a color result.
void
osl_usimplexnoise_vv (GlobalPtr r_, GlobalPtr x_)
{
    const GlobalFloatCPtr x = (const GlobalFloatCPtr)x_;
    GlobalFloatPtr r        = (GlobalFloatPtr)r_;
    for (int c = 0; c < 3; ++c)
        r[c] = 0.5f * (vk_noise_simplex3 (x[0], x[1], x[2], c) + 1.0f);
}

/// `noise("simplex", P, t)` with a color result: 4D simplex.
void
osl_simplexnoise_vvf (GlobalPtr r_, GlobalPtr x_, float w)
{
    const GlobalFloatCPtr x = (const GlobalFloatCPtr)x_;
    GlobalFloatPtr r        = (GlobalFloatPtr)r_;
    for (int c = 0; c < 3; ++c)
        r[c] = vk_noise_simplex4 (x[0], x[1], x[2], w, c);
}

/// `noise("usimplex", P, t)` with a color result.
void
osl_usimplexnoise_vvf (GlobalPtr r_, GlobalPtr x_, float w)
{
    const GlobalFloatCPtr x = (const GlobalFloatCPtr)x_;
    GlobalFloatPtr r        = (GlobalFloatPtr)r_;
    for (int c = 0; c < 3; ++c)
        r[c] = 0.5f * (vk_noise_simplex4 (x[0], x[1], x[2], w, c) + 1.0f);
}

// ---- NullNoise / UNullNoise (opnoise.cpp:645-693): constants --------------

/// `noise("null", ...)`: identically zero, scalar or vector, all dimensions.
float
osl_nullnoise_ff (float /*x*/)
{
    return 0.0f;
}

float
osl_nullnoise_fff (float /*x*/, float /*y*/)
{
    return 0.0f;
}

float
osl_nullnoise_fv (GlobalPtr /*x_*/)
{
    return 0.0f;
}

float
osl_nullnoise_fvf (GlobalPtr /*x_*/, float /*w*/)
{
    return 0.0f;
}

void
osl_nullnoise_vf (GlobalPtr r_, float /*x*/)
{
    GlobalFloatPtr r = (GlobalFloatPtr)r_;
    for (int c = 0; c < 3; ++c)
        r[c] = 0.0f;
}

void
osl_nullnoise_vff (GlobalPtr r_, float /*x*/, float /*y*/)
{
    GlobalFloatPtr r = (GlobalFloatPtr)r_;
    for (int c = 0; c < 3; ++c)
        r[c] = 0.0f;
}

void
osl_nullnoise_vv (GlobalPtr r_, GlobalPtr /*x_*/)
{
    GlobalFloatPtr r = (GlobalFloatPtr)r_;
    for (int c = 0; c < 3; ++c)
        r[c] = 0.0f;
}

void
osl_nullnoise_vvf (GlobalPtr r_, GlobalPtr /*x_*/, float /*w*/)
{
    GlobalFloatPtr r = (GlobalFloatPtr)r_;
    for (int c = 0; c < 3; ++c)
        r[c] = 0.0f;
}

/// `noise("unull", ...)`: identically one half, scalar or vector.
float
osl_unullnoise_ff (float /*x*/)
{
    return 0.5f;
}

float
osl_unullnoise_fff (float /*x*/, float /*y*/)
{
    return 0.5f;
}

float
osl_unullnoise_fv (GlobalPtr /*x_*/)
{
    return 0.5f;
}

float
osl_unullnoise_fvf (GlobalPtr /*x_*/, float /*w*/)
{
    return 0.5f;
}

void
osl_unullnoise_vf (GlobalPtr r_, float /*x*/)
{
    GlobalFloatPtr r = (GlobalFloatPtr)r_;
    for (int c = 0; c < 3; ++c)
        r[c] = 0.5f;
}

void
osl_unullnoise_vff (GlobalPtr r_, float /*x*/, float /*y*/)
{
    GlobalFloatPtr r = (GlobalFloatPtr)r_;
    for (int c = 0; c < 3; ++c)
        r[c] = 0.5f;
}

void
osl_unullnoise_vv (GlobalPtr r_, GlobalPtr /*x_*/)
{
    GlobalFloatPtr r = (GlobalFloatPtr)r_;
    for (int c = 0; c < 3; ++c)
        r[c] = 0.5f;
}

void
osl_unullnoise_vvf (GlobalPtr r_, GlobalPtr /*x_*/, float /*w*/)
{
    GlobalFloatPtr r = (GlobalFloatPtr)r_;
    for (int c = 0; c < 3; ++c)
        r[c] = 0.5f;
}

// ---------------------------------------------------------------------------
// The periodic family: pnoise / psnoise / pcellnoise / phashnoise
// ---------------------------------------------------------------------------
//
// opnoise.cpp's PNOISE_IMPL (opnoise.cpp:276-324) emits a different matrix from
// NOISE_IMPL, because the period is an argument rather than a property of the
// noise type:
//
//   _fff    float <- x, px                              scalar, 1D
//   _fffff  float <- x, y, px, py                       scalar, 2D
//   _fvv    float <- point P, point Pper                 scalar, 3D
//   _fvfvf  float <- P, float t, Pper, float tper        scalar, 4D
//   _vff    color <- x, px
//   _vffff  color <- x, y, px, py
//   _vvv    color <- P, Pper
//   _vvfvf  color <- P, t, Pper, tper
//
// Two different notions of "periodic" share that matrix.  The cell and hash
// fields wrap the *coordinates* in float and then hash the wrapped value
// (PeriodicAdaptionOf, oslnoise.h:482-548) -- for hash noise the wrap therefore
// changes the bits that get hashed, so the wrap has to be bit-exact.  The
// perlin fields keep the coordinates untouched and reduce only the lattice
// *keys* modulo the period with imod (HashScalarPeriodic /
// HashVectorPeriodic, oslnoise.h:1158-1284): the fade curve integrates to zero
// over one period, which is what makes the field seamless, and wrapping the
// coordinate instead would bend the gradient near the boundary.

// pnoise / psnoise: the perlin kernels with the period folded into the keys.
VK_NOISE_INLINE float
vk_noise_perlin1_p (float x, float px, int ch)
{
    return vk_noise_perlin1 (x, vk_period_int (px), ch);
}

VK_NOISE_INLINE float
vk_noise_perlin2_p (float x, float y, float px, float py, int ch)
{
    return vk_noise_perlin2 (x, y, vk_period_int (px), vk_period_int (py), ch);
}

VK_NOISE_INLINE VKDual
vk_noise_perlin3_p (VKDual x, VKDual y, VKDual z, float px, float py, float pz,
                    int ch)
{
    return vk_noise_perlin3_ch (x, y, z, vk_period_int (px),
                                vk_period_int (py), vk_period_int (pz), ch);
}

VK_NOISE_INLINE float
vk_noise_perlin4_p (float x, float y, float z, float w, float px, float py,
                    float pz, float pw, int ch)
{
    return vk_noise_perlin4 (x, y, z, w, vk_period_int (px),
                             vk_period_int (py), vk_period_int (pz),
                             vk_period_int (pw), ch);
}

// pcellnoise / phashnoise: wrap, then the ordinary cell / hash kernels.
VK_NOISE_INLINE float
vk_noise_pcell1 (float x, float px, int ch)
{
    return vk_noise_cell1 (vk_period_wrap (x, px), ch);
}

VK_NOISE_INLINE float
vk_noise_pcell2 (float x, float y, float px, float py, int ch)
{
    return vk_noise_cell2 (vk_period_wrap (x, px), vk_period_wrap (y, py), ch);
}

VK_NOISE_INLINE float
vk_noise_pcell3 (float x, float y, float z, float px, float py, float pz, int ch)
{
    return vk_noise_cell3 (vk_period_wrap (x, px), vk_period_wrap (y, py),
                           vk_period_wrap (z, pz), ch);
}

VK_NOISE_INLINE float
vk_noise_pcell4 (float x, float y, float z, float w, float px, float py,
                 float pz, float pw, int ch)
{
    return vk_noise_cell4 (vk_period_wrap (x, px), vk_period_wrap (y, py),
                           vk_period_wrap (z, pz), vk_period_wrap (w, pw), ch);
}

VK_NOISE_INLINE float
vk_noise_phash1 (float x, float px, int ch)
{
    return vk_noise_hash1 (vk_period_wrap (x, px), ch);
}

VK_NOISE_INLINE float
vk_noise_phash2 (float x, float y, float px, float py, int ch)
{
    return vk_noise_hash2 (vk_period_wrap (x, px), vk_period_wrap (y, py), ch);
}

VK_NOISE_INLINE float
vk_noise_phash3 (float x, float y, float z, float px, float py, float pz, int ch)
{
    return vk_noise_hash3 (vk_period_wrap (x, px), vk_period_wrap (y, py),
                           vk_period_wrap (z, pz), ch);
}

VK_NOISE_INLINE float
vk_noise_phash4 (float x, float y, float z, float w, float px, float py,
                 float pz, float pw, int ch)
{
    return vk_noise_hash4 (vk_period_wrap (x, px), vk_period_wrap (y, py),
                           vk_period_wrap (z, pz), vk_period_wrap (w, pw), ch);
}

// ---- pnoise: periodic perlin, remapped to [0,1] (oslnoise.h:2534-2580) ------

/// `pnoise("pnoise", s, sper)` / `pnoise("uperlin", s, sper)`.
float
osl_pnoise_fff (float x, float px)
{
    return 0.5f * (vk_noise_perlin1_p (x, px, -1) + 1.0f);
}

/// `pnoise("pnoise", s, t, sper, tper)`.
float
osl_pnoise_fffff (float x, float y, float px, float py)
{
    return 0.5f * (vk_noise_perlin2_p (x, y, px, py, -1) + 1.0f);
}

/// `pnoise("pnoise", P, Pper)`.
float
osl_pnoise_fvv (GlobalPtr x_, GlobalPtr px_)
{
    const GlobalFloatCPtr x  = (const GlobalFloatCPtr)x_;
    const GlobalFloatCPtr pp = (const GlobalFloatCPtr)px_;
    VKDual q = vk_noise_perlin3_p (vk_dual (x[0], 0.0f, 0.0f),
                                   vk_dual (x[1], 0.0f, 0.0f),
                                   vk_dual (x[2], 0.0f, 0.0f), pp[0], pp[1],
                                   pp[2], -1);
    return 0.5f * (q.val + 1.0f);
}

/// `pnoise("pnoise", P, t, Pper, tper)`.
float
osl_pnoise_fvfvf (GlobalPtr x_, float y, GlobalPtr px_, float py)
{
    const GlobalFloatCPtr x  = (const GlobalFloatCPtr)x_;
    const GlobalFloatCPtr pp = (const GlobalFloatCPtr)px_;
    return 0.5f
           * (vk_noise_perlin4_p (x[0], x[1], x[2], y, pp[0], pp[1], pp[2], py,
                                  -1)
              + 1.0f);
}

/// `pnoise("pnoise", s, sper)` with a color result.
void
osl_pnoise_vff (GlobalPtr r_, float x, float px)
{
    GlobalFloatPtr r = (GlobalFloatPtr)r_;
    for (int c = 0; c < 3; ++c)
        r[c] = 0.5f * (vk_noise_perlin1_p (x, px, c) + 1.0f);
}

/// `pnoise("pnoise", s, t, sper, tper)` with a color result.
void
osl_pnoise_vffff (GlobalPtr r_, float x, float y, float px, float py)
{
    GlobalFloatPtr r = (GlobalFloatPtr)r_;
    for (int c = 0; c < 3; ++c)
        r[c] = 0.5f * (vk_noise_perlin2_p (x, y, px, py, c) + 1.0f);
}

/// `pnoise("pnoise", P, Pper)` with a color result.
void
osl_pnoise_vvv (GlobalPtr r_, GlobalPtr x_, GlobalPtr px_)
{
    const GlobalFloatCPtr x  = (const GlobalFloatCPtr)x_;
    const GlobalFloatCPtr pp = (const GlobalFloatCPtr)px_;
    GlobalFloatPtr r         = (GlobalFloatPtr)r_;
    VKDual qx = vk_dual (x[0], 0.0f, 0.0f);
    VKDual qy = vk_dual (x[1], 0.0f, 0.0f);
    VKDual qz = vk_dual (x[2], 0.0f, 0.0f);
    for (int c = 0; c < 3; ++c)
        r[c] = 0.5f
               * (vk_noise_perlin3_p (qx, qy, qz, pp[0], pp[1], pp[2], c).val
                  + 1.0f);
}

/// `pnoise("pnoise", P, t, Pper, tper)` with a color result.
void
osl_pnoise_vvfvf (GlobalPtr r_, GlobalPtr x_, float y, GlobalPtr px_, float py)
{
    const GlobalFloatCPtr x  = (const GlobalFloatCPtr)x_;
    const GlobalFloatCPtr pp = (const GlobalFloatCPtr)px_;
    GlobalFloatPtr r         = (GlobalFloatPtr)r_;
    for (int c = 0; c < 3; ++c)
        r[c] = 0.5f
               * (vk_noise_perlin4_p (x[0], x[1], x[2], y, pp[0], pp[1], pp[2],
                                      py, c)
                  + 1.0f);
}

// ---- psnoise: periodic perlin, signed (oslnoise.h:2656-2697) ---------------

/// `pnoise("psnoise", s, sper)` / `pnoise("perlin", s, sper)`.
float
osl_psnoise_fff (float x, float px)
{
    return vk_noise_perlin1_p (x, px, -1);
}

/// `pnoise("psnoise", s, t, sper, tper)`.
float
osl_psnoise_fffff (float x, float y, float px, float py)
{
    return vk_noise_perlin2_p (x, y, px, py, -1);
}

/// `pnoise("psnoise", P, Pper)`.
float
osl_psnoise_fvv (GlobalPtr x_, GlobalPtr px_)
{
    const GlobalFloatCPtr x  = (const GlobalFloatCPtr)x_;
    const GlobalFloatCPtr pp = (const GlobalFloatCPtr)px_;
    return vk_noise_perlin3_p (vk_dual (x[0], 0.0f, 0.0f),
                               vk_dual (x[1], 0.0f, 0.0f),
                               vk_dual (x[2], 0.0f, 0.0f), pp[0], pp[1], pp[2],
                               -1)
               .val;
}

/// `pnoise("psnoise", P, t, Pper, tper)`.
float
osl_psnoise_fvfvf (GlobalPtr x_, float y, GlobalPtr px_, float py)
{
    const GlobalFloatCPtr x  = (const GlobalFloatCPtr)x_;
    const GlobalFloatCPtr pp = (const GlobalFloatCPtr)px_;
    return vk_noise_perlin4_p (x[0], x[1], x[2], y, pp[0], pp[1], pp[2], py,
                               -1);
}

/// `pnoise("psnoise", s, sper)` with a color result.
void
osl_psnoise_vff (GlobalPtr r_, float x, float px)
{
    GlobalFloatPtr r = (GlobalFloatPtr)r_;
    for (int c = 0; c < 3; ++c)
        r[c] = vk_noise_perlin1_p (x, px, c);
}

/// `pnoise("psnoise", s, t, sper, tper)` with a color result.
void
osl_psnoise_vffff (GlobalPtr r_, float x, float y, float px, float py)
{
    GlobalFloatPtr r = (GlobalFloatPtr)r_;
    for (int c = 0; c < 3; ++c)
        r[c] = vk_noise_perlin2_p (x, y, px, py, c);
}

/// `pnoise("psnoise", P, Pper)` with a color result.
void
osl_psnoise_vvv (GlobalPtr r_, GlobalPtr x_, GlobalPtr px_)
{
    const GlobalFloatCPtr x  = (const GlobalFloatCPtr)x_;
    const GlobalFloatCPtr pp = (const GlobalFloatCPtr)px_;
    GlobalFloatPtr r         = (GlobalFloatPtr)r_;
    VKDual qx = vk_dual (x[0], 0.0f, 0.0f);
    VKDual qy = vk_dual (x[1], 0.0f, 0.0f);
    VKDual qz = vk_dual (x[2], 0.0f, 0.0f);
    for (int c = 0; c < 3; ++c)
        r[c] = vk_noise_perlin3_p (qx, qy, qz, pp[0], pp[1], pp[2], c).val;
}

/// `pnoise("psnoise", P, t, Pper, tper)` with a color result.
void
osl_psnoise_vvfvf (GlobalPtr r_, GlobalPtr x_, float y, GlobalPtr px_, float py)
{
    const GlobalFloatCPtr x  = (const GlobalFloatCPtr)x_;
    const GlobalFloatCPtr pp = (const GlobalFloatCPtr)px_;
    GlobalFloatPtr r         = (GlobalFloatPtr)r_;
    for (int c = 0; c < 3; ++c)
        r[c] = vk_noise_perlin4_p (x[0], x[1], x[2], y, pp[0], pp[1], pp[2], py,
                                   c);
}

// ---- pcellnoise: periodic cell noise (oslnoise.h:550, 490-529) ------------

/// `pnoise("cell", s, sper)`.
float
osl_pcellnoise_fff (float x, float px)
{
    return vk_noise_pcell1 (x, px, -1);
}

/// `pnoise("cell", s, t, sper, tper)`.
float
osl_pcellnoise_fffff (float x, float y, float px, float py)
{
    return vk_noise_pcell2 (x, y, px, py, -1);
}

/// `pnoise("cell", P, Pper)`.
float
osl_pcellnoise_fvv (GlobalPtr x_, GlobalPtr px_)
{
    const GlobalFloatCPtr x  = (const GlobalFloatCPtr)x_;
    const GlobalFloatCPtr pp = (const GlobalFloatCPtr)px_;
    return vk_noise_pcell3 (x[0], x[1], x[2], pp[0], pp[1], pp[2], -1);
}

/// `pnoise("cell", P, t, Pper, tper)`.
float
osl_pcellnoise_fvfvf (GlobalPtr x_, float y, GlobalPtr px_, float py)
{
    const GlobalFloatCPtr x  = (const GlobalFloatCPtr)x_;
    const GlobalFloatCPtr pp = (const GlobalFloatCPtr)px_;
    return vk_noise_pcell4 (x[0], x[1], x[2], y, pp[0], pp[1], pp[2], py, -1);
}

/// `pnoise("cell", s, sper)` with a color result.
void
osl_pcellnoise_vff (GlobalPtr r_, float x, float px)
{
    GlobalFloatPtr r = (GlobalFloatPtr)r_;
    for (int c = 0; c < 3; ++c)
        r[c] = vk_noise_pcell1 (x, px, c);
}

/// `pnoise("cell", s, t, sper, tper)` with a color result.
void
osl_pcellnoise_vffff (GlobalPtr r_, float x, float y, float px, float py)
{
    GlobalFloatPtr r = (GlobalFloatPtr)r_;
    for (int c = 0; c < 3; ++c)
        r[c] = vk_noise_pcell2 (x, y, px, py, c);
}

/// `pnoise("cell", P, Pper)` with a color result.
void
osl_pcellnoise_vvv (GlobalPtr r_, GlobalPtr x_, GlobalPtr px_)
{
    const GlobalFloatCPtr x  = (const GlobalFloatCPtr)x_;
    const GlobalFloatCPtr pp = (const GlobalFloatCPtr)px_;
    GlobalFloatPtr r         = (GlobalFloatPtr)r_;
    for (int c = 0; c < 3; ++c)
        r[c] = vk_noise_pcell3 (x[0], x[1], x[2], pp[0], pp[1], pp[2], c);
}

/// `pnoise("cell", P, t, Pper, tper)` with a color result.
void
osl_pcellnoise_vvfvf (GlobalPtr r_, GlobalPtr x_, float y, GlobalPtr px_,
                      float py)
{
    const GlobalFloatCPtr x  = (const GlobalFloatCPtr)x_;
    const GlobalFloatCPtr pp = (const GlobalFloatCPtr)px_;
    GlobalFloatPtr r         = (GlobalFloatPtr)r_;
    for (int c = 0; c < 3; ++c)
        r[c] = vk_noise_pcell4 (x[0], x[1], x[2], y, pp[0], pp[1], pp[2], py,
                                c);
}

// ---- phashnoise: periodic hash noise (oslnoise.h:551, 490-529) -------------

/// `pnoise("hash", s, sper)`.
float
osl_phashnoise_fff (float x, float px)
{
    return vk_noise_phash1 (x, px, -1);
}

/// `pnoise("hash", s, t, sper, tper)`.
float
osl_phashnoise_fffff (float x, float y, float px, float py)
{
    return vk_noise_phash2 (x, y, px, py, -1);
}

/// `pnoise("hash", P, Pper)`.
float
osl_phashnoise_fvv (GlobalPtr x_, GlobalPtr px_)
{
    const GlobalFloatCPtr x  = (const GlobalFloatCPtr)x_;
    const GlobalFloatCPtr pp = (const GlobalFloatCPtr)px_;
    return vk_noise_phash3 (x[0], x[1], x[2], pp[0], pp[1], pp[2], -1);
}

/// `pnoise("hash", P, t, Pper, tper)`.
float
osl_phashnoise_fvfvf (GlobalPtr x_, float y, GlobalPtr px_, float py)
{
    const GlobalFloatCPtr x  = (const GlobalFloatCPtr)x_;
    const GlobalFloatCPtr pp = (const GlobalFloatCPtr)px_;
    return vk_noise_phash4 (x[0], x[1], x[2], y, pp[0], pp[1], pp[2], py, -1);
}

/// `pnoise("hash", s, sper)` with a color result.
void
osl_phashnoise_vff (GlobalPtr r_, float x, float px)
{
    GlobalFloatPtr r = (GlobalFloatPtr)r_;
    for (int c = 0; c < 3; ++c)
        r[c] = vk_noise_phash1 (x, px, c);
}

/// `pnoise("hash", s, t, sper, tper)` with a color result.
void
osl_phashnoise_vffff (GlobalPtr r_, float x, float y, float px, float py)
{
    GlobalFloatPtr r = (GlobalFloatPtr)r_;
    for (int c = 0; c < 3; ++c)
        r[c] = vk_noise_phash2 (x, y, px, py, c);
}

/// `pnoise("hash", P, Pper)` with a color result.
void
osl_phashnoise_vvv (GlobalPtr r_, GlobalPtr x_, GlobalPtr px_)
{
    const GlobalFloatCPtr x  = (const GlobalFloatCPtr)x_;
    const GlobalFloatCPtr pp = (const GlobalFloatCPtr)px_;
    GlobalFloatPtr r         = (GlobalFloatPtr)r_;
    for (int c = 0; c < 3; ++c)
        r[c] = vk_noise_phash3 (x[0], x[1], x[2], pp[0], pp[1], pp[2], c);
}

/// `pnoise("hash", P, t, Pper, tper)` with a color result.
void
osl_phashnoise_vvfvf (GlobalPtr r_, GlobalPtr x_, float y, GlobalPtr px_,
                      float py)
{
    const GlobalFloatCPtr x  = (const GlobalFloatCPtr)x_;
    const GlobalFloatCPtr pp = (const GlobalFloatCPtr)px_;
    GlobalFloatPtr r         = (GlobalFloatPtr)r_;
    for (int c = 0; c < 3; ++c)
        r[c] = vk_noise_phash4 (x[0], x[1], x[2], y, pp[0], pp[1], pp[2], py,
                                c);
}

// ---------------------------------------------------------------------------
// Gabor noise, for the runtime-dispatched entry point
// ---------------------------------------------------------------------------
//
// A shader whose noise type is a string the compiler cannot resolve (`param
// string noise_type "gabor" [[int lockgeom=0]]`) reaches the device as one
// call to `osl_genericnoise_dvdfdf`, which has to serve every noise type at
// run time -- the per-type kernels above are invisible to it.  Gabor is the
// only type in that set without a closed form: OSL builds it as sparse
// convolution (Lagae et al.) over the 3x3x3 cells around the sample, each cell
// holding a Poisson-distributed number of randomly placed, oriented and phased
// Gabor impulses, and -- when the footprint allows -- each impulse is squeezed
// through the pixel filter before the 2D slice of its kernel is evaluated.
// The code below follows src/liboslnoise/gabornoise.cpp and gabornoise.h
// function by function; the comment references are to those two files.
//
// Two departures, both forced by the device.  The CPU keeps its filter state
// in a Matrix33/Matrix22 pair inside GaborParams; a struct-shaped argument or
// return value here would leave the `alloca` that the note above VKDual
// warns about, so everything is flattened to scalars and passed by value.
// And the handful of constants the CPU forms in double (`1.33333 * M_PI`,
// `1/(4*pi^2)`, the `2.0` Gabor frequency) are formed in float, which moves
// `a` by ~1e-7 relative -- five orders of magnitude below the 0.03 tolerance
// the noise testsuite judges by.

VK_NOISE_INLINE float
vk_clampf (float x, float lo, float hi)
{
    return (x < lo) ? lo : ((x > hi) ? hi : x);
}

VK_NOISE_INLINE float
vk_maxf (float a, float b)
{
    return a > b ? a : b;
}

/// OIIO::wrap(float, period) (gabornoise.h:184-191), periodic noise only.
VK_NOISE_INLINE float
vk_wrap1 (float s, float period)
{
    period = __builtin_floorf (period);
    if (period < 1.0f)
        period = 1.0f;
    return s - period * __builtin_floorf (s / period);
}

VK_NOISE_INLINE Vec3
vk_v3 (float x, float y, float z)
{
    Vec3 v;
    v.x = x;
    v.y = y;
    v.z = z;
    return v;
}

/// gabor_mul_m22_v2 (gabornoise.h:143-149), returning by value: an out
/// parameter would be a pointer into a local, i.e. an `alloca`.
struct VKVec2 {
    float x, y;
};

VK_NOISE_INLINE VKVec2
vk_v2 (float x, float y)
{
    VKVec2 v;
    v.x = x;
    v.y = y;
    return v;
}

/// Imath's Vec3::dot, in its left-to-right order.
VK_NOISE_INLINE float
vk_v3_dot (Vec3 a, Vec3 b)
{
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

VK_NOISE_INLINE Vec3
vk_v3_cross (Vec3 a, Vec3 b)
{
    return vk_v3 (a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z,
                  a.x * b.y - a.y * b.x);
}

/// Imath's Vec3::normalize divides component by component instead of
/// multiplying by the reciprocal length (ImathVec.h:2083-2101), and the Gabor
/// code feeds the result straight back into dot products -- keep the divide.
VK_NOISE_INLINE Vec3
vk_v3_normalize (Vec3 a)
{
    float l = __builtin_sqrtf (vk_v3_dot (a, a));
    if (l == 0.0f)
        return a;
    return vk_v3 (a.x / l, a.y / l, a.z / l);
}

/// The four-key inthash of oslnoise.h:262-274, the seed of fast_rng.  By
/// value: the CPU version takes three pointers, and a pointer to a local is
/// exactly the shape this file must not produce.
VK_NOISE_INLINE unsigned
vk_inthash4 (unsigned k0, unsigned k1, unsigned k2, unsigned k3)
{
    unsigned start = 0xdeadbeefu + (4u << 2) + 13u;
    unsigned a = start + k0, b = start + k1, c = start + k2;
    a -= c;
    a ^= vk_rotl32 (c, 4);
    c += b;
    b -= a;
    b ^= vk_rotl32 (a, 6);
    a += c;
    c -= b;
    c ^= vk_rotl32 (b, 8);
    b += a;
    a -= c;
    a ^= vk_rotl32 (c, 16);
    c += b;
    b -= a;
    b ^= vk_rotl32 (a, 19);
    a += c;
    c -= b;
    c ^= vk_rotl32 (b, 4);
    b += a;
    a += k3;
    return vk_bjfinal (a, b, c);
}

/// A Dual2<Vec2>: only the 2D kernel argument needs one.
struct VKDual2 {
    VKDual x, y;
};

/// A Dual2<Vec3>: positions, differences and impulses all travel as one.
struct VKDual3 {
    VKDual x, y, z;
};

VK_NOISE_INLINE VKDual2
vk_d2 (VKDual x, VKDual y)
{
    VKDual2 d;
    d.x = x;
    d.y = y;
    return d;
}

VK_NOISE_INLINE VKDual3
vk_d3 (VKDual x, VKDual y, VKDual z)
{
    VKDual3 d;
    d.x = x;
    d.y = y;
    d.z = z;
    return d;
}

VK_NOISE_INLINE VKDual3
vk_d3_sub (VKDual3 a, VKDual3 b)
{
    return vk_d3 (vk_dual_sub (a.x, b.x), vk_dual_sub (a.y, b.y),
                  vk_dual_sub (a.z, b.z));
}

VK_NOISE_INLINE VKDual3
vk_d3_mulf (VKDual3 a, float k)
{
    return vk_d3 (vk_dual_mulf (a.x, k), vk_dual_mulf (a.y, k),
                  vk_dual_mulf (a.z, k));
}

/// Dual2<Vec2>::dot(Dual2<Vec2>): the value dot, then the two chain-rule
/// terms.
VK_NOISE_INLINE VKDual
vk_d2_dotd (VKDual2 a, VKDual2 b)
{
    return vk_dual (a.x.val * b.x.val + a.y.val * b.y.val,
                    a.x.dx * b.x.val + a.y.dx * b.y.val
                        + a.x.val * b.x.dx + a.y.val * b.y.dx,
                    a.x.dy * b.x.val + a.y.dy * b.y.val
                        + a.x.val * b.x.dy + a.y.val * b.y.dy);
}

/// dot(Vec2, Dual2<Vec2>) -- the omega is not a dual, only x is.
VK_NOISE_INLINE VKDual
vk_d2_dotv (float ox, float oy, VKDual2 b)
{
    return vk_dual (ox * b.x.val + oy * b.y.val, ox * b.x.dx + oy * b.y.dx,
                    ox * b.x.dy + oy * b.y.dy);
}

VK_NOISE_INLINE VKDual
vk_d3_dotd (VKDual3 a, VKDual3 b)
{
    return vk_dual (vk_v3_dot (vk_v3 (a.x.val, a.y.val, a.z.val),
                               vk_v3 (b.x.val, b.y.val, b.z.val)),
                    a.x.dx * b.x.val + a.y.dx * b.y.val + a.z.dx * b.z.val
                        + a.x.val * b.x.dx + a.y.val * b.y.dx
                        + a.z.val * b.z.dx,
                    a.x.dy * b.x.val + a.y.dy * b.y.val + a.z.dy * b.z.val
                        + a.x.val * b.x.dy + a.y.val * b.y.dy
                        + a.z.val * b.z.dy);
}

/// dot(Vec3, Dual2<Vec3>).
VK_NOISE_INLINE VKDual
vk_d3_dotv (Vec3 a, VKDual3 b)
{
    return vk_dual (vk_v3_dot (a, vk_v3 (b.x.val, b.y.val, b.z.val)),
                    vk_v3_dot (a, vk_v3 (b.x.dx, b.y.dx, b.z.dx)),
                    vk_v3_dot (a, vk_v3 (b.x.dy, b.y.dy, b.z.dy)));
}

/// Dual2<float> exp: d/dx exp(u) = exp(u) * du, one factor for both slots.
VK_NOISE_INLINE VKDual
vk_dual_exp (VKDual a)
{
    float e = __builtin_expf (a.val);
    return vk_dual (e, e * a.dx, e * a.dy);
}

/// Dual2<float> cos: the derivative factor is -sin(u).
VK_NOISE_INLINE VKDual
vk_dual_cos (VKDual a)
{
    float s = -__builtin_sinf (a.val);
    return vk_dual (__builtin_cosf (a.val), s * a.dx, s * a.dy);
}

/// Matrix22 from Imath, flattened to its four entries m[i][j].  The Gabor
/// filter only ever needs a symmetric 2x2, but the same code multiplies it
/// with the (non-symmetric) screen-to-tangent map first, so keep the order.
struct VKMat22 {
    float m00, m01, m10, m11;
};

VK_NOISE_INLINE VKMat22
vk_m22 (float m00, float m01, float m10, float m11)
{
    VKMat22 m;
    m.m00 = m00;
    m.m01 = m01;
    m.m10 = m10;
    m.m11 = m11;
    return m;
}

VK_NOISE_INLINE VKMat22
vk_m22_add (VKMat22 a, VKMat22 b)
{
    return vk_m22 (a.m00 + b.m00, a.m01 + b.m01, a.m10 + b.m10,
                   a.m11 + b.m11);
}

/// ImathMatrix.h's Matrix22 operator*: tmp[i][j] = sum_k a[i][k] * b[k][j].
VK_NOISE_INLINE VKMat22
vk_m22_mul (VKMat22 a, VKMat22 b)
{
    return vk_m22 (a.m00 * b.m00 + a.m01 * b.m10,
                   a.m00 * b.m01 + a.m01 * b.m11,
                   a.m10 * b.m00 + a.m11 * b.m10,
                   a.m10 * b.m01 + a.m11 * b.m11);
}

VK_NOISE_INLINE VKMat22
vk_m22_muls (VKMat22 a, float s)
{
    return vk_m22 (a.m00 * s, a.m01 * s, a.m10 * s, a.m11 * s);
}

/// gabor_mul_m22_v2 (gabornoise.h:143-149), returning by value: an out
/// parameter would be a pointer into a local, i.e. an `alloca`.
VK_NOISE_INLINE VKVec2
vk_m22_mulv (VKMat22 m, VKVec2 v)
{
    VKVec2 r;
    r.x = v.x * m.m00 + v.y * m.m10;
    r.y = v.x * m.m01 + v.y * m.m11;
    return r;
}

VK_NOISE_INLINE float
vk_m22_det (VKMat22 a)
{
    return a.m00 * a.m11 - a.m10 * a.m01;
}

/// Imath's Matrix22::inverse (ImathMatrix.h:1837-1868): the inverse is
/// (m11, -m01, -m10, m00) / r with r the determinant, and the |r| < 1 branch
/// is an underflow guard -- it divides element by element unless one of them
/// is so large that |r|/FLT_MIN no longer exceeds it, in which case the CPU
/// gives up and returns the identity.
VK_NOISE_INLINE VKMat22
vk_m22_inv (VKMat22 a)
{
    VKMat22 s = vk_m22 (a.m11, -a.m01, -a.m10, a.m00);
    float r   = a.m00 * a.m11 - a.m10 * a.m01;
    if (__builtin_fabsf (r) >= 1.0f)
        return vk_m22 (s.m00 / r, s.m01 / r, s.m10 / r, s.m11 / r);
    float mr = __builtin_fabsf (r) / 1.17549435e-38f;
    if (mr > __builtin_fabsf (s.m00) && mr > __builtin_fabsf (s.m01)
        && mr > __builtin_fabsf (s.m10) && mr > __builtin_fabsf (s.m11))
        return vk_m22 (s.m00 / r, s.m01 / r, s.m10 / r, s.m11 / r);
    return vk_m22 (1.0f, 0.0f, 0.0f, 1.0f);
}

/// GaborParams (gabornoise.cpp:20-72) plus what gabor_setup_filter
/// (:227-263) hangs off it.  The CPU's `local` Matrix33 is only used by
/// multMatrix, which for M = cols(t, b, n) is (dot(v,t), dot(v,b), dot(v,n)),
/// so the three unit vectors stand in for it.
struct VKGabor {
    Vec3 omega;  // anisotropic orientation, from NoiseParams' direction
    Vec3 period;
    int anisotropic, do_filter, periodic;
    float weight, bandwidth, a, radius, radius2, radius3, radius_inv;
    float lambda, sqrt_lambda_inv;
    Vec3 N, T, B;  // the orthonormal frame of the filter
    VKMat22 filter;
    float det_filter;
};

/// `GaborParams(opt)` from the NoiseParams an `osl_init_noise_options` call
/// left in the parameter block: [0] anisotropic, [1] do_filter, [2..4]
/// direction, [5] bandwidth, [6] impulses.
VK_NOISE_INLINE VKGabor
vk_gabor_params (GlobalFloatCPtr opt)
{
    const GlobalIntCPtr oi = (const GlobalIntCPtr)opt;
    VKGabor gp;
    gp.omega           = vk_v3 (opt[2], opt[3], opt[4]);
    gp.period          = vk_v3 (1.0f, 1.0f, 1.0f);
    gp.anisotropic     = oi[0];
    gp.do_filter       = oi[1];
    gp.periodic        = 0;
    gp.weight          = 1.0f;  // Gabor_Impulse_Weight
    gp.bandwidth       = vk_clampf (opt[5], 0.01f, 100.0f);
    gp.det_filter      = 1.0f;
    float two_to_bw    = __builtin_exp2f (gp.bandwidth);
    gp.a               = 2.0f
                         * ((two_to_bw - 1.0f) / (two_to_bw + 1.0f))
                         * 2.128934f;  // Gabor_Frequency * SQRT_PI_OVER_LN2
    gp.radius     = __builtin_sqrtf (-__builtin_logf (0.02f) / 3.14159265f)
                    / gp.a;  // -log(Gabor_Truncate) / pi
    gp.radius2    = gp.radius * gp.radius;
    gp.radius3    = gp.radius2 * gp.radius;
    gp.radius_inv = 1.0f / gp.radius;
    float impulses = vk_clampf (opt[6], 1.0f, 32.0f);
    gp.lambda      = impulses / (4.1887798f * gp.radius3);
    gp.sqrt_lambda_inv = 1.0f / __builtin_sqrtf (gp.lambda);
    gp.N               = vk_v3 (0.0f, 0.0f, 1.0f);
    gp.T               = vk_v3 (1.0f, 0.0f, 0.0f);
    gp.B               = vk_v3 (0.0f, 1.0f, 0.0f);
    gp.filter          = vk_m22 (1.0f, 0.0f, 0.0f, 1.0f);
    return gp;
}

/// gabor_setup_filter (gabornoise.cpp:227-263): build the tangent frame from
/// the footprint, then the texture-space filter matrix.  The CPU turns
/// filtering off (and stops) when either the footprint is degenerate or the
/// filter's determinant has underflowed.
VK_NOISE_INLINE VKGabor
vk_gabor_setup_filter (VKGabor gp, VKDual3 P)
{
    Vec3 dPds = vk_v3 (P.x.dx, P.y.dx, P.z.dx);
    Vec3 dPdt = vk_v3 (P.x.dy, P.y.dy, P.z.dy);
    Vec3 n    = vk_v3_cross (dPds, dPdt);
    if (vk_v3_dot (n, n) < 1.0e-6f) {  // deriv shorter than 1/1000
        gp.do_filter = 0;
        return gp;
    }
    // make_orthonormals (gabornoise.h:208-220)
    n = vk_v3_normalize (n);
    Vec3 t;
    if (__builtin_fabsf (n.x) < 0.9f)
        t = vk_v3 (0.0f, n.z, -n.y);  // n cross (1,0,0)
    else
        t = vk_v3 (-n.z, 0.0f, n.x);  // n cross (0,1,0)
    t           = vk_v3_normalize (t);
    Vec3 b      = vk_v3_cross (n, t);

    // Mtex_to_tan is cols(t, b, n), Mscreen_to_tex is cols(dPds, dPdt, 0), and
    // only the upper-left 2x2 block of their product is used:
    // M[i][j] = dPds[i] * t[j] + dPdt[i] * b[j]  (gabornoise.cpp:244-248).
    float p00 = dPds.x * t.x + dPdt.x * b.x;
    float p01 = dPds.x * t.y + dPdt.x * b.y;
    float p10 = dPds.y * t.x + dPdt.y * b.x;
    float p11 = dPds.y * t.y + dPdt.y * b.y;
    VKMat22 M = vk_m22 (p00, p01, p10, p11);
    // Sigma_f_scr is 0.5^2 * I, so the triple product is exact in its scale.
    VKMat22 Sigma_f_scr = vk_m22 (0.25f, 0.0f, 0.0f, 0.25f);
    VKMat22 Sigma_f_tan
        = vk_m22_mul (vk_m22_mul (vk_m22 (p00, p10, p01, p11), Sigma_f_scr),
                      M);

    gp.N          = n;
    gp.T          = t;
    gp.B          = b;
    gp.filter     = Sigma_f_tan;
    gp.det_filter = vk_m22_det (Sigma_f_tan);
    if (gp.det_filter < 1.0e-18f)
        gp.do_filter = 0;  // tiny values would only be numerical noise
    return gp;
}

/// gabor_kernel with VEC = Vec3 (gabornoise.h:111-120).
VK_NOISE_INLINE VKDual
vk_gabor_kernel3 (VKDual weight, Vec3 omega, VKDual phi, float a,
                  VKDual3 x)
{
    VKDual g = vk_dual_exp (
        vk_dual_mulf (vk_d3_dotd (x, x), -3.141592653589793f * (a * a)));
    VKDual h = vk_dual_cos (
        vk_dual_add (vk_dual_mulf (vk_d3_dotv (omega, x), 6.283185307179586f),
                     phi));
    return vk_dual_mul (vk_dual_mul (weight, g), h);
}

/// The four parameters of the filtered 2D kernel (Equation 10).
struct VKGabor2 {
    VKDual weight;
    float a;
    float omega_x, omega_y;
    VKDual phi;
};

/// filter_gabor_kernel_2d (gabornoise.h:153-181): squeeze an impulse through
/// the texture-space filter.  The Gaussian envelopes are symmetric, so only
/// their 2x2 forms matter and the exponentials stay scalars.
VK_NOISE_INLINE VKGabor2
vk_gabor_filter2d (VKMat22 Sigma_f, VKDual w, float a, float mu_x, float mu_y,
                   VKDual phi)
{
    float pi2         = 6.283185307179586f;  // float(M_TWO_PI)
    VKMat22 Sigma_G   = vk_m22 (a * a / pi2, 0.0f, 0.0f, a * a / pi2);
    float c_F         = 1.0f / (pi2 * __builtin_sqrtf (vk_m22_det (Sigma_f)));
    VKMat22 Sigma_F   = vk_m22_muls (vk_m22_inv (Sigma_f), 0.025330296f);
    VKMat22 Sigma_GF  = vk_m22_add (Sigma_G, Sigma_F);

    // c_GF = c_F * c_G * (1/(2pi*sqrt(det))) * exp(-0.5 * mu^T * Sigma^-1 * mu)
    VKMat22 GFi = vk_m22_inv (Sigma_GF);
    VKVec2 gv   = vk_m22_mulv (GFi, vk_v2 (mu_x, mu_y));
    float k     = c_F
                 * (1.0f / (pi2 * __builtin_sqrtf (vk_m22_det (Sigma_GF))))
                 * __builtin_expf (-0.5f * (gv.x * mu_x + gv.y * mu_y));

    // Sigma_GF = (Sigma_F^-1 + Sigma_G^-1)^-1, mu_GF = Sigma_GF * Sigma_G^-1 *
    // mu_G
    VKMat22 Sigma_G_i   = vk_m22_inv (Sigma_G);
    VKMat22 Sigma_GF2   = vk_m22_inv (
        vk_m22_add (vk_m22_inv (Sigma_F), Sigma_G_i));
    VKMat22 Sigma_GF_Gi = vk_m22_mul (Sigma_GF2, Sigma_G_i);
    VKVec2 mv           = vk_m22_mulv (Sigma_GF_Gi, vk_v2 (mu_x, mu_y));

    VKGabor2 r;
    r.weight  = vk_dual_mulf (w, k);
    r.a       = __builtin_sqrtf (
        pi2 * __builtin_sqrtf (vk_m22_det (Sigma_GF2)));
    r.omega_x = mv.x;
    r.omega_y = mv.y;
    r.phi     = phi;
    return r;
}

/// gabor_kernel with VEC = Vec2.
VK_NOISE_INLINE VKDual
vk_gabor_kernel2 (VKDual weight, float ox, float oy, VKDual phi, float a,
                  VKDual2 x)
{
    VKDual g = vk_dual_exp (
        vk_dual_mulf (vk_d2_dotd (x, x), -3.141592653589793f * (a * a)));
    VKDual h = vk_dual_cos (
        vk_dual_add (vk_dual_mulf (vk_d2_dotv (ox, oy, x), 6.283185307179586f),
                     phi));
    return vk_dual_mul (vk_dual_mul (weight, g), h);
}

/// gabor_cell (gabornoise.cpp:119-190): every impulse of the cell whose
/// corner is c_i.
VK_NOISE_INLINE VKDual
vk_gabor_cell (VKGabor gp, Vec3 c_i, VKDual3 x_c_i, int seed)
{
    // fast_rng (gabornoise.h:69-101): the cell's integer corner plus the
    // channel seed, and the state is never allowed to be zero.
    Vec3 p = c_i;
    if (gp.periodic)
        p = vk_v3 (vk_wrap1 (c_i.x, gp.period.x),
                   vk_wrap1 (c_i.y, gp.period.y),
                   vk_wrap1 (c_i.z, gp.period.z));
    unsigned rs = vk_inthash4 ((unsigned)vk_ifloor (p.x),
                               (unsigned)vk_ifloor (p.y),
                               (unsigned)vk_ifloor (p.z), (unsigned)seed);
    if (rs == 0u)
        rs = 1u;

    // rng.poisson(lambda * radius^3): draw until the running product of
    // uniforms falls below exp(-mean).  The cap only exists so that a
    // pathological mean cannot spin the device forever; the impulse counts
    // NoiseParams allows never come close to it.
    float mean = gp.lambda * gp.radius3;
    float g    = __builtin_expf (-mean);
    int n_imp  = 0;
    rs *= 3039177861u;
    float t = (float)rs / 4294967296.0f;
    while (t > g && n_imp < 4096) {
        ++n_imp;
        rs *= 3039177861u;
        t *= (float)rs / 4294967296.0f;
    }

    VKDual sum = vk_dual (0.0f, 0.0f, 0.0f);
    for (int i = 0; i < n_imp; ++i) {
        // One draw at a time, in the order the CPU pins down: z, then y,
        // then x (gabornoise.cpp:128-135, whose comment spells out why).
        rs *= 3039177861u;
        float z_rng = (float)rs / 4294967296.0f;
        rs *= 3039177861u;
        float y_rng = (float)rs / 4294967296.0f;
        rs *= 3039177861u;
        float x_rng = (float)rs / 4294967296.0f;

        // x_k_i = radius * (x_c_i - x_i_c)
        VKDual3 x_k_i = vk_d3_mulf (
            vk_d3 (vk_dual_subf (x_c_i.x, x_rng),
                   vk_dual_subf (x_c_i.y, y_rng),
                   vk_dual_subf (x_c_i.z, z_rng)),
            gp.radius);

        // gabor_sample (gabornoise.cpp:78-113)
        Vec3 omega_i;
        if (gp.anisotropic == 1) {
            omega_i = gp.omega;
        } else if (gp.anisotropic == 0) {
            rs *= 3039177861u;
            float omega_t = 6.283185307179586f * ((float)rs / 4294967296.0f);
            rs *= 3039177861u;
            float r           = (float)rs / 4294967296.0f;
            // OIIO::lerp(-1, 1, r) is v0*(1-x) + v1*x, not 2*r - 1
            float cos_omega_p = -1.0f * (1.0f - r) + 1.0f * r;
            float sin_omega_p = __builtin_sqrtf (
                vk_maxf (0.0f, 1.0f - cos_omega_p * cos_omega_p));
            omega_i = vk_v3_normalize (
                vk_v3 (__builtin_cosf (omega_t) * sin_omega_p,
                       __builtin_sinf (omega_t) * sin_omega_p, cos_omega_p));
        } else {
            // hybrid: a cone around the requested orientation
            float omega_r = __builtin_sqrtf (vk_v3_dot (gp.omega, gp.omega));
            rs *= 3039177861u;
            float omega_t = 6.283185307179586f * ((float)rs / 4294967296.0f);
            omega_i = vk_v3 (omega_r * __builtin_cosf (omega_t),
                             omega_r * __builtin_sinf (omega_t), 0.0f);
        }
        rs *= 3039177861u;
        float phi_i = 6.283185307179586f * ((float)rs / 4294967296.0f);

        // Radius test on the value only, as Vec3::length2 does.
        float kx = x_k_i.x.val, ky = x_k_i.y.val, kz = x_k_i.z.val;
        if (kx * kx + ky * ky + kz * kz >= gp.radius2)
            continue;

        if (!gp.do_filter) {
            sum = vk_dual_add (
                sum, vk_gabor_kernel3 (vk_dual (gp.weight, 0.0f, 0.0f),
                                       omega_i, vk_dual (phi_i, 0.0f, 0.0f),
                                       gp.a, x_k_i));
            continue;
        }

        // multMatrix(Mtex_to_tan, v) is (dot(v,t), dot(v,b), dot(v,n)).
        Vec3 omega_i_t = vk_v3 (vk_v3_dot (omega_i, gp.T),
                                vk_v3_dot (omega_i, gp.B),
                                vk_v3_dot (omega_i, gp.N));

        // slice_gabor_kernel_3d (gabornoise.h:124-139): w_s = w *
        // exp(-pi*a^2*d^2), phi_s = phi - 2pi*d*omega.z
        VKDual d_i = vk_dual_neg (vk_d3_dotv (gp.N, x_k_i));
        VKDual w_s = vk_dual_mulf (
            vk_dual_exp (vk_dual_mulf (vk_dual_mul (d_i, d_i),
                                       -3.141592653589793f * (gp.a * gp.a))),
            gp.weight);
        VKDual phi_s = vk_dual_addf (
            vk_dual_neg (vk_dual_mulf (vk_dual_mulf (d_i, 6.283185307179586f),
                                       omega_i_t.z)),
            phi_i);

        VKGabor2 f = vk_gabor_filter2d (gp.filter, w_s, gp.a, omega_i_t.x,
                                        omega_i_t.y, phi_s);

        // The 2D kernel runs on the xy of multMatrix(gp.local, x_k_i).
        VKDual gk = vk_gabor_kernel2 (
            f.weight, f.omega_x, f.omega_y, f.phi, f.a,
            vk_d2 (vk_d3_dotv (gp.T, x_k_i), vk_d3_dotv (gp.B, x_k_i)));
        if (!vk_finite (gk.val))
            // Numeric failure of the filtered version: fall back on the
            // unfiltered 3D kernel (gabornoise.cpp:178-183).
            gk = vk_gabor_kernel3 (vk_dual (gp.weight, 0.0f, 0.0f), omega_i,
                                   vk_dual (phi_i, 0.0f, 0.0f), gp.a,
                                   x_k_i);
        sum = vk_dual_add (sum, gk);
    }

    return sum;
}

/// gabor_grid (gabornoise.cpp:195-213): the 27 neighbouring cells.
VK_NOISE_INLINE VKDual
vk_gabor_grid (VKGabor gp, VKDual3 x_g, int seed)
{
    Vec3 floor_x_g = vk_v3 (__builtin_floorf (x_g.x.val),
                            __builtin_floorf (x_g.y.val),
                            __builtin_floorf (x_g.z.val));
    VKDual3 x_c    = vk_d3 (vk_dual_subf (x_g.x, floor_x_g.x),
                            vk_dual_subf (x_g.y, floor_x_g.y),
                            vk_dual_subf (x_g.z, floor_x_g.z));
    VKDual sum     = vk_dual (0.0f, 0.0f, 0.0f);
    for (int k = -1; k <= 1; ++k)
        for (int j = -1; j <= 1; ++j)
            for (int i = -1; i <= 1; ++i) {
                float fi = (float)i, fj = (float)j, fk = (float)k;
                Vec3 c_i = vk_v3 (floor_x_g.x + fi, floor_x_g.y + fj,
                                  floor_x_g.z + fk);
                VKDual3 x_c_i = vk_d3 (vk_dual_subf (x_c.x, fi),
                                       vk_dual_subf (x_c.y, fj),
                                       vk_dual_subf (x_c.z, fk));
                sum = vk_dual_add (sum,
                                   vk_gabor_cell (gp, c_i, x_c_i, seed));
            }
    return vk_dual_mulf (sum, gp.sqrt_lambda_inv);
}

/// gabor3 (gabornoise.cpp:315-333): one channel of the Vec3 result.
VK_NOISE_INLINE VKDual
vk_gabor3 (VKDual3 P, GlobalFloatCPtr opt, int seed)
{
    VKGabor gp = vk_gabor_params (opt);
    if (gp.do_filter)
        gp = vk_gabor_setup_filter (gp, P);
    // gabor_evaluate: x_g = x * radius_inv
    VKDual r = vk_gabor_grid (gp, vk_d3_mulf (P, gp.radius_inv), seed);

    // The empirical [-1,1] normalisation of :328-332.
    float var   = 1.0f
                  / (4.0f * 1.4142135f * (gp.a * gp.a * gp.a));  // sqrtf(2)
    float scale = 1.0f / (3.0f * __builtin_sqrtf (var));
    scale *= 0.5f;
    return vk_dual_mulf (r, scale);
}

/// The value-only 2D kernels behind `noise(name, s, t)`.
VK_NOISE_INLINE float
vk_noise_v (float x, float y, int ch, int kind)
{
    if (kind == 2)  // cell
        return vk_noise_cell2 (x, y, ch);
    if (kind == 3)  // simplex
        return vk_noise_simplex2 (x, y, ch);
    if (kind == 4)  // usimplex
        return 0.5f * (vk_noise_simplex2 (x, y, ch) + 1.0f);
    if (kind == 1)  // signed perlin
        return vk_noise_perlin2 (x, y, 0, 0, ch);
    return 0.5f * (vk_noise_perlin2 (x, y, 0, 0, ch) + 1.0f);  // uperlin
}


/// `osl_init_noise_options` (opnoise.cpp:890-894): `new (opt) NoiseParams`.
/// The device has no heap here -- the block is already sized in the shader's
/// parameter data -- so this writes the defaults NoiseParams' constructor
/// would (oslexec_pvt.h:2640-2655): isotropic, filtering on, direction
/// (1,0,0), bandwidth 1, impulses 16.
void
osl_init_noise_options (GlobalPtr /*sg*/, GlobalPtr opt)
{
    GlobalIntPtr oi   = (GlobalIntPtr)opt;
    GlobalFloatPtr of = (GlobalFloatPtr)opt;
    oi[0]             = 0;     // anisotropic
    oi[1]             = 1;     // do_filter
    of[2]             = 1.0f;  // direction
    of[3]             = 0.0f;
    of[4]             = 0.0f;
    of[5]             = 1.0f;   // bandwidth
    of[6]             = 16.0f;  // impulses
}


/// `osl_bind_interpolated_param` (shadingsys.cpp:5161-5196): before using a
/// parameter declared `[[int lockgeom=0]]` the shader asks the renderer for
/// userdata, and keeps the constant it was compiled with unless there is
/// some.  This renderer supplies none, so report the "looked and did not find"
/// state (1) and answer 0 -- the same thing the CPU does when get_userdata()
/// fails.  The value already sitting in symbol_data is the shader's own
/// constant, which is what the noise type ends up being.
int
osl_bind_interpolated_param (GlobalPtr /*sg*/, unsigned long long /*name*/,
                             long long /*type*/, int /*userdata_has_derivs*/,
                             GlobalPtr /*userdata_data*/,
                             int /*symbol_has_derivs*/,
                             GlobalPtr /*symbol_data*/,
                             int /*symbol_data_size*/,
                             GlobalPtr userdata_initialized,
                             int /*userdata_index*/)
{
    if (!userdata_initialized)
        return 0;
    GlobalPtr status = userdata_initialized;
    if (*status == 0)
        *status = 1;  // 1 = not found
    return (*status == 2) ? 1 : 0;
}


/// Which 2D kernel a noise name selects: 0 unsigned perlin, 1 signed perlin,
/// 2 cell, 3 simplex, 4 unsigned simplex, 5 gabor, -1 unrecognised (null,
/// hash and the names the CPU maps to a zero, which all read as zero here).
/// The hashes are `strhash` of the names `opnoise.cpp:700-800` compares
/// against (`simplex` == `simplexnoise`, `noise` == `uperlin`, ...).
VK_NOISE_INLINE int
vk_noise_kind (unsigned long long name)
{
    if (name == 16061440566735412957ull || name == 11328006473832741342ull)
        return 0;  // "noise", "uperlin"
    if (name == 5301880019688577562ull || name == 2262213517241868478ull)
        return 1;  // "perlin", "snoise"
    if (name == 1661682171318641161ull)
        return 2;  // "cell"
    if (name == 1253804031078801341ull || name == 4607547723164198731ull)
        return 3;  // "simplex", "simplexnoise"
    if (name == 13455892891024548913ull || name == 16594704243729992762ull)
        return 4;  // "usimplex", "usimplexnoise"
    if (name == 9125682240650748301ull)
        return 5;  // "gabor"
    return -1;
}


/// `noise(name, s, t)` with a name that is a runtime string: one entry point
/// for every type at once (opnoise.cpp's GenericNoise, dual form).  `r` is a
/// Dual2<Vec3> -- value, dx, dy, nine floats -- and `x`/`y` are Dual2<float>.
/// Only gabor carries derivatives through; the rest are the value-only 2D
/// kernels above, with zeroed derivative slots, since those are what the
/// shader asks for when the noise result says nothing about the surface.
void
osl_genericnoise_dvdfdf (unsigned long long name, GlobalPtr r_, GlobalPtr x_,
                         GlobalPtr y_, GlobalPtr /*sg*/, GlobalPtr opt_)
{
    const GlobalFloatCPtr x = (const GlobalFloatCPtr)x_;
    const GlobalFloatCPtr y = (const GlobalFloatCPtr)y_;
    GlobalFloatPtr r        = (GlobalFloatPtr)r_;

    int kind = vk_noise_kind (name);

    if (kind == 5) {
        // gabor3(make_Vec3(s, t), opt): the z coordinate is a constant zero,
        // so its derivatives start at zero too (gabornoise.cpp:307-312).
        VKDual3 P = vk_d3 (vk_dual (x[0], x[1], x[2]),
                           vk_dual (y[0], y[1], y[2]),
                           vk_dual (0.0f, 0.0f, 0.0f));
        const GlobalFloatCPtr opt = (const GlobalFloatCPtr)opt_;
        for (int c = 0; c < 3; ++c) {
            VKDual v = vk_gabor3 (P, opt, c);
            r[c]     = v.val;
            r[3 + c] = v.dx;
            r[6 + c] = v.dy;
        }
        return;
    }

    for (int c = 0; c < 3; ++c) {
        r[c]     = kind < 0 ? 0.0f : vk_noise_v (x[0], y[0], c, kind);
        r[3 + c] = 0.0f;
        r[6 + c] = 0.0f;
    }
}


/// `noise(name, s, t)` returning a *float*: the block above with a Dual2<float>
/// result.  `gabor` here is `gabor(x, y, opt)` -- `gabor_evaluate(gp, P)` with
/// channel 0 (gabornoise.cpp:294-300), i.e. the red channel of `gabor3` -- and
/// every other type is the scalar channel 0 kernel.
void
osl_genericnoise_dfdfdf (unsigned long long name, GlobalPtr r_, GlobalPtr x_,
                         GlobalPtr y_, GlobalPtr /*sg*/, GlobalPtr opt_)
{
    const GlobalFloatCPtr x = (const GlobalFloatCPtr)x_;
    const GlobalFloatCPtr y = (const GlobalFloatCPtr)y_;
    GlobalFloatPtr r        = (GlobalFloatPtr)r_;

    int kind = vk_noise_kind (name);

    if (kind == 5) {
        VKDual3 P = vk_d3 (vk_dual (x[0], x[1], x[2]),
                           vk_dual (y[0], y[1], y[2]),
                           vk_dual (0.0f, 0.0f, 0.0f));
        VKDual v  = vk_gabor3 (P, (const GlobalFloatCPtr)opt_, 0);
        r[0]      = v.val;
        r[1]      = v.dx;
        r[2]      = v.dy;
        return;
    }

    r[0] = kind < 0 ? 0.0f : vk_noise_v (x[0], y[0], 0, kind);
    r[1] = 0.0f;
    r[2] = 0.0f;
}


/// `osl_gabornoise_dfdfdf`: the shader compiler emits the gabor op itself (not
/// the generic one) when the noise name is the literal "gabor", and gabor is
/// the one type that always ships duals -- so the value is the same channel 0
/// `gabor(x, y, opt)` (opnoise.cpp:484-506), with the dual carried through.
void
osl_gabornoise_dfdfdf (unsigned long long /*name*/, GlobalPtr r_, GlobalPtr x_,
                       GlobalPtr y_, GlobalPtr /*sg*/, GlobalPtr opt_)
{
    const GlobalFloatCPtr x = (const GlobalFloatCPtr)x_;
    const GlobalFloatCPtr y = (const GlobalFloatCPtr)y_;
    GlobalFloatPtr r        = (GlobalFloatPtr)r_;

    VKDual3 P = vk_d3 (vk_dual (x[0], x[1], x[2]),
                       vk_dual (y[0], y[1], y[2]),
                       vk_dual (0.0f, 0.0f, 0.0f));
    VKDual v  = vk_gabor3 (P, (const GlobalFloatCPtr)opt_, 0);
    r[0]      = v.val;
    r[1]      = v.dx;
    r[2]      = v.dy;
}

}  // extern "C"


