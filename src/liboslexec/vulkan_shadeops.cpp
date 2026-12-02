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
    GlobalPtr p   = (GlobalPtr)sg + kOffPool + off;
    if (off_out)
        *off_out = off;
    arena_set_cursor(sg, off + size);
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

// The 3D perlin kernel of NoiseImpl, i.e. oslnoise.h:1631-1646.
VK_NOISE_INLINE VKDual
vk_noise_perlin3 (VKDual x, VKDual y, VKDual z)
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

    VKDual v000 = vk_noise_grad (vk_lattice_hash (X, Y, Z), fx, fy, fz);
    VKDual v100 = vk_noise_grad (vk_lattice_hash (X + 1, Y, Z), fx1, fy, fz);
    VKDual v010 = vk_noise_grad (vk_lattice_hash (X, Y + 1, Z), fx, fy1, fz);
    VKDual v110 = vk_noise_grad (vk_lattice_hash (X + 1, Y + 1, Z), fx1, fy1,
                                 fz);
    VKDual v001 = vk_noise_grad (vk_lattice_hash (X, Y, Z + 1), fx, fy, fz1);
    VKDual v101 = vk_noise_grad (vk_lattice_hash (X + 1, Y, Z + 1), fx1, fy,
                                 fz1);
    VKDual v011 = vk_noise_grad (vk_lattice_hash (X, Y + 1, Z + 1), fx, fy1,
                                 fz1);
    VKDual v111 = vk_noise_grad (vk_lattice_hash (X + 1, Y + 1, Z + 1), fx1,
                                 fy1, fz1);

    return vk_dual_mulf (
        vk_noise_trilerp (v000, v100, v010, v110, v001, v101, v011, v111, u,
                          v, w),
        0.9820f);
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

static int
floori(float v)
{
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

    // The texture table and the mip pixels are addressed from the *start of the
    // storage buffer*, not from this invocation's ShadeBlock: in the whole-frame
    // kernel every pixel has its own block far past the texture area, so using
    // `sg` as the base reads unrelated pixels and every lookup comes back black
    // (which then weights the closure to zero, so the material renders as
    // "no closure at all").  The kernel parks the block's own absolute buffer
    // offset in the first 8 bytes of the closure pool for exactly this.
    const GlobalCPtr sg_c   = (const GlobalCPtr)sg;
    const long long sg_abs  = *(GlobalI64CPtr)(sg_c + kOffPool);
    const GlobalCPtr block  = sg_c - sg_abs;
    // Where the texture table starts comes from FrameParams (`tex_table_offset`),
    // not from a constant: the table sits after FrameParams, whose three
    // MaterialX energy tables pushed it from ~2 KB past the old hard-coded
    // 64 KB slot -- and the per-sample upload of the parameters then overwrote
    // the table, so every lookup missed and returned black.
    const VK_GLOBAL FrameParams* fp_tex
        = (const VK_GLOBAL FrameParams*)block;
    const long long tex_tab = fp_tex->tex_table_offset > 0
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
    const int nlv    = tab[slot].nlevels > 0 ? tab[slot].nlevels : 1;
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
        const int lv            = li == 0 ? lv0 : lv1;
        // Levels are stored back to back, each half the size of the one before.
        long long lv_off = tab[slot].offset;
        int lw = w, lh = h;
        for (int k = 0; k < lv; ++k) {
            lv_off += (long long)(lw * lh) * tch * 4;
            lw = lw > 1 ? lw >> 1 : 1;
            lh = lh > 1 ? lh >> 1 : 1;
        }
        GlobalFloatCPtr lvl = (GlobalFloatCPtr)(block + tex_tab
                                                + kMaxTextures * 40 + lv_off);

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
        GlobalFloatCPtr lvl = (GlobalFloatCPtr)(block + tex_tab
                                         + kMaxTextures * 40
                                         + tab[slot].offset);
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

}  // extern "C"


