// Copyright Contributors to the Open Shading Language project.
// SPDX-License-Identifier: BSD-3-Clause
// https://github.com/AcademySoftwareFoundation/OpenShadingLanguage

// Whole-frame render kernel for the Vulkan flavor of the SPIR-V backend.
//
// This is the counterpart of src/testrender/cuda/optix_raytracer.cu.  The CUDA
// flavor compiles testrender's own SimpleRaytracer into the module and reaches
// the shader through an OptiX direct-call table; Vulkan has neither, so this
// file carries the renderer (camera ray generation, pixel sampling, triangle
// intersection, path throughput and accumulation) *and* calls the shader
// through `osl_vk_shade_dispatch()`, which the module builder synthesises as a
// switch over every material once all groups are linked together.
//
// Deliberately self contained, like vulkan_shadeops.cpp: `clang -target
// spirv64` has no C++ standard library, so no <cmath>/<cstring>/OSL header may
// appear here.  The one thing that must stay in sync with the host is the
// layout in vulkan_types.h.

#include "vulkan_types.h"

// Address space 1 (shader storage buffer): what clspv turns into a storage
// buffer descriptor.  A plain `void*` would be Private, i.e. unreachable from
// the kernel argument.
#define VK_GLOBAL __attribute__((opencl_global))

typedef VK_GLOBAL unsigned char* GlobalPtr;
typedef VK_GLOBAL float* GlobalFloat;
typedef VK_GLOBAL int* GlobalInt;
typedef VK_GLOBAL long long* GlobalI64;
typedef VK_GLOBAL osl_vk_abi::Vec3* GlobalVec3;
typedef VK_GLOBAL osl_vk_abi::TriangleIndices* GlobalTri;

// clspv's DefineOpenCLWorkItemBuiltinsPass looks for exactly this mangled
// name, so the declaration has to stay C++-style (no extern "C").
//
// The return type must be the pointer-width size_t (i64 under
// `--arch=spirv64`), *not* `unsigned int`: clspv replaces this call with an
// i64-valued computation and then rewrites the uses in place.  If the module
// declares an i32 return, that rewrite hands i64 values to i32 operands and the
// module fails verification ("Type too small for ZExt"), i.e. clspv aborts.
unsigned long long get_global_id(unsigned int dim);

// Synthesised by the module builder: runs material `shader_id` on `sg`.  The
// third argument is the storage buffer the kernel was handed, because the
// interactive-parameter region a group reads from lives at an offset inside
// it that only the host knows per frame.
extern "C" void osl_vk_shade_dispatch (GlobalPtr sg, int shader_id,
                                       GlobalPtr base);

// One restricted dispatcher per material: each can only reach its own group
// (plus the light group), which is what keeps a per-material shading kernel
// from carrying every shader.  The module builder fills these in.
extern "C" void osl_vk_shade_dispatch_0 (GlobalPtr sg, int shader_id,
                                         GlobalPtr base);
extern "C" void osl_vk_shade_dispatch_1 (GlobalPtr sg, int shader_id,
                                         GlobalPtr base);
extern "C" void osl_vk_shade_dispatch_2 (GlobalPtr sg, int shader_id,
                                         GlobalPtr base);
extern "C" void osl_vk_shade_dispatch_3 (GlobalPtr sg, int shader_id,
                                         GlobalPtr base);
extern "C" void osl_vk_shade_dispatch_4 (GlobalPtr sg, int shader_id,
                                         GlobalPtr base);
extern "C" void osl_vk_shade_dispatch_5 (GlobalPtr sg, int shader_id,
                                         GlobalPtr base);
extern "C" void osl_vk_shade_dispatch_6 (GlobalPtr sg, int shader_id,
                                         GlobalPtr base);
extern "C" void osl_vk_shade_dispatch_7 (GlobalPtr sg, int shader_id,
                                         GlobalPtr base);
extern "C" void osl_vk_shade_dispatch_8 (GlobalPtr sg, int shader_id,
                                         GlobalPtr base);
extern "C" void osl_vk_shade_dispatch_9 (GlobalPtr sg, int shader_id,
                                         GlobalPtr base);
extern "C" void osl_vk_shade_dispatch_10 (GlobalPtr sg, int shader_id,
                                          GlobalPtr base);
extern "C" void osl_vk_shade_dispatch_11 (GlobalPtr sg, int shader_id,
                                          GlobalPtr base);
extern "C" void osl_vk_shade_dispatch_12 (GlobalPtr sg, int shader_id,
                                          GlobalPtr base);
extern "C" void osl_vk_shade_dispatch_13 (GlobalPtr sg, int shader_id,
                                          GlobalPtr base);
extern "C" void osl_vk_shade_dispatch_14 (GlobalPtr sg, int shader_id,
                                          GlobalPtr base);
extern "C" void osl_vk_shade_dispatch_15 (GlobalPtr sg, int shader_id,
                                          GlobalPtr base);

/// Material slots the device runtime can specialize a shading kernel for (0..15,
/// see the instantiations at the end of this file).  Scenes with more shading
/// groups than that need a fix in the host dispatch, not here.  The testsuite's
/// widest scene (render-mx-furnace-*, one group per sphere) needs 12.

/// Route a shader id through the dispatcher that belongs to kernel MAT.  With
/// `if constexpr` each instantiation references exactly one of them, so the
/// other groups become unreachable in that kernel and clspv drops their code.
template <int MAT>
inline void wave_shade_dispatch(GlobalPtr sg, int shader_id, GlobalPtr base)
{
    if constexpr (MAT == 0)
        osl_vk_shade_dispatch_0(sg, shader_id, base);
    else if constexpr (MAT == 1)
        osl_vk_shade_dispatch_1(sg, shader_id, base);
    else if constexpr (MAT == 2)
        osl_vk_shade_dispatch_2(sg, shader_id, base);
    else if constexpr (MAT == 3)
        osl_vk_shade_dispatch_3(sg, shader_id, base);
    else if constexpr (MAT == 4)
        osl_vk_shade_dispatch_4(sg, shader_id, base);
    else if constexpr (MAT == 5)
        osl_vk_shade_dispatch_5(sg, shader_id, base);
    else if constexpr (MAT == 6)
        osl_vk_shade_dispatch_6(sg, shader_id, base);
    else if constexpr (MAT == 7)
        osl_vk_shade_dispatch_7(sg, shader_id, base);
    else if constexpr (MAT == 8)
        osl_vk_shade_dispatch_8(sg, shader_id, base);
    else if constexpr (MAT == 9)
        osl_vk_shade_dispatch_9(sg, shader_id, base);
    else if constexpr (MAT == 10)
        osl_vk_shade_dispatch_10(sg, shader_id, base);
    else if constexpr (MAT == 11)
        osl_vk_shade_dispatch_11(sg, shader_id, base);
    else if constexpr (MAT == 12)
        osl_vk_shade_dispatch_12(sg, shader_id, base);
    else if constexpr (MAT == 13)
        osl_vk_shade_dispatch_13(sg, shader_id, base);
    else if constexpr (MAT == 14)
        osl_vk_shade_dispatch_14(sg, shader_id, base);
    else
        osl_vk_shade_dispatch_15(sg, shader_id, base);
}

using namespace osl_vk_abi;

// ---------------------------------------------------------------------------
// Small vector helpers (Vec3 is the ABI type, so no operator overloading on the
// shared struct -- it has to stay POD for both host and device).
// ---------------------------------------------------------------------------

inline Vec3 mk(float x, float y, float z)
{
    Vec3 v;
    v.x = x;
    v.y = y;
    v.z = z;
    return v;
}

inline Vec3 add(const Vec3& a, const Vec3& b) { return mk(a.x + b.x, a.y + b.y, a.z + b.z); }
inline Vec3 sub(const Vec3& a, const Vec3& b) { return mk(a.x - b.x, a.y - b.y, a.z - b.z); }
inline Vec3 mul(const Vec3& a, float s) { return mk(a.x * s, a.y * s, a.z * s); }
// Divide, do not multiply by the reciprocal: the CPU's `La /= dot(...)`
// (raytracer.h:327) divides, and `a * (1/s)` rounds twice, so the plane
// normals -- and every u/v differential built from them -- would disagree by
// an ulp on a fair fraction of triangles.
inline Vec3 div(const Vec3& a, float s) { return mk(a.x / s, a.y / s, a.z / s); }
inline Vec3 mulv(const Vec3& a, const Vec3& b) { return mk(a.x * b.x, a.y * b.y, a.z * b.z); }
inline float dot(const Vec3& a, const Vec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 cross(const Vec3& a, const Vec3& b)
{
    return mk(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
inline float length(const Vec3& a) { return __builtin_sqrtf(dot(a, a)); }
inline Vec3 normalize(const Vec3& a)
{
    // Divide, do not multiply by the reciprocal: Imath's normalize()
    // (ImathVec.h:2083) divides each component by the length and says
    // explicitly why -- `1/l` can overflow, and even when it does not, the
    // reciprocal rounds first and the product rounds again, so the result
    // differs from the CPU's by an ulp on a large fraction of vectors.  An ulp
    // in the camera-ray direction decides whether a sample that grazes a
    // silhouette hits the surface, and in render-raytypes that flips whole
    // pixels by an order of magnitude (the reference is a 4-sample frame, so a
    // single sample carries a quarter of the pixel).
    float l = length(a);
    return l > 0.0f ? mk(a.x / l, a.y / l, a.z / l) : a;
}
/// Two vectors spanning the plane perpendicular to `d` -- the construction
/// testrender's `ortho()` (src/testrender/raytracer.h:36, Duff et al. "Building
/// an Orthonormal Basis, Revisited") uses.  The branchless OSL flavour that
/// used to be here spans a *rotated* plane: both bases are orthonormal, but the
/// ray differentials built from them pointed up to ~20 degrees away from the
/// CPU's, and every surface derivative read off them (u/v differentials, and
/// with them the gabor noise filter) came out differently.
inline void ortho(const Vec3& d, Vec3& a, Vec3& b)
{
    float len2 = dot(d, d);
    if (len2 > 0.0f) {
        const Vec3 n = d;  // already normalised by the caller
        const float sign
            = n.z < 0.0f ? -1.0f : 1.0f;  // copysignf (1, n.z)
        const float aa = -1.0f / (sign + n.z);
        const float bb = n.x * n.y * aa;
        a = mk(1.0f + sign * n.x * n.x * aa, sign * bb, -sign * n.x);
        b = mk(bb, sign + n.y * n.y * aa, -n.y);
    } else {
        a = mk(0.0f, 1.0f, 0.0f);
        b = mk(0.0f, 0.0f, 1.0f);
    }
}

// ---------------------------------------------------------------------------
// Sampler: the same Owen-scrambled Sobol / hash construction testrender uses on
// the CPU (src/testrender/sampling.h), copied so that a pixel's samples land in
// the same places the CPU path puts them -- otherwise AA jitter alone would make
// the two images differ.
// ---------------------------------------------------------------------------

// sampling.h:256 -- hash-prospector.  Same constants, not merely "a" hash: the
// CPU and CUDA paths both use these, and sample placement has to match them.
inline unsigned int vk_hash(unsigned int s)
{
    s = s ^ (s >> 16);
    s = s * 0x21f0aaadu;
    s = s ^ (s >> 15);
    s = s * 0xd35a2d97u;
    s = s ^ (s >> 15);
    return s;
}

inline unsigned int reversebits(unsigned int x)
{
    x = ((x & 0xaaaaaaaau) >> 1) | ((x & 0x55555555u) << 1);
    x = ((x & 0xccccccccu) >> 2) | ((x & 0x33333333u) << 2);
    x = ((x & 0xf0f0f0f0u) >> 4) | ((x & 0x0f0f0f0fu) << 4);
    x = ((x & 0xff00ff00u) >> 8) | ((x & 0x00ff00ffu) << 8);
    return (x >> 16) | (x << 16);
}

// sampling.h:281 -- hashes the n-th bit of `p` and returns its input reversed,
// which is why the callers below reverse the *result* before taking the top
// 24 bits.
inline unsigned int vk_owen_scramble(unsigned int p, unsigned int s)
{
    p ^= p * 0x3d20adeau;
    p += s;
    p *= (s >> 16) | 1u;
    p ^= p * 0x05526c56u;
    p ^= p * 0x53a22864u;
    return reversebits(p);
}

// sampling.h's zmatrix (the third Sobol dimension), at namespace scope and in
// the `constant` address space.
//
// It used to live inside Sampler::get() as a function-local `static const`.
// clang then emits it as a *local* array with a constant initializer, and clspv
// hoists that into a module-scope variable of Function storage class carrying
// the initializer -- which SPIR-V forbids ("Variables cannot have function
// storage class outside of a function"), so the module fails validation and
// Intel's compiler aborts on it.  At namespace scope in address space 0 the
// same thing happens (this translation unit is not compiled as OpenCL C, so a
// plain global lands in the private space); `address_space(2)` makes it a
// constant global, which clspv emits as an OpVariable of Constant storage
// class -- legal at module scope.
static const unsigned int kSobolZMatrix[24]
    __attribute__((address_space(2)))
    = { 0x000001u, 0x000003u, 0x000006u, 0x000009u, 0x000017u, 0x00003au,
        0x000071u, 0x0000a3u, 0x000116u, 0x000339u, 0x000677u, 0x0009aau,
        0x001601u, 0x003903u, 0x007706u, 0x00aa09u, 0x010117u, 0x03033au,
        0x060671u, 0x0909a3u, 0x171616u, 0x3a3939u, 0x717777u, 0xa3aaaau };

struct Sampler {
    unsigned int seed, index;

    inline void init(int px, int py, int si)
    {
        seed  = (((unsigned int)px & 2047u) << 22) | (((unsigned int)py & 2047u) << 11);
        index = reversebits((unsigned int)si);
    }

    /// Owen-scrambled 24-bit index, biased so the sample stays inside [0,1).
    /// Mirrors sampling.h:222-251 step for step: scramble the index with
    /// owen_scramble (not a bare XOR), run the Sobol matrix product, then
    /// scramble *and reverse* each coordinate before taking the top 24 bits.
    /// The reversal is what puts the value in [0,1); dropping it leaves every
    /// sample coordinate down near 2^-10, i.e. one fixed point per pixel and no
    /// antialiasing at all.
    inline Vec3 get()
    {
        seed += 4;  // advance depth for the next call
        // The Sobol matrix product is the same construction as sampling.h's
        // zmatrix/ymatrix loop; see there for the reference.
        unsigned int si = vk_owen_scramble(index, vk_hash(seed - 4)) & 0xFFFFFFu;
        unsigned int rx = si, ry = 0, rz = 0, ymatrix = 1;
        // Fully unrolled: the table below lives in the constant address space,
        // which Vulkan does not have.  With the index constant the load folds
        // to a literal, the literal folds into the arithmetic, and the table
        // disappears from the module entirely (see the shaping stage in
        // vulkan_legalize.cpp, which does the folding).
#pragma clang loop unroll(full)
        for (int c = 0; c < 24; ++c) {
            unsigned int bit = (si >> c) & 1u;
            ry ^= bit * ymatrix;
            rz ^= bit * kSobolZMatrix[c];
            ymatrix ^= ymatrix << 1;
        }
        // Scramble the results and scale by 2^-24 to guarantee equally spaced
        // values in [0,1).
        return mk((float)(vk_owen_scramble(rx, vk_hash(seed - 3)) >> 8)
                      * 5.96046448e-8f,
                  (float)(vk_owen_scramble(ry, vk_hash(seed - 2)) >> 8)
                      * 5.96046448e-8f,
                  (float)(vk_owen_scramble(rz, vk_hash(seed - 1)) >> 8)
                      * 5.96046448e-8f);
    }
};

// ---------------------------------------------------------------------------
// Camera
// ---------------------------------------------------------------------------

struct Camera {
    Vec3 eye, dir, up, cx, cy;
    float fov;
    int xres, yres;
    float invw, invh;

    inline void setup(VK_GLOBAL const FrameParams* p)
    {
        eye  = mk(p->eye[0], p->eye[1], p->eye[2]);
        dir  = normalize(mk(p->dir[0], p->dir[1], p->dir[2]));
        up   = mk(p->up[0], p->up[1], p->up[2]);
        fov  = p->fov;
        xres = p->width;
        yres = p->height;
        invw = p->invw > 0.0f ? p->invw : 1.0f / (float)xres;
        invh = p->invh > 0.0f ? p->invh : 1.0f / (float)yres;
        // The host fills these in from testrender's finalized Camera, i.e. with
        // OIIO::fast_tan.  Recomputing them here with tanf would aim the rays
        // slightly differently from the CPU (see the FrameParams comment).
        if (p->cx[0] != 0.0f || p->cx[1] != 0.0f || p->cx[2] != 0.0f) {
            cx = mk(p->cx[0], p->cx[1], p->cx[2]);
            cy = mk(p->cy[0], p->cy[1], p->cy[2]);
        } else {
            float k    = __builtin_tanf(fov * 3.14159265358979f / 360.0f);
            Vec3 right = normalize(cross(dir, up));
            cx         = mul(right, (float)xres * k / (float)yres);
            cy         = mul(normalize(cross(cx, dir)), k);
        }
    }
};

struct Ray {
    Vec3 origin, direction;
    float radius, spread;
};

// ---------------------------------------------------------------------------
// Scene: brute force over the triangle list in the buffer.
// ---------------------------------------------------------------------------

struct Hit {
    float t;
    float u, v;  ///< barycentrics of b (index 1) and c (index 2)
    int id;
};

inline float inf() { return 3.402823466e+38f; }

// Loading a struct straight out of the storage buffer (`Vec3 v = ptr[i]`) makes
// clang bind the implicit copy constructor to a generic address-space reference,
// which it then rejects.  Reading the fields one at a time is the whole fix --
// and it keeps every access a plain `gep` off the kernel argument, which is what
// clspv can attribute to the buffer.
typedef VK_GLOBAL const Vec3* GlobalCVec3;
typedef VK_GLOBAL const TriangleIndices* GlobalCTri;
typedef VK_GLOBAL const unsigned char* GlobalCPtr;
typedef VK_GLOBAL const float* GlobalFloatCPtr;

inline Vec3 load_vec(GlobalCVec3 p)
{
    Vec3 v;
    v.x = p->x;
    v.y = p->y;
    v.z = p->z;
    return v;
}

inline void store_vec(VK_GLOBAL Vec3* p, const Vec3& v)
{
    p->x = v.x;
    p->y = v.y;
    p->z = v.z;
}

inline TriangleIndices load_tri(GlobalCTri p)
{
    TriangleIndices t;
    t.a = p->a;
    t.b = p->b;
    t.c = p->c;
    return t;
}

/// Byte-addressed reads for the traversal.
///
/// `p[i]` on a *typed* pointer with a runtime index is lowered by clspv to
/// `OpPtrAccessChain`, and the Intel compiler crashes on that instruction
/// (measured: the whole module fails to build a pipeline as soon as the
/// intersection pass contains five of them, while the old megakernel module --
/// which had none -- built fine).  Doing the arithmetic in bytes keeps every
/// access a plain `OpAccessChain` off the kernel argument, which is the form
/// the rest of this file already uses.
inline TriangleIndices tri_at(GlobalCPtr tris, int id)
{
    GlobalCPtr p = tris + (unsigned long long)id * sizeof(TriangleIndices);
    TriangleIndices t;
    t.a = *(VK_GLOBAL const int*)p;
    t.b = *(VK_GLOBAL const int*)(p + 4);
    t.c = *(VK_GLOBAL const int*)(p + 8);
    return t;
}

inline Vec3 vec_at(GlobalCPtr verts, int id)
{
    GlobalCPtr p = verts + (unsigned long long)id * sizeof(Vec3);
    Vec3 v;
    v.x = *(VK_GLOBAL const float*)p;
    v.y = *(VK_GLOBAL const float*)(p + 4);
    v.z = *(VK_GLOBAL const float*)(p + 8);
    return v;
}

/// Möller-Trumbore, matching the CPU's triangle test closely enough that a
/// shadow ray arrives at the same primitive.
inline bool intersect_tri(const Ray& r, const Vec3& va, const Vec3& vb,
                          const Vec3& vc, float& t, float& u, float& v)
{
    const Vec3 e1 = sub(vb, va), e2 = sub(vc, va);
    const Vec3 pv = cross(r.direction, e2);
    const float det = dot(e1, pv);
    if (__builtin_fabsf(det) < 1e-12f)
        return false;
    const float inv = 1.0f / det;
    const Vec3 tv   = sub(r.origin, va);
    u               = dot(tv, pv) * inv;
    if (u < 0.0f || u > 1.0f)
        return false;
    const Vec3 qv = cross(tv, e1);
    v             = dot(r.direction, qv) * inv;
    if (v < 0.0f || u + v > 1.0f)
        return false;
    t = dot(e2, qv) * inv;
    return t > 1e-6f;
}

struct SceneView {
    GlobalTri tris;
    GlobalVec3 verts;
    GlobalVec3 normals;
    /// Per-primitive per-corner indices into the normal table (12 B stride).
    /// It has to be the triangle type, not `int`: indexing an `int` pointer by
    /// a primitive id walks 4 bytes per corner group instead of 12 and blends
    /// three unrelated normals into the shading normal.
    GlobalCTri tri_n;
    GlobalInt lightprims;
    VK_GLOBAL const float* uvs;  ///< two floats per uv corner (x, y)
    GlobalCTri tri_uv;
    VK_GLOBAL const BvhNodeVK* nodes;   ///< the CPU BVH, uploaded verbatim
    VK_GLOBAL const unsigned* bvh_idx;  ///< triangle ids the leaves point at
    GlobalPtr stack;                    ///< traversal stack, 64 slots per pixel
    int ntris;
    int nlightprims;
    int num_bvh_nodes;
    /// DEBUG: four floats per pixel the traversal publishes for the host when
    /// `OSL_VULKAN_DEBUG_PIXEL` is set.  Null on the shadow slots.
    VK_GLOBAL float* dbg;
    /// DEBUG: how many times the traversal took one of its defensive exits
    /// (a malformed node index, an out-of-range primitive, a full stack).  Each
    /// one turns the ray into a miss, so a nonzero count is a wrong image.
    VK_GLOBAL int* guard;
    /// Nonzero: this ray traverses with its stack in a private array instead of
    /// the per-pixel block of `wf_stack`.  See `PrivStack`.
    int priv_stack;
};

// --- helpers for the sheared watertight traversal (bvh.cpp:220-262) ---------

inline float compv(const Vec3& v, int i)
{
    return i == 0 ? v.x : (i == 1 ? v.y : v.z);
}

inline float bminf(float a, float b) { return b < a ? b : a; }
inline float bmaxf(float a, float b) { return b > a ? b : a; }

inline bool box_intersect_vk(const Vec3& org, const Vec3& rdir, float tmax,
                             VK_GLOBAL const float* bounds, float* dist)
{
    const float tx1 = (bounds[0] - org.x) * rdir.x;
    const float tx2 = (bounds[1] - org.x) * rdir.x;
    const float ty1 = (bounds[2] - org.y) * rdir.y;
    const float ty2 = (bounds[3] - org.y) * rdir.y;
    const float tz1 = (bounds[4] - org.z) * rdir.z;
    const float tz2 = (bounds[5] - org.z) * rdir.z;
    float t0        = bminf(tx1, tx2);
    tmax            = bminf(tmax, bmaxf(tx1, tx2));
    t0              = bmaxf(t0, bminf(ty1, ty2));
    tmax            = bminf(tmax, bmaxf(ty1, ty2));
    t0              = bmaxf(t0, bminf(tz1, tz2));
    tmax            = bminf(tmax, bmaxf(tz1, tz2));
    *dist           = t0;
    t0              = bmaxf(0.0f, t0);
    return t0 <= tmax;
}

inline unsigned signmask_vk(float a)
{
    return __builtin_bit_cast(unsigned, a) & 0x80000000u;
}

inline float xorf_vk(float a, unsigned b)
{
    return __builtin_bit_cast(float, __builtin_bit_cast(unsigned, a) ^ b);
}

// --- the BVH traversal stack ------------------------------------------------
//
// Slot layout is {int node, float dist}, 8 bytes, at most
// `kTraversalStackDepth` deep.  Addressed by byte offset so the codegen stays
// in the same shape as the rest of the file (an `OpAccessChain` off the buffer
// argument) instead of a typed `p[i]`, which clspv turns into
// `OpPtrAccessChain` -- fine on a storage buffer, fatal on a private alloca.

inline int stack_node(GlobalPtr st, int i)
{
    return *(VK_GLOBAL const int*)(st + (unsigned long long)i * 8ULL);
}

inline float stack_dist(GlobalPtr st, int i)
{
    return *(VK_GLOBAL const float*)(st + (unsigned long long)i * 8ULL + 4ULL);
}

inline void stack_node_set(GlobalPtr st, int i, int node)
{
    *(VK_GLOBAL int*)(st + (unsigned long long)i * 8ULL) = node;
}

inline void stack_dist_set(GlobalPtr st, int i, float dist)
{
    *(VK_GLOBAL float*)(st + (unsigned long long)i * 8ULL + 4ULL) = dist;
}


/// The same stack, in the invocation's own storage instead of the buffer.
///
/// `wf_stack` costs three cache lines per access: the block is 512 B per (pixel,
/// slot), so the eight lanes of one wave touch eight unrelated lines for what is
/// a 4-byte read.  A private array is one contiguous run per lane, and the index
/// is an ordinary `OpAccessChain` on Function storage -- no pointer arithmetic
/// into another address space, which is the construct the driver rejects (see
/// `stack_node` above).  Two arrays rather than an array of `{int, float}`, so
/// each stays naturally aligned and a debugger can read either on its own.
struct PrivStack {
    int node[kTraversalStackDepth];
    float dist[kTraversalStackDepth];
};

inline int stack_node(const PrivStack& st, int i) { return st.node[i]; }
inline float stack_dist(const PrivStack& st, int i) { return st.dist[i]; }
inline void stack_node_set(PrivStack& st, int i, int node) { st.node[i] = node; }
inline void stack_dist_set(PrivStack& st, int i, float dist)
{
    st.dist[i] = dist;
}

// Two-speed intersect: `skip_b` is the light primitive a shadow ray is aimed
// at, so the shadow test has to ignore it as well as the surface it left (this
// is what Scene::intersect(r, tmax, skipID1, skipID2) does on the CPU).
//
// The traversal is a direct port of bvh.cpp:264-350: same stack discipline
// (nearer child pushed last so it pops first), same sheared coordinate frame
// (kz/kx/ky + shearDir), same watertight U/V/W test and the same
// xorf(T,mask) sign trick, and the same skipID1/skipID2 semantics -- so a ray
// reports the very triangle the CPU would report.
template <class StackT>
inline Hit intersect_scene_impl(const SceneView& s, const Ray& r, float tmax,
                                int skip_id, int skip_id_b, StackT& stack)
{
    Hit h;
    h.t  = inf();
    h.u  = 0.0f;
    h.v  = 0.0f;
    h.id = -1;

    if (s.num_bvh_nodes <= 0) {
        // No BVH uploaded: linear sweep (the pre-BVH behaviour).
        int iters = 0;
        for (int i = 0; i < s.ntris; ++i) {
            ++iters;
            if (i == skip_id || i == skip_id_b)
                continue;
            TriangleIndices ti = tri_at((GlobalCPtr)s.tris, i);
            float t, u, v;
            if (!intersect_tri(r, vec_at((GlobalCPtr)s.verts, ti.a),
                               vec_at((GlobalCPtr)s.verts, ti.b),
                               vec_at((GlobalCPtr)s.verts, ti.c), t, u, v))
                continue;
            if (t < tmax && t < h.t) {
                h.t  = t;
                h.u  = u;
                h.v  = v;
                h.id = i;
            }
        }
        if (s.dbg) {
            s.dbg[0] = r.direction.x;
            s.dbg[1] = r.origin.x;
            s.dbg[2] = (float)h.id;
            s.dbg[3] = (float)iters;
        }
        (void)s.normals;
        (void)s.tri_n;
        return h;
    }

    // The traversal stack arrives by reference: the caller decides whether it
    // is the per-pixel block of the storage buffer or a private array.

    const Vec3 org = r.origin;
    const Vec3 dir = r.direction;
    const Vec3 rdir = mk(1.0f / dir.x, 1.0f / dir.y, 1.0f / dir.z);
    int kz = 0;
    if (__builtin_fabsf(dir.y) > __builtin_fabsf(compv(dir, kz)))
        kz = 1;
    if (__builtin_fabsf(dir.z) > __builtin_fabsf(compv(dir, kz)))
        kz = 2;
    const int kx = kz == 2 ? 0 : kz + 1;
    const int ky = kx == 2 ? 0 : kx + 1;
    const Vec3 shearDir
        = mk(compv(dir, kx) / compv(dir, kz), compv(dir, ky) / compv(dir, kz),
             compv(rdir, kz));

    float best             = tmax;
    int stackPtr           = 1;
    stack_node_set(stack, 0, 0);
    stack_dist_set(stack, 0, best);
    while (stackPtr != 0) {
        --stackPtr;
        if (best < stack_dist(stack, stackPtr))
            continue;
        const int ni            = stack_node(stack, stackPtr);
        // The stack slot holds kTraversalStackDepth entries and the tree is
        // known to the host, so an index outside it can only come from a state
        // that the traversal itself would then walk off the end of the arena
        // with.  Ending the ray here keeps a driver page fault out of the
        // picture; it costs the hit only if the BVH were malformed.
        if (ni < 0 || ni >= (int)s.num_bvh_nodes) {
            if (s.guard)
                ++s.guard[0];
            continue;
        }
        VK_GLOBAL const BvhNodeVK* node
            = (VK_GLOBAL const BvhNodeVK*)((GlobalCPtr)s.nodes
                                           + (unsigned long long)ni
                                                 * sizeof(BvhNodeVK));
        const unsigned nprims   = node->nprims;
        if (nprims) {
            const unsigned base = node->child;
            if (base >= (unsigned)s.ntris) {
                if (s.guard)
                    ++s.guard[0];
                continue;
            }
            for (unsigned i = 0; i < nprims; ++i) {
                const int id = (int)*(VK_GLOBAL const unsigned*)((GlobalCPtr)s.bvh_idx
                                    + (unsigned long long)(base + i) * 4ULL);
                if (id < 0 || id >= s.ntris) {
                    if (s.guard)
                        ++s.guard[0];
                    continue;
                }
                if (id == skip_id || id == skip_id_b)
                    continue;  // the surface we just left, or the lit triangle
                TriangleIndices ti = tri_at((GlobalCPtr)s.tris, id);
                const Vec3 A = sub(vec_at((GlobalCPtr)s.verts, ti.a), org);
                const Vec3 B = sub(vec_at((GlobalCPtr)s.verts, ti.b), org);
                const Vec3 C = sub(vec_at((GlobalCPtr)s.verts, ti.c), org);
                const float Ax = compv(A, kx) - shearDir.x * compv(A, kz);
                const float Ay = compv(A, ky) - shearDir.y * compv(A, kz);
                const float Bx = compv(B, kx) - shearDir.x * compv(B, kz);
                const float By = compv(B, ky) - shearDir.y * compv(B, kz);
                const float Cx = compv(C, kx) - shearDir.x * compv(C, kz);
                const float Cy = compv(C, ky) - shearDir.y * compv(C, kz);
                const float U  = Cx * By - Cy * Bx;
                const float V  = Ax * Cy - Ay * Cx;
                const float W  = Bx * Ay - By * Ax;
                if ((U < 0.0f || V < 0.0f || W < 0.0f)
                    && (U > 0.0f || V > 0.0f || W > 0.0f))
                    continue;
                const float det = U + V + W;
                if (det == 0.0f)
                    continue;
                const float T = shearDir.z
                               * (U * compv(A, kz) + V * compv(B, kz)
                                  + W * compv(C, kz));
                const unsigned mask = signmask_vk(det);
                if (xorf_vk(T, mask) < 0.0f)
                    continue;
                if (xorf_vk(T, mask) > best * xorf_vk(det, mask))
                    continue;
                const float rcpDet = 1.0f / det;
                best               = T * rcpDet;
                h.t                = best;
                h.u                = V * rcpDet;
                h.v                = W * rcpDet;
                h.id               = id;
            }
        } else {
            int c1 = (int)node->child;
            int c2 = c1 + 1;
            if (c1 < 0 || c2 >= (int)s.num_bvh_nodes) {
                if (s.guard)
                    ++s.guard[0];
                continue;
            }
            float d1 = 0.0f, d2 = 0.0f;
            bool hit1 = box_intersect_vk(org, rdir, best, s.nodes[c1].bounds,
                                         &d1);
            bool hit2 = box_intersect_vk(org, rdir, best, s.nodes[c2].bounds,
                                         &d2);
            if (d1 > d2) {
                const bool th = hit1;
                hit1          = hit2;
                hit2          = th;
                const float td = d1;
                d1             = d2;
                d2             = td;
                const int tc   = c1;
                c1             = c2;
                c2             = tc;
            }
            // Both children may need a slot, and the slot is only
            // kTraversalStackDepth entries deep: writing past it would spill
            // into the next path's state and, at the end of the buffer, off the
            // arena entirely.  Stop the ray instead.
            if (stackPtr + 2 > kTraversalStackDepth) {
                if (s.guard)
                    ++s.guard[0];
                break;
            }
            stack_node_set(stack, stackPtr, c2);
            stack_dist_set(stack, stackPtr, d2);
            if (hit2)
                ++stackPtr;
            stack_node_set(stack, stackPtr, c1);
            stack_dist_set(stack, stackPtr, d1);
            if (hit1)
                ++stackPtr;
        }
    }
    if (h.id < 0)
        h.t = inf();
    (void)s.normals;
    (void)s.tri_n;
    return h;
}


/// Both stack flavours from one body.  The branch is on a uniform value, so the
/// two sides cost a compare and the driver can still specialise each call site;
/// `OSL_VK_PRIV_STACK` picks one at run time, which is what makes the two
/// measurable from a single binary.
inline Hit intersect_scene(const SceneView& s, const Ray& r, float tmax,
                           int skip_id, int skip_id_b = -1)
{
    if (s.priv_stack) {
        PrivStack st;
        return intersect_scene_impl(s, r, tmax, skip_id, skip_id_b, st);
    }
    GlobalPtr gst = s.stack;
    return intersect_scene_impl(s, r, tmax, skip_id, skip_id_b, gst);
}


/// MIS::power_heuristic<MIS::EVAL_WEIGHT>, copied from sampling.h: one side of
/// the product is an evaluation (the BSDF), the other a sampled weight (the
/// light direction).
inline float power_heuristic_eval_weight(float sampled_pdf, float other_pdf)
{
    float r, mis;
    if (sampled_pdf > other_pdf) {
        r   = other_pdf / sampled_pdf;
        mis = 1.0f / (1.0f + r * r);
    } else if (sampled_pdf < other_pdf) {
        r   = sampled_pdf / other_pdf;
        mis = 1.0f - 1.0f / (1.0f + r * r);
    } else {
        r   = 1.0f;
        mis = 0.5f;
    }
    return mis * ((other_pdf > sampled_pdf) ? (1.0f / r) : r);
}

/// MIS::power_heuristic<MIS::WEIGHT_EVAL>: the same balance weight without the
/// eval/weight ratio correction (sampling.h:155-158).  The self-emission of a
/// light primitive uses this one (simpleraytracer.cpp:1083), and it matters:
/// a camera ray carries bsdf_pdf = inf, and the EVAL_WEIGHT form would return
/// inf*0 = 0 and erase every visible light.
inline float power_heuristic_weight_eval(float sampled_pdf, float other_pdf)
{
    if (sampled_pdf > other_pdf)
        return 1.0f / (1.0f + (other_pdf / sampled_pdf) * (other_pdf / sampled_pdf));
    if (sampled_pdf < other_pdf)
        return 1.0f - 1.0f / (1.0f + (sampled_pdf / other_pdf) * (sampled_pdf / other_pdf));
    return 0.5f;
}

/// OIIO::fast_rint (fmath.h:1670): round to nearest, ties to even -- it is
/// std::rint on the build testrender uses.  A `x + 0.5` emulation would round
/// ties the other way, and `fast_sincos` does hit ties: phi == pi/2 gives
/// exactly x == 0.5, where 1 instead of 0 flips the quadrant and the sample.
inline float vk_fast_rint(float x) { return __builtin_rintf(x); }

inline float vk_madd(float a, float b, float c) { return __builtin_fmaf(a, b, c); }

inline float vk_clampf(float v, float lo, float hi)
{
    return v < lo ? lo : (v > hi ? hi : v);
}

/// OIIO::fast_sincos (fmath.h:1747), copied verbatim -- including the four-term
/// argument reduction and the two minimax polynomials, because the CPU's cosine
/// sampler feeds its result straight into the sampled direction.  Two separate
/// sin()/cos() calls would not match this, and they would also get fused into
/// `llvm.sincos.f32`, which clspv cannot lower.
inline __attribute__((always_inline)) void
fast_sincos_vk(float x, float& sine, float& cosine)
{
    int q      = (int)vk_fast_rint(x * 0.318309886f);  // 1/pi
    float qf   = (float)q;
    x          = vk_madd(qf, -0.78515625f * 4, x);
    x          = vk_madd(qf, -0.00024187564849853515625f * 4, x);
    x          = vk_madd(qf, -3.7747668102383613586e-08f * 4, x);
    x          = vk_madd(qf, -1.2816720341285448015e-12f * 4, x);
    x          = 1.57079632679f - (1.57079632679f - x);  // crush denormals
    float s    = x * x;
    if ((q & 1) != 0)
        x = -x;
    float su = 2.6083159809786593541503e-06f;
    su       = vk_madd(su, s, -0.0001981069071916863322258f);
    su       = vk_madd(su, s, +0.00833307858556509017944336f);
    su       = vk_madd(su, s, -0.166666597127914428710938f);
    su       = vk_madd(s, su * x, x);
    float cu = -2.71811842367242206819355e-07f;
    cu       = vk_madd(cu, s, +2.47990446951007470488548e-05f);
    cu       = vk_madd(cu, s, -0.00138888787478208541870117f);
    cu       = vk_madd(cu, s, +0.0416666641831398010253906f);
    cu       = vk_madd(cu, s, -0.5f);
    cu       = vk_madd(cu, s, +1.0f);
    if ((q & 1) != 0)
        cu = -cu;
    sine   = vk_clampf(su, -1.0f, 1.0f);
    cosine = vk_clampf(cu, -1.0f, 1.0f);
}

/// Sampling::to_unit_disk (sampling.h:70-90): the concentric disk map.  Note the
/// argument order of fast_sincos -- it writes the *sine* into its first output,
/// so `x` below ends up holding sin(phi) and `y` cos(phi), exactly as the CPU's
/// version does.
/// The `always_inline` is load bearing, not an optimization hint.  Both of this
/// function's out-parameters are references, so a caller that does not inline it
/// keeps its own `float pc` in private memory and this function stores into it
/// from the outside.  Private storage that one function writes and another reads
/// back is not reliable through the SPIR-V backend: the read can come back with
/// an unrelated value, and it does so only on some runs, because what it reads
/// is whatever the driver last left in that lane's private memory.  That is how
/// a cosine sample with identical inputs produced a pdf of 1e-43 on one run and
/// the correct 0.2325 on the next.  Inlined, the same values stay in registers.
inline __attribute__((always_inline)) void
to_unit_disk_vk(float& x, float& y)
{
    const float PI_OVER_4 = 0.785398163f;
    const float PI_OVER_2 = 1.570796327f;
    float phi, r;
    float a = 2.0f * x - 1.0f;
    float b = 2.0f * y - 1.0f;
    if (a * a > b * b) {  // use squares instead of absolute values
        r   = a;
        phi = PI_OVER_4 * (b / a);
    } else if (b != 0.0f) {
        r   = b;
        phi = PI_OVER_2 - PI_OVER_4 * (a / b);
    } else {
        r   = 0.0f;
        phi = 0.0f;
    }
    float sn, cs;
    fast_sincos_vk(phi, sn, cs);
    x = sn * r;
    y = cs * r;
}

/// TangentFrame::from_normal (sampling.h:17-26), the Pixar orthonormal basis.
/// The basis matters as much as the disk mapping: the same (x,y) put through a
/// different basis is a different direction.
inline __attribute__((always_inline)) void
pixar_frame(const Vec3& n, Vec3& u, Vec3& v)
{
    // The CPU uses copysignf(1.0f, n.z), i.e. it reads the *sign bit* of n.z.
    // A face normal whose z is a negative zero (the right wall of the cornell
    // scene gives exactly that) therefore selects sign == -1 and a basis that
    // is mirrored in u and v relative to `n.z >= 0 ? 1 : -1` (where -0.0
    // compares equal to 0.0 and would pick +1).  Same numbers, different
    // basis -- every cosine sample lands mirror-imaged, which is invisible on
    // the first hit's colour but shows up as a completely different second
    // bounce.  copysignf keeps the two implementations bit-identical.
    const float sign = __builtin_copysignf(1.0f, n.z);
    const float a    = -1.0f / (sign + n.z);
    const float b    = n.x * n.y * a;
    u = mk(1.0f + sign * n.x * n.x * a, sign * b, -sign * n.x);
    v = mk(b, sign + n.y * n.y * a, -n.y);
}

/// BSDL's `Frame(Z, X)` (tools.h:483-495).  Every BSDL lobe is built on
/// `Lobe(child, Z, globals.wo, ...)` (bsdf_impl.h), which spins the x axis onto
/// the *view* direction -- `pixar_frame` is only the degenerate fallback used
/// when wo is parallel to Z.  Spinning the frame changes `sin(theta_h)` for a
/// microfacet lobe, so a lobe whose basis is arbitrary (as `pixar_frame` is)
/// gets the right distribution but the wrong per-sample weights.
inline void lobe_frame_vk(const Vec3& Z, const Vec3& Xraw, Vec3& X, Vec3& Y)
{
    const Vec3 xn = normalize(Xraw);
    const float zx = dot(Z, xn);
    if (!(zx < 0.999f) || !(zx > -0.999f)) {
        pixar_frame(Z, X, Y);
        return;
    }
    Y = normalize(cross(Z, xn));
    X = cross(Y, Z);
}

/// Sampling::sample_cosine_hemisphere (sampling.h:92-100), device side.
///
/// `sg` is not read here: it is the signature's first pointer so that the
/// legalize pass hands this function's rewritten `alloca`s a ShadeBlock to
/// allocate from.  The pass picks the first pointer argument, and without an
/// `sg` it picked the `sret` slot, whose bump cursor (at `sret + 216`) is
/// unrelated memory -- the allocation then landed wherever that word pointed.
inline __attribute__((always_inline)) Vec3
sample_cosine_hemisphere(VK_GLOBAL ShaderGlobals* sg, const Vec3& n, float rndx,
                         float rndy, float& pdf)
{
    (void)sg;
    to_unit_disk_vk(rndx, rndy);
    float cos_theta = __builtin_sqrtf(1.0f - rndx * rndx - rndy * rndy);
    if (cos_theta < 0.0f)
        cos_theta = 0.0f;
    Vec3 u, v;
    pixar_frame(n, u, v);
    pdf = cos_theta * 0.31830988618f;
    return add(add(mul(u, rndx), mul(v, rndy)), mul(n, cos_theta));
}

/// TangentFrame::from_normal_and_tangent (sampling.h:30-42). Falls back to the
/// Pixar basis when T is zero or colinear with N, exactly like the CPU.
inline void frame_from_nt(const Vec3& n, const Vec3& t, Vec3& u, Vec3& v,
                          Vec3& w)
{
    Vec3 x      = sub(t, mul(n, dot(n, t)));
    float xlen2 = dot(x, x);
    if (xlen2 > 0.0f) {
        x = mul(x, 1.0f / __builtin_sqrtf(xlen2));
        u = x;
        v = cross(n, x);
        w = n;
    } else {
        pixar_frame(n, u, v);
        w = n;
    }
}

// Fresnel helpers live further down next to the delta closures, but the
// microfacet lobes need them too.
inline float fresnel_dielectric_vk(float cosi, float eta);
inline float fresnel_refraction_vk(const Vec3& I, const Vec3& N, float eta,
                                   Vec3& T);

/// The Ward anisotropic specular BRDF, device side.  Two functions that mirror
/// shading.cpp:412-494 field by field: WardParams is { Vec3 N; Vec3 T;
/// float ax; float ay; }, and both eval and sample hand back the same
/// (weight, pdf) pair the CPU produces.
struct WardVK {
    Vec3 N, T;
    float ax, ay;
};

inline void ward_eval_vk(const WardVK& p, const Vec3& wo, const Vec3& wi,
                         Vec3& weight, float& pdf)
{
    weight = mk(0.0f, 0.0f, 0.0f);
    pdf    = 0.0f;
    float cosNO = dot(p.N, wo);
    float cosNI = dot(p.N, wi);
    if (cosNI > 0.0f && cosNO > 0.0f) {
        Vec3 H = normalize(add(wi, wo));
        Vec3 u, v, w;
        frame_from_nt(p.N, p.T, u, v, w);
        float dotx = dot(u, H) / p.ax;
        float doty = dot(v, H) / p.ay;
        float dotn = dot(w, H);
        float oh   = dot(H, wi);
        float e = __builtin_expf(-(dotx * dotx + doty * doty) / (dotn * dotn));
        float c = 12.566370614f * p.ax * p.ay;  // 4*pi*ax*ay
        float k = oh * dotn * dotn * dotn;
        pdf     = e / (c * k);
        float s = __builtin_sqrtf(cosNI / cosNO);
        float val = k * s;
        weight  = mk(val, val, val);
    }
}

inline void ward_sample_vk(const WardVK& p, const Vec3& wo, float rx, float ry,
                           Vec3& wi, Vec3& weight, float& pdf)
{
    wi     = mk(0.0f, 0.0f, 0.0f);
    weight = mk(0.0f, 0.0f, 0.0f);
    pdf    = 0.0f;
    float cosNO = dot(p.N, wo);
    if (cosNO > 0.0f) {
        Vec3 u, v, w;
        frame_from_nt(p.N, p.T, u, v, w);
        float phi = 6.2831855f * rx;  // 2*pi
        float sp, cp;
        fast_sincos_vk(phi, sp, cp);
        float cosPhi = p.ax * cp;
        float sinPhi = p.ay * sp;
        float kk     = 1.0f / __builtin_sqrtf(cosPhi * cosPhi + sinPhi * sinPhi);
        cosPhi *= kk;
        sinPhi *= kk;
        float thetaDenom = (cosPhi * cosPhi) / (p.ax * p.ax)
                           + (sinPhi * sinPhi) / (p.ay * p.ay);
        float tanTheta2 = -__builtin_logf(1.0f - ry) / thetaDenom;
        float cosTheta  = 1.0f / __builtin_sqrtf(1.0f + tanTheta2);
        float sinTheta  = cosTheta * __builtin_sqrtf(tanTheta2);
        float hx = sinTheta * cosPhi, hy = sinTheta * sinPhi, hz = cosTheta;
        float dotx = hx / p.ax;
        float doty = hy / p.ay;
        float dotn = hz;
        Vec3 h = add(add(mul(u, hx), mul(v, hy)), mul(w, hz));
        float oh = dot(h, wo);
        wi       = sub(mul(h, 2.0f * oh), wo);
        float cosNI = dot(p.N, wi);
        if (cosNI > 0.0f) {
            float e = __builtin_expf(-(dotx * dotx + doty * doty) / (dotn * dotn));
            float c = 12.566370614f * p.ax * p.ay;
            float k = oh * dotn * dotn * dotn;
            pdf     = e / (c * k);
            float s = __builtin_sqrtf(cosNI / cosNO);
            float val = k * s;
            weight  = mk(val, val, val);
        }
    }
}

// ---------------------------------------------------------------------------
// Microfacet (Beckmann), device side
// ---------------------------------------------------------------------------
//
// shading.cpp:469-796 ported statement for statement: the visible-normal
// sampling of d'Eon & Heitz, the Beckmann slope distribution, the anisotropic
// masking-shadowing terms, and the two lobes `refract` selects between.  The
// only substitution is erf/erfinv, which have no SPIR-V builtin: OIIO's
// fmath.h fast_erf / fast_ierf polynomials are copied below, with the exact
// logf where fmath.h uses fast_log.  Those agree to ~1e-7, i.e. below the
// precision the float arithmetic around them keeps.

// The CPU's microfacet sampling is not libm: shading.cpp:533-561 calls
// OIIO::fast_erf / fast_ierf / fast_exp, whose fast_log2 / fast_exp2 are
// polynomial approximations (fmath.h:1830 and :1680, "2.7 ulp average, 232 ulp
// max").  An exact __builtin_logf here differs from the CPU's fast_log by up
// to ~1e-5 relative, which is enough to send the reflected ray of a near
// specular lobe through a different environment texel -- the pixels where the
// two renderers disagree are exactly those.  These three helpers are the same
// polynomials as fmath.h, so the sampled micronormal matches the CPU bit for
// bit; `#pragma clang fp contract(off)` keeps clang from fusing the madd pair
// into an fma, which the CPU build's mul+add does not do.
inline unsigned int mf_bitcast_u32(float f)
{
    return __builtin_bit_cast(unsigned int, f);
}

inline float mf_bitcast_f32(unsigned int u)
{
    return __builtin_bit_cast(float, u);
}

inline float mf_fast_log2(float xval)
{
#pragma clang fp contract(off)
    // clamp to avoid special cases, like fmath.h:1830
    const float FLT_MIN_ = 1.17549435e-38f;
    const float FLT_MAX_ = 3.40282347e+38f;
    float x              = xval < FLT_MAX_ ? xval : FLT_MAX_;
    x                    = x > FLT_MIN_ ? x : FLT_MIN_;
    const unsigned int bits = mf_bitcast_u32(x);
    const int exponent      = (int)(bits >> 23) - 127;
    const float f
        = mf_bitcast_f32((bits & 0x007FFFFFu) | 0x3f800000u) - 1.0f;
    const float f2 = f * f;
    const float f4 = f2 * f2;
    float hi       = f * -0.00931049621349f + 0.05206469089414f;
    float lo       = f * 0.47868480909345f + -0.72116591947498f;
    hi             = f * hi + -0.13753123777116f;
    hi             = f * hi + 0.24187369696082f;
    hi             = f * hi + -0.34730547155299f;
    lo             = f * lo + 1.442689881667200f;
    return ((f4 * hi) + (f * lo)) + (float)exponent;
}

inline float mf_fast_log(float x)
{
#pragma clang fp contract(off)
    return mf_fast_log2(x) * 0.6931471805599453f;  // M_LN2
}

/// fmath.h:1680 -- fast_exp2(float): range reduction, a 5th degree polynomial,
/// then the exponent is added back through the bit pattern.
inline float mf_fast_exp2(float xval)
{
#pragma clang fp contract(off)
    float x = xval < 126.0f ? xval : 126.0f;
    x       = x > -126.0f ? x : -126.0f;
    const int m = (int)x;
    x -= (float)m;
    x = 1.0f - (1.0f - x);  // crush denormals
    float r = 1.33336498402e-3f;
    r       = x * r + 9.810352697968e-3f;
    r       = x * r + 5.551834031939e-2f;
    r       = x * r + 0.2401793301105f;
    r       = x * r + 0.693144857883f;
    r       = x * r + 1.0f;
    return mf_bitcast_f32(mf_bitcast_u32(r) + ((unsigned int)m << 23));
}

inline float mf_fast_exp(float x)
{
#pragma clang fp contract(off)
    return mf_fast_exp2(x * 1.4426950408889634f);  // 1 / M_LN2
}

inline float mf_fast_erf(float x)
{
    // OIIO/fmath.h:2153 -- Abramowitz & Stegun 7.1.28.
    const float a1 = 0.0705230784f;
    const float a2 = 0.0422820123f;
    const float a3 = 0.0092705272f;
    const float a4 = 0.0001520143f;
    const float a5 = 0.0002765672f;
    const float a6 = 0.0000430638f;
    const float a  = __builtin_fabsf(x);
    const float b  = 1.0f - (1.0f - a);  // crush denormals
    const float r  = ((((((a6 * b + a5) * b + a4) * b + a3) * b + a2) * b + a1)
                      * b)
                     + 1.0f;
    const float s  = r * r;
    const float t  = s * s;
    const float u  = t * t;
    const float v  = u * u;
    return __builtin_copysignf(1.0f - 1.0f / v, x);
}

inline float mf_fast_ierf(float x)
{
    // OIIO/fmath.h:2189 -- Mike Giles' erfinv approximation.
    float a = __builtin_fabsf(x);
    if (a > 0.99999994f)
        a = 0.99999994f;
    float w = -mf_fast_log((1.0f - a) * (1.0f + a)), p;
    if (w < 5.0f) {
        w = w - 2.5f;
        p = 2.81022636e-08f;
        p = p * w + 3.43273939e-07f;
        p = p * w + -3.5233877e-06f;
        p = p * w + -4.39150654e-06f;
        p = p * w + 0.00021858087f;
        p = p * w + -0.00125372503f;
        p = p * w + -0.00417768164f;
        p = p * w + 0.246640727f;
        p = p * w + 1.50140941f;
    } else {
        w = __builtin_sqrtf(w) - 3.0f;
        p = -0.000200214257f;
        p = p * w + 0.000100950558f;
        p = p * w + 0.00134934322f;
        p = p * w + -0.00367342844f;
        p = p * w + 0.00573950773f;
        p = p * w + -0.0076224613f;
        p = p * w + 0.00943887047f;
        p = p * w + 1.00167406f;
        p = p * w + 2.83297682f;
    }
    return p * x;
}

/// shading.cpp:507-565 -- the Beckmann distribution's three entry points.
inline float beckmann_F(float tan_m2)
{
    return 0.31830988618f * mf_fast_exp(-tan_m2);
}

inline float beckmann_Lambda(float a2)
{
    const float a = __builtin_sqrtf(a2);
    return a < 1.6f ? (1.0f - 1.259f * a + 0.396f * a2)
                          / (3.535f * a + 2.181f * a2)
                    : 0.0f;
}

/// Wenzel Jakob's improved visible-normal Beckmann slope sample; the single
/// Newton step is what the CPU does too (shading.cpp:538-558).
inline void beckmann_sample_slope(float cos_theta, float randu, float randv,
                                  float& sx, float& sy)
{
#pragma clang fp contract(off)
    const float SQRT_PI_INV = 0.5641895835f;  // 1/sqrt(pi)
    float ct                = cos_theta < 1e-6f ? 1e-6f : cos_theta;
    float tanThetaI         = __builtin_sqrtf(1.0f - ct * ct) / ct;
    float cotThetaI         = 1.0f / tanThetaI;

    float c       = mf_fast_erf(cotThetaI);
    float K       = tanThetaI * SQRT_PI_INV;
    float yApprox = randu * (1.0f + c + K * (1.0f - c * c));
    float yExact  = randu * (1.0f + c + K * mf_fast_exp(-cotThetaI * cotThetaI));
    float b = K > 0 ? (0.5f - __builtin_sqrtf(K * (K - yApprox + 1.0f) + 0.25f))
                              / K
                    : yApprox - 1.0f;

    float invErf = mf_fast_ierf(b);
    float value  = 1.0f + b + K * mf_fast_exp(-invErf * invErf) - yExact;

    if (__builtin_fabsf(value) > 1e-6f) {
        b -= value / (1.0f - invErf * tanThetaI);  // newton step 1
        invErf = mf_fast_ierf(b);
        value  = 1.0f + b + K * mf_fast_exp(-invErf * invErf) - yExact;
        b -= value / (1.0f - invErf * tanThetaI);  // newton step 2
        sx = mf_fast_ierf(b);
    } else {
        sx = invErf;
    }
    sy = mf_fast_ierf(2.0f * randv - 1.0f);
}

/// fmath.h:1610 -- fast_sincos(float).  The CPU's Background::map goes through
/// it, and with it the *direction* of every importance-sampled background ray.
/// A near-specular lobe's NEE weight is extremely sensitive to that direction
/// (even a ~1e-6 rad shift moves it across the Beckmann peak), so an exact
/// sinf/cosf here leaves a visible difference on glossy highlights.  Same
/// polynomials and the same SLEEF argument reduction as fmath.h.
inline void mf_fast_sincos(float x, float& sine, float& cosine)
{
#pragma clang fp contract(off)
    // fast_rint: SSE4.1 rint, i.e. round to nearest even
    const int q = (int)__builtin_rintf(x * 0.31830988618379067154f);  // M_1_PI
    const float qf = (float)q;
    x              = qf * (-0.78515625f * 4.0f) + x;
    x              = qf * (-0.00024187564849853515625f * 4.0f) + x;
    x              = qf * (-3.7747668102383613586e-08f * 4.0f) + x;
    x              = qf * (-1.2816720341285448015e-12f * 4.0f) + x;
    const float MP = 1.57079632679489661923f;  // M_PI_2
    x              = MP - (MP - x);            // crush denormals
    const float s  = x * x;
    if ((q & 1) != 0)
        x = -x;
    float su = 2.6083159809786593541503e-06f;
    su       = su * s + -0.0001981069071916863322258f;
    su       = su * s + 0.00833307858556509017944336f;
    su       = su * s + -0.166666597127914428710938f;
    su       = s * (su * x) + x;
    float cu = -2.71811842367242206819355e-07f;
    cu       = cu * s + 2.47990446951007470488548e-05f;
    cu       = cu * s + -0.00138888787478208541870117f;
    cu       = cu * s + 0.0416666641831398010253906f;
    cu       = cu * s + -0.5f;
    cu       = cu * s + 1.0f;
    if ((q & 1) != 0)
        cu = -cu;
    sine   = su < -1.0f ? -1.0f : (su > 1.0f ? 1.0f : su);
    cosine = cu < -1.0f ? -1.0f : (cu > 1.0f ? 1.0f : cu);
}

/// fmath.h:1676/1714 -- fast_sinpi / fast_cospi.  These are *deliberately*
/// crude: sin(x*pi) through a 4-term lerp whose absolute error reaches
/// 9.2e-4, and cos(x*pi) is fast_sinpi(x+0.5).  But the CPU's
/// `BSDLConfig::Fast::sinpif`/`cospif` (testrender/bsdl_config.h:42-49) are
/// exactly these, and `spi::VolumeLobe::sample_phase`
/// (BSDL/SPI/bsdf_volume_impl.h:87-90) builds the Henyey-Greenstein draw out
/// of them.  The device used to call the accurate sinf/cosf here, so its
/// scattered directions differed from the CPU's by up to 1e-3 rad in azimuth;
/// deep multiple-scattering chains inside the anisotropic_vdf spheres then
/// drift apart and, in `render-mx-anisotropic-vdf`, a whole path can miss
/// (or hit) the envmap's hard-edged sun disk -- a 1000x radiance jump from a
/// sub-texel direction difference.  Same constants, same operations, same
/// order, and no contraction (the add-bias trick only works exactly without
/// one).
inline float mf_fast_sinpi(float x)
{
#pragma clang fp contract(off)
    // strip the integral part, so the domain is [-1,1]
    const float z = x - ((x + 25165824.0f) - 25165824.0f);
    const float y = z - z * __builtin_fabsf(z);
    const float Q = 3.10396624f;
    const float P = 3.584135056f;  // P = 16 - 4*Q
    return y * (Q + P * __builtin_fabsf(y));
}

inline float mf_fast_cospi(float x)
{
#pragma clang fp contract(off)
    return mf_fast_sinpi(x + 0.5f);
}

/// fmath.h:1723 -- fast_acos.  One cubic in `m = 1-|x|` under a square root,
/// good to 4.5e-5 absolute.  The CPU's `BSDLConfig::Fast::acosf`
/// (testrender/bsdl_config.h:34-37) is this function, and
/// `mtx::OrenNayarDiffuseLobe::E_FON_analytic`
/// (BSDL/MTX/bsdf_oren_nayar_diffuse_impl.h:36) feeds it the cosine of the
/// view/sample direction to build the energy-compensation term, so the device
/// has to see the same value.  Same polynomial, same order, denormal crush
/// included.
inline float mf_fast_acos(float x)
{
#pragma clang fp contract(off)
    const float f = __builtin_fabsf (x);
    const float m = (f < 1.0f) ? 1.0f - (1.0f - f) : 1.0f;  // clamp, crush denormals
    const float a = __builtin_sqrtf (1.0f - m)
                    * (1.5707963267f
                       + m * (-0.213300989f
                              + m * (0.077980478f + m * -0.02164095f)));
    return x < 0.0f ? 3.14159265358979323846f - a : a;
}

/// fmath.h:1775 -- fast_atan2(float, float), scalar variant (the build does not
/// define OIIO_FMATH_SIMD_FRIENDLY, which is what selects the argument-swap
/// branch of the reduction; the two differ in the last bit of the ratio).
///
/// The CPU's Background::eval maps every escaped ray to the importance table
/// through this function.  A libm atan2f differs from it in the last bits, and
/// `u * res` then moves the texel index across a table boundary for a small
/// fraction of lookups, which swaps one environment radiance for a different
/// one -- the "fireflies relocate" effect the reference scene's header warns
/// about.  Same polynomial, same operations, same order.
inline float mf_fast_atan2(float y, float x)
{
#pragma clang fp contract(off)
    const float a               = __builtin_fabsf(x);
    const float b               = __builtin_fabsf(y);
    const bool b_is_gt_a        = b > a;
    const float k  = (b == 0.0f) ? 0.0f
                     : ((a == b) ? 1.0f : (b_is_gt_a ? a / b : b / a));
    const float s  = 1.0f - (1.0f - k);  // crush denormals
    const float t  = s * s;
    const float t1 = 0.430165678f * t + 1.0f;
    const float t2 = (0.0579354987f * t + 0.763007998f) * t + 1.0f;
    float r        = s * t1 / t2;
    if (b_is_gt_a)
        r = 1.570796326794896557998982f - r;  // account for arg reduction
    if (mf_bitcast_u32(x) & 0x80000000u)      // test the sign bit of x
        r = 3.14159265358979323846f - r;
    return __builtin_copysignf(r, y);
}

/// A flattened closure component: the branch weight already folded in (MUL
/// multiplies it, ADD splits it, a component is a leaf -- the same walk
/// testrender's process_bsdf_closure does at shading.cpp:1480-1690).
///
/// `N`/`U`/`eta`/`xalpha`/`yalpha`/`refract` are the `MicrofacetParams` fields
/// (`{ ustringhash dist; Vec3 N; Vec3 U; float xalpha; float yalpha;
/// float eta; int refract; }`, read on demand out of the closure pool), so the
/// microfacet lobes below take a component directly instead of a converted
/// copy: the conversion was pure overhead when inlined at every call site.
struct ClosureEntryVK {
    int id;
    Vec3 w;      ///< component weight, MUL folds included
    Vec3 N;      ///< reflection / refraction plane normal
    float eta;   ///< reflection / refraction index of refraction
    Vec3 U;      ///< microfacet tangent
    float xalpha, yalpha;  ///< microfacet roughness
    int refract;           ///< microfacet lobe: 0 reflection, 1 transmission
    float exponent;        ///< phong falloff exponent (PhongParams.exponent)
    float sigma;           ///< oren_nayar roughness (OrenNayarParams.sigma)
    Vec3 ior;              ///< conductor: real part of the complex IOR
    Vec3 ext;              ///< conductor: extinction (the imaginary part)
    Vec3 refl_tint;        ///< dielectric: reflection tint (Cr)
    Vec3 refr_tint;        ///< dielectric: transmission tint (Ct); non-black
                           ///< means the lobe also refracts
    int backside;   ///< hit was backfacing (sg->backfacing): the dielectric's
                    ///< eta and energy table are picked by it
    Vec3 albedo_tint;  ///< sheen / oren_nayar_diffuse_bsdf: its `albedo`
    int mode;          ///< sheen: 0 Conty-Kulla, 1 Zeltner;
                       ///< oren_nayar_diffuse_bsdf: energy_compensation
    /// SPI thin layer (`spi::ThinLayerLobe::Data`, bsdf_thinlayer_decl.h:115):
    /// the slab's thickness, the Fresnel-split clamp and the per-channel
    /// absorption of one trip through it.  The roughness rides in `xalpha`
    /// and the anisotropy (which *is* a separate parameter here, unlike the
    /// MaterialX lobes whose x/y alphas fold it in) in `aniso`.
    float thickness;
    float prob_clamp;
    float aniso;
    Vec3 sigma_t;
    long long off;  ///< arena offset of the node, for parameters read on demand
};

inline float mf_Lambda(const ClosureEntryVK& p, const Vec3& w)
{
    float cosTheta2 = w.z * w.z;
    float cp2       = (w.x * p.xalpha) * (w.x * p.xalpha);
    float sp2       = (w.y * p.yalpha) * (w.y * p.yalpha);
    return beckmann_Lambda(cosTheta2 / (cp2 + sp2));
}

inline float mf_G1(float lv) { return 1.0f / (lv + 1.0f); }
inline float mf_G2(float li, float lo) { return 1.0f / (li + lo + 1.0f); }

inline float mf_D(const ClosureEntryVK& p, const Vec3& h)
{
    float cosThetaM = h.z;
    if (cosThetaM > 0.0f) {
        float cp2        = (h.x / p.xalpha) * (h.x / p.xalpha);
        float sp2        = (h.y / p.yalpha) * (h.y / p.yalpha);
        float cosThetaM2 = cosThetaM * cosThetaM;
        float cosThetaM4 = cosThetaM2 * cosThetaM2;
        float tanThetaM2 = (cp2 + sp2) / cosThetaM2;
        return beckmann_F(tanThetaM2) / (p.xalpha * p.yalpha * cosThetaM4);
    }
    return 0.0f;
}

inline Vec3 mf_sample_micronormal(const ClosureEntryVK& p, const Vec3& wo,
                                  float randu, float randv)
{
    Vec3 swo = mk(wo.x * p.xalpha, wo.y * p.yalpha, wo.z);
    swo      = normalize(swo);

    float cos_theta = swo.z > 0.0f ? swo.z : 0.0f;
    float cos_phi   = 1.0f;
    float sin_phi   = 0.0f;
    if (cos_theta < 0.99999f) {
        float invnorm = 1.0f
                        / __builtin_sqrtf(swo.x * swo.x + swo.y * swo.y);
        cos_phi = swo.x * invnorm;
        sin_phi = swo.y * invnorm;
    }

    float slope_x, slope_y;
    beckmann_sample_slope(cos_theta, randu, randv, slope_x, slope_y);

    float rx = cos_phi * slope_x - sin_phi * slope_y;
    float ry = sin_phi * slope_x + cos_phi * slope_y;
    rx *= p.xalpha;
    ry *= p.yalpha;

    float mlen = __builtin_sqrtf(rx * rx + ry * ry + 1.0f);
    return mk(-rx / mlen, -ry / mlen, 1.0f / mlen);
}

/// Microfacet::get_albedo (shading.cpp:576).  `refract==2` carries both lobes,
/// so its albedo is the whole unit; otherwise it is the Fresnel term of the
/// lobe: reflection gets fr, transmission 1-fr.
inline float mf_albedo(const ClosureEntryVK& p, const Vec3& wo)
{
    if (p.refract == 2)
        return 1.0f;
    float fr = fresnel_dielectric_vk(dot(p.N, wo), p.eta);
    return p.refract ? 1.0f - fr : fr;
}

/// Microfacet::eval (shading.cpp:585) -- the (weight, pdf) the NEE rays want.
///
/// The two lobes share everything except the half-vector and the Fresnel
/// orientation, and they are mutually exclusive (reflection wants `wil.z > 0`,
/// transmission `wil.z < 0`), so they are evaluated as one lobe body with the
/// half-vector and the Fresnel term selected, not as two branches that each
/// carry their own Beckmann evaluation.  clspv copies a branch body once per
/// call site, so the duplicated lobes were the bulk of the microfacet kernel.
inline void mf_eval_vk(const ClosureEntryVK& p, const Vec3& wo, const Vec3& wi,
                       float& w, float& pdf)
{
    w   = 0.0f;
    pdf = 0.0f;
    Vec3 u, v, nn;
    frame_from_nt(p.N, p.U, u, v, nn);
    Vec3 wol = mk(dot(u, wo), dot(v, wo), dot(nn, wo));
    Vec3 wil = mk(dot(u, wi), dot(v, wi), dot(nn, wi));

    // Reflection is possible for the mirror lobe and inside the combined one,
    // transmission for the transmitting lobe and inside the combined one.
    bool rf = (p.refract != 1) && (wol.z > 0.0f) && (wil.z > 0.0f);
    bool tr = (p.refract != 0) && (wol.z > 0.0f) && (wil.z < 0.0f);
    if (!rf && !tr)
        return;

    // Reflection half-vector, and the refraction one (eq. 16).  `eta < 1`
    // flips ht so its z stays positive, exactly like the CPU.
    Vec3 hrefl = normalize(add(wil, wol));
    Vec3 htraw = sub(mk(0.0f, 0.0f, 0.0f), add(mul(wil, p.eta), wol));
    if (p.eta < 1.0f)
        htraw = mul(htraw, -1.0f);
    Vec3 h = tr ? normalize(htraw) : hrefl;

    float cosHO = dot(h, wol);
    float cosHI = dot(h, wil);
    float Fr    = fresnel_dielectric_vk(cosHO, p.eta);
    float D     = mf_D(p, h);
    float Lo    = mf_Lambda(p, wol);
    float Li    = mf_Lambda(p, wil);
    float G2    = mf_G2(Li, Lo);
    float G1    = mf_G1(Lo);
    float out   = G2 / G1;
    float use   = tr ? (1.0f - Fr) : Fr;

    float invHt2 = 1.0f / dot(htraw, htraw);
    float pdfr   = (G1 * D * 0.25f) / wol.z;
    float pdft   = __builtin_fabsf(cosHI * cosHO) * (p.eta * p.eta) * (G1 * D)
          * invHt2 / wol.z;
    pdf = tr ? pdft : pdfr;
    // `refract == 2` carries both lobes and puts the Fresnel split in the pdf,
    // so the weight is the bare G2/G1; a single lobe keeps it in the weight.
    w = (p.refract == 2) ? out : out * use;
    if (p.refract == 2)
        pdf = pdf * use;

    // Transmission is only a lobe when the refraction half-vector faces out and
    // there is transmitted energy left (total internal reflection otherwise).
    if (tr && !(use > 0.0f && h.z > 0.0f)) {
        w   = 0.0f;
        pdf = 0.0f;
    }
}

/// Microfacet::sample (shading.cpp:652).  `refract==2` picks the lobe with the
/// third random number, weighted by the Fresnel term, exactly like the CPU.
/// Both lobes are produced unconditionally and one is selected: a branch here
/// means two complete Beckmann bodies per call site once clspv inlines.
inline void mf_sample_vk(const ClosureEntryVK& p, const Vec3& wo, float rx,
                         float ry, float rz, Vec3& wi, float& w, float& pdf)
{
    wi  = mk(0.0f, 0.0f, 0.0f);
    w   = 0.0f;
    pdf = 0.0f;
    Vec3 u, v, nn;
    frame_from_nt(p.N, p.U, u, v, nn);
    Vec3 wol    = mk(dot(u, wo), dot(v, wo), dot(nn, wo));
    float cosNO = wol.z;
    if (!(cosNO > 0.0f))
        return;

    Vec3 m      = mf_sample_micronormal(p, wol, rx, ry);
    float cosMO = dot(m, wol);
    float F     = fresnel_dielectric_vk(cosMO, p.eta);

    bool rf = (p.refract == 0) || (p.refract == 2 && rz < F);

    // Reflection direction and refraction direction, both from the same
    // micronormal; the CPU picks one and only the weight/pdf differ afterwards.
    Vec3 wilr     = sub(mul(m, 2.0f * cosMO), wol);
    Vec3 M        = add(add(mul(u, m.x), mul(v, m.y)), mul(nn, m.z));
    Vec3 wdir;
    float Ft      = fresnel_refraction_vk(mul(wo, -1.0f), M, p.eta, wdir);
    Vec3 wilt     = mk(dot(u, wdir), dot(v, wdir), dot(nn, wdir));

    Vec3 wil  = rf ? wilr : wilt;
    wi        = rf ? add(add(mul(u, wil.x), mul(v, wil.y)), mul(nn, wil.z))
                   : wdir;
    float cosHO = cosMO;
    float cosHI = dot(m, wil);

    float D   = mf_D(p, m);
    float Lo  = mf_Lambda(p, wol);
    float Li  = mf_Lambda(p, wil);
    float G2  = mf_G2(Li, Lo);
    float G1  = mf_G1(Lo);
    float out = G2 / G1;

    Vec3 ht      = sub(mk(0.0f, 0.0f, 0.0f), add(mul(wil, p.eta), wol));
    float invHt2 = 1.0f / dot(ht, ht);
    float pdfr   = (G1 * D * 0.25f) / cosNO;
    float pdft   = __builtin_fabsf(cosHI * cosHO) * (p.eta * p.eta) * (G1 * D)
          * invHt2 / __builtin_fabsf(wol.z);
    pdf = rf ? pdfr : pdft;
    float fru = rf ? F : Ft;
    if (p.refract == 2) {
        pdf = pdf * fru;
        w   = out;
    } else {
        w = fru * out;
    }
}

/// The Phong specular lobe (testrender/shading.cpp:320-361), device side:
/// the same (weight, pdf) pair the CPU produces.  `PhongParams` is
/// `{ Vec3 N; float exponent }`, the lobe is built around the mirror
/// direction, its weight is `N.wi * (exponent+2)/(exponent+1)` and its
/// solid-angle pdf the cosine-power falloff
/// `(exponent+1)/(2*pi) * cosRI^exponent`.
///
/// `OIIO::fast_safe_pow` on the domain this lobe uses.  It is not libm: fmath.h
/// answers `sign * fast_exp2(y*fast_log2(|x|))`, and the microfacet section
/// above already carries those two polynomials (they are what makes the CPU
/// and the device pick the same texel out of a near-specular lobe).  Reusing
/// them keeps the exponent-10000 plate bit-identical instead of a few hundred
/// ulp off, which at that exponent is a visibly different falloff.
inline float phong_pow_vk(float x, float y)
{
#pragma clang fp contract(off)
    if (y == 0.0f)
        return 1.0f;  // x^0 = 1
    if (x == 0.0f)
        return 0.0f;  // 0^y = 0
    if (y == 1.0f)
        return x;
    if (y == 2.0f)
        return x * x;  // fmath.h clamps here too; not reachable in this scene
    return mf_fast_exp2(y * mf_fast_log2(__builtin_fabsf(x)));
}

inline void phong_eval_vk(const ClosureEntryVK& p, const Vec3& wo,
                          const Vec3& wi, float& weight, float& pdf)
{
#pragma clang fp contract(off)
    weight      = 0.0f;
    pdf         = 0.0f;
    float cosNI = dot(p.N, wi);
    float cosNO = dot(p.N, wo);
    if (cosNI > 0.0f && cosNO > 0.0f) {
        // reflect the view vector
        Vec3 R      = sub(mul(p.N, 2.0f * cosNO), wo);
        float cosRI = dot(R, wi);
        if (cosRI > 0.0f) {
            // (exponent+1) * (1/(2*pi)) * cosRI^exponent
            pdf    = (p.exponent + 1.0f) * 0.15915494f
                     * phong_pow_vk(cosRI, p.exponent);
            weight = cosNI * (p.exponent + 2.0f) / (p.exponent + 1.0f);
        }
    }
}

inline void phong_sample_vk(const ClosureEntryVK& p, const Vec3& wo, float rx,
                            float ry, Vec3& wi, float& weight, float& pdf)
{
#pragma clang fp contract(off)
    wi     = mk(0.0f, 0.0f, 0.0f);
    weight = 0.0f;
    pdf    = 0.0f;
    float cosNO = dot(p.N, wo);
    if (cosNO > 0.0f) {
        Vec3 R    = sub(mul(p.N, 2.0f * cosNO), wo);
        float phi = 6.2831855f * rx;  // 2*pi
        float sp, cp;
        fast_sincos_vk(phi, sp, cp);
        // cosTheta = ry^(1/(exponent+1)), drawn in the frame around R.
        float cosTheta  = phong_pow_vk(ry, 1.0f / (p.exponent + 1.0f));
        float sinTheta2 = 1.0f - cosTheta * cosTheta;
        float sinTheta = sinTheta2 > 0.0f ? __builtin_sqrtf(sinTheta2) : 0.0f;
        Vec3 u, v;
        pixar_frame(R, u, v);
        wi = add(add(mul(u, cp * sinTheta), mul(v, sp * sinTheta)),
                 mul(R, cosTheta));
        phong_eval_vk(p, wo, wi, weight, pdf);
    }
}

/// `BsdfGlobals::visible_normal` (BSDL/bsdf_impl.h:48-78), device side: the
/// shading normal, or -- if it faces away from the viewer -- a normal in the
/// plane of `wo` and `N` that does face it.  BSDL's lobes are built on this, so
/// the Oren-Nayar lobe has to use it too; a plain flip would put the lobe on a
/// different axis than the CPU's at grazing angles on a curved surface.
///
/// The degenerate case (N parallel to wo) is the one place this differs from
/// the CPU: it falls back to the flip, since the CPU's own fallback needs the
/// geometric normal, which the closure pool does not carry.
inline Vec3 visible_normal_vk (const Vec3& wo, const Vec3& N)
{
    if (dot (wo, N) > 0.0f)
        return N;
    Vec3 V   = cross (wo, N);
    float mx = __builtin_fabsf (V.x), my = __builtin_fabsf (V.y),
          mz = __builtin_fabsf (V.z);
    float m = mx > my ? mx : my;
    m       = m > mz ? m : mz;
    if (m < 1e-4f)
        return mul (N, -1.0f);
    V = normalize (V);
    return normalize (add (cross (V, wo), mul (wo, 1e-4f)));
}

/// The Oren-Nayar diffuse lobe (`oren_nayar(N, sigma)`), device side.
///
/// testrender has no implementation of this closure of its own: shading.cpp:
/// 1498-1503 converts it into BSDL's `oren_nayar_diffuse_bsdf` with the lobe
/// albedo pinned to white (the closure weight carries the colour) and
/// `energy_compensation` off.  That leaves the "tiny improvement of Oren-Nayar"
/// QON model, which is the classic model written in a numerically nicer form
/// (bsdf_oren_nayar_diffuse_impl.h:56-69):
///
///     s = cosIO - cosNI*cosNO
///     A = 1 - 0.5*sigma^2/(sigma^2+0.33)     B = 0.45*sigma^2/(sigma^2+0.09)
///     f = (A + B * max(s,0)/max(cosNI,cosNO)) / pi
///
/// The lobe is sampled with the cosine hemisphere, so its direction pdf stays
/// `cosNI/pi` and the (weight, pdf) pair it reports has the same shape as
/// Lambert's -- `weight` is `f*pi`, i.e. dimensionless, and the albedo arrives
/// with the closure weight.  `sigma` is not clamped by the CPU either (it only
/// clamps `MxOrenNayarDiffuse::Data::roughness` when called through the
/// MaterialX closure, which is a different path), so a sigma outside [0,1]
/// keeps the same formula on both sides.
inline void on_eval_vk (const ClosureEntryVK& p, const Vec3& wo, const Vec3& wi,
                        float& weight, float& pdf)
{
#pragma clang fp contract(off)
    weight      = 0.0f;
    pdf         = 0.0f;
    Vec3 N      = visible_normal_vk (wo, p.N);
    float cosNI = dot (N, wi);
    float cosNO = dot (N, wo);
    if (cosNI > 1.0f)
        cosNI = 1.0f;
    if (cosNO > 1.0f)
        cosNO = 1.0f;
    if (!(cosNI > 0.0f) || !(cosNO > 0.0f))
        return;
    float cosIO = dot (wo, wi);
    if (cosIO > 1.0f)
        cosIO = 1.0f;
    if (cosIO < -1.0f)
        cosIO = -1.0f;
    const float s = cosIO - cosNI * cosNO;
    pdf           = cosNI * 0.31830988618f;
    const float s2 = p.sigma * p.sigma;
    const float A  = 1.0f - 0.5f * s2 / (s2 + 0.33f);
    const float B  = 0.45f * s2 / (s2 + 0.09f);
    float stinv    = 0.0f;
    if (s > 0.0f) {
        const float mx = cosNI > cosNO ? cosNI : cosNO;
        stinv          = s / mx;
    }
    weight = A + B * stinv;
}

/// BSDL's cosine-hemisphere mapper (tools.h:261-278), device side: Clarberg's
/// quadrant mapping with the two minimax polynomials.  It is *not* the same
/// function as testrender's `Sampling::sample_cosine_hemisphere` (sampling.h:
/// 93-101): for a given (randu, randv) the two land on different directions
/// (the CPU's own diffuse lobe uses testrender's, BSDL's lobes use this one),
/// so an Oren-Nayar path sampled with the wrong one diverges from the CPU on
/// every bounce and shows up as speckle across the whole sphere even though
/// both BRDFs agree exactly.
inline float fast_cos_quadrant_vk (float x)
{
    // minimax approximation of cos(x*pi/4) on [-2,2]
    const float c1 = 0.99998736f, c2 = -0.30837047f, c3 = 0.01578646f,
                c4 = -0.00029826362f;
    float x2 = x * x;
    float cp = c3 + c4 * x2;
    cp       = c2 + cp * x2;
    return c1 + cp * x2;
}

inline float fast_sin_quadrant_vk (float x)
{
    // minimax approximation of sin(x*pi/4) on [-2,2]
    const float s1 = 0.7853975892066955566406250000000000f,
                s2 = -0.0807407423853874206542968750000000f,
                s3 = 0.0024843954015523195266723632812500f,
                s4 = -0.0000341485538228880614042282104492f;
    float x2 = x * x;
    float sp = s3 + s4 * x2;
    sp       = s2 + sp * x2;
    sp       = s1 + sp * x2;
    return sp * x;
}

inline Vec3 cos_hemisphere_local_vk (float randu, float randv)
{
    // stretch unit square + get quadrant
    const float a = 2.0f * randu - 1.0f, qa = __builtin_fabsf (a);
    const float b = 2.0f * randv - 1.0f, qb = __builtin_fabsf (b);
    // map to radius / angle
    const float rad = qa > qb ? qa : qb;
    const float phi = qa > qb ? (qb / qa)
                              : ((qa == qb) ? 1.0f : 2.0f - qa / qb);
    // map to the disk, then flip back into the original quadrant
    const float x = __builtin_copysignf (rad * fast_cos_quadrant_vk (phi), a);
    const float y = __builtin_copysignf (rad * fast_sin_quadrant_vk (phi), b);
    // cosine-weighted hemisphere
    float cz      = 1.0f - rad * rad;
    cz            = cz > 0.0f ? __builtin_sqrtf (cz) : 0.0f;
    return mk (x, y, cz);
}

/// `OrenNayarDiffuseLobe::sample_impl`: the cosine hemisphere about the lobe's
/// visible normal, then `eval` at the drawn direction -- which is why the
/// sampled weight carries `f` and not just the albedo.  Same shape as
/// `phong_sample_vk`, so the caller can reuse the Ward/Phong pipeline.
inline void on_sample_vk (const ClosureEntryVK& p, const Vec3& wo, float rx,
                          float ry, Vec3& wi, float& weight, float& pdf)
{
    Vec3 N = visible_normal_vk (wo, p.N);
    Vec3 u, v;
    pixar_frame (N, u, v);
    Vec3 l = cos_hemisphere_local_vk (rx, ry);
    wi     = add (add (mul (u, l.x), mul (v, l.y)), mul (N, l.z));
    on_eval_vk (p, wo, wi, weight, pdf);
}

/// `BurleyDiffuseLobe::fresnel` (bsdf_burley_diffuse_impl.h:28-33): BSDL's
/// `LERP(pown<5>(x), 1.0f, F90)` with `x = clamp(1 - cos_theta, 0, 1)` is
/// `(1 - x^5) + x^5 * F90`, i.e. 1 at normal incidence falling to `F90` at
/// grazing -- the retro-reflective half of Burley's model, *not* Schlick's
/// Fresnel, which runs the other way.
inline float burley_fresnel_vk (float cos_theta, float F90)
{
    float x = 1.0f - cos_theta;
    x       = x < 0.0f ? 0.0f : (x > 1.0f ? 1.0f : x);
    const float x2 = x * x;
    const float x5 = x2 * x2 * x;
    return 1.0f + (F90 - 1.0f) * x5;
}

/// `BurleyDiffuseLobe::eval_impl` (bsdf_burley_diffuse_impl.h:36-58), device
/// side, in the lobe's own frame: `f = albedo * fresnel(cosNI, F90) *
/// fresnel(cosNO, F90)` with `F90 = 0.5 + 2*roughness*cosHI^2`, and the
/// direction pdf stays Lambert's `cosNI/pi` because the lobe is cosine sampled.
/// `cosHI` is the cosine against the half vector `wi + wo`, which is what makes
/// the lobe gain energy at grazing angles instead of losing it.
inline void burley_eval_vk (const ClosureEntryVK& p, const Vec3& wo,
                            const Vec3& wi, Vec3& weight, float& pdf)
{
    weight = mk (0.0f, 0.0f, 0.0f);
    pdf    = 0.0f;
    Vec3 N = visible_normal_vk (wo, p.N);
    const float cosNO = dot (N, wo);
    const float cosNI = dot (N, wi);
    if (!(cosNO > 0.0f) || !(cosNI > 0.0f))
        return;  // the lobe frame's `wo.z <= 0 || wi.z <= 0`
    Vec3 H = add (wi, wo);
    float mx = __builtin_fabsf (H.x);
    const float my = __builtin_fabsf (H.y), mz = __builtin_fabsf (H.z);
    mx = my > mx ? my : mx;
    mx = mz > mx ? mz : mx;
    if (mx < 1e-4f)  // MAX_ABS_XYZ(H) < EPSILON
        return;
    H           = normalize (H);
    float cosHI = dot (wi, H);
    cosHI       = cosHI < 0.0f ? 0.0f : (cosHI > 1.0f ? 1.0f : cosHI);
    const float F90 = 0.5f + 2.0f * p.xalpha * cosHI * cosHI;
    const float k   = burley_fresnel_vk (cosNI, F90)
                      * burley_fresnel_vk (cosNO, F90);
    weight = mul (p.albedo_tint, k);
    pdf    = cosNI * 0.31830988618f;
}

/// `BurleyDiffuseLobe::sample_impl` (bsdf_burley_diffuse_impl.h:60-70): the
/// cosine hemisphere about the lobe's visible normal, then `eval` there -- so
/// the weight carries the Burley term and the pdf is still Lambert's.
inline void burley_sample_vk (const ClosureEntryVK& p, const Vec3& wo, float rx,
                              float ry, Vec3& wi, Vec3& weight, float& pdf)
{
    Vec3 N = visible_normal_vk (wo, p.N);
    Vec3 u, v;
    pixar_frame (N, u, v);
    Vec3 l = cos_hemisphere_local_vk (rx, ry);
    wi     = add (add (mul (u, l.x), mul (v, l.y)), mul (N, l.z));
    burley_eval_vk (p, wo, wi, weight, pdf);
}

/// BSDL's uniform-hemisphere mapper (tools.h:281-299): the same Clarberg
/// quadrant map as the cosine one, then the uniform-hemisphere z.  Sheen samples
/// its lobe with it (`SheenMicrofacet::sample`, bsdf_sheen_impl.h:172-179).
inline Vec3 uniform_hemisphere_local_vk (float randu, float randv)
{
    const float a = 2.0f * randu - 1.0f, qa = __builtin_fabsf (a);
    const float b = 2.0f * randv - 1.0f, qb = __builtin_fabsf (b);
    const float rad = qa > qb ? qa : qb;
    const float phi = qa > qb ? (qb / qa)
                              : ((qa == qb) ? 1.0f : 2.0f - qa / qb);
    const float x = __builtin_copysignf (rad * fast_cos_quadrant_vk (phi), a);
    const float y = __builtin_copysignf (rad * fast_sin_quadrant_vk (phi), b);
    const float cos_theta = 1.0f - rad * rad;
    const float sin_theta = __builtin_sqrtf (2.0f - rad * rad);
    return mk (sin_theta * x, sin_theta * y, cos_theta);
}

// ---------------------------------------------------------------------------
// MaterialX sheen (`sheen_bsdf`), device side
// ---------------------------------------------------------------------------
//
// testrender turns this closure into BSDL's `mtx::SheenLobe`
// (bsdf_sheen_impl.h:19-84) with one of two distributions, chosen by the
// closure's `mode` parameter.  Mode 0 (the default) is the Conty-Kulla
// production sheen microfacet, whose distribution, shadowing term and albedo fit
// are all analytic (bsdf_sheen_impl.h:90-202).  Mode 1 is `ZeltnerBurleySheen`,
// a linearly-transformed cosine (bsdf_sheen_impl.h:204-353) that needs the 32x32
// LTC coefficient table -- `FrameParams::sheen_ltc` -- for its (A, B, R) triple
// and for its albedo (the table's R channel).  `render-mx-sheen` asks for both:
// its shader picks mode 1 on the half of the sphere where `N.x < 0`.
//
// The lobe is defined in the *visible normal* frame, and the CPU reports
// `Base::roughness()` -- the regularised roughness -- as its path roughness.

/// `SheenLobe::SheenLobe`'s `sheen_alpha` (bsdf_sheen_impl.h:33-36): the
/// regularised roughness with the distribution's own floor.
inline float
sheen_alpha_vk (const ClosureEntryVK& p, float path_rough)
{
    float r = p.xalpha;
    if (r < 0.0f)
        r = 0.0f;
    if (r > 1.0f)
        r = 1.0f;
    // BsdfGlobals::regularize_roughness (bsdf_impl.h:143).
    r = 1.0f - (1.0f - r) * (1.0f - path_rough);
    // ContyKullaDist<false>::MIN_ROUGHNESS.
    return r > 0.06f ? r : 0.06f;
}

/// `Base::roughness()` -- the *regularised* roughness the lobe reports as its
/// path roughness (`SheenLobe::sample_impl`'s `s.roughness = Base::roughness()`,
/// bsdf_sheen_impl.h:65 / :82).  It is not `sheen_alpha_vk()`: the Conty
/// distribution floors it at 0.06 and the Zeltner one takes its square root.
inline float
sheen_reg_rough_vk (const ClosureEntryVK& p, float path_rough)
{
    float r = p.xalpha;
    if (r < 0.0f)
        r = 0.0f;
    if (r > 1.0f)
        r = 1.0f;
    return 1.0f - (1.0f - r) * (1.0f - path_rough);
}

/// `ZeltnerBurleySheen`'s roughness (`SheenLobe::sheen_alpha`, so the *square
/// root* path, with `ZeltnerBurleySheen::MIN_ROUGHNESS` = 0.02 while LTC
/// sampling is on -- bsdf_sheen_decl.h's
/// `MIN_ROUGHNESS = LTC_SAMPLING ? 0.02f : 0.0f`).
inline float
sheen_zeltner_alpha_vk (float r_in, float path_rough)
{
#pragma clang fp contract(off)
    float r = r_in < 0.0f ? 0.0f : (r_in > 1.0f ? 1.0f : r_in);
    r       = 1.0f - (1.0f - r) * (1.0f - path_rough);
    r       = __builtin_sqrtf (r);
    return r > 0.02f ? r : 0.02f;
}

/// `ZeltnerBurleySheen::fetch_coeffs`, table branch (bsdf_sheen_impl.h:320-341):
/// bilinear interpolation of (A, B, R) over (roughness row, cosine column) in the
/// 32x32 table `FrameParams::sheen_ltc` carries.  `FITTED_LTC` is off in BSDL,
/// so this table *is* what the CPU reads -- the Stephen Hill fit that would
/// avoid it changes the look, and its own comment says so.
inline Vec3
sheen_ltc_vk (VK_GLOBAL const FrameParams* fp, float cosNO, float roughness)
{
#pragma clang fp contract(off)
    // CLAMP to ALMOSTONE (config.h:43) before scaling, so cosNO == 1 lands on
    // the last column instead of one past it.
    const float row = vk_clampf (roughness, 0.0f, 0.999999940395355224609375f)
                      * 31.0f;
    const float col = vk_clampf (cosNO, 0.0f, 0.999999940395355224609375f)
                      * 31.0f;
    const float r0 = __builtin_floorf (row);
    const float c0 = __builtin_floorf (col);
    const float rf = row - r0;
    const float cf = col - c0;
    const int ri   = (int)r0;
    const int ci   = (int)c0;
    const int o1   = (ri * 32 + ci) * 3;
    const int o2   = o1 + 3;              // (ri,   ci+1)
    const int o3   = o1 + 32 * 3;         // (ri+1, ci)
    const int o4   = o3 + 3;              // (ri+1, ci+1)
    // LERP(rf, LERP(cf, v1, v2), LERP(cf, v3, v4)) with tools.h:113-117's
    // `(1 - f) * a + f * b`.
    Vec3 c;
    float lo, hi;
    lo = (1.0f - cf) * fp->sheen_ltc[o1] + cf * fp->sheen_ltc[o2];
    hi = (1.0f - cf) * fp->sheen_ltc[o3] + cf * fp->sheen_ltc[o4];
    c.x = (1.0f - rf) * lo + rf * hi;
    lo  = (1.0f - cf) * fp->sheen_ltc[o1 + 1] + cf * fp->sheen_ltc[o2 + 1];
    hi  = (1.0f - cf) * fp->sheen_ltc[o3 + 1] + cf * fp->sheen_ltc[o4 + 1];
    c.y = (1.0f - rf) * lo + rf * hi;
    lo  = (1.0f - cf) * fp->sheen_ltc[o1 + 2] + cf * fp->sheen_ltc[o2 + 2];
    hi  = (1.0f - cf) * fp->sheen_ltc[o3 + 2] + cf * fp->sheen_ltc[o4 + 2];
    c.z = (1.0f - rf) * lo + rf * hi;
    return c;
}

/// `ZeltnerBurleySheen::eval(wo, wi, ltc)` (bsdf_sheen_impl.h:219-259) with
/// `LTC_SAMPLING` on.  The weight is the table's R (the closure is purely
/// reflective, `F = 1`, and the LTC's normalisation is already in the pdf), the
/// pdf is the Jacobian of the cosine draw carried through `M^{-1}`:
///
///     wi_orig  = (A * wi.x + B * wi.z, A * wi.y, wi.z)
///     jacobian = (A / |wi_orig|^2)^2
///     pdf      = jacobian * max(wi_orig.z, 0) / pi
///
/// All in the lobe frame, which is the visible-normal frame.
inline bool
sheen_zeltner_weight_vk (const Vec3& ltc, float lx, float ly, float lz,
                         float& r_coeff, float& pdf)
{
#pragma clang fp contract(off)
    const float a_inv = ltc.x, b_inv = ltc.y;
    r_coeff           = ltc.z;
    const float ox    = a_inv * lx + b_inv * lz;
    const float oy    = a_inv * ly;
    const float len2  = ox * ox + oy * oy + lz * lz;
    if (!(len2 > 0.0f))
        return false;
    const float t        = a_inv / len2;
    const float jacobian = t * t;
    // `max(wi_orig.z, 0)`: wi_orig.z is wi.z, the third component.
    const float cz = lz > 0.0f ? lz : 0.0f;
    pdf            = jacobian * cz * 0.31830988618f;
    return pdf > 1.17549435e-38f;  // FLOAT_MIN
}

/// `SheenLobe::eval_impl` (bsdf_sheen_impl.h:51-67) with `ZeltnerBurleySheen`
/// underneath, for `sheen_bsdf(..., "mode", 1)`.
inline void
sheen_zeltner_eval_vk (VK_GLOBAL const FrameParams* fp, const ClosureEntryVK& p,
                       const Vec3& wo, const Vec3& wi, float path_rough,
                       Vec3& weight, float& pdf)
{
    weight = mk (0.0f, 0.0f, 0.0f);
    pdf    = 0.0f;
    Vec3 N = visible_normal_vk (wo, p.N);
    Vec3 u, v;
    lobe_frame_vk (N, wo, u, v);
    const float woZ = dot (N, wo);
    const float wiZ = dot (N, wi);
    // `is_reflection = cosNI > 0 && cosNO >= 0`, `do_self` needs a front face;
    // `ZeltnerBurleySheen::eval` bails on `wi.z <= 0` on its own.
    if (!(wiZ > 0.0f) || !(woZ >= 0.0f) || p.backside)
        return;
    const Vec3 ltc = sheen_ltc_vk (fp,
                                   woZ < 0.0f ? 0.0f : (woZ > 1.0f ? 1.0f : woZ),
                                   sheen_zeltner_alpha_vk (p.xalpha,
                                                          path_rough));
    float r_coeff = 0.0f;
    if (!sheen_zeltner_weight_vk (ltc, dot (u, wi), dot (v, wi), wiZ, r_coeff,
                                  pdf))
        return;
    weight = mul (p.albedo_tint, r_coeff);
}

/// `SheenLobe::sample_impl` (bsdf_sheen_impl.h:71-84) with
/// `ZeltnerBurleySheen::sample` (bsdf_sheen_impl.h:262-281): draw a cosine
/// direction in the lobe frame, carry it through `M` (`wi = (c.x - c.z * B,
/// c.y, A * c.z)`), normalise, then evaluate the LTC at it -- which `sample` does
/// by calling `eval(wo, wi, ltc)` with the coefficients it already fetched.
inline void
sheen_zeltner_sample_vk (VK_GLOBAL const FrameParams* fp,
                         const ClosureEntryVK& p, const Vec3& wo, float rx,
                         float ry, float path_rough, Vec3& wi, Vec3& weight,
                         float& pdf)
{
    weight = mk (0.0f, 0.0f, 0.0f);
    pdf    = 0.0f;
    if (p.backside)
        return;
    Vec3 N = visible_normal_vk (wo, p.N);
    Vec3 u, v;
    lobe_frame_vk (N, wo, u, v);
    const float woZ = dot (N, wo);
    if (!(woZ >= 0.0f))
        return;
    const Vec3 ltc = sheen_ltc_vk (fp,
                                   woZ < 0.0f ? 0.0f : (woZ > 1.0f ? 1.0f : woZ),
                                   sheen_zeltner_alpha_vk (p.xalpha,
                                                          path_rough));
    // `Sampling::sample_cosine_hemisphere` (sampling.h:92-100) in the lobe frame.
    to_unit_disk_vk (rx, ry);
    float cz = __builtin_sqrtf (1.0f - rx * rx - ry * ry);
    if (cz < 0.0f)
        cz = 0.0f;
    Vec3 l = mk (rx - cz * ltc.y, ry, ltc.x * cz);
    const float len = __builtin_sqrtf (dot (l, l));
    if (!(len > 0.0f))
        return;
    l  = mul (l, 1.0f / len);
    wi = add (add (mul (u, l.x), mul (v, l.y)), mul (N, l.z));
    float r_coeff = 0.0f;
    if (!sheen_zeltner_weight_vk (ltc, l.x, l.y, l.z, r_coeff, pdf))
        return;
    weight = mul (p.albedo_tint, r_coeff);
}

/// `ContyKullaSheenMTX::albedo` (bsdf_sheen_impl.h:189-202): MaterialX's rational
/// fit for the directional albedo of the sheen lobe.  This is the value that
/// drives `layer`'s opacity when sheen is a layer's top (shading.cpp:1262-1268)
/// and the `1 - Emiss` energy compensation of the lobe itself.
inline float
sheen_albedo_fit_vk (float cosNO, float a)
{
    float rx = 13.67300f - 68.78018f * cosNO + 799.08825f * a
               - 905.00061f * cosNO * a + 60.28956f * cosNO * cosNO
               + 1086.96473f * a * a;
    float ry = 1.0f + 61.57746f * cosNO + 442.78211f * a
               + 2597.49308f * cosNO * a + 121.81241f * cosNO * cosNO
               + 3045.55075f * a * a;
    float r = ry > 0.0f ? rx / ry : 0.0f;
    if (r < 0.0f)
        r = 0.0f;
    if (r > 1.0f)
        r = 1.0f;
    return r;
}

/// `SheenLobe`'s `1 - Emiss` factor, i.e. `albedo_impl()` (bsdf_sheen_decl.h:44)
/// divided by the tint: `Emiss = 1 - min(albedo(cosNO) * tint.max(), 1)`
/// (bsdf_sheen_impl.h:38-47).  Mode 0 takes MaterialX's rational fit for
/// `albedo`, mode 1 the LTC table's R (`LTC_ALBEDO`, bsdf_sheen_impl.h:344-353).
/// `cosNO` must already be the clamped cosine against the visible normal.
inline float
sheen_albedo_vk (VK_GLOBAL ShaderGlobals* sg, VK_GLOBAL const FrameParams* fp,
                 int mode, float cosNO, float rough_in, float path_rough)
{
#pragma clang fp contract(off)
    (void)sg;  // arena anchor for the rewritten allocas; see the note at
               // sample_cosine_hemisphere
    if (mode == 1)
        return sheen_ltc_vk (fp, cosNO,
                             sheen_zeltner_alpha_vk (rough_in, path_rough))
            .z;
    // Mode 0's alpha: the same clamp + regularise, floored by
    // `ContyKullaDist<false>::MIN_ROUGHNESS`.
    float r = rough_in < 0.0f ? 0.0f : (rough_in > 1.0f ? 1.0f : rough_in);
    r       = 1.0f - (1.0f - r) * (1.0f - path_rough);
    return sheen_albedo_fit_vk (cosNO, r > 0.06f ? r : 0.06f);
}

/// `SheenLobe::eval_impl` (bsdf_sheen_impl.h:51-67).  Dispatches on the closure's
/// `mode`: 0 is the Conty-Kulla lobe below (`SheenMicrofacet::eval`,
/// bsdf_sheen_impl.h:153-170, with `ContyKullaDist<false>`: D at :90-99, the
/// Dassault-Systemes G2 at :146-151), 1 the Zeltner LTC lobe above.
/// `sheen_bsdf`'s `mode` parameter defaults to 0, and
/// `render-mx-sheen` asks for both on the two halves of one sphere.
inline void
sheen_eval_vk (VK_GLOBAL const FrameParams* fp, const ClosureEntryVK& p,
               const Vec3& wo, const Vec3& wi, float path_rough, Vec3& weight,
               float& pdf)
{
    if (p.mode == 1) {
        sheen_zeltner_eval_vk (fp, p, wo, wi, path_rough, weight, pdf);
        return;
    }
    weight = mk (0.0f, 0.0f, 0.0f);
    pdf    = 0.0f;
    Vec3 N = visible_normal_vk (wo, p.N);
    Vec3 u, v;
    lobe_frame_vk (N, wo, u, v);
    const float woZ = dot (N, wo);
    const float woX = dot (u, wo), woY = dot (v, wo);
    const float wiZ = dot (N, wi);
    const float wiX = dot (u, wi), wiY = dot (v, wi);
    // `is_reflection = cosNI > 0 && cosNO >= 0` and `do_self` also needs a
    // front-facing hit.
    if (!(wiZ > 0.0f) || !(woZ >= 0.0f) || p.backside)
        return;
    const float a = sheen_alpha_vk (p, path_rough);
    // H = normalize(wo + wi) in the lobe frame.
    Vec3 h         = mk (woX + wiX, woY + wiY, woZ + wiZ);
    float hlen     = __builtin_sqrtf (dot (h, h));
    if (!(hlen > 0.0f))
        return;
    h              = mul (h, 1.0f / hlen);
    float cosTheta = h.z > 0.0f ? h.z : 0.0f;
    if (cosTheta > 1.0f)
        cosTheta = 1.0f;
    const float sinTheta = __builtin_sqrtf (1.0f - cosTheta * cosTheta);
    // ContyKullaDist::D, Eq. (2): (2 + 1/r) * sin(theta)^(1/r) / (2*pi).
    const float D = __builtin_powf (sinTheta, 1.0f / a) * (2.0f + 1.0f / a)
                    * 0.5f * 0.31830988618f;
    if (!(D >= 1e-6f))  // `SheenMicrofacet::eval` bails below that
        return;
    // ContyKullaDist<false>::G2: the Dassault-Systemes visibility term.
    const float cosNI = wiZ < 1.0f ? wiZ : 1.0f;
    const float cosNO = woZ < 1.0f ? woZ : 1.0f;
    const float denom = cosNI + cosNO - cosNI * cosNO;
    if (!(denom > 0.0f))
        return;
    const float G2 = (cosNI * cosNO) / denom;
    // Eq. (1) with F = 1, then the lobe's own albedo tint.
    const float w = D * G2 * 0.5f * 3.14159265358979f / cosNO;
    weight        = mul (p.albedo_tint, w);
    pdf           = 0.5f * 0.31830988618f;
}

/// `SheenLobe::sample_impl`: a uniform-hemisphere draw about the visible normal,
/// then the full BRDF at that direction (the lobe's pdf *is* the uniform one,
/// `SheenMicrofacet::eval`).  Mode 1 draws through the LTC instead
/// (`ZeltnerBurleySheen::sample`).
inline void
sheen_sample_vk (VK_GLOBAL const FrameParams* fp, const ClosureEntryVK& p,
                 const Vec3& wo, float rx, float ry, float path_rough,
                 Vec3& wi, Vec3& weight, float& pdf)
{
    if (p.mode == 1) {
        sheen_zeltner_sample_vk (fp, p, wo, rx, ry, path_rough, wi, weight,
                                 pdf);
        return;
    }
    weight = mk (0.0f, 0.0f, 0.0f);
    pdf    = 0.0f;
    if (p.backside)
        return;
    Vec3 N = visible_normal_vk (wo, p.N);
    Vec3 u, v;
    lobe_frame_vk (N, wo, u, v);
    Vec3 l = uniform_hemisphere_local_vk (rx, ry);
    wi     = add (add (mul (u, l.x), mul (v, l.y)), mul (N, l.z));
    sheen_eval_vk (fp, p, wo, wi, path_rough, weight, pdf);
}

// ---------------------------------------------------------------------------
// MaterialX Oren-Nayar diffuse (`oren_nayar_diffuse_bsdf`), device side
// ---------------------------------------------------------------------------
//
// `mtx::OrenNayarDiffuseLobe` (bsdf_oren_nayar_diffuse_impl.h): cosine sampled,
// and it reports roughness 1.0 (`Base(lobe, N, 1.0f, ...)`), i.e. it is a
// diffuse-family lobe for `regularize_roughness`.  Two evals hang off the
// closure's `energy_compensation` flag, which arrives per point in the entry's
// `mode`: the Fujii "tiny improvement" QON form at :56-69 when it is off, and
// Portsmouth's energy-conserving FON + multiple-scattering fit at :70-96 when
// it is on.  Both share the cosine pdf (:54).

/// `OrenNayarDiffuseLobe::E_FON_analytic` (:29-40): the FON lobe's
/// directional-hemispherical reflectance, needed at both ends of the segment
/// once compensation is on.  `constant1_FON = 0.5 - 2/(3 pi)` and
/// `constant2_FON = 2/3 - 28/(15 pi)` (decl.h:57-58) are folded here to the
/// exact float32 values the CPU's constant folding produces.
inline float
mx_on_efon_vk (float mu, float sigma)
{
#pragma clang fp contract(off)
    const float AF = 1.0f / (1.0f + 0.287793398f * sigma);  // constant1_FON
    const float BF = sigma * AF;
    const float s2 = 1.0f - mu * mu;
    const float Si = __builtin_sqrtf (s2 > 0.0f ? s2 : 0.0f);
    const float G  = Si * (mf_fast_acos (mu) - Si * mu)
                     + 2.0f
                           * (((Si / (mu > 1e-7f ? mu : 1e-7f))
                               * (1.0f - Si * Si * Si))
                              - Si)
                           * (1.0f / 3.0f);
    return AF + (BF * 0.31830988618f) * G;  // ONEOVERPI = 1/PI
}

inline void
mx_on_eval_vk (const ClosureEntryVK& p, const Vec3& wo, const Vec3& wi,
               Vec3& weight, float& pdf)
{
    weight = mk (0.0f, 0.0f, 0.0f);
    pdf    = 0.0f;
    Vec3 N = visible_normal_vk (wo, p.N);
    float cosNI = dot (N, wi);
    float cosNO = dot (N, wo);
    cosNI       = cosNI < 0.0f ? 0.0f : (cosNI > 1.0f ? 1.0f : cosNI);
    cosNO       = cosNO < 0.0f ? 0.0f : (cosNO > 1.0f ? 1.0f : cosNO);
    if (!(cosNI > 0.0f) || !(cosNO > 0.0f))
        return;
    float cosIO = dot (wo, wi);
    cosIO       = cosIO < -1.0f ? -1.0f : (cosIO > 1.0f ? 1.0f : cosIO);
    const float s   = cosIO - cosNI * cosNO;
    pdf             = cosNI * 0.31830988618f;
    float rough     = p.xalpha;
    rough           = rough < 0.0f ? 0.0f : (rough > 1.0f ? 1.0f : rough);
    if (p.mode == 0) {
        const float s2 = rough * rough;
        const float A  = 1.0f - 0.5f * s2 / (s2 + 0.33f);
        const float B  = 0.45f * s2 / (s2 + 0.09f);
        float stinv    = 0.0f;
        if (s > 0.0f)
            stinv = s / (cosNI > cosNO ? cosNI : cosNO);
        weight = mul (p.albedo_tint, A + B * stinv);
        return;
    }

    {
#pragma clang fp contract(off)
        // FON lobe (:78-80).  Note the stinv clamp: the CPU keeps the (<= 0)
        // value of `s` when it is not positive, it does not zero it.
        const float AF    = 1.0f / (1.0f + 0.287793398f * rough);
        const float stinv = s > 0.0f
                                ? s / (cosNI > cosNO ? cosNI : cosNO)
                                : s;
        const float f_ss  = AF * (1.0f + rough * stinv);
        const float EFo   = mx_on_efon_vk (cosNO, rough);
        const float EFi   = mx_on_efon_vk (cosNI, rough);
        const float avgEF = AF * (1.0f + 0.0724882483f * rough);  // constant2_FON
        // Portsmouth's multiple-scattering fit (:85-93); `rho_ms` is squared
        // albedo attenuated by `avgEF` and renormalised by the energy the
        // single-scattering FON lobe already carries.
        const float f_ms = (1.0f - EFo > 1e-7f ? 1.0f - EFo : 1e-7f)
                           * (1.0f - EFi > 1e-7f ? 1.0f - EFi : 1e-7f)
                           / (1.0f - avgEF > 1e-7f ? 1.0f - avgEF : 1e-7f);
        const float u = 1.0f - avgEF > 0.0f ? 1.0f - avgEF : 0.0f;
        const Vec3 alb = p.albedo_tint;
        weight = mk (alb.x * f_ss
                         + alb.x * alb.x * avgEF / (1.0f - alb.x * u) * f_ms,
                     alb.y * f_ss
                         + alb.y * alb.y * avgEF / (1.0f - alb.y * u) * f_ms,
                     alb.z * f_ss
                         + alb.z * alb.z * avgEF / (1.0f - alb.z * u) * f_ms);
    }
}

inline void
mx_on_sample_vk (const ClosureEntryVK& p, const Vec3& wo, float rx, float ry,
                 Vec3& wi, Vec3& weight, float& pdf)
{
    weight = mk (0.0f, 0.0f, 0.0f);
    pdf    = 0.0f;
    Vec3 N = visible_normal_vk (wo, p.N);
    Vec3 u, v;
    pixar_frame (N, u, v);
    Vec3 l = cos_hemisphere_local_vk (rx, ry);
    wi     = add (add (mul (u, l.x), mul (v, l.y)), mul (N, l.z));
    mx_on_eval_vk (p, wo, wi, weight, pdf);
}

// ---------------------------------------------------------------------------
// MaterialX conductor (`conductor_bsdf`), device side
// ---------------------------------------------------------------------------
//
// testrender turns this closure into BSDL's `mtx::ConductorLobe`
// (shading.cpp:105): a GGX microfacet distribution whose Fresnel term comes
// from the *complex* refractive index (`ConductorFresnel`, bsdf_conductor_impl.h
// :19-76), evaluated and sampled with Turquin's multiple-scattering
// compensation (microfacet_tools_impl.h:341-391).
//
// Nothing of that is Beckmann, so it cannot ride on the `mf_*` path above: the
// distribution, the Fresnel term and the energy compensation all differ.  The
// lobe's own weight carries the Fresnel factor (unlike Oren-Nayar, where the
// weight is a scalar), which is why the albedo handed to `closure_entry_albedo`
// stays the plain closure weight and the colour arrives with the sampled
// weight.
static const int MX_CONDUCTOR_ID_VK = 18;
/// `dielectric_bsdf`'s closure id (shading.h:46, MX_DIELECTRIC_ID).  Both
/// flavours are modelled: with a transmission tint the lobe is the two-lobe
/// GGX mixture of `DielectricBSDF` (reflection + refraction, energy
/// renormalised by the both-front/both-back table), without one it reduces to
/// the Turquin multiple-scattering reflection.
static const int MX_DIELECTRIC_ID_VK = 17;

/// `layer`'s closure id (shading.h:47, MX_LAYER_ID).  A layer is not a lobe of
/// its own: `layer(top, base)` puts `base` *under* `top`, with a weight of
/// `1 - opacity(top)`.  The host walker descends into both halves
/// (testrender/shading.cpp:1314-1325) and so must this one -- a layer left as a
/// leaf hides every closure inside it behind an id no family implements.
static const int MX_LAYER_ID_VK = 27;

/// `medium_vdf`'s closure id (shading.h:55, MX_MEDIUM_VDF_ID).  Not a BSDF at
/// all: besides carrying a participating medium it is the closure that hands
/// the *IOR* to the dielectric surfaces around it, and every scene here builds
/// it as a vacuum (shading.cpp:1354-1362), so it contributes no radiance and
/// is skipped when the flattened closure list is built.
static const int MX_MEDIUM_VDF_ID_VK = 26;

/// `anisotropic_vdf`'s closure id (shading.h:54, MX_ANISOTROPIC_VDF_ID): the
/// other volume closure, and unlike `medium_vdf` it always intersects
/// (`priority = 0`, shading.cpp:1335), so it enters every medium stack it
/// crosses.
static const int MX_ANISOTROPIC_VDF_ID_VK = 25;

/// `oren_nayar_diffuse_bsdf` (shading.h:44, MX_OREN_NAYAR_DIFFUSE_ID): BSDL's
/// `mtx::OrenNayarDiffuseLobe`, i.e. the Fujii "tiny improvement" form of the
/// Oren-Nayar BRDF (`bsdf_oren_nayar_diffuse_impl.h:56-69`), cosine sampled.
/// It is anisotropic in *direction* like `oren_nayar(N, sigma)` above, so it
/// cannot ride on the accumulated albedo either.
static const int MX_OREN_NAYAR_DIFFUSE_ID_VK = 15;

/// `burley_diffuse_bsdf` (shading.h:43, MX_BURLEY_DIFFUSE_ID): BSDL's
/// `mtx::BurleyDiffuseLobe` -- Lambert's cosine lobe times the Disney/Burley
/// retro-reflection term (`bsdf_burley_diffuse_impl.h:36-70`), cosine sampled.
/// Its tint lives in the closure *parameter block* (`Data::albedo`), not in
/// the branch weight, so it cannot ride on the accumulated albedo either: the
/// two only coincide when a shader leaves `Cs` at one.
static const int MX_BURLEY_DIFFUSE_ID_VK = 16;

/// `sheen_bsdf` (shading.h:46, MX_SHEEN_ID): BSDL's `mtx::SheenLobe`, which
/// picks its distribution from the closure's `mode`.  Mode 0 is the Conty-Kulla
/// production sheen BRDF (`bsdf_sheen_impl.h:90-202`), all analytic; mode 1 is
/// `ZeltnerBurleySheen`, the LTC sheen that reads the 32x32 coefficient table
/// carried in `FrameParams::sheen_ltc` (`bsdf_sheen_impl.h:204-353`).
static const int MX_SHEEN_ID_VK = 23;

/// `generalized_schlick_bsdf` (closure id 19).  Same GGX + bounded-VNDF body as
/// the dielectric (`DielectricBSDF`), only with a *colour* Fresnel built from
/// F0/F90/exponent instead of the IOR, and an IOR synthesised from F0 because
/// `SchlickLobe` starts from `DielectricLobe` (bsdf_schlick_impl.h:64-74).
/// With no transmission tint its single lobe is
/// `eval_turquin_microms_reflection`, i.e. the very same expression the
/// reflection-only dielectric uses, so both flavours ride on the dielectric's
/// device code (`mx_dielectric_eval_vk` / `mx_dielectric_sample_vk`).
///
/// Entry fields: `ior` carries F0 and `ext` carries F90 (both clamped to [0,1]
/// the way `SchlickFresnel`'s constructor does), `exponent` the Schlick power.
/// The entry's `eta` stays unused -- the IOR is derived from F0.
static const int MX_SCHLICK_ID_VK = 19;

/// `GGXDist` (microfacet_tools_decl.h:13-47): the anisotropic GGX slope
/// distribution, built from MaterialX's raw x/y roughness the way
/// `ConductorLobe` builds it (bsdf_conductor_impl.h:89-107) -- re-derive the
/// roughness/anisotropy parameterisation, regularise the roughness against the
/// path roughness, then square it into the two alphas.
struct GgxVK {
    float ax, ay;
    float roughness;  ///< the regularised roughness the energy table is indexed by
};

inline GgxVK ggx_make (float rx_in, float ry_in, float path_roughness)
{
#pragma clang fp contract(off)
    const float rx = vk_clampf (rx_in, 1e-4f, 2.0f);  // BSDL::EPSILON
    const float ry = vk_clampf (ry_in, 1e-4f, 2.0f);
    const float a1 = rx > ry ? rx : ry;
    const float a2 = rx > ry ? ry : rx;
    const float b     = a2 / a1;
    const float aniso = (1.0f - b) / (1.0f + b);
    // BsdfGlobals::regularize_roughness (bsdf_impl.h:143): the path roughness
    // widens the lobe of a ray that already travelled through a rough bounce.
    float rough = __builtin_sqrtf (a1 / (1.0f + aniso));
    rough       = 1.0f - (1.0f - rough) * (1.0f - path_roughness);
    const float an = rx < ry ? -aniso : aniso;
    const float r2 = rough * rough;
    GgxVK d;
    d.ax        = bmaxf (r2 * (1.0f + an), 1e-5f);  // GGXDist's ALPHA_MIN
    d.ay        = bmaxf (r2 * (1.0f - an), 1e-5f);
    d.roughness = rough;
    return d;
}

inline float ggx_D_vk (const GgxVK& d, const Vec3& h)
{
#pragma clang fp contract(off)
    const float cx  = h.x / d.ax;
    const float cy  = h.y / d.ay;
    const float c2  = cx * cx + cy * cy;
    const float cz2 = h.z * h.z;
    const float t   = cz2 + c2;
    return 1.0f / (3.14159274f * d.ax * d.ay * t * t);
}

inline float ggx_G1_vk (const GgxVK& d, Vec3 w)
{
#pragma clang fp contract(off)
    w = mk (w.x * d.ax, w.y * d.ay, w.z);
    return 2.0f * w.z / (w.z + length (w));
}

inline float ggx_G2_G1_vk (const GgxVK& d, Vec3 wi, Vec3 wo)
{
#pragma clang fp contract(off)
    wi            = mk (wi.x * d.ax, wi.y * d.ay, wi.z);
    wo            = mk (wo.x * d.ax, wo.y * d.ay, wo.z);
    const float nl = length (wi);
    const float nv = length (wo);
    return wi.z * (wo.z + nv) / (wo.z * nl + wi.z * nv);
}

/// `GGXDist::D_refl_D` -- the bounded-VNDF factor of Eto & Tokuyoshi, which is
/// also the pdf of `sample_for_refl` (microfacet_tools_impl.h:97-111).
inline float ggx_D_refl_D_vk (const GgxVK& d, const Vec3& wo, const Vec3& m)
{
#pragma clang fp contract(off)
    (void)m;
    const float axl = wo.x * d.ax, ayl = wo.y * d.ay;
    const float len2 = axl * axl + ayl * ayl;
    const float t    = __builtin_sqrtf (len2 + wo.z * wo.z);
    const float a    = vk_clampf (d.ax < d.ay ? d.ax : d.ay, 0.0f, 1.0f);
    const float s    = 1.0f + __builtin_sqrtf (wo.x * wo.x + wo.y * wo.y);
    const float a2 = a * a, s2 = s * s;
    const float k = (1.0f - a2) * s2 / (s2 + a2 * wo.z * wo.z);
    return 2.0f * wo.z / (k * wo.z + t);
}

inline Vec3 ggx_sample_for_refl_vk (const GgxVK& d, const Vec3& wo, float randu,
                                    float randv)
{
#pragma clang fp contract(off)
    const Vec3 i_std = normalize (mk (wo.x * d.ax, wo.y * d.ay, wo.z));
    const float phi  = 6.28318548f * randu;
    const float a    = vk_clampf (d.ax < d.ay ? d.ax : d.ay, 0.0f, 1.0f);
    const float s    = 1.0f + __builtin_sqrtf (wo.x * wo.x + wo.y * wo.y);
    const float a2 = a * a, s2 = s * s;
    const float k = (1.0f - a2) * s2 / (s2 + a2 * wo.z * wo.z);
    const float b = k * i_std.z;
    const float z = (1.0f - randv) * (1.0f + b) - b;
    const float sinTheta
        = __builtin_sqrtf (vk_clampf (1.0f - z * z, 0.0f, 1.0f));
    // BSDLConfig::Fast::cosf/sinf are std::cos/std::sin (double) on the CPU;
    // the float forms differ by ~1 ulp, which only matters as a mip-level
    // wobble in the reflected environment lookup.
    const Vec3 o_std = mk (sinTheta * __builtin_cosf (phi),
                           sinTheta * __builtin_sinf (phi), z);
    const Vec3 m_std = add (i_std, o_std);
    return normalize (mk (m_std.x * d.ax, m_std.y * d.ay, m_std.z));
}

/// `ConductorFresnel::eval` (bsdf_conductor_impl.h:19-42), one channel: the
/// Fresnel term of a conductor with complex index `n - i*k`, for the angle
/// between the view direction and the microfacet normal.
inline float conductor_fresnel_ch (float cos_theta, float n, float k)
{
#pragma clang fp contract(off)
    const float FLT_MIN_ = 1.17549435e-38f;
    cos_theta            = vk_clampf (cos_theta, 0.0f, 1.0f);
    const float ct2 = cos_theta * cos_theta;
    const float st2 = 1.0f - ct2;
    const float n2 = n * n, k2 = k * k;
    const float t0     = n2 - k2 - st2;
    const float a2b2   = __builtin_sqrtf (t0 * t0 + 4.0f * n2 * k2);
    const float t1     = a2b2 + ct2;
    const float a      = __builtin_sqrtf (0.5f * (a2b2 + t0));
    const float t2     = (2.0f * cos_theta) * a;
    float den          = t1 + t2;
    den                = den > FLT_MIN_ ? den : FLT_MIN_;
    const float rs     = (t1 - t2) / den;
    const float t3     = ct2 * a2b2 + st2 * st2;
    const float t4     = t2 * st2;
    float den2         = t3 + t4;
    den2               = den2 > FLT_MIN_ ? den2 : FLT_MIN_;
    const float rp     = rs * (t3 - t4) / den2;
    return vk_clampf (0.5f * (rp + rs), 0.0f, 2.0f);
}

inline Vec3 conductor_fresnel_vk (float cos_theta, const Vec3& ior,
                                  const Vec3& ext)
{
    return mk (conductor_fresnel_ch (cos_theta, ior.x, ext.x),
               conductor_fresnel_ch (cos_theta, ior.y, ext.y),
               conductor_fresnel_ch (cos_theta, ior.z, ext.z));
}

/// `ConductorFresnel::avg` (bsdf_conductor_impl.h:62-76): the cosine-weighted
/// average Fresnel, a two-variable fit of (ior, extinction).
inline Vec3 conductor_avg_vk (const Vec3& ior, const Vec3& ext)
{
#pragma clang fp contract(off)
    const float a = -0.32775145f, b = 0.18346033f, c = 0.61146583f,
                dd = -0.07785134f;
    float r[3];
    r[0] = a + b * ior.x + c * ext.x + dd * ior.x * ext.x;
    r[1] = a + b * ior.y + c * ext.y + dd * ior.y * ext.y;
    r[2] = a + b * ior.z + c * ext.z + dd * ior.z * ext.z;
    return mk (vk_clampf (r[0] / (1.0f + r[0]), 0.0f, 1.0f),
               vk_clampf (r[1] / (1.0f + r[1]), 0.0f, 1.0f),
               vk_clampf (r[2] / (1.0f + r[2]), 0.0f, 1.0f));
}

/// `TabulatedEnergyCurve<MiniMicrofacetGGX>::Emiss_eval` (microfacet_tools_impl.h
/// :113-210): linear in roughness between the 16 rows, and linear in cosine
/// over the table's own non-uniform cosine spacing (`get_cosine(i)` = (i/15)^2,
/// floored at 1e-6).
inline float mx_emiss_vk (VK_GLOBAL const FrameParams* fp, float roughness, float c)
{
#pragma clang fp contract(off)
    const int Nc = 16;
    float rf     = roughness * 15.0f;
    int ra       = (int)rf;
    ra           = ra < 0 ? 0 : (ra > 15 ? 15 : ra);
    int rb       = ra + 1 < 15 ? ra + 1 : 15;
    rf -= (float)ra;
    if (c < 0.0f)
        c = 0.0f;
    float cos0 = 1e-6f;
    if (c <= cos0)
        return fp->mx_energy[ra * Nc] * (1.0f - rf)
               + fp->mx_energy[rb * Nc] * rf;
    for (int i = 1; i < Nc; ++i) {
        const float q   = (float)i * (1.0f / 15.0f);
        const float cos1 = bmaxf (q * q, 1e-6f);
        if (c < cos1) {
            const float t = (c - cos0) / (cos1 - cos0);
            const float ea = fp->mx_energy[ra * Nc + i - 1];
            const float eb = fp->mx_energy[rb * Nc + i - 1];
            const float ec = fp->mx_energy[ra * Nc + i];
            const float ed = fp->mx_energy[rb * Nc + i];
            return (ea + (ec - ea) * t) + ((eb + (ed - eb) * t)
                                          - (ea + (ec - ea) * t)) * rf;
        }
        cos0 = cos1;
    }
    return fp->mx_energy[ra * Nc + Nc - 1] * (1.0f - rf)
           + fp->mx_energy[rb * Nc + Nc - 1] * rf;
}

/// BSDL's `Frame(Z, X)` (tools.h): a right-handed basis with Z along the lobe
/// normal and X as close to the given tangent as orthogonality allows.  It is
/// *not* `pixar_frame`: the conductor is the one family whose data carries an
/// explicit tangent, and the CPU orients the GGX ellipse in that basis.
inline void mx_conductor_frame (const Vec3& N, const Vec3& U, Vec3& X, Vec3& Y)
{
    Vec3 nU = normalize (U);
    float mx = __builtin_fabsf (U.x), my = __builtin_fabsf (U.y),
          mz = __builtin_fabsf (U.z);
    float m = mx > my ? mx : my;
    m       = m > mz ? m : mz;
    if (m < 1e-4f || __builtin_fabsf (dot (N, nU)) > 0.999f) {
        // Frame::ortho_build (Duff et al., tools.h)
        const float s = __builtin_copysignf (1.0f, N.z);
        const float a = -1.0f / (s + N.z);
        const float b = N.x * N.y * a;
        X = mk (1.0f + s * N.x * N.x * a, s * b, -s * N.x);
        Y = mk (b, s + N.y * N.y * a, -N.y);
    } else {
        Y = normalize (cross (N, U));
        X = cross (Y, N);
    }
}

/// `eval_turquin_microms_reflection` (microfacet_tools_impl.h:341-372), the
/// multiple-scattering compensated GGX reflection lobe.
inline void mx_conductor_eval_vk (VK_GLOBAL const FrameParams* fp,
                                  const ClosureEntryVK& p, const Vec3& wo,
                                  const Vec3& wi, Vec3& weight, float& pdf,
                                  float path_rough)
{
#pragma clang fp contract(off)
    weight = mk (0.0f, 0.0f, 0.0f);
    pdf    = 0.0f;
    const Vec3 N = visible_normal_vk (wo, p.N);
    Vec3 X, Y;
    mx_conductor_frame (N, p.U, X, Y);
    const Vec3 woL = mk (dot (wo, X), dot (wo, Y), dot (wo, N));
    const Vec3 wiL = mk (dot (wi, X), dot (wi, Y), dot (wi, N));
    if (!(woL.z > 0.0f) || !(wiL.z > 0.0f))
        return;
    const GgxVK d = ggx_make (p.xalpha, p.yalpha, path_rough);
    const Vec3 mh = normalize (add (woL, wiL));
    const float cosMO = dot (mh, woL);
    const float D     = ggx_D_vk (d, mh);
    const float DrD   = ggx_D_refl_D_vk (d, woL, mh);
    const float D_refl = DrD * D;
    const float G1     = ggx_G1_vk (d, woL);
    pdf                = D_refl / (4.0f * woL.z);
    const float out    = ggx_G2_G1_vk (d, wiL, woL) * G1 / DrD;
    const Vec3 F       = conductor_fresnel_vk (cosMO, p.ior, p.ext);
    // Turquin's "Practical multiple scattering compensation", eq. 16: the
    // single-scatter lobe plus the energy the microfacets re-scatter, scaled by
    // the tabulated multiple-scattering energy.
    const float E_ms = mx_emiss_vk (fp, d.roughness, woL.z);
    const float msf  = E_ms / bmaxf (0.01f, 1.0f - E_ms);
    weight = mul (mulv (F, add (mk (1.0f, 1.0f, 1.0f), mul (F, msf))), out);
}

/// `sample_turquin_microms_reflection`: draw a micro normal from the bounded
/// VNDF, reflect, then evaluate there -- which is why the sampled weight is the
/// full BRDF value rather than the albedo.
inline void mx_conductor_sample_vk (VK_GLOBAL const FrameParams* fp,
                                    const ClosureEntryVK& p, const Vec3& wo,
                                    float rx, float ry, Vec3& wi, Vec3& weight,
                                    float& pdf, float& lobe_rough,
                                    float path_rough)
{
#pragma clang fp contract(off)
    weight     = mk (0.0f, 0.0f, 0.0f);
    pdf        = 0.0f;
    lobe_rough = 0.0f;
    wi         = mul (wo, -1.0f);
    const Vec3 N = visible_normal_vk (wo, p.N);
    Vec3 X, Y;
    mx_conductor_frame (N, p.U, X, Y);
    const Vec3 woL = mk (dot (wo, X), dot (wo, Y), dot (wo, N));
    if (!(woL.z > 0.0f))
        return;
    const GgxVK d = ggx_make (p.xalpha, p.yalpha, path_rough);
    // GGXDist::roughness() is the max alpha, and that is what the CPU tracer
    // carries to the next bounce as `path_roughness`
    // (microfacet_tools_impl.h:224 -> Ray::roughness).
    lobe_rough    = d.ax > d.ay ? d.ax : d.ay;
    const Vec3 m  = ggx_sample_for_refl_vk (d, woL, rx, ry);
    if (!(dot (m, woL) > 0.0f))
        return;
    const Vec3 wiL = sub (mul (m, 2.0f * dot (m, woL)), woL);
    if (!(wiL.z > 0.0f))
        return;
    wi = add (add (mul (X, wiL.x), mul (Y, wiL.y)), mul (N, wiL.z));
    mx_conductor_eval_vk (fp, p, wo, wi, weight, pdf, path_rough);
}

// ---------------------------------------------------------------------------
// MaterialX dielectric (`dielectric_bsdf`), device side, reflection-only
// ---------------------------------------------------------------------------
//
// testrender turns this closure into BSDL's `mtx::DielectricLobe`
// (shading.cpp:106).  With `Ct == 0` the lobe sets `dorefr = false` and reduces
// to a GGX microfacet reflection whose Fresnel term is the ordinary scalar
// dielectric one,
// compensated for multiple scattering with the *same* Turquin scheme the
// conductor uses (`eval_turquin_microms_reflection`,
// microfacet_tools_impl.h:341-372) driven by the *same* mini-GGX energy table
// (bsdf_dielectric_impl.h:74-78).  Only the Fresnel term and the tint differ.
//
// A non-black `Ct` would add refraction; those components keep the old
// behaviour (a cosine-hemisphere stand-in) rather than silently dropping the
// transmitted half.

/// `DielectricFresnel::DielectricFresnel` (bsdf_dielectric_impl.h:21-28): the
/// backside inverts first, then the IOR is clamped to [1/5, 1/1.001] or
/// [1.001, 5] on the way it faces.
inline float dielec_eta (float eta, int backside)
{
    if (backside)
        eta = 1.0f / eta;
    return eta >= 1.0f ? vk_clampf (eta, 1.001f, 5.0f)
                       : vk_clampf (eta, 1.0f / 5.0f, 1.0f / 1.001f);
}

/// `DielectricFresnel::eval` (bsdf_dielectric_impl.h:30-42): scalar, and `1.0`
/// past total internal reflection where the lobe has no refracted component.
inline float dielec_fresnel (float c, float eta)
{
#pragma clang fp contract(off)
    float g = (eta - 1.0f) * (eta + 1.0f) + c * c;
    if (g > 0.0f) {
        g           = __builtin_sqrtf (g);
        const float A = (g - c) / (g + c);
        const float B = (c * (g + c) - 1.0f) / (c * (g - c) + 1.0f);
        return 0.5f * A * A * (1.0f + B * B);
    }
    return 1.0f;
}


/// `DielectricFresnel::table_index()` (bsdf_dielectric_impl.h:53-64): the IOR
/// mapped onto [0,1] by its squared position in [IOR_MIN, IOR_MAX], with the
/// reciprocal taken on the side the eta faces away from.
inline float dielec_table_index (float eta)
{
#pragma clang fp contract(off)
    const float IOR_MIN = 1.001f, IOR_MAX = 5.0f;
    const float feta    = eta;
    const float seta = vk_clampf (feta < 1.0f ? 1.0f / feta : feta, IOR_MIN,
                                  IOR_MAX);
    const float x = (seta - IOR_MIN) * (1.0f / (IOR_MAX - IOR_MIN));
    return __builtin_sqrtf (vk_clampf (x, 0.0f, 1.0f));
}

/// One entry of the dielectric energy tables.  `sel` picks the table: 0 is
/// `DielectricReflFront` (reflection-only lobes), 1 `DielectricBothFront` and 2
/// `DielectricBothBack` (transmissive ones, per side of the surface).  A
/// straight-line pick of the *value* rather than of a pointer keeps clspv from
/// emitting the Function pointer arithmetic Intel's compiler aborts on.
inline float mx_diel_tbl_vk (VK_GLOBAL const FrameParams* fp, int sel, int i)
{
    if (sel == 1)
        return fp->mx_dielec_bothfront[i];
    if (sel == 2)
        return fp->mx_dielec_bothback[i];
    return fp->mx_dielec_energy[i];
}


/// One (fresnel row, roughness row) of a dielectric energy table, sampled at
/// cosine `c` over the table's own cosine spacing -- the same interpolation
/// `mx_emiss_vk` does, one row at a time.
inline float mx_diel_row_vk (VK_GLOBAL const FrameParams* fp, int sel, int frow,
                             int rrow, float c)
{
#pragma clang fp contract(off)
    const int Nc   = 16;
    const int base = (frow * 16 + rrow) * Nc;
    if (c <= 1e-6f)
        return mx_diel_tbl_vk (fp, sel, base);
    float cos0 = 1e-6f;
    for (int i = 1; i < Nc; ++i) {
        const float cos1 = bmaxf ((float)i * (1.0f / 15.0f), 1e-6f);
        if (c < cos1) {
            const float t = (c - cos0) / (cos1 - cos0);
            const float a = mx_diel_tbl_vk (fp, sel, base + i - 1);
            const float b = mx_diel_tbl_vk (fp, sel, base + i);
            return a + (b - a) * t;
        }
        cos0 = cos1;
    }
    return mx_diel_tbl_vk (fp, sel, base + Nc - 1);
}


/// `TabulatedEnergyCurve<...>::Emiss_eval` (microfacet_tools_impl.h:113-210)
/// with the tables' 32 fresnel rows and 16 roughness rows: bilinear in
/// (fresnel index, roughness), then in cosine.
inline float mx_emiss_diel_vk (VK_GLOBAL const FrameParams* fp, int sel,
                               float roughness, float fresnel_index, float c)
{
#pragma clang fp contract(off)
    float rf = roughness * 15.0f;
    int ra   = (int)rf;
    ra       = ra < 0 ? 0 : (ra > 15 ? 15 : ra);
    int rb   = ra + 1 < 15 ? ra + 1 : 15;
    rf -= (float)ra;
    float ff = vk_clampf (fresnel_index, 0.0f, 1.0f) * 31.0f;
    int fa   = (int)ff;
    fa       = fa < 0 ? 0 : (fa > 31 ? 31 : fa);
    int fb   = fa + 1 < 31 ? fa + 1 : 31;
    ff -= (float)fa;
    const float e00 = mx_diel_row_vk (fp, sel, fa, ra, c);
    const float e01 = mx_diel_row_vk (fp, sel, fa, rb, c);
    const float e10 = mx_diel_row_vk (fp, sel, fb, ra, c);
    const float e11 = mx_diel_row_vk (fp, sel, fb, rb, c);
    const float lo  = e00 + (e01 - e00) * rf;
    const float hi  = e10 + (e11 - e10) * rf;
    return lo + (hi - lo) * ff;
}


/// `DielectricLobe::E_ms` (bsdf_dielectric_impl.h:258-276): the one
/// `albedo_impl()` and `filter_o()` read, which comes from the dielectric's own
/// table and is indexed by the Fresnel term's IOR -- and so depends on which
/// side of the surface the ray is on.  The lobe's *other* E_ms, the one
/// `DielectricBSDF`'s eval/sample multiply in, is the mini-GGX table with
/// fresnel row zero (bsdf_dielectric_impl.h:74-78), which
/// `mx_dielectric_eval_vk` reads from `fp->mx_energy`.  Same roughness and
/// anisotropy parameterisation as that one.
///
/// `eta` is the *resolved* IOR (`micro_eta_vk`), i.e. already clamped to the
/// side the ray is on and, for a generalized Schlick lobe, already derived
/// from its F0.
inline float dielec_lobe_E_ms (VK_GLOBAL const FrameParams* fp, const Vec3& N,
                               const Vec3& wo, float xalpha, float yalpha,
                               float eta, float path_rough)
{
#pragma clang fp contract(off)
    const GgxVK d     = ggx_make (xalpha, yalpha, path_rough);
    const float cosNO = dot (N, wo);
    const float fidx  = dielec_table_index (eta);
    return mx_emiss_diel_vk (fp, 0, d.roughness, fidx,
                             cosNO > 0.0f ? cosNO : 0.0f);
}

/// The IOR a MaterialX microfacet-family lobe is built with: the dielectric's
/// own `IOR`, or -- for `generalized_schlick_bsdf`, which carries no IOR -- the
/// physical IOR `SchlickLobe` synthesises from F0 with the inverse Schlick
/// approximation (`bsdf_schlick_impl.h:64-68`), which the base
/// `DielectricFresnel` then clamps exactly like any dielectric's.
inline float micro_eta_from (int id, float eta, const Vec3& F0, int backside)
{
    if (id == MX_SCHLICK_ID_VK) {
        float avg = (F0.x + F0.y + F0.z) * (1.0f / 3.0f);
        avg       = vk_clampf (avg, 0.0f, 0.99f);
        const float s = __builtin_sqrtf (avg);
        return dielec_eta ((1.0f + s) / (1.0f - s), backside);
    }
    return dielec_eta (eta, backside);
}

inline float micro_eta_vk (const ClosureEntryVK& p)
{
    return micro_eta_from (p.id, p.eta, p.ior, p.backside);
}

/// The Fresnel term at cosine `c`, one channel for a dielectric and the full
/// colour (F0/F90 per channel) for a generalized Schlick lobe.
///
/// `SchlickFresnel::eval` (bsdf_schlick_impl.h:28-35): past the critical angle
/// the term is 1 (no refracted component), otherwise
/// `LERP(pow(1 - c, exponent), F0, F90)` -- with F0/F90 clamped to [0,1] by the
/// constructor and the LERP weight clamped by BSDL's own `LERP`.
inline Vec3 micro_fresnel_vk (const ClosureEntryVK& p, float c, float eta)
{
#pragma clang fp contract(off)
    if (p.id == MX_SCHLICK_ID_VK) {
        c = vk_clampf (c, 0.0f, 1.0f);
        const float tir = eta >= 1.0f ? 0.0f
                                     : __builtin_sqrtf (bmaxf (1.0f - eta * eta,
                                                               0.0f));
        if (c < tir)
            return mk (1.0f, 1.0f, 1.0f);
        const float x = vk_clampf (__builtin_powf (1.0f - c, p.exponent), 0.0f,
                                   1.0f);
        return mk (p.ior.x + (p.ext.x - p.ior.x) * x,
                   p.ior.y + (p.ext.y - p.ior.y) * x,
                   p.ior.z + (p.ext.z - p.ior.z) * x);
    }
    const float f = dielec_fresnel (c, eta);
    return mk (f, f, f);
}

/// `DielectricBSDF::reflection_probability` (bsdf_dielectric_impl.h:111-118):
/// the mean of the (negative-clipped) colour Fresnel.  A scalar dielectric
/// Fresnel is the same in every channel, so the mean is that value and the
/// subject survives the divide by replacing it.
inline float micro_prob_vk (const ClosureEntryVK& p, const Vec3& F)
{
    if (p.id == MX_SCHLICK_ID_VK)
        return (bmaxf (F.x, 0.0f) + bmaxf (F.y, 0.0f) + bmaxf (F.z, 0.0f))
               * (1.0f / 3.0f);
    return F.x;
}

/// `DielectricLobe::eval_impl` for both flavours.
///
/// Without a transmission tint the lobe is the Turquin multiple-scattering
/// reflection the conductor also uses, with a scalar Fresnel (`eval_turquin`
/// `_microms_reflection`, microfacet_tools_impl.h:341-372).
///
/// With one (`dorefr`), `DielectricBSDF::eval` (bsdf_dielectric_impl.h:120-189)
/// is a *two-lobe* GGX mixture that does not use Turquin at all: each
/// half (reflection for `wi.z > 0`, refraction for `wi.z < 0`) is the plain
/// microfacet lobe with the bounded-VNDF density of Eto & Tokuyoshi, weighted
/// by the Fresnel and by its complementary probability, and the whole result
/// renormalised by `1/max(0.01, 1 - E_ms)` out of the both-side table.
inline void mx_dielectric_eval_vk (VK_GLOBAL const FrameParams* fp,
                                   const ClosureEntryVK& p, const Vec3& wo,
                                   const Vec3& wi, Vec3& weight, float& pdf,
                                   float path_rough)
{
#pragma clang fp contract(off)
    weight = mk (0.0f, 0.0f, 0.0f);
    pdf    = 0.0f;
    const Vec3 N = visible_normal_vk (wo, p.N);
    Vec3 X, Y;
    mx_conductor_frame (N, p.U, X, Y);
    const Vec3 woL = mk (dot (wo, X), dot (wo, Y), dot (wo, N));
    const Vec3 wiL = mk (dot (wi, X), dot (wi, Y), dot (wi, N));
    if (!(woL.z > 0.0f))
        return;
    const float eta   = micro_eta_vk (p);
    const GgxVK d     = ggx_make (p.xalpha, p.yalpha, path_rough);
    const int dorefl = (p.refl_tint.x > 0.0f || p.refl_tint.y > 0.0f
                        || p.refl_tint.z > 0.0f)
                           ? 1
                           : 0;
    const int dorefr = (p.refr_tint.x > 0.0f || p.refr_tint.y > 0.0f
                        || p.refr_tint.z > 0.0f)
                           ? 1
                           : 0;
    if (!dorefl && !dorefr)
        return;
    if (!dorefr) {
        if (!(wiL.z > 0.0f))
            return;
        const Vec3 mh      = normalize (add (woL, wiL));
        const float cosMO  = dot (mh, woL);
        const float D      = ggx_D_vk (d, mh);
        const float DrD    = ggx_D_refl_D_vk (d, woL, mh);
        const float D_refl = DrD * D;
        const float G1     = ggx_G1_vk (d, woL);
        pdf                = D_refl / (4.0f * woL.z);
        const float out    = ggx_G2_G1_vk (d, wiL, woL) * G1 / DrD;
        const float E_ms   = mx_emiss_vk (fp, d.roughness, woL.z);
        const float msf    = E_ms / bmaxf (0.01f, 1.0f - E_ms);
        // Turquin eq. 16, then the dielectric tint (get_tint(wi.z) = refl_tint
        // for a reflected direction).  A generalized Schlick lobe is the same
        // body with the colour Fresnel, which is why it rides on this branch
        // whenever it carries no transmission tint.
        if (p.id == MX_SCHLICK_ID_VK) {
            const Vec3 Fv = micro_fresnel_vk (p, cosMO, eta);
            const Vec3 ms = add (mk (1.0f, 1.0f, 1.0f), mul (Fv, msf));
            weight        = mulv (p.refl_tint, mulv (mulv (Fv, ms),
                                                     mk (out, out, out)));
        } else {
            const float F    = dielec_fresnel (cosMO, eta);
            const float lobe = F * (1.0f + F * msf) * out;
            weight           = mul (p.refl_tint, lobe);
        }
        return;
    }
    // The transmissive lobe renormalises the *combined* hemispherical energy.
    const float fidx = dielec_table_index (eta);
    const float E_ms = mx_emiss_diel_vk (fp, p.backside ? 2 : 1, d.roughness,
                                         fidx, woL.z);
    const float comp = 1.0f / bmaxf (0.01f, 1.0f - E_ms);
    if (wiL.z > 0.0f) {
        if (!dorefl)
            return;
        const Vec3 mh      = normalize (add (woL, wiL));
        const float cosMO  = dot (mh, woL);
        if (!(cosMO > 0.0f))
            return;
        const float D      = ggx_D_vk (d, mh);
        const float DrD    = ggx_D_refl_D_vk (d, woL, mh);
        const float D_refl = DrD * D;
        const float G1     = ggx_G1_vk (d, woL);
        if (p.id == MX_SCHLICK_ID_VK) {
            // `out = F * (G2_G1 * G1 / (D_refl_D * P))` with a *colour* F and a
            // scalar P: the two no longer cancel, so the divide stays.
            const Vec3 Fv = micro_fresnel_vk (p, cosMO, eta);
            const float P = micro_prob_vk (p, Fv);
            if (!(P > 0.0f))
                return;
            pdf            = D_refl / (4.0f * woL.z) * P;
            const float gq = ggx_G2_G1_vk (d, wiL, woL) * G1 / (DrD * P);
            weight         = mul (mulv (p.refl_tint, mul (Fv, gq)), comp);
            return;
        }
        const float F = dielec_fresnel (cosMO, eta);
        const float P = F;  // reflection_probability: the tint-free Fresnel
        if (!(P > 0.0f))
            return;
        pdf = D_refl / (4.0f * woL.z) * P;
        // `out = F * (G2_G1 * G1 / (D_refl_D * P))` -- with `P == F` the
        // Fresnel the lobe multiplies in and the probability it divides by
        // cancel.
        const float out = F * (ggx_G2_G1_vk (d, wiL, woL) * G1 / (DrD * P));
        weight          = mul (p.refl_tint, out * comp);
    } else if (wiL.z < 0.0f) {
        if (!dorefr)
            return;
        // Flip the half-vector to the side the *incident* direction faces.
        Vec3 Ht = normalize (add (mul (wiL, eta), woL));
        if (eta > 1.0f)
            Ht = mul (Ht, -1.0f);
        const float cosHO = dot (Ht, woL);
        const float cosHI = dot (Ht, wiL);
        if (!(cosHO > 0.0f) || cosHI >= 0.0f)
            return;
        const int schlick = p.id == MX_SCHLICK_ID_VK;
        const Vec3 Fv     = micro_fresnel_vk (p, cosHO, eta);
        const Vec3 Ft     = sub (mk (1.0f, 1.0f, 1.0f), Fv);
        const float Pt    = 1.0f - micro_prob_vk (p, Fv);
        if (!(Ht.z > 0.0f) || !(Pt > 0.0f))
            return;
        const float D  = ggx_D_vk (d, Ht);
        const float G1 = ggx_G1_vk (d, woL);
        const float de = cosHI * eta + cosHO;
        const float J  = (-cosHI * cosHO * (eta * eta)) / (woL.z * de * de);
        const float DrD    = ggx_D_refl_D_vk (d, woL, Ht);
        const float D_refl = DrD * D;
        pdf                = D_refl * J * Pt;
        const float g2 = ggx_G2_G1_vk (d, mk (wiL.x, wiL.y, -wiL.z), woL) * G1
                         / (DrD * Pt);
        if (schlick)
            weight = mul (mulv (p.refr_tint, mul (Ft, g2)), comp);
        else {
            const float out = Ft.x * g2;
            weight          = mul (p.refr_tint, out * comp);
        }
    }
}

/// `DielectricLobe::sample_impl` for both flavours: `DielectricBSDF::sample`
/// draws a bounded-VNDF micro normal, then chooses between the reflection and
/// the refraction half with `randw < P` (bsdf_dielectric_impl.h:191-218).
inline void mx_dielectric_sample_vk (VK_GLOBAL const FrameParams* fp,
                                     const ClosureEntryVK& p, const Vec3& wo,
                                     float rx, float ry, float rz, Vec3& wi,
                                     Vec3& weight, float& pdf,
                                     float& lobe_rough, float path_rough)
{
#pragma clang fp contract(off)
    weight     = mk (0.0f, 0.0f, 0.0f);
    pdf        = 0.0f;
    lobe_rough = 0.0f;
    wi         = mul (wo, -1.0f);
    const Vec3 N = visible_normal_vk (wo, p.N);
    Vec3 X, Y;
    mx_conductor_frame (N, p.U, X, Y);
    const Vec3 woL = mk (dot (wo, X), dot (wo, Y), dot (wo, N));
    if (!(woL.z > 0.0f))
        return;
    const GgxVK d = ggx_make (p.xalpha, p.yalpha, path_rough);
    // `DielectricLobe::sample_impl` reports `Base::roughness()`, which the
    // constructor set to the *regularised scalar* roughness -- not the squared
    // alpha `GGXDist::roughness()` hands back for the plain microfacet lobe.
    lobe_rough    = d.roughness;
    const float eta   = micro_eta_vk (p);
    const int dorefl = (p.refl_tint.x > 0.0f || p.refl_tint.y > 0.0f
                        || p.refl_tint.z > 0.0f)
                           ? 1
                           : 0;
    const int dorefr = (p.refr_tint.x > 0.0f || p.refr_tint.y > 0.0f
                        || p.refr_tint.z > 0.0f)
                           ? 1
                           : 0;
    if (!dorefl && !dorefr)
        return;
    const Vec3 m      = ggx_sample_for_refl_vk (d, woL, rx, ry);
    const float cosMO = dot (m, woL);
    if (!(cosMO > 0.0f))
        return;
    Vec3 dirL;
    int did_refl = 1;
    if (!dorefr) {
        dirL = sub (mul (m, 2.0f * cosMO), woL);
    } else {
        // `reflection_probability(fresnel.eval(cosMO))`: the mean of the colour
        // Fresnel for a generalized Schlick lobe, the scalar itself otherwise.
        const float P = micro_prob_vk (p, micro_fresnel_vk (p, cosMO, eta));
        did_refl      = rz < P;
        if (did_refl) {
            dirL = sub (mul (m, 2.0f * cosMO), woL);
        } else {
            // `BSDL::refract` (tools.h:301-335) with `wo.z > 0` and `m.z > 0`,
            // i.e. the "outside, going in" case: `neta = 1/eta`, and past
            // total internal reflection the helper returns a zero vector,
            // which the direction test below rejects.
            const float neta = 1.0f / eta;
            const float arg  = 1.0f - (neta * neta * (1.0f - cosMO * cosMO));
            if (!(arg >= 0.0f))
                return;
            const float nK = neta * cosMO - __builtin_sqrtf (arg);
            dirL = normalize (add (mul (woL, -neta), mul (m, nK)));
        }
    }
    if ((did_refl && !(dirL.z > 0.0f)) || (!did_refl && dirL.z >= 0.0f))
        return;
    wi = add (add (mul (X, dirL.x), mul (Y, dirL.y)), mul (N, dirL.z));
    mx_dielectric_eval_vk (fp, p, wo, wi, weight, pdf, path_rough);
}

/// Scene::sample() from raytracer.h, device side: the Heitz low-distortion
/// triangle/square map, then the solid-angle pdf of the resulting direction.
/// The sample point is expressed in barycentrics (u,v) so the light shader can
/// be given the same surface point the CPU gives it.
struct LightSampleVK {
    Vec3 dir;
    float dist;
    float pdf;
    float u, v;
};

inline LightSampleVK light_sample(const SceneView& s, int primID,
                                  const Vec3& x, float xi, float yi)
{
    if (yi > xi) {
        xi *= 0.5f;
        yi -= xi;
    } else {
        yi *= 0.5f;
        xi -= yi;
    }
    TriangleIndices ti = load_tri(&s.tris[primID]);
    const Vec3 va      = load_vec(&s.verts[ti.a]);
    const Vec3 vb      = load_vec(&s.verts[ti.b]);
    const Vec3 vc      = load_vec(&s.verts[ti.c]);
    Vec3 n             = cross(sub(va, vb), sub(va, vc));

    Vec3 l = sub(add(add(mul(va, 1.0f - xi - yi), mul(vb, xi)), mul(vc, yi)), x);
    float d2 = dot(l, l);
    Vec3 dir = normalize(l);
    // length of n is twice the area
    float pdf = d2 / (0.5f * __builtin_fabsf(dot(dir, n)));

    LightSampleVK out;
    out.dir  = dir;
    out.dist = __builtin_sqrtf(d2);
    out.pdf  = pdf;
    out.u    = xi;
    out.v    = yi;
    return out;
}

/// Scene::shapepdf(): solid-angle pdf of direction `p` seen from `x`, used for
/// the MIS weight on self-emission.
inline float shape_pdf(const SceneView& s, int primID, const Vec3& x,
                       const Vec3& p)
{
    TriangleIndices ti = load_tri(&s.tris[primID]);
    const Vec3 va      = load_vec(&s.verts[ti.a]);
    const Vec3 vb      = load_vec(&s.verts[ti.b]);
    const Vec3 vc      = load_vec(&s.verts[ti.c]);
    Vec3 n             = cross(sub(va, vb), sub(va, vc));

    Vec3 l   = sub(p, x);
    float d2 = dot(l, l);
    Vec3 dir = normalize(l);
    return d2 / (0.5f * __builtin_fabsf(dot(dir, n)));
}


//
// The device runtime allocates closure *components* in the per-invocation arena
// (vulkan_shadeops.cpp) and publishes the root as an offset in `sg.Ci`; every
// component is `{ int id; Vec3 w; }` followed by its parameter block.  For the
// components a testrender scene uses, that is enough to evaluate directly:
//   EMISSION (1)        -> Le = w
//   DIFFUSE  (3)        -> albedo = w, cosine-weighted sampling
//   BACKGROUND (2)      -> Le = w
// ADD/MUL nodes (negative ids) are not representable without pointers in the
// buffer; `osl_mul_closure_color` folds a single component's weight in place,
// so a multiplicative chain still arrives here as one component.

static const int EMISSION_ID_VK   = 1;
static const int BACKGROUND_ID_VK = 2;
static const int DIFFUSE_ID_VK    = 3;
/// `oren_nayar(N, sigma)` is *not* a Lambert lobe with a different colour: its
/// eval depends on both directions, so the accumulated-albedo shortcut shades
/// it as a plain diffuse surface (the roughness only shows up as a slightly
/// different overall level, and the grazing-angle brightening is missing
/// entirely).  testrender does not use the classic four-term formula either --
/// shading.cpp:1498 turns this closure into BSDL's `oren_nayar_diffuse_bsdf`
/// lobe, whose `energy_compensation` flag is off, which leaves the QON model;
/// see `on_eval_vk` below for the exact expression and the CPU/device match.
static const int OREN_NAYAR_ID_VK = 4;
/// `microfacet(dist, N, U, xalpha, yalpha, eta, refract)` is testrender's
/// Masking-Shadowing-Microfacet closure.  `refract` selects the lobe: 0 is the
/// reflection lobe, 1 the transmission lobe, 2 both.  glass is the pair
/// (refract=1, refract=0), which is why two components have to be kept.
static const int MICROFACET_ID_VK = 8;
/// `phong(N, exponent)` is testrender/shading.cpp:320-361: a lobe around the
/// mirror direction with a cosine power falloff.  Its weight is angle
/// dependent (`N.wi * (exponent+2)/(exponent+1)`), so like Ward it cannot be
/// folded into a constant albedo: NEE has to evaluate the real BRDF and the
/// BSDF sample has to come from the lobe itself.
static const int PHONG_ID_VK      = 6;
/// `ward(N, T, ax, ay)` is an anisotropic *glossy* closure: unlike diffuse its
/// weight is angle dependent, so it cannot be folded into a constant albedo --
/// NEE has to evaluate the real BRDF toward the light and the BSDF sample has to
/// come from the Ward lobe itself.
static const int WARD_ID_VK       = 7;
/// testrender/shading.h ClosureIDs.  `reflection(N)` is a perfect mirror and
/// `reflection(N, eta)` adds a Fresnel term; both are a single mirror direction,
/// so no importance sampling is needed to reproduce them.
static const int REFLECTION_ID_VK         = 9;
static const int FRESNEL_REFLECTION_ID_VK = 10;
/// `refraction(N, eta)` bends the ray through the surface and carries the
/// complementary Fresnel term; `transparent()` passes it straight through.  Like
/// the mirrors these are delta closures -- one outgoing direction, infinite pdf.
static const int REFRACTION_ID_VK  = 11;
static const int TRANSPARENT_ID_VK = 12;
/// `mx_transparent` (21) is the MaterialX spelling of the same lobe: the CPU
/// turns it into a `Transparent` as well (shading.cpp:1601-1604).
static const int MX_TRANSPARENT_ID_VK = 21;

/// The SPI thin layer (`thinlayer(N, U, IOR, roughness, anisotropy, thickness,
/// refl_tint, refr_tint, sigma_t)`, shading.cpp:116): a GGX micro-facet over a
/// slab whose reflection and refraction are the geometric series of internal
/// bounces, plus an energy-compensating cosine lobe.  The device models it in
/// full (`thin_eval_vk` / `thin_sample_vk`).
static const int SPI_THINLAYER_ID_VK = 28;

/// The MaterialX closures this kernel does not model: `mx_translucent` (20)
/// and `mx_subsurface` (22).  The CPU builds a real BSDL lobe for each of them;
/// the device flattens them onto the Lambert component instead, which is
/// exactly what the two-slot kernel's accumulated-albedo shortcut did -- and is
/// closer to the truth than dropping them: a family the sampler refuses turns
/// every path on that material into a dead one (a black furnace).
///
/// `mx_burley_diffuse` (16) is no longer in this list: it is modelled properly
/// by `burley_eval_vk`, which is the only way to match the CPU, since Burley's
/// tint lives in the closure parameter block and its eval brightens at grazing
/// angles instead of following Lambert.
///
/// `mx_generalized_schlick` (19) is gone too: it rides on
/// `mx_dielectric_eval_vk`, with `micro_eta_vk` / `micro_fresnel_vk` /
/// `micro_prob_vk` giving it the IOR and colour Fresnel that body needs.
///
/// `spi_thinlayer` (28) is gone for the same reason: `thin_eval_vk` answers for
/// both halves of it and for the cosine lobe the series leaves behind.
///
/// Rewriting the id at flatten time rather than adding a branch to
/// `component_eval` / `lobe_sample_vk` keeps those call sites free of a lobe
/// apiece for the families still unmodelled.
inline bool
closure_is_lambert_fallback_vk (int id)
{
    return id == 20 || id == 22;
}

// ---- compile-time closure sets ---------------------------------------------
//
// Which closure *families* a group's shader can produce.  This is the one
// dimension that lets a lane shed code: `e.id` is a runtime load out of the
// closure pool, so a plain `if (e.id == WARD_ID_VK)` keeps the Ward lobe, the
// cosine sampler and the Fresnel path in every kernel.  The device runtime is
// also force-inlined before clspv (`vulkan_module.cpp` marks every non-kernel
// function `alwaysinline`, because clspv can only attribute a storage-buffer
// pointer while the chain from the kernel argument is still visible), so each
// of those paths is copied once per material kernel and once per call site --
// which is what pushed the microfacet scene past what the driver will build.
//
// A group's set is read off the `closure_component(sg, id, ...)` calls in its
// IR, so a kernel carries only the families its shader can actually emit.
// `CS_ALL` is the fallback: a set that is not one of the instantiations below
// gets the full body, correct but not slimmed.
static const unsigned CS_BG    = osl_vk_abi::kClosureSetBG;
static const unsigned CS_DIFF  = osl_vk_abi::kClosureSetDiff;
static const unsigned CS_WARD  = osl_vk_abi::kClosureSetWard;
static const unsigned CS_MF    = osl_vk_abi::kClosureSetMF;
static const unsigned CS_DELTA = osl_vk_abi::kClosureSetDelta;
static const unsigned CS_PHONG = osl_vk_abi::kClosureSetPhong;
static const unsigned CS_ON    = osl_vk_abi::kClosureSetON;
static const unsigned CS_MXC   = osl_vk_abi::kClosureSetMXC;
static const unsigned CS_MXD   = osl_vk_abi::kClosureSetMXD;
static const unsigned CS_ALL   = osl_vk_abi::kClosureSetAll;

/// testrender/optics.h:13, verbatim.  TIR returns 1, eta == 0 means "no Fresnel".
inline float fresnel_dielectric_vk(float cosi, float eta)
{
    if (eta == 0.0f)
        return 1.0f;
    if (cosi < 0.0f)
        eta = 1.0f / eta;
    float c = __builtin_fabsf(cosi);
    float g = eta * eta - 1.0f + c * c;
    if (g > 0.0f) {
        g       = __builtin_sqrtf(g);
        float A = (g - c) / (g + c);
        float B = (c * (g + c) - 1.0f) / (c * (g - c) + 1.0f);
        return 0.5f * A * A * (1.0f + B * B);
    }
    return 1.0f;
}

struct ClosureComponentVK {
    int id;
    Vec3 w;
};

/// Root component of a closure.  The device module never produces a null
/// closure pointer (vulkan_shadeops.cpp: a black weight allocates a zero-weight
/// component), which is what lets the null tests be folded away -- a pointer
/// comparison would need `CapabilityVariablePointers`.
inline const ClosureComponentVK* closure_root(const void* ci)
{
    return (const ClosureComponentVK*)ci;
}


// An ADD node as vulkan_shadeops.cpp lays it down: same 24-byte header the CPU
// uses, but the two closure fields hold arena *offsets* (a pointer stored in
// memory is the one thing clspv cannot compile).
struct ClosureAddVK {
    int id;
    long long closureA;
    long long closureB;
};

/// The closure pool's start inside a ShadeBlock, mirroring kOffPool in
/// vulkan_shadeops.cpp.  The kernel section below defines its own copy for the
/// frame body, so this one carries a distinct name.
static const long long kOffPoolClosure = 320;

/// Steps a closure-graph walk may take before it is treated as a cycle.
///
/// A material's graph is a shallow tree of composites -- the widest group in
/// the testsuite (`mx-furnace`) nests well under a hundred nodes -- so this is
/// far above anything legitimate and still finite.
static const int kWalkStepLimit = 512;

/// ShadeBlock field that counts the walks which hit `kWalkStepLimit`
/// (osl_vk_abi::kArenaWalkOffset, spelled out here because this translation
/// unit only ever holds a `ShaderGlobals*`).
static const long long kOffWalkCount = 1416;

inline void arena_note_walk(VK_GLOBAL ShaderGlobals* sg)
{
    VK_GLOBAL int* c = (VK_GLOBAL int*)((GlobalPtr)sg + kOffWalkCount);
    *c               = *c + 1;
}

/// Bytes the bump allocator may hand out (vulkan_types.h: kArenaCapacity, i.e.
/// kClosurePoolSize).  Nothing but a node of this pool is addressable through
/// an offset the runtime reads back out of memory.
static const long long kPoolCapacity = 1024;

/// Is `off` an offset this invocation's pool can actually resolve?
///
/// Every closure node the walkers follow is an offset that came out of memory:
/// the shader's `Ci` (`kOffCi`), or a `next` / branch link stored inside another
/// node.  Nothing validates them on the way in, so
/// `sg + kOffPoolClosure + off` with an out-of-range `off` forms a pointer
/// outside this ShadeBlock -- past `groupdata`, past the accounting fields, past
/// the next pixel's block, and for a value large enough, outside the storage
/// buffer.  A dereference there is a GPU page fault, which the driver reports as
/// VK_ERROR_DEVICE_LOST with no address and no shader, so the walk has to stop
/// before it reads: treat it as the same bail-out a cycle produces and count it.
inline bool arena_off_ok(long long off)
{
    return off >= 0 && off < kPoolCapacity;
}


/// Fill one flattened component from its pool node.
///
/// Split out of `collect_closure_entries` so the two slots can be written by
/// straight-line calls: `(n == 0) ? first : second` is a `select` between two
/// distinct objects, and clspv turns that into an `OpSelect` on a Function
/// pointer -- the same `CapabilityVariablePointers` leak the two-slot stack
/// below avoids, and the Intel driver aborts on it when the module is handed
/// to `vkCreateComputePipelines`.
inline __attribute__((always_inline)) void
fill_closure_entry (ClosureEntryVK& e, int id, long long off, const Vec3& w,
                    VK_GLOBAL const unsigned char* node, int backside)
{
    e.id  = id;
    e.off = off;
    e.w   = w;
    e.backside = backside;
    e.N   = mk (0.0f, 0.0f, 0.0f);
    e.U   = mk (0.0f, 0.0f, 0.0f);
    e.eta = 0.0f;
    e.xalpha = 1.0f;
    e.yalpha = 1.0f;
    e.refract = 0;
    e.exponent = 0.0f;
    e.sigma    = 0.0f;
    e.ior      = mk (0.0f, 0.0f, 0.0f);
    e.ext      = mk (0.0f, 0.0f, 0.0f);
    e.refl_tint = mk (0.0f, 0.0f, 0.0f);
    e.refr_tint = mk (0.0f, 0.0f, 0.0f);
    e.albedo_tint = mk (0.0f, 0.0f, 0.0f);
    e.mode     = 0;
    e.thickness   = 0.0f;
    e.prob_clamp  = 0.0f;
    e.aniso       = 0.0f;
    e.sigma_t     = mk (0.0f, 0.0f, 0.0f);
    if (id == FRESNEL_REFLECTION_ID_VK || id == REFRACTION_ID_VK) {
        // ReflectionParams / RefractionParams { Vec3 N; float eta }
        e.N   = load_vec ((GlobalCVec3)(node + 16));
        e.eta = *(VK_GLOBAL const float*)(node + 28);
    } else if (id == MICROFACET_ID_VK) {
        // MicrofacetParams { ustringhash dist; Vec3 N; Vec3 U; float xalpha;
        // float yalpha; float eta; int refract; }: dist is a 64-bit hash, so N
        // starts at +24.
        e.N       = load_vec ((GlobalCVec3)(node + 24));
        e.U       = load_vec ((GlobalCVec3)(node + 36));
        e.xalpha  = *(VK_GLOBAL const float*)(node + 48);
        e.yalpha  = *(VK_GLOBAL const float*)(node + 52);
        e.eta     = *(VK_GLOBAL const float*)(node + 56);
        e.refract = *(VK_GLOBAL const int*)(node + 60);
    } else if (id == REFLECTION_ID_VK) {
        // ReflectionParams { Vec3 N; float eta } -- the plain mirror has no
        // Fresnel term of its own, but the layout is shared, and its albedo
        // hook reads the same field (shading.cpp:1083-1089).
        e.N   = load_vec ((GlobalCVec3)(node + 16));
        e.eta = *(VK_GLOBAL const float*)(node + 28);
    } else if (id == PHONG_ID_VK) {
        // PhongParams { Vec3 N; float exponent } (testrender/shading.h:74).
        e.N        = load_vec ((GlobalCVec3)(node + 16));
        e.exponent = *(VK_GLOBAL const float*)(node + 28);
    } else if (id == OREN_NAYAR_ID_VK) {
        // OrenNayarParams { Vec3 N; float sigma } (shading.h:70) -- the same
        // byte layout as PhongParams above.
        e.N     = load_vec ((GlobalCVec3)(node + 16));
        e.sigma = *(VK_GLOBAL const float*)(node + 28);
    } else if (id == MX_CONDUCTOR_ID_VK) {
        // mtx::ConductorLobe::Data as register_closure lays it out
        // (bsdf_conductor_decl.h:31-43): Vec3 N (16), Vec3 U (28), float
        // roughness_x (40), float roughness_y (44), C3f IOR (48), C3f
        // extinction (60), Stringhash distribution (72), thinfilm fields.
        // Only the GGX path is modelled here, which is what every test
        // scene's `conductor_bsdf(..., "ggx")` asks for.
        e.N      = load_vec ((GlobalCVec3)(node + 16));
        e.U      = load_vec ((GlobalCVec3)(node + 28));
        e.xalpha = *(VK_GLOBAL const float*)(node + 40);
        e.yalpha = *(VK_GLOBAL const float*)(node + 44);
        e.ior    = load_vec ((GlobalCVec3)(node + 48));
        e.ext    = load_vec ((GlobalCVec3)(node + 60));
    } else if (id == MX_DIELECTRIC_ID_VK) {
        // mtx::DielectricLobe::Data (bsdf_dielectric_decl.h:76-88).  Unlike the
        // conductor it derives from LayeredData, so an 8-byte `const void*
        // closure` precedes N: at +16 the node header ends and Data starts,
        // which puts N at +24, U at +36, refl_tint (Cr) at +48, refr_tint (Ct)
        // at +60, roughness_x at +72, roughness_y at +76, IOR at +80 (its
        // Stringhash follows at +88, so the floats above are the whole prefix
        // this kernel needs).
        e.N         = load_vec ((GlobalCVec3)(node + 24));
        e.U         = load_vec ((GlobalCVec3)(node + 36));
        e.refl_tint = load_vec ((GlobalCVec3)(node + 48));
        e.refr_tint = load_vec ((GlobalCVec3)(node + 60));
        e.xalpha    = *(VK_GLOBAL const float*)(node + 72);
        e.yalpha    = *(VK_GLOBAL const float*)(node + 76);
        e.eta       = *(VK_GLOBAL const float*)(node + 80);
    } else if (id == MX_SCHLICK_ID_VK) {
        // mtx::SchlickLobe::Data (bsdf_schlick_decl.h:34-46), a LayeredData
        // like the dielectric's, so N starts at +24: N (24), U (36),
        // refl_tint (Cr, 48), refr_tint (Ct, 60), roughness_x (72),
        // roughness_y (76), F0 (80), F90 (92), exponent (104), distribution
        // (108).
        //
        // `SchlickFresnel`'s constructor clamps both F0 and F90 into [0,1]
        // (bsdf_schlick_impl.h:20-25), so the entry only ever sees clamped
        // values; the IOR the lobe needs is derived from F0 at eval time
        // (`micro_eta_vk`).
        e.N         = load_vec ((GlobalCVec3)(node + 24));
        e.U         = load_vec ((GlobalCVec3)(node + 36));
        e.refl_tint = load_vec ((GlobalCVec3)(node + 48));
        e.refr_tint = load_vec ((GlobalCVec3)(node + 60));
        e.xalpha    = *(VK_GLOBAL const float*)(node + 72);
        e.yalpha    = *(VK_GLOBAL const float*)(node + 76);
        {
            const Vec3 f0 = load_vec ((GlobalCVec3)(node + 80));
            const Vec3 f9 = load_vec ((GlobalCVec3)(node + 92));
            e.ior = mk (vk_clampf (f0.x, 0.0f, 1.0f),
                        vk_clampf (f0.y, 0.0f, 1.0f),
                        vk_clampf (f0.z, 0.0f, 1.0f));
            e.ext = mk (vk_clampf (f9.x, 0.0f, 1.0f),
                        vk_clampf (f9.y, 0.0f, 1.0f),
                        vk_clampf (f9.z, 0.0f, 1.0f));
        }
        e.exponent = *(VK_GLOBAL const float*)(node + 104);
    } else if (id == MX_SHEEN_ID_VK) {
        // mtx::SheenLobe::Data, which derives from LayeredData (a `const void*
        // closure`, bsdf_decl.h:30), so N starts at +24 like the dielectric's:
        // N (24), albedo (36), roughness (48), mode (52), label (56).
        e.N           = load_vec ((GlobalCVec3)(node + 24));
        e.albedo_tint = load_vec ((GlobalCVec3)(node + 36));
        e.xalpha      = *(VK_GLOBAL const float*)(node + 48);
        e.mode        = *(VK_GLOBAL const int*)(node + 52);
    } else if (id == MX_OREN_NAYAR_DIFFUSE_ID_VK) {
        // mtx::OrenNayarDiffuseLobe::Data is *not* a LayeredData
        // (bsdf_oren_nayar_diffuse_decl.h:18-25): N (16), albedo (28),
        // roughness (40), energy_compensation (44), label (48).
        e.N           = load_vec ((GlobalCVec3)(node + 16));
        e.albedo_tint = load_vec ((GlobalCVec3)(node + 28));
        e.xalpha      = *(VK_GLOBAL const float*)(node + 40);
        e.mode        = *(VK_GLOBAL const int*)(node + 44);
    } else if (id == MX_BURLEY_DIFFUSE_ID_VK) {
        // mtx::BurleyDiffuseLobe::Data (bsdf_burley_diffuse_decl.h:17-23) has
        // the same shape as the Oren-Nayar one and is likewise not a
        // LayeredData: N (16), albedo (28), roughness (40), label (44).  The
        // CPU clamps the roughness when it builds the lobe
        // (bsdf_burley_diffuse_impl.h:22), so the F90 term sees the same
        // value on both sides.
        e.N           = load_vec ((GlobalCVec3)(node + 16));
        e.albedo_tint = load_vec ((GlobalCVec3)(node + 28));
        const float r = *(VK_GLOBAL const float*)(node + 40);
        e.xalpha      = r < 0.0f ? 0.0f : (r > 1.0f ? 1.0f : r);
    } else if (id == SPI_THINLAYER_ID_VK) {
        // `spi::ThinLayerLobe::Data` (bsdf_thinlayer_decl.h:115-126), which is
        // *not* a LayeredData (its `Data` is a plain struct), so the parameters
        // start right after the 16-byte component header: Vec3 N (16), Vec3 T
        // (28), float IOR (40), roughness (44), anisotropy (48), thickness
        // (52), prob_clamp (56), C3f refl_tint (60), C3f refr_tint (72),
        // C3f sigma_t (84).  `T` is the side vector the shader passes as `U`
        // and the lobe orients its GGX ellipse on it (`Frame(Z, T)`).
        e.N         = load_vec ((GlobalCVec3)(node + 16));
        e.U         = load_vec ((GlobalCVec3)(node + 28));
        e.eta       = *(VK_GLOBAL const float*)(node + 40);
        e.xalpha    = *(VK_GLOBAL const float*)(node + 44);
        e.aniso     = *(VK_GLOBAL const float*)(node + 48);
        e.thickness = *(VK_GLOBAL const float*)(node + 52);
        e.prob_clamp = *(VK_GLOBAL const float*)(node + 56);
        e.refl_tint = load_vec ((GlobalCVec3)(node + 60));
        e.refr_tint = load_vec ((GlobalCVec3)(node + 72));
        e.sigma_t   = load_vec ((GlobalCVec3)(node + 84));
    }
}


/// Opacity of a layer's top closure, i.e. how much of the light reaching the
/// surface the top reflects or absorbs before it can arrive at the base.
///
/// `evaluate_layer_opacity` (testrender/shading.cpp:1195-1284) sums
/// `branch_weight * w * (1 - filter_o)` over every leaf.  Two families have a
/// `filter_o` this kernel can reproduce: the dielectric (`E_ms * absorption`,
/// bsdf_dielectric_decl.h:149-153, zero once `Ct` makes the lobe transmissive)
/// and the sheen lobe (its `Emiss`, bsdf_sheen_impl.h:38-47).  Every other
/// family is treated as opaque, which is what the CPU's own `default:` case
/// does.
inline Vec3 layer_alpha_vk (VK_GLOBAL ShaderGlobals* sg,
                            VK_GLOBAL const FrameParams* fp, long long root,
                            const Vec3& wo, float path_rough)
{
    Vec3 acc = mk (0.0f, 0.0f, 0.0f);
    if (root < 0)
        return acc;

    long long off0 = 0, off1 = 0;
    Vec3 w0, w1;
    int sp        = 0;
    long long cur = root;
    Vec3 branch   = mk (1.0f, 1.0f, 1.0f);

    for (;;) {
        if (cur >= 0 && !arena_off_ok(cur)) {
            // A link outside the pool: stop before it becomes a pointer (see
            // arena_off_ok()).
            arena_note_walk(sg);
            return acc;
        }
        if (cur >= 0) {
            GlobalCPtr node = (GlobalCPtr)sg + kOffPoolClosure + cur;
            const int id    = *(VK_GLOBAL const int*)node;
            if (id == -2) {  // ADD
                if (sp == 0) {
                    off0 = *(VK_GLOBAL const long long*)(node + 16);
                    w0   = branch;
                } else if (sp == 1) {
                    off1 = *(VK_GLOBAL const long long*)(node + 16);
                    w1   = branch;
                }
                if (sp < 2)
                    ++sp;
                cur = *(VK_GLOBAL const long long*)(node + 8);
                continue;
            }
            if (id == -1) {  // MUL
                branch = mulv (branch, load_vec ((GlobalCVec3)(node + 4)));
                cur    = *(VK_GLOBAL const long long*)(node + 16);
                continue;
            }
            if (id == MX_LAYER_ID_VK) {
                // A nested layer contributes both halves, the base at the
                // layer's own weight -- the same approximation the CPU makes
                // for this case (shading.cpp:1227-1232).
                if (sp == 0) {
                    off0 = *(VK_GLOBAL const long long*)(node + 24);
                    w0   = mulv (branch, load_vec ((GlobalCVec3)(node + 4)));
                } else if (sp == 1) {
                    off1 = *(VK_GLOBAL const long long*)(node + 24);
                    w1   = mulv (branch, load_vec ((GlobalCVec3)(node + 4)));
                }
                if (sp < 2)
                    ++sp;
                cur = *(VK_GLOBAL const long long*)(node + 16);
                continue;
            }
            // A leaf contributes `branch * w * (1 - filter_o)`.  Only the
            // reflection-only dielectric transmits anything here, and its
            // transmittance is the multiple-scattered energy it does not
            // reflect; the transmissive flavour transmits all of it.  Every
            // other closure counts as opaque and contributes its branch
            // weight alone -- note that the CPU does *not* apply `comp->w`
            // for those (shading.cpp:1262-1272), which matters here because
            // the device folds MUL weights into the component.
            Vec3 a = mk (1.0f, 1.0f, 1.0f);
            if (id == MX_DIELECTRIC_ID_VK || id == MX_SCHLICK_ID_VK) {
                const Vec3 ct = load_vec ((GlobalCVec3)(node + 60));
                if (ct.x > 0.0f || ct.y > 0.0f || ct.z > 0.0f) {
                    // A transmissive dielectric has `filter_o = ZERO`
                    // (bsdf_dielectric_decl.h:149-153), and so does a
                    // generalized Schlick lobe with a transmission tint
                    // (bsdf_schlick_decl.h:161-165).
                    a = mk (0.0f, 0.0f, 0.0f);
                } else {
                    const Vec3 N = visible_normal_vk (wo, load_vec ((GlobalCVec3)(node + 24)));
                    // `filter_o` is `E_ms` out of the reflection-front table; a
                    // Schlick lobe reads the *same* table, indexed by the IOR
                    // it synthesised from F0.  `Power(E_ms, 1)` for the
                    // Schlick, `E_ms * absorption` for the dielectric -- the
                    // Schlick carries no absorption parameter.
                    const float eta = micro_eta_from (
                        id, *(VK_GLOBAL const float*)(node + 80),
                        load_vec ((GlobalCVec3)(node + 80)), sg->backfacing);
                    const float opa = 1.0f
                                    - dielec_lobe_E_ms (fp, N,
                                                        wo,
                                                        *(VK_GLOBAL const float*)(node + 72),
                                                        *(VK_GLOBAL const float*)(node + 76),
                                                        eta,
                                                        path_rough);
                    a = mul (load_vec ((GlobalCVec3)(node + 4)), opa);
                }
            } else if (id == MX_SHEEN_ID_VK) {
                // shading.cpp:1262-1268: `branch_weight *= w * (1 - filter_o)`,
                // and a sheen lobe's `filter_o` is its `Emiss`, i.e.
                // `1 - min(albedo(cosNO) * tint.max(), 1)`
                // (bsdf_sheen_impl.h:38-47).  The opacity it contributes is
                // therefore `w * min(albedo_fit * tint.max(), 1)` -- without
                // this branch a sheen top counted as fully opaque, which
                // deleted the whole base of the layer.
                if (sg->backfacing) {
                    a = mk (0.0f, 0.0f, 0.0f);  // `if (is_backfacing) Emiss = 1`
                } else {
                    const Vec3 tint = load_vec ((GlobalCVec3)(node + 36));
                    float mx        = tint.x;
                    if (tint.y > mx)
                        mx = tint.y;
                    if (tint.z > mx)
                        mx = tint.z;
                    const int mode = *(VK_GLOBAL const int*)(node + 52);
                    const float rough_in = *(VK_GLOBAL const float*)(node + 48);
                    const Vec3 N = visible_normal_vk (
                        wo, load_vec ((GlobalCVec3)(node + 24)));
                    float cosNO = dot (N, wo);
                    cosNO = cosNO < 0.0f ? 0.0f : (cosNO > 1.0f ? 1.0f : cosNO);
                    float k = sheen_albedo_vk (sg, fp, mode, cosNO, rough_in,
                                               path_rough)
                              * mx;
                    if (k > 1.0f)
                        k = 1.0f;
                    a = mul (load_vec ((GlobalCVec3)(node + 4)), k);
                }
            } else if (id == REFLECTION_ID_VK
                       || id == FRESNEL_REFLECTION_ID_VK) {
                // shading.cpp:1234-1240: `branch_weight *= w * get_albedo(wo)`,
                // and `Reflection::get_albedo` is the Fresnel term at the raw
                // normal -- or 1 when the lobe faces away
                // (shading.cpp:1083-1089).  Leaving this at "opaque" made a
                // `layer(color*rgb*reflection(...), base)` wipe its base out,
                // which is exactly the outer `layer` of `layer.osl`.
                const Vec3 N = load_vec ((GlobalCVec3)(node + 16));
                float cosNO = dot (N, wo);
                if (cosNO > 0.0f) {
                    const float F
                        = fresnel_dielectric_vk (cosNO, *(VK_GLOBAL const float*)
                                                          (node + 28));
                    a = mul (load_vec ((GlobalCVec3)(node + 4)), F);
                } else {
                    a = load_vec ((GlobalCVec3)(node + 4));
                }
            }
            acc  = add (acc, mulv (branch, a));
            cur  = -1;
        }
        if (sp == 0)
            break;
        --sp;
        if (sp == 0) {
            cur    = off0;
            branch = w0;
        } else {
            cur    = off1;
            branch = w1;
        }
    }
    return mk (vk_clampf (acc.x, 0.0f, 1.0f), vk_clampf (acc.y, 0.0f, 1.0f),
               vk_clampf (acc.z, 0.0f, 1.0f));
}


inline VK_GLOBAL float*
wf_fp(GlobalPtr base, long long off)
{
    return (VK_GLOBAL float*)(base + off);
}

inline VK_GLOBAL int*
wf_ip(GlobalPtr base, long long off)
{
    return (VK_GLOBAL int*)(base + off);
}

inline VK_GLOBAL const int*
wf_icp(GlobalPtr base, long long off)
{
    return (VK_GLOBAL const int*)(base + off);
}


// ---------------------------------------------------------------------------
// Flattened closure components (`kClosureSlots` per pixel, see FrameParams)
//
// testrender flattens a material's `Ci` into a `CompositeBSDF`: up to eight
// weighted lobes, each of which is evaluated, picked by its share of the
// albedo, sampled and MIS-blended with all the others (shading.h:319-437).
// The device stores each lobe in a slot of the frame buffer instead of a local
// array, because a runtime index into private memory is the
// `CapabilityVariablePointers` access chain Intel's compiler aborts on.
//
// A slot is one `ClosureEntryVK` plus the mass `CompositeBSDF::prepare` derives
// from it: `CEF_PICK` is the lobe's entry in `pdfs[]` -- its share of the
// albedo, divided by the total unless the path is past the roulette depth and
// the total is below one, exactly the host's rule at shading.h:343.  The cdf,
// the `1/pdfs[i]` of the sample and the MIS `b` of the eval all read that one
// number, the way the CPU reads its single `pdfs[]` array.  `CEF_ALB` caches
// the component's albedo so `prepare` does not have to re-evaluate the energy
// tables.
enum {
    CEF_W    = 0,   ///< 3 floats: the component weight, MUL folds included
    CEF_N    = 3,   ///< 3 floats: plane normal
    CEF_ETA  = 6,   ///< reflection / refraction IOR
    CEF_U    = 7,   ///< 3 floats: microfacet tangent
    CEF_AX   = 10,  ///< microfacet xalpha / sheen + mx oren-nayar roughness
    CEF_AY   = 11,  ///< microfacet yalpha
    CEF_EXP  = 12,  ///< phong exponent
    CEF_SIG  = 13,  ///< oren_nayar(N, sigma) roughness
    CEF_IOR  = 14,  ///< 3 floats: conductor IOR
    CEF_EXT  = 17,  ///< 3 floats: conductor extinction
    CEF_REFL = 20,  ///< 3 floats: dielectric reflection tint
    CEF_REFR = 23,  ///< 3 floats: dielectric transmission tint
    CEF_TINT = 26,  ///< 3 floats: sheen / mx oren-nayar albedo
    CEF_ALB  = 29,  ///< 3 floats: the component's `get_albedo`
    CEF_PICK = 32,  ///< the lobe's entry in the mixture's `pdfs[]`
    CEF_THK  = 33,  ///< SPI thin layer: slab thickness
    CEF_PCL  = 34,  ///< SPI thin layer: `prob_clamp`
    CEF_ANI  = 35,  ///< SPI thin layer: anisotropy
    CEF_SGT  = 36   ///< 3 floats: SPI thin layer `sigma_t`
};

enum {
    CEI_ID       = 0,
    CEI_REFRACT  = 1,  ///< microfacet refract flag
    CEI_MODE     = 2,  ///< sheen mode / mx oren-nayar energy_compensation
    CEI_BACKSIDE = 3,
    CEI_OFF      = 4   ///< arena offset of the closure node (fits an int)
};

inline VK_GLOBAL float*
ce_fp(GlobalPtr base, VK_GLOBAL const FrameParams* p, unsigned pix, int i)
{
    return wf_fp(base, p->wf_ce_f)
           + ((long long)pix * kClosureSlots + i) * kClosureSlotFloats;
}

inline VK_GLOBAL int*
ce_ip(GlobalPtr base, VK_GLOBAL const FrameParams* p, unsigned pix, int i)
{
    return wf_ip(base, p->wf_ce_i)
           + ((long long)pix * kClosureSlots + i) * kClosureSlotInts;
}

inline void
ce_store(GlobalPtr base, VK_GLOBAL const FrameParams* p, unsigned pix, int i,
         const ClosureEntryVK& e)
{
    VK_GLOBAL float* f = ce_fp(base, p, pix, i);
    VK_GLOBAL int* n   = ce_ip(base, p, pix, i);
    f[CEF_W + 0] = e.w.x;
    f[CEF_W + 1] = e.w.y;
    f[CEF_W + 2] = e.w.z;
    f[CEF_N + 0] = e.N.x;
    f[CEF_N + 1] = e.N.y;
    f[CEF_N + 2] = e.N.z;
    f[CEF_ETA]   = e.eta;
    f[CEF_U + 0] = e.U.x;
    f[CEF_U + 1] = e.U.y;
    f[CEF_U + 2] = e.U.z;
    f[CEF_AX]    = e.xalpha;
    f[CEF_AY]    = e.yalpha;
    f[CEF_EXP]   = e.exponent;
    f[CEF_SIG]   = e.sigma;
    f[CEF_IOR + 0] = e.ior.x;
    f[CEF_IOR + 1] = e.ior.y;
    f[CEF_IOR + 2] = e.ior.z;
    f[CEF_EXT + 0] = e.ext.x;
    f[CEF_EXT + 1] = e.ext.y;
    f[CEF_EXT + 2] = e.ext.z;
    f[CEF_REFL + 0] = e.refl_tint.x;
    f[CEF_REFL + 1] = e.refl_tint.y;
    f[CEF_REFL + 2] = e.refl_tint.z;
    f[CEF_REFR + 0] = e.refr_tint.x;
    f[CEF_REFR + 1] = e.refr_tint.y;
    f[CEF_REFR + 2] = e.refr_tint.z;
    f[CEF_TINT + 0] = e.albedo_tint.x;
    f[CEF_TINT + 1] = e.albedo_tint.y;
    f[CEF_TINT + 2] = e.albedo_tint.z;
    f[CEF_ALB + 0] = 0.0f;
    f[CEF_ALB + 1] = 0.0f;
    f[CEF_ALB + 2] = 0.0f;
    f[CEF_PICK]    = 0.0f;
    f[CEF_THK]     = e.thickness;
    f[CEF_PCL]     = e.prob_clamp;
    f[CEF_ANI]     = e.aniso;
    f[CEF_SGT + 0] = e.sigma_t.x;
    f[CEF_SGT + 1] = e.sigma_t.y;
    f[CEF_SGT + 2] = e.sigma_t.z;
    n[CEI_ID]       = e.id;
    n[CEI_REFRACT]  = e.refract;
    n[CEI_MODE]     = e.mode;
    n[CEI_BACKSIDE] = e.backside;
    n[CEI_OFF]      = (int)e.off;
}

inline ClosureEntryVK
ce_load(GlobalPtr base, VK_GLOBAL const FrameParams* p, unsigned pix, int i)
{
    VK_GLOBAL float* f = ce_fp(base, p, pix, i);
    VK_GLOBAL int* n   = ce_ip(base, p, pix, i);
    ClosureEntryVK e;
    e.w           = mk(f[CEF_W + 0], f[CEF_W + 1], f[CEF_W + 2]);
    e.N           = mk(f[CEF_N + 0], f[CEF_N + 1], f[CEF_N + 2]);
    e.eta         = f[CEF_ETA];
    e.U           = mk(f[CEF_U + 0], f[CEF_U + 1], f[CEF_U + 2]);
    e.xalpha      = f[CEF_AX];
    e.yalpha      = f[CEF_AY];
    e.exponent    = f[CEF_EXP];
    e.sigma       = f[CEF_SIG];
    e.ior         = mk(f[CEF_IOR + 0], f[CEF_IOR + 1], f[CEF_IOR + 2]);
    e.ext         = mk(f[CEF_EXT + 0], f[CEF_EXT + 1], f[CEF_EXT + 2]);
    e.refl_tint   = mk(f[CEF_REFL + 0], f[CEF_REFL + 1], f[CEF_REFL + 2]);
    e.refr_tint   = mk(f[CEF_REFR + 0], f[CEF_REFR + 1], f[CEF_REFR + 2]);
    e.albedo_tint = mk(f[CEF_TINT + 0], f[CEF_TINT + 1], f[CEF_TINT + 2]);
    e.thickness   = f[CEF_THK];
    e.prob_clamp  = f[CEF_PCL];
    e.aniso       = f[CEF_ANI];
    e.sigma_t     = mk(f[CEF_SGT + 0], f[CEF_SGT + 1], f[CEF_SGT + 2]);
    e.id          = n[CEI_ID];
    e.refract     = n[CEI_REFRACT];
    e.mode        = n[CEI_MODE];
    e.backside    = n[CEI_BACKSIDE];
    e.off         = (long long)n[CEI_OFF];
    return e;
}

/// The three albedo floats of slot `i`, as a vector: `prepare` and the roulette
/// read them instead of re-evaluating the energy tables.
inline Vec3
ce_albedo(GlobalPtr base, VK_GLOBAL const FrameParams* p, unsigned pix, int i)
{
    VK_GLOBAL float* f = ce_fp(base, p, pix, i);
    return mk(f[CEF_ALB + 0], f[CEF_ALB + 1], f[CEF_ALB + 2]);
}

inline void
ce_set_albedo(GlobalPtr base, VK_GLOBAL const FrameParams* p, unsigned pix,
              int i, const Vec3& a)
{
    VK_GLOBAL float* f = ce_fp(base, p, pix, i);
    f[CEF_ALB + 0] = a.x;
    f[CEF_ALB + 1] = a.y;
    f[CEF_ALB + 2] = a.z;
}

/// The slot's mass, i.e. the lobe's entry in the mixture's `pdfs[]`.
inline float
ce_mass(GlobalPtr base, VK_GLOBAL const FrameParams* p, unsigned pix, int i)
{
    VK_GLOBAL float* f = ce_fp(base, p, pix, i);
    return f[CEF_PICK];
}

inline void
ce_set_mass(GlobalPtr base, VK_GLOBAL const FrameParams* p, unsigned pix, int i,
            float mass)
{
    VK_GLOBAL float* f = ce_fp(base, p, pix, i);
    f[CEF_PICK]        = mass;
}


// ---------------------------------------------------------------------------
// Medium stack (testrender/shading.h:439-725)
//
// `medium_vdf` and `anisotropic_vdf` turn a surface boundary into a *volume*
// boundary: a ray that transmits into a sphere starts an attenuation region
// that lasts until it leaves again.  The region carries a `priority`, and that
// priority decides -- against the mediums already on the path -- whether a
// further boundary is a real intersection or a "false" one, which the CPU
// replaces wholesale with a `Transparent` lobe (shading.cpp:1582-1609).  A ray
// can cross many boundaries between two bounces of the wavefront, so none of
// this can be decided at one surface: the stack travels with the path.
//
// It therefore lives in the frame buffer, one block per pixel (the layout and
// the sizing are in vulkan_types.h), and every wave that crosses a boundary
// reads it, updates it and writes it back.  Two pieces of the CPU state are
// deliberately *not* stored -- the merged "current" parameters and the overlap
// cdf/indices.  Both are pure functions of the entries
// (`compute_current_params`, shading.h:473-519), so the kernel recomputes them
// from the pool whenever it needs them and there is no derived state that could
// fall out of step with the stack.
// ---------------------------------------------------------------------------

static const unsigned CS_MED = osl_vk_abi::kClosureSetMedium;

/// `MediumParams` (testrender/shading.h:439-456).  `refraction_ior` rides
/// along for completeness: on this CPU path it is written (`shading.cpp:1387`)
/// but never read -- `integrate` only looks at sigma_t / sigma_s / medium_g --
/// so the kernel never consumes it either.
struct MedParamsVK {
    Vec3 sigma_t;  ///< extinction coefficient
    Vec3 sigma_s;  ///< scattering coefficient, clamped to sigma_t
    float g;       ///< medium_g, the HenyeyGreenstein anisotropy
    float ior;     ///< refraction_ior
    int priority;
};

inline VK_GLOBAL float*
med_pool (VK_GLOBAL const FrameParams* fp, GlobalPtr base, unsigned pix)
{
    return wf_fp (base, fp->wf_med_pool)
           + (unsigned long long)pix
                 * (unsigned long long)(kMediumMaxEntries * kMediumStride);
}

inline VK_GLOBAL int*
med_order (VK_GLOBAL const FrameParams* fp, GlobalPtr base, unsigned pix)
{
    return wf_ip (base, fp->wf_med_order)
           + (unsigned long long)pix * (unsigned long long)kMediumMaxEntries;
}

inline VK_GLOBAL int*
med_lifo (VK_GLOBAL const FrameParams* fp, GlobalPtr base, unsigned pix)
{
    return wf_ip (base, fp->wf_med_entry)
           + (unsigned long long)pix * (unsigned long long)kMediumMaxEntries;
}

/// One entry out of the pool.  Scalar reads, one at a time: the kernel reads
/// through `VK_GLOBAL const float*`, and a struct copy would bind a generic
/// pointer to a private temporary instead.
inline void
med_entry_load (VK_GLOBAL const float* e, MedParamsVK& m)
{
    m.sigma_t  = mk (e[0], e[1], e[2]);
    m.sigma_s  = mk (e[3], e[4], e[5]);
    m.g        = e[6];
    m.ior      = e[7];
    m.priority = (int)e[8];
}

inline void
med_entry_store (VK_GLOBAL float* e, const MedParamsVK& m)
{
    e[0] = m.sigma_t.x;
    e[1] = m.sigma_t.y;
    e[2] = m.sigma_t.z;
    e[3] = m.sigma_s.x;
    e[4] = m.sigma_s.y;
    e[5] = m.sigma_s.z;
    e[6] = m.g;
    e[7] = m.ior;
    // The CPU's priorities are the small integers `medium_vdf` is given, so a
    // float carries them exactly and keeps the pool one array of one type.
    e[8] = (float)m.priority;
}

/// `MediumParams::is_vaccum()` (shading.h:447-450).
inline bool
med_is_vacuum (const Vec3& sigma_t)
{
    return sigma_t.x <= 0.0f && sigma_t.y <= 0.0f && sigma_t.z <= 0.0f;
}

/// `MediumStack::compute_current_params()` (shading.h:473-519): merge the
/// entries that share the top entry's priority, clamp sigma_s, and report the
/// merged parameters.  The overlap cdf and its index list are derived from the
/// same walk by the caller that needs them.
inline void
med_current (VK_GLOBAL const FrameParams* fp, GlobalPtr base, unsigned pix,
             int depth, MedParamsVK& cur)
{
    cur.sigma_t  = mk (0.0f, 0.0f, 0.0f);
    cur.sigma_s  = mk (0.0f, 0.0f, 0.0f);
    cur.g        = 0.0f;
    cur.ior      = 1.0f;
    cur.priority = 0;
    VK_GLOBAL const float* pool = med_pool (fp, base, pix);
    VK_GLOBAL const int* order  = med_order (fp, base, pix);
    for (int i = 0; i < depth; ++i) {
        MedParamsVK e;
        med_entry_load (pool + order[i] * kMediumStride, e);
        if (i == 0)
            cur.priority = e.priority;  // the merged parameters take its priority
        if (e.priority != cur.priority)
            continue;
        cur.sigma_t = add (cur.sigma_t, e.sigma_t);
        cur.sigma_s = add (cur.sigma_s, e.sigma_s);
    }
    // "clamp sigma_s to be less than sigma_t" (shading.h:512-516).
    cur.sigma_s = mk (bminf (cur.sigma_s.x, cur.sigma_t.x),
                      bminf (cur.sigma_s.y, cur.sigma_t.y),
                      bminf (cur.sigma_s.z, cur.sigma_t.z));
}

/// `MediumStack::add_medium` (shading.h:618-647): append to the pool, insert
/// into the priority-sorted list, and remember the LIFO order.
inline int
med_add (VK_GLOBAL const FrameParams* fp, GlobalPtr base, unsigned pix,
         const MedParamsVK& m)
{
    VK_GLOBAL int* dep = wf_ip (base, fp->wf_med_depth) + pix;
    VK_GLOBAL int* psz = wf_ip (base, fp->wf_med_size) + pix;
    const int depth    = *dep;
    const int pool_size = *psz;
    if (depth >= kMediumMaxEntries || pool_size >= kMediumMaxEntries)
        return 0;  // full: the CPU drops the entry (add_medium returns false)

    VK_GLOBAL float* pool = med_pool (fp, base, pix);
    med_entry_store (pool + pool_size * kMediumStride, m);

    VK_GLOBAL int* order = med_order (fp, base, pix);
    VK_GLOBAL int* lifo  = med_lifo (fp, base, pix);
    // Insertion point: the first entry with a *lower* priority than the new
    // one, so the list stays sorted by descending priority.
    int insert_pos = depth;
    for (int i = 0; i < depth; ++i) {
        if (m.priority > (int)pool[order[i] * kMediumStride + 8]) {
            insert_pos = i;
            break;
        }
    }
    for (int j = depth; j > insert_pos; --j)
        order[j] = order[j - 1];
    order[insert_pos] = pool_size;
    lifo[depth]       = pool_size;
    *dep              = depth + 1;
    *psz              = pool_size + 1;
    return 1;
}

/// `MediumStack::pop_medium` (shading.h:649-679): take the most recently added
/// entry out of the sorted list and reclaim its pool slot when it was the last
/// one allocated.
inline void
med_pop (VK_GLOBAL const FrameParams* fp, GlobalPtr base, unsigned pix)
{
    VK_GLOBAL int* dep = wf_ip (base, fp->wf_med_depth) + pix;
    VK_GLOBAL int* psz = wf_ip (base, fp->wf_med_size) + pix;
    const int depth    = *dep;
    if (depth <= 0)
        return;
    const int new_depth     = depth - 1;
    const int pool_size     = *psz;
    VK_GLOBAL int* order    = med_order (fp, base, pix);
    VK_GLOBAL int* lifo     = med_lifo (fp, base, pix);
    const int pulled        = lifo[new_depth];
    int sorted_index        = -1;
    for (int i = 0; i < new_depth; ++i) {
        if (order[i] == pulled) {
            sorted_index = i;
            break;
        }
    }
    *dep = new_depth;
    if (sorted_index < 0)
        return;  // "shouldn't happen", and the CPU returns after `depth--` too
    for (int j = sorted_index; j < new_depth; ++j)
        order[j] = order[j + 1];
    if (pulled == pool_size - 1)
        *psz = pool_size - 1;
}

/// `MediumStack::false_intersection_with` (shading.h:681-698): is the boundary
/// that declares `entrant` a false one against the medium on top of the stack?
inline bool
med_false_intersection (VK_GLOBAL const FrameParams* fp, GlobalPtr base,
                        unsigned pix, const MedParamsVK& entrant)
{
    const int depth = wf_icp (base, fp->wf_med_depth)[pix];
    if (depth <= 0)
        return false;
    MedParamsVK cur;
    med_entry_load (med_pool (fp, base, pix)
                        + med_order (fp, base, pix)[0] * kMediumStride,
                    cur);
    // "special priority (0) will always record an intersection"
    if (entrant.priority == 0 && cur.priority == 0)
        return false;
    if (entrant.priority == cur.priority)
        return true;
    return entrant.priority > cur.priority;
}

/// `MediumStack::transmittance` (shading.h:700-705): Beer-Lambert.
inline Vec3
med_transmittance (const Vec3& sigma_t, float distance)
{
    return mk (__builtin_expf (-sigma_t.x * distance),
               __builtin_expf (-sigma_t.y * distance),
               __builtin_expf (-sigma_t.z * distance));
}

/// `VolumeLobe::phase_func` for a single HenyeyGreenstein lobe
/// (BSDL/SPI/bsdf_volume_impl.h:36-52).  With `g1 == g2 == g` the blend that
/// `MediumParams::sample_phase_func` builds (shading.cpp:1190) is irrelevant,
/// and the function doubles as the pdf, which is exact for HG.
inline float
med_phase_func (float costheta, float g)
{
    if (g == 0.0f)
        return 0.25f * 0.31830988618379067154f;  // 1/(4 pi)
    const float num = 0.25f * 0.31830988618379067154f * (1.0f - g * g);
    const float den = 1.0f + g * g + 2.0f * g * costheta;
    if (!(den > 0.0f))
        return 0.0f;  // the CPU asserts here; a zero pdf ends the path instead
    return num / __builtin_sqrtf (den * den * den);
}

/// `HenyeyGreenstein::sample` (shading.cpp:1171-1193): `sample_phase`'s draw,
/// then the move back into world space through the lobe's frame.
///
/// `wo` is the argument the CPU hands `sample_phase_func`, i.e. `-direction`:
/// the lobe builds its frame from `-wo` (`VolumeLobe(lobe, -wo, ...)`,
/// BSDL/SPI/bsdf_volume_decl.h:29), so the frame's z axis is the direction the
/// ray travels in, and the sampled `cosTheta` is measured against it.  The pdf
/// is `phase_func(-cosTheta)` because `eval_impl` reads `-wi.z` in that frame
/// (bsdf_volume_impl.h:20) -- the same value, negated.
inline void
med_phase_sample (float g, const Vec3& wo, float rx, float ry, Vec3& wi,
                  float& pdf)
{
#pragma clang fp contract(off)
    // `Frame(Z)`'s ortho_build (BSDL/tools.h:462-475, Duff et al.).
    const Vec3 Z  = mul (wo, -1.0f);
    const float s = __builtin_copysignf (1.0f, Z.z);
    const float a = -1.0f / (s + Z.z);
    const float b = Z.x * Z.y * a;
    const Vec3 X  = mk (1.0f + s * Z.x * Z.x * a, s * b, -s * Z.x);
    const Vec3 Y  = mk (b, s + Z.y * Z.y * a, -Z.y);

    g = vk_clampf (g, -0.99f, 0.99f);  // VolumeLobe's ctor clamps both lobes
    float cosTheta;
    if (__builtin_fabsf (g) < 1e-3f) {
        cosTheta = 1.0f - 2.0f * rx;  // isotropic: uniform in cos
    } else {
        const float k = (1.0f - g * g) / (1.0f - g + 2.0f * g * rx);
        cosTheta      = (1.0f + g * g - k * k) / (2.0f * g);
    }
    const float sinTheta
        = __builtin_sqrtf (bmaxf (0.0f, 1.0f - cosTheta * cosTheta));
    const float phi    = 2.0f * ry;
    // `BSDLConfig::Fast::cospif`/`sinpif`, i.e. OIIO::fast_cospi/fast_sinpi --
    // with the ~1e-3-accuracy approximation the CPU actually uses, not an
    // accurate cos/sin (see mf_fast_sinpi).
    const float cosPhi = mf_fast_cospi (phi);
    const float sinPhi = mf_fast_sinpi (phi);
    wi = add (add (mul (X, sinTheta * cosPhi), mul (Y, sinTheta * sinPhi)),
              mul (Z, cosTheta));
    pdf = med_phase_func (vk_clampf (-cosTheta, -1.0f, 1.0f), g);
}

/// `MediumStack::integrate` (testrender/shading.h:521-616).
///
/// Returns 1 when the sample scattered inside the medium: `ray.origin` has
/// been moved to the scattering point and `ray.direction` replaced by the
/// phase function's draw, with `bsdf_pdf` updated, and the caller must *not*
/// shade the surface it was heading for.  The CPU only `continue`s the path
/// loop there, so `prev_id`, the spread and the roughness carry over untouched.
/// Returns 0 otherwise, having folded the segment's transmittance into `w`;
/// the surface is then shaded with the attenuated weight, as the CPU does.
///
/// It draws from `sampler` exactly where the CPU does -- the transmittance
/// draw and the phase draw come *before* the bounce's own draw -- so the two
/// samplers stay in step when a medium is present.
inline int
med_integrate (VK_GLOBAL const FrameParams* fp, GlobalPtr base, unsigned pix,
               Ray& ray, float hit_t, Sampler& sampler, Vec3& w,
               float& bsdf_pdf)
{
    const int depth = wf_icp (base, fp->wf_med_depth)[pix];
    if (depth <= 0)
        return 0;

    MedParamsVK cur;
    med_current (fp, base, pix, depth, cur);
    if (med_is_vacuum (cur.sigma_t))
        return 0;  // nothing to integrate: the CPU returns before drawing

    // The channels compete for the sample by `path_weight * sigma_s / sigma_t`,
    // normalised into a cdf (`channel_weights`, shading.h:533-549).
    float cw0 = w.x * cur.sigma_s.x / cur.sigma_t.x;
    float cw1 = w.y * cur.sigma_s.y / cur.sigma_t.y;
    float cw2 = w.z * cur.sigma_s.z / cur.sigma_t.z;
    const float total = cw0 + cw1 + cw2;
    if (total <= 0.0f) {
        // Pure absorption: apply the transmittance to the surface and carry on.
        w = mulv (w, med_transmittance (cur.sigma_t, hit_t));
        return 0;
    }
    const float inv_total = 1.0f / total;
    cw0 *= inv_total;
    cw1 *= inv_total;
    cw2 *= inv_total;

    // One draw picks the channel (rand.y), the distance (rand.x) and the
    // overlapping medium that scattered (rand.z) -- the CPU's unusual but
    // deliberate assignment of the three coordinates.
    Vec3 rand = sampler.get();

    int channel = 2;
    if (rand.y < cw0)
        channel = 0;
    else if (rand.y < cw0 + cw1)
        channel = 1;
    const float sigma_t_channel = channel == 0   ? cur.sigma_t.x
                                  : channel == 1 ? cur.sigma_t.y
                                                 : cur.sigma_t.z;
    const float t_volume = -__builtin_logf (1.0f - rand.x) / sigma_t_channel;

    const int scatter = t_volume < hit_t ? 1 : 0;
    const float t     = scatter ? t_volume : hit_t;
    const Vec3 tr     = med_transmittance (cur.sigma_t, t);
    // `density = scatter ? sigma_t * tr : tr`, then its dot with the channel
    // weights is the pdf of the (channel, distance) pair.
    const Vec3 density = scatter ? mulv (cur.sigma_t, tr) : tr;
    const float pdf = density.x * cw0 + density.y * cw1 + density.z * cw2;
    if (!(pdf > 0.0f))
        return 0;

    if (scatter) {
        w = mulv (w, mk (tr.x * cur.sigma_s.x / pdf, tr.y * cur.sigma_s.y / pdf,
                         tr.z * cur.sigma_s.z / pdf));
    } else {
        w = mulv (w, mk (tr.x / pdf, tr.y / pdf, tr.z / pdf));
        return 0;
    }
    ray.origin = add (ray.origin, mul (ray.direction, t_volume));

    // Which of the overlapping mediums scattered: the CPU walks the cdf of
    // their mean sigma_s and stops at the first entry that holds `rand.z`, so
    // the last overlap is the fallback.  The cdf is rebuilt here from the pool
    // rather than stored (`compute_current_params`, shading.h:494-510).
    VK_GLOBAL const float* pool = med_pool (fp, base, pix);
    VK_GLOBAL const int* order  = med_order (fp, base, pix);
    int nov                     = 0;
    float cdf_total             = 0.0f;
    for (int i = 0; i < depth; ++i) {
        VK_GLOBAL const float* e = pool + order[i] * kMediumStride;
        if ((int)e[8] != cur.priority)
            continue;
        cdf_total += (e[3] + e[4] + e[5]) / 3.0f;
        ++nov;
    }
    const int normalise = (nov > 1 && cdf_total > 0.0f) ? 1 : 0;
    int chosen          = -1;
    int last            = -1;
    int k               = 0;
    float cdf_i         = 0.0f;
    for (int i = 0; i < depth; ++i) {
        VK_GLOBAL const float* e = pool + order[i] * kMediumStride;
        if ((int)e[8] != cur.priority)
            continue;
        const int ep      = order[i];
        cdf_i += (e[3] + e[4] + e[5]) / 3.0f;
        last = ep;
        if (k < nov - 1) {  // the CPU stops one short: the last is the fallback
            const float ci = normalise ? cdf_i / cdf_total : cdf_i;
            if (chosen < 0 && rand.z < ci)
                chosen = ep;
        }
        ++k;
    }
    if (chosen < 0)
        chosen = last;

    Vec3 rand_phase = sampler.get();
    MedParamsVK me;
    med_entry_load (pool + chosen * kMediumStride, me);
    Vec3 phase_wi;
    float phase_pdf = 0.0f;
    med_phase_sample (me.g, mul (ray.direction, -1.0f), rand_phase.x,
                      rand_phase.y, phase_wi, phase_pdf);
    if (!(phase_pdf > 0.0f))
        return 0;
    // `path_weight *= phase_sample.weight` is a no-op: the HG lobe's weight is
    // `Power::UNIT()` (bsdf_volume_impl.h:22).
    ray.direction = phase_wi;
    bsdf_pdf      = phase_pdf;
    return 1;
}

/// `process_medium_closure` (testrender/shading.cpp:1286-1394), for the medium
/// a surface boundary declares.  The CPU walks the whole closure tree and keeps
/// the *last* medium it meets (each one overwrites `result.medium_data`), so
/// the walk below does the same.  Only a medium closure touches
/// `medium_data`: everything else leaves it a vacuum with priority 0, which is
/// what `ShadingResult` starts as (shading.h:727-735).
inline void
med_data_vk (VK_GLOBAL ShaderGlobals* sg, VK_GLOBAL const FrameParams* fp,
             long long root, const Vec3& wo, float path_rough,
             MedParamsVK& out)
{
    out.sigma_t  = mk (0.0f, 0.0f, 0.0f);
    out.sigma_s  = mk (0.0f, 0.0f, 0.0f);
    out.g        = 0.0f;
    out.ior      = 1.0f;
    out.priority = 0;
    if (root < 0)
        return;

    long long off0 = 0, off1 = 0;
    Vec3 w0, w1;
    int sp        = 0;
    long long cur = root;
    Vec3 branch   = mk (1.0f, 1.0f, 1.0f);

    for (;;) {
        if (cur >= 0 && !arena_off_ok(cur)) {
            // A link outside the pool: stop before it becomes a pointer (see
            // arena_off_ok()).  The caller sees the parameters so far, which is
            // what a mixed-toward-zero weight would have produced anyway.
            arena_note_walk(sg);
            return;
        }
        if (cur >= 0) {
            GlobalCPtr node = (GlobalCPtr)sg + kOffPoolClosure + cur;
            const int id    = *(VK_GLOBAL const int*)node;
            if (id == -2) {  // ADD: both branches carry the running weight
                if (sp == 0) {
                    off0 = *(VK_GLOBAL const long long*)(node + 16);
                    w0   = branch;
                } else if (sp == 1) {
                    off1 = *(VK_GLOBAL const long long*)(node + 16);
                    w1   = branch;
                }
                if (sp < 2)
                    ++sp;
                cur = *(VK_GLOBAL const long long*)(node + 8);
                continue;
            }
            if (id == -1) {  // MUL
                branch = mulv (branch, load_vec ((GlobalCVec3)(node + 4)));
                cur    = *(VK_GLOBAL const long long*)(node + 16);
                continue;
            }
            if (id == MX_LAYER_ID_VK) {
                // `layer(top, base)`: `top` takes the layer's weight, `base`
                // what the top leaves of it (shading.cpp:1314-1326).
                const Vec3 lw    = mulv (branch, load_vec ((GlobalCVec3)(node + 4)));
                const Vec3 alpha = layer_alpha_vk (
                    sg, fp, *(VK_GLOBAL const long long*)(node + 16), wo,
                    path_rough);
                const Vec3 basew = mulv (lw, mk (1.0f - alpha.x, 1.0f - alpha.y,
                                                 1.0f - alpha.z));
                if (sp == 0) {
                    off0 = *(VK_GLOBAL const long long*)(node + 24);
                    w0   = basew;
                } else if (sp == 1) {
                    off1 = *(VK_GLOBAL const long long*)(node + 24);
                    w1   = basew;
                }
                if (sp < 2)
                    ++sp;
                cur    = *(VK_GLOBAL const long long*)(node + 16);
                branch = lw;
                continue;
            }
            // A leaf.  Its component weight is folded in by the walk, exactly
            // as `process_medium_closure` does (`cw = weight * comp->w`).
            const Vec3 bw = mulv (branch, load_vec ((GlobalCVec3)(node + 4)));
            if (id == MX_MEDIUM_VDF_ID_VK) {
                // MxMediumVdfParams { Color3 albedo; float transmission_depth;
                // Color3 transmission_color; float anisotropy; float ior;
                // int priority; ustringhash label; } -- 16 bytes of component
                // header, then the parameters at their natural offsets.
                const Vec3 albedo  = load_vec ((GlobalCVec3)(node + 16));
                const float tdepth = *(VK_GLOBAL const float*)(node + 28);
                const Vec3 tcolor  = load_vec ((GlobalCVec3)(node + 32));
                const float aniso  = *(VK_GLOBAL const float*)(node + 44);
                const float ior    = *(VK_GLOBAL const float*)(node + 48);
                const int prio     = *(VK_GLOBAL const int*)(node + 52);
                // A medium with black albedo *and* black transmission is a
                // vacuum that only carries the IOR for dielectric surfaces
                // (shading.cpp:1354-1362).
                if (albedo.x == 0.0f && albedo.y == 0.0f && albedo.z == 0.0f
                    && tcolor.x == 0.0f && tcolor.y == 0.0f
                    && tcolor.z == 0.0f) {
                    out.sigma_t = mk (0.0f, 0.0f, 0.0f);
                    out.sigma_s = mk (0.0f, 0.0f, 0.0f);
                } else {
                    const float eps = 1e-10f;
                    out.sigma_t = mk (-__builtin_logf (bmaxf (tcolor.x, eps)),
                                      -__builtin_logf (bmaxf (tcolor.y, eps)),
                                      -__builtin_logf (bmaxf (tcolor.z, eps)));
                    // `sigma_t *= cw / transmission_depth`, componentwise.
                    out.sigma_t = mk (out.sigma_t.x * bw.x / tdepth,
                                      out.sigma_t.y * bw.y / tdepth,
                                      out.sigma_t.z * bw.z / tdepth);
                    out.sigma_s = mk (albedo.x * out.sigma_t.x,
                                      albedo.y * out.sigma_t.y,
                                      albedo.z * out.sigma_t.z);
                    out.sigma_s = mk (bminf (out.sigma_s.x, out.sigma_t.x),
                                      bminf (out.sigma_s.y, out.sigma_t.y),
                                      bminf (out.sigma_s.z, out.sigma_t.z));
                }
                out.g        = aniso;
                out.ior      = sg->backfacing ? 1.0f / ior : ior;
                out.priority = prio;
            } else if (id == MX_ANISOTROPIC_VDF_ID_VK) {
                // MxAnisotropicVdfParams { Color3 albedo; Color3 extinction;
                // float anisotropy; ustringhash label; } (shading.h:192-198).
                const Vec3 albedo = load_vec ((GlobalCVec3)(node + 16));
                const Vec3 ext    = load_vec ((GlobalCVec3)(node + 28));
                const float aniso = *(VK_GLOBAL const float*)(node + 40);
                out.sigma_t       = mulv (bw, ext);
                out.sigma_s       = mk (albedo.x * out.sigma_t.x,
                                        albedo.y * out.sigma_t.y,
                                        albedo.z * out.sigma_t.z);
                out.sigma_s       = mk (bminf (out.sigma_s.x, out.sigma_t.x),
                                        bminf (out.sigma_s.y, out.sigma_t.y),
                                        bminf (out.sigma_s.z, out.sigma_t.z));
                out.g        = aniso;
                out.priority = 0;  // "always intersect" (shading.cpp:1335)
            }
            cur = -1;
        }
        if (sp == 0)
            break;
        --sp;
        if (sp == 0) {
            cur    = off0;
            branch = w0;
        } else {
            cur    = off1;
            branch = w1;
        }
    }
}


/// Flatten `Ci` into at most `kClosureSlots` components, one frame-buffer slot
/// each.
///
/// `kClosureSlots` mirrors testrender's `CompositeBSDF::MaxEntries` (8,
/// shading.h:429).  It matters: `layer` nests, so a layered MaterialX material
/// flattens into one component per lobe the tree holds -- the
/// `render-mx-layer` shader alone produces four (sheen, fresnel reflection,
/// oren_nayar_diffuse_bsdf, diffuse).  Keeping only two (the previous design)
/// dropped the base layer's weight and every lobe after the second, which is
/// what made that scene's mixture weights wrong.
///
/// The pending work is four scalars, *not* a local array.  An indexed array of
/// `Vec3` leaves the device runtime with a `getelementptr` whose index is
/// dynamic, and clspv lowers that to `OpPtrAccessChain` on a Function pointer:
/// plain float-pointer arithmetic in private memory, which is only legal with
/// `CapabilityVariablePointers`.  That capability in turn makes Intel's
/// compiler abort inside `vkCreateComputePipelines` (0xC0000005) for any
/// module that carries it, however small.  Four pending nodes cover every tree
/// these scenes build (a `layer` inside a `layer` inside an `ADD`); a tree that
/// nests deeper has the extra branch dropped, the same truncation the CPU does
/// once it runs out of `MaxEntries`.
inline __attribute__((always_inline)) int
collect_closure_entries (VK_GLOBAL ShaderGlobals* sg,
                         VK_GLOBAL const FrameParams* fp, GlobalPtr base,
                         unsigned pix, long long root, const Vec3& wo,
                         float path_rough, int falsesect)
{
    if (root < 0)
        return 0;

    long long off0 = 0, off1 = 0, off2 = 0, off3 = 0;
    Vec3 w0, w1, w2, w3;
    int sp        = 0;
    long long cur = root;
    Vec3 branch   = mk (1.0f, 1.0f, 1.0f);
    int n         = 0;
    int steps     = 0;
    // The CPU resolves a dielectric's eta and energy table from
    // `sg.backfacing` (bsdf_dielectric_impl.h:257, :266-276), which the hit
    // stage already stored in the shader globals.
    const int backside = sg->backfacing;

    for (;;) {
        if (++steps > kWalkStepLimit) {
            // A graph this deep is a cycle, not a material: stop while the
            // stack and the pointer arithmetic are still inside the block.
            arena_note_walk(sg);
            break;
        }
        if (cur >= 0 && !arena_off_ok(cur)) {
            // A link outside the pool (see arena_off_ok()): the components
            // gathered so far are all that can be read.
            arena_note_walk(sg);
            break;
        }
        if (cur >= 0) {
            GlobalCPtr node = (GlobalCPtr)sg + kOffPoolClosure + cur;
            const int id    = *(VK_GLOBAL const int*)node;
            if (id == -2) {  // ADD
                long long boff = *(VK_GLOBAL const long long*)(node + 16);
                if (sp == 0) {
                    off0 = boff;
                    w0   = branch;
                } else if (sp == 1) {
                    off1 = boff;
                    w1   = branch;
                } else if (sp == 2) {
                    off2 = boff;
                    w2   = branch;
                } else if (sp == 3) {
                    off3 = boff;
                    w3   = branch;
                }
                if (sp < 4)
                    ++sp;
                cur = *(VK_GLOBAL const long long*)(node + 8);
                continue;
            }
            if (id == -1) {  // MUL
                branch = mulv (branch, load_vec ((GlobalCVec3)(node + 4)));
                cur    = *(VK_GLOBAL const long long*)(node + 16);
                continue;
            }
            if (id == MX_LAYER_ID_VK) {
                // layer(top, base): `top` takes the layer's own weight, `base`
                // what the top leaves of it.  Descending is not optional --
                // leaving the layer as a leaf would hand the shading kernel an
                // id no family implements, and every closure the material
                // actually built would be invisible behind it.
                // `base` is weighted by what the top leaves through:
                // `base_w = w * (1 - clamp(opacity)` (shading.cpp:1314-1326).
                const Vec3 lw    = mulv (branch, load_vec ((GlobalCVec3)(node + 4)));
                const Vec3 alpha = layer_alpha_vk (sg, fp,
                                                  *(VK_GLOBAL const long long*)
                                                      (node + 16),
                                                  wo, path_rough);
                const Vec3 basew = mulv (lw, mk (1.0f - alpha.x,
                                                  1.0f - alpha.y,
                                                  1.0f - alpha.z));
                long long boff   = *(VK_GLOBAL const long long*)(node + 24);
                if (sp == 0) {
                    off0 = boff;
                    w0   = basew;
                } else if (sp == 1) {
                    off1 = boff;
                    w1   = basew;
                } else if (sp == 2) {
                    off2 = boff;
                    w2   = basew;
                } else if (sp == 3) {
                    off3 = boff;
                    w3   = basew;
                }
                if (sp < 4)
                    ++sp;
                cur    = *(VK_GLOBAL const long long*)(node + 16);
                branch = lw;
                continue;
            }
            const Vec3 bw = mulv (branch, load_vec ((GlobalCVec3)(node + 4)));
            if (id == MX_MEDIUM_VDF_ID_VK || id == MX_ANISOTROPIC_VDF_ID_VK) {
                // A volume closure is not a BSDF: testrender's
                // `process_bsdf_closure` skips both ids -- they fall through to
                // the same `// already processed by process_medium_closure`
                // case (shading.cpp:1664-1669) and add no lobe -- and only
                // `process_medium_closure` reads them.  Keeping either as a
                // component hands the mixture a slot with an id no family
                // evaluates: it takes a slot away from the lobes the material
                // really built and shifts their normalisation.
                cur = -1;
                continue;
            }
            // A boundary the medium stack declares a *false* intersection has
            // its whole BSDF replaced by a `Transparent` lobe on the CPU
            // (shading.cpp:1592-1609: `if (medium_stack.false_intersection_with
            // (result.medium_data)) add_bsdf<Transparent>(cw)`).  Nothing of the
            // dielectric survives it -- not the reflection, not the refraction
            // -- the ray simply passes through the surface, which is what makes
            // the nested spheres of the glass scenes caustic differently.
            // `mx_transparent` is the same delta lobe as `transparent`, and the
            // families the device does not model are flattened onto the Lambert
            // component (`closure_is_lambert_fallback_vk`).  Rewriting the id
            // here keeps `component_eval` / `lobe_sample_vk` free of branches
            // the huge Burley kernel cannot afford.
            int leaf = (falsesect
                        && (id == MX_DIELECTRIC_ID_VK
                            || id == MX_SCHLICK_ID_VK))
                           ? TRANSPARENT_ID_VK
                           : id;
            if (leaf == MX_TRANSPARENT_ID_VK)
                leaf = TRANSPARENT_ID_VK;
            else if (closure_is_lambert_fallback_vk (leaf))
                leaf = DIFFUSE_ID_VK;
            if (n < kClosureSlots) {
                ClosureEntryVK e;
                fill_closure_entry (e, leaf, cur, bw, node, backside);
                ce_store (base, fp, pix, n, e);
            }
            ++n;
            // Every slot is filled: nothing the rest of the tree holds can
            // change the answer.
            if (n >= kClosureSlots)
                break;
            cur = -1;
        }
        if (sp == 0)
            break;
        --sp;
        if (sp == 0) {
            cur    = off0;
            branch = w0;
        } else if (sp == 1) {
            cur    = off1;
            branch = w1;
        } else if (sp == 2) {
            cur    = off2;
            branch = w2;
        } else {
            cur    = off3;
            branch = w3;
        }
    }
    return n;
}


/// Is this component a delta closure (a single outgoing direction)?  Those are
/// the ones whose pdf is infinite, which is what the CPU tests for to suppress
/// NEE on the next bounce.
inline bool closure_entry_is_delta (const ClosureEntryVK& e)
{
    return e.id == REFLECTION_ID_VK || e.id == FRESNEL_REFLECTION_ID_VK
           || e.id == REFRACTION_ID_VK || e.id == TRANSPARENT_ID_VK;
}


/// `get_albedo(wo)` for one component (shading.cpp:1083-1118 and :1114-1118):
/// mirror carries the Fresnel term, refraction the complement, a matte
/// component its own weight, a microfacet lobe its Fresnel-weighted albedo.
/// `CS` is the kernel's compile-time closure set: a family the material cannot
/// produce is not emitted at all.
template <unsigned CS>
inline Vec3 closure_entry_albedo (VK_GLOBAL ShaderGlobals* sg,
                                  VK_GLOBAL const FrameParams* fp,
                                  const ClosureEntryVK& e, const Vec3& wo,
                                  float path_rough)
{
    (void)sg;  // arena anchor; see sample_cosine_hemisphere
    if constexpr (CS & CS_DELTA) {
        if (e.id == REFLECTION_ID_VK || e.id == FRESNEL_REFLECTION_ID_VK) {
            float cosNO = dot (e.N, wo);
            if (cosNO > 0.0f) {
                float F = fresnel_dielectric_vk (cosNO, e.eta);
                return mk (e.w.x * F, e.w.y * F, e.w.z * F);
            }
            return e.w;  // shading.cpp:1088 returns Color3(1) times the weight
        }
        if (e.id == REFRACTION_ID_VK) {
            float cosNO = dot (e.N, wo);
            float F     = 1.0f - fresnel_dielectric_vk (cosNO, e.eta);
            return mk (e.w.x * F, e.w.y * F, e.w.z * F);
        }
    }
    if constexpr (CS & CS_MF) {
        if (e.id == MICROFACET_ID_VK) {
            float a = mf_albedo (e, wo);
            return mk (e.w.x * a, e.w.y * a, e.w.z * a);
        }
    }
    if constexpr (CS & CS_MXD) {
        if (e.id == MX_DIELECTRIC_ID_VK || e.id == MX_SCHLICK_ID_VK) {
            // `DielectricLobe::albedo_impl()` (bsdf_dielectric_decl.h:155-158):
            // a transmissive lobe is `Power::UNIT()` (its two halves together
            // pass everything through), a reflection-only one
            // `refl_tint * (1 - E_ms)`.  Either way this is the one family
            // whose albedo is *not* its branch weight -- it is what the CPU's
            // get_albedo hands prepare() and the roulette, so it has to match.
            // `SchlickLobe::albedo_impl()` (bsdf_schlick_decl.h:167-171) is
            // the same expression.
            if (e.refr_tint.x > 0.0f || e.refr_tint.y > 0.0f
                || e.refr_tint.z > 0.0f)
                return mk (e.w.x, e.w.y, e.w.z);
            const Vec3 N  = visible_normal_vk (wo, e.N);
            const float E = dielec_lobe_E_ms (fp, N, wo, e.xalpha, e.yalpha,
                                              micro_eta_vk (e), path_rough);
            const float k = 1.0f - E;
            return mk (e.w.x * e.refl_tint.x * k,
                       e.w.y * e.refl_tint.y * k,
                       e.w.z * e.refl_tint.z * k);
        }
    }
    if constexpr (CS == CS_ALL) {
        // Sheen and `oren_nayar_diffuse_bsdf` have no dedicated set bit: the
        // module builder maps their ids (23 and 15) onto kClosureSetAll, so
        // only the `_all` kernels carry them.  `CS_ALL` is the union of every
        // bit, so a kernel owns these two families exactly when its mask *is*
        // CS_ALL.
        if (e.id == MX_SHEEN_ID_VK) {
            // `albedo_impl()` is `tint * (1 - Emiss)` (bsdf_sheen_decl.h:44) with
            // `Emiss = 1 - min(albedo(cosNO) * tint.max(), 1)`
            // (bsdf_sheen_impl.h:38-47), so the lobe's albedo is the tint
            // scaled by that fit.  A direction under the visible hemisphere
            // leaves `Emiss = 1`: no albedo at all.
            if (e.backside)
                return mk (0.0f, 0.0f, 0.0f);
            const Vec3 N     = visible_normal_vk (wo, e.N);
            float cosNO      = dot (N, wo);
            cosNO            = cosNO < 0.0f ? 0.0f : (cosNO > 1.0f ? 1.0f : cosNO);
            float mx         = e.albedo_tint.x;
            if (e.albedo_tint.y > mx)
                mx = e.albedo_tint.y;
            if (e.albedo_tint.z > mx)
                mx = e.albedo_tint.z;
            float k = sheen_albedo_vk (sg, fp, e.mode, cosNO, e.xalpha, path_rough)
                      * mx;
            if (k > 1.0f)
                k = 1.0f;
            return mulv (e.w, mul (e.albedo_tint, k));
        }
        if (e.id == MX_OREN_NAYAR_DIFFUSE_ID_VK) {
            // `albedo_impl()` is `diff_albedo` (bsdf_oren_nayar_diffuse_decl.h:45):
            // the closure's own `albedo` parameter, angle independent.
            return mulv (e.w, e.albedo_tint);
        }
        if (e.id == MX_BURLEY_DIFFUSE_ID_VK) {
            // `albedo_impl()` is `diff_albedo` (bsdf_burley_diffuse_decl.h:42):
            // also the closure's own `albedo` parameter.  The retro-reflection
            // term only redistributes energy over directions, so the lobe's
            // albedo is the tint whatever the roughness.
            return mulv (e.w, e.albedo_tint);
        }
    }
    return e.w;
}


/// `MIS::update_eval` (sampling.h:173) over device types: folds a component's
/// (weight, pdf) into the running sum of a BSDF mixture with the balance
/// heuristic.  Used to mix a sampled lobe with the others' evaluation.
inline void mis_update_eval_vk (Vec3& w, float& pdf, Vec3 ow, float opdf,
                                float b)
{
    if (b > 1.17549435e-38f) {  // FLT_MIN; 1/b must stay finite
        opdf *= b;
        ow = mul (ow, 1.0f / b);
        float mis;
        if (pdf < opdf)
            mis = 1.0f / (1.0f + pdf / opdf);
        else if (opdf < pdf)
            mis = 1.0f - 1.0f / (1.0f + opdf / pdf);
        else
            mis = 0.5f;  // avoid inf/inf
        w = add (mul (w, 1.0f - mis), mul (ow, mis));
        pdf += opdf;
    }
}


// ---------------------------------------------------------------------------
// SPI thin layer (`thinlayer`, testrender closure 28), device side
// ---------------------------------------------------------------------------
//
// `SpiThinLayer` (shading.cpp:116-127) wraps
// `bsdl::spi::ThinLayerLobe<BSDLLobe>`: a GGX micro-facet over a slab of
// `thickness` whose reflection and refraction are not the single-scatter
// Fresnel pair but the geometric series of internal bounces inside the slab
// (`sum_refl_series` / `sum_refr_series`, bsdf_thinlayer_impl.h:82-115),
// attenuated per channel by `sigma_t` over the distance the refracted ray
// travels.  Whatever energy that series cannot return -- `Eo`, a lookup in
// `spi::Thinlayer`'s baked table -- goes to a cosine lobe, split between the
// reflected and the transmitted side by the same series and tinted by
// `refl_tint` / `refr_tint`, which is what keeps the lobe energy preserving.
//
// Two pieces that no other lobe here needs:
//   * the refraction half is estimated off a *flipped* reflection (`wif` has
//     `|wi.z|`, the drawn direction is a reflection with a negated z) and the
//     micro-normal's slopes are rescaled on the way in and out, with the
//     matching Jacobian `J` in the pdf -- so a transmissive slab still draws
//     from the GGX reflection density;
//   * `Eo` comes from the table in `FrameParams::tl_energy` (vulkan_types.h),
//     read with the same two-stage linear interpolation the CPU does in
//     `TabulatedEnergyCurve<Thinlayer>::Emiss_eval`.

static const float kThinIorMin   = 1.001f;  // ThinFresnel::IOR_MIN
static const float kThinIorMax   = 5.0f;    // ThinFresnel::IOR_MAX
static const float kThinAvgInvCos = 2.2f;   // Thinlayer::AVG_INV_COS
static const int kThinNf          = 32;
static const int kThinNr          = 16;
static const int kThinNc          = 16;
static const float kOneOverPi     = 0.31830988618f;  // ONEOVERPI

/// `ThinFresnel::eval` (bsdf_thinlayer_impl.h:24-34): the dielectric Fresnel
/// of a slab surface, with `eta` already clamped into (1, 5].
inline float thin_fresnel_vk (float eta, float c)
{
#pragma clang fp contract(off)
    const float g = __builtin_sqrtf (eta * eta - 1.0f + c * c);
    const float A = (g - c) / (g + c);
    const float B = (c * (g + c) - 1.0f) / (c * (g - c) + 1.0f);
    return 0.5f * A * A * (1.0f + B * B);
}

/// `avg_fresnel_dielectric` (tools.h:406-415), the cosine-weighted average the
/// slab's internal bounces converge to as its roughness grows.
inline float thin_avg_fresnel_vk (float eta)
{
#pragma clang fp contract(off)
    if (eta < 1.0f)
        return 0.997118f
               + eta * (0.1014f + eta * (-0.965241f - eta * 0.130607f));
    return (eta - 1.0f) / (4.08567f + 1.00071f * eta);
}

/// `ThinFresnel::table_index` (bsdf_thinlayer_impl.h:70-80): the fresnel row of
/// the energy table, sqrt-stretched because the table is uniform in IOR.
inline float thin_fresnel_index_vk (float eta)
{
#pragma clang fp contract(off)
    const float seta = eta < 1.0f ? 1.0f / eta : eta;
    const float x    = (vk_clampf (seta, kThinIorMin, kThinIorMax) - kThinIorMin)
                    * (1.0f / (kThinIorMax - kThinIorMin));
    return __builtin_sqrtf (x);
}

/// `sum_refl_series` (bsdf_thinlayer_impl.h:82-98): the energy the slab sends
/// back out after any number of internal bounces, `Rout + Tin (1-Rin) Rin A^2 /
/// (1 - Rin^2 A^2)`.  The `1 - b < EPSILON` branch is the geometric series'
/// singularity guard, where the limit is `Tin * 0.5` if nothing is absorbed.
inline float thin_refl_series_vk (float Rout, float Tin, float Rin, float A)
{
#pragma clang fp contract(off)
    const float rA = Rin * A;
    const float b  = rA * rA;
    if (1.0f - b < 1e-4f)  // BSDL::EPSILON
        return Rout + (A < 1.0f ? 0.0f : Tin * 0.5f);
    return Rout + Tin * (1.0f - Rin) * A * A * Rin / (1.0f - b);
}

/// `sum_refr_series` (bsdf_thinlayer_impl.h:100-115): the energy that exits on
/// the other side, `Tin A (1-Rin) / (1 - Rin^2 A^2)`.
inline float thin_refr_series_vk (float Rout, float Tin, float Rin, float A)
{
#pragma clang fp contract(off)
    const float rA = Rin * A;
    const float b  = rA * rA;
    if (1.0f - b < 1e-4f)
        return A < 1.0f ? 0.0f : Tin * 0.5f;
    return Tin * (1.0f - Rin) * A / (1.0f - b);
}

/// `TabulatedEnergyCurve<Thinlayer>::interpolate_emiss` (microfacet_tools_impl.h:
/// 114-148): bilinear in (fresnel row, roughness row) at one cosine index.
inline float thin_emiss_at_vk (VK_GLOBAL const FrameParams* fp, float rf,
                               float ff, int ra, int rb, int fa, int fb, int i)
{
#pragma clang fp contract(off)
    const float v00 = fp->tl_energy[(fa * kThinNr + ra) * kThinNc + i];
    const float v01 = fp->tl_energy[(fa * kThinNr + rb) * kThinNc + i];
    const float v10 = fp->tl_energy[(fb * kThinNr + ra) * kThinNc + i];
    const float v11 = fp->tl_energy[(fb * kThinNr + rb) * kThinNc + i];
    const float a   = v00 + (v01 - v00) * rf;
    const float b   = v10 + (v11 - v10) * rf;
    return a + (b - a) * ff;
}

/// `TabulatedEnergyCurve<Thinlayer>::Emiss_eval` (microfacet_tools_impl.h:178-210):
/// the missing energy at this cosine.  The cosine axis is *not* uniform (entry i
/// is at `max(i/15, 1e-6)`), so the bin is found first and the two neighbours
/// interpolated.
inline float thin_eo_vk (VK_GLOBAL const FrameParams* fp, float roughness,
                         float fresnel_index, float c)
{
#pragma clang fp contract(off)
    float rf = roughness * (float)(kThinNr - 1);
    int ra   = (int)rf;
    ra       = ra < 0 ? 0 : (ra > kThinNr - 1 ? kThinNr - 1 : ra);
    int rb   = ra + 1 < kThinNr - 1 ? ra + 1 : kThinNr - 1;
    rf -= (float)ra;

    float ff = vk_clampf (fresnel_index, 0.0f, 1.0f) * (float)(kThinNf - 1);
    int fa   = (int)ff;
    fa       = fa < 0 ? 0 : (fa > kThinNf - 1 ? kThinNf - 1 : fa);
    int fb   = fa + 1 < kThinNf - 1 ? fa + 1 : kThinNf - 1;
    ff -= (float)fa;

    float cos0 = 1e-6f;
    if (c <= cos0)
        return thin_emiss_at_vk (fp, rf, ff, ra, rb, fa, fb, 0);
    for (int i = 1; i < kThinNc; ++i) {
        float cos1 = (float)i * (1.0f / (float)(kThinNc - 1));
        cos1       = cos1 > 1e-6f ? cos1 : 1e-6f;
        if (c < cos1) {
            const float q = (c - cos0) / (cos1 - cos0);
            const float e0 = thin_emiss_at_vk (fp, rf, ff, ra, rb, fa, fb, i - 1);
            const float e1 = thin_emiss_at_vk (fp, rf, ff, ra, rb, fa, fb, i);
            return e0 + (e1 - e0) * q;
        }
        cos0 = cos1;
    }
    return thin_emiss_at_vk (fp, rf, ff, ra, rb, fa, fb, kThinNc - 1);
}

/// `tools.h:307-335` `refract`: zero on total internal reflection, which is what
/// `attenuation` turns into a zero `cosNR` (no path through the slab).
inline Vec3 thin_refract_vk (const Vec3& E, const Vec3& N, float eta)
{
#pragma clang fp contract(off)
    Vec3 R = mk (0.0f, 0.0f, 0.0f);
    if (eta == 0.0f)
        return R;
    float cosi = dot (E, N);
    Vec3 Nn;
    float neta;
    if (cosi > 0.0f) {
        neta = 1.0f / eta;
        Nn   = N;
    } else {
        cosi = -cosi;
        neta = eta;
        Nn   = mul (N, -1.0f);
    }
    const float arg = 1.0f - (neta * neta * (1.0f - cosi * cosi));
    if (arg >= 0.0f) {
        const float dnp = __builtin_sqrtf (arg);
        const float nK  = (neta * cosi) - dnp;
        R = normalize (add (mul (E, -neta), mul (Nn, nK)));
    }
    return R;
}

/// Everything `ThinLayerLobe`'s constructor bakes (bsdf_thinlayer_impl.h:339-360)
/// for one call: the slab, its GGX alphas, its clamped IOR, and the lobe frame.
struct ThinVK {
    GgxVK d;  ///< `ThinMicrofacet::d`: the alphas plus the raw roughness
    float eta;  ///< `ThinFresnel`'s clamped IOR
    float thickness, prob_clamp;
    Vec3 sigma_t;
    Vec3 refl_tint, refr_tint;  ///< `clamped(0, 1)` by the CPU's constructor
    Vec3 X, Y, Z;               ///< `Frame(visible_normal, T)`
};

inline void thin_begin_vk (ThinVK& t, const ClosureEntryVK& e, const Vec3& wo,
                           float path_rough)
{
#pragma clang fp contract(off)
    // `globals.regularize_roughness(CLAMP(data.roughness, 0, 1))`
    float rough = e.xalpha;
    rough       = rough < 0.0f ? 0.0f : (rough > 1.0f ? 1.0f : rough);
    rough       = 1.0f - (1.0f - rough) * (1.0f - path_rough);
    t.d.roughness = rough;
    // `GGXDist(rough, aniso)` (microfacet_tools_decl.h): the alphas are the
    // squared roughness split by the anisotropy, floored at ALPHA_MIN.
    const float r2 = rough * rough;
    t.d.ax = bmaxf (r2 * (1.0f + e.aniso), 1e-5f);
    t.d.ay = bmaxf (r2 * (1.0f - e.aniso), 1e-5f);
    t.eta         = vk_clampf (e.eta, kThinIorMin, kThinIorMax);
    t.thickness   = e.thickness;
    t.prob_clamp  = e.prob_clamp;
    t.sigma_t     = e.sigma_t;
    t.refl_tint   = mk (vk_clampf (e.refl_tint.x, 0.0f, 1.0f),
                        vk_clampf (e.refl_tint.y, 0.0f, 1.0f),
                        vk_clampf (e.refl_tint.z, 0.0f, 1.0f));
    t.refr_tint   = mk (vk_clampf (e.refr_tint.x, 0.0f, 1.0f),
                        vk_clampf (e.refr_tint.y, 0.0f, 1.0f),
                        vk_clampf (e.refr_tint.z, 0.0f, 1.0f));
    // `Base(lobe, globals.visible_normal(data.N), data.T, ...)`
    t.Z = visible_normal_vk (wo, e.N);
    mx_conductor_frame (t.Z, e.U, t.X, t.Y);
}

/// `ThinMicrofacet::fresnel_prob` (bsdf_thinlayer_impl.h:198-205).
inline float thin_fresnel_prob_vk (float prob_clamp, float f)
{
    const float safe = vk_clampf (f, 0.2f, 0.8f);
    return (1.0f - prob_clamp) * f + prob_clamp * safe;
}

/// `ThinMicrofacet::refraction_slope_scale` (bsdf_thinlayer_impl.h:242-278): how
/// much narrower the micro-normal a refraction sees is, from the Belcour
/// entry/exit Jacobians, capped so the implied roughness never exceeds one.
inline float thin_refr_scale_vk (const ThinVK& t, float cosNO)
{
#pragma clang fp contract(off)
    cosNO = bminf (cosNO, 1.0f);
    const float inveta = 1.0f / t.eta;
    float s            = 1.0f - cosNO * cosNO;
    s                  = s > 0.0f ? s : 0.0f;
    const float sinNI  = inveta * __builtin_sqrtf (s);
    if (sinNI > 1.0f)
        return 1.0f;
    const float cosNI = -__builtin_sqrtf (bmaxf (1.0f - sinNI * sinNI, 0.0f));
    const float jentry = 1.0f + inveta * (cosNO / cosNI);
    const float jexit  = 1.0f + t.eta * (cosNI / cosNO);
    const float var    = (jentry * jentry + jexit * jexit) / 4.0f;
    const float maxs   = 1.0f / t.d.roughness;
    const float ret    = __builtin_sqrtf (var / cosNO);
    return ret < maxs ? ret : maxs;
}

/// `ThinMicrofacet::scale_slopes` (bsdf_thinlayer_impl.h:280-285).
inline Vec3 thin_scale_slopes_vk (const Vec3& m, float s)
{
    return normalize (mk (m.x * s, m.y * s, m.z));
}

/// `ThinMicrofacet::attenuation` (bsdf_thinlayer_impl.h:287-323): the per-channel
/// energy the slab sends back and through, `Rout/Tin` from the surface Fresnel,
/// `Rin` from the internal one, over `d = thickness * LERP(rough, 1/cosNR, 2.2)`
/// of absorbing glass.  `m` is the micro-normal the scatter is measured against.
inline void thin_atten_vk (const ThinVK& t, const Vec3& wo, const Vec3& m,
                           Vec3& refl, Vec3& refr)
{
#pragma clang fp contract(off)
    const Vec3  wr    = thin_refract_vk (wo, m, t.eta);
    const float cosNO = bminf (dot (wo, m), 1.0f);
    const float cosNR = vk_clampf (-wr.z, 0.0f, 1.0f);
    const float invC  = 1.0f / bmaxf (cosNR, 1e-6f);
    const float d     = t.thickness
                    * ((1.0f - t.d.roughness) * invC
                       + t.d.roughness * kThinAvgInvCos);
    const float Rout = thin_fresnel_vk (t.eta, cosNO);
    const float Tin  = 1.0f - Rout;
    const float fin  = fresnel_dielectric_vk (cosNR, 1.0f / t.eta);
    const float Rin  = (1.0f - t.d.roughness) * fin
                    + t.d.roughness * thin_avg_fresnel_vk (1.0f / t.eta);
    float A[3];
    A[0] = (d > 0.0f && t.sigma_t.x > 0.0f) ? __builtin_expf (-d * t.sigma_t.x)
                                            : 1.0f;
    A[1] = (d > 0.0f && t.sigma_t.y > 0.0f) ? __builtin_expf (-d * t.sigma_t.y)
                                            : 1.0f;
    A[2] = (d > 0.0f && t.sigma_t.z > 0.0f) ? __builtin_expf (-d * t.sigma_t.z)
                                            : 1.0f;
    refl = mk (thin_refl_series_vk (Rout, Tin, Rin, A[0]),
               thin_refl_series_vk (Rout, Tin, Rin, A[1]),
               thin_refl_series_vk (Rout, Tin, Rin, A[2]));
    refr = mk (thin_refr_series_vk (Rout, Tin, Rin, A[0]),
               thin_refr_series_vk (Rout, Tin, Rin, A[1]),
               thin_refr_series_vk (Rout, Tin, Rin, A[2]));
}

/// `ThinLayerLobe::get_diff_trans` (bsdf_thinlayer_impl.h:426-452): the tints of
/// the energy-compensation cosine lobe, on both sides, over the average travel
/// `thickness * AVG_INV_COS`.  `Tf/Tb` are the surface's average transmittance
/// from both sides and `x` balances them for reciprocity.
inline void thin_diff_trans_vk (const ThinVK& t, Vec3& diff, Vec3& trans)
{
#pragma clang fp contract(off)
    const float af  = thin_avg_fresnel_vk (t.eta);  // ThinFresnel::avgf
    const float ai  = thin_avg_fresnel_vk (1.0f / t.eta);
    const float Tf  = 1.0f - af, Tb = 1.0f - ai;
    const float e2  = t.eta * t.eta;
    const float x   = Tb * e2 / (Tf + Tb * e2);
    const float Tout = Tb * (1.0f - x), Tin = Tf * x;
    const float Rout = 1.0f - Tin, Rin = 1.0f - Tout;
    const float avgd = t.thickness * kThinAvgInvCos;
    float A[3];
    A[0] = __builtin_expf (-avgd * t.sigma_t.x);
    A[1] = __builtin_expf (-avgd * t.sigma_t.y);
    A[2] = __builtin_expf (-avgd * t.sigma_t.z);
    diff  = mk (thin_refl_series_vk (Rout, Tin, Rin, A[0]),
                thin_refl_series_vk (Rout, Tin, Rin, A[1]),
                thin_refl_series_vk (Rout, Tin, Rin, A[2]));
    trans = mk (thin_refr_series_vk (Rout, Tin, Rin, A[0]),
                thin_refr_series_vk (Rout, Tin, Rin, A[1]),
                thin_refr_series_vk (Rout, Tin, Rin, A[2]));
}

/// `Sample::update` (bsdf_impl.h:17-38) with BSDL's own `PDF_MIN` gate -- the
/// mixture's `cpdf` has to clear 1e-6 to take part, which is stricter than
/// `mis_update_eval_vk`'s FLT_MIN and is what the CPU's two `update` calls in
/// `eval_impl` do.
inline void thin_mis_update_vk (Vec3& w, float& pdf, Vec3 ow, float opdf,
                                float cpdf)
{
    if (cpdf > 1e-6f) {  // BSDL::PDF_MIN
        opdf *= cpdf;
        ow = mul (ow, 1.0f / cpdf);
        float mis;
        if (opdf == pdf)
            mis = 0.5f;
        else if (opdf < pdf)
            mis = 1.0f - 1.0f / (1.0f + opdf / pdf);
        else
            mis = 1.0f / (1.0f + pdf / opdf);
        w = add (mul (w, 1.0f - mis), mul (ow, mis));
        pdf += opdf;
    }
}

/// `ThinLayerLobe::eval_ec_lobe` (bsdf_thinlayer_impl.h:461-475): the cosine
/// lobe's contribution at one direction, `Eo |cos| / pi`, tinted by the side the
/// direction belongs to and weighted by that side's share of the two series.
inline void thin_ec_lobe_vk (Vec3& w, float& pdf, const Vec3& wi,
                             const Vec3& diff, const Vec3& trans, float Tprob,
                             float Eo)
{
    const bool  back      = wi.z <= 0.0f;
    const float side_prob = back ? Tprob : 1.0f - Tprob;
    if (side_prob == 0.0f)
        return;
    const float dpdf = Eo * __builtin_fabsf (wi.z) * kOneOverPi;
    thin_mis_update_vk (w, pdf, back ? trans : diff, dpdf, side_prob);
}

/// `ThinMicrofacet::eval(wo, m, wi, ...)` (bsdf_thinlayer_impl.h:207-240): the
/// scattering weight and pdf for a *given* micro-normal and the two series'
/// attenuations.  `scale` is the refraction slope scale the caller used to build
/// `m` (the pdf carries its Jacobian).
inline bool thin_eval_at_m_vk (const ThinVK& t, const Vec3& wo, const Vec3& m,
                               const Vec3& wi, const Vec3& refl,
                               const Vec3& refr, float scale, Vec3& weight,
                               float& pdf)
{
#pragma clang fp contract(off)
    const bool  isrefl = wi.z > 0.0f;
    float mx = refl.x, mt_ = refr.x;
    mx = refl.y > mx ? refl.y : mx;
    mx = refl.z > mx ? refl.z : mx;
    mt_ = refr.y > mt_ ? refr.y : mt_;
    mt_ = refr.z > mt_ ? refr.z : mt_;
    const float R = mx, T = mt_;
    const float F = R / bmaxf (R + T, 1.17549435e-38f);
    const float P = thin_fresnel_prob_vk (t.prob_clamp, isrefl ? F : 1.0f - F);
    if (P < 1e-6f)
        return false;
    const Vec3  wif   = mk (wi.x, wi.y, __builtin_fabsf (wi.z));
    const float cosNO = wo.z;
    const float cosNM = m.z;
    float sin2        = 1.0f - bminf (cosNM * cosNM, 1.0f);
    sin2              = sin2 > 0.0f ? sin2 : 0.0f;
    const float sinNM = __builtin_sqrtf (sin2);
    const float jz    = scale * sinNM;
    const float tmp   = __builtin_sqrtf (jz * jz + cosNM * cosNM);
    const float J     = isrefl ? 1.0f : tmp * tmp * tmp / (scale * scale);
    const float D     = ggx_D_vk (t.d, m);
    const float G1    = ggx_G1_vk (t.d, wo);
    const float out   = ggx_G2_G1_vk (t.d, wif, wo) / P;
    pdf               = G1 * D * J * P / (4.0f * cosNO);
    weight            = mul (isrefl ? refl : refr, out);
    return true;
}

/// `ThinMicrofacet::eval(wo, wi, doreflect, dorefract)` (bsdf_thinlayer_impl.h:
/// 143-164): pick the micro-normal from the *flipped* half vector, with the
/// slopes rescaled when the direction is on the transmission side.
inline bool thin_spec_eval_vk (const ThinVK& t, const Vec3& wo, const Vec3& wi,
                               Vec3& weight, float& pdf)
{
#pragma clang fp contract(off)
    weight = mk (0.0f, 0.0f, 0.0f);
    pdf    = 0.0f;
    const Vec3 wif = mk (wi.x, wi.y, __builtin_fabsf (wi.z));
    Vec3 mt        = add (wo, wif);
    const float l2 = dot (mt, mt);
    if (!(l2 > 0.0f))
        return false;
    mt = mul (mt, 1.0f / __builtin_sqrtf (l2));
    const float scale = thin_refr_scale_vk (t, wo.z);
    const Vec3 m = wi.z > 0.0f ? mt : thin_scale_slopes_vk (mt, 1.0f / scale);
    if (wi.z == 0.0f || wo.z == 0.0f || dot (m, wo) <= 0.0f
        || dot (mt, wo) <= 0.0f)
        return false;
    Vec3 refl, refr;
    thin_atten_vk (t, wo, m, refl, refr);
    return thin_eval_at_m_vk (t, wo, m, wi, refl, refr, scale, weight, pdf);
}

/// `square_to_unit_disc` (tools.h:532-560), device side: Clarberg's equal-area
/// quadrant mapping.  `GGXDist::sample` draws its micro-normal through it, and
/// getting it right matters more than it looks: a different square-to-disk
/// bijection lands on a different point for the same two random numbers, and on
/// a near-specular slab (`rough = 0.001` in render-spi-thinlayer) that is a
/// different reflection of the environment -- the whole image then differs by
/// sampling noise instead of by the BRDF.
inline void square_to_unit_disk_vk (float& x, float& y, float randu,
                                    float randv)
{
#pragma clang fp contract(off)
    const float a = 2.0f * randu - 1.0f, qa = __builtin_fabsf (a);
    const float b = 2.0f * randv - 1.0f, qb = __builtin_fabsf (b);
    const float rad = qa > qb ? qa : qb;
    const float phi = qa > qb ? (qb / qa)
                              : ((qa == qb) ? 1.0f : 2.0f - qa / qb);
    x = __builtin_copysignf (rad * fast_cos_quadrant_vk (phi), a);
    y = __builtin_copysignf (rad * fast_sin_quadrant_vk (phi), b);
}

/// `GGXDist::sample` (microfacet_tools_impl.h:50-70): Walter's ellipsoidal NDF
/// draw -- the plain one, not the bounded VNDF the MaterialX lobes use.
inline Vec3 thin_ggx_sample_vk (const GgxVK& d, const Vec3& wo, float rx,
                                float ry)
{
#pragma clang fp contract(off)
    const Vec3 V = normalize (mk (d.ax * wo.x, d.ay * wo.y, wo.z));
    const Vec3 T1 = V.z < 0.9999f ? normalize (mk (V.y, -V.x, 0.0f))
                                  : mk (1.0f, 0.0f, 0.0f);
    const Vec3 T2 = cross (T1, V);
    float px, py;
    square_to_unit_disk_vk (px, py, rx, ry);
    const float s   = 0.5f * (1.0f + V.z);
    const float p2o = s * py + (1.0f - s) * __builtin_sqrtf (1.0f - px * px);
    float p3        = 1.0f - px * px - p2o * p2o;
    p3              = p3 > 0.0f ? __builtin_sqrtf (p3) : 0.0f;
    const Vec3 N = add (add (mul (T1, px), mul (T2, p2o)), mul (V, p3));
    return normalize (mk (d.ax * N.x, d.ay * N.y, bmaxf (N.z, 0.0f)));
}

/// `ThinMicrofacet::sample` (bsdf_thinlayer_impl.h:166-196): draw the
/// micro-normal, split on the pseudo-Fresnel the series imply, then reflect --
/// negating z for the transmission half.
inline bool thin_spec_sample_vk (const ThinVK& t, const Vec3& wo, float rx,
                                 float ry, float rz, Vec3& wi, Vec3& weight,
                                 float& pdf)
{
#pragma clang fp contract(off)
    weight = mk (0.0f, 0.0f, 0.0f);
    pdf    = 0.0f;
    const Vec3 m = thin_ggx_sample_vk (t.d, wo, rx, ry);
    if (dot (wo, m) <= 0.0f)
        return false;
    Vec3 refl, refr;
    thin_atten_vk (t, wo, m, refl, refr);
    float R = refl.x, T = refr.x;
    R       = refl.y > R ? refl.y : R;
    R       = refl.z > R ? refl.z : R;
    T       = refr.y > T ? refr.y : T;
    T       = refr.z > T ? refr.z : T;
    const float F     = R / bmaxf (R + T, 1.17549435e-38f);
    const float P     = thin_fresnel_prob_vk (t.prob_clamp, F);
    const bool  isrefl = rz < P;
    const float scale  = thin_refr_scale_vk (t, wo.z);
    const Vec3  mt     = isrefl ? m : thin_scale_slopes_vk (m, scale);
    if (dot (wo, mt) <= 0.0f)
        return false;
    const Vec3 wif = add (mul (mt, 2.0f * dot (mt, wo)), mul (wo, -1.0f));
    wi             = isrefl ? wif : mk (wif.x, wif.y, -wif.z);
    if ((isrefl && wi.z <= 0.0f) || (!isrefl && wi.z >= 0.0f))
        return false;
    return thin_eval_at_m_vk (t, wo, m, wi, refl, refr, scale, weight, pdf);
}

/// `Sample::stretch` (bsdf_impl.h:40-45).
inline float thin_stretch_vk (float x, float min, float length)
{
    const float q = (x - min) / length;
    return q < 0.99999994f ? q : 0.99999994f;  // ALMOSTONE
}

/// `ThinLayerLobe::eval_impl` (bsdf_thinlayer_impl.h:362-385) in world space:
/// the sphere of directions is the lobe's own frame, so `wo`/`wi` are rotated in,
/// everything below works on the local pair, and the result is a colour weight.
inline void thin_eval_vk (VK_GLOBAL const FrameParams* fp,
                          const ClosureEntryVK& e, const Vec3& wov,
                          const Vec3& wi, Vec3& weight, float& pdf,
                          float path_rough)
{
#pragma clang fp contract(off)
    weight = mk (0.0f, 0.0f, 0.0f);
    pdf    = 0.0f;
    ThinVK t;
    thin_begin_vk (t, e, wov, path_rough);
    const Vec3 wo  = mk (dot (t.X, wov), dot (t.Y, wov), dot (t.Z, wov));
    const Vec3 lwi = mk (dot (t.X, wi), dot (t.Y, wi), dot (t.Z, wi));
    if (!(wo.z > 0.0f) || lwi.z == 0.0f)
        return;
    Vec3 diff, trans;
    thin_diff_trans_vk (t, diff, trans);
    float R = diff.x, T = trans.x;
    R       = diff.y > R ? diff.y : R;
    R       = diff.z > R ? diff.z : R;
    T       = trans.y > T ? trans.y : T;
    T       = trans.z > T ? trans.z : T;
    const float Tprob = T / bmaxf (R + T, 1.17549435e-38f);
    const float Eo    = thin_eo_vk (fp, t.d.roughness,
                                    thin_fresnel_index_vk (t.eta),
                                    vk_clampf (wo.z, 0.0f, 1.0f));
    const float PE    = Eo;  // `both`: the wrapper always asks for refl + refr
    Vec3  w = mk (0.0f, 0.0f, 0.0f);
    float p = 0.0f;
    Vec3  sw;
    float sp;
    thin_spec_eval_vk (t, wo, lwi, sw, sp);
    thin_mis_update_vk (w, p, sw, sp, 1.0f - PE);
    thin_ec_lobe_vk (w, p, lwi, diff, trans, Tprob, Eo);
    weight = mulv (w, lwi.z > 0.0f ? t.refl_tint : t.refr_tint);
    pdf    = p;
}

/// `ThinLayerLobe::sample_impl` (bsdf_thinlayer_impl.h:387-424): draw the
/// specular half with probability `1 - PE`, else the cosine lobe, and MIS-fold
/// the other one in.  The returned roughness is the lobe's own for a
/// transmission side (`sum_max(rough, rough, 1)`), which is what widens the
/// *next* bounce's lobe through `regularize_roughness`.
inline bool thin_sample_vk (VK_GLOBAL const FrameParams* fp,
                            const ClosureEntryVK& e, const Vec3& wov, float rx,
                            float ry, float rz, Vec3& wi, Vec3& weight,
                            float& pdf, float& lobe_rough, float path_rough)
{
#pragma clang fp contract(off)
    weight = mk (0.0f, 0.0f, 0.0f);
    pdf    = 0.0f;
    ThinVK t;
    thin_begin_vk (t, e, wov, path_rough);
    const Vec3 wo = mk (dot (t.X, wov), dot (t.Y, wov), dot (t.Z, wov));
    if (!(wo.z > 0.0f))
        return false;
    Vec3 diff, trans;
    thin_diff_trans_vk (t, diff, trans);
    float R = diff.x, T = trans.x;
    R       = diff.y > R ? diff.y : R;
    R       = diff.z > R ? diff.z : R;
    T       = trans.y > T ? trans.y : T;
    T       = trans.z > T ? trans.z : T;
    const float Tprob = T / bmaxf (R + T, 1.17549435e-38f);
    const float Eo    = thin_eo_vk (fp, t.d.roughness,
                                    thin_fresnel_index_vk (t.eta),
                                    vk_clampf (wo.z, 0.0f, 1.0f));
    const float PE    = bminf (Eo, 0.99999994f);  // `stretch` divides by 1 - PE
    Vec3  w = mk (0.0f, 0.0f, 0.0f);
    float p = 0.0f;
    Vec3  lwi;
    Vec3  sw;
    float sp;
    if (rx < 1.0f - PE) {
        const float ux = thin_stretch_vk (rx, 0.0f, 1.0f - PE);
        if (!thin_spec_sample_vk (t, wo, ux, ry, rz, lwi, sw, sp))
            return false;
        thin_mis_update_vk (w, p, sw, sp, 1.0f - PE);
        thin_ec_lobe_vk (w, p, lwi, diff, trans, Tprob, Eo);
    } else {
        const float ux  = thin_stretch_vk (rx, 1.0f - PE, PE);
        // `!(!dorefract || (both && rnd.z >= Tprob))` with both halves allowed:
        // the cosine lobe lands under the surface (transmission) for the first
        // `Tprob` of the draw, exactly like the CPU picks its side.
        const bool back = rz < Tprob;
        const Vec3  l    = cos_hemisphere_local_vk (ux, ry);
        lwi              = back ? mk (l.x, l.y, -l.z) : l;
        thin_ec_lobe_vk (w, p, lwi, diff, trans, Tprob, Eo);
        thin_spec_eval_vk (t, wo, lwi, sw, sp);
        thin_mis_update_vk (w, p, sw, sp, 1.0f - PE);
    }
    const float cosNI = lwi.z;
    weight            = mulv (w, cosNI > 0.0f ? t.refl_tint : t.refr_tint);
    pdf               = p;
    wi = add (add (mul (t.X, lwi.x), mul (t.Y, lwi.y)), mul (t.Z, lwi.z));
    // `sum_max(roughness, cosNI < 0 ? roughness : 0, 1.0)`
    const float a = t.d.roughness;
    const float b = cosNI < 0.0f ? t.d.roughness : 0.0f;
    const float hi = a > b ? a : b, lo = a > b ? b : a;
    lobe_rough     = hi + (1.0f - hi) * lo;
    return true;
}


/// One component's `eval(wo, wi)` -- weight already multiplied by the
/// component's branch weight, plus its solid-angle pdf.  `n` is the shading
/// normal the diffuse lobe is defined on (testrender's DiffuseParams.N stores
/// the same vector the shader wrote).  `CS` gates the families at compile time.
template <unsigned CS>
inline Vec3 component_eval (VK_GLOBAL const FrameParams* fp,
                            const ClosureEntryVK& e, const WardVK& wardp,
                            const Vec3& wov, const Vec3& wi, const Vec3& n,
                            float& pdf, float path_rough)
{
    pdf = 0.0f;
    if constexpr (CS & CS_DIFF) {
        if (e.id == DIFFUSE_ID_VK) {
            float NL = dot (n, wi);
            pdf      = (NL > 0.0f ? NL : 0.0f) * 0.31830988618f;  // 1/pi
            return e.w;
        }
    }
    if constexpr (CS & CS_ON) {
        if (e.id == OREN_NAYAR_ID_VK) {
            float lw = 0.0f, lp = 0.0f;
            on_eval_vk (e, wov, wi, lw, lp);
            pdf = lp;
            return mul (e.w, lw);
        }
    }
    if constexpr (CS & CS_WARD) {
        if (e.id == WARD_ID_VK) {
            Vec3 wv;
            float p = 0.0f;
            ward_eval_vk (wardp, wov, wi, wv, p);
            pdf = p;
            return mulv (e.w, wv);
        }
    }
    if constexpr (CS & CS_MF) {
        if (e.id == MICROFACET_ID_VK) {
            float lw = 0.0f;
            mf_eval_vk (e, wov, wi, lw, pdf);
            return mul (e.w, lw);
        }
    }
    if constexpr (CS & CS_PHONG) {
        if (e.id == PHONG_ID_VK) {
            float lw = 0.0f, lp = 0.0f;
            phong_eval_vk (e, wov, wi, lw, lp);
            pdf = lp;
            return mul (e.w, lw);
        }
    }
    if constexpr (CS & CS_MXC) {
        if (e.id == MX_CONDUCTOR_ID_VK) {
            // The conductor's weight is a colour (its Fresnel term is
            // per-channel), so it cannot come back through the scalar path.
            Vec3 lw;
            float lp = 0.0f;
            mx_conductor_eval_vk (fp, e, wov, wi, lw, lp, path_rough);
            pdf = lp;
            return mulv (e.w, lw);
        }
    }
    if constexpr (CS & CS_MXD) {
        if (e.id == MX_DIELECTRIC_ID_VK || e.id == MX_SCHLICK_ID_VK) {
            // Both flavours of either: `mx_dielectric_eval_vk` answers for the
            // reflection half (`wi.z > 0`) and for the transmitted one, which
            // is what light sampling needs to reach the environment *through*
            // the glass.  The old `refr_tint` guard here dropped every NEE
            // contribution of a transmissive dielectric, i.e. all the sun
            // reflections and the transmitted light sampling.
            Vec3 lw;
            float lp = 0.0f;
            mx_dielectric_eval_vk (fp, e, wov, wi, lw, lp, path_rough);
            pdf = lp;
            return mulv (e.w, lw);
        }
    }
    if constexpr (CS == CS_ALL) {
        // See closure_entry_albedo: sheen and `oren_nayar_diffuse_bsdf` live
        // only in the `_all` kernels.
        if (e.id == MX_SHEEN_ID_VK) {
            Vec3 lw;
            float lp = 0.0f;
            sheen_eval_vk (fp, e, wov, wi, path_rough, lw, lp);
            pdf = lp;
            return mulv (e.w, lw);
        }
        if (e.id == MX_OREN_NAYAR_DIFFUSE_ID_VK) {
            Vec3 lw;
            float lp = 0.0f;
            mx_on_eval_vk (e, wov, wi, lw, lp);
            pdf = lp;
            return mulv (e.w, lw);
        }
        if (e.id == MX_BURLEY_DIFFUSE_ID_VK) {
            Vec3 lw;
            float lp = 0.0f;
            burley_eval_vk (e, wov, wi, lw, lp);
            pdf = lp;
            return mulv (e.w, lw);
        }
        if (e.id == SPI_THINLAYER_ID_VK) {
            // `SpiThinLayer::eval` (shading.cpp:120-125): a colour weight, both
            // halves plus the energy-compensation cosine lobe, all inside the
            // lobe's own frame.
            Vec3 lw;
            float lp = 0.0f;
            thin_eval_vk (fp, e, wov, wi, lw, lp, path_rough);
            pdf = lp;
            return mulv (e.w, lw);
        }
    }
    return mk (0.0f, 0.0f, 0.0f);
}


/// `CompositeBSDF::eval` + the MIS bookkeeping of the light-sampling path
/// (`MIS::update_eval`, sampling.h:173-208): the sum over *every* component of
/// the slot, each folded in with its own pick probability `b` = `pdfs[i]` from
/// `prepare`, which is what turns `weight` into the mixture's f/pdf-normalised
/// quantity and the accumulated `pdf` into the mixture's.
///
/// The loop runs over the frame-buffer slots rather than over a local array,
/// for the reason spelled out in `kClosureSlots` (vulkan_types.h): the index is
/// then a computed index into a storage buffer, not an `OpPtrAccessChain` on a
/// private array.  Emitters are skipped, exactly as `eval` skips them -- their
/// contribution is the self-emission term the caller already added, and their
/// eval is a zero `(weight, pdf)` pair.
template <unsigned CS>
inline void nee_eval_vk (VK_GLOBAL ShaderGlobals* sg,
                         VK_GLOBAL const FrameParams* fp, GlobalPtr base,
                         unsigned pix, int ncomp, const WardVK& wardp,
                         const Vec3& wov, const Vec3& wi, const Vec3& n,
                         float path_rough, Vec3& w, float& pdf)
{
    (void)sg;  // arena anchor; see sample_cosine_hemisphere
    w   = mk (0.0f, 0.0f, 0.0f);
    pdf = 0.0f;
    for (int i = 0; i < ncomp; ++i) {
        const ClosureEntryVK e = ce_load (base, fp, pix, i);
        if (e.id == EMISSION_ID_VK || e.id == BACKGROUND_ID_VK)
            continue;
        float lp      = 0.0f;
        const Vec3 lw = component_eval<CS> (fp, e, wardp, wov, wi, n, lp,
                                            path_rough);
        mis_update_eval_vk (w, pdf, lw, lp, ce_mass (base, fp, pix, i));
    }
}


/// `BSDF::sample` for one component of the mixture: the lobe the cdf picked
/// draws its own direction and reports its `(weight, pdf)` pair, together with
/// the roughness it hands to the next bounce (`BSDF::Sample::roughness`, i.e.
/// the alpha `Base(...)` stored in the lobe).
///
/// Returns 0 when this kernel does not carry the component's family: the caller
/// then drops the path, exactly as `CompositeBSDF::sample` drops a sample whose
/// pdf came back zero.
///
/// The families are gated by `CS` at compile time (`if constexpr`), so a kernel
/// only inlines the samplers its material set can actually produce.
template <unsigned CS>
inline int lobe_sample_vk (VK_GLOBAL ShaderGlobals* sg,
                           VK_GLOBAL const FrameParams* fp,
                           const ClosureEntryVK& e, const WardVK& wardp,
                           const Vec3& wov, const Vec3& n, float u1, float ry,
                           float rz, float path_rough, Vec3& wi, Vec3& sw,
                           float& spdf, float& lobe_rough)
{
    (void)sg;  // arena anchor; see sample_cosine_hemisphere
    spdf = 0.0f;
    wi   = mul (wov, -1.0f);
    // ---- delta lobes ------------------------------------------------------
    if (e.id == TRANSPARENT_ID_VK) {
        // A Transparent lobe has exactly one direction -- the incident one,
        // straight through -- a throughput of one and an infinite pdf
        // (shading.cpp:1055-1070).  The medium stack also produces it,
        // replacing a dielectric that lost the priority test.
        wi   = mul (wov, -1.0f);
        sw   = mk (1.0f, 1.0f, 1.0f);
        spdf = inf ();
        return 1;
    }
    if (e.id == REFLECTION_ID_VK || e.id == FRESNEL_REFLECTION_ID_VK) {
        // Reflection::sample: the reflected direction is the only one there
        // is, and the lobe's weight is its Fresnel term.
        const float cosNO = dot (e.N, wov);
        if (cosNO > 0.0f) {
            wi   = sub (mul (e.N, 2.0f * cosNO), wov);
            const float F = fresnel_dielectric_vk (cosNO, e.eta);
            sw   = mk (F, F, F);
            spdf = inf ();
        }
        return 1;
    }
    if (e.id == REFRACTION_ID_VK) {
        const float Ft = fresnel_refraction_vk (mul (wov, -1.0f), e.N, e.eta,
                                                wi);
        sw   = mk (Ft, Ft, Ft);
        spdf = inf ();
        return 1;
    }
    // ---- diffuse / glossy families ---------------------------------------
    if constexpr (CS & CS_DIFF) {
        if (e.id == DIFFUSE_ID_VK) {
            // The cosine sample must use the same normal the diffuse eval is
            // defined on (`n`), the way `Diffuse::sample` uses `DiffuseParams.N`.
            // `e.N` is not filled in for a diffuse component: it is a zero
            // vector, and the Pixar basis of a zero normal samples a fixed
            // world hemisphere instead of the one around the surface -- which
            // put rays under the surface.
            float pc = 0.0f;
            wi       = sample_cosine_hemisphere (sg, n, u1, ry, pc);
            spdf     = pc;
            sw       = mk (1.0f, 1.0f, 1.0f);
            // `Diffuse::sample` reports roughness 1 (shading.cpp:316): a
            // Lambert lobe is by definition fully rough, so the path is "rough"
            // from here on.  That is not cosmetic -- `regularize_roughness`
            // widens the *next* glossy lobe to alpha 1 whenever it sees a path
            // roughness of 1, which turns the glass seen through a diffuse
            // bounce into a broad refracted smear.
            lobe_rough = 1.0f;
            return 1;
        }
    }
    if constexpr (CS & CS_ON) {
        if (e.id == OREN_NAYAR_ID_VK) {
            // OrenNayarDiffuseLobe::sample_impl: cosine hemisphere about the
            // lobe's visible normal, then eval there.  The direction pdf is
            // Lambert's, so only the weight differs from the diffuse branch
            // (`f` instead of 1).
            float ow = 0.0f;
            float op = 0.0f;
            on_sample_vk (e, wov, u1, ry, wi, ow, op);
            sw         = mk (ow, ow, ow);
            spdf       = op;
            lobe_rough = 1.0f;  // `Base(lobe, N, 1.0f, ...)`
            return 1;
        }
    }
    if constexpr (CS & CS_WARD) {
        if (e.id == WARD_ID_VK) {
            Vec3 wv;
            ward_sample_vk (wardp, wov, u1, ry, wi, wv, spdf);
            sw = wv;
            return 1;
        }
    }
    if constexpr (CS & CS_PHONG) {
        if (e.id == PHONG_ID_VK) {
            // Phong::sample (shading.cpp:342-360): the lobe's own cosine-power
            // draw around the mirror direction, then eval at that direction.
            float pweight = 0.0f;
            phong_sample_vk (e, wov, u1, ry, wi, pweight, spdf);
            sw = mk (pweight, pweight, pweight);
            return 1;
        }
    }
    if constexpr (CS & CS_MF) {
        if (e.id == MICROFACET_ID_VK) {
            float lw = 0.0f;
            mf_sample_vk (e, wov, u1, ry, rz, wi, lw, spdf);
            sw = mk (lw, lw, lw);
            // The CPU's MicrofacetBSDF reports `d.roughness()`, i.e. the larger
            // alpha of the Beckmann slope it built (microfacet_tools_impl.h:224).
            lobe_rough = e.xalpha > e.yalpha ? e.xalpha : e.yalpha;
            return 1;
        }
    }
    if constexpr (CS & CS_MXC) {
        if (e.id == MX_CONDUCTOR_ID_VK) {
            // sample_turquin_microms_reflection: the bounded VNDF draw, the
            // reflection, then the full BRDF eval at that direction.  The
            // weight is a colour (the Fresnel term is per channel).
            Vec3 ow;
            mx_conductor_sample_vk (fp, e, wov, u1, ry, wi, ow, spdf,
                                    lobe_rough, path_rough);
            sw = ow;
            return 1;
        }
    }
    if constexpr (CS & CS_MXD) {
        if (e.id == MX_DIELECTRIC_ID_VK || e.id == MX_SCHLICK_ID_VK) {
            // All of them sample like the conductor: draw a micro normal
            // from the bounded VNDF, then reflect or refract off it
            // (`DielectricBSDF::sample`).
            Vec3 dw;
            mx_dielectric_sample_vk (fp, e, wov, u1, ry, rz, wi, dw, spdf,
                                     lobe_rough, path_rough);
            sw = dw;
            return 1;
        }
    }
    if constexpr (CS == CS_ALL) {
        // Sheen and `oren_nayar_diffuse_bsdf` have no dedicated set bit: the
        // module builder maps their ids onto kClosureSetAll, so only the `_all`
        // kernels carry them (see closure_entry_albedo).
        if (e.id == MX_SHEEN_ID_VK) {
            sheen_sample_vk (fp, e, wov, u1, ry, path_rough, wi, sw, spdf);
            // `Base::roughness()`, not the distribution's floored alpha
            lobe_rough = sheen_reg_rough_vk (e, path_rough);
            return 1;
        }
        if (e.id == MX_OREN_NAYAR_DIFFUSE_ID_VK) {
            mx_on_sample_vk (e, wov, u1, ry, wi, sw, spdf);
            lobe_rough = 1.0f;  // `Base(lobe, N, 1.0f, ...)`
            return 1;
        }
        if (e.id == MX_BURLEY_DIFFUSE_ID_VK) {
            burley_sample_vk (e, wov, u1, ry, wi, sw, spdf);
            lobe_rough = 1.0f;  // `Base(lobe, N, 1.0f, ...)`
            return 1;
        }
        if (e.id == SPI_THINLAYER_ID_VK) {
            // `SpiThinLayer::sample`: the mixture of the micro-facet draw and the
            // cosine lobe the series leaves behind, then the tint.  Its
            // roughness is the lobe's own (widened for a transmission side),
            // not a constant: that is what `regularize_roughness` reads next.
            float lr = 0.0f;
            if (!thin_sample_vk (fp, e, wov, u1, ry, rz, wi, sw, spdf, lr,
                                 path_rough))
                return 0;
            lobe_rough = lr;
            return 1;
        }
    }
    return 0;
}


/// optics.h:34, verbatim: the refracted direction and its Fresnel term, with
/// the total-internal-reflection case returning zero weight.
inline float
fresnel_refraction_vk (const Vec3& I, const Vec3& N, float eta, Vec3& T)
{
    float cosi = -dot (I, N);
    Vec3 Nn;
    float neta;
    if (cosi > 0.0f) {
        neta = 1.0f / eta;
        Nn   = N;
    } else {
        cosi = -cosi;
        neta = eta;
        Nn   = mul (N, -1.0f);
    }
    float arg = 1.0f - (neta * neta * (1.0f - cosi * cosi));
    if (arg >= 0.0f) {
        float dnp = __builtin_sqrtf (arg);
        float nK  = (neta * cosi) - dnp;
        T         = add (mul (I, neta), mul (Nn, nK));
        return 1.0f - fresnel_dielectric_vk (cosi, eta);
    }
    T = mk (0.0f, 0.0f, 0.0f);
    return 0.0f;
}


/// Sum a background shader's closure tree the way the CPU's
/// process_background_closure() does (src/testrender/shading.cpp:1711): MUL
/// folds a colour into the branch weight, ADD splits the branch, and a
/// BACKGROUND component contributes `weight * colour`.  Anything else is
/// ignored, exactly like the CPU evaluator -- a background shader's Ci is a set
/// of BACKGROUND closures, and an emitter that happens to sit in the tree
/// contributes nothing there.
inline Vec3 background_closure_color(VK_GLOBAL ShaderGlobals* sg, long long root)
{
    Vec3 acc = mk(0.0f, 0.0f, 0.0f);
    if (root < 0)
        return acc;

    long long stack_off[16];
    Vec3 stack_w[16];
    int sp        = 0;
    long long cur = root;
    Vec3 branch   = mk(1.0f, 1.0f, 1.0f);
    for (;;) {
        if (cur >= 0 && !arena_off_ok(cur)) {
            // A link outside the pool: stop before it becomes a pointer (see
            // arena_off_ok()).  A background that cannot be summed keeps the
            // colour gathered so far rather than black.
            arena_note_walk(sg);
            return acc;
        }
        if (cur >= 0) {
            GlobalCPtr node = (GlobalCPtr)sg + kOffPoolClosure + cur;
            const int id    = *(VK_GLOBAL const int*)node;
            if (id == -2) {  // ADD
                if (sp < 16) {
                    stack_off[sp] = *(VK_GLOBAL const long long*)(node + 16);
                    stack_w[sp]   = branch;
                    ++sp;
                }
                cur = *(VK_GLOBAL const long long*)(node + 8);
                continue;
            }
            if (id == -1) {  // MUL
                branch = mulv(branch, load_vec((GlobalCVec3)(node + 4)));
                cur    = *(VK_GLOBAL const long long*)(node + 16);
                continue;
            }
            if (id == BACKGROUND_ID_VK)
                acc = add(acc, mulv(branch, load_vec((GlobalCVec3)(node + 4))));
            cur = -1;  // a component is a leaf
        }
        if (sp == 0)
            break;
        --sp;
        cur    = stack_off[sp];
        branch = stack_w[sp];
    }
    return acc;
}


/// MIS::power_heuristic<MIS::WEIGHT_WEIGHT> (src/testrender/sampling.h:131),
/// verbatim including the "inf is ok" case: the other pdf is the one that gets
/// multiplied in.  Both the bsdf pdf (inf on a camera ray) and the background
/// pdf (0 wherever the table has no probability mass) reach the extremes.
inline float power_heuristic_weight_weight(float sampled_pdf, float other_pdf)
{
    float r, mis;
    if (sampled_pdf > other_pdf) {
        r   = other_pdf / sampled_pdf;
        mis = 1.0f / (1.0f + r * r);
    } else if (sampled_pdf < other_pdf) {
        r   = sampled_pdf / other_pdf;
        mis = 1.0f - 1.0f / (1.0f + r * r);
    } else {
        mis = 0.5f;
    }
    const float MAXF = 3.4028234663852886e+38f;
    return (other_pdf < MAXF ? other_pdf : MAXF) * mis;
}


/// The CPU's Background::eval (src/testrender/background.h:102), on the table
/// uploaded from Background::prepare: map the direction to the unit square,
/// take the nearest entry, and return the already-pdf-divided value together
/// with that entry's solid-angle pdf.
inline Vec3 background_table_eval(VK_GLOBAL const FrameParams* p,
                                  VK_GLOBAL const unsigned char* base,
                                  const Vec3& dir, float& pdf)
{
    pdf            = 0.0f;
    const int res  = p->bg_res;
    if (res <= 0)
        return mk(0.0f, 0.0f, 0.0f);

    VK_GLOBAL const Vec3* values
        = (VK_GLOBAL const Vec3*)(base + p->bg_values_offset);
    VK_GLOBAL const float* rows
        = (VK_GLOBAL const float*)(base + p->bg_rows_offset);
    VK_GLOBAL const float* cols
        = (VK_GLOBAL const float*)(base + p->bg_cols_offset);

    // 1/(2*pi); through OIIO::fast_atan2 (fmath.h:1775) so the texel index
    // matches the CPU's for bit-identical directions.
    float u = mf_fast_atan2(dir.y, dir.x) * 0.15915494309189535f;
    if (u < 0.0f)
        u += 1.0f;
    float v = (1.0f - dir.z) * 0.5f;
    int x   = (int)(u * (float)res);
    if (x < 0)
        x = 0;
    else if (x >= res)
        x = res - 1;
    int y = (int)(v * (float)res);
    if (y < 0)
        y = 0;
    else if (y >= res)
        y = res - 1;
    const int i    = y * res + x;
    const float row_pdf = rows[y] - (y > 0 ? rows[y - 1] : 0.0f);
    const float col_pdf = cols[i] - (x > 0 ? cols[i - 1] : 0.0f);
    const float pd      = row_pdf * col_pdf * p->bg_invjacobian;
    pdf                 = pd > 0.0f ? pd : 0.0f;
    // Read the three floats through the global lvalue: the element type is
    // address-space-qualified, so copying the whole Vec3 is not well formed.
    Vec3 bgv3 = mk(values[i].x, values[i].y, values[i].z);
    return bgv3;
}


/// Background::sample (src/testrender/background.h:128): draw a row from its
/// cumulative pdf, then a column inside that row, map the sample back to a
/// direction, and return the pre-pdf-divided value with the solid-angle pdf.
/// This is the background *as a light* -- the CPU's explicit background
/// sampling in the NEE block (simpleraytracer.cpp:1138-1155), without which a
/// matte sphere is only lit by the much noisier bsdf-sampling path.
inline Vec3 background_sample(VK_GLOBAL ShaderGlobals* sg,
                              VK_GLOBAL const FrameParams* p,
                              VK_GLOBAL const unsigned char* base, float rx,
                              float ry, Vec3& dir, float& pdf)
{
    (void)sg;  // arena anchor; see sample_cosine_hemisphere
    dir           = mk(0.0f, 0.0f, 1.0f);
    pdf           = 0.0f;
    const int res = p->bg_res;
    if (res <= 0)
        return mk(0.0f, 0.0f, 0.0f);

    VK_GLOBAL const Vec3* values
        = (VK_GLOBAL const Vec3*)(base + p->bg_values_offset);
    VK_GLOBAL const float* rows
        = (VK_GLOBAL const float*)(base + p->bg_rows_offset);
    VK_GLOBAL const float* cols
        = (VK_GLOBAL const float*)(base + p->bg_cols_offset);
    const float invres = 1.0f / (float)res;

    // Background::sample_cdf, twice: first over the rows, then over the chosen
    // row's columns.  upper_bound() semantics (first entry strictly greater),
    // done inline because the table lives in the storage buffer.
    float row_pdf = 0.0f, col_pdf = 0.0f;
    int y = res - 1;
    {
        int lo = 0, hi = res;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (ry < rows[mid])
                hi = mid;
            else
                lo = mid + 1;
        }
        y = lo < res ? lo : res - 1;
        if (y == 0) {
            row_pdf = rows[0];
            ry      = rows[0] > 0.0f ? ry / rows[0] : 0.0f;
        } else {
            const float prev = rows[y - 1];
            row_pdf          = rows[y] - prev;
            ry               = row_pdf > 0.0f ? (ry - prev) / row_pdf : 0.0f;
        }
    }
    int x = res - 1;
    {
        VK_GLOBAL const float* row = cols + (long long)y * (long long)res;
        int lo = 0, hi = res;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (rx < row[mid])
                hi = mid;
            else
                lo = mid + 1;
        }
        x = lo < res ? lo : res - 1;
        if (x == 0) {
            col_pdf = row[0];
            rx      = row[0] > 0.0f ? rx / row[0] : 0.0f;
        } else {
            const float prev = row[x - 1];
            col_pdf          = row[x] - prev;
            rx               = col_pdf > 0.0f ? (rx - prev) / col_pdf : 0.0f;
        }
    }
    // Keep the fraction in [0,1), like the CPU's std::min(scaled, 0.99999994).
    if (rx > 0.99999994f)
        rx = 0.99999994f;
    if (ry > 0.99999994f)
        ry = 0.99999994f;

    // Background::map: (x,y) from texel coordinates to a unit direction.
    const float u        = ((float)x + rx) * invres;
    const float v        = ((float)y + ry) * invres;
    const float theta    = u * 6.283185307179586f;
    const float cos_phi  = 1.0f - 2.0f * v;
    const float sin_phi2 = 1.0f - cos_phi * cos_phi;
    const float sin_phi  = sin_phi2 > 0.0f ? __builtin_sqrtf(sin_phi2) : 0.0f;
    float st = 0.0f, ct = 1.0f;
    mf_fast_sincos(theta, st, ct);
    dir = mk(sin_phi * ct, sin_phi * st, cos_phi);

    const float pd = row_pdf * col_pdf * p->bg_invjacobian;
    pdf            = pd > 0.0f ? pd : 0.0f;
    return mk(values[(long long)y * (long long)res + x].x,
              values[(long long)y * (long long)res + x].y,
              values[(long long)y * (long long)res + x].z);
}

// ---------------------------------------------------------------------------
// Ray generation / shading point setup
// ---------------------------------------------------------------------------

inline void fill_globals(VK_GLOBAL ShaderGlobals* sg, const SceneView& s,
                         VK_GLOBAL const FrameParams* p, const Ray& r,
                         const Hit& hit, VK_GLOBAL const unsigned char* frame_base)

{
    // Byte-wise zero: the shader may read fields the renderer does not set, and
    // stale bytes from the previous invocation would leak into its result.
    GlobalPtr raw = (GlobalPtr)sg;
    for (unsigned int i = 0; i < sizeof(ShaderGlobals); ++i)
        raw[i] = 0;

    TriangleIndices ti = load_tri(&s.tris[hit.id]);
    const Vec3 va      = load_vec(&s.verts[ti.a]);
    const Vec3 vb      = load_vec(&s.verts[ti.b]);
    const Vec3 vc      = load_vec(&s.verts[ti.c]);

    const float w0 = 1.0f - hit.u - hit.v;
    // `origin + direction*t`, the CPU's form (raytracer.h:75, `Ray::point`,
    // used by globals_from_hit in simpleraytracer.cpp).  Not the barycentric
    // recurrence: the CPU hands this point to the shader and starts every NEE
    // shadow ray from it, and a shadow ray that grazes the sphere it left is
    // decided by exactly these last bits, so the two tracers have to build the
    // point the same way or the glass silhouettes disagree at ulp level.
    Vec3 P         = add(r.origin, mul(r.direction, hit.t));
    // Same cross product as the CPU, in the same operand order
    // (raytracer.h:270: (va-vb) x (va-vc)).  The equivalent form,
    // (vb-va) x (vc-va), is not bit-identical: its z component comes out as
    // +0.0 where the CPU has -0.0, and pixar_frame() reads that sign bit.
    Vec3 Ng        = normalize(cross(sub(va, vb), sub(va, vc)));
    Vec3 N         = Ng;
    if (s.tri_n) {
        TriangleIndices ni = load_tri(&s.tri_n[hit.id]);
        if (ni.a >= 0) {
            Vec3 na = load_vec(&s.normals[ni.a]);
            Vec3 nb = load_vec(&s.normals[ni.b]);
            Vec3 nc = load_vec(&s.normals[ni.c]);
            N = normalize(add(add(mul(na, w0), mul(nb, hit.u)), mul(nc, hit.v)));
        }
    }

    store_vec(&sg->P, P);
    // The CPU flips N and Ng when the hit is backfacing
    // (simpleraytracer.cpp:946-950).  Skipping that flip leaves a whole
    // silhouette band shaded with an inward normal -- visible as stripes.
    // ...and the decision is made on the *geometric* normal: the CPU tests
    // `sg.Ng.dot(sg.I) > 0`.  On a smoothly shaded sphere N and Ng disagree by
    // a hair near the silhouette, so testing N instead flips a different subset
    // of the grazing samples and shades that band with an inward normal.
    const bool backface = dot(Ng, r.direction) > 0.0f;
    const Vec3 Ns       = backface ? mul(N, -1.0f) : N;
    store_vec(&sg->Ng, backface ? mul(Ng, -1.0f) : Ng);
    store_vec(&sg->N, Ns);
    store_vec(&sg->I, r.direction);
    sg->raytype        = 0;
    sg->backfacing     = backface ? 1 : 0;

    sg->time           = 0.0f;
    sg->dtime          = 0.0f;

    // u/v and their differentials: barycentric interpolation plus the
    // plane-projection construction scene.uv() uses on the CPU, so a textured
    // shader sees the same footprint.
    // u/v come from the per-corner uv attributes, exactly like
    // Scene::uv (raytracer.h:298): interpolate the corners, and derive
    // dPdu/dPdv from the uv parameterisation rather than from the triangle
    // edges -- a textured shader sees the same footprint either way, but a uv
    // shader ("uv" in render-uv) reads u/v directly.
    // Defaults are the CPU's: `Scene::uv` returns Dual2<Vec2>(Vec2(0, 0))
    // when the primitive carries no texcoords (raytracer.h:302), and when the
    // triangle's uv parameterisation is degenerate `det == 0` leaves dPdu/dPdv
    // at the zero the memset at simpleraytracer.cpp:946 wrote.  Keeping the
    // barycentrics or the edge vectors here instead made uv-less meshes (an OBJ
    // without `vt`) shade from a different (u,v) and a different dPdu than the
    // reference.
    float uu  = 0.0f;
    float vv  = 0.0f;
    Vec3 dPdu = mk(0.0f, 0.0f, 0.0f);
    Vec3 dPdv = mk(0.0f, 0.0f, 0.0f);
    // The corner uvs are kept outside the branch: the screen-space
    // differentials below are built from the same interpolation weights.
    bool have_uv = false;
    float tax = 0.0f, tay = 0.0f, tbx = 0.0f, tby = 0.0f, tcx = 0.0f,
          tcy = 0.0f;
    if (s.tri_uv) {
        TriangleIndices tuv = load_tri(&s.tri_uv[hit.id]);
        if (tuv.a >= 0 && s.uvs) {
            tax = s.uvs[2 * tuv.a + 0], tay = s.uvs[2 * tuv.a + 1];
            tbx = s.uvs[2 * tuv.b + 0], tby = s.uvs[2 * tuv.b + 1];
            tcx = s.uvs[2 * tuv.c + 0], tcy = s.uvs[2 * tuv.c + 1];
            uu       = (1.0f - hit.u - hit.v) * tax + hit.u * tbx + hit.v * tcx;
            vv       = (1.0f - hit.u - hit.v) * tay + hit.u * tby + hit.v * tcy;
            have_uv  = true;
            // dt02 = ta - tc, dt12 = tb - tc, dp02 = va - vc, dp12 = vb - vc
            float u02x = tax - tcx, u02y = tay - tcy;
            float u12x = tbx - tcx, u12y = tby - tcy;
            Vec3 p02   = sub(va, vc);
            Vec3 p12   = sub(vb, vc);
            float det  = u02x * u12y - u02y * u12x;
            if (det != 0.0f) {
                float invdet = 1.0f / det;
                dPdu = mul(sub(mul(p02, u12y), mul(p12, u02y)), invdet);
                dPdv = mul(sub(mul(p12, u02x), mul(p02, u12x)), invdet);
            }
        }
    }

    sg->u    = uu;
    sg->v    = vv;
    store_vec(&sg->dPdu, dPdu);
    store_vec(&sg->dPdv, dPdv);
    // Screen-space footprint, built exactly like Ray::point(Dual2<float>) and
    // Scene::project do on the CPU (raytracer.h:89-98 and :284-296): the
    // derivatives of a ray point are the two directions perpendicular to the
    // ray scaled by (radius + spread*t), then slid along the view vector onto
    // the surface so they stay tangent to it.  calculatenormal() takes their
    // cross product, so the previous approximation (dPdu/width) tilted every
    // bump away from the reference image.
    Vec3 orthox, orthoy;
    ortho(r.direction, orthox, orthoy);
    const float rds = r.radius + r.spread * hit.t;
    Vec3 dPdx       = mul(orthox, rds);
    Vec3 dPdy       = mul(orthoy, rds);
    const Vec3 nI   = normalize(r.direction);
    const float cosI = -dot(nI, N);
    const float fcos = cosI < 0.0f ? -cosI : cosI;
    if (fcos > 1e-3f) {
        dPdx = add(dPdx, mul(nI, dot(dPdx, N) / cosI));
        dPdy = add(dPdy, mul(nI, dot(dPdy, N) / cosI));
    }
    store_vec(&sg->dPdx, dPdx);
    store_vec(&sg->dPdy, dPdy);
    store_vec(&sg->dPdz, mk(0.0f, 0.0f, 0.0f));
    // Same test the CPU runs after it has flipped N: with a negative
    // handedness `calculatenormal` crosses dy with dx instead of dx with dy
    // (llvm_ops.cpp:919-926), which turns the bumped normal inside out.
    sg->flipHandedness = dot(cross(dPdx, dPdy), Ns) < 0.0f ? 1 : 0;
    // u/v differentials.  On the CPU these are the Dual2 differentials of
    // Scene::uv (raytracer.h:324-341): each triangle corner gets the plane
    // L = n x (opposite edge), normalised so dot(v_other - v_corner, L) == 1,
    // and the differential of the interpolated (u,v) is, per corner,
    // dot(L, dPdx|dPdy) * T_corner.  The previous placeholders here
    // (dudx = 1/width, dvdy = 1/height) described a whole screen of uv per
    // pixel, so OIIO's ellipse saw a footprint orders of magnitude too large
    // and every textured surface was sampled from a far too coarse mip --
    // the shaderball ground came out visibly blurred.  For geometry with no
    // uv at all the CPU hands the shader a zero footprint
    // (raytracer.h:302-303: Dual2<Vec2>(Vec2(0, 0))), so the fallback here is
    // zero as well -- 1/width described a whole screen of uv per pixel and
    // made OIIO pick a mip the reference never picks.
    float dudx = 0.0f;
    float dudy = 0.0f;
    float dvdx = 0.0f;
    float dvdy = 0.0f;
    if (have_uv) {
        Vec3 La = cross(Ns, sub(vc, vb));
        La      = div(La, dot(sub(va, vb), La));
        Vec3 Lb = cross(Ns, sub(va, vc));
        Lb      = div(Lb, dot(sub(vb, vc), Lb));
        Vec3 Lc = cross(Ns, sub(vb, va));
        Lc      = div(Lc, dot(sub(vc, va), Lc));
        float xa = dot(La, dPdx), xb = dot(Lb, dPdx), xc = dot(Lc, dPdx);
        float ya = dot(La, dPdy), yb = dot(Lb, dPdy), yc = dot(Lc, dPdy);
        dudx     = xa * tax + xb * tbx + xc * tcx;
        dudy     = ya * tax + yb * tbx + yc * tcx;
        dvdx     = xa * tay + xb * tby + xc * tcy;
        dvdy     = ya * tay + yb * tby + yc * tcy;
    }
    sg->dudx = dudx;
    sg->dudy = dudy;
    sg->dvdx = dvdx;
    sg->dvdy = dvdy;
    store_vec(&sg->dIdx, mul(orthox, r.spread));
    store_vec(&sg->dIdy, mul(orthoy, r.spread));
    // Surface area of the whole mesh this primitive belongs to.  emitter.osl
    // computes radiance as power / (M_PI * surfacearea()), so a zero here makes
    // every light in the scene emit nothing at all (and osl_safe_div_fff turns
    // the division into 0 rather than inf, which is why it fails silently).
    sg->surfacearea = ((VK_GLOBAL const float*)(frame_base + p->area_offset))[hit.id];
    sg->shade_index = 0;
    sg->thread_index = 0;
}


// ---------------------------------------------------------------------------
// Wavefront kernels
// ---------------------------------------------------------------------------
//
// The frame is traced in passes over structure-of-arrays buffers, one entry per
// pixel, dispatched in this order for every antialiasing sample:
//
//   osl_kernel_gen        jitter + camera ray            -> ray buffer
//   osl_kernel_intersect  BVH traversal                  ray -> hit buffer
//   osl_kernel_shade      shading, NEE, roulette, next ray
//
// and `intersect` / `shade` repeat once per bounce.  Separating the traversal
// from the shading is what makes it coherent: a launch walks the same node set
// for neighbouring rays instead of one invocation diving into its own path, and
// the shading pass no longer carries the traversal live ranges.
//
// Explicit light sampling and background NEE stay inside the shading pass.
// Their contributions are MIS-weighted against the bsdf pdf that same pass has
// just produced, and the CPU order (emission, NEE, roulette, bsdf sample) is
// reproduced exactly -- splitting them into their own wave would reorder the
// float additions and drift away from the reference image.
//
// Ray buffer contents, one array per component (`width*height` entries each):
// origin x/y/z, direction x/y/z, radius, spread, throughput r/g/b, the sampler
// state (seed, index), depth, the primitive the ray left, a liveness flag and
// the bsdf pdf that produced it.  Hit buffer: t, u, v, primitive id, hit flag.

static const long long kOffRenderstate = 216;
static const long long kOffCi          = 288;
static const long long kOffPool        = 320;
// Where the host puts the texture table inside the storage buffer; the same
// `osl_vk_abi::kTexTableOffset` the host and osl_texture() use.  It parks in the
// second word of the closure pool head (the first word is this block's own
// absolute offset), and FrameParams carries the authoritative copy.
static const long long kTexTableOffsetVK = (long long)osl_vk_abi::kTexTableOffset;

/// One ray-buffer entry, gathered from / scattered back to the SoA arrays.
struct WaveRay {
    Vec3 org, dir;
    float radius, spread;
    /// Roughness the path has picked up so far: BSDL's `path_roughness`, which
    /// `regularize_roughness()` (bsdf_impl.h:143) widens the next lobe by.  The
    /// CPU tracer carries it in `Ray::roughness` and sets it from the sampled
    /// lobe (`simpleraytracer.cpp:1225`), which is `GGXDist::roughness()`, i.e.
    /// the *alpha* of the lobe that was sampled.
    float rough;
    float thr_r, thr_g, thr_b;
    float bpdf;                 ///< bsdf pdf of the ray (inf for a delta)
    unsigned int seed, sindex;  ///< sampler state, advanced across bounces
    int depth;                  ///< bounce index
    int prev;                   ///< primitive the ray left (skipped by traversal)
    int active;                 ///< 0 once the path died
};

inline VK_GLOBAL const float*
wf_fcp(GlobalPtr base, long long off)
{
    return (VK_GLOBAL const float*)(base + off);
}

inline void
wave_ray_load(VK_GLOBAL const FrameParams* p, GlobalPtr base,
              unsigned long long i, WaveRay& r)
{
    r.org.x  = wf_fcp(base, p->wf_org_x)[i];
    r.org.y  = wf_fcp(base, p->wf_org_y)[i];
    r.org.z  = wf_fcp(base, p->wf_org_z)[i];
    r.dir.x  = wf_fcp(base, p->wf_dir_x)[i];
    r.dir.y  = wf_fcp(base, p->wf_dir_y)[i];
    r.dir.z  = wf_fcp(base, p->wf_dir_z)[i];
    r.radius = wf_fcp(base, p->wf_radius)[i];
    r.spread = wf_fcp(base, p->wf_spread)[i];
    r.rough  = wf_fcp(base, p->wf_rough)[i];
    r.thr_r  = wf_fcp(base, p->wf_thr_r)[i];
    r.thr_g  = wf_fcp(base, p->wf_thr_g)[i];
    r.thr_b  = wf_fcp(base, p->wf_thr_b)[i];
    r.bpdf   = wf_fcp(base, p->wf_bpdf)[i];
    r.seed   = (unsigned int)wf_icp(base, p->wf_seed)[i];
    r.sindex = (unsigned int)wf_icp(base, p->wf_sindex)[i];
    r.depth  = wf_icp(base, p->wf_depth)[i];
    r.prev   = wf_icp(base, p->wf_prev)[i];
    r.active = wf_icp(base, p->wf_active)[i];
}

inline void
wave_ray_store(VK_GLOBAL const FrameParams* p, GlobalPtr base,
               unsigned long long i, const WaveRay& r)
{
    wf_fp(base, p->wf_org_x)[i]  = r.org.x;
    wf_fp(base, p->wf_org_y)[i]  = r.org.y;
    wf_fp(base, p->wf_org_z)[i]  = r.org.z;
    wf_fp(base, p->wf_dir_x)[i]  = r.dir.x;
    wf_fp(base, p->wf_dir_y)[i]  = r.dir.y;
    wf_fp(base, p->wf_dir_z)[i]  = r.dir.z;
    wf_fp(base, p->wf_radius)[i] = r.radius;
    wf_fp(base, p->wf_spread)[i] = r.spread;
    wf_fp(base, p->wf_rough)[i]  = r.rough;
    wf_fp(base, p->wf_thr_r)[i]  = r.thr_r;
    wf_fp(base, p->wf_thr_g)[i]  = r.thr_g;
    wf_fp(base, p->wf_thr_b)[i]  = r.thr_b;
    wf_fp(base, p->wf_bpdf)[i]   = r.bpdf;
    wf_ip(base, p->wf_seed)[i]   = (int)r.seed;
    wf_ip(base, p->wf_sindex)[i] = (int)r.sindex;
    wf_ip(base, p->wf_depth)[i]  = r.depth;
    wf_ip(base, p->wf_prev)[i]   = r.prev;
    wf_ip(base, p->wf_active)[i] = r.active;
}

inline void
wave_hit_store(VK_GLOBAL const FrameParams* p, GlobalPtr base,
               unsigned long long i, float t, float u, float v, int id, int ok)
{
    wf_fp(base, p->wf_hit_t)[i]  = t;
    wf_fp(base, p->wf_hit_u)[i]  = u;
    wf_fp(base, p->wf_hit_v)[i]  = v;
    wf_ip(base, p->wf_hit_id)[i] = id;
    wf_ip(base, p->wf_hit_ok)[i] = ok;
}

inline void
wave_hit_load(VK_GLOBAL const FrameParams* p, GlobalPtr base,
              unsigned long long i, float& t, float& u, float& v, int& id,
              int& ok)
{
    t  = wf_fcp(base, p->wf_hit_t)[i];
    u  = wf_fcp(base, p->wf_hit_u)[i];
    v  = wf_fcp(base, p->wf_hit_v)[i];
    id = wf_icp(base, p->wf_hit_id)[i];
    ok = wf_icp(base, p->wf_hit_ok)[i];
}

/// The scene view every pass that touches geometry needs: eleven pointers into
/// the storage buffer plus the three counts.  Same construction the megakernel
/// used, so the same pointers clspv can attribute to the buffer argument.
/// The scene view every pass that touches geometry needs.  `idx` is the pixel
/// the invocation works on: it is plain `gid` in the generation and shading
/// passes, but the intersection pass dispatches three slots per pixel (the path
/// ray plus the two shadow rays), so there it is `gid % npix`.
#define WAVE_SCENE_SETUP(scene, idx)                                          \
    scene.tris          = (GlobalTri)(base + p->tri_offset);                  \
    scene.verts         = (GlobalVec3)(base + p->vert_offset);                \
    scene.normals       = (GlobalVec3)(base + p->normal_offset);              \
    scene.tri_n         = (GlobalCTri)(base + p->tri_n_offset);               \
    scene.ntris         = p->num_triangles;                                   \
    scene.lightprims    = (GlobalInt)(base + p->lightprim_offset);            \
    scene.nlightprims   = p->num_lightprims;                                  \
    scene.uvs           = (VK_GLOBAL const float*)(base + p->uv_offset);      \
    scene.tri_uv        = (GlobalCTri)(base + p->tri_uv_offset);              \
    scene.nodes         = (VK_GLOBAL const BvhNodeVK*)(base + p->bvh_offset); \
    scene.bvh_idx       = (VK_GLOBAL const unsigned*)(base                        \
                                + p->bvh_index_offset);                       \
    scene.num_bvh_nodes = p->num_bvh_nodes;                                   \
    scene.priv_stack    = p->pad0;                                            \
    scene.stack         = (base + p->wf_stack)                                \
                  + (idx) * (unsigned long long)kTraversalStackStride;


// ---- pass 1: ray generation ------------------------------------------------

/// Where a kernel's former `alloca`s live: `off` bytes into this invocation's
/// private slice of the scratch region.  The offset is a build-time constant,
/// so no cursor is involved and no state has to be reset between waves.
extern "C" GlobalPtr osl_vk_kernel_scratch(GlobalPtr base, long long off)
{
    VK_GLOBAL const FrameParams* p
        = (VK_GLOBAL const FrameParams*)(base + kFrameParamsOffset);

    const unsigned long long gid = get_global_id(0);
    return base + (unsigned long long)p->wf_scratch
           + gid * (unsigned long long)kKernelScratchStride
           + (unsigned long long)off;
}


/// The slice this invocation's stack objects live in, keyed by the pixel it
/// shades rather than by its lane index.
///
/// Only the un-compacted passes (gen, intersect, compact, bucket tail) have
/// lane == pixel.  The shading dispatches read their pixel out of a bucket, so
/// lane 0 of material 3 is a different pixel from lane 0 of material 7, and the
/// same pixel lands in a different lane every wave as the bucket order changes.
/// Keying those slices by lane therefore lets one pixel's stack objects share
/// bytes with another's -- which is what the run-to-run differences were: a
/// value written by one pixel's sample read back by another's, and zeroing the
/// region from the host made the frame reproducible because there was nothing
/// left to read.  The pixel is already an argument of `wave_shade_body`, so the
/// caller hands the address of this pixel's block to it and the legalizer adds
/// the build-time offset; nothing on the device calls this function, it only
/// documents the layout that `wave_shade_entry` computes.
inline GlobalPtr
osl_vk_shade_slice(GlobalPtr base, unsigned long long pix)
{
    VK_GLOBAL const FrameParams* p
        = (VK_GLOBAL const FrameParams*)(base + kFrameParamsOffset);

    return base + (unsigned long long)p->wf_scratch
           + pix * (unsigned long long)kKernelScratchStride;
}


extern "C" void osl_vk_wave_gen(GlobalPtr base)
{
    VK_GLOBAL const FrameParams* p
        = (VK_GLOBAL const FrameParams*)(base + kFrameParamsOffset);

    const unsigned long long gid = get_global_id(0);
    const unsigned long long npix
        = (unsigned long long)p->width * (unsigned long long)p->height;
    if (gid >= npix)
        return;

    Camera cam;
    cam.setup(p);

    const int x = (int)(gid % (unsigned long long)p->width);
    const int y = (int)(gid / (unsigned long long)p->width);
    const int si = p->sample_index >= 0 ? p->sample_index : 0;

    Sampler sampler;
    sampler.init(x, y, si);
    Vec3 j = sampler.get();
    // Tent filter warp, identical to antialias_pixel() on the CPU.
    j.x *= 2.0f;
    j.x = j.x < 1.0f ? __builtin_sqrtf(j.x) - 1.0f
                     : 1.0f - __builtin_sqrtf(2.0f - j.x);
    j.y *= 2.0f;
    j.y = j.y < 1.0f ? __builtin_sqrtf(j.y) - 1.0f
                     : 1.0f - __builtin_sqrtf(2.0f - j.y);

    Vec3 dirv = normalize(add(add(mul(cam.cx, ((float)x + 0.5f + j.x) * cam.invw - 0.5f),
                                 mul(cam.cy, 0.5f - ((float)y + 0.5f + j.y) * cam.invh)),
                             cam.dir));
    float cos_a = dot(cam.dir, dirv);
    float spread
        = __builtin_sqrtf(cam.invw * cam.invh * length(cam.cx) * length(cam.cy)
                          * cos_a)
          * cos_a;

    WaveRay r;
    r.org    = cam.eye;
    r.dir    = dirv;
    r.radius = 0.0f;
    r.spread = spread;
    r.rough  = 0.0f;  // a camera ray has no glossy history yet
    r.thr_r  = 1.0f;
    r.thr_g  = 1.0f;
    r.thr_b  = 1.0f;
    r.bpdf   = inf();  // a camera ray has only one possible direction
    // The sampler state is parked *after* the jitter draw, so the shading pass's
    // first draw is the same one the CPU takes for the first bounce.
    r.seed   = sampler.seed;
    r.sindex = sampler.index;
    r.depth  = 0;
    r.prev   = -1;
    r.active = 1;
    wave_ray_store(p, base, gid, r);

    // No NEE shadow ray is outstanding when a sample starts.
    wf_ip(base, p->wf_nee_pending)[gid] = 0;

    // A sample starts outside every medium: the medium stack is per path, and
    // this pixel's block is about to be reused by a new one.
    wf_ip(base, p->wf_med_depth)[gid] = 0;
    wf_ip(base, p->wf_med_size)[gid]  = 0;

    // Accumulation target for this sample: the host sums one image per sample,
    // exactly as it did for the megakernel.
    VK_GLOBAL float* out = wf_fp(base, p->out_offset);
    out[gid * 4 + 0]     = 0.0f;
    out[gid * 4 + 1]     = 0.0f;
    out[gid * 4 + 2]     = 0.0f;
    out[gid * 4 + 3]     = 1.0f;
}


// ---- pass 2: intersection --------------------------------------------------
//
// Three slots per pixel, one dispatch: slot 0 is the path ray of this wave,
// slots 1 and 2 are the background and light NEE shadow rays the previous
// shading wave asked for.  Keeping them in one kernel is what makes the split
// pay: the BVH walk is inlined exactly once, instead of once here plus twice
// inside the shading pass.

extern "C" void osl_vk_wave_intersect(GlobalPtr base)
{
    VK_GLOBAL const FrameParams* p
        = (VK_GLOBAL const FrameParams*)(base + kFrameParamsOffset);

    // 32-bit indices on purpose: an i64 division makes clspv expand a software
    // divide into the middle of an already large kernel, which costs minutes of
    // compile time.  Three slots of a 1k x 1k image fit in 32 bits easily.
    const unsigned gid = (unsigned)get_global_id(0);
    const unsigned npix
        = (unsigned)p->width * (unsigned)p->height;
    if (npix == 0)
        return;
    const unsigned slot = gid / npix;
    if (slot > 2)
        return;
    const unsigned pix = gid - slot * npix;

    const bool is_path = (slot == 0);

    // Gather the ray for whichever slot this invocation belongs to.  The two
    // kinds differ only in where the ray comes from and in the distance cutoff;
    // the walk itself is shared below, so it exists once in the module.
    WaveRay wr;
    wave_ray_load(p, base, pix, wr);

    Ray ray;
    ray.origin = wr.org;
    ray.direction = wr.dir;
    ray.radius = wr.radius;
    ray.spread = wr.spread;
    // A dead path has nothing to hit, so a negative cutoff makes the walk
    // return a miss.  The shadow slots must not inherit that: the path they
    // belong to can die after publishing its NEE request, and a sky shadow ray
    // has no distance cutoff at all.
    float tmax = is_path && !wr.active ? -1.0f : inf();
    int skip_a = wr.prev;
    int skip_b = -1;
    bool wanted = true;  // DEBUG: mirrored for the shadow diagnostics below

    VK_GLOBAL int* vis = wf_ip(base, (slot == 1) ? p->wf_vis_bg : p->wf_vis_l);
    if (!is_path) {
        const int bit = (slot == 1) ? 1 : 2;
        wanted        = (wf_icp(base, p->wf_nee_pending)[pix] & bit) != 0;
        vis[pix]          = 0;
        ray.origin = mk(wf_fcp(base, p->wf_p_x)[pix],
                        wf_fcp(base, p->wf_p_y)[pix],
                        wf_fcp(base, p->wf_p_z)[pix]);
        ray.radius = 0.0f;
        ray.spread = 0.0f;
        skip_a     = wf_icp(base, p->wf_s_skip1)[pix];
        if (slot == 1) {
            ray.direction = mk(wf_fcp(base, p->wf_bgdir_x)[pix],
                               wf_fcp(base, p->wf_bgdir_y)[pix],
                               wf_fcp(base, p->wf_bgdir_z)[pix]);
            // `tmax` is already inf(), the sky is at infinity.
        } else {
            ray.direction = mk(wf_fcp(base, p->wf_ldir_x)[pix],
                               wf_fcp(base, p->wf_ldir_y)[pix],
                               wf_fcp(base, p->wf_ldir_z)[pix]);
            tmax          = wanted ? wf_fcp(base, p->wf_l_tmax)[pix] : -1.0f;
            skip_b        = wf_icp(base, p->wf_l_lid)[pix];
        }
        if (!wanted)
            tmax = -1.0f;  // nothing was requested, so do not walk at all
    }

    // One traversal stack per pixel *and per slot*: the three slots of a pixel
    // are separate work items that the device may run concurrently, so sharing
    // the walk stack between them would corrupt both.
    SceneView scene;
    WAVE_SCENE_SETUP(scene, pix * 3 + slot)
    // DEBUG: the traversal publishes four floats at its exit (direction, origin,
    // hit id, node visits) into its own slot of the counter buffer -- never into
    // the frame buffer, which the shading pass owns: a shadow slot shares its
    // pixel with the path slot and would clobber the radiance accumulated there.
    //
    // Neither field is a null pointer any more.  A zero here is what made the
    // two kernels drop their entire remaining body -- the whole frame went grey
    // with only the emitters lit, and a 17x17 frame lost the device outright
    // when the waves were split.  Two constructs flipped together with that
    // zero, this pointer and the two `if (p->wf_dbg)` diamonds in the shading
    // body, so which of them is at fault is still open; `dbg` is not one of
    // them, it pointed at the frame buffer in both cases.  What is settled is
    // that the module may not be handed a zero in either place.
    //
    // The guard gets slot 7 of the record, which nothing else writes, so a
    // malformed BVH still reports itself.
    scene.dbg = wf_fp(base, p->wf_dbg) + pix * kDbgIntsPerPixel
                + (is_path ? 0 : 12);
    scene.guard = wf_ip(base, p->wf_dbg) + pix * kDbgIntsPerPixel + 7;

    Hit h = intersect_scene(scene, ray, tmax, skip_a, skip_b);
    if (is_path) {
        wave_hit_store(p, base, pix, h.t, h.u, h.v, h.id, h.id >= 0 ? 1 : 0);
    } else {
        vis[pix] = (h.id < 0) ? 1 : 0;
    }
}


// ---- pass 3: shading -------------------------------------------------------

/// `MAT` selects the material's shader code, `CS` the closure families it can
/// produce.  Everything below that is gated on a closure id is either
/// `if constexpr (CS & ...)` or a runtime flag that is only ever set inside
/// such a block, so a family the material cannot emit costs no code.
template<int MAT, unsigned CS>
void
wave_shade_body(GlobalPtr base, GlobalPtr slice, unsigned pix)
{
    // `slice` is this pixel's private block of `wf_scratch`, and the legalizer
    // rewrites every `alloca` in this body into an offset inside it.  The
    // parameter itself is never read here: keying the storage by pixel instead
    // of by lane is the whole point, and the pass needs it as an argument.
    (void)slice;
    constexpr bool HAS_MF   = (CS & CS_MF) != 0;
    constexpr bool HAS_WARD = (CS & CS_WARD) != 0;
    constexpr bool HAS_DIFF = (CS & CS_DIFF) != 0;
    constexpr bool HAS_DLTA = (CS & CS_DELTA) != 0;
    constexpr bool HAS_PHONG = (CS & CS_PHONG) != 0;
    constexpr bool HAS_ON    = (CS & CS_ON) != 0;
    constexpr bool HAS_MXC   = (CS & CS_MXC) != 0;
    constexpr bool HAS_MXD   = (CS & CS_MXD) != 0;
    constexpr bool HAS_MED   = (CS & CS_MED) != 0;

    VK_GLOBAL const FrameParams* p
        = (VK_GLOBAL const FrameParams*)(base + kFrameParamsOffset);

    WaveRay r;
    wave_ray_load(p, base, pix, r);

    float h_t, h_u, h_v;
    int h_id, h_ok;
    wave_hit_load(p, base, pix, h_t, h_u, h_v, h_id, h_ok);

    SceneView scene;
    WAVE_SCENE_SETUP(scene, pix)

    GlobalInt tri_shader = (GlobalInt)(base + p->tri_shader_offset);
    GlobalPtr arena      = (GlobalPtr)(base + p->arena_offset)
                           + pix * (unsigned long long)p->arena_stride;
    VK_GLOBAL ShaderGlobals* sg = (VK_GLOBAL ShaderGlobals*)arena;

    // Two facts the device runtime cannot derive from `sg` alone: where this
    // invocation's block sits in the storage buffer, and where the texture
    // table lives.  They ride in the first 16 bytes of the closure pool, which
    // the allocator never hands out (it starts at offset 16).
    const long long sg_abs = (long long)(p->arena_offset
                                         + pix * (unsigned long long)p->arena_stride);
    *(GlobalI64)((GlobalPtr)sg + kOffPool)     = sg_abs;
    *(GlobalI64)((GlobalPtr)sg + kOffPool + 8) = kTexTableOffsetVK;

    const int nsamp = p->sample_count > 0 ? p->sample_count : p->aa * p->aa;
    const float inv = 1.0f / (float)(nsamp > 0 ? nsamp : 1);
    VK_GLOBAL float* out = wf_fp(base, p->out_offset);

    // ---- settle the NEE shadow rays of the previous wave -------------------
    // The shading pass does not traverse the BVH: it published these rays into
    // the buffer and the intersection pass traced them.  Adding them here, at
    // the top of the next wave, is the same arithmetic the megakernel did in
    // place -- only the point in the wave at which it lands has moved.
    const int pending = wf_icp(base, p->wf_nee_pending)[pix];
    if (pending) {
        if ((pending & 1) && wf_icp(base, p->wf_vis_bg)[pix]) {
            out[pix * 4 + 0] += wf_fcp(base, p->wf_bgc_r)[pix] * inv;
            out[pix * 4 + 1] += wf_fcp(base, p->wf_bgc_g)[pix] * inv;
            out[pix * 4 + 2] += wf_fcp(base, p->wf_bgc_b)[pix] * inv;
        }
        if ((pending & 2) && wf_icp(base, p->wf_vis_l)[pix]) {
            // Nothing between the surface and the light: shade the point on the
            // light and multiply in its emission, as the megakernel did inline.
            const int lid = wf_icp(base, p->wf_l_lid)[pix];
            // `lid` is a light triangle id that came back out of memory: the
            // shadow pass stores whatever the hit stage reported, and
            // `tri_shader[lid]` is the first dereference it drives.  An id
            // outside the list is not this pixel's light, so treat it as "no
            // shader" -- the same answer an unshaded triangle gives.
            const int lightShaderID
                = (lid >= 0 && lid < scene.ntris) ? tri_shader[lid] : -1;
            if (lightShaderID >= 0) {
                Ray sray;
                sray.origin
                    = mk(wf_fcp(base, p->wf_p_x)[pix],
                         wf_fcp(base, p->wf_p_y)[pix],
                         wf_fcp(base, p->wf_p_z)[pix]);
                sray.direction = mk(wf_fcp(base, p->wf_ldir_x)[pix],
                                    wf_fcp(base, p->wf_ldir_y)[pix],
                                    wf_fcp(base, p->wf_ldir_z)[pix]);
                sray.radius    = 0.0f;
                sray.spread    = 0.0f;
                Hit lhit;
                lhit.id = lid;
                lhit.u  = wf_fcp(base, p->wf_l_u)[pix];
                lhit.v  = wf_fcp(base, p->wf_l_v)[pix];
                lhit.t  = wf_fcp(base, p->wf_l_tmax)[pix];
                fill_globals(sg, scene, p, sray, lhit,
                             (VK_GLOBAL const unsigned char*)base);
                *(GlobalI64)((GlobalPtr)sg + kOffRenderstate) = 16;
                *(GlobalI64)((GlobalPtr)sg + kOffCi)          = -1;
                wave_shade_dispatch<MAT>((GlobalPtr)sg, lightShaderID, base);
                long long lci = *(GlobalI64)((GlobalPtr)sg + kOffCi);
                if (lci >= 0) {
                    const VK_GLOBAL ClosureComponentVK* lcomp
                        = (VK_GLOBAL const ClosureComponentVK*)(arena + kOffPool
                                                                + lci);
                    if (lcomp->id == EMISSION_ID_VK
                        || lcomp->id == BACKGROUND_ID_VK) {
                        // Scalar loads: a Vec3 lvalue living in AS1 cannot bind
                        // to a reference.
                        Vec3 lw = mk(lcomp->w.x, lcomp->w.y, lcomp->w.z);
                        out[pix * 4 + 0]
                            += wf_fcp(base, p->wf_lc_r)[pix] * lw.x * inv;
                        out[pix * 4 + 1]
                            += wf_fcp(base, p->wf_lc_g)[pix] * lw.y * inv;
                        out[pix * 4 + 2]
                            += wf_fcp(base, p->wf_lc_b)[pix] * lw.z * inv;
                    }
                }
                // The light shading overwrote the block the surface's closure
                // tree lived in, but that tree is finished with: everything
                // after this pass works off the ray buffer, not `sg`.
            }
        }
        // Consumed.  The next wave publishes a fresh pair.
        wf_ip(base, p->wf_nee_pending)[pix] = 0;
    }

    if (!r.active)
        return;
    // Resume the per-sample sampler where the generation pass left it.
    Sampler sampler;
    sampler.seed  = r.seed;
    sampler.index = r.sindex;

    Ray ray;
    ray.origin    = r.org;
    ray.direction = r.dir;
    ray.radius    = r.radius;
    ray.spread    = r.spread;

    Vec3 w         = mk(r.thr_r, r.thr_g, r.thr_b);
    float bsdf_pdf = r.bpdf;
    const int b    = r.depth;

    Vec3 L = mk(0.0f, 0.0f, 0.0f);

    Hit hit;
    hit.t  = h_t;
    hit.u  = h_u;
    hit.v  = h_v;
    hit.id = h_ok ? h_id : -1;

    // The path is dead unless this pass produces a live next ray.
    r.active = 0;

    if (hit.id < 0) {
        if (p->bg_shader_id < 0) {
            // No background shader: the scene's flat colour, which is the
            // value the CPU path falls back to as well.
            L = add(L, mulv(w, mk(p->bg_color[0], p->bg_color[1],
                                  p->bg_color[2])));
        } else if (b > 0 && p->bg_res > 0) {
            // Indirect ray: the CPU does NOT run the shader here.  It looks the
            // direction up in the importance table and multiplies by the MIS
            // weight against the bsdf pdf.
            float bg_pdf = 0.0f;
            Vec3 bg      = background_table_eval(p, base, ray.direction, bg_pdf);
            const float k = power_heuristic_weight_weight(bsdf_pdf, bg_pdf);
            L = add(L, mulv(w, mk(bg.x * k, bg.y * k, bg.z * k)));
        } else {
            // Primary ray: the shader itself, exactly like the CPU's
            // eval_background().  The globals are zero except for I and
            // raytype, and the arena cursor / root are reset first because this
            // shares the invocation's ShadeBlock with any surface shading.
            GlobalPtr raw = (GlobalPtr)sg;
            for (unsigned int i = 0; i < sizeof(ShaderGlobals); ++i)
                raw[i] = 0;
            store_vec(&sg->I, ray.direction);
            // Ray::CAMERA = 1, Ray::DIFFUSE = 16 (raytracer.h).
            sg->raytype                                   = (b > 0) ? 16 : 1;
            *(GlobalI64)((GlobalPtr)sg + kOffRenderstate) = 16;
            *(GlobalI64)((GlobalPtr)sg + kOffCi)          = -1;
            wave_shade_dispatch<MAT>((GlobalPtr)sg, p->bg_shader_id, base);
            const Vec3 Le
                = background_closure_color(sg, *(GlobalI64)((GlobalPtr)sg + kOffCi));
            L = add(L, mulv(w, Le));
        }
    } else {
        // Start this bounce with a fresh closure pool.  `sg` is the pixel's
        // ShadeBlock: the same 648 bytes every bounce of this pixel and the
        // next frame's pixel use, so the arena cursor at kOffRenderstate is
        // whatever the previous bounce left there -- or, on the first bounce of
        // a fresh process, whatever the driver handed out for the buffer.  The
        // cursor says where the next closure goes, so it has to start at 16:
        // the first 16 bytes of the pool hold this block's address and the
        // texture table (written just above) and are never handed out.
        //
        // The background branch below already does this; the surface path did
        // not, which let the pool run past its 256 bytes after a bounce or two.
        // `arena_bump` then refused the allocation and returned the front of
        // the pool, so unrelated closures shared one address, and the image
        // depended on what the buffer happened to contain -- the same scene
        // producing a different frame on every run.
        *(GlobalI64)((GlobalPtr)sg + kOffRenderstate) = 16;
        *(GlobalI64)((GlobalPtr)sg + kOffCi)          = -1;
        fill_globals(sg, scene, p, ray, hit,
                     (VK_GLOBAL const unsigned char*)base);

        // ---- volumetric integration along this segment -------------------
        // `MediumStack::integrate` (shading.h:521-616) runs *before* the surface
        // is shaded, and draws from the sampler before the bounce's own draw --
        // exactly where the CPU calls it (simpleraytracer.cpp:1048, ahead of
        // process_closure and of the `s = sampler.get()` at :1132).
        if constexpr (HAS_MED) {
            if (med_integrate(p, base, pix, ray, hit.t, sampler, w, bsdf_pdf)) {
                // The sample scattered: the CPU `continue`s the path loop
                // without shading the surface and without gathering radiance,
                // so only the path state moves.  The surface it was heading for
                // stays `prev`, and the roughness and the spread carry over
                // untouched, because a scattering event is not a surface
                // interaction.
                r.org    = ray.origin;
                r.dir    = ray.direction;
                r.radius = ray.radius;
                r.spread = ray.spread;
                r.depth  = b + 1;
                r.bpdf   = bsdf_pdf;
                r.thr_r  = w.x;
                r.thr_g  = w.y;
                r.thr_b  = w.z;
                r.seed   = sampler.seed;
                r.sindex = sampler.index;
                r.active = (w.x > 0.0f || w.y > 0.0f || w.z > 0.0f) ? 1 : 0;
                wave_ray_store(p, base, pix, r);
                return;
            }
        }

        const int shaderID
            = (hit.id >= 0 && hit.id < scene.ntris) ? tri_shader[hit.id] : -1;
        if (shaderID >= 0) {
            // Which kind of ray produced this hit, as `raytype("...")` sees it.
            // The CPU sets `sg.raytype = r.raytype` (simpleraytracer.cpp:961),
            // and the rays it makes are exactly two kinds: Ray::CAMERA for the
            // primary ray (raytracer.h:161) and Ray::DIFFUSE for every ray a
            // scatter or NEE produces (simpleraytracer.cpp:1210, "FIXME? Use
            // DIFFUSE for all indirect rays").  Leaving 0 here -- the value
            // fill_globals parks -- makes *every* query answer false, so a
            // shader that branches on raytype() takes the indirect branch even
            // on the primary hit.
            sg->raytype = (b > 0) ? 16 : 1;
            // Reset the per-sample arena state: cursor at 16 (offset 0 is the
            // two int64s parked at the head of the pool), root sentinel -1.
            *(GlobalI64)((GlobalPtr)sg + kOffRenderstate) = 16;
            *(GlobalI64)((GlobalPtr)sg + kOffCi)          = -1;

            wave_shade_dispatch<MAT>((GlobalPtr)sg, shaderID, base);

            float er = 0.0f, eg = 0.0f, eb = 0.0f;  // emitted
            // All the closures this material produced are delta closures
            // (mirror / refraction / transparent): a single outgoing direction
            // each and an infinite pdf, so a light sample has nothing to
            // evaluate toward.  `component_eval` answers (0,0) for them and
            // `power_heuristic_*` would then hand the whole weight to the
            // sample, so NEE is skipped wholesale -- the same thing the CPU's
            // infinite `b.pdf` does through `MIS::power_heuristic`.
            int all_delta = 0;
            WardVK wardp;
            long long ci = *(GlobalI64)((GlobalPtr)sg + kOffCi);
            // The medium this boundary declares, and whether the stack already
            // holds one of the same priority -- a "false intersection"
            // (process_medium_closure and false_intersection_with,
            // shading.cpp:1286-1394, shading.h:681-698).  `medium_data` starts
            // as a vacuum with priority 0, which is what every surface without
            // a medium closure keeps (ShadingResult, shading.h:727-735).
            MedParamsVK md;
            md.sigma_t  = mk(0.0f, 0.0f, 0.0f);
            md.sigma_s  = mk(0.0f, 0.0f, 0.0f);
            md.g        = 0.0f;
            md.ior      = 1.0f;
            md.priority = 0;
            int falsesect = 0;
            const Vec3 wov = mul(ray.direction, -1.0f);
            if constexpr (HAS_MED) {
                med_data_vk(sg, p, ci, wov, r.rough, md);
                falsesect = med_false_intersection(p, base, pix, md) ? 1 : 0;
            }
            // Flatten `Ci` into components, one frame-buffer slot each
            // (collect_closure_entries).  Up to `kClosureSlots` of them, the
            // device's counterpart of CompositeBSDF's eight (shading.h:429):
            // every lobe gets its albedo, its pick mass and its share of the
            // NEE and MIS sums.
            int ncomp = collect_closure_entries(sg, p, base, pix, ci, wov,
                                                r.rough, falsesect);
            if (ncomp > 0) {
                all_delta = 1;
                for (int i = 0; i < ncomp; ++i) {
                    ClosureEntryVK e = ce_load(base, p, pix, i);
                    if (e.id == EMISSION_ID_VK || e.id == BACKGROUND_ID_VK) {
                        // An emitter is not a lobe: it adds its weight to the
                        // radiance and takes no part in the pick or the MIS
                        // sum (CompositeBSDF's eval/sample loops drop it too).
                        er += e.w.x;
                        eg += e.w.y;
                        eb += e.w.z;
                        all_delta = 0;
                        continue;
                    }
                    // `closure_entry_albedo` is the family's `get_albedo`, i.e.
                    // the lobe's albedo multiplied by the component weight.
                    // `prepare` reads it three times (once for the mass, once
                    // for the normalisation, once for the MIS `b` of every
                    // sample), so it is cached in the slot.
                    ce_set_albedo(base, p, pix, i,
                                  closure_entry_albedo<CS>(sg, p, e, wov, r.rough));
                    if (!closure_entry_is_delta(e))
                        all_delta = 0;
                    if constexpr (HAS_WARD) {
                        if (e.id == WARD_ID_VK) {
                            // shading.cpp:73 WardParams { Vec3 N; Vec3 T;
                            // float ax; float ay; } -- 32 bytes right after the
                            // 16-byte header: N at +16, T at +28, ax at +40,
                            // ay at +44.
                            GlobalCPtr wp = (GlobalCPtr)sg + kOffPoolClosure
                                            + e.off + 16;
                            wardp.N  = load_vec((GlobalCVec3)wp);
                            wardp.T  = load_vec((GlobalCVec3)(wp + 12));
                            wardp.ax = *(GlobalFloatCPtr)(wp + 24);
                            wardp.ay = *(GlobalFloatCPtr)(wp + 28);
                        }
                    }
                }
            }
            {
                VK_GLOBAL int* dd = wf_ip(base, p->wf_dbg)
                                    + pix * kDbgIntsPerPixel;
                const Vec3 sp     = load_vec(&sg->P);
                dd[52]            = (int)(sp.x * 1e4f);
                dd[53]            = (int)(sp.y * 1e4f);
                dd[54]            = (int)(sp.z * 1e4f);
                dd[55] = (int)(*(GlobalI64)((GlobalPtr)sg + kOffRenderstate));
            }
            // One random triple per bounce, exactly where the CPU takes it
            // (simpleraytracer.cpp:1131-1135): NEE and the BSDF sample both
            // consume it, so it has to be drawn once, before either.
            Vec3 s3 = sampler.get();
            float xsv = s3.x, ysv = s3.y;
            {
                // The raw draw, captured where nothing later overwrites it.
                VK_GLOBAL int* dd = wf_ip(base, p->wf_dbg)
                                    + pix * kDbgIntsPerPixel;
                dd[67]            = (int)(s3.x * 1e7f);
                dd[68]            = (int)(s3.y * 1e7f);
                dd[69]            = (int)(s3.z * 1e7f);
            }

            // Is the surface we hit one of the light primitives?
            int lid_of_hit = -1;
            for (int i = 0; i < scene.nlightprims; ++i) {
                if (scene.lightprims[i] == hit.id) {
                    lid_of_hit = i;
                    break;
                }
            }
            if (lid_of_hit >= 0) {
                // Self-emission, MIS-weighted against the light sampling that
                // could also have found this point.
                float light_pdf = (1.0f / (float)scene.nlightprims)
                                  * shape_pdf(scene, hit.id, ray.origin,
                                              load_vec(&sg->P));
                float k = power_heuristic_weight_eval(bsdf_pdf, light_pdf);
                L = add(L, mulv(w, mk(er * k, eg * k, eb * k)));
            } else {
                L = add(L, mulv(w, mk(er, eg, eb)));
            }

            Vec3 P = load_vec(&sg->P);
            // `sg->N` already carries the CPU's backface flip (fill_globals:
            // `dot(Ng, I) > 0`).  Do *not* re-flip it against the ray here.  On a
            // displaced or otherwise bumpy surface the interpolated shading
            // normal routinely tilts a hair past the ray on a *front*-facing
            // hit (`dot(N, I) > 0` while `dot(Ng, I) < 0`), and the CPU keeps N
            // untouched in that case.  Flipping it mirrors the cosine lobe
            // under the surface, which sends every such sample off in a
            // completely different direction on the next bounce.
            const Vec3 n = load_vec(&sg->N);

            do {
                if (b == p->max_bounces)
                    break;
                // `-albedo SCALE` stops the path on its first hit and reports
                // the composite BSDF's own albedo instead of tracing further
                // (simpleraytracer.cpp:1130-1135: Le has just been added, then
                // `path_radiance += path_weight * bsdf.get_albedo(-sg.I) *
                // show_albedo_scale; break;`).  `ce_albedo` already holds the
                // component weight folded into the lobe's `get_albedo`, so the
                // sum over the slots is `CompositeBSDF::get_albedo` exactly
                // (shading.h:356-361: `weights[i] * bsdfs[i]->get_albedo`).
                // `prepare` only rewrites the pick pdfs, never the weights, so
                // the slot values collected above are already final.
                if (p->show_albedo_scale > 0.0f) {
                    Vec3 alb = mk(0.0f, 0.0f, 0.0f);
                    for (int i = 0; i < ncomp; ++i)
                        alb = add(alb, ce_albedo(base, p, pix, i));
                    const float sc = p->show_albedo_scale;
                    L = add(L, mulv(w, mulv(alb, mk(sc, sc, sc))));
                    break;
                }
                // A material that produced no lobe at all (`Ci` empty or a
                // closure tree the device cannot flatten) has nothing to sample
                // and nothing to evaluate: the path dies here, the way the CPU's
                // zero path weight does (simpleraytracer.cpp:1240-1242).
                if (ncomp <= 0)
                    break;

            // CompositeBSDF::prepare (shading.h:322-354), once per bounce: a
            // lobe's mass is `weights[i] . (path_weight * albedo_i) /
            // sum(path_weight)`, divided by their total unless the path is past
            // the roulette depth and the total is already below one.
            //
            // That division *is* the CPU's Russian roulette: past `rr_depth`
            // the masses stay raw, so the cdf covers only part of [0,1), a draw
            // in the gap samples nothing (`sample` returns an empty sample and
            // the path dies) and the lobes that do get picked divide by their
            // raw mass, which is exactly the survival reweighting.
            {
                const float msum = w.x + w.y + w.z;
                const int absorb = (b >= p->rr_depth) ? 1 : 0;
                float total      = 0.0f;
                for (int i = 0; i < ncomp; ++i) {
                    const Vec3 alb = ce_albedo(base, p, pix, i);
                    float m        = 0.0f;
                    if (msum > 0.0f)
                        m = (alb.x * w.x + alb.y * w.y + alb.z * w.z) / msum;
                    ce_set_mass(base, p, pix, i, m);
                    total += m;
                }
                if ((!absorb && total > 0.0f) || total > 1.0f) {
                    for (int i = 0; i < ncomp; ++i)
                        ce_set_mass(base, p, pix, i,
                                    ce_mass(base, p, pix, i) / total);
                }
            }

            // ---- explicit background sampling (NEE) -------------------------
            // Mirrors simpleraytracer.cpp:1137-1155: sample a direction from
            // the background importance table, evaluate the closure toward it,
            // MIS-weight it against the closure's own pdf, and shoot a shadow
            // ray.
            if (p->bg_res > 0 && !all_delta) {
                Vec3 bg_dir;
                float bg_pdf = 0.0f;
                Vec3 bgv
                    = background_sample(sg, p, base, xsv, ysv, bg_dir, bg_pdf);
                float bpdf = 0.0f;
                Vec3 bwt3  = mk(0.0f, 0.0f, 0.0f);
                nee_eval_vk<CS>(sg, p, base, pix, ncomp, wardp, wov, bg_dir, n,
                                r.rough, bwt3, bpdf);
                const float mis = power_heuristic_weight_weight(bg_pdf, bpdf);
                Vec3 contrib    = mulv(mulv(w, bwt3),
                                       mk(bgv.x * mis, bgv.y * mis,
                                          bgv.z * mis));
                if (contrib.x + contrib.y + contrib.z > 0.0f) {
                    // Publish the shadow ray instead of tracing it: the next
                    // intersection wave walks it, the next shading wave adds
                    // `contrib` if it got through.
                    wf_fp(base, p->wf_p_x)[pix]      = P.x;
                    wf_fp(base, p->wf_p_y)[pix]      = P.y;
                    wf_fp(base, p->wf_p_z)[pix]      = P.z;
                    wf_ip(base, p->wf_s_skip1)[pix] = hit.id;
                    wf_fp(base, p->wf_bgdir_x)[pix]  = bg_dir.x;
                    wf_fp(base, p->wf_bgdir_y)[pix]  = bg_dir.y;
                    wf_fp(base, p->wf_bgdir_z)[pix]  = bg_dir.z;
                    wf_fp(base, p->wf_bgc_r)[pix]    = contrib.x;
                    wf_fp(base, p->wf_bgc_g)[pix]    = contrib.y;
                    wf_fp(base, p->wf_bgc_b)[pix]    = contrib.z;
                    wf_ip(base, p->wf_nee_pending)[pix] |= 1;
                }
            }

            // ---- explicit light sampling (NEE) -----------------------------
            // Mirrors simpleraytracer.cpp:1158-1216: pick a light primitive
            // uniformly, sample a point on it, evaluate the BSDF toward it,
            // MIS-weight, shoot a shadow ray, and shade the light primitive to
            // get its emitted radiance.
            if (scene.nlightprims > 0 && !all_delta) {
                const float light_pick_pdf = 1.0f / (float)scene.nlightprims;
                float xl                   = xsv * (float)scene.nlightprims;
                int ls                     = (int)__builtin_floorf(xl);
                xl -= (float)ls;
                int lid = scene.lightprims[ls];
                if (lid != hit.id) {
                    LightSampleVK lsmp = light_sample(scene, lid, P, xl, ysv);
                    // CPU: b = result.bsdf.eval(-sg.I, sample.dir), so both the
                    // weight and the pdf come from the closure itself.
                    float bpdf = 0.0f;
                    Vec3 bwt3  = mk(0.0f, 0.0f, 0.0f);
                    nee_eval_vk<CS>(sg, p, base, pix, ncomp, wardp, wov, lsmp.dir, n,
                                    r.rough, bwt3, bpdf);
                    float mis = power_heuristic_eval_weight(
                        light_pick_pdf * lsmp.pdf, bpdf);
                    Vec3 contrib = mulv(mulv(w, bwt3), mk(mis, mis, mis));
                    if (contrib.x + contrib.y + contrib.z > 0.0f) {
                        // Same hand-off as the background ray above; the light
                        // point is shaded when the result comes back, because
                        // that needs `sg` and the shader dispatch.
                        wf_fp(base, p->wf_p_x)[pix]      = P.x;
                        wf_fp(base, p->wf_p_y)[pix]      = P.y;
                        wf_fp(base, p->wf_p_z)[pix]      = P.z;
                        wf_ip(base, p->wf_s_skip1)[pix] = hit.id;
                        wf_fp(base, p->wf_ldir_x)[pix]   = lsmp.dir.x;
                        wf_fp(base, p->wf_ldir_y)[pix]   = lsmp.dir.y;
                        wf_fp(base, p->wf_ldir_z)[pix]   = lsmp.dir.z;
                        wf_fp(base, p->wf_l_tmax)[pix]   = lsmp.dist;
                        wf_fp(base, p->wf_l_u)[pix]      = lsmp.u;
                        wf_fp(base, p->wf_l_v)[pix]      = lsmp.v;
                        wf_ip(base, p->wf_l_lid)[pix]    = lid;
                        wf_fp(base, p->wf_lc_r)[pix]     = contrib.x;
                        wf_fp(base, p->wf_lc_g)[pix]     = contrib.y;
                        wf_fp(base, p->wf_lc_b)[pix]     = contrib.z;
                        wf_ip(base, p->wf_nee_pending)[pix] |= 2;
                    }
                }
            }

            // ---- BSDF sampling (CompositeBSDF::sample, shading.h:376-403) ----
            //
            // One component is picked by the cdf of the masses `prepare` left in
            // the slots (`rx < pdfs[i] + accum`, so a zero mass is never picked
            // and a draw past the end of the cdf is a roulette kill), that
            // component is sampled on its own, its weight becomes
            // `weights[i] * (1 / pdfs[i])` and its pdf `pdfs[i]` times the
            // lobe's, and then *every other* component is folded in through
            // `MIS::update_eval` with *its own* mass as the probability.
            Vec3 wi          = mul(wov, -1.0f);
            float lobe_rough = 0.0f;
            {
                const float rx = s3.x;
                float accum    = 0.0f;
                int pick       = -1;
                for (int i = 0; i < ncomp; ++i) {
                    // An emitter or the background is not a lobe and has no
                    // mass: `collect_closure_entries` skips `ce_set_albedo` for
                    // it, so the slot it would have used still holds whatever
                    // the previous wave left there.  Reading it here is how a
                    // pixel that only emits -- a light seen directly, or a
                    // bounce off one -- picked a component with a garbage
                    // probability and either died on the `prob` test or sampled
                    // an emission as if it were a BSDF.  CompositeBSDF's `cdf`
                    // never contains those components either.
                    const ClosureEntryVK e = ce_load(base, p, pix, i);
                    if (e.id == EMISSION_ID_VK || e.id == BACKGROUND_ID_VK)
                        continue;
                    const float m = ce_mass(base, p, pix, i);
                    if (m > 0.0f && rx < accum + m) {
                        pick = i;
                        break;
                    }
                    accum += m;
                }
                // No component covers the draw: past the roulette depth the
                // masses stay raw, so the cdf can end short of one and this is
                // the roulette absorbing the path (`sample` returns {} and the
                // host's `path_weight` dies).
                if (pick < 0)
                    break;
                const float prob = ce_mass(base, p, pix, pick);
                // `prob > 0` is not enough: a denormal mass turns the `1/prob`
                // below into inf and an infinite throughput poisons every later
                // bounce.
                if (!(prob >= 1.17549435e-38f))  // FLT_MIN
                    break;
                const ClosureEntryVK e = ce_load(base, p, pix, pick);
                // `rx = (rx - accum) / pdfs[i]`, clamped into [0,1) exactly as
                // the host does (shading.h:382-383).
                float u1 = (rx - accum) / prob;
                if (u1 < 0.0f)
                    u1 = 0.0f;
                if (u1 > 0.99999994f)
                    u1 = 0.99999994f;
                Vec3 sw    = mk(1.0f, 1.0f, 1.0f);
                float spdf = 0.0f;
                if (!lobe_sample_vk<CS>(sg, p, e, wardp, wov, n, u1, s3.y, s3.z,
                                        r.rough, wi, sw, spdf, lobe_rough))
                    break;  // no family in this kernel can sample this lobe
                Vec3 outw = mul(mulv(e.w, sw), 1.0f / prob);
                // CompositeBSDF::sample drops the whole sample when the lobe it
                // picked reports a zero pdf (shading.h:387-388).  It has to: a
                // micro normal the sampler drew at the very edge of the lobe has
                // `D_refl_D -> 0`, which makes the lobe's own value
                // `G2_G1 * G1 / D_refl_D` blow up *and* its pdf vanish, so the
                // sample is pure noise the CPU never adds -- merging the other
                // lobes into it instead would divide that eval by the pick
                // probability alone, i.e. a firefly.
                if (!(spdf > 0.0f)) {
                    w = mk(0.0f, 0.0f, 0.0f);
                    break;
                }
                spdf *= prob;
                for (int j = 0; j < ncomp; ++j) {
                    if (j == pick)
                        continue;
                    const ClosureEntryVK oe = ce_load(base, p, pix, j);
                    if (oe.id == EMISSION_ID_VK || oe.id == BACKGROUND_ID_VK)
                        continue;
                    float op      = 0.0f;
                    const Vec3 ow = component_eval<CS>(p, oe, wardp, wov, wi, n,
                                                       op, r.rough);
                    mis_update_eval_vk(outw, spdf, ow, op,
                                       ce_mass(base, p, pix, j));
                }
                w        = mulv(w, outw);
                bsdf_pdf = spdf;
            }
                // ---- medium bookkeeping across the boundary ----------------
                // `transmitted = sg.Ng.dot(p.wi) < 0` (simpleraytracer.cpp:1230):
                // a direction under the geometric normal goes *through* the
                // surface.  A front-facing boundary then enters the medium it
                // declares and a back-facing one leaves it, which is how the
                // stack of a path that travels in and out of several nested
                // spheres stays balanced.
                if constexpr (HAS_MED) {
                    const Vec3 ng = load_vec(&sg->Ng);
                    if (dot(ng, wi) < 0.0f) {
                        if (!sg->backfacing)
                            med_add(p, base, pix, md);
                        else
                            med_pop(p, base, pix);
                    }
                }
                r.org    = P;
                r.dir    = wi;
                // The reference carries the footprint radius over from the hit
                // it just shaded: `const float radius = r.radius + r.spread *
                // hit.t;` and then `r.radius = radius`
                // (simpleraytracer.cpp:1082, 1232).  Keeping the segment's
                // *origin* radius instead makes the footprint only as wide as
                // this segment's own spread, so paths that already picked up
                // radius on earlier bounces are under-filtered on the device.
                r.radius = ray.radius + ray.spread * hit.t;
                // The lobe's roughness widens the next segment's footprint:
                // `r.spread = std::max(r.spread, p.roughness)`
                // (simpleraytracer.cpp:1234).  Dropping it kept the device's
                // screen-space footprint at the camera's pixel size for the
                // whole path, so a diffuse bounce (roughness 1.0) sampled its
                // textures as if it were a camera ray -- and the texture
                // lookups never reached OIIO's coarse levels or the black-wrap
                // energy loss the reference sees there.  That, not the filter,
                // is what made the indirect bounces too bright.
                r.spread = ray.spread > lobe_rough ? ray.spread : lobe_rough;
                r.rough  = lobe_rough;
                r.prev   = hit.id;
                r.depth  = b + 1;
                r.bpdf   = bsdf_pdf;
                r.thr_r  = w.x;
                r.thr_g  = w.y;
                r.thr_b  = w.z;
                r.seed   = sampler.seed;
                r.sindex = sampler.index;
                r.active = (w.x > 0.0f || w.y > 0.0f || w.z > 0.0f) ? 1 : 0;
            } while (0);

        }
    }

    // Accumulate this bounce's radiance into the sample's image.  The vendor
    // path divides by the sample count here, and the host sums one image per
    // sample, so the mean comes out identical to the megakernel's.
    out[pix * 4 + 0] += L.x * inv;
    out[pix * 4 + 1] += L.y * inv;
    out[pix * 4 + 2] += L.z * inv;

    // Publish the next wave's ray (or the dead flag) for the intersect pass.
    wave_ray_store(p, base, pix, r);
}

// ---- pass 3a: material compaction, on the device ---------------------------
//
// The host used to read the wave's hit ids back, bin them by material, fill the
// workgroup tails and upload the buckets -- one round trip per bounce, and the
// one thing that kept a wave from being a single command buffer.  Everything
// the binning needs is already in the frame buffer: `wf_hit_id` from the pass
// that just ran, and the primitive -> material table the shading pass reads
// anyway.  So the sort is one more device pass, and the host only zeroes the
// counters once per sample.
//
// `wf_mat_count` is the per-material cursor, bumped with an atomic add: the
// order inside a bucket is not deterministic, but the shading pass sums
// radiance per pixel, so bucket order does not affect the image (the host's
// sort was ordered only because it happened to walk pixels in order).

extern "C" void osl_vk_wave_compact(GlobalPtr base)
{
    VK_GLOBAL const FrameParams* p
        = (VK_GLOBAL const FrameParams*)(base + kFrameParamsOffset);
    const unsigned npix = (unsigned)p->width * (unsigned)p->height;
    if (npix == 0)
        return;
    const unsigned pix = (unsigned)get_global_id(0);
    if (pix >= npix)
        return;
    const int nm = p->num_materials;
    if (nm <= 0)
        return;

    // The rule the host applied while it owned the sort: a hit carries the
    // material of its primitive, and a miss or a dead path goes to the fallback
    // bucket (the light group), because every shading kernel can shade the
    // light and those pixels still have to settle the previous wave's NEE.
    const int tid = wf_icp(base, p->wf_hit_id)[pix];
    int mat       = -1;
    if (tid >= 0 && tid < p->num_triangles)
        mat = wf_icp(base, p->tri_shader_offset)[tid];
    if (mat < 0 || mat >= nm)
        mat = p->fallback_mat;

    const int slot = __atomic_fetch_add(wf_ip(base, p->wf_mat_count) + mat, 1,
                                        __ATOMIC_RELAXED);
    // Same list layout the shading entry derives at compile time: one
    // `npix + kWorkgroupSize` block per material.
    const int stride = (int)(npix + (unsigned)kWorkgroupSize);
    wf_ip(base, p->wf_bucket_index)[mat * stride + slot] = (int)pix;
}

/// Close the buckets and publish the dispatch sizes: one invocation per
/// material writes the `-1` sentinel into the slots past the last real index,
/// the group count vkCmdDispatchIndirect will read, and resets the cursor for
/// the next wave.  This is the pass that lets the host stop asking how big each
/// bucket is.
extern "C" void osl_vk_wave_bucket_tail(GlobalPtr base)
{
    VK_GLOBAL const FrameParams* p
        = (VK_GLOBAL const FrameParams*)(base + kFrameParamsOffset);
    const unsigned m  = (unsigned)get_global_id(0);
    const int nm      = p->num_materials;
    if (nm <= 0 || (int)m >= nm)
        return;
    const unsigned npix = (unsigned)p->width * (unsigned)p->height;
    const int stride    = (int)(npix + (unsigned)kWorkgroupSize);

    VK_GLOBAL int* count  = wf_ip(base, p->wf_mat_count) + (int)m;
    VK_GLOBAL int* bucket = wf_ip(base, p->wf_bucket_index) + (int)m * stride;
    const int n           = count[0];
    const int g = (n + (int)kWorkgroupSize - 1) / (int)kWorkgroupSize;
    for (int k = n; k < g * (int)kWorkgroupSize; ++k)
        bucket[k] = -1;

    VK_GLOBAL int* args = wf_ip(base, p->wf_dispatch_args) + (int)m * 3;
    args[0]             = g;
    args[1]             = 1;
    args[2]             = 1;

    count[0] = 0;  // armed for the next wave
}

// ---- pass 3, one kernel per material ---------------------------------------
//
// The device sorts the wave by material (pass 3a) and dispatches one bucket
// per material, so every invocation of a given kernel takes the same branch of
// the shader dispatch and the module only has to carry that shader.  The pixel
// index comes from `wf_bucket_index`; past the end of a bucket
// `wave_bucket_tail` leaves a negative sentinel, because a dispatch always
// rounds up to whole workgroups.

template <int MAT, unsigned CS>
inline void wave_shade_entry(GlobalPtr base)
{
    VK_GLOBAL const FrameParams* p
        = (VK_GLOBAL const FrameParams*)(base + kFrameParamsOffset);
    const unsigned npix = (unsigned)p->width * (unsigned)p->height;
    if (npix == 0)
        return;
    const unsigned slot = (unsigned)get_global_id(0);
    // Bucket layout, fixed with the host (simpleraytracer.cpp): one list per
    // material, `npix + kWorkgroupSize` ints each -- the stride rounds the
    // workgroup tail up.  A dispatch only ever reads the slots of the list
    // belonging to the material this entry point was instantiated for, so the
    // base is a compile-time product and the host does not have to rewrite
    // FrameParams between the per-material dispatches.
    const int mat_base = MAT * (int)(npix + (unsigned)kWorkgroupSize);
    const int pix = wf_icp(base, p->wf_bucket_index)[mat_base + (int)slot];
    if (pix < 0 || (unsigned)pix >= npix)
        return;
    // The body's stack objects live in this pixel's block of `wf_scratch`, not
    // in the lane's: a bucket dispatch puts the same pixel on a different lane
    // every wave, and lane-keyed storage let one pixel's temporaries be read by
    // another's.
    GlobalPtr slice = osl_vk_shade_slice(base, (unsigned long long)pix);
    wave_shade_body<MAT, CS>(base, slice, (unsigned)pix);
}

//
// Four flavours per material, one per closure set the testrender scenes
// actually produce: `_bg` (background only: the envmap's own shader and the
// light group's emission), `_diff` (matte), `_mf` (microfacet / glass) and
// `_all` (everything, the fallback for any other mix).
//
// This replaces the earlier `MF=true/false` pair, which only covered the
// microfacet family.  The reason it is worth the instantiations: the device
// runtime is force-inlined before clspv, so every `if (e.id == ...)` keeps its
// layer's code in every kernel, and the microfacet scene carries three glass
// groups -- each kernel paid for the cosine sampler, Ward, the Fresnel path
// and the Beckmann lobes whether its shader could reach them or not.
//
// A set that has no instantiation here gets `_all`; the module builder falls
// back to it by name, so an unlisted scene stays correct.
//
// Internal linkage on purpose: the module builder keeps only the bodies a
// kernel actually calls and erases the rest before clspv runs (vulkan_module.
// cpp).  With external linkage every combination would survive the link and
// be carried through the inliner, which turned a 30 second module build into
// 20 minutes once there were four sets instead of two.  The `extern "C"
// { static ... }` block form is what gives an internal symbol with the plain
// C name on both clang and MSVC (`extern "C" static` as a specifier list is
// rejected).
//
// `used` is load bearing twice over: nothing in this translation unit calls
// these, so clang would drop every `static` one as dead before the module is
// ever linked -- and the builder then fails to find them by name.
#if defined(__clang__)
#    define VK_ENTRY_USED __attribute__((used))
#else
#    define VK_ENTRY_USED
#endif
#define OSL_VK_SHADE_ENTRY(n)                                                  \
    extern "C" {                                                               \
    static VK_ENTRY_USED void osl_vk_wave_shade##n##_all(GlobalPtr base)                     \
    {                                                                          \
        wave_shade_entry<n, CS_ALL>(base);                                     \
    }                                                                          \
    static VK_ENTRY_USED void osl_vk_wave_shade##n##_bg(GlobalPtr base)                      \
    {                                                                          \
        wave_shade_entry<n, CS_BG>(base);                                      \
    }                                                                          \
    static VK_ENTRY_USED void osl_vk_wave_shade##n##_diff(GlobalPtr base)                    \
    {                                                                          \
        wave_shade_entry<n, CS_DIFF>(base);                                    \
    }                                                                          \
    static VK_ENTRY_USED void osl_vk_wave_shade##n##_mf(GlobalPtr base)                      \
    {                                                                          \
        wave_shade_entry<n, CS_MF>(base);                                      \
    }                                                                          \
    static VK_ENTRY_USED void osl_vk_wave_shade##n##_delta(GlobalPtr base)                   \
    {                                                                          \
        wave_shade_entry<n, CS_DELTA>(base);                                   \
    }                                                                          \
    }

OSL_VK_SHADE_ENTRY(0)
OSL_VK_SHADE_ENTRY(1)
OSL_VK_SHADE_ENTRY(2)
OSL_VK_SHADE_ENTRY(3)
OSL_VK_SHADE_ENTRY(4)
OSL_VK_SHADE_ENTRY(5)
OSL_VK_SHADE_ENTRY(6)
OSL_VK_SHADE_ENTRY(7)

// Slots 8..15 carry the fallback body only.  The five-set instantiations exist
// to slim down the scenes the shading work is measured on, and every one of
// those has at most eight groups; a scene with nine or more (render-mx-furnace-*
// has twelve, one group per sphere) just needs *a* kernel per material, and the
// `_all` body is what the module builder would fall back to anyway.  Adding
// only the fallback keeps the extra template instantiation cost at eight bodies
// instead of forty.
#define OSL_VK_SHADE_ENTRY_ALL(n)                                               \
    extern "C" {                                                               \
    static VK_ENTRY_USED void osl_vk_wave_shade##n##_all(GlobalPtr base)                     \
    {                                                                          \
        wave_shade_entry<n, CS_ALL>(base);                                     \
    }                                                                          \
    }

OSL_VK_SHADE_ENTRY_ALL(8)
OSL_VK_SHADE_ENTRY_ALL(9)
OSL_VK_SHADE_ENTRY_ALL(10)
OSL_VK_SHADE_ENTRY_ALL(11)
OSL_VK_SHADE_ENTRY_ALL(12)
OSL_VK_SHADE_ENTRY_ALL(13)
OSL_VK_SHADE_ENTRY_ALL(14)
OSL_VK_SHADE_ENTRY_ALL(15)



