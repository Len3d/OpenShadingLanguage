// Copyright Contributors to the Open Shading Language project.
// SPDX-License-Identifier: BSD-3-Clause
// https://github.com/AcademySoftwareFoundation/OpenShadingLanguage


#ifndef __CUDACC__
#    include <OpenImageIO/filesystem.h>
#    include <OpenImageIO/parallel.h>
#    include <OpenImageIO/timer.h>
#    include <pugixml.hpp>

#    ifdef USING_OIIO_PUGI
namespace pugi = OIIO::pugi;
#    endif

#    include <OSL/hashes.h>
#    include "raytracer.h"
#    include "shading.h"
#    include "simpleraytracer.h"
// For MiniMicrofacetGGX::get_energy(), whose table BSDL bakes into
// BSDL/SPI/microfacet_tools_luts.h (pulled in by the impl header when
// BAKE_BSDL_TABLES is not defined).  The conforming header has to pull in BSDL's
// core declarations first, which is what bsdf_conductor_impl.h is here for.
#    include <BSDL/MTX/bsdf_conductor_impl.h>
#    include <BSDL/microfacet_tools_impl.h>
// DielectricReflFront::get_energy() -- the dielectric energy table, baked into
// BSDL/MTX/bsdf_dielectric_reflfront_luts.h the same way.
#    include <BSDL/MTX/bsdf_dielectric_impl.h>
// Thinlayer::get_energy() -- the SPI thin-layer's Eo curve, baked into
// BSDL/SPI/bsdf_thinlayer_luts.h (the device kernel interpolates the same
// bytes out of FrameParams::tl_energy).
#    include <BSDL/SPI/bsdf_thinlayer_impl.h>
// ZeltnerBurleySheen::param_ptr() -- the Zeltner sheen's 32x32 LTC coefficient
// table, which bsdf_sheen_impl.h pulls in from bsdf_zeltnersheen_param.h (the
// device kernel interpolates the same bytes out of FrameParams::sheen_ltc).
#    include <BSDL/MTX/bsdf_sheen_impl.h>
#endif

#include <chrono>
#include <cmath>
#include <cstring>

// The host-side Vulkan compute backend lives in liboslexec and pulls in LLVM,
// std::string, <OSL/oslconfig.h> -- none of which can be compiled for the CUDA
// device pass.  __CUDACC__ builds of this file (cuda/optix_raytracer.cu includes
// it) skip the Vulkan headers entirely; all Vulkan code below sits inside
// #ifndef __CUDACC__ anyway.
#ifndef __CUDACC__
#    include "vulkan_shading.h"
#    include "vulkan_types.h"
#    include "vulkan_module.h"
#    include "vulkan_spirv_llvm.h"
#    include "clspv_util.h"
#    include <OpenImageIO/imagebuf.h>
#    include <OpenImageIO/imagebufalgo.h>
#    include <cmath>
#    include <thread>
#endif
#include <algorithm>

// Create ustrings for all strings used by the free function renderer services.
// Required to allow the reverse mapping of hash->string to work when processing messages
namespace RS {
namespace Strings {
#define RS_STRDECL(str, var_name) const OSL::ustring var_name { str };
#include "rs_strdecls.h"
#undef RS_STRDECL
}  // namespace Strings
}  // namespace RS

namespace RS {
namespace {
namespace Hashes {
#define RS_STRDECL(str, var_name) \
    constexpr OSL::ustringhash var_name(OSL::strhash(str));
#include "rs_strdecls.h"
#undef RS_STRDECL
};  //namespace Hashes
}  // unnamed namespace
};  //namespace RS

using namespace OSL;

OSL_NAMESPACE_BEGIN


#ifndef __CUDACC__
using ShaderGlobalsType = OSL::ShaderGlobals;
#else
using ShaderGlobalsType = OSL_CUDA::ShaderGlobals;
#endif


#ifndef __CUDACC__
static TypeDesc TypeFloatArray2(TypeDesc::FLOAT, 2);
static TypeDesc TypeFloatArray4(TypeDesc::FLOAT, 4);
static TypeDesc TypeIntArray2(TypeDesc::INT, 2);



// Subclass ErrorHandler
class SimpleRaytracer::ErrorHandler final : public OIIO::ErrorHandler {
public:
    ErrorHandler(SimpleRaytracer& rend) : m_rend(rend) {}

    virtual void operator()(int errcode, const std::string& msg)
    {
        OIIO::ErrorHandler::operator()(errcode, msg);
        if (errcode & OIIO::ErrorHandler::EH_ERROR
            || errcode & OIIO::ErrorHandler::EH_SEVERE)
            m_rend.m_had_error = true;
        if (errcode & OIIO::ErrorHandler::EH_SEVERE)
            exit(EXIT_FAILURE);
    }

private:
    SimpleRaytracer& m_rend;
};



SimpleRaytracer::SimpleRaytracer()
{
    m_errhandler.reset(new SimpleRaytracer::ErrorHandler(*this));

    Matrix44 M;
    M.makeIdentity();
    camera_params(M, RS::Hashes::perspective, 90.0f, 0.1f, 1000.0f, 256, 256);

    // Set up getters
    m_attr_getters[RS::Hashes::osl_version] = &SimpleRaytracer::get_osl_version;
    m_attr_getters[RS::Hashes::camera_resolution]
        = &SimpleRaytracer::get_camera_resolution;
    m_attr_getters[RS::Hashes::camera_projection]
        = &SimpleRaytracer::get_camera_projection;
    m_attr_getters[RS::Hashes::camera_pixelaspect]
        = &SimpleRaytracer::get_camera_pixelaspect;
    m_attr_getters[RS::Hashes::camera_screen_window]
        = &SimpleRaytracer::get_camera_screen_window;
    m_attr_getters[RS::Hashes::camera_fov]  = &SimpleRaytracer::get_camera_fov;
    m_attr_getters[RS::Hashes::camera_clip] = &SimpleRaytracer::get_camera_clip;
    m_attr_getters[RS::Hashes::camera_clip_near]
        = &SimpleRaytracer::get_camera_clip_near;
    m_attr_getters[RS::Hashes::camera_clip_far]
        = &SimpleRaytracer::get_camera_clip_far;
    m_attr_getters[RS::Hashes::camera_shutter]
        = &SimpleRaytracer::get_camera_shutter;
    m_attr_getters[RS::Hashes::camera_shutter_open]
        = &SimpleRaytracer::get_camera_shutter_open;
    m_attr_getters[RS::Hashes::camera_shutter_close]
        = &SimpleRaytracer::get_camera_shutter_close;
}



OIIO::ParamValue*
SimpleRaytracer::find_attribute(string_view name, TypeDesc searchtype,
                                bool casesensitive)
{
    auto iter = options.find(name, searchtype, casesensitive);
    if (iter != options.end())
        return &(*iter);
    return nullptr;
}



const OIIO::ParamValue*
SimpleRaytracer::find_attribute(string_view name, TypeDesc searchtype,
                                bool casesensitive) const
{
    auto iter = options.find(name, searchtype, casesensitive);
    if (iter != options.end())
        return &(*iter);
    return nullptr;
}



void
SimpleRaytracer::attribute(string_view name, TypeDesc type, const void* value)
{
    if (name.empty())  // Guard against bogus empty names
        return;
    // Don't allow duplicates
    auto f = find_attribute(name);
    if (!f) {
        options.resize(options.size() + 1);
        f = &options.back();
    }
    f->init(name, type, 1, value);
}



void
SimpleRaytracer::camera_params(const Matrix44& world_to_camera,
                               ustringhash projection, float hfov, float hither,
                               float yon, int xres, int yres)
{
    m_world_to_camera  = world_to_camera;
    m_projection       = projection;
    m_fov              = hfov;
    m_pixelaspect      = 1.0f;  // hard-coded
    m_hither           = hither;
    m_yon              = yon;
    m_shutter[0]       = 0.0f;
    m_shutter[1]       = 1.0f;  // hard-coded
    float frame_aspect = float(xres) / float(yres) * m_pixelaspect;
    m_screen_window[0] = -frame_aspect;
    m_screen_window[1] = -1.0f;
    m_screen_window[2] = frame_aspect;
    m_screen_window[3] = 1.0f;
    camera.xres        = xres;
    camera.yres        = yres;
}



inline Vec3
strtovec(string_view str)
{
    Vec3 v(0, 0, 0);
    OIIO::Strutil::parse_float(str, v[0]);
    OIIO::Strutil::parse_char(str, ',');
    OIIO::Strutil::parse_float(str, v[1]);
    OIIO::Strutil::parse_char(str, ',');
    OIIO::Strutil::parse_float(str, v[2]);
    return v;
}

inline bool
strtobool(const char* str)
{
    return strcmp(str, "1") == 0 || strcmp(str, "on") == 0
           || strcmp(str, "yes") == 0;
}

template<int N> struct ParamStorage {
    ParamStorage() : fparamindex(0), iparamindex(0), sparamindex(0) {}

    void* Int(int i)
    {
        OSL_DASSERT(iparamindex < N);
        iparamdata[iparamindex] = i;
        iparamindex++;
        return &iparamdata[iparamindex - 1];
    }

    void* Float(float f)
    {
        OSL_DASSERT(fparamindex < N);
        fparamdata[fparamindex] = f;
        fparamindex++;
        return &fparamdata[fparamindex - 1];
    }

    void* Vec(float x, float y, float z)
    {
        Float(x);
        Float(y);
        Float(z);
        return &fparamdata[fparamindex - 3];
    }

    void* Vec(const float* xyz)
    {
        Float(xyz[0]);
        Float(xyz[1]);
        Float(xyz[2]);
        return &fparamdata[fparamindex - 3];
    }

    void* Str(const char* str)
    {
        OSL_DASSERT(sparamindex < N);
        sparamdata[sparamindex] = ustring(str);
        sparamindex++;
        return &sparamdata[sparamindex - 1];
    }

private:
    // storage for shader parameters
    float fparamdata[N];
    int iparamdata[N];
    ustring sparamdata[N];

    int fparamindex;
    int iparamindex;
    int sparamindex;
};



inline bool
parse_prefix_and_floats(string_view str, string_view prefix, int nvals,
                        float* vals)
{
    bool ok = OIIO::Strutil::parse_prefix(str, prefix);
    for (int i = 0; i < nvals && ok; ++i)
        ok &= OIIO::Strutil::parse_float(str, vals[i]);
    return ok;
}


inline bool
parse_prefix_and_ints(string_view str, string_view prefix, int nvals, int* vals)
{
    bool ok = OIIO::Strutil::parse_prefix(str, prefix);
    for (int i = 0; i < nvals && ok; ++i)
        ok &= OIIO::Strutil::parse_int(str, vals[i]);
    return ok;
}



void
SimpleRaytracer::parse_scene_xml(const std::string& scenefile)
{
    ShaderMap shadermap;
    pugi::xml_document doc;
    pugi::xml_parse_result parse_result;
    if (OIIO::Strutil::ends_with(scenefile, ".xml")
        && OIIO::Filesystem::exists(scenefile)) {
        parse_result = doc.load_file(scenefile.c_str());
    } else {
        parse_result = doc.load_buffer(scenefile.c_str(), scenefile.size());
    }
    if (!parse_result)
        errhandler().severefmt("XML parsed with errors: {} at offset {}",
                               parse_result.description(), parse_result.offset);
    pugi::xml_node root = doc.child("World");
    if (!root)
        errhandler().severefmt(
            "Error reading scene: Root element <World> is missing");

    // loop over all children of world
    for (auto node = root.first_child(); node; node = node.next_sibling()) {
        if (strcmp(node.name(), "Option") == 0) {
            for (auto attr = node.first_attribute(); attr;
                 attr      = attr.next_attribute()) {
                int i = 0;
                if (parse_prefix_and_ints(attr.value(), "int ", 1, &i))
                    attribute(attr.name(), i);
                // TODO: pass any extra options to shading system (or texture system?)
            }
        } else if (strcmp(node.name(), "Camera") == 0) {
            // defaults
            Vec3 eye(0, 0, 0);
            Vec3 dir(0, 0, -1);
            Vec3 up(0, 1, 0);
            float fov = 90.f;

            // load camera (only first attribute counts if duplicates)
            pugi::xml_attribute eye_attr = node.attribute("eye");
            pugi::xml_attribute dir_attr = node.attribute("dir");
            pugi::xml_attribute at_attr  = node.attribute("look_at");
            pugi::xml_attribute up_attr  = node.attribute("up");
            pugi::xml_attribute fov_attr = node.attribute("fov");

            if (eye_attr)
                eye = strtovec(eye_attr.value());
            if (dir_attr)
                dir = strtovec(dir_attr.value());
            else if (at_attr)
                dir = strtovec(at_attr.value()) - eye;
            if (up_attr)
                up = strtovec(up_attr.value());
            if (fov_attr)
                fov = OIIO::Strutil::from_string<float>(fov_attr.value());

            camera.lookat(eye, dir, up, fov);
        } else if (strcmp(node.name(), "Sphere") == 0) {
            // load sphere
            pugi::xml_attribute center_attr = node.attribute("center");
            pugi::xml_attribute radius_attr = node.attribute("radius");

            if (center_attr && radius_attr) {
                Vec3 center  = strtovec(center_attr.value());
                float radius = OIIO::Strutil::from_string<float>(
                    radius_attr.value());
                if (radius > 0) {
                    pugi::xml_attribute resolution_attr = node.attribute(
                        "resolution");
                    int resolution = 64;
                    if (resolution_attr) {
                        OIIO::string_view str = resolution_attr.value();
                        OIIO::Strutil::parse_int(str, resolution);
                    }
                    scene.add_sphere(center, radius, int(shaders().size()) - 1,
                                     resolution);
                }
            }
        } else if (strcmp(node.name(), "Quad") == 0) {
            // load quad
            pugi::xml_attribute corner_attr = node.attribute("corner");
            pugi::xml_attribute edge_x_attr = node.attribute("edge_x");
            pugi::xml_attribute edge_y_attr = node.attribute("edge_y");
            if (corner_attr && edge_x_attr && edge_y_attr) {
                Vec3 co = strtovec(corner_attr.value());
                Vec3 ex = strtovec(edge_x_attr.value());
                Vec3 ey = strtovec(edge_y_attr.value());

                int resolution                      = 1;
                pugi::xml_attribute resolution_attr = node.attribute(
                    "resolution");
                if (resolution_attr) {
                    OIIO::string_view str = resolution_attr.value();
                    OIIO::Strutil::parse_int(str, resolution);
                }

                scene.add_quad(co, ex, ey, int(shaders().size()) - 1,
                               resolution);
            }
        } else if (strcmp(node.name(), "Model") == 0) {
            // load .obj model
            pugi::xml_attribute filename_attr = node.attribute("filename");
            if (filename_attr) {
                std::string filename = filename_attr.value();
                std::vector<std::string> searchpath;
                searchpath.emplace_back(
                    OIIO::Filesystem::parent_path(scenefile));
                std::string actual_filename
                    = OIIO::Filesystem::searchpath_find(filename, searchpath,
                                                        false);
                if (actual_filename.empty()) {
                    errhandler().errorfmt("Unable to find model file {}",
                                          filename);
                } else {
                    // we got a valid filename, try to load the model
                    scene.add_model(actual_filename, shadermap,
                                    int(shaders().size() - 1), errhandler());
                }
            }
        } else if (strcmp(node.name(), "Background") == 0) {
            pugi::xml_attribute res_attr = node.attribute("resolution");
            if (res_attr)
                backgroundResolution = OIIO::Strutil::from_string<int>(
                    res_attr.value());
            backgroundShaderID = int(shaders().size()) - 1;
        } else if (strcmp(node.name(), "ShaderGroup") == 0) {
            ShaderGroupRef group;
            pugi::xml_attribute is_light_attr = node.attribute("is_light");
            pugi::xml_attribute name_attr     = node.attribute("name");
            std::string name = name_attr ? name_attr.value() : "group";
            pugi::xml_attribute type_attr = node.attribute("type");
            std::string shadertype = type_attr ? type_attr.value() : "surface";
            pugi::xml_attribute commands_attr = node.attribute("commands");
            std::string commands = commands_attr ? commands_attr.value()
                                                 : node.text().get();
            if (commands.size())
                group = shadingsys->ShaderGroupBegin(name, shadertype,
                                                     commands);
            else
                group = shadingsys->ShaderGroupBegin(name);
            ParamStorage<1024>
                store;  // scratch space to hold parameters until they are read by Shader()
            for (pugi::xml_node gnode = node.first_child(); gnode;
                 gnode                = gnode.next_sibling()) {
                if (strcmp(gnode.name(), "Parameter") == 0) {
                    // handle parameters
                    for (auto attr = gnode.first_attribute(); attr;
                         attr      = attr.next_attribute()) {
                        int i = 0;
                        float f[3];
                        string_view val(attr.value());
                        if (parse_prefix_and_ints(val, "int ", 1, &i))
                            shadingsys->Parameter(*group, attr.name(), TypeInt,
                                                  store.Int(i));
                        else if (parse_prefix_and_floats(val, "float ", 1, f))
                            shadingsys->Parameter(*group, attr.name(),
                                                  TypeFloat, store.Float(f[0]));
                        else if (parse_prefix_and_floats(val, "vector ", 3, f))
                            shadingsys->Parameter(*group, attr.name(),
                                                  TypeVector, store.Vec(f));
                        else if (parse_prefix_and_floats(val, "point ", 3, f))
                            shadingsys->Parameter(*group, attr.name(),
                                                  TypePoint, store.Vec(f));
                        else if (parse_prefix_and_floats(val, "color ", 3, f))
                            shadingsys->Parameter(*group, attr.name(),
                                                  TypeColor, store.Vec(f));
                        else
                            shadingsys->Parameter(*group, attr.name(),
                                                  TypeString,
                                                  store.Str(attr.value()));
                    }
                } else if (strcmp(gnode.name(), "Shader") == 0) {
                    pugi::xml_attribute type_attr  = gnode.attribute("type");
                    pugi::xml_attribute name_attr  = gnode.attribute("name");
                    pugi::xml_attribute layer_attr = gnode.attribute("layer");
                    const char* type = type_attr ? type_attr.value()
                                                 : "surface";
                    if (name_attr && layer_attr)
                        shadingsys->Shader(*group, type, name_attr.value(),
                                           layer_attr.value());
                } else if (strcmp(gnode.name(), "ConnectShaders") == 0) {
                    // FIXME: find a more elegant way to encode this
                    pugi::xml_attribute sl = gnode.attribute("srclayer");
                    pugi::xml_attribute sp = gnode.attribute("srcparam");
                    pugi::xml_attribute dl = gnode.attribute("dstlayer");
                    pugi::xml_attribute dp = gnode.attribute("dstparam");
                    if (sl && sp && dl && dp)
                        shadingsys->ConnectShaders(*group, sl.value(),
                                                   sp.value(), dl.value(),
                                                   dp.value());
                } else {
                    // unknown element?
                }
            }
            shadingsys->ShaderGroupEnd(*group);
            if (name_attr) {
                if (auto it = shadermap.find(name); it != shadermap.end()) {
                    int shaderID = it->second;
                    if (shaderID >= 0 && shaderID < int(shaders().size())) {
                        fprintf(stderr, "Updating shader %d - %s\n", shaderID,
                                shadertype.c_str());
                        // we already have a material under this name,
                        Material& m = shaders()[shaderID];
                        // TODO: could we query the shadertype directly from the ShaderGroup?
                        if (shadertype == "displacement")
                            m.disp = group;
                        else if (shadertype == "surface")
                            m.surf = group;
                        // skip the rest which would add a new material
                        continue;
                    }
                } else {
                    shadermap.emplace(name, int(shaders().size()));
                }
            }
            shaders().emplace_back(Material { group, nullptr });
            m_shader_is_light.emplace_back(
                is_light_attr ? strtobool(is_light_attr.value()) : false);
        } else {
            // unknown element?
        }
    }
    if (root.next_sibling())
        errhandler().severefmt(
            "Error reading {}: Found multiple top-level elements", scenefile);
    if (shaders().empty())
        errhandler().severefmt("No shaders in scene");
    if (scene.num_prims() == 0)
        errhandler().severefmt("No primitives in scene");
    camera.finalize();
}



bool
SimpleRaytracer::get_matrix(ShaderGlobals* /*sg*/, Matrix44& result,
                            TransformationPtr xform, float /*time*/)
{
    // SimpleRaytracer doesn't understand motion blur and transformations
    // are just simple 4x4 matrices.
    if (xform)
        result = *reinterpret_cast<const Matrix44*>(xform);
    else
        result = Matrix44(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1);

    return true;
}



bool
SimpleRaytracer::get_matrix(ShaderGlobals* /*sg*/, Matrix44& result,
                            ustringhash from, float /*time*/)
{
    TransformMap::const_iterator found = m_named_xforms.find(from);
    if (found != m_named_xforms.end()) {
        result = *(found->second);
        return true;
    } else {
        return false;
    }
}



bool
SimpleRaytracer::get_matrix(ShaderGlobals* /*sg*/, Matrix44& result,
                            TransformationPtr xform)
{
    // SimpleRaytracer doesn't understand motion blur and transformations
    // are just simple 4x4 matrices.
    if (xform)
        result = *reinterpret_cast<const Matrix44*>(xform);
    else
        result = Matrix44(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1);
    return true;
}



bool
SimpleRaytracer::get_matrix(ShaderGlobals* /*sg*/, Matrix44& result,
                            ustringhash from)
{
    // SimpleRaytracer doesn't understand motion blur, so we never fail
    // on account of time-varying transformations.
    TransformMap::const_iterator found = m_named_xforms.find(from);
    if (found != m_named_xforms.end()) {
        result = *(found->second);
        return true;
    } else {
        return false;
    }
}



bool
SimpleRaytracer::get_inverse_matrix(ShaderGlobals* /*sg*/, Matrix44& result,
                                    ustringhash to, float /*time*/)
{
    if (to == OSL::Hashes::camera || to == OSL::Hashes::screen
        || to == OSL::Hashes::NDC || to == RS::Hashes::raster) {
        // clang-format off
        Matrix44 M = m_world_to_camera;
        if (to == OSL::Hashes::screen || to == OSL::Hashes::NDC || to == RS::Hashes::raster) {
            float depthrange = (double)m_yon-(double)m_hither;
            if (m_projection == RS::Hashes::perspective) {
                float tanhalffov = tanf (0.5f * m_fov * M_PI/180.0);
                Matrix44 camera_to_screen (1/tanhalffov, 0, 0, 0,
                                           0, 1/tanhalffov, 0, 0,
                                           0, 0, m_yon/depthrange, 1,
                                           0, 0, -m_yon*m_hither/depthrange, 0);
                M = M * camera_to_screen;
            } else {
                Matrix44 camera_to_screen (1, 0, 0, 0,
                                           0, 1, 0, 0,
                                           0, 0, 1/depthrange, 0,
                                           0, 0, -m_hither/depthrange, 1);
                M = M * camera_to_screen;
            }
            if (to == OSL::Hashes::NDC || to == RS::Hashes::raster) {
                float screenleft = -1.0, screenwidth = 2.0;
                float screenbottom = -1.0, screenheight = 2.0;
                Matrix44 screen_to_ndc (1/screenwidth, 0, 0, 0,
                                        0, 1/screenheight, 0, 0,
                                        0, 0, 1, 0,
                                        -screenleft/screenwidth, -screenbottom/screenheight, 0, 1);
                M = M * screen_to_ndc;
                if (to == RS::Hashes::raster) {
                    Matrix44 ndc_to_raster (camera.xres, 0, 0, 0,
                                            0, camera.yres, 0, 0,
                                            0, 0, 1, 0,
                                            0, 0, 0, 1);
                    M = M * ndc_to_raster;
                }
            }
        }
        // clang-format on
        result = M;
        return true;
    }

    TransformMap::const_iterator found = m_named_xforms.find(to);
    if (found != m_named_xforms.end()) {
        result = *(found->second);
        result.invert();
        return true;
    } else {
        return false;
    }
}



void
SimpleRaytracer::name_transform(const char* name, const OSL::Matrix44& xform)
{
    std::shared_ptr<Transformation> M(new OSL::Matrix44(xform));
    m_named_xforms[ustringhash(name)] = M;
}



bool
SimpleRaytracer::get_array_attribute(ShaderGlobals* sg, bool derivatives,
                                     ustringhash object, TypeDesc type,
                                     ustringhash name, int index, void* val)
{
    AttrGetterMap::const_iterator g = m_attr_getters.find(name);
    if (g != m_attr_getters.end()) {
        AttrGetter getter = g->second;
        return (this->*(getter))(sg, derivatives, object, type, name, val);
    }

    // If no named attribute was found, allow userdata to bind to the
    // attribute request.
    if (object.empty() && index == -1)
        return get_userdata(derivatives, name, type, sg, val);

    return false;
}



bool
SimpleRaytracer::get_attribute(ShaderGlobals* sg, bool derivatives,
                               ustringhash object, TypeDesc type,
                               ustringhash name, void* val)
{
    return get_array_attribute(sg, derivatives, object, type, name, -1, val);
}



bool
SimpleRaytracer::get_userdata(bool derivatives, ustringhash name, TypeDesc type,
                              ShaderGlobals* sg, void* val)
{
    // Just to illustrate how this works, respect s and t userdata, filled
    // in with the uv coordinates.  In a real renderer, it would probably
    // look up something specific to the primitive, rather than have hard-
    // coded names.

    if (name == RS::Hashes::s && type == TypeFloat) {
        ((float*)val)[0] = sg->u;
        if (derivatives) {
            ((float*)val)[1] = sg->dudx;
            ((float*)val)[2] = sg->dudy;
        }
        return true;
    }
    if (name == RS::Hashes::t && type == TypeFloat) {
        ((float*)val)[0] = sg->v;
        if (derivatives) {
            ((float*)val)[1] = sg->dvdx;
            ((float*)val)[2] = sg->dvdy;
        }
        return true;
    }

    return false;
}


// The base class returns null, which is also what the CPU path wants (OSL then
// looks the texture up by name at shade time).  We only piggyback on the call
// to learn the filename, so the Vulkan path knows what to decode and upload.
RendererServices::TextureHandle*
SimpleRaytracer::get_texture_handle(ustring filename, ShadingContext* /*context*/,
                                    const TextureOpt* /*options*/)
{
    for (const auto& n : m_vk_texture_names)
        if (n == filename)
            return nullptr;
    m_vk_texture_names.push_back(filename);
    return nullptr;
}


bool
SimpleRaytracer::get_osl_version(ShaderGlobals* /*sg*/, bool /*derivs*/,
                                 ustringhash /*object*/, TypeDesc type,
                                 ustringhash /*name*/, void* val)
{
    if (type == TypeInt) {
        ((int*)val)[0] = OSL_VERSION;
        return true;
    }
    return false;
}


bool
SimpleRaytracer::get_camera_resolution(ShaderGlobals* /*sg*/, bool /*derivs*/,
                                       ustringhash /*object*/, TypeDesc type,
                                       ustringhash /*name*/, void* val)
{
    if (type == TypeIntArray2) {
        ((int*)val)[0] = camera.xres;
        ((int*)val)[1] = camera.yres;
        return true;
    }
    return false;
}


bool
SimpleRaytracer::get_camera_projection(ShaderGlobals* /*sg*/, bool /*derivs*/,
                                       ustringhash /*object*/, TypeDesc type,
                                       ustringhash /*name*/, void* val)
{
    if (type == TypeString) {
        ((ustringhash*)val)[0] = m_projection;
        return true;
    }
    return false;
}


bool
SimpleRaytracer::get_camera_fov(ShaderGlobals* /*sg*/, bool derivs,
                                ustringhash /*object*/, TypeDesc type,
                                ustringhash /*name*/, void* val)
{
    // N.B. in a real renderer, this may be time-dependent
    if (type == TypeFloat) {
        ((float*)val)[0] = m_fov;
        if (derivs)
            memset((char*)val + type.size(), 0, 2 * type.size());
        return true;
    }
    return false;
}


bool
SimpleRaytracer::get_camera_pixelaspect(ShaderGlobals* /*sg*/, bool derivs,
                                        ustringhash /*object*/, TypeDesc type,
                                        ustringhash /*name*/, void* val)
{
    if (type == TypeFloat) {
        ((float*)val)[0] = m_pixelaspect;
        if (derivs)
            memset((char*)val + type.size(), 0, 2 * type.size());
        return true;
    }
    return false;
}


bool
SimpleRaytracer::get_camera_clip(ShaderGlobals* /*sg*/, bool derivs,
                                 ustringhash /*object*/, TypeDesc type,
                                 ustringhash /*name*/, void* val)
{
    if (type == TypeFloatArray2) {
        ((float*)val)[0] = m_hither;
        ((float*)val)[1] = m_yon;
        if (derivs)
            memset((char*)val + type.size(), 0, 2 * type.size());
        return true;
    }
    return false;
}


bool
SimpleRaytracer::get_camera_clip_near(ShaderGlobals* /*sg*/, bool derivs,
                                      ustringhash /*object*/, TypeDesc type,
                                      ustringhash /*name*/, void* val)
{
    if (type == TypeFloat) {
        ((float*)val)[0] = m_hither;
        if (derivs)
            memset((char*)val + type.size(), 0, 2 * type.size());
        return true;
    }
    return false;
}


bool
SimpleRaytracer::get_camera_clip_far(ShaderGlobals* /*sg*/, bool derivs,
                                     ustringhash /*object*/, TypeDesc type,
                                     ustringhash /*name*/, void* val)
{
    if (type == TypeFloat) {
        ((float*)val)[0] = m_yon;
        if (derivs)
            memset((char*)val + type.size(), 0, 2 * type.size());
        return true;
    }
    return false;
}



bool
SimpleRaytracer::get_camera_shutter(ShaderGlobals* /*sg*/, bool derivs,
                                    ustringhash /*object*/, TypeDesc type,
                                    ustringhash /*name*/, void* val)
{
    if (type == TypeFloatArray2) {
        ((float*)val)[0] = m_shutter[0];
        ((float*)val)[1] = m_shutter[1];
        if (derivs)
            memset((char*)val + type.size(), 0, 2 * type.size());
        return true;
    }
    return false;
}


bool
SimpleRaytracer::get_camera_shutter_open(ShaderGlobals* /*sg*/, bool derivs,
                                         ustringhash /*object*/, TypeDesc type,
                                         ustringhash /*name*/, void* val)
{
    if (type == TypeFloat) {
        ((float*)val)[0] = m_shutter[0];
        if (derivs)
            memset((char*)val + type.size(), 0, 2 * type.size());
        return true;
    }
    return false;
}


bool
SimpleRaytracer::get_camera_shutter_close(ShaderGlobals* /*sg*/, bool derivs,
                                          ustringhash /*object*/, TypeDesc type,
                                          ustringhash /*name*/, void* val)
{
    if (type == TypeFloat) {
        ((float*)val)[0] = m_shutter[1];
        if (derivs)
            memset((char*)val + type.size(), 0, 2 * type.size());
        return true;
    }
    return false;
}


bool
SimpleRaytracer::get_camera_screen_window(ShaderGlobals* /*sg*/, bool derivs,
                                          ustringhash /*object*/, TypeDesc type,
                                          ustringhash /*name*/, void* val)
{
    // N.B. in a real renderer, this may be time-dependent
    if (type == TypeFloatArray4) {
        ((float*)val)[0] = m_screen_window[0];
        ((float*)val)[1] = m_screen_window[1];
        ((float*)val)[2] = m_screen_window[2];
        ((float*)val)[3] = m_screen_window[3];
        if (derivs)
            memset((char*)val + type.size(), 0, 2 * type.size());
        return true;
    }
    return false;
}
#endif  // #ifndef __CUDACC__



void OSL_HOSTDEVICE
SimpleRaytracer::globals_from_hit(ShaderGlobalsType& sg, const Ray& r,
                                  const Dual2<float>& t, int id, float u,
                                  float v)
{
#ifndef __CUDACC__
    memset((char*)&sg, 0, sizeof(ShaderGlobals));
#endif

#ifndef __CUDACC__
    const int meshid = std::upper_bound(scene.last_index.begin(),
                                        scene.last_index.end(), id)
                       - scene.last_index.begin();
#else
    const int meshid = m_meshids[id];
#endif

    Dual2<Vec3> direction = r.dual_direction();
    sg.I                  = direction.val();
    sg.dIdx               = direction.dx();
    sg.dIdy               = direction.dy();
    Dual2<Vec3> P         = r.point(t);
    sg.P                  = P.val();
    sg.N                  = scene.normal(P, sg.Ng, id, u, v);
    // Projecting onto the surface here
    scene.project(P, sg.N, sg.I);
    sg.dPdx        = P.dx();
    sg.dPdy        = P.dy();
    Dual2<Vec2> uv = scene.uv(P, sg.N, sg.dPdu, sg.dPdv, id, u, v);
    sg.u           = uv.val().x;
    sg.dudx        = uv.dx().x;
    sg.dudy        = uv.dy().x;
    sg.v           = uv.val().y;
    sg.dvdx        = uv.dx().y;
    sg.dvdy        = uv.dy().y;
    sg.surfacearea = m_mesh_surfacearea[meshid];
    sg.backfacing  = sg.Ng.dot(sg.I) > 0;
    if (sg.backfacing) {
        sg.N  = -sg.N;
        sg.Ng = -sg.Ng;
    }
    sg.raytype        = r.raytype;
    sg.flipHandedness = sg.dPdx.cross(sg.dPdy).dot(sg.N) < 0;

#ifndef __CUDACC__
    // In our SimpleRaytracer, the "renderstate" itself just a pointer to
    // the ShaderGlobals.
    sg.renderstate = &sg;
#endif
}



OSL_HOSTDEVICE Vec3
SimpleRaytracer::eval_background(const Dual2<Vec3>& dir, ShadingContext* ctx,
                                 int bounce)
{
    ShaderGlobalsType sg;
    memset((char*)&sg, 0, sizeof(ShaderGlobals));
    sg.I    = dir.val();
    sg.dIdx = dir.dx();
    sg.dIdy = dir.dy();
    if (bounce >= 0)
        sg.raytype = bounce > 0 ? Ray::DIFFUSE : Ray::CAMERA;
#ifndef __CUDACC__
    shadingsys->execute(*ctx, *m_shaders[backgroundShaderID].surf, sg);
#else
    StackClosurePool closure_pool;
    execute_shader(sg, render_params.bg_id, closure_pool);
#endif
    return process_background_closure((const ClosureColor*)sg.Ci);
}

Color3
SimpleRaytracer::subpixel_radiance(float x, float y, Sampler& sampler,
                                   ShadingContext* ctx)
{
#ifdef __CUDACC__
    // Scratch space for the output closures
    StackClosurePool closure_pool;
    StackClosurePool light_closure_pool;
#endif

    constexpr float inf = std::numeric_limits<float>::infinity();
    Ray r               = camera.get(x, y);
    Color3 path_weight(1, 1, 1);
    Color3 path_radiance(0, 0, 0);
    int prev_id    = -1;
    float bsdf_pdf = inf;  // camera ray has only one possible direction
    MediumStack medium_stack;


    for (int b = 0; b <= max_bounces; b++) {
        ShaderGlobalsType sg;

        // trace the ray against the scene
        Intersection hit = scene.intersect(r, inf, prev_id);
        if (hit.t == inf) {
            // we hit nothing? check background shader
            if (backgroundShaderID >= 0) {
                if (b > 0 && backgroundResolution > 0) {
                    float bg_pdf = 0;
                    Vec3 bg      = background.eval(r.direction, bg_pdf);
                    path_radiance
                        += path_weight * bg
                           * MIS::power_heuristic<MIS::WEIGHT_WEIGHT>(bsdf_pdf,
                                                                      bg_pdf);
                } else {
                    // we aren't importance sampling the background - so just run it directly
                    path_radiance += path_weight
                                     * eval_background(r.direction, ctx, b);
                }
            }
            break;
        }

        if (medium_stack.integrate(r, sampler, hit, path_weight, path_radiance,
                                   bsdf_pdf)) {
            continue;
        }

        // construct a shader globals for the hit point
        globals_from_hit(sg, r, hit.t, hit.id, hit.u, hit.v);

        if (show_globals) {
            // visualize the main fields of the shader globals
            Vec3 v = sg.Ng;
            if (show_globals == 2)
                v = sg.N;
            if (show_globals == 3)
                v = sg.dPdu.normalize();
            if (show_globals == 4)
                v = sg.dPdv.normalize();
            if (show_globals == 5)
                v = Vec3(sg.u, sg.v, 0);
            Color3 c(v.x, v.y, v.z);
            if (show_globals != 5)
                c = c * 0.5f + Color3(0.5f);
            path_radiance += path_weight * c;
            break;
        }

        const float radius = r.radius + r.spread * hit.t;

        int shaderID = scene.shaderid(hit.id);

#ifndef __CUDACC__
        if (shaderID < 0 || !m_shaders[shaderID].surf)
            break;  // no shader attached? done

        // execute shader and process the resulting list of closures
        shadingsys->execute(*ctx, *m_shaders[shaderID].surf, sg);
        if (getenv("OSL_VULKAN_SHADE_TRACE") && sg.Ci) {
            const int* id = &sg.Ci->id;
            const float* w = (const float*)(id + 1);
            fprintf(stderr, "[cpu] material %d root id=%d w=(%g,%g,%g)\n",
                    shaderID, *id, w[0], w[1], w[2]);
        }
#else
        if (shaderID < 0)
            break;  // no shader attached? done
        execute_shader(sg, shaderID, closure_pool);
#endif
        ShadingResult result;
        bool last_bounce = b == max_bounces;
        process_closure(sg, r.roughness, result, medium_stack,
                        (const ClosureColor*)sg.Ci, last_bounce);

#ifndef __CUDACC__
        const size_t lightprims_size = m_lightprims.size();
#endif

        // add self-emission
        float k = 1;
        if (m_shader_is_light[shaderID] && lightprims_size > 0) {
            const float light_pick_pdf = 1.0f / lightprims_size;
            // figure out the probability of reaching this point
            float light_pdf = light_pick_pdf
                              * scene.shapepdf(hit.id, r.origin, sg.P);
            k = MIS::power_heuristic<MIS::WEIGHT_EVAL>(bsdf_pdf, light_pdf);
        }
        path_radiance += path_weight * k * result.Le;

        // last bounce? nothing left to do
        if (last_bounce)
            break;

        // build internal pdf for sampling between bsdf closures
        result.bsdf.prepare(-sg.I, path_weight, b >= rr_depth);

        if (show_albedo_scale > 0) {
            // Instead of path tracing, just visualize the albedo
            // of the bsdf. This can be used to validate the accuracy of
            // the get_albedo method for a particular bsdf.
            path_radiance += path_weight * result.bsdf.get_albedo(-sg.I)
                             * show_albedo_scale;
            break;
        }

        // get three random numbers
        Vec3 s   = sampler.get();
        float xi = s.x;
        float yi = s.y;
        float zi = s.z;

        // trace one ray to the background
        if (backgroundResolution > 0) {
            Dual2<Vec3> bg_dir;
            float bg_pdf   = 0;
            Vec3 bg        = background.sample(xi, yi, bg_dir, bg_pdf);
            BSDF::Sample b = result.bsdf.eval(-sg.I, bg_dir.val());
            Color3 contrib = path_weight * b.weight * bg
                             * MIS::power_heuristic<MIS::WEIGHT_WEIGHT>(bg_pdf,
                                                                        b.pdf);
            if ((contrib.x + contrib.y + contrib.z) > 0) {
                ShaderGlobalsType shadow_sg;
                Ray shadow_ray          = Ray(sg.P, bg_dir.val(), radius, 0, 0,
                                              Ray::SHADOW);
                Intersection shadow_hit = scene.intersect(shadow_ray, inf,
                                                          hit.id);
                if (shadow_hit.t == inf)  // ray reached the background?
                    path_radiance += contrib;
            }
        }

        // trace a shadow ray to one of the light emitting primitives
        if (lightprims_size > 0) {
            const float light_pick_pdf = 1.0f / lightprims_size;

            // uniform probability for each light
            float xl = xi * lightprims_size;
            int ls   = floorf(xl);
            xl -= ls;

            uint32_t lid = m_lightprims[ls];
            if (lid != hit.id) {
                int shaderID = scene.shaderid(lid);

                // sample a random direction towards the object
                LightSample sample = scene.sample(lid, sg.P, xl, yi);
                BSDF::Sample b     = result.bsdf.eval(-sg.I, sample.dir);
                Color3 contrib     = path_weight * b.weight
                                     * MIS::power_heuristic<MIS::EVAL_WEIGHT>(
                                         light_pick_pdf * sample.pdf, b.pdf);
                if ((contrib.x + contrib.y + contrib.z) > 0) {
                    ShaderGlobalsType light_sg;
                    Ray shadow_ray = Ray(sg.P, sample.dir, radius, 0, 0,
                                         Ray::SHADOW);
                    // trace a shadow ray and see if we actually hit the target
                    // in this tiny renderer, tracing a ray is probably cheaper than evaluating the light shader
                    Intersection shadow_hit
                        = scene.intersect(shadow_ray, sample.dist, hit.id, lid);

#ifndef __CUDACC__
                    const bool did_hit = shadow_hit.t == sample.dist;
#else
                    // The hit distance on the device is not as precise as on
                    // the CPU, so we need to allow a little wiggle room. An
                    // epsilon of 1e-3f empirically gives results that closely
                    // match the CPU for the test scenes, so that's what we're
                    // using.
                    const bool did_hit = fabsf(shadow_hit.t - sample.dist)
                                         < 1e-3f;
#endif
                    if (did_hit) {
                        // setup a shader global for the point on the light
                        globals_from_hit(light_sg, shadow_ray, sample.dist, lid,
                                         sample.u, sample.v);
#ifndef __CUDACC__
                        // execute the light shader (for emissive closures only)
                        shadingsys->execute(*ctx, *m_shaders[shaderID].surf,
                                            light_sg);
#else
                        execute_shader(light_sg, shaderID, light_closure_pool);
#endif
                        ShadingResult light_result;
                        process_closure(light_sg, r.roughness, light_result,
                                        medium_stack,
                                        (const ClosureColor*)light_sg.Ci, true);
                        // accumulate contribution
                        path_radiance += contrib * light_result.Le;
                    }
                }
            }
        }

        // trace indirect ray and continue
        BSDF::Sample p = result.bsdf.sample(-sg.I, xi, yi, zi);
        path_weight *= p.weight;
        bsdf_pdf  = p.pdf;
        r.raytype = Ray::DIFFUSE;  // FIXME? Use DIFFUSE for all indiirect rays
        r.direction = p.wi;
        r.radius    = radius;
        // Just simply use roughness as spread slope
        r.spread    = std::max(r.spread, p.roughness);
        r.roughness = p.roughness;

        // has the sammpled sampled dir crossed surface?
        bool transmitted = sg.Ng.dot(p.wi) < 0;

        if (transmitted) {
            if (!sg.backfacing) {  // if entering and crossing surface
                medium_stack.add_medium(result.medium_data);
            } else {
                medium_stack.pop_medium();
            }
        }

        if (!(path_weight.x > 0) && !(path_weight.y > 0)
            && !(path_weight.z > 0))
            break;  // filter out all 0's or NaNs
        prev_id  = hit.id;
        r.origin = sg.P;
    }
    return path_radiance;
}



OSL_HOSTDEVICE Color3
SimpleRaytracer::antialias_pixel(int x, int y, ShadingContext* ctx)
{
    Color3 result(0, 0, 0);
    for (int si = 0, n = aa * aa; si < n; si++) {
        Sampler sampler(x, y, si);
        // jitter pixel coordinate [0,1)^2
        Vec3 j = no_jitter ? Vec3(0.5f, 0.5f, 0) : sampler.get();
        // warp distribution to approximate a tent filter [-1,+1)^2
        j.x *= 2;
        j.x = j.x < 1 ? sqrtf(j.x) - 1 : 1 - sqrtf(2 - j.x);
        j.y *= 2;
        j.y = j.y < 1 ? sqrtf(j.y) - 1 : 1 - sqrtf(2 - j.y);
        // trace eye ray (apply jitter from center of the pixel)
        Color3 r = subpixel_radiance(x + 0.5f + j.x, y + 0.5f + j.y, sampler,
                                     ctx);
        // Per-sample dump of one pixel, the CPU counterpart of the Vulkan
        // path's OSL_VULKAN_DEBUG_PIXEL print: with it the two tracers' four
        // samples can be compared one by one instead of only their average.
        if (const char* dbg = getenv("OSL_VULKAN_DEBUG_PIXEL")) {
            int px = -1, py = -1;
            if (sscanf(dbg, "%d,%d", &px, &py) == 2 && px == x && py == y)
                fprintf(stderr, "[cpu] sample %d px(%d,%d) jitter(%.6f,%.6f) "
                                "= %g %g %g\n",
                        si, x, y, j.x, j.y, r.x, r.y, r.z);
        }
        // mix in result via lerp for numerical stability
        result = OIIO::lerp(result, r, 1.0f / (si + 1));
    }
    return result;
}


#ifndef __CUDACC__
// ---------------------------------------------------------------------------
// Vulkan shading path
// ---------------------------------------------------------------------------

namespace {

// The stride of one invocation's ShadeBlock.  liboslexec/vulkan_types.h is the
// authority (vulkan_abi_check.cpp static_asserts it against OSL::ShaderGlobals
// at build time); it is repeated here because that header is internal to
// liboslexec and not installed.
const size_t kShadeBlockStride = 1424;

}  // namespace


static bool
decode_texture(const std::string& filename, VulkanShading::Texture& out,
               int cap);
static int
choose_texture_cap(const std::vector<ustring>& names, double budget);


bool
SimpleRaytracer::vulkan_fallback_allowed() const
{
    const char* allow = getenv("OSL_VULKAN_ALLOW_CPU_FALLBACK");
    return allow && OIIO::Strutil::stoi(std::string(allow)) != 0;
}


void
SimpleRaytracer::vulkan_report_failure(const char* what, const char* detail)
{
    // Nothing to report when the device path was not asked for, or when the
    // caller explicitly opted back into the CPU fallback.
    if (!m_vulkan_requested || vulkan_fallback_allowed())
        return;
    m_vulkan_hard_failure = true;
    if (m_vulkan_failure_reported.exchange(true))
        return;  // first failure only, no stderr flood from every thread
    const char* tail = ". The CPU fallback is disabled because OSL_USE_VULKAN "
                       "was set; export OSL_VULKAN_ALLOW_CPU_FALLBACK=1 to "
                       "permit it";
    if (detail && *detail)
        errhandler().errorfmt("[vulkan] {}: {}{}", what, detail, tail);
    else
        errhandler().errorfmt("[vulkan] {}{}", what, tail);
}


void
SimpleRaytracer::init_vulkan_shading()
{
    m_vulkan_requested        = false;
    m_vulkan_hard_failure     = false;
    m_vulkan_failure_reported = false;
    m_vk_gen                  = -1;
    m_vk_intersect            = -1;
    m_vk_compact              = -1;
    m_vk_bucket_tail          = -1;
    m_vk_shade.clear();
    m_vk_light_group          = -1;
    m_vk.reset();

    const char* enable = getenv("OSL_USE_VULKAN");
    m_vulkan_requested = enable && OIIO::Strutil::stoi(std::string(enable)) != 0;
    if (!m_vulkan_requested)
        return;

    // Everything below is paid once per process, not per frame: device
    // creation, the OSO -> module IR assembly, clspv, one pipeline per kernel,
    // and the texture decode.  Report it on its own line so a run's wall clock
    // can be split into setup (mostly shader compilation) and frame time.
    OIIO::Timer t_setup;

    m_vk.reset(new VulkanShading);
    std::string err;
    if (!m_vk->init(err)) {
        m_vk.reset();
        fprintf(stderr, "[vulkan] device init failed: %s\n", err.c_str());
        vulkan_report_failure("device init failed", err.c_str());
        return;
    }
    fprintf(stderr, "[vulkan] device: %s\n", m_vk->device_name().c_str());

    // Assemble one module out of every group plus the device wavefront
    // renderer.  The module carries three kernels (generation, intersection,
    // shading) and the host creates one compute pipeline per entry point; they
    // share the module so every pass sees the same descriptor set and storage
    // buffer.  A pass has to be able to call *any* material, and SPIR-V modules
    // cannot call across modules, which is why everything is one module.
    // See src/liboslexec/vulkan_module.cpp.
    std::vector<std::string> irs;
    std::vector<std::vector<std::string>> ents;
    m_vk_dispatch_id.assign(m_shaders.size(), -1);
    for (size_t i = 0; i < m_shaders.size(); ++i) {
        if (!m_shaders[i].surf)
            continue;
        // Groups are compiled lazily (OSL's ShaderGroupEnd only builds the
        // group data; the LLVM/clspv work happens on demand), so the IR does
        // not exist yet when the renderer sets up.  Force the compile, exactly
        // like the OptiX renderer does before it asks for PTX.
        shadingsys->optimize_group(&*m_shaders[i].surf, nullptr);
        // The dispatch numbers the groups it is handed in order, so the
        // material's case index is the position just before this push.
        m_vk_dispatch_id[i] = (int)irs.size();
        irs.push_back(OSL::pvt::vulkan_group_ir(*m_shaders[i].surf));
        ents.push_back(OSL::pvt::vulkan_group_entry_names(*m_shaders[i].surf));
        if (irs.back().empty()) {
            fprintf(stderr,
                    "[vulkan] material %zu kept no Vulkan IR (was the group "
                    "compiled with the Vulkan backend enabled?)\n",
                    i);
            vulkan_report_failure("a material kept no Vulkan IR", nullptr);
        }
    }
    // Which groups shade the light primitives: every shading kernel needs them
    // all reachable for the explicit light sample, so they go into the module
    // builder before the module is assembled.  A scene can have more than one
    // -- render-shaderball has two emitter groups, and a light primitive can
    // belong to either -- and a kernel that can only reach one of them renders
    // the light of that group as black.
    for (size_t i = 0; i < m_shaders.size(); ++i) {
        if (m_shader_is_light[i] && m_vk_dispatch_id[i] >= 0) {
            if (m_vk_light_group < 0)
                m_vk_light_group = m_vk_dispatch_id[i];
            m_vk_light_groups.push_back(m_vk_dispatch_id[i]);
        }
    }
    std::string mod_ir, log;
    if (!OSL::pvt::vulkan_build_render_module(irs, ents, mod_ir, log,
                                              m_vk_light_groups)) {
        fprintf(stderr, "[vulkan] module assembly failed: %s\n", log.c_str());
        vulkan_report_failure("module assembly failed", log.c_str());
        return;
    }
    fprintf(stderr, "[vulkan] module: %zu group(s), %zu bytes of IR\n",
            irs.size(), mod_ir.size());
    if (const char* dump = getenv("OSL_VULKAN_DUMP_BATCH_IR")) {
        OIIO::ofstream f;
        OIIO::Filesystem::open(f, dump);
        if (f)
            f << mod_ir;
        // Also write each group's own IR, so a per-group bisect of a clspv
        // failure does not need a debugger.
        for (size_t i = 0; i < irs.size(); ++i) {
            std::string one
                = std::string(dump) + ".g" + std::to_string(i) + ".ll";
            OIIO::ofstream gf;
            OIIO::Filesystem::open(gf, one);
            if (gf)
                gf << irs[i];
        }
    }
    std::vector<uint32_t> spirv;
    bool spirv_ok = false;
    // OSL_VULKAN_SPIRV_LOAD=<file> takes the module from disk instead of
    // compiling the one just assembled.  Assembly still runs -- the entry
    // names, the group count and the arena layout all come from the IR -- but
    // nothing is emitted, so a module that was edited by hand or shrunk by
    // spirv-reduce can be tried against the driver without a rebuild.  That is
    // the only practical way to bisect a fault that needs a live dispatch.
    if (const char* load = getenv("OSL_VULKAN_SPIRV_LOAD")) {
        FILE* fp = fopen(load, "rb");
        long n   = 0;
        if (fp) {
            fseek(fp, 0, SEEK_END);
            n = ftell(fp);
            fseek(fp, 0, SEEK_SET);
            if (n > 0 && n % 4 == 0) {
                spirv.resize(size_t(n) / 4);
                if (fread(spirv.data(), 4, spirv.size(), fp) != spirv.size())
                    n = 0;
            } else {
                n = 0;
            }
            fclose(fp);
        }
        if (spirv.empty()) {
            fprintf(stderr, "[vulkan] cannot read %s as SPIR-V\n", load);
            vulkan_report_failure("SPIR-V load failed", load);
            return;
        }
        fprintf(stderr, "[vulkan] loaded %s (%zu words)\n", load, spirv.size());
        spirv_ok = true;
    }
    // OSL_VULKAN_LLVM_SPIRV=1 routes the same module text through LLVM's own
    // SPIR-V backend (Vulkan flavor) instead of clspv.  See
    // src/liboslexec/vulkan_spirv_llvm.cpp for what the flavor needs; a build
    // without clspv takes that route unconditionally, because there is no
    // other emitter in the binary.
    if (spirv.empty() && OSL::pvt::vulkan_llvm_spirv_active()) {
        OSL::pvt::VulkanAddressSpaceStats st
            = OSL::pvt::vulkan_address_space_stats(mod_ir);
        fprintf(stderr,
                "[vulkan] LLVM SPIR-V backend: %d kernel(s) of %d function(s), "
                "pointers: %d global, %d generic, %d function\n",
                st.kernels, st.functions, st.global, st.generic, st.function);
        spirv_ok = OSL::pvt::vulkan_compile_ir_via_llvm(mod_ir, spirv, log);
    } else if (spirv.empty()) {
        spirv_ok = OSL::pvt::clspv_compile(mod_ir,
                                           "-x ir --arch=spirv64 --spv-version=1.4",
                                           spirv, log);
    }
    if (!spirv_ok) {
        fprintf(stderr, "[vulkan] SPIR-V codegen failed: %s\n", log.c_str());
        vulkan_report_failure("SPIR-V codegen failed", log.c_str());
        return;
    }
    fprintf(stderr, "[vulkan] SPIR-V: %zu words\n", spirv.size());
    if (const char* spvpath = getenv("OSL_VULKAN_DUMP_SPV")) {
        FILE* fp = fopen(spvpath, "wb");
        if (fp) {
            fwrite(spirv.data(), sizeof(uint32_t), spirv.size(), fp);
            fclose(fp);
            fprintf(stderr, "[vulkan] wrote %s\n", spvpath);
        }
    }
    // Entry names must match the kernels vulkan_module.cpp synthesises: four
    // wavefront passes plus one shading kernel per material.  The material
    // groups are what the host sorts the wave into, so the count has to be the
    // number of groups in the module.
    //
    // Every one of them is a full pipeline build in the driver, which is what
    // makes setup dominate a render (290-450 s on this machine).  They are
    // independent of each other -- same SPIR-V module, different entry point --
    // so they go through add_shaders() and the driver compiles several at once.
    // OSL_VULKAN_PIPE_THREADS overrides the thread count; a value <= 0 means
    // serial.
    std::vector<std::string> shade_entries(irs.size());
    std::vector<const char*> entries { "osl_kernel_gen", "osl_kernel_intersect",
                                       "osl_kernel_compact",
                                       "osl_kernel_bucket_tail" };
    for (size_t i = 0; i < irs.size(); ++i) {
        shade_entries[i] = "osl_kernel_shade" + std::to_string(i);
        entries.push_back(shade_entries[i].c_str());
    }
    int threads = (int)std::thread::hardware_concurrency();
    if (const char* n = getenv("OSL_VULKAN_PIPE_THREADS"))
        threads = atoi(n);
    if (threads <= 0)
        threads = 1;
    fprintf(stderr, "[vulkan] creating %zu pipelines on %d thread(s)...\n",
            entries.size(), threads);
    std::vector<int> ids;
    if (!m_vk->add_shaders(spirv.data(), spirv.size(), entries, ids, threads,
                           err)) {
        fprintf(stderr, "[vulkan] pipeline creation failed: %s\n",
                err.c_str());
        vulkan_report_failure("wavefront pipeline failed", err.c_str());
        return;
    }
    m_vk_gen         = ids[0];
    m_vk_intersect   = ids[1];
    m_vk_compact     = ids[2];
    m_vk_bucket_tail = ids[3];
    m_vk_shade.assign(ids.begin() + 4, ids.end());
    upload_vulkan_textures();
    fprintf(stderr,
            "[vulkan] wavefront pipeline ready (gen %d, intersect %d, %zu shade "
            "kernels, light group %d)\n",
            m_vk_gen, m_vk_intersect, m_vk_shade.size(), m_vk_light_group);
    fprintf(stderr,
            "[vulkan] setup: %.2f s (device, shader compile, pipelines, "
            "textures)\n",
            t_setup());
}


/// Decode every texture the shaders referenced and hand it to the device.
/// Shared by the per-material path and the whole-frame (batch) path, because
/// the texture table lives at the same buffer offsets either way.
void
SimpleRaytracer::upload_vulkan_textures()
{
    if (!m_vk || m_vk_texture_names.empty())
        return;
    std::string err;
    // Most of the buffer is available to textures; the rest has to hold the
    // frame layout, which starts at texture_end().  Measured on the set with
    // the largest footprint together (shaderball: 128x128 aa8, seven 2048^2
    // walls and a 7500^2 ground), the frame itself needs ~44 MB, so 60% of a
    // 256 MB buffer leaves room to spare, and the extra 10% is what lets the
    // ground keep a 1024-texel level instead of 512: at 512 the floor reads
    // visibly softer than the CPU reference, at 1024 it is indistinguishable
    // from the 7500^2 original in the report crops.
    const double budget_mb = getenv("OSL_VULKAN_BUFFER_MB")
                                 ? OIIO::Strutil::from_string<double>(
                                       getenv("OSL_VULKAN_BUFFER_MB"))
                                 : 256.0;
    const int cap = choose_texture_cap(m_vk_texture_names, 0.6 * budget_mb * 1e6);
    std::vector<VulkanShading::Texture> texs;
    bool trace = getenv("OSL_VULKAN_TEXTURE_TRACE") != nullptr;
    auto t_begin = std::chrono::steady_clock::now();
    for (const auto& name : m_vk_texture_names) {
        VulkanShading::Texture t;
        t.hash = (unsigned long long)name.hash();
        if (!decode_texture(name.string(), t, cap)) {
            fprintf(stderr,
                    "[vulkan] texture '%s' could not be decoded on the host; "
                    "the device will sample it as missing\n",
                    name.c_str());
            continue;
        }
        if (trace) {
            double dt = std::chrono::duration<double>(std::chrono::steady_clock::now()
                                                      - t_begin)
                            .count();
            fprintf(stderr, "[vulkan] decoded %.1f MB in %.2f s (%.2f s total)\n",
                    (double)t.rgba.size() * sizeof(float) * 1e-6, dt, dt);
        }
        texs.push_back(std::move(t));
    }
    auto t_set = std::chrono::steady_clock::now();
    if (!m_vk->set_textures(texs, err))
        fprintf(stderr, "[vulkan] texture upload failed: %s\n", err.c_str());
    else
        fprintf(stderr, "[vulkan] %zu texture(s) uploaded to the device\n",
                texs.size());
    if (trace) {
        double dt
            = std::chrono::duration<double>(std::chrono::steady_clock::now()
                                            - t_set)
                  .count();
        double all = std::chrono::duration<double>(std::chrono::steady_clock::now()
                                                   - t_begin)
                         .count();
        fprintf(stderr,
                "[vulkan] texture set: %.2f s to decode, %.2f s to upload, "
                "%.2f s total\n",
                all - dt, dt, all);
    }
}


/// Longest side of the level the device gets.  The device samples RGBA32F
/// texels out of the same storage buffer that holds the per-pixel shade blocks,
/// so a scene's textures have to be a small part of it: the shaderball set is
/// seven 2048^2 walls plus a 7500^2 ground plane, which as float texels with
/// their mip chains is ~1.8 GB -- far past the 256 MB the buffer holds
/// (`set_textures` refuses the whole upload and every `texture()` returns
/// black).
///
/// The cap is therefore chosen per scene instead of being a constant: the
/// textures keep their own resolution whenever the whole set fits in the
/// budget, and only a set that does not fit is reduced (uniformly, so every
/// texture keeps the same ratio between its texel size and the CPU's).  This
/// matters for more than sharpness: a downscaled environment map moves its hot
/// spots by a fraction of a texel, and with `render-raytypes`' 4-sample
/// background those land on different pixels than the reference, which shows
/// up as isolated pixels off by an order of magnitude.
static const int kTexBaseMax = 2048;


// Bytes one texture occupies on the device at a given base cap: the levels of
// a chain, 4/3 of the base level, with `nchans` floats per texel.  The texel
// count is the place to save room: three channels instead of four holds a
// level sqrt(4/3) wider for the same bytes, and the shaderball walls ship as
// RGB, so that is what the alpha-less case gets.
static double
texture_chain_bytes(int w, int h, int cap, int nchans = 4)
{
    int nw = w, nh = h;
    int big = w > h ? w : h;
    if (big > cap) {
        if (w >= h) {
            nw = cap;
            nh = (int)std::lround((double)h * (double)cap / (double)w);
        } else {
            nh = cap;
            nw = (int)std::lround((double)w * (double)cap / (double)h);
        }
    }
    if (nw < 1)
        nw = 1;
    if (nh < 1)
        nh = 1;
    double bytes = 0.0, area = (double)nw * (double)nh;
    double texel = 4.0 * (double)nchans;
    while (nw > 1 || nh > 1) {
        bytes += area * texel;
        nw = nw > 1 ? nw / 2 : 1;
        nh = nh > 1 ? nh / 2 : 1;
        area = (double)nw * (double)nh;
    }
    bytes += area * texel;
    return bytes;
}


// Pick the largest cap that keeps the decoded set inside `budget` bytes, then
// fall back to halving until it does (128 texels is the floor, after which the
// upload is going to fail anyway).
static int
choose_texture_cap(const std::vector<ustring>& names, double budget)
{
    std::vector<std::pair<int, int>> sizes;
    std::vector<int> chans;
    sizes.reserve(names.size());
    for (const auto& name : names) {
        int w = 0, h = 0, ch = 3;
        if (auto in = OIIO::ImageInput::open(name.string())) {
            const OIIO::ImageSpec& spec = in->spec();
            w = spec.width, h = spec.height;
            ch = spec.nchannels >= 4 ? 4 : 3;
        }
        sizes.push_back({ w, h });
        chans.push_back(ch);
    }
    for (int cap = kTexBaseMax; cap >= 128; cap /= 2) {
        double total = 0.0;
        for (size_t i = 0; i < sizes.size(); ++i)
            if (sizes[i].first > 0 && sizes[i].second > 0)
                total += texture_chain_bytes(sizes[i].first, sizes[i].second,
                                             cap, chans[i]);
        if (total <= budget || cap == 128) {
            if (getenv("OSL_VULKAN_TEXTURE_TRACE"))
                fprintf(stderr,
                        "[vulkan] texture cap %d: %.1f MB for %zu texture(s)\n",
                        cap, total * 1e-6, sizes.size());
            return cap;
        }
    }
    return 128;
}


// Decode one texture into RGBA32F, with a mip chain the kernel can walk.
//
// The .tx files the test scenes use carry a full chain, but the shaderball
// walls ship as plain .exr at a resolution no storage buffer can hold, so the
// chain is generated here: a box-filtered base at `kTexBaseMax` (or the image's
// own size, if smaller), then repeated 2x2 averaging down to 1x1.  Every level
// after the first is half the previous one, which is what the device's level
// walk assumes.
static bool
decode_texture(const std::string& filename, VulkanShading::Texture& out,
               int cap)
{
    OIIO::ImageBuf src(filename);
    if (!src.read(0, 0, true, OIIO::TypeDesc::FLOAT))
        return false;

    int w = src.spec().width, h = src.spec().height;
    if (w <= 0 || h <= 0)
        return false;

    // Base level: longest side capped, aspect preserved.
    int nw  = w, nh = h;
    int big = w > h ? w : h;
    if (big > cap) {
        if (w >= h) {
            nw = cap;
            nh = (int)std::lround((double)h * (double)cap / (double)w);
        } else {
            nh = cap;
            nw = (int)std::lround((double)w * (double)cap / (double)h);
        }
        if (nw < 1)
            nw = 1;
        if (nh < 1)
            nh = 1;
        // Box filter: the resize ratio is the mip ratio, so this is the same
        // area average the CPU's own mip chain would hold, without aliasing the
        // way a point-sampled reduction would.
        OIIO::ImageBuf small;
        small.reset(OIIO::ImageSpec(nw, nh, src.nchannels(),
                                    OIIO::TypeDesc::FLOAT));
        if (!OIIO::ImageBufAlgo::resize(small, src, {{"filtername", "box"}}))
            return false;
        src.copy(small);
    }

    if (getenv("OSL_VULKAN_TEXTURE_TRACE"))
        fprintf(stderr, "[vulkan] texture %s: %dx%d -> %dx%d (mip chain)\n",
                filename.c_str(), w, h, nw, nh);

    // Level 0: expand whatever channel count the file has to the three
    // colour channels this path samples, and keep the alpha only when the
    // file really has one.  Storing three floats instead of four for the
    // alpha-less textures (nearly all of them) is what buys the base
    // resolution below: the same budget then holds a level twice as wide,
    // which is the difference between a smeared and a sharp ground plane.
    out.width  = nw;
    out.height = nh;
    out.level_width.clear();
    out.level_height.clear();
    out.rgba.clear();
    int nchans   = src.nchannels();
    int ch       = nchans >= 4 ? 4 : 3;
    out.channels = ch;
    int lw = nw, lh = nh;
    out.level_width.push_back(lw);
    out.level_height.push_back(lh);
    out.rgba.resize((size_t)lw * lh * ch);
    {
        // Go through the iterator rather than pixeladdr: it also handles a
        // scanline-backed buffer whose rows are not contiguous in memory.
        const int xbeg = src.roi().xbegin, ybeg = src.roi().ybegin;
        OIIO::ImageBuf::ConstIterator<float> it(src);
        for (; !it.done(); ++it) {
            size_t idx = ((size_t)(it.y() - ybeg) * lw + (it.x() - xbeg)) * ch;
            float* dst = out.rgba.data() + idx;
            dst[0]     = it[0];
            dst[1]     = nchans > 1 ? it[1] : it[0];
            dst[2]     = nchans > 2 ? it[2] : it[0];
            if (ch == 4)
                dst[3] = it[3];
        }
    }

    // The rest of the chain: 2x2 average of the level before it.
    while (lw > 1 || lh > 1) {
        int pw = lw, ph = lh;
        lw = pw > 1 ? pw / 2 : 1;
        lh = ph > 1 ? ph / 2 : 1;
        size_t prev_off = out.rgba.size() - (size_t)pw * ph * ch;
        size_t off0     = out.rgba.size();
        out.rgba.resize(off0 + (size_t)lw * lh * ch);
        const float* p = out.rgba.data() + prev_off;
        float* cur     = out.rgba.data() + off0;
        for (int y = 0; y < lh; ++y) {
            int y0 = 2 * y, y1 = 2 * y + 1 < ph ? 2 * y + 1 : ph - 1;
            for (int x = 0; x < lw; ++x) {
                int x0 = 2 * x, x1 = 2 * x + 1 < pw ? 2 * x + 1 : pw - 1;
                const float* a = p + ((size_t)y0 * pw + x0) * ch;
                const float* b = p + ((size_t)y0 * pw + x1) * ch;
                const float* c = p + ((size_t)y1 * pw + x0) * ch;
                const float* d = p + ((size_t)y1 * pw + x1) * ch;
                float* o       = cur + ((size_t)y * lw + x) * ch;
                for (int k = 0; k < ch; ++k)
                    o[k] = 0.25f * (a[k] + b[k] + c[k] + d[k]);
            }
        }
        out.level_width.push_back(lw);
        out.level_height.push_back(lh);
    }
    return true;
}




void
SimpleRaytracer::prepare_render()
{
    // Retrieve and validate options
    aa                = std::max(1, options.get_int("aa"));
    no_jitter         = options.get_int("no_jitter") != 0;
    max_bounces       = options.get_int("max_bounces");
    rr_depth          = options.get_int("rr_depth");
    show_albedo_scale = options.get_float("show_albedo_scale");
    show_globals      = options.get_int("show_globals");

    // Prepare the background importance table (if requested) *before*
    // init_vulkan_shading(): executing the background shader is what makes the
    // renderer see the texture it samples (get_texture_handle records the name),
    // and the Vulkan path can only upload textures it learned about.
    if (backgroundResolution > 0 && backgroundShaderID >= 0) {
        // get a context so we can make several background shader calls
        OSL::PerThreadInfo* thread_info = shadingsys->create_thread_info();
        ShadingContext* ctx             = shadingsys->get_context(thread_info);

        // build importance table to optimize background sampling
        auto evaler = [this](const Dual2<Vec3>& dir, ShadingContext* ctx) {
            return this->eval_background(dir, ctx);
        };
        background.prepare(backgroundResolution, evaler, ctx);

        // release context
        shadingsys->release_context(ctx);
        shadingsys->destroy_thread_info(thread_info);
    } else {
        // we aren't directly evaluating the background
        backgroundResolution = 0;
    }

    init_vulkan_shading();

    prepare_geometry();

    // build bvh and prepare triangles
    scene.prepare(errhandler());
    prepare_lights();

#    if 0
    // dump scene to disk as obj for debugging purposes
    // TODO: make this a feature?
    FILE* fp = fopen("/tmp/test.obj", "w");
    for (Vec3 v : scene.verts)
        fprintf(fp, "v %.9g %.9g %.9g\n", v.x, v.y, v.z);
    for (TriangleIndices t : scene.triangles)
        fprintf(fp, "f %d %d %d\n", 1 + t.a, 1 + t.b, 1 + t.c);
    fclose(fp);
#    endif
}



void
SimpleRaytracer::prepare_lights()
{
    m_mesh_surfacearea.reserve(scene.last_index.size());

    // measure the total surface area of each mesh
    int first_index = 0;
    for (int last_index : scene.last_index) {
        float area = 0;
        for (int index = first_index; index < last_index; index++) {
            area += scene.primitivearea(index);
        }
        m_mesh_surfacearea.emplace_back(area);
        first_index = last_index;
    }
    // collect all light emitting triangles
    for (unsigned t = 0, n = scene.num_prims(); t < n; t++) {
        int shaderID = scene.shaderid(t);
        if (shaderID < 0 || !m_shaders[shaderID].surf)
            continue;  // no shader attached
        if (m_shader_is_light[shaderID])
            m_lightprims.emplace_back(t);
    }
    if (!m_lightprims.empty())
        errhandler().infofmt("Found {} triangles to be treated as lights",
                             m_lightprims.size());
}


void
SimpleRaytracer::prepare_geometry()
{
    bool have_displacement = false;
    for (const Material& m : shaders()) {
        if (m.disp) {
            have_displacement = true;
            break;
        }
    }
    if (have_displacement) {
        errhandler().infofmt("Evaluating displacement shaders");
        // Loop through all triangles and run displacement shader if there is one
        // or copy the input point if there is none
        std::vector<Vec3> disp_verts(scene.verts.size(), Vec3(0, 0, 0));
        std::vector<int> valance(
            scene.verts.size(),
            0);  // number of times each vertex has been displaced

        OSL::PerThreadInfo* thread_info = shadingsys->create_thread_info();
        ShadingContext* ctx             = shadingsys->get_context(thread_info);

        bool has_smooth_normals = false;
        for (int primID = 0, nprims = scene.triangles.size(); primID < nprims;
             primID++) {
            Vec3 p[3], n[3];
            Vec2 uv[3];

            p[0] = scene.verts[scene.triangles[primID].a];
            p[1] = scene.verts[scene.triangles[primID].b];
            p[2] = scene.verts[scene.triangles[primID].c];

            valance[scene.triangles[primID].a]++;
            valance[scene.triangles[primID].b]++;
            valance[scene.triangles[primID].c]++;

            int shaderID = scene.shaderid(primID);
            if (shaderID < 0 || !m_shaders[shaderID].disp) {
                disp_verts[scene.triangles[primID].a] += p[0];
                disp_verts[scene.triangles[primID].b] += p[1];
                disp_verts[scene.triangles[primID].c] += p[2];
                continue;
            }


            Vec3 Ng    = (p[0] - p[1]).cross(p[0] - p[2]);
            float area = 0.5f * Ng.length();
            Ng         = Ng.normalize();
            if (scene.n_triangles[primID].a >= 0) {
                n[0]               = scene.normals[scene.n_triangles[primID].a];
                n[1]               = scene.normals[scene.n_triangles[primID].b];
                n[2]               = scene.normals[scene.n_triangles[primID].c];
                has_smooth_normals = true;
            } else {
                n[0] = n[1] = n[2] = Ng;
            }

            if (scene.uv_triangles[primID].a >= 0) {
                uv[0] = scene.uvs[scene.uv_triangles[primID].a];
                uv[1] = scene.uvs[scene.uv_triangles[primID].b];
                uv[2] = scene.uvs[scene.uv_triangles[primID].c];
            } else {
                uv[0] = uv[1] = uv[2] = Vec2(0, 0);
            }

            // displace each vertex
            for (int i = 0; i < 3; i++) {
                ShaderGlobals sg = {};
                sg.P             = p[i];
                sg.Ng            = Ng;
                sg.N             = n[i];
                sg.u             = uv[i].x;
                sg.v             = uv[i].y;
                sg.I             = (p[i] - camera.eye).normalize();
                sg.surfacearea   = area;
                sg.renderstate   = &sg;

                shadingsys->execute(*ctx, *m_shaders[shaderID].disp, sg);

                p[i] = sg.P;
            }
            disp_verts[scene.triangles[primID].a] += p[0];
            disp_verts[scene.triangles[primID].b] += p[1];
            disp_verts[scene.triangles[primID].c] += p[2];
        }

        // release context
        shadingsys->release_context(ctx);
        shadingsys->destroy_thread_info(thread_info);

        // average each vertex by the number of times it was displaced
        for (int i = 0, n = scene.verts.size(); i < n; i++) {
            if (valance[i] > 0)
                disp_verts[i] /= float(valance[i]);
            else
                disp_verts[i] = scene.verts[i];
        }
        // replace old data with the new
        scene.verts = std::move(disp_verts);

        if (has_smooth_normals) {
            // Recompute the vertex normals (if we had some)
            std::vector<Vec3> disp_normals(scene.normals.size(), Vec3(0, 0, 0));
            for (int primID = 0, nprims = scene.triangles.size();
                 primID < nprims; primID++) {
                if (scene.n_triangles[primID].a >= 0) {
                    Vec3 p[3];
                    p[0] = scene.verts[scene.triangles[primID].a];
                    p[1] = scene.verts[scene.triangles[primID].b];
                    p[2] = scene.verts[scene.triangles[primID].c];
                    // don't normalize to weight by area
                    Vec3 Ng = (p[0] - p[1]).cross(p[0] - p[2]);
                    disp_normals[scene.n_triangles[primID].a] += Ng;
                    disp_normals[scene.n_triangles[primID].b] += Ng;
                    disp_normals[scene.n_triangles[primID].c] += Ng;
                }
            }
            for (Vec3& n : disp_normals)
                n = n.normalize();
            scene.normals = std::move(disp_normals);
        }
    }
}


/// Lay the whole scene out in the device storage buffer, dispatch the batch
/// kernel once and read the floating-point image back.
///
/// Buffer layout (all offsets from the start of the buffer, and all of them
/// mirrored into FrameParams so the kernel can find them):
///
///   [0, sizeof(FrameParams))                 FrameParams
///   [after the texture region, 16-aligned)   triangles, vertices, uvs,
///                                            uv_triangles, normals,
///                                            n_triangles, tri shader ids,
///                                            the float4 output image, and one
///                                            ShadeBlock per pixel (arena)
///
/// Nothing in this layout overlaps the texture table and texels, which is why
/// the arena starts at texture_end(): the shaders sample textures through the
/// same buffer.
bool
SimpleRaytracer::render_vulkan_frame(int xres, int yres)
{
    using namespace osl_vk_abi;
    std::string err;
    if (!m_vk || !m_vk->ready() || m_vk_gen < 0 || m_vk_intersect < 0
        || m_vk_compact < 0 || m_vk_bucket_tail < 0 || m_vk_shade.empty())
        return false;

    // Times everything the frame costs on this side: the buffer uploads,
    // the wavefront dispatches and the read-back -- but not the pipeline setup,
    // which init_vulkan_shading already reported separately.
    OIIO::Timer t;

    size_t cursor = (m_vk->texture_end() + 15) & ~(size_t)15;
    if (cursor < kFrameParamsOffset + sizeof(FrameParams))
        cursor = kFrameParamsOffset + sizeof(FrameParams);
    auto take = [&cursor](size_t bytes) {
        cursor = (cursor + 15) & ~(size_t)15;
        size_t at = cursor;
        cursor += bytes;
        return at;
    };

    size_t ntris   = scene.triangles.size();
    size_t nverts  = scene.verts.size();
    size_t nuv     = scene.uvs.size();
    size_t nnorm   = scene.normals.size();
    size_t npix    = (size_t)xres * (size_t)yres;

    size_t tri_off  = take(ntris * sizeof(TriangleIndices));
    size_t vert_off = take(nverts * sizeof(float) * 3);
    size_t uv_off   = take(nuv * sizeof(float) * 2);
    size_t tuv_off  = take(scene.uv_triangles.size() * sizeof(TriangleIndices));
    size_t nrm_off  = take(nnorm * sizeof(float) * 3);
    size_t tn_off   = take(scene.n_triangles.size() * sizeof(TriangleIndices));
    size_t sh_off   = take(scene.shaderids.size() * sizeof(int));
    size_t lp_count = m_lightprims.size();
    size_t lp_off   = take(lp_count * sizeof(int));
    /// sg->surfacearea, one float per primitive: the total area of the mesh the
    /// primitive belongs to, exactly what testrender hands the shader
    /// (simpleraytracer.cpp:945).  emitter.osl divides its power by it, so a
    /// zero here silences every light in the scene.
    std::vector<float> tri_area(ntris, 0.0f);
    {
        int first = 0;
        for (size_t m = 0; m < scene.last_index.size(); ++m) {
            int last   = scene.last_index[m];
            float area = (m < m_mesh_surfacearea.size())
                             ? (float)m_mesh_surfacearea[m]
                             : 0.0f;
            for (int t = first; t < last && (size_t)t < ntris; ++t)
                tri_area[t] = area;
            first = last;
        }
    }
    size_t area_off = take(tri_area.size() * sizeof(float));
    /// The CPU BVH, uploaded as the two flat arrays it already is: nodes are
    /// byte-identical to the device's BvhNodeVK, and the leaf triangle ids are
    /// the same `unsigned` order the CPU traversal walks.  This is the whole
    /// point of the Vulkan path sharing the CPU's acceleration structure --
    /// the device visits the same primitives in the same order.
    size_t nbnodes  = scene.bvh ? (size_t)scene.bvh->num_nodes : 0;
    size_t nbvidx   = scene.bvh ? (size_t)scene.bvh->num_indices : 0;
    // OSL_VULKAN_LINEAR=1 keeps the old linear sweep, so the BVH can be A/B'd
    // against it with the exact same sampler and shading code.
    if (getenv("OSL_VULKAN_LINEAR")) {
        nbnodes = 0;
        nbvidx  = 0;
    }
    size_t bvh_off  = take(nbnodes * sizeof(BvhNodeVK));
    size_t bidx_off = take(nbvidx * sizeof(unsigned));
    if (getenv("OSL_VULKAN_PROBE_NEE")) {
        fprintf(stderr, "[vulkan] shader dispatch table: %zu groups\n",
                m_vk_dispatch_id.size());
        for (size_t i = 0; i < m_vk_dispatch_id.size(); ++i) {
            fprintf(stderr, "[vulkan]   scene shader %zu -> dispatch %d%s\n", i,
                    m_vk_dispatch_id[i],
                    i < m_shader_is_light.size() && m_shader_is_light[i]
                        ? " (light)"
                        : "");
        }
        for (size_t i = 0; i < m_lightprims.size(); ++i) {
            const int prim = m_lightprims[i];
            const int sid  = scene.shaderid(prim);
            fprintf(stderr,
                    "[vulkan]   lightprim %zu: prim %d scene shader %d dispatch "
                    "%d\n",
                    i, prim, sid,
                    sid >= 0 && sid < (int)m_vk_dispatch_id.size()
                        ? m_vk_dispatch_id[sid]
                        : -99);
        }
    }
    if (getenv("OSL_VULKAN_DEBUG_PIXEL")) {
        fprintf(stderr,
                "[vulkan] surfacearea: %zu meshes, tri_area[0]=%g tri_area[%zu]=%g\n",
                m_mesh_surfacearea.size(), tri_area.empty() ? -1.0f : tri_area[0],
                ntris ? ntris - 1 : (size_t)0,
                tri_area.empty() ? -1.0f : tri_area[tri_area.size() - 1]);
        fprintf(stderr, "[vulkan] cpu geometry: v0=(%g %g %g) t0=(%d %d %d)\n",
                scene.verts.empty() ? 0.0f : (double)scene.verts[0].x,
                scene.verts.empty() ? 0.0f : (double)scene.verts[0].y,
                scene.verts.empty() ? 0.0f : (double)scene.verts[0].z,
                scene.triangles.empty() ? -1 : scene.triangles[0].a,
                scene.triangles.empty() ? -1 : scene.triangles[0].b,
                scene.triangles.empty() ? -1 : scene.triangles[0].c);
        if (scene.verts.size() > 1) {
            const Vec3& a = scene.verts[0];
            const Vec3& b = scene.verts[1];
            fprintf(stderr, "[vulkan] cpu edge: e=(%g %g %g) b.x=%g\n",
                    (double)(b.x - a.x), (double)(b.y - a.y),
                    (double)(b.z - a.z), (double)b.x);
        }
    }
    size_t out_off  = take(npix * sizeof(float) * 4);
    /// Wavefront buffers, one component per array (SoA), one entry per pixel:
    /// the ray buffer carries a path's state across passes, the hit buffer the
    /// traversal result of the current wave.
    size_t wf_org_x = take(npix * sizeof(float));
    size_t wf_org_y = take(npix * sizeof(float));
    size_t wf_org_z = take(npix * sizeof(float));
    size_t wf_dir_x = take(npix * sizeof(float));
    size_t wf_dir_y = take(npix * sizeof(float));
    size_t wf_dir_z = take(npix * sizeof(float));
    size_t wf_radius = take(npix * sizeof(float));
    size_t wf_spread = take(npix * sizeof(float));
    size_t wf_rough  = take(npix * sizeof(float));
    size_t wf_thr_r  = take(npix * sizeof(float));
    size_t wf_thr_g  = take(npix * sizeof(float));
    size_t wf_thr_b  = take(npix * sizeof(float));
    size_t wf_bpdf   = take(npix * sizeof(float));
    size_t wf_seed   = take(npix * sizeof(int));
    size_t wf_sindex = take(npix * sizeof(int));
    size_t wf_depth  = take(npix * sizeof(int));
    size_t wf_prev   = take(npix * sizeof(int));
    size_t wf_active = take(npix * sizeof(int));
    size_t wf_hit_t  = take(npix * sizeof(float));
    size_t wf_hit_u  = take(npix * sizeof(float));
    size_t wf_hit_v  = take(npix * sizeof(float));
    size_t wf_hit_id = take(npix * sizeof(int));
    size_t wf_hit_ok = take(npix * sizeof(int));
    /// Bring-up counters (see `FrameParams::wf_dbg`), zero on upload.
    size_t wf_dbg = take(npix * sizeof(int) * kDbgIntsPerPixel);
    /// Traversal stack scratch, one block per pixel (see `wf_stack`).
    // One traversal stack per pixel and per intersection slot: the three slots
    // of a pixel run as independent work items, so each needs its own stack.
    size_t wf_stack = take(3 * npix * (size_t)kTraversalStackStride);
    /// Private scratch for the kernel stack objects (see `kKernelScratchStride`):
    /// the intersection pass runs three invocations per pixel, the others at
    /// most one, so three blocks per pixel covers every dispatch.
    size_t wf_scratch = take(3 * npix * (size_t)kKernelScratchStride);
    // NEE hand-off: the shading pass publishes the shadow rays it wants here
    // and the next intersection wave traces them (see `wf_nee_pending`).
    size_t wf_nee_pending = take(npix * sizeof(int));
    size_t wf_p_x      = take(npix * sizeof(float));
    size_t wf_p_y      = take(npix * sizeof(float));
    size_t wf_p_z      = take(npix * sizeof(float));
    size_t wf_bgdir_x  = take(npix * sizeof(float));
    size_t wf_bgdir_y  = take(npix * sizeof(float));
    size_t wf_bgdir_z  = take(npix * sizeof(float));
    size_t wf_bgc_r    = take(npix * sizeof(float));
    size_t wf_bgc_g    = take(npix * sizeof(float));
    size_t wf_bgc_b    = take(npix * sizeof(float));
    size_t wf_ldir_x   = take(npix * sizeof(float));
    size_t wf_ldir_y   = take(npix * sizeof(float));
    size_t wf_ldir_z   = take(npix * sizeof(float));
    size_t wf_lc_r     = take(npix * sizeof(float));
    size_t wf_lc_g     = take(npix * sizeof(float));
    size_t wf_lc_b     = take(npix * sizeof(float));
    size_t wf_l_tmax   = take(npix * sizeof(float));
    size_t wf_l_u      = take(npix * sizeof(float));
    size_t wf_l_v      = take(npix * sizeof(float));
    size_t wf_l_lid    = take(npix * sizeof(int));
    size_t wf_s_skip1  = take(npix * sizeof(int));
    size_t wf_vis_bg   = take(npix * sizeof(int));
    size_t wf_vis_l    = take(npix * sizeof(int));
    /// The medium stack, one block per pixel: the entries themselves (a
    /// `MediumParams` each -- sigma_t, sigma_s, medium_g, refraction_ior,
    /// priority), the priority-sorted index list, the LIFO index list, and the
    /// stack depth / pool high-water mark.  A wavefront path crosses one
    /// boundary per wave, so the stack has to survive from the wave that enters
    /// a medium to the one that leaves it; `osl_vk_wave_gen` clears it for each
    /// new sample, so nothing here needs pre-zeroing.
    size_t wf_med_pool
        = take(npix * (size_t)kMediumMaxEntries * (size_t)kMediumStride
               * sizeof(float));
    size_t wf_med_order
        = take(npix * (size_t)kMediumMaxEntries * sizeof(int));
    size_t wf_med_entry
        = take(npix * (size_t)kMediumMaxEntries * sizeof(int));
    size_t wf_med_depth = take(npix * sizeof(int));
    size_t wf_med_size  = take(npix * sizeof(int));
    /// The flattened closure components, one `kClosureSlots` block per pixel.
    /// Written and read inside a single shading invocation, so nothing here has
    /// to survive a wave; it lives in the frame buffer only because a runtime
    /// index into a local array of structs is a `CapabilityVariablePointers`
    /// access chain that Intel's pipeline compiler aborts on.
    size_t wf_ce_f = take(npix * (size_t)kClosureSlots
                          * (size_t)kClosureSlotFloats * sizeof(float));
    size_t wf_ce_i = take(npix * (size_t)kClosureSlots
                          * (size_t)kClosureSlotInts * sizeof(int));
    // One bucket of pixel indices per material.  Each bucket is padded to a
    // whole workgroup because a dispatch always covers whole workgroups; the
    // device's bucket_tail pass fills the padding with the sentinel the
    // shading kernel skips.
    const size_t bucket_stride = npix + kWorkgroupSize;
    const size_t nmat          = m_vk_shade.size();
    size_t wf_bucket_index = take(nmat * bucket_stride * sizeof(int));
    // The compaction state: one cursor per material (the device bumps them
    // with an atomic add, and bucket_tail resets them after use) plus the
    // `uint[3]` group-count triple each bucket's vkCmdDispatchIndirect reads.
    size_t wf_mat_count     = take(nmat * sizeof(int));
    size_t wf_dispatch_args = take(nmat * 3 * sizeof(unsigned));
    size_t arena_off = take(npix * (size_t)kShadeBlockStride);
    /// The interactive-parameter blocks (`iparam_offset` in vulkan_types.h):
    /// one per material, each holding that group's arena zero-padded to a
    /// 16-aligned stride.  OSL keeps `[[ int interactive=1 ]]` values in a
    /// per-group arena, and the module dispatcher now hands the group entry
    /// point a block *inside this buffer* instead of null.  A scene without an
    /// interactive parameter pays nothing: the stride stays 0 and the
    /// dispatcher keeps the old null argument.
    std::vector<int> iparam_size(nmat, 0);
    int iparam_widest = 0;
    for (size_t i = 0; i < m_shaders.size(); ++i) {
        const int d = (i < m_vk_dispatch_id.size()) ? m_vk_dispatch_id[i] : -1;
        if (d < 0 || (size_t)d >= nmat || !m_shaders[i].surf)
            continue;
        int sz = 0;
        if (shadingsys->getattribute(m_shaders[i].surf.get(),
                                     "interactive_params_size", TypeDesc::INT,
                                     &sz)
            && sz > 0) {
            iparam_size[d] = sz;
            iparam_widest  = std::max(iparam_widest, sz);
        }
    }
    const size_t iparam_stride
        = iparam_widest ? (((size_t)iparam_widest + 15) & ~(size_t)15) : 0;
    size_t iparam_off = iparam_stride ? take((size_t)nmat * iparam_stride) : 0;
    /// The background importance table (Background::prepare), uploaded so the
    /// device's *indirect* rays can evaluate the background the way the CPU
    /// does: table lookup plus the MIS weight against the bsdf pdf.  Evaluating
    /// the shader directly on those bounces is the right mean but the wrong
    /// weight, and it lights every path up by 1/mis.
    size_t bg_res = 0, bg_vals_off = 0, bg_rows_off = 0, bg_cols_off = 0;
    if (backgroundShaderID >= 0 && backgroundResolution > 0) {
        bg_res      = (size_t)background.table_res();
        bg_vals_off = take(bg_res * bg_res * sizeof(Vec3));
        bg_rows_off = take(bg_res * sizeof(float));
        bg_cols_off = take(bg_res * bg_res * sizeof(float));
    }

    std::function<void()> verify_geometry;  // filled in by the debug block below
    if (cursor > m_vk->capacity()) {
        errhandler().errorfmt(
            "[vulkan] frame does not fit: {} bytes needed, {} available",
            cursor, m_vk->capacity());
        return false;
    }

    if (getenv("OSL_VULKAN_NORMAL_CHECK")) {
        // Are the normal indices and the vertex indices the same index space?
        // For the matte sphere (triangles 16384..32767) each corner normal
        // should point along the radial direction of that corner's vertex; a
        // large residual means the two tables are indexed differently.
        double sum   = 0.0;
        double worst = 0.0;
        int    nbad  = 0, ntested = 0;
        int    max_na = -1, max_ta = -1;
        for (size_t t = 16384; t < scene.n_triangles.size() && t < 32768; ++t) {
            TriangleIndices nt = scene.n_triangles[t];
            TriangleIndices vt = scene.triangles[t];
            // All three corners matter: the device blends all three, so a
            // single valid corner is not enough.
            for (int corner = 0; corner < 3; ++corner) {
                int ni_i = (corner == 0) ? nt.a : (corner == 1) ? nt.b : nt.c;
                int vi_i = (corner == 0) ? vt.a : (corner == 1) ? vt.b : vt.c;
                if (ni_i < 0 || ni_i >= (int)scene.normals.size())
                    continue;
                if (vi_i < 0 || vi_i >= (int)scene.verts.size())
                    continue;
                Vec3 na  = scene.normals[ni_i];
                Vec3 va  = scene.verts[vi_i];
                Vec3 rad(va.x - 0.0f, va.y - 30.0f, va.z - 60.0f);
                rad.normalize();
                double d = (na.normalize() - rad).length();
                sum += d;
                ntested++;
                if (d > 0.05)
                    nbad++;
                if (d > worst)
                    worst = d;
                max_na = std::max(max_na, ni_i);
                max_ta = std::max(max_ta, vi_i);
            }
        }
        fprintf(stderr,
                "[vulkan] normal check (matte sphere): n=%d mean=%.4f max=%.4f "
                "bad(>0.05)=%d  max_ni=%d max_vi=%d  nnormals=%zu nverts=%zu\n",
                ntested, ntested ? sum / ntested : 0.0, worst, nbad, max_na,
                max_ta, scene.normals.size(), scene.verts.size());
    }

    if (getenv("OSL_VULKAN_DEBUG_PIXEL")) {
        // Is the triangle -> material mapping sane?  A sphere should own one
        // contiguous run of triangles and every triangle should carry the
        // material index of its own ShaderGroup.
        int hist[16] = { 0 };
        for (int sid : scene.shaderids)
            if (sid >= 0 && sid < 16)
                hist[sid]++;
        fprintf(stderr,
                "[vulkan] tri_shader histogram over %zu tris:",
                scene.shaderids.size());
        // Is the per-corner normal table real, or are these face-normal meshes?
        if (!scene.n_triangles.empty()) {
            for (size_t t : { (size_t)0, (size_t)16384, (size_t)32768 }) {
                if (t >= scene.n_triangles.size())
                    continue;
                fprintf(stderr,
                        "\n[vulkan] n_triangles[%zu]=(%d,%d,%d)", t,
                        scene.n_triangles[t].a, scene.n_triangles[t].b,
                        scene.n_triangles[t].c);
            }
            fprintf(stderr, "  normals=%zu verts=%zu", scene.normals.size(),
                    scene.verts.size());
        }
        for (int i = 0; i < 16; ++i)
            if (hist[i])
                fprintf(stderr, " mat%d=%d", i, hist[i]);
        fprintf(stderr, "  (lightprims=%zu)\n", m_lightprims.size());
        // triangle indices back and compare with the host copy -- a broken
        // upload shows up as "no hits at all" for whole spheres, not as an error.
        verify_geometry = [&]() {
        auto check_vert = [&](size_t idx) {
            if (idx >= scene.verts.size())
                return;
            float back[3] = { 0, 0, 0 };
            if (!m_vk->download(vert_off + idx * 12, back, 12, err))
                return;
            const float* host = reinterpret_cast<const float*>(&scene.verts[idx]);
            fprintf(stderr,
                    "[vulkan] vert %zu: host (%g,%g,%g) device (%g,%g,%g)%s\n",
                    idx, host[0], host[1], host[2], back[0], back[1], back[2],
                    (host[0] == back[0] && host[1] == back[1] && host[2] == back[2])
                        ? ""
                        : "   <-- MISMATCH");
        };
        auto check_tri = [&](size_t idx) {
            if (idx >= scene.triangles.size())
                return;
            int back[3] = { 0, 0, 0 };
            if (!m_vk->download(tri_off + idx * 12, back, 12, err))
                return;
            const int* host = reinterpret_cast<const int*>(&scene.triangles[idx]);
            fprintf(stderr, "[vulkan] tri %zu: host (%d,%d,%d) device (%d,%d,%d)%s\n",
                    idx, host[0], host[1], host[2], back[0], back[1], back[2],
                    (host[0] == back[0] && host[1] == back[1] && host[2] == back[2])
                        ? ""
                        : "   <-- MISMATCH");
        };
        // The material id per triangle is the one thing a wrong offset shows up
        // as silently: every hit still reports material 0.
        auto check_shader = [&](size_t idx) {
            if (idx >= scene.shaderids.size())
                return;
            int back = -12345;
            if (!m_vk->download(sh_off + idx * 4, &back, 4, err))
                return;
            fprintf(stderr, "[vulkan] shaderid %zu: host %d device %d%s\n", idx,
                    scene.shaderids[idx], back,
                    (scene.shaderids[idx] == back) ? "" : "   <-- MISMATCH");
        };
        check_vert(0);
        check_vert(scene.verts.size() / 3);
        check_vert(scene.verts.size() - 1);
        check_tri(0);
        check_tri(16384);
        check_tri(32768);
        check_tri(scene.triangles.size() - 1);
        check_shader(0);
        check_shader(16384);
        check_shader(32768);
        check_shader(scene.shaderids.size() - 1);
        };
    }

    // FrameParams goes first, at offset 0, because that is where the kernel
    // reads it from its raw buffer argument.
    FrameParams fp {};
    fp.width       = xres;
    fp.height      = yres;
    fp.aa           = aa;
    // Device-side path depth cap.  Each (sample, bounce) pair is one submit
    // plus a fence, so this cap -- not the scene's max_bounces -- sets the
    // render time of the energy-conserving furnace scenes.  64 is deep enough
    // for an albedo-bounded furnace (the tail past 64 bounces is below the
    // 8-bit output floor) while cutting the wave count 4x versus 256.
    fp.max_bounces  = std::min(max_bounces, 64);
    fp.sample_index = 0;
    fp.sample_count = 0;
    fp.sample_batch = 0;
    fp.eye[0]      = camera.eye.x;
    fp.eye[1]      = camera.eye.y;
    fp.eye[2]      = camera.eye.z;
    fp.dir[0]      = camera.dir.x;
    fp.dir[1]      = camera.dir.y;
    fp.dir[2]      = camera.dir.z;
    fp.up[0]       = camera.up.x;
    fp.up[1]       = camera.up.y;
    fp.up[2]       = camera.up.z;
    fp.fov         = camera.fov;
    // The finalized camera basis, so the device casts exactly the CPU's rays:
    // Camera::finalize() (raytracer.h:128-137) builds cx/cy from
    // OIIO::fast_tan, not from tan(), and the two differ in the last bits.
    fp.cx[0] = camera.cx.x;
    fp.cx[1] = camera.cx.y;
    fp.cx[2] = camera.cx.z;
    fp.cy[0] = camera.cy.x;
    fp.cy[1] = camera.cy.y;
    fp.cy[2] = camera.cy.z;
    fp.invw  = camera.invw;
    fp.invh  = camera.invh;
    fp.num_triangles = (int)ntris;
    fp.num_vertices  = (int)nverts;
    // A background shader runs on the device through the batch dispatch, and the
    // number the kernel needs is the dispatch *case* the group was given, not
    // the material index.  Outside batch mode there is no dispatch table at all
    // (the kernel does not run either), so -1 keeps the flat bg_color.
    fp.bg_shader_id = -1;
    if (backgroundShaderID >= 0
        && backgroundShaderID < (int)m_vk_dispatch_id.size()
        && !m_vk_shade.empty())
        fp.bg_shader_id = m_vk_dispatch_id[backgroundShaderID];
    fp.bg_color[0] = fp.bg_color[1] = fp.bg_color[2] = 0.0f;
    fp.tri_offset        = (long long)tri_off;
    fp.vert_offset       = (long long)vert_off;
    fp.uv_offset         = (long long)uv_off;
    fp.tri_uv_offset     = (long long)tuv_off;
    fp.normal_offset     = (long long)nrm_off;
    fp.tri_n_offset      = (long long)tn_off;
    fp.tri_shader_offset = (long long)sh_off;
    fp.out_offset        = (long long)out_off;
    fp.arena_offset      = (long long)arena_off;
    fp.arena_stride      = (long long)kShadeBlockStride;
    // Bring-up probe: perturb the two fields the shade kernel needs to reach
    // its ShadeBlock, to find out whether the device actually reads them.
    if (const char* e = getenv("OSL_VK_ARENA_SHIFT"))
        fp.arena_offset += atoll(e);
    if (const char* e = getenv("OSL_VK_ARENA_STRIDE"))
        fp.arena_stride = atoll(e);
    fp.iparam_offset     = (long long)iparam_off;
    fp.iparam_stride     = (int)iparam_stride;
    // `-albedo SCALE` is the same switch on both paths: the device kernel sums
    // the composite BSDF's cached albedos and stops the path
    // (vulkan_render.cpp, the `show_albedo_scale` branch in wave_shade_body).
    fp.show_albedo_scale = show_albedo_scale;
    fp.wf_org_x          = (long long)wf_org_x;
    fp.wf_org_y          = (long long)wf_org_y;
    fp.wf_org_z          = (long long)wf_org_z;
    fp.wf_dir_x          = (long long)wf_dir_x;
    fp.wf_dir_y          = (long long)wf_dir_y;
    fp.wf_dir_z          = (long long)wf_dir_z;
    fp.wf_radius         = (long long)wf_radius;
    fp.wf_spread         = (long long)wf_spread;
    fp.wf_rough          = (long long)wf_rough;
    fp.wf_thr_r          = (long long)wf_thr_r;
    fp.wf_thr_g          = (long long)wf_thr_g;
    fp.wf_thr_b          = (long long)wf_thr_b;
    fp.wf_seed           = (long long)wf_seed;
    fp.wf_sindex         = (long long)wf_sindex;
    fp.wf_depth          = (long long)wf_depth;
    fp.wf_prev           = (long long)wf_prev;
    fp.wf_active         = (long long)wf_active;
    fp.wf_bpdf           = (long long)wf_bpdf;
    fp.wf_hit_t          = (long long)wf_hit_t;
    fp.wf_hit_u          = (long long)wf_hit_u;
    fp.wf_hit_v          = (long long)wf_hit_v;
    fp.wf_hit_id         = (long long)wf_hit_id;
    fp.wf_hit_ok         = (long long)wf_hit_ok;
    fp.wf_stack          = (long long)wf_stack;
    fp.wf_scratch        = (long long)wf_scratch;
    // The counter buffer is allocated and pointed at unconditionally: the
    // intersection and shading kernels write it without a null check (a diamond
    // in that position does not survive this backend), so the offset has to be
    // valid even when nothing reads the numbers back.
    fp.wf_dbg            = (long long)wf_dbg;
    fp.wf_nee_pending    = (long long)wf_nee_pending;
    fp.wf_p_x            = (long long)wf_p_x;
    fp.wf_p_y            = (long long)wf_p_y;
    fp.wf_p_z            = (long long)wf_p_z;
    fp.wf_bgdir_x        = (long long)wf_bgdir_x;
    fp.wf_bgdir_y        = (long long)wf_bgdir_y;
    fp.wf_bgdir_z        = (long long)wf_bgdir_z;
    fp.wf_bgc_r          = (long long)wf_bgc_r;
    fp.wf_bgc_g          = (long long)wf_bgc_g;
    fp.wf_bgc_b          = (long long)wf_bgc_b;
    fp.wf_ldir_x         = (long long)wf_ldir_x;
    fp.wf_ldir_y         = (long long)wf_ldir_y;
    fp.wf_ldir_z         = (long long)wf_ldir_z;
    fp.wf_lc_r           = (long long)wf_lc_r;
    fp.wf_lc_g           = (long long)wf_lc_g;
    fp.wf_lc_b           = (long long)wf_lc_b;
    fp.wf_l_tmax         = (long long)wf_l_tmax;
    fp.wf_l_u            = (long long)wf_l_u;
    fp.wf_l_v            = (long long)wf_l_v;
    fp.wf_l_lid          = (long long)wf_l_lid;
    fp.wf_s_skip1        = (long long)wf_s_skip1;
    fp.wf_vis_bg         = (long long)wf_vis_bg;
    fp.wf_vis_l          = (long long)wf_vis_l;
    fp.wf_med_pool       = (long long)wf_med_pool;
    fp.wf_med_order      = (long long)wf_med_order;
    fp.wf_med_entry      = (long long)wf_med_entry;
    fp.wf_med_depth      = (long long)wf_med_depth;
    fp.wf_med_size       = (long long)wf_med_size;
    fp.wf_ce_f           = (long long)wf_ce_f;
    fp.wf_ce_i           = (long long)wf_ce_i;
    fp.wf_bucket_index   = (long long)wf_bucket_index;
    fp.wf_mat_count      = (long long)wf_mat_count;
    fp.wf_dispatch_args  = (long long)wf_dispatch_args;
    fp.num_materials     = (int)nmat;
    fp.fallback_mat      = m_vk_light_group >= 0 ? m_vk_light_group : 0;
    // The GGX multiple-scattering energy table the MaterialX conductor's
    // Turquin lobe needs.  Same bytes the CPU reads: BSDL bakes
    // MiniMicrofacetGGX::get_energy() out of genluts.cpp, and the device
    // kernel used to carry its own copy as a module-scope constant array --
    // which Intel's driver refused to compile (see FrameParams::mx_energy).
    std::memcpy(fp.mx_energy,
                bsdl::spi::MiniMicrofacetGGX::get_energy().data,
                sizeof(fp.mx_energy));
    // `DielectricLobe::E_ms` -- the dielectric energy table `albedo_impl()` and
    // `filter_o()` are built on (bsdf_dielectric_impl.h:262-266).  Same source
    // the CPU reads, and the same reason it lives in the frame parameters.
    std::memcpy(fp.mx_dielec_energy,
                bsdl::mtx::DielectricReflFront::get_energy().data,
                sizeof(fp.mx_dielec_energy));
    // The two tables the *transmissive* dielectric lobe renormalises with: its
    // energy is tabulated over the reflection and refraction halves together,
    // separately per side of the surface (bsdf_dielectric_impl.h:266-276).
    std::memcpy(fp.mx_dielec_bothfront,
                bsdl::mtx::DielectricBothFront::get_energy().data,
                sizeof(fp.mx_dielec_bothfront));
    std::memcpy(fp.mx_dielec_bothback,
                bsdl::mtx::DielectricBothBack::get_energy().data,
                sizeof(fp.mx_dielec_bothback));
    // `ThinLayerLobe`'s `Eo` curve (bsdf_thinlayer_impl.h:355-360): the energy
    // the slab's micro-facet series cannot return, which the lobe hands to its
    // cosine term.  Same baked table the CPU interpolates, same reason for
    // riding in the frame parameters.
    std::memcpy(fp.tl_energy, bsdl::spi::Thinlayer::get_energy().data,
                sizeof(fp.tl_energy));
    // The Zeltner sheen's LTC coefficients (bsdf_sheen_impl.h:320-341 reads
    // them for `mode 1`, and its `LTC_ALBEDO` takes the R channel as the lobe's
    // directional albedo).  The table is a plain `[32][32]` of (A, B, R) floats,
    // so it copies straight across; the kernel interpolates it exactly the
    // way `fetch_coeffs` does.
    std::memcpy(fp.sheen_ltc,
                (const float*)bsdl::mtx::ZeltnerBurleySheen::param_ptr(),
                sizeof(fp.sheen_ltc));
    fp.lightprim_offset  = (long long)lp_off;
    fp.num_lightprims    = (int)lp_count;
    fp.area_offset       = (long long)area_off;
    fp.bvh_offset        = (long long)bvh_off;
    fp.bvh_index_offset  = (long long)bidx_off;
    if (const char* e = getenv("OSL_VK_BIDX_SHIFT"))
        fp.bvh_index_offset += atoll(e);
    fp.num_bvh_nodes     = (int)nbnodes;
    // DEBUG: publishing zero nodes makes the device walk take its linear-sweep
    // branch, which exercises the vertex fetch and the triangle test without
    // the node traversal.  It tells the two apart when every ray misses.
    if (getenv("OSL_VK_FORCE_LINEAR"))
        fp.num_bvh_nodes = 0;
    fp.num_bvh_indices   = (int)nbvidx;
    // Texture filter variant: 0 trilinear over the mip chain, 1 mip 0 bilinear,
    // 2 nearest mip level, 3 mip 0 without a chain index.
    fp.tex_mode = 0;
    if (const char* tm = getenv("OSL_VULKAN_TEX_MODE"))
        fp.tex_mode = atoi(tm);
    // Calibration of the device mip selector against OIIO (see vulkan_types.h):
    // footprint_scale folds OIIO's filter-width factor, lod_bias its blur terms.
    // Re-measured on render-uv once the texture table stopped being overwritten
    // by the FrameParams upload: the old 2.0 / -1.0 asked for three quarters of
    // a level too much blur (mean 1.64e-4, 7 px over the 0.013 threshold), while
    // 1.5 / -1.0 lands at 1.47e-4 with a single pixel over it.  The other texture
    // scenes do not move at all between the two settings.
    fp.tex_foot_scale = 1.5f;
    fp.tex_lod_bias   = -1.0f;
    // Where the device should look for the texture table.  The kernel reads this
    // instead of a compile-time constant: the region sits after FrameParams, so
    // the MaterialX energy tables that live in here cannot push the struct onto
    // top of it (see kTexTableOffset in vulkan_types.h).
    fp.tex_table_offset = (long long)kTexTableOffset;
    if (const char* fs = getenv("OSL_VULKAN_TEX_FOOT_SCALE"))
        fp.tex_foot_scale = (float)atof(fs);
    if (const char* lb = getenv("OSL_VULKAN_TEX_LOD_BIAS"))
        fp.tex_lod_bias = (float)atof(lb);
    // Russian roulette depth, same attribute the CPU tracer uses
    // (simpleraytracer.cpp:1092 passes absorb = b >= rr_depth).
    fp.rr_depth = rr_depth;
    // Background importance table (allocated above, once the layout was known).
    fp.bg_res           = (int)bg_res;
    fp.bg_invjacobian   = bg_res ? background.table_invjacobian() : 0.0f;
    fp.bg_values_offset = (long long)bg_vals_off;
    fp.bg_rows_offset   = (long long)bg_rows_off;
    fp.bg_cols_offset   = (long long)bg_cols_off;
    // The probe modes belonged to the megakernel (they counted per-sample
    // statistics inside one thread).  The wavefront passes do not implement
    // them, so the field stays 0 and the reporting block below is skipped.
    fp.pad_light = 0;
    // Traversal-stack placement, see `PrivStack` in vulkan_render.cpp: the
    // private array is the same traversal with the stack in the invocation's own
    // storage instead of a per-pixel block of the buffer.
    fp.pad0 = getenv("OSL_VK_PRIV_STACK") ? 1 : 0;
    if (!m_vk->upload(kFrameParamsOffset, &fp, sizeof(fp), err)) {
        errhandler().errorfmt("[vulkan] FrameParams upload failed: {}", err);
        return false;
    }

    auto put = [&](size_t off, const void* src, size_t bytes) {
        if (bytes && !m_vk->upload(off, src, bytes, err)) {
            errhandler().errorfmt("[vulkan] scene upload failed: {}", err);
            return false;
        }
        return true;
    };
    if (!put(tri_off, scene.triangles.data(), ntris * sizeof(TriangleIndices))
        || !put(vert_off, scene.verts.data(), nverts * sizeof(Vec3))
        || !put(uv_off, scene.uvs.data(), nuv * sizeof(Vec2))
        || !put(tuv_off, scene.uv_triangles.data(),
                scene.uv_triangles.size() * sizeof(TriangleIndices))
        || !put(nrm_off, scene.normals.data(), nnorm * sizeof(Vec3))
        || !put(tn_off, scene.n_triangles.data(),
                scene.n_triangles.size() * sizeof(TriangleIndices))
        || !put(sh_off, scene.shaderids.data(),
                scene.shaderids.size() * sizeof(int))
        || !put(area_off, tri_area.data(), tri_area.size() * sizeof(float)))
        return false;

    if (iparam_off && iparam_stride) {
        // Fill each material's block from that group's *host* arena
        // (`interactive_params`).  The device copies RendererServices hands out
        // belong to the OptiX flavor; here the block already lives in the frame
        // buffer, which is the only memory the kernel can reach by a GEP off
        // its argument.
        std::vector<unsigned char> blob((size_t)nmat * iparam_stride, 0);
        int ncopied = 0;
        for (size_t i = 0; i < m_shaders.size(); ++i) {
            const int d
                = (i < m_vk_dispatch_id.size()) ? m_vk_dispatch_id[i] : -1;
            if (d < 0 || (size_t)d >= nmat || !m_shaders[i].surf
                || iparam_size[d] <= 0)
                continue;
            void* host = nullptr;
            if (!shadingsys->getattribute(m_shaders[i].surf.get(),
                                          "interactive_params", TypeDesc::PTR,
                                          &host)
                || !host)
                continue;
            memcpy(blob.data() + (size_t)d * iparam_stride, host,
                   (size_t)iparam_size[d]);
            ++ncopied;
        }
        if (!put(iparam_off, blob.data(), blob.size()))
            return false;
        if (getenv("OSL_VULKAN_PROBE_NEE"))
            fprintf(stderr,
                    "[vulkan] interactive params: %d material(s), %zu B block "
                    "(offset %zu, stride %zu)\n",
                    ncopied, blob.size(), iparam_off, iparam_stride);
    }

    if (bg_res) {
        // Table statistics, for chasing a firefly: `values` is radiance/pdf, so
        // its maximum tells whether a single background sample can legitimately
        // be as bright as a stray pixel.  Off unless OSL_VULKAN_PROBE_NEE is
        // set.
        if (getenv("OSL_VULKAN_PROBE_NEE")) {
            const Vec3* v = background.table_values();
            Vec3 vmax(0, 0, 0), vsum(0, 0, 0);
            int argmax = -1, argy = -1, argx = -1;
            for (int y = 0; y < (int)bg_res; ++y)
                for (int x = 0; x < (int)bg_res; ++x) {
                    const Vec3& e = v[y * bg_res + x];
                    vsum += e;
                    float m = std::max(std::max(e.x, e.y), e.z);
                    float mm = std::max(std::max(vmax.x, vmax.y), vmax.z);
                    if (m > mm) {
                        vmax   = e;
                        argmax = y * bg_res + x;
                        argx   = x;
                        argy   = y;
                    }
                }
            const double n = (double)bg_res * (double)bg_res;
            fprintf(stderr,
                    "[vulkan] bg table %dx%d: max (%g,%g,%g) at (%d,%d), mean "
                    "(%g,%g,%g)\n",
                    (int)bg_res, (int)bg_res, vmax.x, vmax.y, vmax.z, argx,
                    argy, vsum.x / n, vsum.y / n, vsum.z / n);
            (void)argmax;
        }
        if (!put(bg_vals_off, background.table_values(),
                 bg_res * bg_res * sizeof(Vec3))
            || !put(bg_rows_off, background.table_rows(),
                    bg_res * sizeof(float))
            || !put(bg_cols_off, background.table_cols(),
                    bg_res * bg_res * sizeof(float)))
            return false;
        fprintf(stderr,
                "[vulkan] background importance table uploaded: %zux%zu "
                "(%zu KB values, %zu KB cols)\n",
                bg_res, bg_res,
                bg_res * bg_res * sizeof(Vec3) / 1024,
                bg_res * bg_res * sizeof(float) / 1024);
    }

    // The acceleration structure.  Layout is shared with the CPU (BVHNode ==
    // BvhNodeVK: six bounds floats then child/nprims), so this is a raw copy.
    if (nbnodes) {
        if (!put(bvh_off, scene.bvh->nodes.get(),
                 nbnodes * sizeof(BvhNodeVK))
            || !put(bidx_off, scene.bvh->indices.get(),
                    nbvidx * sizeof(unsigned)))
            return false;
        fprintf(stderr,
                "[vulkan] bvh uploaded: %zu nodes (%zu B), %zu triangle ids "
                "(%zu B)\n",
                nbnodes, nbnodes * sizeof(BvhNodeVK), nbvidx,
                nbvidx * sizeof(unsigned));
    } else {
        fprintf(stderr, "[vulkan] no BVH: falling back to the linear sweep\n");
    }

    // Light primitives, as plain triangle ids (m_lightprims is a vector of
    // unsigned, and the device reads them as int).
    {
        std::vector<int> lp(lp_count);
        for (size_t i = 0; i < lp_count; ++i)
            lp[i] = (int)m_lightprims[i];
        if (!put(lp_off, lp.data(), lp.size() * sizeof(int)))
            return false;
    }

    // The arena is scratch: every (pixel, sample) resets its own ShadeBlock, so
    // the contents do not matter, but the memory has to exist.
    {
        std::vector<char> zeros(npix * (size_t)kShadeBlockStride, 0);
        if (!zeros.empty() && !put(arena_off, zeros.data(), zeros.size()))
            return false;
    }

    fprintf(stderr,
            "[vulkan] frame: %zu tris, %zu verts, %zu lightprims, %zu px, %u groups\n",
            ntris, nverts, lp_count, npix, (unsigned)((npix + kWorkgroupSize - 1) / kWorkgroupSize));
    fprintf(stderr, "[vulkan] layout: %zu of %zu bytes used (scratch %zu)\n",
            cursor, (size_t)m_vk->capacity(), (size_t)wf_scratch);
    if (getenv("OSL_VK_DEBUG_FRAME")) {
        fprintf(stderr,
                "[vulkan] debug: bg_shader_id=%d bg_res=%d invjac=%g bg_color=%g,%g,%g"
                " dispatch_ids=%zu shades=%zu\n",
                fp.bg_shader_id, (int)bg_res, (double)fp.bg_invjacobian,
                (double)fp.bg_color[0], (double)fp.bg_color[1],
                (double)fp.bg_color[2], m_vk_dispatch_id.size(),
                m_vk_shade.size());
        int printed = 0;
        for (size_t i = 0; i < scene.shaderids.size() && printed < 8; ++i) {
            fprintf(stderr, "[vulkan] debug: tri_shader[%zu]=%d\n", i,
                    scene.shaderids[i]);
            ++printed;
        }
    }
    unsigned groups = (unsigned)((npix + kWorkgroupSize - 1) / kWorkgroupSize);
    // The intersection pass runs three slots per pixel -- the path ray and the
    // two NEE shadow rays the previous shading wave published -- so it needs
    // three times as many invocations.  One kernel keeps a single copy of the
    // BVH walk in the module.
    unsigned groups_ray = (unsigned)((3 * npix + kWorkgroupSize - 1)
                                     / kWorkgroupSize);
    // A wave that published no NEE shadow ray at all only needs the slot-0
    // path rays; the shading pass reads the visibility flags only when the
    // pending bit behind them is set, so launching slots 1 and 2 would be pure
    // overhead.
    unsigned groups_path = groups;
    std::vector<float> image(npix * 4);
    // Wavefront loop: per antialiasing sample, generate the primary rays and
    // then alternate intersect / shade once per bounce.  Every pass is a full
    // npix-wide dispatch; the shading pass accumulates that bounce's radiance
    // into the sample's image and writes the next bounce's ray, which the next
    // intersect pass picks up.
    const int frame_samples = std::max(1, fp.aa * fp.aa);
    fp.sample_count         = frame_samples;
    fp.sample_batch         = 1;
    std::fill(image.begin(), image.end(), 0.0f);
    std::vector<float> one(npix * 4);
    const int bounces = std::max(0, fp.max_bounces);
    int waves_skipped = 0;
    const unsigned long submits0 = m_vk->submissions();
    if (frame_samples > 1)
        fprintf(stderr,
                "[vulkan] wavefront: %d samples x %d intersect/shade pairs, "
                "%u + %u workgroups per pass\n",
                frame_samples, bounces + 1, groups, groups_ray);
    for (int s = 0; s < frame_samples; ++s) {
        fp.sample_index = s;
        if (!m_vk->upload(kFrameParamsOffset, &fp, sizeof(fp), err)) {
            errhandler().errorfmt("[vulkan] FrameParams upload failed: {}",
                                  err);
            return false;
        }
        // The compaction cursors are reset by bucket_tail once it has used
        // them, so only the first wave of a sample has to have them armed from
        // the host.  It is `nmat` ints, cheap enough to do unconditionally.
        {
            std::vector<int> zero_counts(nmat, 0);
            if (!m_vk->upload(wf_mat_count, zero_counts.data(),
                              nmat * sizeof(int), err)) {
                errhandler().errorfmt(
                    "[vulkan] sample {}: material counter upload failed: {}", s,
                    err);
                return false;
            }
        }
        // The indirect-dispatch triples are armed by `osl_vk_wave_bucket_tail`
        // for the *next* wave, so nothing arms them for the first one.  A fresh
        // storage buffer holds whatever the driver's allocator last put there,
        // and a group count that is not what the bucket can hold asks for a wave
        // that runs for minutes.  Zero them with the cursors.
        {
            std::vector<unsigned> zero_args(nmat * 3, 0u);
            if (!m_vk->upload(wf_dispatch_args, zero_args.data(),
                              zero_args.size() * sizeof(unsigned), err)) {
                errhandler().errorfmt(
                    "[vulkan] sample {}: dispatch argument upload failed: {}", s,
                    err);
                return false;
            }
        }
        // Same batch as dispatch() would build, but with a timestamp after the
        // kernel: ray generation is one dispatch per sample and would otherwise
        // be invisible in the per-pass breakdown.
        if (!m_vk->begin_batch(err)
            || !m_vk->record_dispatch(m_vk_gen, groups, err)
            || !m_vk->record_timestamp("gen", err)
            || !m_vk->end_batch(err)) {
            errhandler().errorfmt(
                "[vulkan] sample {}: ray generation failed: {}", s, err);
            return false;
        }
        std::vector<int> live(npix);
        std::vector<int> pending(npix);
        // A wave is worth dispatching only while some path can still continue
        // or some NEE shadow ray is outstanding.  The generation pass cleared
        // every pending bit, so the first wave's intersection pass needs the
        // path slot only.
        bool nee_pending = false;
        // Bring-up aid: submit and wait after every kernel so a driver fault
        // names the kernel that caused it instead of the whole wave.
        const bool split_waves = getenv("OSL_VK_SPLIT_WAVES") != nullptr;
        int wave_s = s, wave_b = 0;
        // Snapshot of the static geometry prefix, taken before the first
        // dispatch: anything that moves afterwards is a device wild write.
        std::vector<unsigned char> static_ref;
        auto static_diff = [&](const char* what) {
            size_t plen = (size_t)out_off;
            if (const char* e = getenv("OSL_VK_PROBE_LEN"))
                plen = (size_t)atoll(e);
            std::vector<unsigned char> cur(plen);
            std::string e2;
            if (!m_vk->download(0, cur.data(), cur.size(), e2))
                return;
            if (static_ref.empty()) {
                static_ref = cur;
                fprintf(stderr, "[vulkan] static ref taken (%s)\n", what);
                return;
            }
            size_t n = 0, first = (size_t)-1, last = 0;
            for (size_t i = 0; i < cur.size(); ++i)
                if (cur[i] != static_ref[i]) {
                    ++n;
                    if (first == (size_t)-1)
                        first = i;
                    last = i;
                }
            if (n)
                fprintf(stderr,
                        "[vulkan] static clobbered after %s (s%d b%d): %zu B in "
                        "[%zu..%zu]\n",
                        what, wave_s, wave_b, n, first, last);
            static bool shown_offsets = false;
            if (!shown_offsets) {
                shown_offsets = true;
                fprintf(stderr,
                        "[vulkan] fp: kFrameParamsOffset=%d bvh_index_offset=%zu "
                        "wf_org_x=%zu wf_thr_r=%zu wf_bpdf=%zu wf_dbg=%zu "
                        "wf_bucket_index=%zu wf_vis_l=%zu wf_nee_pending=%zu "
                        "struct=%zu buf{out=%zu arena=%zu stride=%zu bidx=%zu "
                        "wf_dbg=%zu}\n",
                        (int)kFrameParamsOffset,
                        (size_t)offsetof(FrameParams, bvh_index_offset),
                        (size_t)offsetof(FrameParams, wf_org_x),
                        (size_t)offsetof(FrameParams, wf_thr_r),
                        (size_t)offsetof(FrameParams, wf_bpdf),
                        (size_t)offsetof(FrameParams, wf_dbg),
                        (size_t)offsetof(FrameParams, wf_bucket_index),
                        (size_t)offsetof(FrameParams, wf_vis_l),
                        (size_t)offsetof(FrameParams, wf_nee_pending),
                        sizeof(FrameParams),
                        (size_t)out_off, (size_t)fp.arena_offset,
                        (size_t)fp.arena_stride, (size_t)bidx_off,
                        (size_t)wf_dbg);
            }
            if (n && getenv("OSL_VULKAN_PROBE_BVH_SHOW")) {
                int shown = 0;
                for (size_t i = 0; i + 4 <= cur.size() && shown < 40; i += 4) {
                    unsigned oi, ni;
                    memcpy(&oi, static_ref.data() + i, 4);
                    memcpy(&ni, cur.data() + i, 4);
                    if (oi == ni)
                        continue;
                    float nf;
                    memcpy(&nf, &ni, 4);
                    fprintf(stderr, "[vulkan]   +%zu: -> %g (%08x)\n", i, nf,
                            ni);
                    ++shown;
                }
            }
            static_ref = cur;
        };
        auto flush = [&](const char* what) {
            std::string fer;
            if (!m_vk->end_batch(fer)) {
                errhandler().errorfmt(
                    "[vulkan] sample {} bounce {}: kernel {} failed: {}", wave_s,
                    wave_b, what, fer);
                return false;
            }
            // Determinism bisect: hash the whole part of the storage buffer the
            // frame actually uses, once per kernel, after the fence.  Two runs
            // that disagree on the image must disagree on one of these lines,
            // and the first line that differs names the kernel that produced
            // the divergence instead of leaving it to be guessed from pixels.
            // OSL_VK_DUMP_WAVE=s,b,what additionally writes that kernel's whole
            // buffer to wave_dump.bin for a byte-level diff.
            if (const char* dg = getenv("OSL_VK_WAVE_DIGEST")) {
                static FILE* df       = nullptr;
                static bool  df_ready = false;
                if (!df_ready) {
                    df       = fopen(dg, "w");
                    df_ready = true;
                }
                if (df) {
                    std::vector<unsigned char> blob(cursor);
                    if (!blob.empty()
                        && m_vk->download(0, blob.data(), blob.size(), fer)) {
                        // The buckets are a permutation of the live pixels: the
                        // compact pass lands them in the order the atomic cursor
                        // hands out slots, which is not reproducible and is
                        // supposed to be irrelevant.  Hashing them would flag
                        // every wave, so they are left out and what remains is
                        // state that must not vary.
                        struct Skip {
                            size_t off, len;
                        };
                        const size_t bstride = npix + kWorkgroupSize;
                        const Skip   skips[] = {
                            { (size_t)fp.wf_bucket_index,
                              (size_t)fp.num_materials * bstride * 4 },
                            { (size_t)fp.wf_mat_count,
                              (size_t)fp.num_materials * 4 },
                            { (size_t)fp.wf_dispatch_args,
                              (size_t)fp.num_materials * 12 },
                            // The kernel scratch is keyed by dispatch id, so
                            // its contents are a permutation of per-pixel
                            // state: harmless as long as nothing reads it back
                            // (see OSL_VK_ZERO_SCRATCH), but it makes this hash
                            // flag every wave.
                            { (size_t)fp.wf_scratch,
                              3 * npix * (size_t)kKernelScratchStride },
                        };
                        unsigned long long h = 1469598103934665603ull;
                        for (size_t i = 0; i < blob.size(); ++i) {
                            bool skip = false;
                            for (const Skip& s : skips)
                                if (i >= s.off && i < s.off + s.len)
                                    skip = true;
                            if (skip)
                                continue;
                            h ^= (unsigned long long)blob[i];
                            h *= 1099511628211ull;
                        }
                        fprintf(df, "s%02d b%02d %-10s %016llx\n", wave_s, wave_b,
                                what, h);
                        fflush(df);
                        if (const char* want = getenv("OSL_VK_DUMP_WAVE")) {
                            char key[64];
                            snprintf(key, sizeof(key), "%d,%d,%s", wave_s,
                                     wave_b, what);
                            if (!strcmp(want, key)) {
                                FILE* bf = fopen("wave_dump.bin", "wb");
                                if (bf) {
                                    fwrite(blob.data(), 1, blob.size(), bf);
                                    fclose(bf);
                                }
                            }
                        }
                    }
                }
            }
            if (getenv("OSL_VULKAN_PROBE_BVH"))
                static_diff(what);
            // Falsification test for the scratch hypothesis: the block is keyed
            // by dispatch id, so within one wave material A's lanes leave state
            // in the blocks material B's lanes will use.  Zeroing between two
            // kernels removes exactly that hand-off.
            if (getenv("OSL_VK_ZERO_SCRATCH_KERNEL")) {
                std::vector<unsigned char> z(3 * npix
                                                 * (size_t)kKernelScratchStride,
                                             0);
                if (!put(fp.wf_scratch, z.data(), z.size())) {
                    errhandler().errorfmt("[vulkan] scratch reset failed");
                    return false;
                }
            }
            if (!m_vk->begin_batch(fer)) {
                errhandler().errorfmt(
                    "[vulkan] sample {} bounce {}: kernel {}: batch restart "
                    "failed: {}",
                    wave_s, wave_b, what, fer);
                return false;
            }
            return true;
        };
        for (int b = 0; b <= bounces; ++b) {
            wave_b = b;
            if (getenv("OSL_VK_ZERO_SCRATCH")) {
                // If a miss at bounce 1 turns into a hit once the per-pixel
                // kernel scratch is zeroed, the traversal is reading stale
                // device memory left behind by the previous wave.
                std::vector<unsigned char> z(3 * npix
                                                 * (size_t)kKernelScratchStride,
                                             0);
                std::vector<unsigned char> zs(
                    3 * npix * (size_t)kTraversalStackStride, 0);
                if (!put(fp.wf_scratch, z.data(), z.size())
                    || !put(fp.wf_stack, zs.data(), zs.size()))
                    return false;
                fprintf(stderr, "[vulkan] zeroed scratch at b%d\n", b);
            }
            if (getenv("OSL_VULKAN_PROBE_PATH") && s == 0 && b <= 2) {
                // Host-only probe: the state the intersection pass is about to
                // read, one wave before the end-of-wave probe below sees it.
                std::vector<int> pre_a(npix);
                std::vector<float> pre_oz(npix), pre_dz(npix);
                int pre_live = 0;
                m_vk->download(fp.wf_active, pre_a.data(), npix * sizeof(int),
                               err);
                m_vk->download(fp.wf_org_z, pre_oz.data(), npix * 4, err);
                m_vk->download(fp.wf_dir_z, pre_dz.data(), npix * 4, err);
                for (size_t i = 0; i < npix; ++i)
                    pre_live += pre_a[i] ? 1 : 0;
                int show = (int)std::min<size_t>(npix, 3);
                for (int i = 0; i < show; ++i)
                    fprintf(stderr,
                            "[vulkan] pre-intersect b%d px%d active=%d o.z=%g "
                            "d.z=%g\n",
                            b, i, pre_a[i], pre_oz[i], pre_dz[i]);
                fprintf(stderr, "[vulkan] pre-intersect b%d live=%d of %zu\n", b,
                        pre_live, npix);
            }
            if (getenv("OSL_VULKAN_PROBE_BVH") && s == 0)
                static_diff("loop start");
            if (getenv("OSL_VULKAN_PROBE_CPU") && s == 0 && b <= 2) {
                // Ask the CPU BVH the same questions the kernel is about to
                // ask, so a device miss can be told apart from a ray that
                // genuinely leaves the box.
                std::vector<float> co(3 * npix), cd(3 * npix);
                std::vector<int> cp(npix);
                m_vk->download(fp.wf_org_x, co.data(), npix * 4, err);
                m_vk->download(fp.wf_org_y, co.data() + npix, npix * 4, err);
                m_vk->download(fp.wf_org_z, co.data() + 2 * npix, npix * 4,
                               err);
                m_vk->download(fp.wf_dir_x, cd.data(), npix * 4, err);
                m_vk->download(fp.wf_dir_y, cd.data() + npix, npix * 4, err);
                m_vk->download(fp.wf_dir_z, cd.data() + 2 * npix, npix * 4,
                               err);
                m_vk->download(fp.wf_prev, cp.data(), npix * 4, err);
                int show = (int)std::min<size_t>(npix, 3);
                for (int i = 0; i < show; ++i) {
                    Ray cr(Vec3(co[i], co[npix + i], co[2 * npix + i]),
                           Vec3(cd[i], cd[npix + i], cd[2 * npix + i]), 0.0f,
                           0.0f, 0.0f, Ray::CAMERA);
                    Intersection hit = scene.intersect(cr, 1e30f,
                                                       (unsigned)cp[i]);
                    fprintf(stderr,
                            "[vulkan] cpu-hit b%d px%d prev=%d hit=(ok%d "
                            "id%u t%g)\n",
                            b, i, cp[i], hit.t < 1e30f ? 1 : 0, hit.id, hit.t);
                }
            }
            const unsigned nray = nee_pending ? groups_ray : groups_path;
            const int nm        = (int)nmat;
            const size_t argstep = 3 * sizeof(unsigned);
            // One command buffer for the whole wave: intersect, compact, close
            // the buckets, then one indirect dispatch per material.  The chain
            // is exactly what the host used to do between two submits -- read
            // the hit ids back, bin them per material, size each bucket, upload
            // it -- and it now happens on the device, so a wave costs a single
            // fence round trip instead of one plus one per bucket.
            if (!m_vk->begin_batch(err)) {
                errhandler().errorfmt(
                    "[vulkan] sample {} bounce {}: batch begin failed: {}", s,
                    b, err);
                return false;
            }
            // Intersection writes the hit ids; compaction reads them.
            if (!m_vk->record_dispatch(m_vk_intersect, nray, err)
                || !m_vk->record_barrier(err)) {
                errhandler().errorfmt(
                    "[vulkan] sample {} bounce {}: intersect failed: {}", s, b,
                    err);
                return false;
            }
            if (split_waves && !flush("intersect"))
                return false;
            // Timestamps (OSL_VK_TIMING) close the region a pass opened, so the
            // name sits on the pass that just finished.  With
            // OSL_VK_TIMING_BOUNCE the name carries the bounce, which is what
            // separates "cost per invocation" from "cost per live path": the
            // first bounce is fully coherent and the last one is not.
            char isect_tag[32] = "intersect";
            if (m_vk->timestamps_enabled()
                && getenv("OSL_VK_TIMING_BOUNCE"))
                snprintf(isect_tag, sizeof(isect_tag), "isect_b%d", b);
            if (!m_vk->record_timestamp(isect_tag, err)) {
                errhandler().errorfmt(
                    "[vulkan] sample {} bounce {}: timestamp failed: {}", s, b,
                    err);
                return false;
            }
            // Material compaction, one invocation per pixel
            // (osl_vk_wave_compact): the atomic cursor per material is what the
            // host's bin loop used to increment.
            if (!m_vk->record_dispatch(m_vk_compact, groups_path, err)
                || !m_vk->record_barrier(err)) {
                errhandler().errorfmt(
                    "[vulkan] sample {} bounce {}: compaction failed: {}", s, b,
                    err);
                return false;
            }
            if (split_waves && !flush("compact"))
                return false;
            if (!m_vk->record_timestamp("compact", err)) {
                errhandler().errorfmt(
                    "[vulkan] sample {} bounce {}: timestamp failed: {}", s, b,
                    err);
                return false;
            }
            // Close the buckets, one invocation per material
            // (osl_vk_wave_bucket_tail): sentinel tails, the group counts
            // vkCmdDispatchIndirect reads, and the cursor reset for the next
            // wave -- three things the host used to compute or do itself.
            if (!m_vk->record_dispatch(m_vk_bucket_tail, 1, err)
                || !m_vk->record_barrier(err)) {
                errhandler().errorfmt(
                    "[vulkan] sample {} bounce {}: bucket tail failed: {}", s,
                    b, err);
                return false;
            }
            if (split_waves && !flush("bucket_tail"))
                return false;
            if (!m_vk->record_timestamp("bucket_tail", err)) {
                errhandler().errorfmt(
                    "[vulkan] sample {} bounce {}: timestamp failed: {}", s, b,
                    err);
                return false;
            }
            for (int m = 0; m < nm; ++m) {
                if (!m_vk->record_dispatch_indirect(
                        m_vk_shade[m], wf_dispatch_args + (size_t)m * argstep,
                        err)) {
                    errhandler().errorfmt(
                        "[vulkan] sample {} bounce {}: shade {} failed: {}", s,
                        b, m, err);
                    return false;
                }
                // Every shading kernel hands out stack objects from the same
                // scratch region, indexed by the *dispatch* id and not by the
                // pixel (kKernelScratchStride), so two materials dispatched
                // back to back write the same bytes.  Without this barrier the
                // driver is free to overlap them, and an invocation reads its
                // neighbour's stack frame: closures vanish (`ci` comes back
                // -1) and whole walls go black.
                if (!m_vk->record_barrier(err)) {
                    errhandler().errorfmt(
                        "[vulkan] sample {} bounce {}: shade {} barrier "
                        "failed: {}",
                        s, b, m, err);
                    return false;
                }
                char tstag[32];
                snprintf(tstag, sizeof(tstag), "shade_%d", m);
                if (!m_vk->record_timestamp(tstag, err)) {
                    errhandler().errorfmt(
                        "[vulkan] sample {} bounce {}: timestamp failed: {}", s,
                        b, err);
                    return false;
                }
                if (split_waves) {
                    char label[32];
                    snprintf(label, sizeof(label), "shade_%d", m);
                    if (!flush(label))
                        return false;
                }
            }
            if (!m_vk->end_batch(err)) {
                errhandler().errorfmt(
                    "[vulkan] sample {} bounce {}: wave submit failed: {}", s,
                    b, err);
                return false;
            }
            // TEMP-DIAG: `_NODUMP` still has the shader write the counters but
            // skips the host read-back, which is one extra submit per wave.
            if (getenv("OSL_VK_DBG_COUNTS") && !getenv("OSL_VK_DBG_NODUMP")) {
                std::vector<int> dbg(npix * kDbgIntsPerPixel);
                if (!m_vk->download(fp.wf_dbg, dbg.data(),
                                    dbg.size() * sizeof(int), err)) {
                    errhandler().errorfmt(
                        "[vulkan] sample {} bounce {}: dbg read-back failed: {}",
                        s, b, err);
                    return false;
                }
                fprintf(stderr, "[vulkan] dbg: b=%d shade-count per pixel\n", b);
                for (size_t y = 0; y < fp.height; ++y) {
                    std::string row;
                    for (size_t x = 0; x < fp.width; ++x) {
                        const int* d = &dbg[(y * fp.width + x) * kDbgIntsPerPixel];
                        char cell[48];
                        snprintf(cell, sizeof(cell), " %d/%d", d[0], d[6]);
                        row += cell;
                    }
                    fprintf(stderr, "[vulkan] dbg: %2zu |%s\n", y, row.c_str());
                }
                for (size_t y = 0; y < fp.height; ++y) {
                    std::string row;
                    for (size_t x = 0; x < fp.width; ++x) {
                        const int* d = &dbg[(y * fp.width + x) * kDbgIntsPerPixel];
                        char cell[48];
                        snprintf(cell, sizeof(cell), " m%d/ci%d/s%d", d[1], d[2],
                                 d[4]);
                        row += cell;
                    }
                    fprintf(stderr, "[vulkan] dbg: %2zu |%s\n", y, row.c_str());
                }
                std::vector<unsigned> args(m_vk_shade.size() * 3);
                if (m_vk->download(fp.wf_dispatch_args, args.data(),
                                   args.size() * sizeof(unsigned), err)) {
                    fprintf(stderr, "[vulkan] dbg: b=%d dispatch groups:", b);
                    for (size_t m = 0; m < m_vk_shade.size(); ++m)
                        fprintf(stderr, " %u", args[m * 3]);
                    fprintf(stderr, "\n");
                }
                std::vector<int> buckets(nmat * bucket_stride);
                if (m_vk->download(fp.wf_bucket_index, buckets.data(),
                                   buckets.size() * sizeof(int), err)) {
                    fprintf(stderr, "[vulkan] dbg: b=%d buckets:", b);
                    for (size_t m = 0; m < nmat; ++m) {
                        const int* bk = &buckets[m * bucket_stride];
                        int pos = 0, neg = 0, bad = 0;
                        for (size_t k = 0; k < bucket_stride; ++k) {
                            if (bk[k] < 0)
                                ++neg;
                            else {
                                ++pos;
                                if ((size_t)bk[k] >= npix)
                                    ++bad;
                            }
                        }
                        fprintf(stderr, " m%zu[p%d n%d x%d f%d]", m, pos, neg,
                                bad, bk[0]);
                    }
                    fprintf(stderr, "\n");
                }
                fprintf(stderr, "[vulkan] dbg: b=%d pending/vis_l/out_r\n", b);
                for (size_t y = 0; y < fp.height; ++y) {
                    std::string row;
                    for (size_t x = 0; x < fp.width; ++x) {
                        const int* d = &dbg[(y * fp.width + x) * kDbgIntsPerPixel];
                        char cell[48];
                        snprintf(cell, sizeof(cell), " %d/%d/%d", d[8], d[9],
                                 d[10] - 100000);
                        row += cell;
                    }
                    fprintf(stderr, "[vulkan] dbg: %2zu |%s\n", y, row.c_str());
                }
            }
            if (getenv("OSL_VK_DEBUG_FRAME")) {
                // The hit ids only exist on the device now, so this asks for
                // them explicitly -- after the wave, never during it.
                std::vector<int> hitids(npix);
                if (!m_vk->download(fp.wf_hit_id, hitids.data(),
                                    npix * sizeof(int), err)) {
                    errhandler().errorfmt(
                        "[vulkan] sample {} bounce {}: hit read-back "
                        "failed: {}",
                        s, b, err);
                    return false;
                }
                int hits = 0;
                for (size_t i = 0; i < npix; ++i)
                    if (hitids[i] >= 0)
                        ++hits;
                fprintf(stderr, "[vulkan] debug: b=%d hits=%d/%zu", b, hits,
                        npix);
                for (size_t i = 0; i < npix && i < 10; ++i)
                    fprintf(stderr, " id%zu=%d", i, hitids[i]);
                fprintf(stderr, "\n");
                if (b == 0) {
                    std::vector<float> ox(npix), oy(npix), oz(npix), dx(npix),
                        dy(npix), dz(npix), ht(npix);
                    m_vk->download(fp.wf_org_x, ox.data(), npix * 4, err);
                    m_vk->download(fp.wf_org_y, oy.data(), npix * 4, err);
                    m_vk->download(fp.wf_org_z, oz.data(), npix * 4, err);
                    m_vk->download(fp.wf_dir_x, dx.data(), npix * 4, err);
                    m_vk->download(fp.wf_dir_y, dy.data(), npix * 4, err);
                    m_vk->download(fp.wf_dir_z, dz.data(), npix * 4, err);
                    for (size_t i = 0; i < npix && i < 3; ++i)
                        fprintf(stderr,
                                "[vulkan] debug: ray%zu org=%g,%g,%g "
                                "dir=%g,%g,%g\n",
                                i, (double)ox[i], (double)oy[i], (double)oz[i],
                                (double)dx[i], (double)dy[i], (double)dz[i]);
                    // The NEE hand-off: the shading pass publishes these and
                    // the next intersection wave traces them.
                    std::vector<float> lx(npix), ly(npix), lz(npix), lt(npix);
                    std::vector<int> np_end(npix), lid(npix), depth(npix);
                    std::vector<float> hit_t(npix);
                    m_vk->download(fp.wf_ldir_x, lx.data(), npix * 4, err);
                    m_vk->download(fp.wf_ldir_y, ly.data(), npix * 4, err);
                    m_vk->download(fp.wf_ldir_z, lz.data(), npix * 4, err);
                    m_vk->download(fp.wf_l_tmax, lt.data(), npix * 4, err);
                    m_vk->download(fp.wf_nee_pending, np_end.data(), npix * 4,
                                   err);
                    m_vk->download(fp.wf_l_lid, lid.data(), npix * 4, err);
                    m_vk->download(fp.wf_depth, depth.data(), npix * 4, err);
                    m_vk->download(fp.wf_hit_t, hit_t.data(), npix * 4, err);
                    for (size_t i = 0; i < npix && i < 6; ++i)
                        fprintf(stderr,
                                "[vulkan] debug: nee%zu ldir=%g,%g,%g lmax=%g "
                                "pend=%d lid=%d depth=%d hitt=%g\n",
                                i, (double)lx[i], (double)ly[i],
                                (double)lz[i], (double)lt[i], np_end[i],
                                lid[i], depth[i], (double)hit_t[i]);
                }
            }
            if (getenv("OSL_VULKAN_DBG_TEXBUF") && s == 0 && b == 0) {
                // Temporary probe: what the kernel parked in the first
                // ShadeBlock's pool head, and what the texture table holds.
                struct RawSlot {
                    unsigned long long hash;
                    int width, height;
                    long long offset;
                    int channels, nlevels, pad0, pad1;
                };
                long long head[2] = { -1, -1 };
                m_vk->download(arena_off + 320, head, sizeof(head), err);
                RawSlot slots[3] {};
                m_vk->download((size_t)osl_vk_abi::kTexTableOffset, slots,
                               sizeof(slots), err);
                fprintf(stderr,
                        "[vulkan] dbgtex: arena_off=%lld sg_abs=%lld head_tab=%lld"
                        " fp_tab=%lld host_tab=%zu\n",
                        (long long)arena_off, head[0], head[1],
                        (long long)fp.tex_table_offset,
                        (size_t)osl_vk_abi::kTexTableOffset);
                for (int i = 0; i < 3; ++i)
                    fprintf(stderr,
                            "[vulkan] dbgtex: slot%d hash=%llu w=%d h=%d "
                            "off=%lld ch=%d nl=%d\n",
                            i, slots[i].hash, slots[i].width, slots[i].height,
                            slots[i].offset, slots[i].channels,
                            slots[i].nlevels);
            }
            // ---- is another wave worth dispatching? -------------------------
            // Nothing below reads a dead path: the shading pass returns before it
            // accumulates, so the remaining bounces of a wave in which every path
            // died and no NEE ray is outstanding would dispatch empty passes over
            // the whole frame and change no pixel.  Both flags are written by the
            // shading wave that just finished -- `wf_nee_pending` only ever
            // holds requests published by it, and a pixel that keeps bouncing has
            // `wf_active` set.
            if (b == bounces)
                break;
            if (!m_vk->download(fp.wf_active, live.data(), npix * sizeof(int),
                                err)
                || !m_vk->download(fp.wf_nee_pending, pending.data(),
                                   npix * sizeof(int), err)) {
                errhandler().errorfmt(
                    "[vulkan] sample {} bounce {}: liveness read-back failed: {}",
                    s, b, err);
                return false;
            }
            bool any_live = false, any_nee = false;
            for (size_t i = 0; i < npix; ++i) {
                if (live[i])
                    any_live = true;
                if (pending[i])
                    any_nee = true;
            }
            // Diagnostics: how the NEE shadow rays fared in the intersect pass
            // that just ran.  `pending` here is already the *next* request set,
            // so the counts are per wave, not per request -- enough to see
            // whether the light rays are reaching the emitter at all.
            if (getenv("OSL_VULKAN_PROBE_NEE") && s == 0) {
                std::vector<int> visl(npix), visbg(npix);
                m_vk->download(fp.wf_vis_l, visl.data(), npix * sizeof(int),
                               err);
                m_vk->download(fp.wf_vis_bg, visbg.data(),
                               npix * sizeof(int), err);
                int hit_l = 0, hit_bg = 0, pend_l = 0, pend_bg = 0, live_n = 0;
                for (size_t i = 0; i < npix; ++i) {
                    hit_l += visl[i] ? 1 : 0;
                    hit_bg += visbg[i] ? 1 : 0;
                    pend_l += (pending[i] & 2) ? 1 : 0;
                    pend_bg += (pending[i] & 1) ? 1 : 0;
                    live_n += live[i] ? 1 : 0;
                }
                fprintf(stderr,
                        "[vulkan] probe b=%d: live=%d light_vis=%d bg_vis=%d "
                        "next_pend_l=%d next_pend_bg=%d\n",
                        b, live_n, hit_l, hit_bg, pend_l, pend_bg);
            }
            if (getenv("OSL_VULKAN_PROBE_PATH") && s == 0 && b <= 3) {
                // What the shading pass left behind for the next wave, pixel by
                // pixel: a path that dies immediately shows up as active=0 with
                // a zero -- or a NaN -- throughput.
                std::vector<float> tr(npix), tg(npix), tb(npix), bp(npix);
                std::vector<float> ox(npix), oy(npix), oz(npix);
                std::vector<float> dx(npix), dy(npix), dz(npix), ht(npix);
                std::vector<int> dep(npix), hid(npix), hok(npix);
                m_vk->download(fp.wf_thr_r, tr.data(), npix * 4, err);
                m_vk->download(fp.wf_thr_g, tg.data(), npix * 4, err);
                m_vk->download(fp.wf_thr_b, tb.data(), npix * 4, err);
                m_vk->download(fp.wf_bpdf, bp.data(), npix * 4, err);
                m_vk->download(fp.wf_depth, dep.data(), npix * 4, err);
                m_vk->download(fp.wf_org_x, ox.data(), npix * 4, err);
                m_vk->download(fp.wf_org_y, oy.data(), npix * 4, err);
                m_vk->download(fp.wf_org_z, oz.data(), npix * 4, err);
                m_vk->download(fp.wf_dir_x, dx.data(), npix * 4, err);
                m_vk->download(fp.wf_dir_y, dy.data(), npix * 4, err);
                m_vk->download(fp.wf_dir_z, dz.data(), npix * 4, err);
                m_vk->download(fp.wf_hit_t, ht.data(), npix * 4, err);
                m_vk->download(fp.wf_hit_id, hid.data(), npix * 4, err);
                m_vk->download(fp.wf_hit_ok, hok.data(), npix * 4, err);
                if (getenv("OSL_VULKAN_PROBE_DBG")) {
                    std::vector<int> dbgi(npix * 16);
                    m_vk->download(fp.wf_dbg, dbgi.data(), npix * 16 * 4, err);
                    int show = (int)std::min<size_t>(npix, 4);
                    for (int i = 0; i < show; ++i) {
                        const int* d = dbgi.data() + i * 16;
                        fprintf(stderr,
                                "[vulkan] dbgrec b%d px%d:", b, i);
                        for (int k = 0; k < 16; ++k)
                            fprintf(stderr, " %d", d[k]);
                        fprintf(stderr, "\n");
                    }
                }
                for (size_t i = 0; i < npix; ++i)
                    fprintf(stderr,
                            "[vulkan] path b%d px%zu active=%d depth=%d "
                            "thr=(%g,%g,%g) bpdf=%g o=(%g,%g,%g) "
                            "d=(%g,%g,%g) hit=(ok%d id%d t%g)\n",
                            b, i, live[i], dep[i], tr[i], tg[i], tb[i], bp[i],
                            ox[i], oy[i], oz[i], dx[i], dy[i], dz[i], hok[i],
                            hid[i], ht[i]);
            }
            if (!any_live && !any_nee) {
                waves_skipped += bounces - b;
                break;
            }
            nee_pending = any_nee;
            if (getenv("OSL_VK_NO_NEE"))
                nee_pending = false;
        }
        if (!m_vk->download(out_off, one.data(), one.size() * sizeof(float),
                            err)) {
            errhandler().errorfmt("[vulkan] sample {} read-back failed: {}", s,
                                  err);
            return false;
        }
        // One digest per sample.  The frame is supposed to be a pure function of
        // the scene and the sample index, so two runs of the same command must
        // print the same line; a difference here is the shortest path to the
        // sample that first diverged.
        {
            const unsigned char* raw = (const unsigned char*)one.data();
            size_t nbytes            = one.size() * sizeof(float);
            unsigned long long h     = 1469598103934665603ull;
            for (size_t i = 0; i < nbytes; ++i)
                h = (h ^ raw[i]) * 1099511628211ull;
            fprintf(stderr, "[vulkan] sample %2d digest %016llx\n", s, h);
        }
        // The closure pool is per invocation and the blocks are adjacent, so a
        // bump that walks past `kArenaCapacity` lands in the next pixel's
        // `ShaderGlobals`.  `arena_bump` refuses those and counts them instead;
        // this is where the count becomes visible.  `arena_high` is the deepest
        // the cursor ever went, i.e. the number the pool should be sized from.
        if (getenv("OSL_VK_ARENA_SCAN")) {
            std::vector<char> ab(npix * (size_t)kShadeBlockStride);
            if (m_vk->download(fp.arena_offset, ab.data(), ab.size(), err)) {
                int hi = 0, hi_px = -1, refused = 0, over_px = 0;
                for (size_t i = 0; i < npix; ++i) {
                    int h, o;
                    memcpy(&h,
                           ab.data() + i * kShadeBlockStride + kArenaHighOffset,
                           4);
                    memcpy(&o,
                           ab.data() + i * kShadeBlockStride + kArenaOverOffset,
                           4);
                    if (h > hi) {
                        hi    = h;
                        hi_px = (int)i;
                    }
                    if (o > 0) {
                        refused += o;
                        ++over_px;
                    }
                }
                fprintf(stderr,
                        "[vulkan] arena: s%d npix=%zu high=%d @px%d refused=%d "
                        "in %d block(s) cap=%d\n",
                        s, npix, hi, hi_px, refused, over_px,
                        (int)kArenaCapacity);
            }
        }
        // Per-sample dump of one pixel, for chasing a value that only one of
        // the four samples contributes (a silhouette flip, a stray light
        // sample).  Off unless OSL_VULKAN_DEBUG_PIXEL=x,y is set.
        if (const char* dbg = getenv("OSL_VULKAN_DEBUG_PIXEL")) {
            int px = -1, py = -1;
            if (sscanf(dbg, "%d,%d", &px, &py) == 2 && px >= 0 && py >= 0
                && (size_t)px < (size_t)xres && (size_t)py < (size_t)yres) {
                size_t i = ((size_t)py * (size_t)xres + (size_t)px) * 4;
                fprintf(stderr,
                        "[vulkan] sample %d px(%d,%d) = %g %g %g %g\n", s, px, py,
                        one[i], one[i + 1], one[i + 2], one[i + 3]);
                // TEMP-DIAG: the NEE hand-off for this pixel, as the last wave
                // left it -- what the shading pass asked for, and what the
                // visibility pass found.
                {
                    const size_t k = (size_t)py * (size_t)xres + (size_t)px;
                    float lr = 0, lg = 0, lb = 0, lt = 0, bgv = 0;
                    float pxx = 0, pyy = 0, pzz = 0, lx = 0, ly = 0, lz = 0;
                    int vl = 0, lid = 0, hid = 0, hok = 0, act = 0;
                    std::string derr;
                    m_vk->download(fp.wf_lc_r, &lr, 4, derr);
                    m_vk->download(fp.wf_lc_g, &lg, 4, derr);
                    m_vk->download(fp.wf_lc_b, &lb, 4, derr);
                    m_vk->download(fp.wf_l_tmax, &lt, 4, derr);
                    m_vk->download(fp.wf_vis_l, &vl, sizeof(int), derr);
                    m_vk->download(fp.wf_vis_bg, &bgv, 4, derr);
                    m_vk->download(fp.wf_l_lid, &lid, sizeof(int), derr);
                    m_vk->download(fp.wf_hit_id, &hid, sizeof(int), derr);
                    m_vk->download(fp.wf_hit_ok, &hok, sizeof(int), derr);
                    m_vk->download(fp.wf_active, &act, sizeof(int), derr);
                    // Offsets above are element 0; re-read at the pixel's index.
                    m_vk->download(fp.wf_lc_r + (long long)k * 4, &lr, 4, derr);
                    m_vk->download(fp.wf_lc_g + (long long)k * 4, &lg, 4, derr);
                    m_vk->download(fp.wf_lc_b + (long long)k * 4, &lb, 4, derr);
                    m_vk->download(fp.wf_l_tmax + (long long)k * 4, &lt, 4, derr);
                    m_vk->download(fp.wf_vis_l + (long long)k * 4, &vl,
                                   sizeof(int), derr);
                    m_vk->download(fp.wf_vis_bg + (long long)k * 4, &bgv, 4,
                                   derr);
                    m_vk->download(fp.wf_l_lid + (long long)k * 4, &lid,
                                   sizeof(int), derr);
                    m_vk->download(fp.wf_p_x + (long long)k * 4, &pxx, 4, derr);
                    m_vk->download(fp.wf_p_y + (long long)k * 4, &pyy, 4, derr);
                    m_vk->download(fp.wf_p_z + (long long)k * 4, &pzz, 4, derr);
                    fprintf(stderr,
                            "[vulkan] nee px(%d,%d) lc=(%g,%g,%g) l_tmax=%g "
                            "vis_l=%d vis_bg=%g lid=%d hit=(%d,%d) act=%d "
                            "P=(%g,%g,%g)\n",
                            px, py, lr, lg, lb, lt, vl, bgv, lid, hid, hok, act,
                            pxx, pyy, pzz);
                    (void)lx;
                    (void)ly;
                    (void)lz;
                }
            }
        }
        for (size_t i = 0; i < image.size(); ++i)
            image[i] += one[i];
    }
    if (getenv("OSL_VK_CHECK_DEVICE")) {
        // A driver fault inside a shader can surface at the *next* submit
        // rather than at the fence wait that followed it, so a run that looks
        // clean can still have lost the device.  One empty dispatch at the end
        // tells the two apart.
        std::string cerr_msg;
        if (m_vk->dispatch(m_vk_gen, 0, cerr_msg))
            fprintf(stderr, "[vulkan] device check: still alive\n");
        else
            errhandler().errorfmt("[vulkan] device check: lost ({})",
                                  cerr_msg);
    }
    if (waves_skipped)
        fprintf(stderr,
                "[vulkan] early-out: skipped %d of %d intersect/shade waves "
                "(no live path, no pending NEE)\n",
                waves_skipped, frame_samples * (bounces + 1));
    fprintf(stderr,
            "[vulkan] queue submissions: %lu for %d samples, %d bounces "
            "(%.1f per wave)\n",
            m_vk->submissions() - submits0, frame_samples, bounces,
            (double)(m_vk->submissions() - submits0)
                / (double)std::max(1, frame_samples * (bounces + 1)));

    // Per-pass GPU breakdown for the frame just rendered (no-op unless
    // OSL_VK_TIMING is set): the last word on where the device time went.
    m_vk->report_timestamps("frame");

    if (fp.pad_light) {
        // Mode 2: per-material radiance, written with the material in alpha.
        if (fp.pad_light == 3) {
            // What the light-material dispatch returned, over every pixel that
            // took a NEE shadow ray: how many had a usable component, how many
            // of those emitted nothing, and the mean radiance.
            int nnee = 0, ncomp = 0, nzero = 0;
            double le = 0;
            for (int y = 0; y < yres; ++y)
                for (int x = 0; x < xres; ++x) {
                    size_t di = ((size_t)y * (size_t)xres + (size_t)x) * 4;
                    if (image[di + 2] >= 0) {
                        ++nnee;
                        if ((int)image[di + 2] == 1)
                            ++ncomp;
                        if (!(image[di + 3] > 0.0f))
                            ++nzero;
                        le += image[di + 3];
                    }
                }
            fprintf(stderr,
                    "[vulkan] nee probe: %d px, %d EMISSION comps, %d Le==0, "
                    "mean Le %.4f\n",
                    nnee, ncomp, nzero, nnee ? le / nnee : 0.0);
        }
        if (fp.pad_light == 4) {
            // Does the black striping correlate with the arena cursor peaking
            // past kClosurePoolSize, or with samples failing to leave a Ci?
            // Per-material: how many pixels are covered, how many of those came
            // out black, how high the arena cursor ever got, and how many of the
            // aa samples managed to leave a closure.  A black pixel with max
            // cursor well under 256 and 16/16 closures is a *sampling* problem,
            // not an arena one.
            struct PStat {
                int npix = 0, nblack = 0;
                float cmax = 0, csum = 0, gsum = 0;
            } ps[16];
            for (int y = 0; y < yres; ++y) {
                std::string row;
                for (int x = 0; x < xres; ++x) {
                    size_t di = ((size_t)y * (size_t)xres + (size_t)x) * 4;
                    int mat   = (int)image[di + 3];
                    if (mat < 0 || mat > 15) {
                        row += ' ';
                        continue;
                    }
                    PStat& s = ps[mat];
                    s.npix++;
                    s.csum += image[di + 1];
                    s.gsum += image[di + 2];
                    if (image[di + 1] > s.cmax)
                        s.cmax = image[di + 1];
                    if (!(image[di + 0] > 0.0f)) {
                        s.nblack++;
                        row += 'X';
                    } else {
                        row += '.';
                    }
                }
                if (fp.pad_light == 4)
                    fprintf(stderr, "[vulkan] px %2d %s\n", y, row.c_str());
            }
            for (int i = 0; i < 16; ++i) {
                if (!ps[i].npix)
                    continue;
                fprintf(stderr,
                        "[vulkan] aa mat %d: %d px, %d black, cursor max %.0f "
                        "mean %.1f, closures/pixel %.1f (aa2=%d)\n",
                        i, ps[i].npix, ps[i].nblack, ps[i].cmax,
                        ps[i].csum / ps[i].npix, ps[i].gsum / ps[i].npix,
                        fp.aa * fp.aa);
            }
        }

        if (fp.pad_light == 5) {
            // Is the blackness a NaN poisoning the aa average?
            struct NStat {
                int npix = 0, nblack = 0, nnan = 0;
                float nmax = 0;
            } ns[16];
            for (int y = 0; y < yres; ++y)
                for (int x = 0; x < xres; ++x) {
                    size_t di = ((size_t)y * (size_t)xres + (size_t)x) * 4;
                    int mat   = (int)image[di + 3];
                    if (mat < 0 || mat > 15)
                        continue;
                    NStat& s = ns[mat];
                    s.npix++;
                    if (!(image[di + 0] > 0.0f))
                        s.nblack++;
                    int nn = (int)image[di + 1];
                    s.nnan += nn;
                    if ((float)nn > s.nmax)
                        s.nmax = (float)nn;
                }
            for (int i = 0; i < 16; ++i) {
                if (!ns[i].npix)
                    continue;
                fprintf(stderr,
                        "[vulkan] nan mat %d: %d px, %d black, %d NaN samples "
                        "total, max per pixel %.0f (aa2=%d)\n",
                        i, ns[i].npix, ns[i].nblack, ns[i].nnan, ns[i].nmax,
                        fp.aa * fp.aa);
            }
        }
        if (fp.pad_light == 6) {
            // Per material: samples that missed the scene, samples that left a
            // closure, and pixels that came out black.
            struct MStat {
                int npix = 0, nblack = 0, nmiss = 0, ngood = 0, nsamp = 0;
                int nmissing = 0;
            } ms[16];
            for (int y = 0; y < yres; ++y)
                for (int x = 0; x < xres; ++x) {
                    size_t di = ((size_t)y * (size_t)xres + (size_t)x) * 4;
                    int mat   = (int)image[di + 3];
                    if (mat < -1 || mat > 15)
                        continue;
                    if (mat < 0) {
                        // pixel where even sample 0 missed: count it separately
                        ms[15].nmissing++;
                        continue;
                    }
                    MStat& s = ms[mat];
                    s.npix++;
                    s.nsamp += fp.aa * fp.aa;
                    s.nmiss += (int)image[di + 0];
                    s.ngood += (int)image[di + 1];
                    if (!(image[di + 2] > 0.0f))
                        s.nblack++;
                }
            for (int i = 0; i < 15; ++i) {
                if (!ms[i].npix)
                    continue;
                fprintf(stderr,
                        "[vulkan] m6 mat %d: %d px, %d black, miss %.1f%%, "
                        "closure %.1f%% (aa2=%d)\n",
                        i, ms[i].npix, ms[i].nblack,
                        100.0 * ms[i].nmiss / ms[i].nsamp,
                        100.0 * ms[i].ngood / ms[i].nsamp, fp.aa * fp.aa);
            }
            fprintf(stderr, "[vulkan] m6: %d px where sample 0 missed\n",
                    ms[15].nmissing);
        }
        if (fp.pad_light == 7) {
            // Sample 0's material vs the last sample's material, per pixel.
            // They have to agree on where the jittered samples land; if sample 0
            // suddenly reports material 0 on pixels it called matte at aa=1,
            // then the sample loop itself is misbehaving.
            int n00 = 0, nmis = 0, npix = 0;
            for (int y = 0; y < yres; ++y) {
                std::string row0, rowL;
                for (int x = 0; x < xres; ++x) {
                    size_t di = ((size_t)y * (size_t)xres + (size_t)x) * 4;
                    int m0   = (int)image[di + 0];
                    int mL   = (int)image[di + 1];
                    int miss = (int)image[di + 3];
                    ++npix;
                    n00 += (m0 == 0);
                    nmis += miss;
                    row0 += (m0 < 0 ? '.' : (char)('0' + (m0 % 10)));
                    rowL += (mL < 0 ? '.' : (char)('0' + (mL % 10)));
                }
                fprintf(stderr, "[vulkan] m7 x0 %2d %s\n", y, row0.c_str());
                if (y % 2 == 0)
                    fprintf(stderr, "[vulkan] m7 xL %2d %s\n", y, rowL.c_str());
            }
            fprintf(stderr,
                    "[vulkan] m7: %d px, %d with sample0 mat 0, %d misses "
                    "(aa2=%d)\n",
                    npix, n00, nmis, fp.aa * fp.aa);
        }
        if (fp.pad_light == 10) {
            // Is the closure cursor reset to 0 at every sample boundary?  Both
            // the peak seen at a sample *start* and the peak seen after shading
            // are reported, per material.
            struct CStat {
                int npix = 0, nblack = 0;
                float cstart = 0, cend = 0;
                int nsamp = 0, nmiss = 0;
            } cs[16];
            for (int y = 0; y < yres; ++y)
                for (int x = 0; x < xres; ++x) {
                    size_t di = ((size_t)y * (size_t)xres + (size_t)x) * 4;
                    int mat   = (int)image[di + 3];
                    if (mat < 0 || mat > 15)
                        continue;
                    CStat& s = cs[mat];
                    s.npix++;
                    s.nsamp += fp.aa * fp.aa;
                    s.nmiss += (int)image[di + 3];
                    if (image[di + 0] > s.cstart)
                        s.cstart = image[di + 0];
                    if (image[di + 1] > s.cend)
                        s.cend = image[di + 1];
                    if (!(image[di + 2] > 0.0f))
                        s.nblack++;
                }
            for (int i = 0; i < 16; ++i) {
                if (!cs[i].npix)
                    continue;
                fprintf(stderr,
                        "[vulkan] m10 mat %d: %d px, %d black, cursor at sample "
                        "start max %.0f B, after shading max %.0f B (pool "
                        "headroom 256)\n",
                        i, cs[i].npix, cs[i].nblack, cs[i].cstart, cs[i].cend);
            }
        }
        if (fp.pad_light == 11) {
            // Ci == 0 (which in the offset model points at the pool header, not
            // at a closure) vs unrecognised component ids, per material.
            struct ZStat {
                int npix = 0, nblack = 0, nz = 0, nbad = 0, nsamp = 0, nhit = 0;
                int nmissing = 0;
            } zs[16];
            for (int y = 0; y < yres; ++y)
                for (int x = 0; x < xres; ++x) {
                    size_t di = ((size_t)y * (size_t)xres + (size_t)x) * 4;
                    int mat   = (int)image[di + 3];
                    if (mat < 0) {
                        zs[15].nmissing++;
                        continue;
                    }
                    if (mat > 14)
                        continue;
                    ZStat& s = zs[mat];
                    s.npix++;
                    s.nsamp += fp.aa * fp.aa;
                    s.nz += (int)image[di + 0];
                    s.nbad += (int)image[di + 1];
                    s.nhit += (int)image[di + 3];
                    if (!(image[di + 2] > 0.0f))
                        s.nblack++;
                }
            for (int i = 0; i < 15; ++i) {
                if (!zs[i].npix)
                    continue;
                fprintf(stderr,
                        "[vulkan] m11 mat %d: %d px, %d black, Ci==0 on %d "
                        "samples, bad id on %d samples (of %d)\n",
                        i, zs[i].npix, zs[i].nblack, zs[i].nz, zs[i].nbad,
                        zs[i].nsamp);
            }
            fprintf(stderr, "[vulkan] m11: %d px with no sample-0 hit\n",
                    zs[15].nmissing);
        }
        if (fp.pad_light == 12) {
            // Jitter sanity: sample 0's x, the spread of x over the samples, and
            // the hit count.  A pixel whose spread sits near 0 on the device is
            // still sampling one fixed point.
            float j0min = 1e9f, j0max = -1e9f, spread_min = 1e9f, spread_max = -1e9f;
            int nhitpx = 0, nz = 0;
            for (int y = 0; y < yres; ++y)
                for (int x = 0; x < xres; ++x) {
                    size_t di = ((size_t)y * (size_t)xres + (size_t)x) * 4;
                    j0min = std::min(j0min, image[di + 0]);
                    j0max = std::max(j0max, image[di + 0]);
                    spread_min = std::min(spread_min, image[di + 1]);
                    spread_max = std::max(spread_max, image[di + 1]);
                    if ((int)image[di + 3] > 0)
                        ++nhitpx;
                    else
                        ++nz;
                }
            fprintf(stderr,
                    "[vulkan] m12: j0.x in [%.3f, %.3f], j.x spread in [%.3f, "
                    "%.3f], %d px with >=1 hit, %d with none (aa2=%d)\n",
                    j0min, j0max, spread_min, spread_max, nhitpx, nz,
                    fp.aa * fp.aa);
            // Also dump the pixel the earlier probe used.
            size_t di = ((size_t)36 * (size_t)xres + (size_t)11) * 4;
            fprintf(stderr, "[vulkan] m12 pixel (11,36): j0.x %.4f spread %.4f "
                    "j0.y %.4f hits %d\n",
                    image[di + 0], image[di + 1], image[di + 2], (int)image[di + 3]);
        }
        if (fp.pad_light == 13) {
            // Does sample 0 hit while the others miss?  Count pixels by that
            // pattern, and report how many hits the "sample 0 missed" pixels got.
            int a = 0, b = 0, c = 0, d = 0;
            for (int y = 0; y < yres; ++y)
                for (int x = 0; x < xres; ++x) {
                    size_t di = ((size_t)y * (size_t)xres + (size_t)x) * 4;
                    int hit0 = (int)image[di + 0];
                    int rest = (int)image[di + 1];
                    if (hit0 && rest > 0)
                        ++a;  // sample 0 hit, later samples hit too
                    else if (hit0)
                        ++b;  // sample 0 hit, later samples all missed
                    else if (rest > 0)
                        ++c;  // sample 0 missed, a later sample hit
                    else
                        ++d;  // nothing hit
                }
            fprintf(stderr,
                    "[vulkan] m13: hit0&&rest %d, hit0 only %d, rest only %d, "
                    "none %d (aa2=%d)\n",
                    a, b, c, d, fp.aa * fp.aa);
        }
        if (fp.pad_light == 14) {
            // How many full-scene scans a sample performs, and what that
            // implies for the linear triangle scan.
            double sum = 0;
            int smax = 0, npix2 = 0, nz = 0;
            for (int y = 0; y < yres; ++y)
                for (int x = 0; x < xres; ++x) {
                    size_t di = ((size_t)y * (size_t)xres + (size_t)x) * 4;
                    int sc = (int)image[di + 0];
                    sum += sc;
                    smax = std::max(smax, sc);
                    ++npix2;
                    if (sc == 0)
                        ++nz;
                }
            double mean = npix2 ? sum / npix2 : 0;
            fprintf(stderr,
                    "[vulkan] m14: scans/pixel mean %.2f max %d, %d px with none "
                    "(aa2=%d)\n",
                    mean, smax, nz, fp.aa * fp.aa);
            fprintf(stderr,
                    "[vulkan] m14: this run does %.3f G triangle tests "
                    "(ntris %d)\n",
                    mean * npix2 * (double)ntris / 1e9, (int)ntris);
        }
        if (fp.pad_light == 2) {
            struct RStat {
                int npix = 0;
                double r = 0, g = 0, b = 0;
                double rmax = 0;
            } rs[16];
            for (int y = 0; y < yres; ++y)
                for (int x = 0; x < xres; ++x) {
                    size_t di = ((size_t)y * (size_t)xres + (size_t)x) * 4;
                    int mat   = (int)image[di + 3];
                    if (mat < 0 || mat > 15)
                        continue;
                    RStat& s = rs[mat];
                    s.npix++;
                    s.r += image[di + 0];
                    s.g += image[di + 1];
                    s.b += image[di + 2];
                    s.rmax = std::max(s.rmax, (double)image[di + 0]);
                }
            for (int i = 0; i < 16; ++i) {
                if (!rs[i].npix)
                    continue;
                fprintf(stderr,
                        "[vulkan] radiance mat %d: %d px, mean rgb %.5f %.5f %.5f, "
                        "max r %.5f\n",
                        i, rs[i].npix, rs[i].r / rs[i].npix,
                        rs[i].g / rs[i].npix, rs[i].b / rs[i].npix, rs[i].rmax);
            }
        }

        // The device must still hold what the host uploaded -- check it *after*
        // the dispatch, since that is the state the kernel actually ran against.
        if (verify_geometry)
            verify_geometry();

        // Per-material census of the diagnostics the kernel wrote into the
        // image buffer: for every material that got hit, how many pixels it
        // covers, how many of those ended up with a real closure, and which
        // component ids it produced.
        struct Stat {
            int npix = 0, nclos = 0, nci_minus1 = 0;
            int comp[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
            int hb[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };  // hit-id buckets of 16384
            float ci_sum = 0.0f, cur_sum = 0.0f;
        };
        Stat st[16];
        for (int y = 0; y < yres; ++y) {
            for (int x = 0; x < xres; ++x) {
                size_t di  = ((size_t)y * (size_t)xres + (size_t)x) * 4;
                int hid    = (int)image[di];
                int mat    = (int)image[di + 2];
                if (mat < 0 || mat > 15)
                    continue;
                Stat& s = st[mat];
                s.npix++;
                s.ci_sum += image[di + 1];  // hit distance
                s.cur_sum += image[di + 3];  // ntris
                if (image[di + 1] < 0.0f)
                    s.nci_minus1++;
                else
                    s.nclos++;
                int c = mat;
                if (c >= 0 && c < 8)
                    s.comp[c]++;
                int hbk = hid < 0 ? 0 : (int)(hid / 16384.0f);
                if (hbk >= 0 && hbk < 8)
                    s.hb[hbk]++;
            }
        }
        // What the kernel reports for one specific pixel: triangle id, hit
        // distance, material, and the ntris the kernel believes in.
        {
            size_t di = ((size_t)36 * (size_t)xres + (size_t)11) * 4;
            fprintf(stderr,
                    "[vulkan] probe (11,36): tri %.0f t %.1f mat %.0f "
                    "ntris %.0f\n",
                    image[di], image[di + 1], image[di + 2], image[di + 3]);
        }

        // Two ASCII maps: '.' = no primary hit, digit = material id; and for
        // the second one, 'x' marks a pixel whose arena cursor came back 0
        // (i.e. its shading never saw the 16 the kernel stored).
        for (int y = 0; y < yres; ++y) {
            std::string ids, cur;
            for (int x = 0; x < xres; ++x) {
                size_t di = ((size_t)y * (size_t)xres + (size_t)x) * 4;
                float sid = image[di];
                ids += (sid < 0.0f) ? '.' : (char)('0' + (int)sid);
                cur += (sid < 0.0f) ? '.' : (image[di + 3] == 0.0f ? 'x' : '#');
            }
            fprintf(stderr, "[vulkan] ids %2d %s\n", y, ids.c_str());
            fprintf(stderr, "[vulkan] cur %2d %s\n", y, cur.c_str());
        }

        for (int i = 0; i < 16; ++i) {
            if (!st[i].npix)
                continue;
            fprintf(stderr,
                    "[vulkan] mat %d: %d px, closure %d, no-closure %d, "
                    "Ci avg %.1f, cursor avg %.1f, comps[0..3]=%d/%d/%d/%d "
                    "hitbucket=%d/%d/%d/%d\n",
                    i, st[i].npix, st[i].nclos, st[i].nci_minus1,
                    st[i].ci_sum / (float)st[i].npix,
                    st[i].cur_sum / (float)st[i].npix, st[i].comp[0],
                    st[i].comp[1], st[i].comp[2], st[i].comp[3],
                    st[i].hb[0], st[i].hb[1], st[i].hb[2], st[i].hb[3]);
        }
    }
    OIIO::ImageBuf::Iterator<float> p(pixelbuf, OIIO::ROI(0, xres, 0, yres));
    for (; !p.done(); ++p) {
        size_t idx = ((size_t)p.y() * (size_t)xres + (size_t)p.x()) * 4;
        p[0] = image[idx + 0];
        p[1] = image[idx + 1];
        p[2] = image[idx + 2];
    }
    errhandler().infofmt("Rendered {}x{} image with {} samples in {} on the "
                         "device ({} workgroups)",
                         xres, yres, aa * aa,
                         OIIO::Strutil::timeintervalformat(t(), 2), groups);
    fprintf(stderr,
            "[vulkan] render: %.2f s (frame upload, dispatch, read-back)\n",
            t());
    return true;
}


void
SimpleRaytracer::render(int xres, int yres)
{
    OIIO::Timer timer;
    if (!m_vk_shade.empty()) {
        if (render_vulkan_frame(xres, yres))
            return;
        // The whole-frame pipeline was requested and produced nothing.  Re-
        // rendering on the CPU here would report a pass for a device path that
        // never ran, which is exactly how a broken kernel used to look healthy.
        if (m_vulkan_requested && !vulkan_fallback_allowed()) {
            vulkan_report_failure("device frame rendering produced no image",
                                  nullptr);
            return;
        }
        if (m_vulkan_requested)
            errhandler().warningfmt(
                "[vulkan] falling back to the CPU because "
                "OSL_VULKAN_ALLOW_CPU_FALLBACK is set");
    }
    ShadingSystem* shadingsys = this->shadingsys;
    OIIO::parallel_for_chunked(
        0, yres, 0, [&, this](int64_t ybegin, int64_t yend) {
            // Request an OSL::PerThreadInfo for this thread.
            OSL::PerThreadInfo* thread_info = shadingsys->create_thread_info();

            // Request a shading context so that we can execute the shader.
            // We could get_context/release_context for each shading point,
            // but to save overhead, it's more efficient to reuse a context
            // within a thread.
            ShadingContext* ctx = shadingsys->get_context(thread_info);

            OIIO::ImageBuf::Iterator<float> p(pixelbuf,
                                              OIIO::ROI(0, xres, ybegin, yend));
            for (; !p.done(); ++p) {
                Color3 c = antialias_pixel(p.x(), p.y(), ctx);
                p[0]     = c.x;
                p[1]     = c.y;
                p[2]     = c.z;
            }

            // We're done shading with this context.
            shadingsys->release_context(ctx);
            shadingsys->destroy_thread_info(thread_info);
        });
    double rendertime = timer();
    errhandler().infofmt("Rendered {}x{} image with {} samples in {}", xres,
                         yres, aa * aa,
                         OIIO::Strutil::timeintervalformat(rendertime, 2));
}



void
SimpleRaytracer::clear()
{
    shaders().clear();
}

#endif  // #ifndef __CUDACC__

OSL_NAMESPACE_END
