// NativeXRenderer - see screen_rays.h.

#include "screen_rays.h"

#include "glsl.h"

#include <rex/logging/log_category.h>

#include <algorithm>
#include <cstring>
#include <initializer_list>
#include <string>
#include <vector>

namespace native_x_renderer {

using namespace Diligent;

namespace {

// As the block kCommon declares.
struct Constants {
  float ray[4];           // tangents of the half fields of view, near plane, far plane
  float depth_unpack[4];  // as the ambient occlusion's
  float world[3][4];      // the world's space to view space
  uint32_t size[2], step, debug;
  float strength, shadows, pad[2];
};

constexpr char kCommon[] = R"(#version 450
layout(local_size_x = 8, local_size_y = 8) in;
layout(std140, binding = 0) uniform ScreenRayConstants {
  vec4 ray, depth_unpack, world[3];
  uvec2 size;
  uint step_size, debug;
  float strength, shadows;
};
)";

// What the shaders that follow the view's depth share.
constexpr char kDepth[] = R"(
layout(binding = 1) uniform sampler2D scene_depth;
float ViewDepth(ivec2 pixel) {
  float d = (texelFetch(scene_depth, pixel, 0).x - depth_unpack.z) * depth_unpack.w;
  float z = depth_unpack.x / (depth_unpack.y - d);
  return z > 0.0 && z < ray.w * 0.999 ? z : 0.0;
}
vec3 ViewPlace(ivec2 pixel, float depth) {
  return vec3(((vec2(pixel) + 0.5) / vec2(size) * vec2(2.0, -2.0) + vec2(-1.0, 1.0)) * ray.xy, 1.0) * depth;
}
vec2 PixelOf(vec3 place) {
  return (place.xy / (place.z * ray.xy) * vec2(0.5, -0.5) + 0.5) * vec2(size);
}
// From the depths beside the pixel, on each axis the nearer one's; 0 where there is none.
vec3 DepthNormal(ivec2 pixel, float depth) {
  vec3 here = ViewPlace(pixel, depth), along[2];
  for (int axis = 0; axis < 2; ++axis) {
    ivec2 one = axis == 0 ? ivec2(1, 0) : ivec2(0, 1);
    ivec2 before = max(pixel - one, ivec2(0)), after = min(pixel + one, ivec2(size) - 1);
    float a = before == pixel ? 0.0 : ViewDepth(before), b = after == pixel ? 0.0 : ViewDepth(after);
    if (a <= 0.0 && b <= 0.0) return vec3(0.0);
    bool first = b <= 0.0 || (a > 0.0 && abs(a - depth) < abs(b - depth));
    along[axis] = first ? here - ViewPlace(before, a) : ViewPlace(after, b) - here;
  }
  vec3 normal = cross(along[0], along[1]);
  if (dot(normal, normal) <= 0.0) return vec3(0.0);
  normal = normalize(normal);
  return dot(normal, here) > 0.0 ? -normal : normal;
}
)";

// A pixel of the floor (its normal, from the depths beside it, is the world's up, and what is around it lies in the
// same plane) sends a ray to where a slightly rough floor mirrors, step by step over the view's depth. Alpha: the
// pixel's depth, 0 for what does not mirror.
constexpr char kTrace[] = R"(
layout(binding = 2) uniform sampler2D scene_color;
layout(rgba16f, binding = 3) uniform writeonly image2D out_result;
layout(r16f, binding = 4) uniform writeonly image2D out_spread;
const float kReach = 40.0;
const float kRoughness = 0.05;
const int kSteps = 48;
// How much of a floor the pixel is: a shoulder or a drum has the world's up too, but nothing flat around it.
float Floor(ivec2 pixel, vec3 here, vec3 up) {
  float facing = smoothstep(0.93, 0.985, dot(DepthNormal(pixel, here.z), up));
  if (facing <= 0.0) return 0.0;
  int wide = int(clamp(0.2 * float(size.y) / (2.0 * ray.y * here.z), 3.0, 40.0));
  float flat_taps = 0.0;
  for (int i = 0; i < 4; ++i) {
    ivec2 at = pixel + (i < 2 ? ivec2(i * 2 - 1, 0) : ivec2(0, i * 2 - 5)) * wide;
    if (any(lessThan(at, ivec2(0))) || any(greaterThanEqual(at, ivec2(size)))) {
      flat_taps += 0.75;
      continue;
    }
    float depth = ViewDepth(at);
    if (depth > 0.0 && abs(dot(ViewPlace(at, depth) - here, up)) < 0.015 + 0.002 * here.z) flat_taps += 1.0;
  }
  return facing * smoothstep(1.0, 2.5, flat_taps);
}
// The view's color where the ray meets what the view shows, and how far that is.
vec3 March(vec3 origin, vec3 towards, float noise, out float far) {
  far = kReach;
  float reach = towards.z < 0.0 ? min(kReach, (origin.z - ray.z * 1.01) / -towards.z) : kReach;
  if (reach <= 0.0) return vec3(0.0);
  vec3 end = origin + towards * reach;
  vec2 from = PixelOf(origin), along = PixelOf(end) - from;
  // The part of it that is on the screen.
  vec2 limit = mix(from, vec2(size) - 1.0 - from, greaterThan(along, vec2(0.0))) / max(abs(along), vec2(1e-3));
  float most = clamp(min(limit.x, limit.y), 0.0, 1.0);
  if (most * max(abs(along.x), abs(along.y)) < 1.0) return vec3(0.0);
  float near_inverse = 1.0 / origin.z, far_inverse = 1.0 / end.z;
  float before = 0.0, before_z = origin.z;
  for (int i = 0; i < kSteps; ++i) {
    // Shorter steps at first: what stands on the floor is mirrored from its foot.
    float at = pow((float(i) + noise) / float(kSteps), 1.5) * most;
    float z = 1.0 / mix(near_inverse, far_inverse, at);
    float shown = ViewDepth(ivec2(from + along * at));
    float thick = 0.35 + 0.02 * z;
    if (shown > 0.0 && z > shown + 0.01 && z - shown < thick + abs(z - before_z)) {
      float low = before, high = at;
      for (int k = 0; k < 6; ++k) {
        float middle = 0.5 * (low + high);
        float there = ViewDepth(ivec2(from + along * middle));
        if (there > 0.0 && 1.0 / mix(near_inverse, far_inverse, middle) > there) high = middle;
        else low = middle;
      }
      z = 1.0 / mix(near_inverse, far_inverse, high);
      vec2 place = from + along * high;
      shown = ViewDepth(ivec2(place));
      // Where the ray enters what is shown the two depths meet; where it goes by behind something they do not, and what
      // turns its back on the ray is not what it would find.
      if (shown > 0.0 && z - shown < 0.03 + 0.01 * z && dot(DepthNormal(ivec2(place), shown), towards) < 0.1) {
        far = abs(towards.z) > 1e-3 ? clamp((z - origin.z) / towards.z, 0.0, kReach) : 0.0;
        if (abs(towards.z) <= 1e-3) far = length(vec3((place / vec2(size) * vec2(2.0, -2.0) + vec2(-1.0, 1.0)) *
                                                      ray.xy, 1.0) * z - origin);
        vec2 edge = min(place, vec2(size) - place) / vec2(size);
        // What is behind the picture's edge is not known: gone before it.
        float seen = smoothstep(0.0, 0.08, edge.x) * smoothstep(0.0, 0.12, edge.y);
        return texelFetch(scene_color, ivec2(place), 0).rgb * seen * (1.0 - smoothstep(0.7, 1.0, far / kReach));
      }
    }
    before = at;
    before_z = z;
  }
  return vec3(0.0);
}
void main() {
  ivec2 pixel = ivec2(gl_GlobalInvocationID.xy);
  if (any(greaterThanEqual(uvec2(pixel), size))) return;
  vec4 result = vec4(0.0);
  float spread = 0.0, depth = ViewDepth(pixel);
  if (depth > 0.0) {
    vec3 up = vec3(world[0].y, world[1].y, world[2].y), here = ViewPlace(pixel, depth);
    float amount = Floor(pixel, here, up);
    if (amount > 0.02) {
      vec3 view = normalize(here);
      vec3 tangent = normalize(cross(up, abs(up.x) < 0.9 ? vec3(1.0, 0.0, 0.0) : vec3(0.0, 0.0, 1.0)));
      vec3 bitangent = cross(up, tangent);
      // Interleaved gradient noise.
      float noise = fract(52.9829189 * fract(dot(vec2(pixel), vec2(0.06711056, 0.00583715))));
      float around = 6.2831853 * noise, across = kRoughness * sqrt(fract(noise * 7.13));
      // The floor's own normal is the world's up: the depths' has their grain.
      vec3 facet = normalize(up + (tangent * cos(around) + bitangent * sin(around)) * across);
      vec3 mirrored = reflect(view, facet);
      float far = 0.0;
      vec3 color = dot(mirrored, up) > 0.0
                       ? March(here + up * (depth * 0.001 + 0.004), mirrored, fract(noise * 5.37), far) : vec3(0.0);
      // How many pixels the rough floor smears what it mirrors over, as the ray traced ones.
      spread = 2.0 * kRoughness * far / (depth + far) * float(size.y) / (2.0 * ray.y);
      // Little from above, much at a grazing angle: rock and carpet, which look the same here, do not shine as wet.
      float fresnel = mix(0.15, 1.3, pow(1.0 - clamp(dot(-view, up), 0.0, 1.0), 3.0));
      result = vec4(min(color, vec3(8.0)) * (fresnel * amount * strength), depth);
    }
  }
  imageStore(out_result, pixel, result);
  imageStore(out_spread, pixel, vec4(spread));
}
)";

// The noise away: 5x5 among the floor's pixels of about the same depth, three times (steps of 1, 2 and 4), no wider
// than the pixel's own reflection is smeared (as D-next-21).
constexpr char kBlur[] = R"(
layout(binding = 1) uniform sampler2D reflection;
layout(binding = 2) uniform sampler2D spreads;
layout(rgba16f, binding = 3) uniform writeonly image2D out_result;
void main() {
  ivec2 pixel = ivec2(gl_GlobalInvocationID.xy);
  if (any(greaterThanEqual(uvec2(pixel), size))) return;
  vec4 center = texelFetch(reflection, pixel, 0);
  vec4 result = vec4(0.0);
  if (center.a > 0.0 && !(debug == 2u && step_size == 4u && ((pixel.y >> 1) & 1) == 1)) {
    const float kernel[3] = float[3](0.375, 0.25, 0.0625);
    float wide = max(texelFetch(spreads, pixel, 0).x * 0.5, 0.6);
    float narrow = float(step_size * step_size) / (2.0 * wide * wide);
    vec4 sum = vec4(0.0);
    for (int y = -2; y <= 2; ++y) {
      for (int x = -2; x <= 2; ++x) {
        ivec2 at = clamp(pixel + ivec2(x, y) * int(step_size), ivec2(0), ivec2(size) - 1);
        vec4 near = texelFetch(reflection, at, 0);
        if (near.a <= 0.0) continue;
        float weight = kernel[abs(x)] * kernel[abs(y)] * exp(-abs(center.a / near.a - 1.0) * 12.0 -
                                                                    float(x * x + y * y) * narrow);
        sum += vec4(near.rgb, 1.0) * weight;
      }
    }
    result = vec4(sum.rgb / sum.a, center.a);
  }
  imageStore(out_result, pixel, result);
}
)";

// D-next-41. The shadows where things touch, of ray_tracing.cpp's two lights (one on either side of the band): a short
// ray towards each over the view's depth. What the view shows is taken as kThick deep.
constexpr char kShade[] = R"(
layout(r16f, binding = 2) uniform writeonly image2D out_result;
const float kReach = 1.6;
const float kThick = 0.25;
const int kSteps = 20;
void main() {
  ivec2 pixel = ivec2(gl_GlobalInvocationID.xy);
  if (any(greaterThanEqual(uvec2(pixel), size))) return;
  float depth = ViewDepth(pixel), shade = 0.0;
  vec3 here = ViewPlace(pixel, depth), normal = vec3(0.0);
  // Farther away such a shadow is a few pixels wide.
  float near = 1.0 - smoothstep(25.0, 35.0, depth);
  if (depth > 0.0 && near > 0.0) normal = DepthNormal(pixel, depth);
  if (dot(normal, normal) > 0.5) {
    float noise = fract(52.9829189 * fract(dot(vec2(pixel), vec2(0.06711056, 0.00583715))));
    vec3 origin = here + normal * (0.006 + 0.002 * depth);
    for (int i = 0; i < 2; ++i) {
      vec3 light = normalize(i == 0 ? vec3(0.75, 1.0, 0.55) : vec3(-0.55, 1.0, -0.75));
      vec3 towards = vec3(dot(world[0].xyz, light), dot(world[1].xyz, light), dot(world[2].xyz, light));
      // A surface turned away from it has no light of it to lose.
      float facing = smoothstep(0.05, 0.5, dot(normal, towards));
      if (facing <= 0.0) continue;
      for (int k = 0; k < kSteps; ++k) {
        float at = pow((float(k) + noise) / float(kSteps), 1.5) * kReach;
        vec3 place = origin + towards * at;
        if (place.z <= ray.z) break;
        vec2 there = PixelOf(place);
        if (any(lessThan(there, vec2(0.0))) || any(greaterThanEqual(there, vec2(size)))) break;
        float behind = place.z - ViewDepth(ivec2(there));
        if (behind < place.z && behind > 0.008 + 0.003 * place.z && behind < kThick) {
          shade += facing * 0.5 * (1.0 - smoothstep(0.3, 1.0, at / kReach));
          break;
        }
      }
    }
  }
  imageStore(out_result, pixel, vec4(shade * near));
}
)";

// Its noise away, among pixels of about the same depth, twice; the last time what the color is multiplied by, never
// black: the game has shadows of its own, and its light is not all from above.
constexpr char kShadeBlur[] = R"(
layout(binding = 2) uniform sampler2D shades;
layout(r16f, binding = 3) uniform writeonly image2D out_result;
void main() {
  ivec2 pixel = ivec2(gl_GlobalInvocationID.xy);
  if (any(greaterThanEqual(uvec2(pixel), size))) return;
  float depth = ViewDepth(pixel), shade = 0.0;
  if (depth > 0.0) {
    const float kernel[3] = float[3](0.375, 0.25, 0.0625);
    float weights = 0.0;
    for (int y = -2; y <= 2; ++y) {
      for (int x = -2; x <= 2; ++x) {
        ivec2 at = clamp(pixel + ivec2(x, y) * int(step_size), ivec2(0), ivec2(size) - 1);
        float beside = ViewDepth(at);
        if (beside <= 0.0) continue;
        float weight = kernel[abs(x)] * kernel[abs(y)] * exp(-abs(depth / beside - 1.0) * 60.0);
        shade += texelFetch(shades, at, 0).x * weight;
        weights += weight;
      }
    }
    shade /= weights;
  }
  if (step_size == 2u) {
    if (debug == 2u && ((pixel.y >> 1) & 1) == 1) shade = 0.0;
    shade = 1.0 - min(shade * 1.25 * shadows, 0.85);
  }
  imageStore(out_result, pixel, vec4(shade));
}
)";

constexpr char kCompositeVS[] = R"(#version 450
void main() {
  vec2 uv = vec2(float((gl_VertexIndex << 1) & 2), float(gl_VertexIndex & 2));
  gl_Position = vec4(uv * vec2(2.0, -2.0) + vec2(-1.0, 1.0), 0.0, 1.0);
}
)";
constexpr char kDarkenPS[] = R"(#version 450
layout(binding = 0) uniform sampler2D result;
layout(location = 0) out vec4 color;
void main() { color = vec4(texelFetch(result, ivec2(gl_FragCoord.xy), 0).xxx, 1.0); }
)";
constexpr char kCompositePS[] = R"(#version 450
layout(binding = 0) uniform sampler2D result;
layout(location = 0) out vec4 color;
void main() { color = vec4(texelFetch(result, ivec2(gl_FragCoord.xy), 0).rgb, 1.0); }
)";

RefCntAutoPtr<IShader> CreateShader(IRenderDevice* device, SHADER_TYPE type, const std::string& source,
                                    const char* name) {
  RefCntAutoPtr<IShader> shader;
  const GlslStage stage = type == SHADER_TYPE_COMPUTE  ? GlslStage::kCompute
                          : type == SHADER_TYPE_VERTEX ? GlslStage::kVertex
                                                       : GlslStage::kPixel;
  const std::vector<uint32_t> spirv = CompileGlsl(stage, source, name);
  if (spirv.empty()) return shader;
  ShaderCreateInfo info;
  info.Desc.Name = name;
  info.Desc.ShaderType = type;
  info.Desc.UseCombinedTextureSamplers = true;
  info.ByteCode = spirv.data();
  info.ByteCodeSize = spirv.size() * sizeof(uint32_t);
  device->CreateShader(info, &shader);
  return shader;
}

void Set(IShaderResourceBinding* srb, SHADER_TYPE stage, const char* name, IDeviceObject* object) {
  if (auto* variable = srb->GetVariableByName(stage, name)) variable->Set(object);
}

RefCntAutoPtr<IPipelineState> CreateCompute(IRenderDevice* device, const std::string& source, const char* name,
                                            std::initializer_list<const char*> sampled) {
  RefCntAutoPtr<IPipelineState> pso;
  auto shader = CreateShader(device, SHADER_TYPE_COMPUTE, kCommon + source, name);
  if (!shader) return pso;
  ComputePipelineStateCreateInfo info;
  info.PSODesc.Name = name;
  info.PSODesc.PipelineType = PIPELINE_TYPE_COMPUTE;
  info.pCS = shader;
  info.PSODesc.ResourceLayout.DefaultVariableType = SHADER_RESOURCE_VARIABLE_TYPE_DYNAMIC;
  SamplerDesc point;
  point.MinFilter = point.MagFilter = point.MipFilter = FILTER_TYPE_POINT;
  std::vector<ImmutableSamplerDesc> samplers;
  for (const char* texture : sampled) samplers.push_back({SHADER_TYPE_COMPUTE, texture, point});
  info.PSODesc.ResourceLayout.ImmutableSamplers = samplers.data();
  info.PSODesc.ResourceLayout.NumImmutableSamplers = uint32_t(samplers.size());
  device->CreateComputePipelineState(info, &pso);
  return pso;
}

bool Upload(IDeviceContext* context, IBuffer* buffer, const Constants& constants) {
  void* mapped = nullptr;
  context->MapBuffer(buffer, MAP_WRITE, MAP_FLAG_DISCARD, mapped);
  if (!mapped) return false;
  std::memcpy(mapped, &constants, sizeof(constants));
  context->UnmapBuffer(buffer, MAP_WRITE);
  return true;
}

}  // namespace

bool ScreenRays::Initialize(IRenderDevice* device, bool reflections, bool shadows) {
  device_ = device;
  BufferDesc desc;
  desc.Name = "NativeXRenderer screen rays constants";
  desc.Size = sizeof(Constants);
  desc.Usage = USAGE_DYNAMIC;
  desc.BindFlags = BIND_UNIFORM_BUFFER;
  desc.CPUAccessFlags = CPU_ACCESS_WRITE;
  device->CreateBuffer(desc, nullptr, &constants_);
  if (!constants_) return false;
  auto make = [&](Pass& pass, const std::string& source, const char* name, std::initializer_list<const char*> sampled) {
    pass.pso = CreateCompute(device, source, name, sampled);
    if (!pass.pso) return;
    pass.pso->CreateShaderResourceBinding(&pass.srb, true);
    if (pass.srb) Set(pass.srb, SHADER_TYPE_COMPUTE, "ScreenRayConstants", constants_);
  };
  const std::string depth = kDepth;
  if (reflections) {
    make(trace_, depth + kTrace, "NativeXRenderer screen reflections", {"scene_depth", "scene_color"});
    make(blur_, kBlur, "NativeXRenderer screen reflections' filter", {"reflection", "spreads"});
  }
  if (shadows) {
    make(shade_, depth + kShade, "NativeXRenderer screen shadows", {"scene_depth"});
    make(shade_blur_, depth + kShadeBlur, "NativeXRenderer screen shadows' filter", {"scene_depth", "shades"});
  }
  if ((reflections && !reflects()) || (shadows && !shades())) {
    REXLOG_ERROR("[native_x_renderer] the reflections or the shadows from the view alone could not be set up: off");
  }
  if (reflects()) {
    REXLOG_INFO("[native_x_renderer] the main 3D view's floor reflects what the view shows, without ray tracing "
                "(D-next-40)");
  }
  if (shades()) {
    REXLOG_INFO("[native_x_renderer] shadows where things touch in the main 3D view, without ray tracing (D-next-41)");
  }
  return active();
}

ScreenRays::Pass* ScreenRays::CompositePass(TEXTURE_FORMAT format, Blend how) {
  auto [it, added] = composite_.try_emplace(std::make_pair(format, how));
  Pass& pass = it->second;
  if (!added) return pass.srb ? &pass : nullptr;
  auto vs = CreateShader(device_, SHADER_TYPE_VERTEX, kCompositeVS, "NativeXRenderer screen rays VS");
  auto ps = CreateShader(device_, SHADER_TYPE_PIXEL, how == Blend::kMultiply ? kDarkenPS : kCompositePS,
                         "NativeXRenderer screen rays PS");
  if (!vs || !ps) return nullptr;
  GraphicsPipelineStateCreateInfo info;
  info.PSODesc.Name = "NativeXRenderer screen rays applied";
  info.PSODesc.PipelineType = PIPELINE_TYPE_GRAPHICS;
  info.GraphicsPipeline.NumRenderTargets = 1;
  info.GraphicsPipeline.RTVFormats[0] = format;
  info.GraphicsPipeline.PrimitiveTopology = PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
  info.GraphicsPipeline.RasterizerDesc.CullMode = CULL_MODE_NONE;
  info.GraphicsPipeline.DepthStencilDesc.DepthEnable = False;
  if (how != Blend::kReplace) {
    // A screen blend for the light, as the ray traced one's.
    RenderTargetBlendDesc& blend = info.GraphicsPipeline.BlendDesc.RenderTargets[0];
    blend.BlendEnable = True;
    blend.SrcBlend = how == Blend::kAdd ? BLEND_FACTOR_INV_DEST_COLOR : BLEND_FACTOR_ZERO;
    blend.DestBlend = how == Blend::kAdd ? BLEND_FACTOR_ONE : BLEND_FACTOR_SRC_COLOR;
    blend.SrcBlendAlpha = BLEND_FACTOR_ZERO;
    blend.DestBlendAlpha = BLEND_FACTOR_ONE;
  }
  info.pVS = vs;
  info.pPS = ps;
  SamplerDesc point;
  point.MinFilter = point.MagFilter = point.MipFilter = FILTER_TYPE_POINT;
  const ImmutableSamplerDesc sampler{SHADER_TYPE_PIXEL, "result", point};
  info.PSODesc.ResourceLayout.DefaultVariableType = SHADER_RESOURCE_VARIABLE_TYPE_DYNAMIC;
  info.PSODesc.ResourceLayout.ImmutableSamplers = &sampler;
  info.PSODesc.ResourceLayout.NumImmutableSamplers = 1;
  device_->CreateGraphicsPipelineState(info, &pass.pso);
  if (pass.pso) pass.pso->CreateShaderResourceBinding(&pass.srb, true);
  return pass.srb ? &pass : nullptr;
}

void ScreenRays::Composite(IDeviceContext* context, Pass& pass, ITextureView* color, ITexture* result) {
  const TextureDesc& target = color->GetTexture()->GetDesc();
  context->SetRenderTargets(1, &color, nullptr, RESOURCE_STATE_TRANSITION_MODE_TRANSITION);
  Viewport viewport;
  viewport.Width = float(target.Width);
  viewport.Height = float(target.Height);
  viewport.MaxDepth = 1.0f;
  context->SetViewports(1, &viewport, 0, 0);
  Set(pass.srb, SHADER_TYPE_PIXEL, "result", result->GetDefaultView(TEXTURE_VIEW_SHADER_RESOURCE));
  context->SetPipelineState(pass.pso);
  context->CommitShaderResources(pass.srb, RESOURCE_STATE_TRANSITION_MODE_TRANSITION);
  DrawAttribs draw;
  draw.NumVertices = 3;
  context->Draw(draw);
  context->SetRenderTargets(0, nullptr, nullptr, RESOURCE_STATE_TRANSITION_MODE_NONE);
}

bool ScreenRays::ResultTexture(RefCntAutoPtr<ITexture>& texture, const char* name, uint32_t width, uint32_t height,
                               TEXTURE_FORMAT format) {
  if (texture && texture->GetDesc().Width == width && texture->GetDesc().Height == height) return true;
  texture.Release();
  TextureDesc desc;
  desc.Name = name;
  desc.Type = RESOURCE_DIM_TEX_2D;
  desc.Width = width;
  desc.Height = height;
  desc.Format = format;
  desc.BindFlags = BIND_SHADER_RESOURCE | BIND_UNORDERED_ACCESS;
  device_->CreateTexture(desc, nullptr, &texture);
  return texture != nullptr;
}

void ScreenRays::Draw(IDeviceContext* context, ITextureView* color, ITextureView* color_srv, ITextureView* depth,
                      const AmbientOcclusion::Camera& camera, float z_min, float z_max, const WorldVote::Matrix& world,
                      float strength, float shadows, Debug debug) {
  if (!color || !color_srv || !depth) return;
  const bool alone = debug == Debug::kAlone;
  const bool shade = shadows > 0.0f && shades(), reflect = strength > 0.0f && reflects();
  const TEXTURE_FORMAT format = color->GetDesc().Format;
  Pass* darken = shade ? CompositePass(format, Blend::kMultiply) : nullptr;
  Pass* add = reflect ? CompositePass(format, alone ? Blend::kReplace : Blend::kAdd) : nullptr;
  const TextureDesc& target = color->GetTexture()->GetDesc();
  Constants constants{};
  constants.ray[0] = camera.tan_half_fov_x;
  constants.ray[1] = camera.tan_half_fov_y;
  constants.ray[2] = camera.near_plane;
  constants.ray[3] = std::min(camera.far_plane, 1e6f);
  constants.depth_unpack[0] = camera.linearize_mul;
  constants.depth_unpack[1] = camera.linearize_add;
  constants.depth_unpack[2] = z_min;
  constants.depth_unpack[3] = z_max != z_min ? 1.0f / (z_max - z_min) : 1.0f;
  std::memcpy(constants.world, world.data(), sizeof(constants.world));
  constants.size[0] = target.Width;
  constants.size[1] = target.Height;
  constants.debug = uint32_t(debug);
  constants.strength = strength;
  constants.shadows = shadows;
  // A pass over the view into `out`; each step with its own constants.
  auto run = [&](Pass& pass, ITexture* out, uint32_t step) {
    constants.step = step;
    if (!Upload(context, constants_, constants)) return;
    Set(pass.srb, SHADER_TYPE_COMPUTE, "out_result", out->GetDefaultView(TEXTURE_VIEW_UNORDERED_ACCESS));
    context->SetPipelineState(pass.pso);
    context->CommitShaderResources(pass.srb, RESOURCE_STATE_TRANSITION_MODE_TRANSITION);
    context->DispatchCompute(DispatchComputeAttribs((target.Width + 7) / 8, (target.Height + 7) / 8, 1));
  };
  context->SetRenderTargets(0, nullptr, nullptr, RESOURCE_STATE_TRANSITION_MODE_NONE);

  // Before what the floor mirrors is added: that light is not the lamps'.
  if (darken && std::all_of(shades_.begin(), shades_.end(), [&](auto& texture) {
        return ResultTexture(texture, "NativeXRenderer screen shadows", target.Width, target.Height,
                             TEX_FORMAT_R16_FLOAT);
      })) {
    Set(shade_.srb, SHADER_TYPE_COMPUTE, "scene_depth", depth);
    run(shade_, shades_[0], 0);
    Set(shade_blur_.srb, SHADER_TYPE_COMPUTE, "scene_depth", depth);
    for (uint32_t pass = 0; pass < 2; ++pass) {
      Set(shade_blur_.srb, SHADER_TYPE_COMPUTE, "shades",
          shades_[pass]->GetDefaultView(TEXTURE_VIEW_SHADER_RESOURCE));
      run(shade_blur_, shades_[1 - pass], pass + 1);
    }
    Composite(context, *darken, color, shades_[0]);
  }
  if (add && std::all_of(results_.begin(), results_.end(), [&](auto& texture) {
        return ResultTexture(texture, "NativeXRenderer screen reflections", target.Width, target.Height,
                             TEX_FORMAT_RGBA16_FLOAT);
      }) &&
      ResultTexture(spread_, "NativeXRenderer screen reflections spread", target.Width, target.Height,
                    TEX_FORMAT_R16_FLOAT)) {
    Set(trace_.srb, SHADER_TYPE_COMPUTE, "scene_depth", depth);
    Set(trace_.srb, SHADER_TYPE_COMPUTE, "scene_color", color_srv);
    Set(trace_.srb, SHADER_TYPE_COMPUTE, "out_spread", spread_->GetDefaultView(TEXTURE_VIEW_UNORDERED_ACCESS));
    run(trace_, results_[0], 0);
    Set(blur_.srb, SHADER_TYPE_COMPUTE, "spreads", spread_->GetDefaultView(TEXTURE_VIEW_SHADER_RESOURCE));
    for (uint32_t pass = 0; pass < 3; ++pass) {
      Set(blur_.srb, SHADER_TYPE_COMPUTE, "reflection",
          results_[pass % 2]->GetDefaultView(TEXTURE_VIEW_SHADER_RESOURCE));
      run(blur_, results_[1 - pass % 2], 1u << pass);
    }
    Composite(context, *add, color, results_[1]);
  }
}

}  // namespace native_x_renderer
