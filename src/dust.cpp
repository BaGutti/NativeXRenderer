// NativeXRenderer - see dust.h.

#include "dust.h"

#include "glsl.h"

#include <rex/logging/log_category.h>

#include <algorithm>
#include <cstring>
#include <initializer_list>
#include <vector>

namespace native_x_renderer {

using namespace Diligent;

namespace {

constexpr uint32_t kMotes = 16384;  // a multiple of kPlace's group

// As the block kPlace declares.
struct Constants {
  float ray[4];           // tangents of the half fields of view, near plane, far plane
  float depth_unpack[4];  // as the ambient occlusion's
  float world[3][4];      // the world's space to view space
  float size[2], strength, seconds;
};

constexpr char kPlace[] = R"(#version 450
layout(local_size_x = 64) in;
layout(std140, binding = 0) uniform DustConstants {
  vec4 ray, depth_unpack, world[3];
  vec2 size;
  float strength, seconds;
};
layout(binding = 1) uniform sampler2D scene_color;
layout(binding = 2) uniform sampler2D scene_depth;
struct Mote {
  vec4 place;  // clip x and y, the half sizes in clip space
  vec4 light;
};
layout(std430, binding = 3) buffer Motes { Mote motes[]; };

// The motes repeat in boxes of this many units (meters) a side; the camera sees the one around it.
const float kBox = 14.0;

vec3 Random(uint seed) {
  uvec3 v = uvec3(seed, seed ^ 0x9e3779b9u, seed * 0x85ebca6bu) * 1664525u + 1013904223u;
  v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
  v ^= v >> 16u;
  v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
  return vec3(v >> 8u) / 16777216.0;
}

vec3 View(vec2 uv) {
  return min(texelFetch(scene_color, ivec2(clamp(uv, vec2(0.0), vec2(0.9999)) * size), 0).rgb, vec3(1.0));
}

void main() {
  const uint i = gl_GlobalInvocationID.x;
  motes[i].place = motes[i].light = vec4(0.0);
  vec3 start = Random(i * 2u), own = Random(i * 2u + 1u);
  // A slow draft, which sinks a little, and each mote's own wander.
  vec3 place = start * kBox + vec3(0.05, -0.02, 0.03) * seconds * (0.5 + own.x) +
               0.12 * sin(seconds * (0.15 + 0.35 * own) + 6.2832 * start.yzx);
  mat3 rotation = transpose(mat3(world[0].xyz, world[1].xyz, world[2].xyz));
  vec3 move = vec3(world[0].w, world[1].w, world[2].w);
  vec3 camera = -transpose(rotation) * move;
  vec3 away = (fract((place - camera) / kBox + 0.5) - 0.5) * kBox;
  vec3 view = rotation * away;
  if (view.z < 0.6) return;
  vec2 clip = view.xy / (view.z * ray.xy);
  if (any(greaterThan(abs(clip), vec2(1.02)))) return;
  vec2 uv = clip * vec2(0.5, -0.5) + 0.5;
  ivec2 pixel = ivec2(clamp(uv, vec2(0.0), vec2(0.9999)) * size);
  float d = (texelFetch(scene_depth, pixel, 0).x - depth_unpack.z) * depth_unpack.w;
  float scene = depth_unpack.x / (depth_unpack.y - d);
  if (scene <= 0.0) scene = 1e6;
  float shown = smoothstep(0.0, 0.25, scene - view.z);
  shown *= smoothstep(0.6, 2.0, view.z) * (1.0 - smoothstep(0.35 * kBox, 0.5 * kBox, length(away)));
  if (shown <= 0.0) return;

  // The light in the air here: the view's around it, near and wide.
  vec3 light = vec3(0.0);
  vec2 aspect = vec2(size.y / size.x, 1.0);
  for (int tap = 0; tap < 12; ++tap) {
    float turn = 2.39996 * float(tap);
    light += View(uv + aspect * vec2(cos(turn), sin(turn)) * (0.008 + 0.0065 * float(tap)));
  }
  light /= 12.0;
  light = max(light - 0.04, 0.0);

  // Its size in pixels; below one it dims instead of shrinking. What is close is out of focus: wider and fainter.
  float radius = mix(0.005, 0.011, own.y * own.y) * size.y / (2.0 * ray.y * view.z);
  radius = min(radius, 0.0026 * size.y);  // a long lens would make balls of them
  float blur = 0.003 * size.y * max(1.0 / view.z - 0.45, 0.0);
  float wide = max(sqrt(radius * radius + blur * blur), 1.5);
  float covered = min((radius * radius) / (wide * wide) * 2.0, 1.0);
  float glint = 0.65 + 0.35 * sin(seconds * (0.6 + 1.8 * own.z) + 6.2832 * own.x);
  vec3 left = 1.0 - View(uv);  // what the pixel has left below 1, so nothing burns out
  motes[i].place = vec4(clip, wide / size * 2.0);
  motes[i].light = vec4(light * left * (5.0 * strength * shown * covered * glint), 1.0);
}
)";

constexpr char kDrawVS[] = R"(#version 450
struct Mote { vec4 place; vec4 light; };
layout(std430, binding = 0) readonly buffer Motes { Mote motes[]; };
layout(location = 0) out vec2 corner;
layout(location = 1) flat out vec3 light;
void main() {
  Mote mote = motes[gl_InstanceIndex];
  corner = vec2(gl_VertexIndex & 1, gl_VertexIndex >> 1) * 2.0 - 1.0;
  light = mote.light.rgb;
  gl_Position = vec4(mote.place.xy + corner * mote.place.zw, 0.0, 1.0);
}
)";

constexpr char kDrawPS[] = R"(#version 450
layout(location = 0) in vec2 corner;
layout(location = 1) flat in vec3 light;
layout(location = 0) out vec4 color;
void main() {
  float inside = max(1.0 - dot(corner, corner), 0.0);
  color = vec4(light * inside * inside * 1.3, 0.0);
}
)";

// Half of what the view's color is multiplied by, at the size of the surfaces' copy.
constexpr char kSmoke[] = R"(#version 450
layout(local_size_x = 8, local_size_y = 8) in;
layout(std140, binding = 0) uniform DustConstants {
  vec4 ray, depth_unpack, world[3];
  vec2 size;
  float strength, seconds;
};
layout(binding = 1) uniform sampler2D scene_color;
layout(binding = 2) uniform sampler2D scene_depth;
layout(binding = 3) uniform sampler2D surface_color;
layout(binding = 4) uniform sampler2D surface_depth;
layout(binding = 5, rgba16f) uniform writeonly image2D out_change;

float Hash(ivec3 p) {
  uvec3 v = uvec3(p) * uvec3(1597334673u, 3812015801u, 2798796415u);
  uint h = (v.x ^ v.y ^ v.z) * 1597334673u;
  return float((h ^ (h >> 16u)) & 0xffffu) / 65535.0;
}
float Noise(vec3 p) {
  ivec3 i = ivec3(floor(p));
  vec3 f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  vec4 near = vec4(Hash(i), Hash(i + ivec3(1, 0, 0)), Hash(i + ivec3(0, 1, 0)), Hash(i + ivec3(1, 1, 0)));
  vec4 far = vec4(Hash(i + ivec3(0, 0, 1)), Hash(i + ivec3(1, 0, 1)), Hash(i + ivec3(0, 1, 1)),
                  Hash(i + ivec3(1, 1, 1)));
  vec4 z = mix(near, far, f.z);
  vec2 y = mix(z.xy, z.zw, f.y);
  return mix(y.x, y.y, f.x);
}

void main() {
  ivec2 pixel = ivec2(gl_GlobalInvocationID.xy), work = textureSize(surface_color, 0), whole = ivec2(size);
  if (any(greaterThanEqual(pixel, work))) return;
  imageStore(out_change, pixel, vec4(0.5));
  // The same pixels the copy took: its 2x2 at half the view's size, or one.
  const int wide = work.x < whole.x ? 2 : 1;
  vec3 color = vec3(0.0);
  float raw = 0.0, first = 0.0;
  for (int i = 0; i < wide * wide; ++i) {
    ivec2 at = min(pixel * wide + ivec2(i & 1, i >> 1), whole - 1);
    float d = texelFetch(scene_depth, at, 0).x;
    color += texelFetch(scene_color, at, 0).rgb;
    raw += d;
    if (i == 0) first = d;
  }
  color /= float(wide * wide);
  if (abs(raw - texelFetch(surface_depth, pixel, 0).x) > 1e-6) return;  // a surface drawn after its light
  vec3 beam = max(color - texelFetch(surface_color, pixel, 0).rgb, 0.0);
  float lit = max(beam.r, max(beam.g, beam.b));
  if (lit < 0.01) return;

  float scene = depth_unpack.x / (depth_unpack.y - (first - depth_unpack.z) * depth_unpack.w);
  if (scene <= 0.0) scene = 1e6;
  mat3 rotation = transpose(mat3(world[0].xyz, world[1].xyz, world[2].xyz));
  vec3 move = vec3(world[0].w, world[1].w, world[2].w);
  vec3 camera = -transpose(rotation) * move;
  vec2 clip = ((vec2(pixel) + 0.5) / vec2(work)) * vec2(2.0, -2.0) + vec2(-1.0, 1.0);
  vec3 along = transpose(rotation) * vec3(clip * ray.xy, 1.0);
  vec3 rise = vec3(0.10, -0.22, 0.06) * seconds;
  // Where on the way to the surface the light is, is not known: the smoke of all of it.
  float smoke = 0.0, weights = 0.0;
  float at = 2.0;
  for (int i = 0; i < 6; ++i) {
    float weight = i == 0 ? 1.0 : smoothstep(0.0, 0.3 * at, scene - at);
    if (weight > 0.0) {
      // Larger shapes farther away, as fine ones would be grain there; the same at each step, so they stay in place.
      vec3 place = (camera + along * at + rise) * min(1.0, 5.0 / at);
      float bend = Noise(place * 0.35 + 17.0);
      float thick = 0.65 * Noise(place * 0.7 + bend * 2.0) + 0.35 * Noise(place * 1.7 - bend * 2.0 + rise);
      smoke += weight * thick;
      weights += weight;
    }
    at *= 1.6;
  }
  smoke /= weights;
  // The mean of several is near the middle: spread again, 0 to 2, so that the light is as much as before.
  float thick = 1.0 + clamp((smoke - 0.5) * 4.0 * sqrt(weights), -1.0, 1.0);
  // What is as bright as a screen or a lamp is no smoke's.
  float share = strength * (1.0 - smoothstep(0.6, 0.95, lit));
  vec3 changed = max(color + beam * (thick - 1.0) * share, 0.0);
  imageStore(out_change, pixel, vec4(clamp(changed / max(color, vec3(1e-3)), 0.0, 2.0) * 0.5, 1.0));
}
)";

constexpr char kApplyVS[] = R"(#version 450
layout(location = 0) out vec2 uv;
void main() {
  uv = vec2(float((gl_VertexIndex << 1) & 2), float(gl_VertexIndex & 2));
  gl_Position = vec4(uv * vec2(2.0, -2.0) + vec2(-1.0, 1.0), 0.0, 1.0);
}
)";
constexpr char kApplyPS[] = R"(#version 450
layout(binding = 0) uniform sampler2D change;
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 color;
void main() { color = vec4(texture(change, uv).rgb, 1.0); }
)";

RefCntAutoPtr<IShader> CreateShader(IRenderDevice* device, SHADER_TYPE type, const char* source, const char* name) {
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

RefCntAutoPtr<IBuffer> CreateConstants(IRenderDevice* device, const char* name) {
  BufferDesc desc;
  desc.Name = name;
  desc.Size = sizeof(Constants);
  desc.Usage = USAGE_DYNAMIC;
  desc.BindFlags = BIND_UNIFORM_BUFFER;
  desc.CPUAccessFlags = CPU_ACCESS_WRITE;
  RefCntAutoPtr<IBuffer> buffer;
  device->CreateBuffer(desc, nullptr, &buffer);
  return buffer;
}

// A compute pipeline that reads `sampled` without filtering, all its resources changed at will.
RefCntAutoPtr<IPipelineState> CreateCompute(IRenderDevice* device, const char* source, const char* name,
                                            std::initializer_list<const char*> sampled) {
  RefCntAutoPtr<IPipelineState> pso;
  auto shader = CreateShader(device, SHADER_TYPE_COMPUTE, source, name);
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

bool Upload(IDeviceContext* context, IBuffer* buffer, const TextureDesc& target, const AmbientOcclusion::Camera& camera,
            float z_min, float z_max, const WorldVote::Matrix& world, float strength, float seconds) {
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
  constants.size[0] = float(target.Width);
  constants.size[1] = float(target.Height);
  constants.strength = strength;
  constants.seconds = seconds;
  void* mapped = nullptr;
  context->MapBuffer(buffer, MAP_WRITE, MAP_FLAG_DISCARD, mapped);
  if (!mapped) return false;
  std::memcpy(mapped, &constants, sizeof(constants));
  context->UnmapBuffer(buffer, MAP_WRITE);
  return true;
}

// The whole of `color` bound to draw on.
void BindTarget(IDeviceContext* context, ITextureView* color) {
  const TextureDesc& target = color->GetTexture()->GetDesc();
  context->SetRenderTargets(1, &color, nullptr, RESOURCE_STATE_TRANSITION_MODE_TRANSITION);
  Viewport viewport;
  viewport.Width = float(target.Width);
  viewport.Height = float(target.Height);
  viewport.MaxDepth = 1.0f;
  context->SetViewports(1, &viewport, 0, 0);
}

}  // namespace

bool Dust::Initialize(IRenderDevice* device) {
  device_ = device;
  constants_ = CreateConstants(device, "NativeXRenderer dust constants");
  BufferDesc desc;
  desc.Name = "NativeXRenderer dust";
  desc.Size = uint64_t(kMotes) * 32;
  desc.BindFlags = BIND_SHADER_RESOURCE | BIND_UNORDERED_ACCESS;
  desc.Mode = BUFFER_MODE_RAW;
  device->CreateBuffer(desc, nullptr, &motes_);
  place_ = CreateCompute(device, kPlace, "NativeXRenderer dust placed", {"scene_color", "scene_depth"});
  if (constants_ && motes_ && place_) place_->CreateShaderResourceBinding(&place_srb_, true);
  if (!active()) {
    REXLOG_ERROR("[native_x_renderer] the dust could not be set up: off");
    return false;
  }
  Set(place_srb_, SHADER_TYPE_COMPUTE, "DustConstants", constants_);
  Set(place_srb_, SHADER_TYPE_COMPUTE, "Motes", motes_->GetDefaultView(BUFFER_VIEW_UNORDERED_ACCESS));
  REXLOG_INFO("[native_x_renderer] dust in the main 3D view's lights (D-next-25)");
  return true;
}

Dust::Pass* Dust::DrawPass(TEXTURE_FORMAT format) {
  auto [it, added] = draw_.try_emplace(format);
  Pass& pass = it->second;
  if (!added) return pass.srb ? &pass : nullptr;
  auto vs = CreateShader(device_, SHADER_TYPE_VERTEX, kDrawVS, "NativeXRenderer dust VS");
  auto ps = CreateShader(device_, SHADER_TYPE_PIXEL, kDrawPS, "NativeXRenderer dust PS");
  if (!vs || !ps) return nullptr;
  GraphicsPipelineStateCreateInfo info;
  info.PSODesc.Name = "NativeXRenderer dust";
  info.PSODesc.PipelineType = PIPELINE_TYPE_GRAPHICS;
  info.GraphicsPipeline.NumRenderTargets = 1;
  info.GraphicsPipeline.RTVFormats[0] = format;
  info.GraphicsPipeline.PrimitiveTopology = PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
  info.GraphicsPipeline.RasterizerDesc.CullMode = CULL_MODE_NONE;
  info.GraphicsPipeline.DepthStencilDesc.DepthEnable = False;
  RenderTargetBlendDesc& blend = info.GraphicsPipeline.BlendDesc.RenderTargets[0];
  blend.BlendEnable = True;
  blend.SrcBlend = blend.DestBlend = BLEND_FACTOR_ONE;
  blend.SrcBlendAlpha = BLEND_FACTOR_ZERO;
  blend.DestBlendAlpha = BLEND_FACTOR_ONE;
  info.pVS = vs;
  info.pPS = ps;
  info.PSODesc.ResourceLayout.DefaultVariableType = SHADER_RESOURCE_VARIABLE_TYPE_MUTABLE;
  device_->CreateGraphicsPipelineState(info, &pass.pso);
  if (pass.pso) pass.pso->CreateShaderResourceBinding(&pass.srb, true);
  if (!pass.srb) return nullptr;
  Set(pass.srb, SHADER_TYPE_VERTEX, "Motes", motes_->GetDefaultView(BUFFER_VIEW_SHADER_RESOURCE));
  return &pass;
}

void Dust::Draw(IDeviceContext* context, ITextureView* color, ITextureView* color_srv, ITextureView* depth,
                const AmbientOcclusion::Camera& camera, float z_min, float z_max, const WorldVote::Matrix& world,
                float strength, float seconds) {
  if (!active() || !color || !color_srv || !depth) return;
  Pass* draw_pass = DrawPass(color->GetDesc().Format);
  if (!draw_pass) return;
  if (!Upload(context, constants_, color->GetTexture()->GetDesc(), camera, z_min, z_max, world, strength, seconds)) {
    return;
  }
  context->SetRenderTargets(0, nullptr, nullptr, RESOURCE_STATE_TRANSITION_MODE_NONE);
  Set(place_srb_, SHADER_TYPE_COMPUTE, "scene_color", color_srv);
  Set(place_srb_, SHADER_TYPE_COMPUTE, "scene_depth", depth);
  context->SetPipelineState(place_);
  context->CommitShaderResources(place_srb_, RESOURCE_STATE_TRANSITION_MODE_TRANSITION);
  context->DispatchCompute(DispatchComputeAttribs(kMotes / 64, 1, 1));

  BindTarget(context, color);
  context->SetPipelineState(draw_pass->pso);
  context->CommitShaderResources(draw_pass->srb, RESOURCE_STATE_TRANSITION_MODE_TRANSITION);
  DrawAttribs draw;
  draw.NumVertices = 4;
  draw.NumInstances = kMotes;
  context->Draw(draw);
  context->SetRenderTargets(0, nullptr, nullptr, RESOURCE_STATE_TRANSITION_MODE_NONE);
}

bool Smoke::Initialize(IRenderDevice* device) {
  device_ = device;
  constants_ = CreateConstants(device, "NativeXRenderer smoke constants");
  pso_ = CreateCompute(device, kSmoke, "NativeXRenderer smoke",
                       {"scene_color", "scene_depth", "surface_color", "surface_depth"});
  if (constants_ && pso_) pso_->CreateShaderResourceBinding(&srb_, true);
  if (!active()) {
    REXLOG_ERROR("[native_x_renderer] the smoke could not be set up: off");
    return false;
  }
  Set(srb_, SHADER_TYPE_COMPUTE, "DustConstants", constants_);
  REXLOG_INFO("[native_x_renderer] smoke in the main 3D view's light beams (D-next-26)");
  return true;
}

Smoke::Pass* Smoke::ApplyPass(TEXTURE_FORMAT format) {
  auto [it, added] = apply_.try_emplace(format);
  Pass& pass = it->second;
  if (!added) return pass.srb ? &pass : nullptr;
  auto vs = CreateShader(device_, SHADER_TYPE_VERTEX, kApplyVS, "NativeXRenderer smoke VS");
  auto ps = CreateShader(device_, SHADER_TYPE_PIXEL, kApplyPS, "NativeXRenderer smoke PS");
  if (!vs || !ps) return nullptr;
  GraphicsPipelineStateCreateInfo info;
  info.PSODesc.Name = "NativeXRenderer smoke applied";
  info.PSODesc.PipelineType = PIPELINE_TYPE_GRAPHICS;
  info.GraphicsPipeline.NumRenderTargets = 1;
  info.GraphicsPipeline.RTVFormats[0] = format;
  info.GraphicsPipeline.PrimitiveTopology = PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
  info.GraphicsPipeline.RasterizerDesc.CullMode = CULL_MODE_NONE;
  info.GraphicsPipeline.DepthStencilDesc.DepthEnable = False;
  // The color times twice the change: 0 to 2.
  RenderTargetBlendDesc& blend = info.GraphicsPipeline.BlendDesc.RenderTargets[0];
  blend.BlendEnable = True;
  blend.SrcBlend = BLEND_FACTOR_DEST_COLOR;
  blend.DestBlend = BLEND_FACTOR_SRC_COLOR;
  blend.SrcBlendAlpha = BLEND_FACTOR_ZERO;
  blend.DestBlendAlpha = BLEND_FACTOR_ONE;
  info.pVS = vs;
  info.pPS = ps;
  SamplerDesc linear;
  linear.AddressU = linear.AddressV = linear.AddressW = TEXTURE_ADDRESS_CLAMP;
  const ImmutableSamplerDesc sampler{SHADER_TYPE_PIXEL, "change", linear};
  info.PSODesc.ResourceLayout.DefaultVariableType = SHADER_RESOURCE_VARIABLE_TYPE_DYNAMIC;
  info.PSODesc.ResourceLayout.ImmutableSamplers = &sampler;
  info.PSODesc.ResourceLayout.NumImmutableSamplers = 1;
  device_->CreateGraphicsPipelineState(info, &pass.pso);
  if (pass.pso) pass.pso->CreateShaderResourceBinding(&pass.srb, true);
  return pass.srb ? &pass : nullptr;
}

void Smoke::Draw(IDeviceContext* context, ITextureView* color, ITextureView* color_srv, ITextureView* depth,
                 const AmbientOcclusion::Targets& surfaces, const AmbientOcclusion::Camera& camera, float z_min,
                 float z_max, const WorldVote::Matrix& world, float strength, float seconds) {
  if (!active() || !color || !color_srv || !depth || !surfaces.surface_color || !surfaces.surface_depth) return;
  Pass* apply = ApplyPass(color->GetDesc().Format);
  if (!apply) return;
  if (!change_ || change_->GetDesc().Width != surfaces.work_width ||
      change_->GetDesc().Height != surfaces.work_height) {
    change_.Release();
    TextureDesc desc;
    desc.Name = "NativeXRenderer smoke";
    desc.Type = RESOURCE_DIM_TEX_2D;
    desc.Width = surfaces.work_width;
    desc.Height = surfaces.work_height;
    desc.Format = TEX_FORMAT_RGBA16_FLOAT;
    desc.BindFlags = BIND_SHADER_RESOURCE | BIND_UNORDERED_ACCESS;
    device_->CreateTexture(desc, nullptr, &change_);
    if (!change_) return;
  }
  if (!Upload(context, constants_, color->GetTexture()->GetDesc(), camera, z_min, z_max, world, strength, seconds)) {
    return;
  }
  context->SetRenderTargets(0, nullptr, nullptr, RESOURCE_STATE_TRANSITION_MODE_NONE);
  Set(srb_, SHADER_TYPE_COMPUTE, "scene_color", color_srv);
  Set(srb_, SHADER_TYPE_COMPUTE, "scene_depth", depth);
  Set(srb_, SHADER_TYPE_COMPUTE, "surface_color", surfaces.surface_color->GetDefaultView(TEXTURE_VIEW_SHADER_RESOURCE));
  Set(srb_, SHADER_TYPE_COMPUTE, "surface_depth", surfaces.surface_depth->GetDefaultView(TEXTURE_VIEW_SHADER_RESOURCE));
  Set(srb_, SHADER_TYPE_COMPUTE, "out_change", change_->GetDefaultView(TEXTURE_VIEW_UNORDERED_ACCESS));
  context->SetPipelineState(pso_);
  context->CommitShaderResources(srb_, RESOURCE_STATE_TRANSITION_MODE_TRANSITION);
  context->DispatchCompute(DispatchComputeAttribs((surfaces.work_width + 7) / 8, (surfaces.work_height + 7) / 8, 1));

  BindTarget(context, color);
  Set(apply->srb, SHADER_TYPE_PIXEL, "change", change_->GetDefaultView(TEXTURE_VIEW_SHADER_RESOURCE));
  context->SetPipelineState(apply->pso);
  context->CommitShaderResources(apply->srb, RESOURCE_STATE_TRANSITION_MODE_TRANSITION);
  DrawAttribs draw;
  draw.NumVertices = 3;
  context->Draw(draw);
  context->SetRenderTargets(0, nullptr, nullptr, RESOURCE_STATE_TRANSITION_MODE_NONE);
}

}  // namespace native_x_renderer
