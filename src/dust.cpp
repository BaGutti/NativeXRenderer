// NativeXRenderer - see dust.h.

#include "dust.h"

#include "glsl.h"

#include <rex/logging/log_category.h>

#include <algorithm>
#include <cstring>
#include <string>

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

}  // namespace

bool Dust::Initialize(IRenderDevice* device) {
  device_ = device;
  BufferDesc desc;
  desc.Name = "NativeXRenderer dust constants";
  desc.Size = sizeof(Constants);
  desc.Usage = USAGE_DYNAMIC;
  desc.BindFlags = BIND_UNIFORM_BUFFER;
  desc.CPUAccessFlags = CPU_ACCESS_WRITE;
  device->CreateBuffer(desc, nullptr, &constants_);
  desc = {};
  desc.Name = "NativeXRenderer dust";
  desc.Size = uint64_t(kMotes) * 32;
  desc.BindFlags = BIND_SHADER_RESOURCE | BIND_UNORDERED_ACCESS;
  desc.Mode = BUFFER_MODE_RAW;
  device->CreateBuffer(desc, nullptr, &motes_);
  auto shader = CreateShader(device, SHADER_TYPE_COMPUTE, kPlace, "NativeXRenderer dust placed");
  if (constants_ && motes_ && shader) {
    ComputePipelineStateCreateInfo info;
    info.PSODesc.Name = "NativeXRenderer dust placed";
    info.PSODesc.PipelineType = PIPELINE_TYPE_COMPUTE;
    info.pCS = shader;
    info.PSODesc.ResourceLayout.DefaultVariableType = SHADER_RESOURCE_VARIABLE_TYPE_DYNAMIC;
    SamplerDesc point;
    point.MinFilter = point.MagFilter = point.MipFilter = FILTER_TYPE_POINT;
    const ImmutableSamplerDesc samplers[] = {{SHADER_TYPE_COMPUTE, "scene_color", point},
                                             {SHADER_TYPE_COMPUTE, "scene_depth", point}};
    info.PSODesc.ResourceLayout.ImmutableSamplers = samplers;
    info.PSODesc.ResourceLayout.NumImmutableSamplers = 2;
    device->CreateComputePipelineState(info, &place_);
    if (place_) place_->CreateShaderResourceBinding(&place_srb_, true);
  }
  if (!active()) {
    REXLOG_ERROR("[native_x_renderer] the dust could not be set up: off");
    return false;
  }
  Set(place_srb_, SHADER_TYPE_COMPUTE, "DustConstants", constants_);
  Set(place_srb_, SHADER_TYPE_COMPUTE, "Motes", motes_->GetDefaultView(BUFFER_VIEW_UNORDERED_ACCESS));
  REXLOG_INFO("[native_x_renderer] dust in the main 3D view's lights (D-next-22)");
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
  constants.size[0] = float(target.Width);
  constants.size[1] = float(target.Height);
  constants.strength = strength;
  constants.seconds = seconds;
  void* mapped = nullptr;
  context->MapBuffer(constants_, MAP_WRITE, MAP_FLAG_DISCARD, mapped);
  if (!mapped) return;
  std::memcpy(mapped, &constants, sizeof(constants));
  context->UnmapBuffer(constants_, MAP_WRITE);

  context->SetRenderTargets(0, nullptr, nullptr, RESOURCE_STATE_TRANSITION_MODE_NONE);
  Set(place_srb_, SHADER_TYPE_COMPUTE, "scene_color", color_srv);
  Set(place_srb_, SHADER_TYPE_COMPUTE, "scene_depth", depth);
  context->SetPipelineState(place_);
  context->CommitShaderResources(place_srb_, RESOURCE_STATE_TRANSITION_MODE_TRANSITION);
  context->DispatchCompute(DispatchComputeAttribs(kMotes / 64, 1, 1));

  context->SetRenderTargets(1, &color, nullptr, RESOURCE_STATE_TRANSITION_MODE_TRANSITION);
  Viewport viewport;
  viewport.Width = float(target.Width);
  viewport.Height = float(target.Height);
  viewport.MaxDepth = 1.0f;
  context->SetViewports(1, &viewport, 0, 0);
  context->SetPipelineState(draw_pass->pso);
  context->CommitShaderResources(draw_pass->srb, RESOURCE_STATE_TRANSITION_MODE_TRANSITION);
  DrawAttribs draw;
  draw.NumVertices = 4;
  draw.NumInstances = kMotes;
  context->Draw(draw);
  context->SetRenderTargets(0, nullptr, nullptr, RESOURCE_STATE_TRANSITION_MODE_NONE);
}

}  // namespace native_x_renderer
