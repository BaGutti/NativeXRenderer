// NativeXRenderer - see dof.h.

#include "dof.h"

#include "glsl.h"

#include <rex/logging/log_category.h>

#include <algorithm>
#include <cstring>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

namespace native_x_renderer {

using namespace Diligent;

namespace {

// As the block kCommon declares.
struct Constants {
  float depth_unpack[4];  // as the ambient occlusion's
  float focus[4];         // near end, 1 / near range, far begin, 1 / far range
  float size[2], radius, mixed;  // the color's size, the largest disc's radius in its pixels, the blur's share
};

// The share of the picture's height the largest disc's radius is: as wide as the game's own blur (7 taps on a copy
// 180 lines high, a deviation of about 1.6 of them; a disc's is half its radius).
constexpr float kRadius = 0.0185f;

constexpr char kCommon[] = R"(#version 450
layout(std140, binding = 0) uniform DofConstants {
  vec4 depth_unpack, focus;
  vec2 size;
  float radius, mixed;
};
// The disc's radius in the picture's pixels: below 0 before the focus, above it behind.
float Disc(float raw) {
  float z = depth_unpack.x / (depth_unpack.y - (raw - depth_unpack.z) * depth_unpack.w);
  if (z <= 0.0) z = 1e6;
  float before = clamp((focus.x - z) * focus.y, 0.0, 1.0), behind = clamp((z - focus.z) * focus.w, 0.0, 1.0);
  // The game mixes its blur over the sharp picture, so what is a little out of focus (a shot's own subject, in many of
  // them) keeps its detail. A disc of that share's size would not: it grows slowly at first.
  float share = behind - before;
  return share * share * share * radius;
}
)";

// Half the size: the color and the disc's radius in this size's pixels, the nearest of the four. And the largest radius
// in each tile of 8x8, before the focus or behind it, a little more for what the texture's 16 bits round.
constexpr char kHalve[] = R"(
layout(local_size_x = 8, local_size_y = 8) in;
layout(binding = 1) uniform sampler2D scene_color;
layout(binding = 2) uniform sampler2D scene_depth;
layout(binding = 3, rgba16f) uniform writeonly image2D out_half;
layout(binding = 4, rgba16f) uniform writeonly image2D out_tiles;
shared uint largest_disc;  // a float's bits, in the order of the floats from 0 up
void main() {
  if (gl_LocalInvocationIndex == 0u) largest_disc = 0u;
  memoryBarrierShared();
  barrier();
  ivec2 pixel = ivec2(gl_GlobalInvocationID.xy), whole = ivec2(size);
  vec3 colors[4];
  float discs[4];
  float nearest = 1e6;
  for (int i = 0; i < 4; ++i) {
    ivec2 at = min(pixel * 2 + ivec2(i & 1, i >> 1), whole - 1);
    colors[i] = texelFetch(scene_color, at, 0).rgb;
    discs[i] = Disc(textureLod(scene_depth, (vec2(at) + 0.5) / size, 0.0).x);
    nearest = min(nearest, discs[i]);
  }
  // Only what is at the nearest one's distance, or a sharp edge's color would be in the blur.
  vec4 sum = vec4(0.0);
  for (int i = 0; i < 4; ++i) sum += vec4(colors[i], 1.0) * exp(-(discs[i] - nearest));
  if (all(lessThan(pixel, imageSize(out_half)))) {
    imageStore(out_half, pixel, vec4(sum.rgb / sum.a, nearest * 0.5));
    atomicMax(largest_disc, floatBitsToUint(abs(nearest) * 0.5));
  }
  memoryBarrierShared();
  barrier();
  if (gl_LocalInvocationIndex == 0u) {
    float most = uintBitsToFloat(largest_disc);
    imageStore(out_tiles, ivec2(gl_WorkGroupID.xy), vec4(most * 1.002 + 0.002));
  }
}
)";

// D-next-41. For each tile, the largest disc of those that reach it: a tile's own, or a near one's as wide as the way
// to it.
constexpr char kReach[] = R"(
layout(local_size_x = 8, local_size_y = 8) in;
layout(binding = 1) uniform sampler2D tile_discs;
layout(binding = 2, rgba16f) uniform writeonly image2D out_reach;
void main() {
  ivec2 tile = ivec2(gl_GlobalInvocationID.xy), tiles = imageSize(out_reach);
  if (any(greaterThanEqual(tile, tiles))) return;
  int around = int(ceil((radius * 0.5 + 2.0) / 8.0));
  float most = 0.0;
  for (int y = max(tile.y - around, 0); y <= min(tile.y + around, tiles.y - 1); ++y) {
    for (int x = max(tile.x - around, 0); x <= min(tile.x + around, tiles.x - 1); ++x) {
      float disc = texelFetch(tile_discs, ivec2(x, y), 0).x;
      ivec2 away = abs(ivec2(x, y) - tile);
      // The nearest two pixels of both are 8 * (away - 1) + 1 apart; a disc's soft edge and the sample's own pixel are
      // half a pixel each.
      if (float(max(away.x, away.y) - 1) * 8.0 <= disc + 0.25) most = max(most, disc);
    }
  }
  imageStore(out_reach, tile, vec4(most * 1.002));
}
)";

constexpr char kGather[] = R"(
layout(local_size_x = 8, local_size_y = 8) in;
layout(binding = 1) uniform sampler2D half_color;
layout(binding = 2, rgba16f) uniform writeonly image2D out_far;
layout(binding = 3, rgba16f) uniform writeonly image2D out_near;
layout(binding = 4) uniform sampler2D tile_reach;
const int kSamples = 112;
// Small lights keep their brightness in the blur, as through a lens: the picture's white is brighter than it says.
float Weight(vec3 color) {
  float light = max(color.r, max(color.g, color.b));
  return 1.0 + 4.0 * light * light * light * light;
}
void main() {
  ivec2 pixel = ivec2(gl_GlobalInvocationID.xy), half_size = imageSize(out_far);
  if (any(greaterThanEqual(pixel, half_size))) return;
  vec4 center = texelFetch(half_color, pixel, 0);
  float largest = radius * 0.5;
  bool behind = center.a > 0.25;
  vec4 far = behind ? vec4(center.rgb, 1.0) * Weight(center.rgb) : vec4(0.0);
  vec4 near = center.a < -0.25 ? vec4(center.rgb, 1.0) * Weight(center.rgb) : vec4(0.0);
  float cover = 0.0;
  float reach = texelFetch(tile_reach, pixel >> 3, 0).x;
  for (int i = 0; i < kSamples; ++i) {
    float at = largest * sqrt((float(i) + 0.5) / float(kSamples)), angle = float(i) * 2.39996323;
    // From here on every share is 0: no disc is as wide as the samples are far.
    if (at - 0.5 > reach) break;
    vec2 place = (vec2(pixel) + 0.5 + at * vec2(cos(angle), sin(angle))) / vec2(half_size);
    vec4 texel = textureLod(half_color, place, 0.0);
    float weight = Weight(texel.rgb);
    if (texel.a > 0.0) {
      // What is farther than this place is hidden by it but for a little; behind something sharp all of it, which the
      // sharp picture then covers.
      float disc = behind ? min(texel.a, center.a * 2.0) : texel.a;
      float share = smoothstep(at - 0.5, at + 0.5, disc) * weight;
      far += vec4(texel.rgb, 1.0) * share;
    } else {
      float share = smoothstep(at - 0.5, at + 0.5, -texel.a) * smoothstep(0.0, 0.5, -texel.a);
      near += vec4(texel.rgb, 1.0) * share * weight;
      cover += share * (largest * largest) / max(texel.a * texel.a, 1.0);
    }
  }
  imageStore(out_far, pixel, vec4(far.a > 0.0 ? far.rgb / far.a : center.rgb, 1.0));
  imageStore(out_near, pixel, vec4(near.a > 0.0 ? near.rgb / near.a : center.rgb,
                                   clamp(cover * 1.5 / float(kSamples), 0.0, 1.0)));
}
)";

constexpr char kApplyVS[] = R"(#version 450
layout(location = 0) out vec2 uv;
void main() {
  uv = vec2(float((gl_VertexIndex << 1) & 2), float(gl_VertexIndex & 2));
  gl_Position = vec4(uv * vec2(2.0, -2.0) + vec2(-1.0, 1.0), 0.0, 1.0);
}
)";
// Over the picture times the alpha.
constexpr char kApplyPS[] = R"(
layout(binding = 1) uniform sampler2D scene_depth;
layout(binding = 2) uniform sampler2D far_color;
layout(binding = 3) uniform sampler2D near_color;
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 color;
// The gather's few samples smoothed: four between its pixels.
vec4 Smooth(sampler2D blurred) {
  vec2 step = 1.0 / vec2(textureSize(blurred, 0));
  return 0.25 * (texture(blurred, uv + step) + texture(blurred, uv - step) +
                 texture(blurred, uv + vec2(step.x, -step.y)) + texture(blurred, uv + vec2(-step.x, step.y)));
}
void main() {
  float disc = Disc(textureLod(scene_depth, uv, 0.0).x);
  float behind = smoothstep(0.5, 2.5, disc) * mixed;
  vec4 near = Smooth(near_color);
  float before = max(near.a, smoothstep(0.5, 2.5, -disc)) * mixed;
  vec3 blurred = Smooth(far_color).rgb * behind * (1.0 - before) + near.rgb * before;
  float kept = (1.0 - behind) * (1.0 - before);
  // About a third of a step of the picture's 8 bits, against bands in the smooth blur.
  float noise = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715)))) - 0.5;
  color = vec4(max(blurred + 0.6 * noise * (1.0 - kept) / 255.0, 0.0), kept);
}
)";

RefCntAutoPtr<IShader> CreateShader(IRenderDevice* device, SHADER_TYPE type, const std::string& source,
                                    const char* name) {
  RefCntAutoPtr<IShader> shader;
  const GlslStage stage = type == SHADER_TYPE_COMPUTE  ? GlslStage::kCompute
                          : type == SHADER_TYPE_VERTEX ? GlslStage::kVertex
                                                       : GlslStage::kPixel;
  const std::vector<uint32_t> spirv = CompileGlsl(stage, source.c_str(), name);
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

SamplerDesc Clamped(FILTER_TYPE filter) {
  SamplerDesc sampler;
  sampler.MinFilter = sampler.MagFilter = sampler.MipFilter = filter;
  sampler.AddressU = sampler.AddressV = sampler.AddressW = TEXTURE_ADDRESS_CLAMP;
  return sampler;
}

RefCntAutoPtr<IPipelineState> CreateCompute(IRenderDevice* device, const char* source, const char* name) {
  RefCntAutoPtr<IPipelineState> pso;
  auto shader = CreateShader(device, SHADER_TYPE_COMPUTE, std::string(kCommon) + source, name);
  if (!shader) return pso;
  ComputePipelineStateCreateInfo info;
  info.PSODesc.Name = name;
  info.PSODesc.PipelineType = PIPELINE_TYPE_COMPUTE;
  info.pCS = shader;
  const ImmutableSamplerDesc samplers[] = {
      {SHADER_TYPE_COMPUTE, "scene_color", Clamped(FILTER_TYPE_POINT)},
      {SHADER_TYPE_COMPUTE, "scene_depth", Clamped(FILTER_TYPE_POINT)},
      // The radius is not to be mixed between a near place and a far one.
      {SHADER_TYPE_COMPUTE, "half_color", Clamped(FILTER_TYPE_POINT)},
      {SHADER_TYPE_COMPUTE, "tile_discs", Clamped(FILTER_TYPE_POINT)},
      {SHADER_TYPE_COMPUTE, "tile_reach", Clamped(FILTER_TYPE_POINT)},
  };
  info.PSODesc.ResourceLayout.DefaultVariableType = SHADER_RESOURCE_VARIABLE_TYPE_DYNAMIC;
  info.PSODesc.ResourceLayout.ImmutableSamplers = samplers;
  info.PSODesc.ResourceLayout.NumImmutableSamplers = uint32_t(std::size(samplers));
  device->CreateComputePipelineState(info, &pso);
  return pso;
}

ITextureView* Read(ITexture* texture) { return texture->GetDefaultView(TEXTURE_VIEW_SHADER_RESOURCE); }
ITextureView* Write(ITexture* texture) { return texture->GetDefaultView(TEXTURE_VIEW_UNORDERED_ACCESS); }

}  // namespace

bool DepthOfField::Initialize(IRenderDevice* device) {
  device_ = device;
  BufferDesc desc;
  desc.Name = "NativeXRenderer depth of field constants";
  desc.Size = sizeof(Constants);
  desc.Usage = USAGE_DYNAMIC;
  desc.BindFlags = BIND_UNIFORM_BUFFER;
  desc.CPUAccessFlags = CPU_ACCESS_WRITE;
  device->CreateBuffer(desc, nullptr, &constants_);
  halve_ = CreateCompute(device, kHalve, "NativeXRenderer depth of field halved");
  reach_ = CreateCompute(device, kReach, "NativeXRenderer depth of field reach");
  gather_ = CreateCompute(device, kGather, "NativeXRenderer depth of field gathered");
  if (constants_ && halve_ && reach_ && gather_) {
    halve_->CreateShaderResourceBinding(&halve_srb_, true);
    if (halve_srb_) reach_->CreateShaderResourceBinding(&reach_srb_, true);
    if (reach_srb_) gather_->CreateShaderResourceBinding(&gather_srb_, true);
  }
  if (!active()) {
    REXLOG_ERROR("[native_x_renderer] the depth of field could not be set up: the game's");
    return false;
  }
  Set(halve_srb_, SHADER_TYPE_COMPUTE, "DofConstants", constants_);
  Set(reach_srb_, SHADER_TYPE_COMPUTE, "DofConstants", constants_);
  Set(gather_srb_, SHADER_TYPE_COMPUTE, "DofConstants", constants_);
  REXLOG_INFO("[native_x_renderer] depth of field of its own in place of the game's (D-next-27)");
  return true;
}

DepthOfField::Pass* DepthOfField::ApplyPass(TEXTURE_FORMAT format) {
  auto [it, added] = apply_.try_emplace(format);
  Pass& pass = it->second;
  if (!added) return pass.srb ? &pass : nullptr;
  auto vs = CreateShader(device_, SHADER_TYPE_VERTEX, kApplyVS, "NativeXRenderer depth of field VS");
  auto ps = CreateShader(device_, SHADER_TYPE_PIXEL, std::string(kCommon) + kApplyPS,
                         "NativeXRenderer depth of field PS");
  if (!vs || !ps) return nullptr;
  GraphicsPipelineStateCreateInfo info;
  info.PSODesc.Name = "NativeXRenderer depth of field applied";
  info.PSODesc.PipelineType = PIPELINE_TYPE_GRAPHICS;
  info.GraphicsPipeline.NumRenderTargets = 1;
  info.GraphicsPipeline.RTVFormats[0] = format;
  info.GraphicsPipeline.PrimitiveTopology = PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
  info.GraphicsPipeline.RasterizerDesc.CullMode = CULL_MODE_NONE;
  info.GraphicsPipeline.DepthStencilDesc.DepthEnable = False;
  RenderTargetBlendDesc& blend = info.GraphicsPipeline.BlendDesc.RenderTargets[0];
  blend.BlendEnable = True;
  blend.SrcBlend = BLEND_FACTOR_ONE;
  blend.DestBlend = BLEND_FACTOR_SRC_ALPHA;
  blend.SrcBlendAlpha = BLEND_FACTOR_ZERO;
  blend.DestBlendAlpha = BLEND_FACTOR_ONE;
  info.pVS = vs;
  info.pPS = ps;
  const ImmutableSamplerDesc samplers[] = {
      {SHADER_TYPE_PIXEL, "scene_depth", Clamped(FILTER_TYPE_POINT)},
      {SHADER_TYPE_PIXEL, "far_color", Clamped(FILTER_TYPE_LINEAR)},
      {SHADER_TYPE_PIXEL, "near_color", Clamped(FILTER_TYPE_LINEAR)},
  };
  info.PSODesc.ResourceLayout.DefaultVariableType = SHADER_RESOURCE_VARIABLE_TYPE_DYNAMIC;
  info.PSODesc.ResourceLayout.ImmutableSamplers = samplers;
  info.PSODesc.ResourceLayout.NumImmutableSamplers = uint32_t(std::size(samplers));
  device_->CreateGraphicsPipelineState(info, &pass.pso);
  if (pass.pso) pass.pso->CreateShaderResourceBinding(&pass.srb, true);
  if (!pass.srb) return nullptr;
  Set(pass.srb, SHADER_TYPE_PIXEL, "DofConstants", constants_);
  return &pass;
}

bool DepthOfField::MakeTextures(uint32_t width, uint32_t height) {
  if (near_ && near_->GetDesc().Width == width && near_->GetDesc().Height == height) return true;
  TextureDesc desc;
  desc.Type = RESOURCE_DIM_TEX_2D;
  desc.Format = TEX_FORMAT_RGBA16_FLOAT;
  desc.BindFlags = BIND_SHADER_RESOURCE | BIND_UNORDERED_ACCESS;
  const std::tuple<RefCntAutoPtr<ITexture>*, const char*, uint32_t> textures[] = {
      {std::addressof(half_), "NativeXRenderer depth of field half", 1},
      {std::addressof(tiles_), "NativeXRenderer depth of field tiles", 8},
      {std::addressof(tile_reach_), "NativeXRenderer depth of field tiles' reach", 8},
      {std::addressof(far_), "NativeXRenderer depth of field behind", 1},
      {std::addressof(near_), "NativeXRenderer depth of field before", 1},
  };
  for (const auto& [texture, name, divide] : textures) {
    texture->Release();
    desc.Width = (width + divide - 1) / divide;
    desc.Height = (height + divide - 1) / divide;
    desc.Name = name;
    device_->CreateTexture(desc, nullptr, texture->operator&());
    if (!*texture) return false;
  }
  return true;
}

bool DepthOfField::Draw(IDeviceContext* context, ITextureView* color, ITextureView* color_srv, ITextureView* depth,
                        const AmbientOcclusion::Camera& camera, float z_min, float z_max, const Focus& focus) {
  if (!active() || !color || !color_srv || !depth) return false;
  Pass* apply = ApplyPass(color->GetDesc().Format);
  const TextureDesc& target = color->GetTexture()->GetDesc();
  const uint32_t width = (target.Width + 1) / 2, height = (target.Height + 1) / 2;
  if (!apply || !MakeTextures(width, height)) return false;

  Constants constants{};
  constants.depth_unpack[0] = camera.linearize_mul;
  constants.depth_unpack[1] = camera.linearize_add;
  constants.depth_unpack[2] = z_min;
  constants.depth_unpack[3] = z_max != z_min ? 1.0f / (z_max - z_min) : 1.0f;
  constants.focus[0] = focus.near_end;
  constants.focus[1] = 1.0f / std::max(focus.near_end - focus.near_begin, 1e-4f);
  constants.focus[2] = focus.far_begin;
  constants.focus[3] = 1.0f / std::max(focus.far_end - focus.far_begin, 1e-4f);
  constants.size[0] = float(target.Width);
  constants.size[1] = float(target.Height);
  constants.radius = kRadius * float(target.Height) * focus.size * focus.strength * focus.strength * focus.strength;
  constants.mixed = focus.strength;
  void* mapped = nullptr;
  context->MapBuffer(constants_, MAP_WRITE, MAP_FLAG_DISCARD, mapped);
  if (!mapped) return false;
  std::memcpy(mapped, &constants, sizeof(constants));
  context->UnmapBuffer(constants_, MAP_WRITE);

  const DispatchComputeAttribs groups((width + 7) / 8, (height + 7) / 8, 1);
  context->SetRenderTargets(0, nullptr, nullptr, RESOURCE_STATE_TRANSITION_MODE_NONE);
  Set(halve_srb_, SHADER_TYPE_COMPUTE, "scene_color", color_srv);
  Set(halve_srb_, SHADER_TYPE_COMPUTE, "scene_depth", depth);
  Set(halve_srb_, SHADER_TYPE_COMPUTE, "out_half", Write(half_));
  Set(halve_srb_, SHADER_TYPE_COMPUTE, "out_tiles", Write(tiles_));
  context->SetPipelineState(halve_);
  context->CommitShaderResources(halve_srb_, RESOURCE_STATE_TRANSITION_MODE_TRANSITION);
  context->DispatchCompute(groups);

  Set(reach_srb_, SHADER_TYPE_COMPUTE, "tile_discs", Read(tiles_));
  Set(reach_srb_, SHADER_TYPE_COMPUTE, "out_reach", Write(tile_reach_));
  context->SetPipelineState(reach_);
  context->CommitShaderResources(reach_srb_, RESOURCE_STATE_TRANSITION_MODE_TRANSITION);
  context->DispatchCompute(DispatchComputeAttribs((width + 63) / 64, (height + 63) / 64, 1));

  Set(gather_srb_, SHADER_TYPE_COMPUTE, "half_color", Read(half_));
  Set(gather_srb_, SHADER_TYPE_COMPUTE, "tile_reach", Read(tile_reach_));
  Set(gather_srb_, SHADER_TYPE_COMPUTE, "out_far", Write(far_));
  Set(gather_srb_, SHADER_TYPE_COMPUTE, "out_near", Write(near_));
  context->SetPipelineState(gather_);
  context->CommitShaderResources(gather_srb_, RESOURCE_STATE_TRANSITION_MODE_TRANSITION);
  context->DispatchCompute(groups);

  context->SetRenderTargets(1, &color, nullptr, RESOURCE_STATE_TRANSITION_MODE_TRANSITION);
  Viewport viewport;
  viewport.Width = float(target.Width);
  viewport.Height = float(target.Height);
  viewport.MaxDepth = 1.0f;
  context->SetViewports(1, &viewport, 0, 0);
  Set(apply->srb, SHADER_TYPE_PIXEL, "scene_depth", depth);
  Set(apply->srb, SHADER_TYPE_PIXEL, "far_color", Read(far_));
  Set(apply->srb, SHADER_TYPE_PIXEL, "near_color", Read(near_));
  context->SetPipelineState(apply->pso);
  context->CommitShaderResources(apply->srb, RESOURCE_STATE_TRANSITION_MODE_TRANSITION);
  DrawAttribs draw;
  draw.NumVertices = 3;
  context->Draw(draw);
  context->SetRenderTargets(0, nullptr, nullptr, RESOURCE_STATE_TRANSITION_MODE_NONE);
  return true;
}

}  // namespace native_x_renderer
