// NativeXRenderer - see bloom.h.

#include "bloom.h"

#include "glsl.h"

#include <rex/logging/log_category.h>

#include <algorithm>
#include <cstring>
#include <iterator>
#include <string>
#include <vector>

namespace native_x_renderer {

using namespace Diligent;

namespace {

constexpr uint32_t kEnlarged = 3;  // the result's size over the game's: 960x540 for 320x180

// Half the size, 13 samples: small lights do not flicker as they move. `first`: from the game's picture, made linear
// (a square is near enough, and its root is as cheap).
constexpr char kDown[] = R"(#version 450
layout(local_size_x = 8, local_size_y = 8) in;
layout(std140, binding = 0) uniform BloomConstants { float first, strength; };
layout(binding = 1) uniform sampler2D source;
layout(binding = 2, rgba16f) uniform writeonly image2D target;
vec2 texel;
vec3 At(vec2 uv, float x, float y) {
  vec3 color = textureLod(source, uv + vec2(x, y) * texel, 0.0).rgb;
  return first > 0.5 ? color * color : color;
}
void main() {
  ivec2 pixel = ivec2(gl_GlobalInvocationID.xy), size = imageSize(target);
  if (any(greaterThanEqual(pixel, size))) return;
  texel = 1.0 / vec2(textureSize(source, 0));
  vec2 uv = (vec2(pixel) + 0.5) / vec2(size);
  vec3 sum = At(uv, 0.0, 0.0) * 0.125;
  sum += (At(uv, -1.0, -1.0) + At(uv, 1.0, -1.0) + At(uv, -1.0, 1.0) + At(uv, 1.0, 1.0)) * 0.125;
  sum += (At(uv, -2.0, 0.0) + At(uv, 2.0, 0.0) + At(uv, 0.0, -2.0) + At(uv, 0.0, 2.0)) * 0.0625;
  sum += (At(uv, -2.0, -2.0) + At(uv, 2.0, -2.0) + At(uv, -2.0, 2.0) + At(uv, 2.0, 2.0)) * 0.03125;
  imageStore(target, pixel, vec4(sum, 1.0));
}
)";

// Back up: what the smaller size holds, blurred by a 3x3 tent, with this size's own.
constexpr char kUp[] = R"(#version 450
layout(local_size_x = 8, local_size_y = 8) in;
layout(binding = 0) uniform sampler2D own;
layout(binding = 1) uniform sampler2D smaller;
layout(binding = 2, rgba16f) uniform writeonly image2D target;
void main() {
  ivec2 pixel = ivec2(gl_GlobalInvocationID.xy), size = imageSize(target);
  if (any(greaterThanEqual(pixel, size))) return;
  vec2 texel = 1.0 / vec2(textureSize(smaller, 0)), uv = (vec2(pixel) + 0.5) / vec2(size);
  vec3 sum = vec3(0.0);
  for (int y = -1; y <= 1; ++y) {
    for (int x = -1; x <= 1; ++x) {
      sum += textureLod(smaller, uv + vec2(x, y) * texel, 0.0).rgb * float((2 - abs(x)) * (2 - abs(y)));
    }
  }
  imageStore(target, pixel, vec4(mix(textureLod(own, uv, 0.0).rgb, sum / 16.0, 0.6), 1.0));
}
)";

// The game's own bloom, enlarged with a cubic filter, and part of its light sent far, in linear light. Sent, not added:
// a floor lit all over keeps its brightness, and what is dark beside it does not get a veil.
constexpr char kFinish[] = R"(#version 450
layout(local_size_x = 8, local_size_y = 8) in;
layout(std140, binding = 0) uniform BloomConstants { float first, strength; };
layout(binding = 1) uniform sampler2D source;
layout(binding = 2) uniform sampler2D spread;
layout(binding = 3, rgba16f) uniform writeonly image2DArray target;
// A cubic B-spline in four bilinear samples.
vec3 Smooth(sampler2D from, vec2 uv) {
  vec2 size = vec2(textureSize(from, 0)), at = uv * size - 0.5, base = floor(at), f = at - base;
  vec2 f2 = f * f, f3 = f2 * f, g = 1.0 - f;
  vec2 w0 = g * g * g / 6.0, w1 = (4.0 - 6.0 * f2 + 3.0 * f3) / 6.0, w3 = f3 / 6.0, w2 = 1.0 - w0 - w1 - w3;
  vec2 s0 = w0 + w1, s1 = w2 + w3;
  vec2 p0 = (base - 0.5 + w1 / s0) / size, p1 = (base + 1.5 + w3 / s1) / size;
  return (textureLod(from, vec2(p0.x, p0.y), 0.0).rgb * s0.x + textureLod(from, vec2(p1.x, p0.y), 0.0).rgb * s1.x) *
             s0.y +
         (textureLod(from, vec2(p0.x, p1.y), 0.0).rgb * s0.x + textureLod(from, vec2(p1.x, p1.y), 0.0).rgb * s1.x) *
             s1.y;
}
void main() {
  ivec2 pixel = ivec2(gl_GlobalInvocationID.xy);
  ivec2 size = imageSize(target).xy;
  if (any(greaterThanEqual(pixel, size))) return;
  vec2 uv = (vec2(pixel) + 0.5) / vec2(size);
  vec3 near = Smooth(source, uv);
  vec3 color = sqrt(mix(near * near, Smooth(spread, uv), 0.45 * strength));
  // The composite writes 8 bits: a wide dim glow would show its steps.
  float noise = fract(52.9829189 * fract(dot(vec2(pixel), vec2(0.06711056, 0.00583715)))) - 0.5;
  imageStore(target, ivec3(pixel, 0), vec4(max(color + noise / 255.0 * step(1e-4, color), 0.0), 1.0));
}
)";

// As the block BloomConstants.
struct Constants {
  float first, strength, unused[2];
};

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
  auto shader = CreateShader(device, SHADER_TYPE_COMPUTE, source, name);
  if (!shader) return pso;
  ComputePipelineStateCreateInfo info;
  info.PSODesc.Name = name;
  info.PSODesc.PipelineType = PIPELINE_TYPE_COMPUTE;
  info.pCS = shader;
  std::vector<ImmutableSamplerDesc> samplers;
  for (const char* sampled : {"source", "smaller", "spread", "own"}) {
    if (std::strstr(source, (std::string("sampler2D ") + sampled + ";").c_str())) {
      samplers.emplace_back(SHADER_TYPE_COMPUTE, sampled, Clamped(FILTER_TYPE_LINEAR));
    }
  }
  info.PSODesc.ResourceLayout.DefaultVariableType = SHADER_RESOURCE_VARIABLE_TYPE_DYNAMIC;
  info.PSODesc.ResourceLayout.ImmutableSamplers = samplers.data();
  info.PSODesc.ResourceLayout.NumImmutableSamplers = uint32_t(samplers.size());
  device->CreateComputePipelineState(info, &pso);
  return pso;
}

ITextureView* Read(ITexture* texture) { return texture->GetDefaultView(TEXTURE_VIEW_SHADER_RESOURCE); }
ITextureView* Write(ITexture* texture) { return texture->GetDefaultView(TEXTURE_VIEW_UNORDERED_ACCESS); }

}  // namespace

bool Bloom::Initialize(IRenderDevice* device) {
  device_ = device;
  BufferDesc desc;
  desc.Name = "NativeXRenderer bloom constants";
  desc.Size = sizeof(Constants);
  desc.Usage = USAGE_DYNAMIC;
  desc.BindFlags = BIND_UNIFORM_BUFFER;
  desc.CPUAccessFlags = CPU_ACCESS_WRITE;
  device->CreateBuffer(desc, nullptr, &constants_);
  down_ = CreateCompute(device, kDown, "NativeXRenderer bloom halved");
  up_ = CreateCompute(device, kUp, "NativeXRenderer bloom spread");
  finish_ = CreateCompute(device, kFinish, "NativeXRenderer bloom finished");
  if (constants_ && down_ && up_ && finish_) {
    down_->CreateShaderResourceBinding(&down_srb_, true);
    up_->CreateShaderResourceBinding(&up_srb_, true);
    if (down_srb_ && up_srb_) finish_->CreateShaderResourceBinding(&finish_srb_, true);
  }
  if (!active()) {
    REXLOG_ERROR("[native_x_renderer] the bloom could not be set up: the game's");
    return false;
  }
  Set(down_srb_, SHADER_TYPE_COMPUTE, "BloomConstants", constants_);
  Set(finish_srb_, SHADER_TYPE_COMPUTE, "BloomConstants", constants_);
  REXLOG_INFO("[native_x_renderer] the game's bloom spread as through a lens (D-next-29)");
  return true;
}

bool Bloom::Prepare(uint32_t width, uint32_t height) {
  if (!active() || !width || !height) return false;
  auto [it, added] = textures_.try_emplace({width, height});
  Textures& textures = it->second;
  if (!added) return textures.result != nullptr;
  TextureDesc desc;
  desc.Name = "NativeXRenderer bloom level";
  desc.Type = RESOURCE_DIM_TEX_2D;
  desc.Format = TEX_FORMAT_RGBA16_FLOAT;
  desc.BindFlags = BIND_SHADER_RESOURCE | BIND_UNORDERED_ACCESS;
  for (uint32_t level = 0; level < kLevels; ++level) {
    desc.Width = std::max(1u, width >> (level + 1));
    desc.Height = std::max(1u, height >> (level + 1));
    device_->CreateTexture(desc, nullptr, &textures.smaller[level]);
    if (!textures.smaller[level]) return false;
    if (level == kLevels - 1) break;
    device_->CreateTexture(desc, nullptr, &textures.spread[level]);
    if (!textures.spread[level]) return false;
  }
  desc.Name = "NativeXRenderer bloom";
  desc.Type = RESOURCE_DIM_TEX_2D_ARRAY;  // what the translated shaders sample
  desc.Width = width * kEnlarged;
  desc.Height = height * kEnlarged;
  desc.ArraySize = 1;
  device_->CreateTexture(desc, nullptr, &textures.result);
  return textures.result != nullptr;
}

ITextureView* Bloom::Result(uint32_t width, uint32_t height) { return Read(textures_.at({width, height}).result); }

void Bloom::Draw(IDeviceContext* context, ITextureView* bloom, float strength) {
  const TextureDesc& size = bloom->GetTexture()->GetDesc();
  Textures& textures = textures_.at({size.Width, size.Height});
  const auto set_constants = [&](float first) {
    void* mapped = nullptr;
    context->MapBuffer(constants_, MAP_WRITE, MAP_FLAG_DISCARD, mapped);
    if (!mapped) return;
    const Constants constants{first, strength, {}};
    std::memcpy(mapped, &constants, sizeof(constants));
    context->UnmapBuffer(constants_, MAP_WRITE);
  };
  const auto dispatch = [&](IPipelineState* pso, IShaderResourceBinding* srb, ITexture* target) {
    Set(srb, SHADER_TYPE_COMPUTE, "target", Write(target));
    context->SetPipelineState(pso);
    context->CommitShaderResources(srb, RESOURCE_STATE_TRANSITION_MODE_TRANSITION);
    const TextureDesc& desc = target->GetDesc();
    context->DispatchCompute(DispatchComputeAttribs((desc.Width + 7) / 8, (desc.Height + 7) / 8, 1));
  };
  context->SetRenderTargets(0, nullptr, nullptr, RESOURCE_STATE_TRANSITION_MODE_NONE);
  for (uint32_t level = 0; level < kLevels; ++level) {
    if (level < 2) set_constants(level ? 0.0f : 1.0f);
    Set(down_srb_, SHADER_TYPE_COMPUTE, "source", level ? Read(textures.smaller[level - 1]) : bloom);
    dispatch(down_, down_srb_, textures.smaller[level]);
  }
  for (uint32_t level = kLevels - 1; level-- > 0;) {
    Set(up_srb_, SHADER_TYPE_COMPUTE, "own", Read(textures.smaller[level]));
    ITexture* below = level == kLevels - 2 ? textures.smaller[level + 1] : textures.spread[level + 1];
    Set(up_srb_, SHADER_TYPE_COMPUTE, "smaller", Read(below));
    dispatch(up_, up_srb_, textures.spread[level]);
  }
  Set(finish_srb_, SHADER_TYPE_COMPUTE, "source", bloom);
  Set(finish_srb_, SHADER_TYPE_COMPUTE, "spread", Read(textures.spread[0]));
  dispatch(finish_, finish_srb_, textures.result);
  // The composite's draw finds it as it finds the game's own textures.
  const StateTransitionDesc barrier(textures.result, RESOURCE_STATE_UNKNOWN, RESOURCE_STATE_SHADER_RESOURCE,
                                    STATE_TRANSITION_FLAG_UPDATE_STATE);
  context->TransitionResourceStates(1, &barrier);
}

}  // namespace native_x_renderer
