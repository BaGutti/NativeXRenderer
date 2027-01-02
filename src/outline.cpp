// NativeXRenderer - see outline.h.

#include "outline.h"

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

// A line's width in the game's units (meters), held between two widths in pixels of a picture 1080 high.
struct Width {
  float width, narrowest, widest;
};
// How much farther what lies beside a pixel must be for a line, in the game's units: the same character, or not.
constexpr float kInner = 0.03f, kOuter = 0.012f;
constexpr Width kWidths[Outline::kThickest] = {{0.005f, 1.0f, 3.0f}, {0.008f, 1.3f, 4.0f}};

// As the block kDrawPS declares.
struct Constants {
  float depth_unpack[4];  // as the ambient occlusion's
  float widths[Outline::kThickest][4];
  float far_plane, pixels_per_unit, inner, outer;
  int32_t size[2], pad[2];
};

// The depth, from 0 to 1, and twice the outline's number.
constexpr char kMaskPS[] = R"(
layout(location = 0) out float mark;
void main() { mark = gl_FragCoord.z + 2.0 * float(OUTLINE); }
)";

constexpr char kDrawVS[] = R"(#version 450
void main() {
  vec2 uv = vec2(float((gl_VertexIndex << 1) & 2), float(gl_VertexIndex & 2));
  gl_Position = vec4(uv * vec2(2.0, -2.0) + vec2(-1.0, 1.0), 0.0, 1.0);
}
)";

constexpr char kDrawPS[] = R"(
layout(std140, binding = 0) uniform OutlineConstants {
  vec4 depth_unpack;
  vec4 widths[THICKEST];
  float far_plane, pixels_per_unit, inner, outer;
  ivec2 size;
};
layout(binding = 1) uniform sampler2D scene_depth;
layout(binding = 2) uniform sampler2D mask;
layout(location = 0) out vec4 color;

// One over the distance: on a flat surface it changes evenly from pixel to pixel. 0: nothing there.
float Nearness(float depth) {
  float n = (depth_unpack.y - (depth - depth_unpack.z) * depth_unpack.w) / depth_unpack.x;
  return n * far_plane > 1.001 ? n : 0.0;
}
bool Theirs(ivec2 pixel, float nearness) {
  float m = texelFetch(mask, pixel, 0).x;
  return m >= 0.0 && abs(Nearness(m - 2.0 * floor(m * 0.5)) - nearness) < 0.002 * nearness;
}
bool Inside(ivec2 pixel) { return all(greaterThanEqual(pixel, ivec2(0))) && all(lessThan(pixel, size)); }

void main() {
  ivec2 pixel = ivec2(gl_FragCoord.xy);
  float mark = texelFetch(mask, pixel, 0).x;
  if (mark < 0.0) discard;
  float here = Nearness(texelFetch(scene_depth, pixel, 0).x);
  if (here <= 0.0 || !Theirs(pixel, here)) discard;
  vec4 width = widths[clamp(int(mark * 0.5) - 1, 0, THICKEST - 1)];
  float line = clamp(width.x * pixels_per_unit * here, width.y, width.z);
  float nearest = 1e6;
  const vec2 kWays[8] = vec2[8](vec2(1, 0), vec2(-1, 0), vec2(0, 1), vec2(0, -1), vec2(0.7071, 0.7071),
                                vec2(-0.7071, -0.7071), vec2(0.7071, -0.7071), vec2(-0.7071, 0.7071));
  for (int way = 0; way < 8; ++way) {
    for (float r = 1.0; r < line + 1.0 && r < nearest; r += 1.0) {
      ivec2 off = ivec2(round(kWays[way] * r));
      float away = length(vec2(off));
      if (!Inside(pixel + off)) break;
      float there = Nearness(texelFetch(scene_depth, pixel + off, 0).x);
      if (there >= here) continue;
      // A surface seen at a slant falls away evenly: what it rises on the other side is taken off.
      float rise = 0.0;
      if (Inside(pixel - off)) {
        float behind = Nearness(texelFetch(scene_depth, pixel - off, 0).x);
        if (Theirs(pixel - off, behind)) rise = max(behind - here, 0.0);
      }
      float drop = (here - there - rise) / (here * here);
      float least = (Theirs(pixel + off, there) ? inner : outer) + 1.5 * away / (pixels_per_unit * here);
      if (drop > least) {
        nearest = min(nearest, away);
        break;
      }
    }
  }
  float ink = clamp(line + 1.0 - nearest, 0.0, 1.0);
  if (ink <= 0.0) discard;
  color = vec4(vec3(1.0 - ink), 1.0);
}
)";

RefCntAutoPtr<IShader> CreateShader(IRenderDevice* device, SHADER_TYPE type, const std::string& source, const char* name) {
  RefCntAutoPtr<IShader> shader;
  const std::vector<uint32_t> spirv =
      CompileGlsl(type == SHADER_TYPE_VERTEX ? GlslStage::kVertex : GlslStage::kPixel, source, name);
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

void Set(IShaderResourceBinding* srb, const char* name, IDeviceObject* object) {
  if (auto* variable = srb->GetVariableByName(SHADER_TYPE_PIXEL, name)) variable->Set(object);
}

}  // namespace

bool Outline::Initialize(IRenderDevice* device) {
  device_ = device;
  for (uint32_t i = 0; i < kThickest; ++i) {
    mask_shaders_[i] = CreateShader(device, SHADER_TYPE_PIXEL,
                                    "#version 450\n#define OUTLINE " + std::to_string(i + 1) + "\n" + kMaskPS,
                                    "NativeXRenderer outline mask PS");
    if (!mask_shaders_[i]) return false;
  }
  BufferDesc desc;
  desc.Name = "NativeXRenderer outline constants";
  desc.Size = sizeof(Constants);
  desc.Usage = USAGE_DYNAMIC;
  desc.BindFlags = BIND_UNIFORM_BUFFER;
  desc.CPUAccessFlags = CPU_ACCESS_WRITE;
  device->CreateBuffer(desc, nullptr, &constants_);
  return active();
}

RefCntAutoPtr<ITexture> Outline::Mask(uint32_t width, uint32_t height, bool& first) {
  Sized* found = nullptr;
  Sized* oldest = &masks_[0];
  for (Sized& mask : masks_) {
    if (mask.texture && mask.width == width && mask.height == height) {
      found = &mask;
      break;
    }
    if (mask.last_use < oldest->last_use) oldest = &mask;  // one never used has 0
  }
  if (!found) {
    found = oldest;
    found->texture.Release();
    found->used = false;
    found->last_use = 0;
    TextureDesc desc;
    desc.Name = "NativeXRenderer outline mask";
    desc.Type = RESOURCE_DIM_TEX_2D;
    desc.Width = width;
    desc.Height = height;
    desc.Format = kMaskFormat;
    desc.BindFlags = BIND_SHADER_RESOURCE | BIND_RENDER_TARGET;
    device_->CreateTexture(desc, nullptr, &found->texture);
    if (!found->texture) return {};
    found->width = width;
    found->height = height;
  }
  found->last_use = ++uses_;
  first = !found->used;
  found->used = true;
  return found->texture;
}

RefCntAutoPtr<ITexture> Outline::Take(uint32_t width, uint32_t height) {
  RefCntAutoPtr<ITexture> taken;
  for (Sized& mask : masks_) {
    if (mask.used && mask.texture && mask.width == width && mask.height == height) taken = mask.texture;
    mask.used = false;
  }
  return taken;
}

Outline::Pass* Outline::DrawPass(TEXTURE_FORMAT format) {
  auto [it, added] = draw_.try_emplace(format);
  Pass& pass = it->second;
  if (!added) return pass.srb ? &pass : nullptr;
  auto vs = CreateShader(device_, SHADER_TYPE_VERTEX, kDrawVS, "NativeXRenderer outline VS");
  auto ps = CreateShader(device_, SHADER_TYPE_PIXEL,
                         "#version 450\n#define THICKEST " + std::to_string(kThickest) + "\n" + kDrawPS,
                         "NativeXRenderer outline PS");
  if (!vs || !ps) return nullptr;
  GraphicsPipelineStateCreateInfo info;
  info.PSODesc.Name = "NativeXRenderer outline";
  info.PSODesc.PipelineType = PIPELINE_TYPE_GRAPHICS;
  info.GraphicsPipeline.NumRenderTargets = 1;
  info.GraphicsPipeline.RTVFormats[0] = format;
  info.GraphicsPipeline.PrimitiveTopology = PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
  info.GraphicsPipeline.RasterizerDesc.CullMode = CULL_MODE_NONE;
  info.GraphicsPipeline.DepthStencilDesc.DepthEnable = False;
  RenderTargetBlendDesc& blend = info.GraphicsPipeline.BlendDesc.RenderTargets[0];
  blend.BlendEnable = True;
  blend.SrcBlend = BLEND_FACTOR_ZERO;
  blend.DestBlend = BLEND_FACTOR_SRC_COLOR;
  blend.SrcBlendAlpha = BLEND_FACTOR_ZERO;
  blend.DestBlendAlpha = BLEND_FACTOR_ONE;
  info.pVS = vs;
  info.pPS = ps;
  SamplerDesc point;
  point.MinFilter = point.MagFilter = point.MipFilter = FILTER_TYPE_POINT;
  const ImmutableSamplerDesc samplers[] = {{SHADER_TYPE_PIXEL, "scene_depth", point}, {SHADER_TYPE_PIXEL, "mask", point}};
  info.PSODesc.ResourceLayout.DefaultVariableType = SHADER_RESOURCE_VARIABLE_TYPE_DYNAMIC;
  info.PSODesc.ResourceLayout.ImmutableSamplers = samplers;
  info.PSODesc.ResourceLayout.NumImmutableSamplers = uint32_t(std::size(samplers));
  device_->CreateGraphicsPipelineState(info, &pass.pso);
  if (pass.pso) pass.pso->CreateShaderResourceBinding(&pass.srb, true);
  if (!pass.srb) {
    REXLOG_ERROR("[native_x_renderer] the cartoon characters' outline could not be set up: off");
    return nullptr;
  }
  Set(pass.srb, "OutlineConstants", constants_);
  return &pass;
}

void Outline::Draw(IDeviceContext* context, ITexture* mask, ITextureView* color, ITextureView* depth,
                   const AmbientOcclusion::Camera& camera, float z_min, float z_max) {
  Pass* pass = color && depth && mask ? DrawPass(color->GetDesc().Format) : nullptr;
  if (!pass) return;
  const TextureDesc& target = color->GetTexture()->GetDesc();
  const float scale = float(target.Height) / 1080.0f;
  Constants constants{};
  constants.depth_unpack[0] = camera.linearize_mul;
  constants.depth_unpack[1] = camera.linearize_add;
  constants.depth_unpack[2] = z_min;
  constants.depth_unpack[3] = z_max != z_min ? 1.0f / (z_max - z_min) : 1.0f;
  constants.far_plane = std::min(camera.far_plane, 1e6f);
  constants.pixels_per_unit = float(target.Height) / (2.0f * camera.tan_half_fov_y);
  for (uint32_t i = 0; i < kThickest; ++i) {
    constants.widths[i][0] = kWidths[i].width;
    constants.widths[i][1] = std::max(kWidths[i].narrowest * scale, 1.0f);
    constants.widths[i][2] = std::max(kWidths[i].widest * scale, constants.widths[i][1]);
  }
  constants.inner = kInner;
  constants.outer = kOuter;
  constants.size[0] = int32_t(target.Width);
  constants.size[1] = int32_t(target.Height);
  void* mapped = nullptr;
  context->MapBuffer(constants_, MAP_WRITE, MAP_FLAG_DISCARD, mapped);
  if (!mapped) return;
  std::memcpy(mapped, &constants, sizeof(constants));
  context->UnmapBuffer(constants_, MAP_WRITE);
  context->SetRenderTargets(1, &color, nullptr, RESOURCE_STATE_TRANSITION_MODE_TRANSITION);
  Viewport viewport;
  viewport.Width = float(target.Width);
  viewport.Height = float(target.Height);
  viewport.MaxDepth = 1.0f;
  context->SetViewports(1, &viewport, 0, 0);
  Set(pass->srb, "scene_depth", depth);
  Set(pass->srb, "mask", mask->GetDefaultView(TEXTURE_VIEW_SHADER_RESOURCE));
  context->SetPipelineState(pass->pso);
  context->CommitShaderResources(pass->srb, RESOURCE_STATE_TRANSITION_MODE_TRANSITION);
  DrawAttribs draw;
  draw.NumVertices = 3;
  context->Draw(draw);
  context->SetRenderTargets(0, nullptr, nullptr, RESOURCE_STATE_TRANSITION_MODE_NONE);
}

}  // namespace native_x_renderer
