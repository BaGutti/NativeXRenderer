// NativeXRenderer - see highlights.h.

#include "highlights.h"

#include "glsl.h"

#include <rex/logging/log_category.h>

#include <algorithm>
#include <cstring>
#include <vector>

namespace native_x_renderer {

using namespace Diligent;

namespace {

constexpr char kVS[] = R"(#version 450
void main() {
  vec2 uv = vec2(float((gl_VertexIndex << 1) & 2), float(gl_VertexIndex & 2));
  gl_Position = vec4(uv * vec2(2.0, -2.0) + vec2(-1.0, 1.0), 0.0, 1.0);
}
)";

// Up to `knee` as it is; from there to `top`, bent into what is left below white.
constexpr char kPS[] = R"(#version 450
#extension GL_EXT_samplerless_texture_functions : require
layout(std140, binding = 0) uniform HighlightConstants { float knee, top; };
layout(binding = 1) uniform texture2D scene;
layout(location = 0) out vec4 color;
vec3 Bend(vec3 v) {
  vec3 over = max(v - knee, 0.0) / (1.0 - knee);
  float most = (top - knee) / (1.0 - knee);
  return min(v, vec3(knee)) + (1.0 - knee) * min(over * (1.0 + over / (most * most)) / (1.0 + over), 1.0);
}
void main() {
  vec4 source = texelFetch(scene, ivec2(gl_FragCoord.xy), 0);
  vec3 light = max(source.rgb, 0.0);
  float peak = max(light.r, max(light.g, light.b));
  // Half with the color kept, half towards white as a camera (and the game's cut) does.
  vec3 kept = peak > knee ? light * (Bend(vec3(peak)).r / peak) : light;
  vec3 bent = mix(kept, Bend(light), 0.5);
  // The target has 8 bits: a slow gradient would show its steps.
  float noise = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715)))) - 0.5;
  color = vec4(bent + noise / 255.0 * step(1e-4, light), clamp(source.a, 0.0, 1.0));
}
)";

struct Constants {
  float knee, top, unused[2];
};

RefCntAutoPtr<IShader> CreateShader(IRenderDevice* device, SHADER_TYPE type, const char* source, const char* name) {
  RefCntAutoPtr<IShader> shader;
  const std::vector<uint32_t> spirv =
      CompileGlsl(type == SHADER_TYPE_VERTEX ? GlslStage::kVertex : GlslStage::kPixel, source, name);
  if (spirv.empty()) return shader;
  ShaderCreateInfo info;
  info.Desc.Name = name;
  info.Desc.ShaderType = type;
  info.ByteCode = spirv.data();
  info.ByteCodeSize = spirv.size() * sizeof(uint32_t);
  device->CreateShader(info, &shader);
  return shader;
}

}  // namespace

bool Highlights::Initialize(IRenderDevice* device) {
  device_ = device;
  BufferDesc desc;
  desc.Name = "NativeXRenderer highlights constants";
  desc.Size = sizeof(Constants);
  desc.Usage = USAGE_DYNAMIC;
  desc.BindFlags = BIND_UNIFORM_BUFFER;
  desc.CPUAccessFlags = CPU_ACCESS_WRITE;
  device->CreateBuffer(desc, nullptr, &constants_);
  if (constants_ && !PassFor(TEX_FORMAT_RGBA8_UNORM)) constants_.Release();
  if (!active()) {
    REXLOG_ERROR("[native_x_renderer] the highlights could not be set up: the game's 8 bits");
    return false;
  }
  REXLOG_INFO("[native_x_renderer] the main 3D view in floats, its highlights bent below white (D-next-31)");
  return true;
}

Highlights::Pass* Highlights::PassFor(TEXTURE_FORMAT format) {
  auto [it, added] = passes_.try_emplace(format);
  Pass& pass = it->second;
  if (!added) return pass.srb ? &pass : nullptr;
  auto vs = CreateShader(device_, SHADER_TYPE_VERTEX, kVS, "NativeXRenderer highlights VS");
  auto ps = CreateShader(device_, SHADER_TYPE_PIXEL, kPS, "NativeXRenderer highlights PS");
  if (!vs || !ps) return nullptr;
  GraphicsPipelineStateCreateInfo info;
  info.PSODesc.Name = "NativeXRenderer highlights";
  info.PSODesc.PipelineType = PIPELINE_TYPE_GRAPHICS;
  info.GraphicsPipeline.NumRenderTargets = 1;
  info.GraphicsPipeline.RTVFormats[0] = format;
  info.GraphicsPipeline.PrimitiveTopology = PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
  info.GraphicsPipeline.RasterizerDesc.CullMode = CULL_MODE_NONE;
  info.GraphicsPipeline.DepthStencilDesc.DepthEnable = False;
  info.pVS = vs;
  info.pPS = ps;
  info.PSODesc.ResourceLayout.DefaultVariableType = SHADER_RESOURCE_VARIABLE_TYPE_DYNAMIC;
  device_->CreateGraphicsPipelineState(info, &pass.pso);
  if (pass.pso) pass.pso->CreateShaderResourceBinding(&pass.srb, true);
  if (!pass.srb) return nullptr;
  if (auto* variable = pass.srb->GetVariableByName(SHADER_TYPE_PIXEL, "HighlightConstants")) variable->Set(constants_);
  return &pass;
}

void Highlights::Draw(IDeviceContext* context, ITextureView* source, ITextureView* target, float strength) {
  Pass* pass = active() && source && target ? PassFor(target->GetDesc().Format) : nullptr;
  auto* scene = pass ? pass->srb->GetVariableByName(SHADER_TYPE_PIXEL, "scene") : nullptr;
  if (!scene) return;
  Constants constants{};
  constants.knee = 1.0f - 0.15f * strength;
  constants.top = 3.0f;
  void* mapped = nullptr;
  context->MapBuffer(constants_, MAP_WRITE, MAP_FLAG_DISCARD, mapped);
  if (!mapped) return;
  std::memcpy(mapped, &constants, sizeof(constants));
  context->UnmapBuffer(constants_, MAP_WRITE);
  scene->Set(source);
  context->SetRenderTargets(1, &target, nullptr, RESOURCE_STATE_TRANSITION_MODE_TRANSITION);
  const TextureDesc& size = target->GetTexture()->GetDesc();
  Viewport viewport;
  viewport.Width = float(size.Width);
  viewport.Height = float(size.Height);
  viewport.MaxDepth = 1.0f;
  context->SetViewports(1, &viewport, 0, 0);
  context->SetPipelineState(pass->pso);
  context->CommitShaderResources(pass->srb, RESOURCE_STATE_TRANSITION_MODE_TRANSITION);
  DrawAttribs draw;
  draw.NumVertices = 3;
  context->Draw(draw);
  context->SetRenderTargets(0, nullptr, nullptr, RESOURCE_STATE_TRANSITION_MODE_NONE);
}

}  // namespace native_x_renderer
