// NativeXRenderer - see glsl.h.

#include "glsl.h"

#include <rex/logging/log_category.h>

#include <SPIRV/GlslangToSpv.h>
#include <StandAlone/ResourceLimits.h>
#include <glslang/Public/ShaderLang.h>

#include <mutex>
#include <string>

namespace native_x_renderer {

std::vector<uint32_t> CompileGlsl(GlslStage stage, std::string_view source, const char* name, bool ray_query) {
  static std::once_flag initialized;
  std::call_once(initialized, [] { glslang::InitializeProcess(); });

  EShLanguage language = stage == GlslStage::kVertex   ? EShLangVertex
                         : stage == GlslStage::kCompute ? EShLangCompute
                                                        : EShLangFragment;
  glslang::TShader shader(language);
  std::string text(source);
  const char* strings[] = {text.c_str()};
  shader.setStrings(strings, 1);
  shader.setEnvInput(glslang::EShSourceGlsl, language, glslang::EShClientVulkan, 100);
  shader.setEnvClient(glslang::EShClientVulkan,
                      ray_query ? glslang::EShTargetVulkan_1_2 : glslang::EShTargetVulkan_1_1);
  shader.setEnvTarget(glslang::EShTargetSpv, ray_query ? glslang::EShTargetSpv_1_4 : glslang::EShTargetSpv_1_3);
  auto messages = EShMessages(EShMsgSpvRules | EShMsgVulkanRules);
  if (!shader.parse(&glslang::DefaultTBuiltInResource, 450, false, messages)) {
    REXLOG_ERROR("[native_x_renderer] GLSL {}: {}", name, shader.getInfoLog());
    return {};
  }
  glslang::TProgram program;
  program.addShader(&shader);
  if (!program.link(messages)) {
    REXLOG_ERROR("[native_x_renderer] GLSL {} (link): {}", name, program.getInfoLog());
    return {};
  }
  std::vector<uint32_t> spirv;
  glslang::GlslangToSpv(*program.getIntermediate(language), spirv);
  // D-next-15: the SDK's glslang is older than the final extension and asks for RayQueryProvisionalKHR, which drivers
  // do not know (Mesa's crashes creating the pipeline); the instructions are the final ones, whose capability is
  // RayQueryKHR. The capabilities come first in a module.
  constexpr uint32_t kOpCapability = 17, kRayQueryProvisional = 4471, kRayQuery = 4472;
  for (size_t i = 5; ray_query && i + 1 < spirv.size() && (spirv[i] & 0xFFFF) == kOpCapability; i += spirv[i] >> 16) {
    if (spirv[i + 1] == kRayQueryProvisional) spirv[i + 1] = kRayQuery;
  }
  return spirv;
}

}  // namespace native_x_renderer
