// NativeXRenderer - the black outline of the cartoon characters (internal, D-next-43).
//
// Each of a listed character's draws is drawn again right after itself, its depth alone, into a texture of the view's
// size (DrawPath::DrawOutlineMask). At the view's end a pass over the picture darkens those of its pixels that lie next to
// something farther away: past the character's edge, or where one part of it is in front of another. What was drawn in
// front of the character has another depth than the texture says, and gets no line.

#pragma once

#include <array>
#include <cstdint>
#include <map>

#include "Buffer.h"
#include "DeviceContext.h"
#include "PipelineState.h"
#include "RefCntAutoPtr.hpp"
#include "RenderDevice.h"
#include "ShaderResourceBinding.h"
#include "Texture.h"
#include "TextureView.h"

#include "ao.h"

namespace native_x_renderer {

class Outline {
 public:
  // A character's outline: 0 none, 1 thin, 2 thick; a higher number is the thickest there is.
  static constexpr uint32_t kThickest = 2;
  static constexpr Diligent::TEXTURE_FORMAT kMaskFormat = Diligent::TEX_FORMAT_R32_FLOAT;

  bool Initialize(Diligent::IRenderDevice* device);
  bool active() const { return constants_ != nullptr; }
  // Writes the depth of a draw's pixels, and which outline (1 to kThickest) they get.
  Diligent::IShader* mask_shader(uint32_t outline) const { return mask_shaders_[outline - 1]; }
  // The texture the draws go into, of the view's size, and whether this is its first use since the last Take: the
  // caller clears it to -1.
  Diligent::ITextureView* Mask(uint32_t width, uint32_t height, bool& first);
  // Whether anything was drawn into it since the last call, for a view of this size.
  bool Take(uint32_t width, uint32_t height);
  void Draw(Diligent::IDeviceContext* context, Diligent::ITextureView* color, Diligent::ITextureView* depth,
            const AmbientOcclusion::Camera& camera, float z_min, float z_max);

 private:
  struct Pass {
    Diligent::RefCntAutoPtr<Diligent::IPipelineState> pso;
    Diligent::RefCntAutoPtr<Diligent::IShaderResourceBinding> srb;
  };
  Pass* DrawPass(Diligent::TEXTURE_FORMAT format);

  Diligent::RefCntAutoPtr<Diligent::IRenderDevice> device_;
  Diligent::RefCntAutoPtr<Diligent::IBuffer> constants_;
  std::array<Diligent::RefCntAutoPtr<Diligent::IShader>, kThickest> mask_shaders_;
  Diligent::RefCntAutoPtr<Diligent::ITexture> mask_;
  bool used_ = false;
  std::map<Diligent::TEXTURE_FORMAT, Pass> draw_;
};

}  // namespace native_x_renderer
