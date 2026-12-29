// NativeXRenderer - the depth of field in place of the game's (internal, D-next-27).
//
// The game blurs a small copy of the scene and mixes it in by the depth. Here each pixel gets a disc as large as its
// distance from the focus asks, gathered at half the size with what is behind the focus and what is before it apart,
// and is written over the finished scene's copy, before the game's screen effects read it.

#pragma once

#include <map>

#include "Buffer.h"
#include "DeviceContext.h"
#include "PipelineState.h"
#include "RefCntAutoPtr.hpp"
#include "RenderDevice.h"
#include "ShaderResourceBinding.h"
#include "TextureView.h"

#include "ao.h"

namespace native_x_renderer {

class DepthOfField {
 public:
  // The shot's, in the game's units of distance: sharp from near_end to far_begin, all blurred at near_begin and
  // far_end.
  struct Focus {
    float near_begin = 0.0f, near_end = 0.0f, far_begin = 0.0f, far_end = 0.0f;
    // 0 to 1. The game's is the blur's share over the sharp picture, below 1 in its wide shots, whose subject is beyond
    // the focus: so here, with smaller discs too.
    float strength = 0.0f;
    float size = 1.0f;  // the discs', 1 as the game's blur
  };
  bool Initialize(Diligent::IRenderDevice* device);
  bool active() const { return gather_srb_ != nullptr; }
  // Blurs `color`, whose own texture `color_srv` is. `depth`: the view's, of any size. False: nothing drawn.
  bool Draw(Diligent::IDeviceContext* context, Diligent::ITextureView* color, Diligent::ITextureView* color_srv,
            Diligent::ITextureView* depth, const AmbientOcclusion::Camera& camera, float z_min, float z_max,
            const Focus& focus);

 private:
  struct Pass {
    Diligent::RefCntAutoPtr<Diligent::IPipelineState> pso;
    Diligent::RefCntAutoPtr<Diligent::IShaderResourceBinding> srb;
  };
  Pass* ApplyPass(Diligent::TEXTURE_FORMAT format);
  bool MakeTextures(uint32_t width, uint32_t height);

  Diligent::RefCntAutoPtr<Diligent::IRenderDevice> device_;
  Diligent::RefCntAutoPtr<Diligent::IPipelineState> halve_, reach_, gather_;
  Diligent::RefCntAutoPtr<Diligent::IShaderResourceBinding> halve_srb_, reach_srb_, gather_srb_;
  Diligent::RefCntAutoPtr<Diligent::IBuffer> constants_;
  Diligent::RefCntAutoPtr<Diligent::ITexture> half_, far_, near_;
  // Of 8x8 pixels of half_: their largest disc, and the largest that reaches them.
  Diligent::RefCntAutoPtr<Diligent::ITexture> tiles_, tile_reach_;
  std::map<Diligent::TEXTURE_FORMAT, Pass> apply_;
};

}  // namespace native_x_renderer
