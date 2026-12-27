// NativeXRenderer - the light above white (internal, D-next-28).
//
// A game that draws its scene in 8 bits cuts whatever is brighter than white: a flame, a lamp or a lit shirt becomes a
// flat patch. Here the main 3D view is drawn in floats, and at its end the brightest part of the range is bent so that
// what was above white fits below it, before the game's own screen effects.

#pragma once

#include <map>

#include "Buffer.h"
#include "DeviceContext.h"
#include "PipelineState.h"
#include "RefCntAutoPtr.hpp"
#include "RenderDevice.h"
#include "ShaderResourceBinding.h"
#include "TextureView.h"

namespace native_x_renderer {

class Highlights {
 public:
  bool Initialize(Diligent::IRenderDevice* device);
  bool active() const { return constants_ != nullptr; }
  // The scene in floats `source` into `target`, of its size. `strength`: how much of the range is bent, 1 as measured.
  void Draw(Diligent::IDeviceContext* context, Diligent::ITextureView* source, Diligent::ITextureView* target,
            float strength);

 private:
  struct Pass {
    Diligent::RefCntAutoPtr<Diligent::IPipelineState> pso;
    Diligent::RefCntAutoPtr<Diligent::IShaderResourceBinding> srb;
  };
  Pass* PassFor(Diligent::TEXTURE_FORMAT format);

  Diligent::RefCntAutoPtr<Diligent::IRenderDevice> device_;
  Diligent::RefCntAutoPtr<Diligent::IBuffer> constants_;
  std::map<Diligent::TEXTURE_FORMAT, Pass> passes_;
};

}  // namespace native_x_renderer
