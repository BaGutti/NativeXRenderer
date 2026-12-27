// NativeXRenderer - dust in the air of the main 3D view (internal, D-next-22).
//
// Motes that float in the game's world, around the camera wherever it goes. A compute shader places them, hides those
// behind the view's depth and lights each with the view's own colors around it, so they show in the beams of light and
// before the haze, and not in the dark. They are then drawn as small soft discs.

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
#include "world_vote.h"

namespace native_x_renderer {

class Dust {
 public:
  bool Initialize(Diligent::IRenderDevice* device);
  bool active() const { return place_srb_ != nullptr; }
  // Adds the dust to `color`, whose own texture `color_srv` is. `seconds`: the time that moves it.
  void Draw(Diligent::IDeviceContext* context, Diligent::ITextureView* color, Diligent::ITextureView* color_srv,
            Diligent::ITextureView* depth, const AmbientOcclusion::Camera& camera, float z_min, float z_max,
            const WorldVote::Matrix& world, float strength, float seconds);

 private:
  struct Pass {
    Diligent::RefCntAutoPtr<Diligent::IPipelineState> pso;
    Diligent::RefCntAutoPtr<Diligent::IShaderResourceBinding> srb;
  };
  Pass* DrawPass(Diligent::TEXTURE_FORMAT format);

  Diligent::RefCntAutoPtr<Diligent::IRenderDevice> device_;
  Diligent::RefCntAutoPtr<Diligent::IPipelineState> place_;
  Diligent::RefCntAutoPtr<Diligent::IShaderResourceBinding> place_srb_;
  Diligent::RefCntAutoPtr<Diligent::IBuffer> constants_, motes_;
  std::map<Diligent::TEXTURE_FORMAT, Pass> draw_;
};

}  // namespace native_x_renderer
