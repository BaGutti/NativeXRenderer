// NativeXRenderer - what floats in the air of the main 3D view: dust (internal, D-next-25) and smoke (D-next-26).
//
// Motes that float in the game's world, around the camera wherever it goes. A compute shader places them, hides those
// behind the view's depth and lights each with the view's own colors around it, so they show in the beams of light and
// before the haze, and not in the dark. They are then drawn as small soft discs.
//
// The smoke is in the light only: what the game's translucent draws (beams, haze) added over the surfaces, known from
// the ambient occlusion's copy of them (D188), gets the thick and thin places of a smoke that rises through the world.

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

class Smoke {
 public:
  bool Initialize(Diligent::IRenderDevice* device);
  bool active() const { return srb_ != nullptr; }
  // `surfaces`: the view's targets of the ambient occlusion, whose CopySurfaces ran in this view.
  void Draw(Diligent::IDeviceContext* context, Diligent::ITextureView* color, Diligent::ITextureView* color_srv,
            Diligent::ITextureView* depth, const AmbientOcclusion::Targets& surfaces,
            const AmbientOcclusion::Camera& camera, float z_min, float z_max, const WorldVote::Matrix& world,
            float strength, float seconds);

 private:
  struct Pass {
    Diligent::RefCntAutoPtr<Diligent::IPipelineState> pso;
    Diligent::RefCntAutoPtr<Diligent::IShaderResourceBinding> srb;
  };
  Pass* ApplyPass(Diligent::TEXTURE_FORMAT format);

  Diligent::RefCntAutoPtr<Diligent::IRenderDevice> device_;
  Diligent::RefCntAutoPtr<Diligent::IPipelineState> pso_;
  Diligent::RefCntAutoPtr<Diligent::IShaderResourceBinding> srb_;
  Diligent::RefCntAutoPtr<Diligent::IBuffer> constants_;
  Diligent::RefCntAutoPtr<Diligent::ITexture> change_;
  std::map<Diligent::TEXTURE_FORMAT, Pass> apply_;
};

}  // namespace native_x_renderer
