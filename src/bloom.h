// NativeXRenderer - the bloom spread as through a lens (internal, D-next-29).
//
// A game's bloom is blurred at a fixed small size (320x180 on the console) with a few taps, and its composite enlarges
// it: a short halo with visible steps. Here that picture is spread further, over five sizes and in linear light, so that
// a bright lamp glows far and a dim wall does not, and is given to the composite three times as large, smooth.

#pragma once

#include <array>
#include <cstdint>
#include <map>
#include <utility>

#include "Buffer.h"
#include "DeviceContext.h"
#include "PipelineState.h"
#include "RefCntAutoPtr.hpp"
#include "RenderDevice.h"
#include "ShaderResourceBinding.h"
#include "TextureView.h"

namespace native_x_renderer {

class Bloom {
 public:
  bool Initialize(Diligent::IRenderDevice* device);
  bool active() const { return finish_srb_ != nullptr; }
  // The textures for a bloom of this size; false when they could not be made. On the renderer thread; Draw may be
  // recorded for later.
  bool Prepare(uint32_t width, uint32_t height);
  // The spread bloom as a 2D array of one slice, for a size Prepare returned true for. It is kept: a frame may have
  // several, one after another.
  Diligent::ITextureView* Result(uint32_t width, uint32_t height);
  // Spreads `bloom`, a 2D view of a prepared size. `strength`: the far glow's, 1 as measured.
  void Draw(Diligent::IDeviceContext* context, Diligent::ITextureView* bloom, float strength);

 private:
  static constexpr uint32_t kLevels = 5;
  using Texture = Diligent::RefCntAutoPtr<Diligent::ITexture>;

  Diligent::RefCntAutoPtr<Diligent::IRenderDevice> device_;
  Diligent::RefCntAutoPtr<Diligent::IPipelineState> down_, up_, finish_;
  Diligent::RefCntAutoPtr<Diligent::IShaderResourceBinding> down_srb_, up_srb_, finish_srb_;
  Diligent::RefCntAutoPtr<Diligent::IBuffer> constants_;
  struct Textures {
    std::array<Texture, kLevels> smaller;     // each half the one before, the first half the game's
    std::array<Texture, kLevels - 1> spread;  // the same sizes, with what the smaller ones hold
    Texture result;
  };
  std::map<std::pair<uint32_t, uint32_t>, Textures> textures_;  // by the game's size
};

}  // namespace native_x_renderer
