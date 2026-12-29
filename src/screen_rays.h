// NativeXRenderer - the floor's reflections from the view alone (D-next-40), for graphics cards without ray
// queries (internal).
//
// ray_tracing.h's need the view's scene in an acceleration structure. Here a ray follows the view's own depth: what
// the view shows is mirrored, what is out of it or hidden is not.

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
#include "Texture.h"
#include "TextureView.h"

#include "ao.h"
#include "world_vote.h"

namespace native_x_renderer {

class ScreenRays {
 public:
  // kAlone: an effect in the view's place. kRows: on every other two rows only, so that one picture has the view with
  // and without it.
  enum class Debug : uint32_t { kOff, kAlone, kRows };

  bool Initialize(Diligent::IRenderDevice* device);
  bool active() const { return trace_.srb && blur_.srb; }
  // Adds to `color`, whose own texture `color_srv` is, what the floor mirrors by `strength`.
  void Draw(Diligent::IDeviceContext* context, Diligent::ITextureView* color, Diligent::ITextureView* color_srv,
            Diligent::ITextureView* depth, const AmbientOcclusion::Camera& camera, float z_min, float z_max,
            const WorldVote::Matrix& world, float strength, Debug debug);

 private:
  struct Pass {
    Diligent::RefCntAutoPtr<Diligent::IPipelineState> pso;
    Diligent::RefCntAutoPtr<Diligent::IShaderResourceBinding> srb;
  };
  enum class Blend : uint8_t { kAdd, kReplace };
  Pass* CompositePass(Diligent::TEXTURE_FORMAT format, Blend how);
  void Composite(Diligent::IDeviceContext* context, Pass& pass, Diligent::ITextureView* color,
                 Diligent::ITexture* result);
  bool ResultTexture(Diligent::RefCntAutoPtr<Diligent::ITexture>& texture, const char* name, uint32_t width,
                     uint32_t height, Diligent::TEXTURE_FORMAT format);

  Diligent::RefCntAutoPtr<Diligent::IRenderDevice> device_;
  Pass trace_, blur_;
  Diligent::RefCntAutoPtr<Diligent::IBuffer> constants_;
  std::array<Diligent::RefCntAutoPtr<Diligent::ITexture>, 2> results_;
  Diligent::RefCntAutoPtr<Diligent::ITexture> spread_;
  std::map<std::pair<Diligent::TEXTURE_FORMAT, Blend>, Pass> composite_;
};

}  // namespace native_x_renderer
