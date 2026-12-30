// NativeXRenderer - the floor's reflections (D-next-40) and the shadows where things touch (D-next-41) from the view
// alone, for graphics cards without ray queries (internal).
//
// ray_tracing.h's need the view's scene in an acceleration structure. Here a ray follows the view's own depth: what
// the view shows is mirrored or casts a shadow, what is out of it or hidden does not.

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

  bool Initialize(Diligent::IRenderDevice* device, bool reflections, bool shadows);
  bool reflects() const { return trace_.srb && blur_.srb; }
  bool shades() const { return shade_.srb && shade_blur_.srb; }
  bool active() const { return reflects() || shades(); }
  // Darkens `color`, whose own texture `color_srv` is, by `shadows`, then adds what the floor mirrors by `strength`.
  void Draw(Diligent::IDeviceContext* context, Diligent::ITextureView* color, Diligent::ITextureView* color_srv,
            Diligent::ITextureView* depth, const AmbientOcclusion::Camera& camera, float z_min, float z_max,
            const WorldVote::Matrix& world, float strength, float shadows, Debug debug);

 private:
  struct Pass {
    Diligent::RefCntAutoPtr<Diligent::IPipelineState> pso;
    Diligent::RefCntAutoPtr<Diligent::IShaderResourceBinding> srb;
  };
  enum class Blend : uint8_t { kAdd, kMultiply, kReplace };
  Pass* CompositePass(Diligent::TEXTURE_FORMAT format, Blend how);
  void Composite(Diligent::IDeviceContext* context, Pass& pass, Diligent::ITextureView* color,
                 Diligent::ITexture* result);
  bool ResultTexture(Diligent::RefCntAutoPtr<Diligent::ITexture>& texture, const char* name, uint32_t width,
                     uint32_t height, Diligent::TEXTURE_FORMAT format);

  Diligent::RefCntAutoPtr<Diligent::IRenderDevice> device_;
  Pass trace_, blur_, shade_, shade_blur_;
  Diligent::RefCntAutoPtr<Diligent::IBuffer> constants_;
  std::array<Diligent::RefCntAutoPtr<Diligent::ITexture>, 2> results_;
  Diligent::RefCntAutoPtr<Diligent::ITexture> spread_;
  std::array<Diligent::RefCntAutoPtr<Diligent::ITexture>, 2> shades_;
  std::map<std::pair<Diligent::TEXTURE_FORMAT, Blend>, Pass> composite_;
};

}  // namespace native_x_renderer
