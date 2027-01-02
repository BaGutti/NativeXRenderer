// NativeXRenderer - the main 3D view's scene in a ray tracing acceleration structure (internal, D-next-15).
//
// A game's draws give no scene: only vertex shaders, their constants and guest memory. Each draw's own translated
// vertex shader is run again as a compute shader (spirv::MakePositionComputeShader), whatever it does (bones, morphs),
// and its clip space positions are taken back to view space with the draw's own projection. All of a view's triangles
// go into one bottom level structure, built again for every view, so nothing has to be recognized from one frame to
// the next. The space is the view's: the camera at the origin, x right, y up, z the view's depth (clip w).
//
// The ambient occlusion can shoot its rays through it (ao.h, D-next-16). The debug view shows whether the scene is
// whole: a ray per pixel compared with the game's depth.

#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "BottomLevelAS.h"
#include "Buffer.h"
#include "BufferView.h"
#include "DeviceContext.h"
#include "PipelineState.h"
#include "RefCntAutoPtr.hpp"
#include "RenderDevice.h"
#include "Shader.h"
#include "ShaderResourceBinding.h"
#include "Texture.h"
#include "TextureView.h"
#include "TopLevelAS.h"

#include "ao.h"
#include "world_vote.h"

namespace native_x_renderer {

class RayTracing {
 public:
  enum class Debug { kOff, kDistance, kNormals, kMatch, kReflections, kBounce, kShadows };
  using Matrix = WorldVote::Matrix;
  static Debug ParseDebug(std::string_view name);
  // Whether the settings ask for a scene: a debug view, the ambient occlusion's rays (D-next-16) or
  // the reflections (D-next-17).
  static bool Wanted();

  // A vertex shader's compute pipeline, compiled by DiligentCore's threads.
  struct VertexPipeline {
    Diligent::RefCntAutoPtr<Diligent::IPipelineState> pso;
    Diligent::RefCntAutoPtr<Diligent::IShaderResourceBinding> srb;
    Diligent::RefCntAutoPtr<Diligent::IBuffer> float_constants;
    bool ready = false, failed = false;
  };
  // A draw's specular map, to draw how much each pixel shines (D-next-18).
  struct GlossPipeline {
    Diligent::RefCntAutoPtr<Diligent::IPipelineState> pso;
    Diligent::RefCntAutoPtr<Diligent::IShaderResourceBinding> srb;
    Diligent::RefCntAutoPtr<Diligent::IBuffer> float_constants;
    bool failed = false;
  };
  struct Gloss {
    Diligent::RefCntAutoPtr<Diligent::ITextureView> map;  // null: none
    Diligent::IShader* shader = nullptr;                  // the draw's vertex shader
    uint32_t location = 0;                                // of its output with the map's coordinates
    float color[4] = {};
    Diligent::Viewport viewport;
    GlossPipeline* pipeline = nullptr;  // null while it is not ready
  };
  struct Draw {
    VertexPipeline* pipeline = nullptr;
    Diligent::IBuffer* index_buffer = nullptr;  // null: not indexed
    uint64_t index_offset = 0;
    bool index_16bit = false, strip = false, restart = false;
    uint8_t undrawn = 0;  // the side of its triangles the game does not draw: 0 none, 1 the back, 2 the front
    bool unlit = false;  // its colors take none of the stage's light (D-next-50)
    bool shiny = false;  // its pixel shader samples a cube texture: a material the game gives reflections (D-next-18)
    Gloss gloss;
    uint32_t vertex_count = 0;
    float view_scale[2] = {};  // view x and y from clip x and y: the tangents of the projection's half fields of view,
    // 0 for the view's own
    size_t data = 0;  // in View::data: the float, system, bool/loop and fetch constants
    uint32_t float_size = 0;
  };
  // A view's draws with their constants.
  struct View {
    std::vector<Draw> draws;
    std::vector<uint8_t> data;
    uint32_t triangles = 0;
    Matrix world{};  // the world's space to view space, 0 for none
  };
  // Why a depth-writing draw of the view is not in the scene.
  enum Skip : uint32_t { kSkipPrimitive, kSkipTextures, kSkipCutout, kSkipCamera, kSkipShader, kSkipFull, kSkipCount };

  bool Initialize(Diligent::IRenderDevice* device, Debug debug);
  bool active() const { return active_; }
  bool debug_reflections() const { return debug_ >= Debug::kReflections; }
  bool debug() const { return debug_ != Debug::kOff; }

  // The renderer's thread: a view's draws, collected.
  void SetBuffers(Diligent::IBufferView* shared_memory, uint32_t system_size, uint32_t bool_loop_size,
                  uint32_t fetch_size);
  VertexPipeline* PipelineFor(Diligent::IShader* shader, uint32_t float_size);
  void Add(Draw draw, const void* floats, const void* system, const void* bool_loop, const void* fetch);
  void Skipped(Skip why) { ++skipped_[why]; }
  void Clear();
  // A draw's own space to view space (D-next-17).
  void VoteWorld(const Matrix& view) { world_vote_.Add(view); }
  // The view's draws, `camera` its projection. `keep`: the view goes on, and is taken again with them.
  std::shared_ptr<const View> Take(const AmbientOcclusion::Camera& camera, bool keep = false);

  // The thread that records: the positions, the structures, the debug view into `color`.
  void MakePositions(Diligent::IDeviceContext* context, std::shared_ptr<const View> view);
  void Build(Diligent::IDeviceContext* context);
  // The structure last built, null when that view had nothing.
  Diligent::ITopLevelAS* scene() const { return built_triangles_ ? tlas_.RawPtr() : nullptr; }
  // Its triangles' corners in view space, three each; w over z is their draw's `undrawn`, and 4 more where it is `unlit`.
  Diligent::IBufferView* positions() const {
    return positions_ ? positions_->GetDefaultView(Diligent::BUFFER_VIEW_SHADER_RESOURCE) : nullptr;
  }
  void DrawDebug(Diligent::IDeviceContext* context, Diligent::ITextureView* color, Diligent::ITextureView* depth,
                 const AmbientOcclusion::Camera& camera, float z_min, float z_max);

  // D-next-17: the floor's reflections of the view, added to `color` (whose own texture `color_srv` is). `world`:
  // View::world.
  bool InitializeReflections();
  bool reflects() const { return reflect_.srb != nullptr; }
  // D-next-19: and the light that bounces, `bounce` its strength; both from the view's color as the game drew it.
  bool bounces() const { return bounce_.srb != nullptr; }
  // D-next-20: and the shadows of the lights over the stage, `shadows` their strength, which darken it.
  bool shades() const { return shadow_.srb != nullptr; }
  // For the GPU times by pass (native_x_renderer_gpu_passes): called on the recording thread where a part of
  // DrawReflections starts.
  enum class Part { kSeen, kShadows, kBounce, kMaterials, kReflections, kFilter };
  void OnPart(std::function<void(Diligent::IDeviceContext*, Part)> on_part) { on_part_ = std::move(on_part); }
  void DrawReflections(Diligent::IDeviceContext* context, Diligent::ITextureView* color,
                       Diligent::ITextureView* color_srv, Diligent::ITextureView* depth,
                       const AmbientOcclusion::Camera& camera, float z_min, float z_max, const Matrix& world,
                       float strength, float bounce, float shadows, RayQuality quality);

  // For the log, since the last call.
  std::string TakeStats();

 private:
  void Start(Diligent::IDeviceContext* context, Part part) {
    if (on_part_) on_part_(context, part);
  }
  std::function<void(Diligent::IDeviceContext*, Part)> on_part_;
  struct Pass {
    Diligent::RefCntAutoPtr<Diligent::IPipelineState> pso;
    Diligent::RefCntAutoPtr<Diligent::IShaderResourceBinding> srb;
  };
  struct ReflectConstants;
  // `known`: the surfaces the shadows found in this view, null when they are off.
  bool TraceBounce(Diligent::IDeviceContext* context, ReflectConstants& constants, Diligent::ITextureView* color,
                   Diligent::ITextureView* depth, Diligent::ITexture* known);
  bool TraceShadows(Diligent::IDeviceContext* context, ReflectConstants& constants, Diligent::ITextureView* color,
                    Diligent::ITextureView* depth);
  GlossPipeline* GlossPipelineFor(const Draw& draw);
  void DrawGloss(Diligent::IDeviceContext* context, Diligent::ITextureView* depth, uint32_t width, uint32_t height);
  bool Reserve(uint32_t triangles);
  enum class Blend { kReplace, kAdd, kMultiply };
  Pass* CompositePass(Diligent::TEXTURE_FORMAT format, Blend how);
  void Composite(Diligent::IDeviceContext* context, Pass& pass, Diligent::ITextureView* color,
                 Diligent::ITextureView* result);
  bool ResultTexture(Diligent::RefCntAutoPtr<Diligent::ITexture>& texture, const char* name, uint32_t width,
                     uint32_t height, Diligent::TEXTURE_FORMAT format);
  void ReadCounters(Diligent::IDeviceContext* context);

  Diligent::RefCntAutoPtr<Diligent::IRenderDevice> device_;
  bool active_ = false;
  Debug debug_ = Debug::kOff;
  bool failed_ = false;  // the recording thread's

  // The renderer's thread.
  Diligent::IBufferView* shared_memory_ = nullptr;
  std::array<uint32_t, 3> sizes_{};  // system, bool/loop, fetch
  std::array<Diligent::RefCntAutoPtr<Diligent::IBuffer>, 3> constants_;
  Diligent::RefCntAutoPtr<Diligent::IBuffer> draw_constants_;
  std::unordered_map<Diligent::IShader*, std::unique_ptr<VertexPipeline>> pipelines_;
  std::map<std::tuple<Diligent::IShader*, uint32_t, bool>, GlossPipeline> gloss_pipelines_;
  std::shared_ptr<View> view_ = std::make_shared<View>();
  std::array<uint32_t, kSkipCount> skipped_{};
  WorldVote world_vote_;
  uint64_t views_ = 0, draws_ = 0, triangles_ = 0;

  // The recording thread.
  Pass expand_;
  Pass near_;  // D-next-22
  std::map<Diligent::IBuffer*, Diligent::RefCntAutoPtr<Diligent::IShaderResourceBinding>> expand_srbs_;
  Diligent::RefCntAutoPtr<Diligent::IBuffer> expand_constants_, near_constants_, no_indices_;
  uint32_t capacity_ = 0, built_triangles_ = 0;
  Diligent::RefCntAutoPtr<Diligent::IBuffer> indices_, positions_, scratch_, instances_;
  Diligent::RefCntAutoPtr<Diligent::IBottomLevelAS> blas_;
  Diligent::RefCntAutoPtr<Diligent::ITopLevelAS> tlas_;
  Pass trace_;
  Diligent::RefCntAutoPtr<Diligent::IBuffer> trace_constants_, counters_;
  static constexpr uint32_t kReadbacks = 8;  // frames the counters are read late
  static constexpr uint32_t kCounters = 8;
  std::array<Diligent::RefCntAutoPtr<Diligent::IBuffer>, kReadbacks> readbacks_;
  uint32_t traces_ = 0;
  std::array<uint32_t, kCounters> last_counters_{};
  std::array<std::atomic<uint64_t>, kCounters> pixels_{};
  Diligent::RefCntAutoPtr<Diligent::ITexture> result_;
  std::map<std::pair<Diligent::TEXTURE_FORMAT, Blend>, Pass> composite_;
  Pass reflect_, reflect_keep_, reflect_fill_, reflect_blur_;  // D-next-17
  Pass normals_;                                // D-next-18
  Diligent::RefCntAutoPtr<Diligent::IBuffer> marks_, corners_;
  Diligent::RefCntAutoPtr<Diligent::IBuffer> reflect_constants_, seen_;
  Diligent::RefCntAutoPtr<Diligent::IBuffer> gloss_constants_;
  Diligent::RefCntAutoPtr<Diligent::ITexture> gloss_, spread_;
  std::array<float, 4> gloss_depth_unpack_{};
  std::shared_ptr<const View> built_view_;
  uint32_t reflect_views_ = 0;
  Pass bounce_, bounce_blur_, bounce_apply_;  // D-next-19
  // The views' light and their surfaces, this one's at bounce_turn_ and the last one's; the filter's; the view's size.
  std::array<Diligent::RefCntAutoPtr<Diligent::ITexture>, 2> bounce_history_, bounce_surface_, bounce_work_;
  std::array<Diligent::RefCntAutoPtr<Diligent::ITexture>, 1> bounce_light_;
  std::array<float, 12> last_world_{};  // the last view's, for what is averaged over several
  std::array<float, 4> last_ray_{};
  uint32_t bounce_view_ = 0, bounce_turn_ = 0, bounce_scale_ = 2;
  Pass shadow_;  // D-next-20, its textures as the bounced light's
  std::array<Diligent::RefCntAutoPtr<Diligent::ITexture>, 2> shadow_history_, shadow_surface_, shadow_work_;
  Diligent::RefCntAutoPtr<Diligent::ITexture> shadow_view_;
  uint32_t shadow_last_ = 0, shadow_turn_ = 0, shadow_scale_ = 2;
  std::array<Diligent::RefCntAutoPtr<Diligent::ITexture>, 2> reflections_;
};

}  // namespace native_x_renderer
