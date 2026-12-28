// NativeXRenderer - a game's textures from a pack of larger ones (D-next-28).
//
// A pack is a folder of DDS files in BC7 with their mips, each named by the hash of the texture it stands for (D176's:
// 16 hexadecimal digits, then anything; subfolders too). D176's folder is for a few images, all decoded at the start
// and kept; a pack has thousands, of which a scene draws some hundreds:
// - the folder is listed on a worker thread when the setting is first on;
// - a file is read, on the same threads, the first time its texture is drawn, and the game's own drawn until it is
//   ready;
// - the textures stay within a budget of memory: those not drawn for longest go first, files read above most of the
//   budget leave their largest level out, and with everything in use no more are read.

#pragma once

#include <array>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "RefCntAutoPtr.hpp"
#include "RenderDevice.h"
#include "Texture.h"

namespace native_x_renderer {

class HdTextures {
 public:
  ~HdTextures();

  void Initialize(Diligent::IRenderDevice* device);
  // On the renderer thread, once a frame: the files read since are made textures, and those over the budget let go.
  void BeginFrame();
  // The view of the pack's texture for `hash`, or null when it has none or it is not ready. `base_only_width`: not 0
  // for a texture sampled without its mips, its own width: the level at most twice as wide is given, as a larger one
  // would skip texels.
  Diligent::ITextureView* Find(uint64_t hash, uint32_t base_only_width);

 private:
  struct Level {
    size_t offset = 0;
    uint32_t width = 0, height = 0;
  };
  struct File {
    uint64_t hash = 0;
    std::vector<uint8_t> bytes;
    std::vector<Level> levels;  // empty: not a texture this can draw
  };
  struct Request {
    uint64_t hash = 0;
    std::filesystem::path path;
    bool smaller = false;  // without its largest level
  };
  enum class State : uint8_t { kOnDisk, kReading, kReady, kUnusable };
  struct Entry {
    std::filesystem::path path;
    State state = State::kOnDisk;
    uint32_t width = 0;
    uint64_t bytes = 0, last_used = 0;
    Diligent::RefCntAutoPtr<Diligent::ITexture> texture;
    Diligent::ITextureView* view = nullptr;
    Diligent::RefCntAutoPtr<Diligent::ITextureView> base_view;  // for a texture sampled without its mips
    uint32_t base_level = 0;
  };

  void Work();
  static void List(const std::filesystem::path& folder, std::unordered_map<uint64_t, Entry>& entries);
  static File Read(const Request& request);
  void Make(const File& file);
  void LetGo(Entry& entry);

  Diligent::IRenderDevice* device_ = nullptr;
  uint64_t budget_ = 0;
  bool on_ = false, listing_ = false;
  uint64_t frame_ = 0, bytes_ = 0;
  uint32_t reading_ = 0;
  uint64_t logged_frame_ = 0;
  std::unordered_map<uint64_t, Entry> entries_;  // the renderer thread's
  // Let go while queued draws may still name their views, freed some frames later.
  std::vector<std::pair<uint64_t, Diligent::RefCntAutoPtr<Diligent::ITexture>>> retired_;

  std::array<std::thread, 2> workers_;
  std::mutex mutex_;  // guards what follows
  std::condition_variable wake_;
  bool stop_ = false;
  std::filesystem::path to_list_;
  std::unordered_map<uint64_t, Entry> listed_;
  bool list_ready_ = false;
  std::deque<Request> requests_;
  std::vector<File> ready_;
};

}  // namespace native_x_renderer
