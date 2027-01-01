// NativeXRenderer - see hd_textures.h.

#include "hd_textures.h"
#include "settings.h"

#include <rex/logging/log_category.h>
#include <rex/platform/file.h>
#include <rex/string/text.h>

#include <algorithm>
#include <cctype>
#include <cstring>
#include <format>
#include <fstream>
#include <iterator>

namespace native_x_renderer {

using namespace Diligent;

namespace {

constexpr uint64_t kMegabyte = 1024 * 1024;
constexpr uint64_t kUploadPerFrame = 24 * kMegabyte;  // so that a new scene's textures do not make one long frame
constexpr uint64_t kFramesInFlight = 8;
constexpr uint64_t kIdleFrames = 120;   // a texture drawn more recently is in use
constexpr uint32_t kMostReading = 64;
constexpr uint32_t kFourCcDx10 = 0x30315844, kDxgiBc7Unorm = 98;
constexpr size_t kHeader = 4 + 124 + 20;

bool HashOf(const std::filesystem::path& file, uint64_t& hash) {
  const std::string stem = file.stem().string();
  if (stem.size() < 16 || (stem.size() > 16 && std::isxdigit(uint8_t(stem[16])))) return false;
  if (!std::all_of(stem.begin(), stem.begin() + 16, [](char c) { return std::isxdigit(uint8_t(c)); })) return false;
  hash = std::strtoull(stem.substr(0, 16).c_str(), nullptr, 16);
  return true;
}

uint64_t LevelBytes(uint32_t width, uint32_t height) {
  return uint64_t((width + 3) / 4) * ((height + 3) / 4) * 16;
}

}  // namespace

HdTextures::~HdTextures() {
  {
    std::lock_guard lock(mutex_);
    stop_ = true;
  }
  wake_.notify_all();
  for (std::thread& worker : workers_) {
    if (worker.joinable()) worker.join();
  }
}

void HdTextures::Initialize(IRenderDevice* device) {
  if (device->GetDeviceInfo().Features.TextureCompressionBC != DEVICE_FEATURE_STATE_ENABLED) {
    REXLOG_INFO("[native_x_renderer] HD textures: not on this device, which has no BC7");
    return;
  }
  device_ = device;
  // A card whose whole memory the processor sees (resizable BAR) has it counted as unified, not as local.
  const GraphicsAdapterInfo& adapter = device->GetAdapterInfo();
  const uint64_t card = adapter.Memory.LocalMemory +
                        (adapter.Type == ADAPTER_TYPE_INTEGRATED ? 0 : adapter.Memory.UnifiedMemory);
  const int32_t asked = GetSettings().hd_textures_memory.Get();
  budget_ = asked > 0 ? uint64_t(asked) * kMegabyte : std::clamp(card / 4, 512 * kMegabyte, 6144 * kMegabyte);
}

void HdTextures::List(const std::filesystem::path& folder, std::unordered_map<uint64_t, Entry>& entries) {
  std::error_code error;
  std::vector<std::pair<uint64_t, std::filesystem::path>> files;
  for (auto it = std::filesystem::recursive_directory_iterator(
           folder, std::filesystem::directory_options::skip_permission_denied, error);
       !error && it != std::filesystem::recursive_directory_iterator(); it.increment(error)) {
    uint64_t hash;
    if (it->path().extension() == ".dds" && HashOf(it->path(), hash)) files.emplace_back(hash, it->path());
  }
  // One file a hash: the first by its path, so that a pack always looks the same.
  std::sort(files.begin(), files.end(), [](const auto& a, const auto& b) { return a.second < b.second; });
  entries.reserve(files.size());
  for (auto& [hash, path] : files) entries.try_emplace(hash).first->second.path = path;
}

HdTextures::File HdTextures::Read(const Request& request) {
  File file;
  file.hash = request.hash;
  std::ifstream in(request.path, std::ios::binary | std::ios::ate);
  if (!in) return file;
  const std::streamoff size = in.tellg();
  if (size < std::streamoff(kHeader)) return file;
  in.seekg(0);
  uint32_t header[kHeader / 4];
  in.read(reinterpret_cast<char*>(header), kHeader);
  uint32_t height = header[3], width = header[4], count = std::max(1u, header[7]);
  if (!in || std::memcmp(header, "DDS ", 4) != 0 || header[21] != kFourCcDx10 || header[32] != kDxgiBc7Unorm ||
      !width || !height || width > 8192 || height > 8192 || (width & 3) || (height & 3) || count > 14) {
    return file;
  }
  std::vector<Level> levels;
  uint64_t at = 0;
  for (uint32_t level = 0; level < count; ++level) {
    levels.push_back({size_t(at), width, height});
    at += LevelBytes(width, height);
    width = std::max(1u, width / 2);
    height = std::max(1u, height / 2);
  }
  if (uint64_t(size) < kHeader + at) return file;
  size_t skip = 0;
  if (request.smaller && levels.size() > 1 && !(levels[1].width & 3) && !(levels[1].height & 3)) {
    skip = levels[1].offset;
    levels.erase(levels.begin());
    for (Level& level : levels) level.offset -= skip;
  }
  file.bytes.resize(size_t(at) - skip);
  in.seekg(std::streamoff(kHeader + skip));
  in.read(reinterpret_cast<char*>(file.bytes.data()), std::streamsize(file.bytes.size()));
  if (in) file.levels = std::move(levels);
  return file;
}

void HdTextures::Work() {
  std::unique_lock lock(mutex_);
  for (;;) {
    wake_.wait(lock, [this] { return stop_ || !to_list_.empty() || !requests_.empty(); });
    if (stop_) return;
    if (!to_list_.empty()) {
      const std::filesystem::path folder = std::exchange(to_list_, {});
      lock.unlock();
      std::unordered_map<uint64_t, Entry> entries;
      List(folder, entries);
      REXLOG_INFO("[native_x_renderer] HD textures: {} in {}", entries.size(), folder.string());
      lock.lock();
      listed_ = std::move(entries);
      list_ready_ = true;
      continue;
    }
    const Request request = std::move(requests_.front());
    requests_.pop_front();
    lock.unlock();
    File file = Read(request);
    if (file.levels.empty()) {
      REXLOG_WARN("[native_x_renderer] HD textures: {} is not a BC7 DDS file this can draw", request.path.string());
    }
    lock.lock();
    ready_.push_back(std::move(file));
  }
}

void HdTextures::LetGo(Entry& entry) {
  if (entry.texture) retired_.emplace_back(frame_, std::move(entry.texture));
  bytes_ -= entry.bytes;
  entry.texture.Release();
  entry.base_view.Release();
  entry.base_level = 0;
  entry.view = nullptr;
  entry.bytes = 0;
  entry.state = State::kOnDisk;
}

void HdTextures::Make(const File& file) {
  auto it = entries_.find(file.hash);
  if (it == entries_.end()) return;
  Entry& entry = it->second;
  entry.state = on_ ? State::kUnusable : State::kOnDisk;
  if (!on_) return;  // turned off while it was read
  if (file.levels.empty()) return;
  TextureDesc desc;
  const std::string name = std::format("NativeXRenderer HD texture {:016X}", file.hash);
  desc.Name = name.c_str();
  desc.Type = RESOURCE_DIM_TEX_2D_ARRAY;  // what a 1D or 2D binding samples, as the guest textures
  desc.Width = file.levels[0].width;
  desc.Height = file.levels[0].height;
  desc.ArraySize = 1;
  desc.MipLevels = uint32_t(file.levels.size());
  desc.Format = TEX_FORMAT_BC7_UNORM;
  desc.Usage = USAGE_IMMUTABLE;
  desc.BindFlags = BIND_SHADER_RESOURCE;
  std::vector<TextureSubResData> data;
  for (const Level& level : file.levels) {
    data.push_back(TextureSubResData{file.bytes.data() + level.offset, uint64_t((level.width + 3) / 4) * 16});
  }
  TextureData initial{data.data(), uint32_t(data.size())};
  device_->CreateTexture(desc, &initial, &entry.texture);
  if (!entry.texture) {
    REXLOG_WARN("[native_x_renderer] HD textures: {:016X} ({}x{}) could not be made a texture", file.hash, desc.Width,
                desc.Height);
    return;
  }
  entry.view = entry.texture->GetDefaultView(TEXTURE_VIEW_SHADER_RESOURCE);
  entry.width = desc.Width;
  entry.bytes = file.bytes.size();
  entry.last_used = frame_;
  entry.state = State::kReady;
  bytes_ += entry.bytes;
}

void HdTextures::BeginFrame() {
  ++frame_;
  std::erase_if(retired_, [&](const auto& r) { return frame_ - r.first > kFramesInFlight; });
  if (!device_) return;
  const bool on = GetSettings().hd_textures.Get();
  if (!on) {
    if (on_) {
      for (auto& [hash, entry] : entries_) {
        if (entry.state == State::kReady) LetGo(entry);
      }
      on_ = false;
    }
  } else if (!on_) {
    on_ = true;
    if (!listing_) {
      std::filesystem::path folder = rex::string::to_path(GetSettings().hd_textures_folder.Get());
      if (folder.is_relative()) folder = rex::platform::GetExecutableFolder() / folder;
      listing_ = true;
      {
        std::lock_guard lock(mutex_);
        to_list_ = std::move(folder);
      }
      for (std::thread& worker : workers_) worker = std::thread([this] { Work(); });
      wake_.notify_one();
    }
  }
  std::vector<File> made;
  {
    std::lock_guard lock(mutex_);
    if (list_ready_) {
      entries_ = std::move(listed_);
      list_ready_ = false;
    }
    uint64_t upload = 0;
    size_t taken = 0;
    while (taken < ready_.size() && upload < kUploadPerFrame) upload += ready_[taken++].bytes.size();
    made.assign(std::make_move_iterator(ready_.begin()), std::make_move_iterator(ready_.begin() + ptrdiff_t(taken)));
    ready_.erase(ready_.begin(), ready_.begin() + ptrdiff_t(taken));
  }
  for (const File& file : made) {
    --reading_;
    Make(file);
  }
  if (bytes_ > budget_ - budget_ / 8) {
    // Those not drawn for longest, down to three quarters of the budget.
    std::vector<Entry*> idle;
    for (auto& [hash, entry] : entries_) {
      if (entry.state == State::kReady && frame_ - entry.last_used > kIdleFrames) idle.push_back(&entry);
    }
    std::sort(idle.begin(), idle.end(), [](const Entry* a, const Entry* b) { return a->last_used < b->last_used; });
    for (Entry* entry : idle) {
      if (bytes_ <= budget_ - budget_ / 4) break;
      LetGo(*entry);
    }
  }
  if (on && !entries_.empty() && frame_ - logged_frame_ >= 3600) {
    logged_frame_ = frame_;
    REXLOG_INFO("[native_x_renderer] HD textures: {} MB of {} MB", bytes_ / kMegabyte, budget_ / kMegabyte);
  }
}

ITextureView* HdTextures::Find(uint64_t hash, uint32_t base_only_width) {
  if (!on_ || entries_.empty()) return nullptr;
  auto it = entries_.find(hash);
  if (it == entries_.end()) return nullptr;
  Entry& entry = it->second;
  entry.last_used = frame_;
  if (entry.state == State::kOnDisk) {
    if (reading_ >= kMostReading || bytes_ > budget_ - budget_ / 8) return nullptr;
    entry.state = State::kReading;
    ++reading_;
    {
      std::lock_guard lock(mutex_);
      requests_.push_back({hash, entry.path, bytes_ > budget_ / 2});
    }
    wake_.notify_one();
    return nullptr;
  }
  if (entry.state != State::kReady) return nullptr;
  if (!base_only_width || entry.width <= base_only_width * 2) return entry.view;
  if (!entry.base_view) {
    const uint32_t levels = entry.texture->GetDesc().MipLevels;
    while (entry.base_level + 1 < levels && (entry.width >> entry.base_level) > base_only_width * 2) ++entry.base_level;
    TextureViewDesc desc;
    desc.ViewType = TEXTURE_VIEW_SHADER_RESOURCE;
    desc.MostDetailedMip = entry.base_level;
    desc.NumMipLevels = 1;
    entry.texture->CreateView(desc, &entry.base_view);
  }
  return entry.base_view ? entry.base_view.RawPtr() : entry.view;
}

}  // namespace native_x_renderer
