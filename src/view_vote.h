// NativeXRenderer - the camera most of a view's draws have (internal, D-next).
//
// Most of a view's draws have the world's camera in their constants, some their own object's space or another
// projection (a spotlight's): the camera most of them give is the view's, and its matrix goes from the world's space.

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "ao.h"

namespace native_x_renderer {

class ViewVote {
 public:
  struct View {
    AmbientOcclusion::Camera camera;
    float z_min = 0.0f, z_max = 1.0f;  // the viewport's depth range
  };

  void Add(const View& view) {
    auto same = std::find_if(votes_.begin(), votes_.end(), [&](const Vote& vote) { return Same(vote.view, view); });
    if (same != votes_.end()) {
      ++same->count;
    } else if (votes_.size() < 64) {
      votes_.push_back({view, 1});
    }
  }
  // False: no draw gave one.
  bool Result(View& view) const {
    auto most = std::max_element(votes_.begin(), votes_.end(),
                                 [](const Vote& a, const Vote& b) { return a.count < b.count; });
    if (most == votes_.end()) return false;
    view = most->view;
    return true;
  }
  void Clear() { votes_.clear(); }

 private:
  struct Vote {
    View view;
    uint32_t count;
  };
  static bool Same(const View& a, const View& b) {
    const AmbientOcclusion::Camera &c = a.camera, &d = b.camera;
    if (a.z_min != b.z_min || a.z_max != b.z_max || std::abs(c.tan_half_fov_x - d.tan_half_fov_x) > 0.001f ||
        std::abs(c.tan_half_fov_y - d.tan_half_fov_y) > 0.001f ||
        std::abs(c.linearize_mul - d.linearize_mul) > 0.02f * std::abs(d.linearize_mul) ||
        std::abs(c.linearize_add - d.linearize_add) > 0.02f) {
      return false;
    }
    for (size_t i = 0; i < c.view.size(); ++i) {
      if (std::abs(c.view[i] - d.view[i]) > (i % 4 == 3 ? 0.01f : 0.001f)) return false;
    }
    return true;
  }
  std::vector<Vote> votes_;
};

}  // namespace native_x_renderer
