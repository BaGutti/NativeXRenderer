// NativeXRenderer - the world's camera among a view's draws (internal, D-next-14).
//
// Most of a view's draws have the world's camera in their constants, some their own object's: the one most of them
// give is the world's.

#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace native_x_renderer {

class WorldVote {
 public:
  using Matrix = std::array<float, 12>;  // AmbientOcclusion::Camera::view's

  void Add(const Matrix& view) {
    for (auto& [matrix, votes] : votes_) {
      bool same = true;
      for (size_t i = 0; same && i < matrix.size(); ++i) {
        same = std::abs(matrix[i] - view[i]) <= (i % 4 == 3 ? 0.01f : 0.001f);
      }
      if (same) {
        ++votes;
        return;
      }
    }
    if (votes_.size() < 64) votes_.push_back({view, 1});
  }
  // The world's space to view space, 0 for none.
  Matrix Result() const {
    Matrix world{};
    uint32_t most = 0;
    for (const auto& [matrix, votes] : votes_) {
      if (votes > most) {
        most = votes;
        world = matrix;
      }
    }
    return world;
  }
  void Clear() { votes_.clear(); }

 private:
  std::vector<std::pair<Matrix, uint32_t>> votes_;
};

}  // namespace native_x_renderer
