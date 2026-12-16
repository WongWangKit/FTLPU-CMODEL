#pragma once
#include "ftlpu/vxm/native_datapath.hpp"
#include <bit>

namespace ftlpu {
// Routing extension: compare original FP32 scores and retain the winning raw
// score/ID together, including signed zero; ordinary native Max canonicalizes
// zero. Each comparison latch retires on the next edge; ordinary chains use
// VxmTile.
class VxmRouteLane {
public:
  struct Candidate {
    float score{};
    std::uint32_t expert{};
    bool valid{};
  };
  void start_route_token() {
    bound_ = {};
    start_route_round();
  }
  void start_route_round() {
    for (auto p : pending_)
      if (p)
        throw std::logic_error("routing comparison still active");
    best_ = {};
  }
  void route_filter(std::size_t chain, Candidate c) {
    if (c.valid && bound_.valid)
      c.valid = c.score < bound_.score ||
                (c.score == bound_.score && c.expert > bound_.expert);
    forward(chain, c);
  }
  std::size_t retire_route_candidates() {
    std::size_t comparisons = 0;
    for (unsigned i = 0; i < 8; ++i) {
      if (!pending_[i])
        continue;
      const auto c = *pending_[i];
      pending_[i].reset();
      if (!c.valid)
        continue;
      comparisons += best_[i].valid;
      if (!best_[i].valid) {
        best_[i] = c;
        continue;
      }
      if (c.score > best_[i].score ||
          (c.score == best_[i].score && c.expert < best_[i].expert))
        best_[i] = c;
    }
    return comparisons;
  }
  void route_merge(std::size_t chain) { forward(0, best_.at(chain)); }
  Candidate finish_route_round() { return bound_ = best_[0]; }

private:
  void forward(std::size_t i, Candidate c) {
    if (pending_.at(i))
      throw std::logic_error("routing comparison latch occupied");
    pending_[i] = c;
  }
  std::array<Candidate, 8> best_{};
  std::array<std::optional<Candidate>, 8> pending_{};
  Candidate bound_{};
};
} // namespace ftlpu
