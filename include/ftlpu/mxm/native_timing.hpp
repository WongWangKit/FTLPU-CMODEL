#pragma once
#include "ftlpu/core/port_config.hpp"
#include <array>
#include <deque>
#include <optional>
#include <vector>

namespace ftlpu::rtl {
// Local time advances only on unfrozen MXM edges. A return is delivered
// directly to the accumulator capture port, without materializing dots,
// partial sums or the down/left register chain.
class MxmTiming {
  struct Return { std::uint64_t due; std::uint16_t tag; };
  struct Wave { std::uint64_t due; std::size_t cell; bool buffer, weight; };
  using Fill = std::array<std::size_t, Config::weight_buffers>;
  std::vector<Fill> fill_, last_read_;
  std::vector<std::deque<Return>> returns_;
  std::deque<Wave> waves_;
  std::uint64_t now_{};
public:
  explicit MxmTiming(const Config& c) : fill_(c.rows*c.columns), last_read_(fill_.size()), returns_(c.columns) {}
  void reset() {
    now_ = 0;
    waves_.clear();
    for (auto& q : returns_) q.clear();
    for (auto& f : fill_) f = {};
    for (auto& f : last_read_) f = {};
  }
  bool idle() const {
    if (!waves_.empty()) return false;
    for (const auto& q : returns_) if (!q.empty()) return false;
    return true;
  }
  void launch(const Config& c, std::uint16_t tag) {
    if (Config::compute_hop != Config::partial_add_stages || Config::result_hop != 1)
      throw std::logic_error("Fast MXM requires aligned native waves");
    // Row zero samples one edge after launch. Final row's partial
    // emerges at Ldot+Ladd-1, then rows return registers and one
    // pre-edge capture. Horizontal propagation adds one per column.
    const auto due = now_ + (c.rows-1)*Config::compute_hop +
        Config::dot_stages + Config::partial_add_stages + c.rows + 1;
    for (std::size_t col=0; col<c.columns; ++col)
      returns_[col].push_back({due+col, tag});
  }
  std::optional<std::uint16_t> capture(std::size_t col) {
    auto& q = returns_[col];
    if (q.empty() || q.front().due != now_) return {};
    const auto tag = q.front().tag;
    q.pop_front();
    return tag;
  }
  // Existing activations advance every column. Weights advance only
  // after the source buffer is full. Check reads before same-edge writes.
  void ingress(const Config& c, std::size_t row, bool buffer, bool weight) {
    waves_.push_back({now_, row*c.columns, buffer, weight});
  }
  void advance(const Config& c) {
    while (!waves_.empty() && waves_.front().due == now_) {
      auto e = waves_.front();
      waves_.pop_front();
      auto& count = fill_[e.cell][e.buffer];
      if (!e.weight && count != c.outputs)
        throw std::logic_error("Fast MXM activation before weight ready");
      auto& read = last_read_[e.cell][e.buffer];
      if (!e.weight) read = now_+1;
      else if (read == now_+1)
        throw std::logic_error("Fast MXM same-buffer activation and load");
      if (e.weight && count < c.outputs) { ++count; continue; }
      if ((e.cell+1)%c.columns) {
        // Advance after all same-edge inputs, including fresh row ingress.
        ++e.cell;
        ++e.due;
        waves_.push_back(e);
      }
    }
    ++now_;
  }
};
} // namespace ftlpu::rtl
