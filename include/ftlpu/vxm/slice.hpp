#pragma once
#include "ftlpu/core/hemisphere.hpp"
#include "ftlpu/core/stream_port.hpp"
#include "ftlpu/vxm/input_buffer.hpp"
#include "ftlpu/vxm/program.hpp"
#include "ftlpu/vxm/route_lane.hpp"
#include "ftlpu/vxm/route_topk.hpp"
#include "ftlpu/vxm/route_weights.hpp"
#ifdef FTLPU_EXPERIMENTAL_VXM_COLUMNS
#include "ftlpu/vxm/column_engine.hpp"
#endif
#ifdef FTLPU_EXPERIMENTAL_VXM_GROUPS
#include "ftlpu/vxm/group_engine.hpp"
#endif
#include <ostream>

namespace ftlpu {
// Whole-chip adapter: one native RTL tile and resident controller per SL.
// Configuration travels north one SL per edge. SR bytes retain their fixed
// positions. FP32 uses two beats on the SAME stream pair.
class VxmSlice {
public:
  static constexpr std::size_t kTileCount = hw::kTileRows,
                               kRows = hw::kPhysicalVectorBytes, kControlQueues = hw::kVxmColumnsPerDirection;
  static constexpr std::size_t kLanes = rtl::VxmTile::kLanes;
  using InputBuffer = VxmInputBuffer;
  using StreamMatrix = InputBuffer::StreamMatrix;
  using RequiredStreams = std::array<bool, hw::kStreams>;
  struct Output {
    std::size_t stream{}, byte_count{};
    std::array<std::array<std::uint8_t, 4>, kLanes> byte_values{};
#ifdef FTLPU_EXPERIMENTAL_VXM_GROUPS
    std::optional<Hemisphere> destination{};
#endif
  };
  VxmSlice() { reset(); }
  void reset() {
    for (auto &t : tiles_)
      t.reset();
    for (auto &c : controllers_)
      c.reset();
#ifdef FTLPU_EXPERIMENTAL_VXM_COLUMNS
    columns_.clear();
    command_.columns.reset();
#endif
#ifdef FTLPU_EXPERIMENTAL_VXM_GROUPS
    groups_.clear();
    command_.groups.reset();
    group_masks_ = {};
#endif
    controls_ = {};
    issued_stages_ = {};
    arithmetic_stages_ = {};
    launched_ = {};
    finished_.fill(true);
    input_ = {};
    captured_ = {};
    requested_ = {};
    valid_ = {};
    sampled_ = {};
    outputs_ = {};
    required_ = {};
    buffers_ = {};
    route_lanes_ = {};
    input_sources_.fill(Hemisphere::East);
    output_destinations_.fill(Hemisphere::East);
    idle_edges_ = owner_ = cycle_ = command_cycle_ = 0;
    active_ = false;
    topk_ = {};
    weights_ = {};
  }
  bool idle() const {
    if (active_ || topk_.active() || !weights_.idle())
      return false;
    for (unsigned t = 0; t < kTileCount; ++t)
      if (!tile_idle(t) || !buffers_[t].empty())
        return false;
    return true;
  }
  bool command_ready() const { return !owner_ && idle(); }
  void advance_idle(std::size_t n) {
    if (!command_ready()) throw std::logic_error("cannot skip active VXM");
    if (!idle_edges_) {
      for (auto &v : outputs_) v.clear();
      required_ = {};
      issued_stages_ = {};
      arithmetic_stages_ = {};
      topk_was_active_ = false;
    }
    idle_edges_ += n;
  }
  void issue_native(const VxmCommand &c, std::uint64_t owner = 0) {
    if (owner_ != owner || !idle())
      throw std::logic_error("native VXM command port busy/owned");
    validate_vxm_command(c);
    wake();
    command_ = c;
#ifdef FTLPU_EXPERIMENTAL_VXM_GROUPS
    groups_.clear();
    if (c.groups) {
      groups_.reserve(kTileCount);
      for (unsigned t = 0; t < kTileCount; ++t)
        groups_.emplace_back(*c.groups, c.resident.count, c.resident.interval);
    }
#endif
#ifdef FTLPU_EXPERIMENTAL_VXM_COLUMNS
    if (c.columns)
      columns_.resize(kTileCount);
#endif
    active_ = true;
    command_cycle_ = cycle_;
    finished_.fill(false);
    launched_ = {};
  }
  void configure_native_lut(unsigned bank, unsigned row, std::uint64_t word,
                            std::uint16_t minimum = 0,
                            std::uint16_t width = 0x3c00) {
    if (!idle() || owner_)
      throw std::logic_error("VXM LUT write while owned/active");
    for (auto &t : tiles_)
      t.configure_lut(bank, row, word, minimum, width);
  }
  const rtl::VxmTile &native_tile(std::size_t t) const { return tiles_.at(t); }
  bool tile_idle(std::size_t t) const {
#ifdef FTLPU_EXPERIMENTAL_VXM_GROUPS
    if (command_.groups) return finished_.at(t);
#endif
#ifdef FTLPU_EXPERIMENTAL_VXM_COLUMNS
    if (command_.columns)
      return columns_.at(t).idle();
#endif
    return tiles_.at(t).idle();
  }
  const rtl::VxmTile::Output &tile_output(std::size_t t) const {
#ifdef FTLPU_EXPERIMENTAL_VXM_GROUPS
    if (command_.groups) return groups_.at(t).output();
#endif
#ifdef FTLPU_EXPERIMENTAL_VXM_COLUMNS
    if (command_.columns)
      return columns_.at(t).output();
#endif
    return tiles_.at(t).output();
  }
  bool acquire_control(std::uint64_t owner) {
    if (!owner || owner_ || !idle())
      return false;
    owner_ = owner;
    return true;
  }
  void release_control(std::uint64_t owner) {
    if (owner != owner_ || !idle())
      throw std::logic_error("release active VXM");
    owner_ = 0;
  }
  VxmRouteWeightArithmetic &route_weights(std::uint64_t owner) {
    if (!owner || owner != owner_)
      throw std::logic_error("route weight ownership");
    return weights_;
  }
  bool topk_available() const { return !owner_ && idle(); }
  void begin_topk(const RoutingDescriptor &d, std::uint64_t generation,
                  std::uint32_t completion) {
    if (!topk_available())
      throw std::logic_error("VXM Top-K busy");
    topk_.begin(d, generation, completion);
  }
  void begin_topk(VxmTopKInstruction i) {
    if (!topk_available())
      throw std::logic_error("VXM Top-K busy");
    topk_.begin(i);
  }
  VxmRouteTopK &topk() { return topk_; }
  const VxmRouteTopK &topk() const { return topk_; }
  void configure_input_group_source(std::size_t g, Hemisphere h) {
    input_sources_.at(g) = h;
  }
  Hemisphere input_group_source(std::size_t g) const {
    return topk_.active() ? topk_.group_source(g) : input_sources_.at(g);
  }
  void configure_output_block_destination(std::size_t b, Hemisphere h) {
    output_destinations_.at(b) = h;
  }
  Hemisphere output_block_destination(std::size_t b) const {
    return output_destinations_.at(b);
  }
  Hemisphere output_stream_destination(std::size_t s) const {
    return output_block_destination(s / 2);
  }
#ifdef FTLPU_EXPERIMENTAL_VXM_GROUPS
  bool grouped() const { return command_.groups.has_value(); }
  std::uint32_t group_inputs(unsigned sl, Hemisphere side) const {
    return grouped() ? group_masks_.at(sl)[hemisphere_index(side)] : 0;
  }
  std::uint8_t sfu_stages(unsigned sl) const {
    return grouped() ? groups_.at(sl).sfu : 0;
  }
  std::uint16_t feedback_stages(unsigned sl) const {
    return grouped() ? groups_.at(sl).feedback : 0;
  }
  std::uint8_t forwarded_groups(unsigned sl) const {
    return grouped() ? groups_.at(sl).forwarded : 0;
  }
#endif
  Hemisphere output_stream_destination(const Output &o) const {
#ifdef FTLPU_EXPERIMENTAL_VXM_GROUPS
    if (o.destination) return *o.destination;
#endif
    return output_stream_destination(o.stream);
  }
  InputBuffer &input_buffer(std::size_t t) { return buffers_.at(t); }
  const InputBuffer &input_buffer(std::size_t t) const {
    return buffers_.at(t);
  }
  void configure_input_buffer(std::size_t t, std::size_t n) {
    buffers_.at(t).configure(n);
  }
  void capture_stream_group(std::size_t t, std::size_t g,
                            const InputBuffer::GroupVector &v) {
    buffers_.at(t).capture_group(g, v);
  }
  void set_stream_inputs(std::size_t t, const StreamMatrix &s) {
    buffers_.at(t).load_complete(s);
  }
  const auto &outputs_at(std::size_t t) const { return outputs_.at(t); }
  const auto &required_streams_at(std::size_t t) const {
    return required_.at(t);
  }
  std::size_t cycle() const { return cycle_ + idle_edges_; }
  std::array<bool, 32> tile_required(std::size_t t) const {
#ifdef FTLPU_EXPERIMENTAL_VXM_GROUPS
    if (grouped()) {
      std::array<bool, 32> r{};
      if (cycle_ >= command_cycle_ + t) {
        const auto edge = unsigned(cycle_ - command_cycle_ - t);
        auto mask = groups_[t].requested(0, edge) | groups_[t].requested(1, edge);
        for (; mask; mask &= mask - 1) r[std::countr_zero(mask)] = true;
      }
      return r;
    }
#endif
#ifdef FTLPU_EXPERIMENTAL_VXM_COLUMNS
    if (command_.columns)
      return columns_.at(t).required_streams(column_edge(t));
#endif
    return tiles_.at(t).required_streams();
  }
  bool expects_input(std::size_t t) const {
    const auto r = tile_required(t);
    return std::ranges::any_of(r, [](bool b) { return b; });
  }
  void prepare_cycle(bool timing = false) {
    wake();
    for (unsigned t = 0; t < kTileCount; ++t) {
      required_[t].reset();
      valid_[t] = 0;
      requested_[t] = 0;
#ifdef FTLPU_EXPERIMENTAL_VXM_GROUPS
      if (grouped()) {
        group_masks_[t] = {};
        if (cycle_ >= command_cycle_ + t) {
          const auto edge = unsigned(cycle_ - command_cycle_ - t);
          for (unsigned d = 0; d < 2; ++d) {
            auto mask = group_masks_[t][d] = groups_[t].requested(d, edge);
            if (mask && !required_[t]) required_[t].emplace();
            for (; mask; mask &= mask - 1)
              (*required_[t])[std::countr_zero(mask)] = true;
          }
        }
        continue;
      }
#endif
#ifdef FTLPU_EXPERIMENTAL_VXM_COLUMNS
      if (timing && command_.columns) {
        const auto r = tile_required(t);
        for (unsigned s = 0; s < r.size(); ++s)
          if (r[s]) requested_[t] |= 1u << s;
        if (requested_[t]) {
          required_[t].emplace();
          std::copy(r.begin(), r.end(), required_[t]->begin());
        }
        continue;
      }
#endif
      if (timing) {
        auto mask = requested_[t] = tiles_[t].required_mask();
        if (mask) required_[t].emplace();
        for (; mask; mask &= mask - 1) (*required_[t])[std::countr_zero(mask)] = true;
        continue;
      }
      if (topk_.active()) {
        if (topk_.wants_input(t)) {
          required_[t].emplace();
          for (unsigned s = 0; s < 32; ++s)
            (*required_[t])[s] = true;
        }
      } else {
        const auto r = tile_required(t);
        if (std::ranges::any_of(r, [](bool b) { return b; })) {
          required_[t].emplace();
          std::copy(r.begin(), r.end(), required_[t]->begin());
          for (unsigned s = 0; s < r.size(); ++s)
            if (r[s]) requested_[t] |= 1u << s;
        }
      }
    }
  }
  void read_streams(std::array<StreamRegisterFabric, hw::kHemispheres> &fabric,
                    std::size_t column, StreamDirection direction, bool timing = false) {
#ifdef FTLPU_EXPERIMENTAL_VXM_GROUPS
    if (grouped()) {
      for (unsigned d = 0; d < 2; ++d) {
        StreamInputPort port(fabric[d], column, direction, "NVX3 input");
        for (unsigned t = 0; t < kTileCount; ++t) {
          for (auto mask = group_masks_[t][d]; mask;) {
            const unsigned s = std::countr_zero(mask);
            mask &= ~(3u << s);
            if (!port.segment_valid(t, s) || !port.segment_valid(t, s + 1))
              throw std::logic_error("NVX3 missing scheduled input pair");
            std::array<std::uint16_t, kLanes> pair{};
            if (!timing) {
              const auto lo = port.peek_segment(t, s), hi = port.peek_segment(t, s + 1);
              for (unsigned l = 0; l < kLanes; ++l)
                pair[l] = lo[l].data | (std::uint16_t(hi[l].data) << 8);
            }
            groups_[t].sample(d, s / 2, pair);
          }
        }
      }
      return;
    }
#endif
    for (unsigned t = 0; t < kTileCount; ++t) {
      if (timing) {
        for (auto mask = requested_[t]; mask; mask &= mask - 1) {
          const auto s = std::countr_zero(mask);
          const auto id = direction == StreamDirection::East ? StreamId::East(s) : StreamId::West(s);
          if (fabric[hemisphere_index(input_group_source(s / 2))].segment_valid(column, t, id))
            valid_[t] |= 1u << s;
        }
        continue;
      }
      for (unsigned s = 0; s < 32; ++s) {
        StreamInputPort port(
            fabric[hemisphere_index(input_group_source(s / 2))], column,
            direction, "native VXM input");
        if (!port.segment_valid(t, s))
          continue;
        const auto cells = port.peek_segment(t, s);
        captured_[t] = true;
        for (unsigned l = 0; l < kLanes; ++l)
          input_[t].stream[s][l] = cells[l].data;
      }
    }
  }
  void
  consume_streams(std::array<StreamRegisterFabric, hw::kHemispheres> &fabric,
                  std::size_t column, StreamDirection direction) {
#ifdef FTLPU_EXPERIMENTAL_VXM_GROUPS
    if (grouped()) {
      for (unsigned t = 0; t < kTileCount; ++t)
        for (unsigned d = 0; d < 2; ++d)
          for (auto mask = group_masks_[t][d]; mask; mask &= mask - 1) {
            const auto s = std::countr_zero(mask);
            const auto id = direction == StreamDirection::East ? StreamId::East(s) : StreamId::West(s);
            fabric[d].consume_segment(column, t, id, "NVX3 input");
          }
      return;
    }
#endif
    if (topk_was_active_)
      return;
    for (unsigned t = 0; t < kTileCount; ++t)
      for (auto mask = sampled_[t]; mask; mask &= mask - 1) {
        const auto s = std::countr_zero(mask);
        if (!tile_output(t).consume[s]) continue;
        const auto id = direction == StreamDirection::East ? StreamId::East(s) : StreamId::West(s);
        fabric[hemisphere_index(input_group_source(s / 2))].consume_segment(
            column, t, id, "native VXM input");
      }
  }
  std::uint16_t issued_stages(std::size_t sl) const { return issued_stages_.at(sl); }
  std::uint16_t arithmetic_stages(std::size_t sl) const { return arithmetic_stages_.at(sl); }
  void tick(std::ostream *os = nullptr,
            std::optional<std::size_t> log_tile = {}, bool timing = false) {
    wake();
    sampled_ = {};
    if (timing && (topk_.active() || !weights_.idle() || owner_))
      throw std::logic_error("Fast does not support dynamic VXM routing");
    for (auto &v : outputs_)
      v.clear();
    issued_stages_ = {};
    arithmetic_stages_ = {};
    topk_was_active_ = topk_.active();
#ifdef FTLPU_EXPERIMENTAL_VXM_GROUPS
    if (grouped()) {
      tick_groups(os, log_tile, timing);
      ++cycle_;
      return;
    }
#endif
    if (topk_was_active_) {
      for (unsigned t = 0; t < kTileCount; ++t)
        topk_.tick_tile(t, buffers_[t], [&](unsigned l) -> VxmRouteLane & {
          return route_lanes_[t][l];
        });
      for (unsigned t = 0; t < kTileCount; ++t)
        if (auto rank = topk_.stream_rank(t)) {
          Output indices{VxmTopKInstruction::index_stream, 4},
              values{VxmTopKInstruction::value_stream, 4};
          for (unsigned l = 0; l < kLanes; ++l) {
            auto r = topk_.result(t * kLanes + l, *rank);
            for (unsigned b = 0; b < 4; ++b) {
              indices.byte_values[l][b] = r.expert >> (8 * b);
              values.byte_values[l][b] = r.bits >> (8 * b);
            }
          }
          outputs_[t] = {indices, values};
        }
      topk_.tick_stream_output();
      ++cycle_;
      return;
    }
    if (!weights_.idle())
      weights_.tick(tiles_[0].lane_luts(0));
    for (unsigned t = 0; t < kTileCount; ++t) {
      auto &in = input_[t];
      const auto &pre = tile_output(t);
      const bool load_ready = tile_idle(t);
      if (buffers_[t].ready()) {
        captured_[t] = true;
        const auto &b = buffers_[t].bundle();
        for (unsigned s = 0; s < 32; ++s)
          for (unsigned l = 0; l < kLanes; ++l)
            in.stream[s][l] = b[l][s];
        buffers_[t].release_after_issue();
      }
#ifdef FTLPU_EXPERIMENTAL_VXM_COLUMNS
      if (command_.columns) {
        const auto next = controllers_[t].tick(
            active_ && cycle_ == command_cycle_ + t
                ? std::optional(command_.resident)
                : std::nullopt,
            load_ready, true, pre.done);
        in.configure = controls_[t].load;
        in.execute = controls_[t].execute;
        if (timing && !captured_[t])
          for (auto mask = valid_[t]; mask; mask &= mask - 1)
            in.stream[std::countr_zero(mask)].fill(0);
        const auto &out = columns_[t].tick(column_edge(t), *command_.columns,
                                           command_.resident, bool(in.configure),
                                           in.execute, in, tiles_[t], timing);
        publish(t, next, in, out, os, log_tile);
        sampled_[t] = UINT32_MAX;
        in = {};
        captured_[t] = false;
        continue;
      }
#endif
      in.configure = load_ready ? controls_[t].load : std::nullopt;
      in.execute = controls_[t].execute && pre.execute_ready;
      in.phase = command_.phase.value_or(controls_[t].phase);
      in.immediate = command_.immediate;
      const bool phase_done =
          command_.phase && !command_.phase->last && launched_[t] && load_ready;
      const auto next = controllers_[t].tick(
          active_ && cycle_ == command_cycle_ + t
              ? std::optional(command_.resident)
              : std::nullopt,
          load_ready, pre.execute_ready, pre.done || phase_done);
      if (in.execute)
        launched_[t] = true;
      sampled_[t] = captured_[t] ? UINT32_MAX : valid_[t];
      const auto &out = timing && !captured_[t]
          ? tiles_[t].tick_segments(in, valid_[t]) : tiles_[t].tick(in, timing);
      valid_[t] = 0;
      publish(t, next, in, out, os, log_tile);
      if (captured_[t]) {
        in.stream = {};
        captured_[t] = false;
      }
    }
    if (active_ && std::ranges::all_of(finished_, [](bool b) { return b; }) &&
        std::ranges::all_of(tiles_, [](const auto &t) { return t.idle(); }))
      active_ = false;
    ++cycle_;
  }

private:
#ifdef FTLPU_EXPERIMENTAL_VXM_GROUPS
  std::vector<rtl::VxmGroupEngine> groups_;
  std::array<std::array<std::uint32_t, 2>, kTileCount> group_masks_{};
  void tick_groups(std::ostream *os, std::optional<std::size_t> log_tile, bool timing) {
    for (unsigned t = 0; t < kTileCount; ++t) {
      if (finished_[t] || cycle_ < command_cycle_ + t) continue;
      const unsigned edge = unsigned(cycle_ - command_cycle_ - t);
      const bool ready = edge >= VxmGroupTiming::launch;
      const bool execute = controls_[t].execute && ready;
      auto &engine = groups_[t];
      const auto next = controllers_[t].tick(
          !edge ? std::optional(command_.resident) : std::nullopt,
          true, ready, engine.output().done);
      if (next.fault) throw std::logic_error("NVX3 controller fault");
      controls_[t] = next;
      engine.tick(edge, execute, tiles_[t], timing,
                  [&](Hemisphere dest, unsigned stream, const auto &pair) {
        Output o{stream, 2};
        o.destination = dest;
        for (unsigned l = 0; l < kLanes; ++l) {
          o.byte_values[l][0] = std::uint8_t(pair[l]);
          o.byte_values[l][1] = std::uint8_t(pair[l] >> 8);
        }
        outputs_[t].push_back(o);
      });
      issued_stages_[t] = engine.output().issued_stages;
      arithmetic_stages_[t] = engine.output().arithmetic_stages;
      finished_[t] = next.done;
      if (os && (!log_tile || *log_tile == t))
        *os << "NVX3 cycle=" << cycle_ << " SL=" << t << " load=" << (!edge) << " execute=" << execute
            << " ALU=" << issued_stages_[t] << " SFU=" << unsigned(engine.sfu)
            << " feedback=" << engine.feedback << " done=" << next.done << '\n';
    }
    if (std::ranges::all_of(finished_, [](bool b) { return b; })) {
      active_ = false;
      command_.groups.reset();
    }
  }
#endif
#ifdef FTLPU_EXPERIMENTAL_VXM_COLUMNS
  std::vector<rtl::VxmColumnEngine> columns_;
  unsigned column_edge(std::size_t t) const {
    return cycle_ > command_cycle_ + t ? unsigned(cycle_ - command_cycle_ - t) : 0;
  }
#endif
  void publish(unsigned t, const rtl::VxmController::Output &next,
               const rtl::VxmTile::Input &in, const rtl::VxmTile::Output &out,
               std::ostream *os, std::optional<std::size_t> log_tile) {
    issued_stages_[t] = out.issued_stages;
    arithmetic_stages_[t] = out.arithmetic_stages;
    controls_[t] = next;
    if (next.fault || out.fault)
      throw std::logic_error("native VXM tile/controller fault");
    if (next.done)
      finished_[t] = true;
    for (unsigned s = 0; s < 16; s += 2)
      if (out.valid[s] && out.valid[s + 1]) {
        Output o{s, 2};
        for (unsigned l = 0; l < kLanes; ++l) {
          o.byte_values[l][0] = out.bytes[s][l];
          o.byte_values[l][1] = out.bytes[s + 1][l];
        }
        outputs_[t].push_back(o);
      }
    if (os && (!log_tile || *log_tile == t) &&
        (in.configure || in.execute || out.done))
      *os << "native VXM cycle=" << cycle_ << " SL=" << t
          << " load=" << bool(in.configure) << " execute=" << in.execute
          << " done=" << out.done
#ifdef FTLPU_EXPERIMENTAL_VXM_COLUMNS
          << (command_.columns ? " columns=1" : "")
#endif
          << '\n';
  }

  std::array<rtl::VxmTile, kTileCount> tiles_;
  std::array<std::uint16_t, kTileCount> issued_stages_{}, arithmetic_stages_{};
  std::array<rtl::VxmController, kTileCount> controllers_;
  std::array<rtl::VxmController::Output, kTileCount> controls_{};
  std::array<rtl::VxmTile::Input, kTileCount> input_{};
  std::array<bool, kTileCount> captured_{};
  std::array<std::uint32_t, kTileCount> sampled_{}, requested_{}, valid_{};
  std::array<std::vector<Output>, kTileCount> outputs_{};
  std::array<std::optional<RequiredStreams>, kTileCount> required_{};
  std::array<InputBuffer, kTileCount> buffers_{};
  std::array<std::array<VxmRouteLane, kLanes>, kTileCount> route_lanes_{};
  std::array<bool, kTileCount> launched_{}, finished_{};
  std::array<Hemisphere, 16> input_sources_{};
  std::array<Hemisphere, 8> output_destinations_{};
  VxmRouteTopK topk_;
  VxmRouteWeightArithmetic weights_;
  VxmCommand command_;
  void wake() {
    cycle_ += idle_edges_;
    idle_edges_ = 0;
  }
  std::uint64_t owner_{}, cycle_{}, command_cycle_{}, idle_edges_{};
  bool active_{}, topk_was_active_{};
};
} // namespace ftlpu
