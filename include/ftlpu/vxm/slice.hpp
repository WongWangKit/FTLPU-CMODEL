#pragma once
#include "ftlpu/core/hemisphere.hpp"
#include "ftlpu/core/stream_port.hpp"
#include "ftlpu/vxm/input_buffer.hpp"
#include "ftlpu/vxm/program.hpp"
#include "ftlpu/vxm/route_lane.hpp"
#include "ftlpu/vxm/route_topk.hpp"
#include "ftlpu/vxm/route_weights.hpp"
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
  };
  VxmSlice() { reset(); }
  void reset() {
    for (auto &t : tiles_)
      t.reset();
    for (auto &c : controllers_)
      c.reset();
    issued_stages_ = {};
    arithmetic_stages_ = {};
    controls_ = {};
    launched_ = {};
    finished_.fill(true);
    input_ = {};
    outputs_ = {};
    registered_output_ = false;
    required_ = {};
    buffers_ = {};
    route_lanes_ = {};
    input_sources_.fill(Hemisphere::East);
    output_destinations_.fill(Hemisphere::East);
    owner_ = cycle_ = command_cycle_ = 0;
    active_ = false;
    topk_ = {};
    weights_ = {};
  }
  bool idle() const {
    if (active_ || topk_.active() || !weights_.idle())
      return false;
    for (unsigned t = 0; t < kTileCount; ++t)
      if (!tiles_[t].idle() || !buffers_[t].empty())
        return false;
    return true;
  }
  bool command_ready() const { return !owner_ && idle(); }
  void issue_native(const VxmCommand &c, std::uint64_t owner = 0) {
    if (owner_ != owner || !idle())
      throw std::logic_error("native VXM command port busy/owned");
    validate_vxm_command(c);
    command_ = c;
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
  // Direct kernels expose the post-tick value. A synchronous SR bridge
  // samples output_pending_q before the edge that advances the FP32 half.
  // This is a sampling choice, not a FIFO: no extra copy or drain token.
  void configure_registered_output(bool enabled) {
    if (!idle() || owner_)
      throw std::logic_error("changing VXM output sampling while busy");
    registered_output_ = enabled;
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
  std::size_t cycle() const { return cycle_; }
  bool expects_input(std::size_t t) const {
    const auto r = tiles_.at(t).required_streams();
    return std::ranges::any_of(r, [](bool b) { return b; });
  }
  void prepare_cycle() {
    for (unsigned t = 0; t < kTileCount; ++t) {
      required_[t].reset();
      if (topk_.active()) {
        if (topk_.wants_input(t)) {
          required_[t].emplace();
          for (unsigned s = 0; s < 32; ++s)
            (*required_[t])[s] = true;
        }
      } else {
        const auto r = tiles_[t].required_streams();
        if (std::ranges::any_of(r, [](bool b) { return b; })) {
          required_[t].emplace();
          std::copy(r.begin(), r.end(), required_[t]->begin());
        }
      }
    }
  }
  void read_streams(std::array<StreamRegisterFabric, hw::kHemispheres> &fabric,
                    std::size_t column, StreamDirection direction) {
    for (unsigned t = 0; t < kTileCount; ++t)
      for (unsigned s = 0; s < 32; ++s) {
        StreamInputPort port(
            fabric[hemisphere_index(input_group_source(s / 2))], column,
            direction, "native VXM input");
        if (!port.segment_valid(t, s))
          continue;
        const auto cells = port.peek_segment(t, s);
        for (unsigned l = 0; l < kLanes; ++l)
          input_[t].stream[s][l] = cells[l].data;
      }
  }
  void
  consume_streams(std::array<StreamRegisterFabric, hw::kHemispheres> &fabric,
                  std::size_t column, StreamDirection direction) {
    if (topk_was_active_)
      return;
    for (unsigned t = 0; t < kTileCount; ++t)
      for (unsigned s = 0; s < 32; ++s)
        if (tiles_[t].output().consume[s]) {
          StreamInputPort port(
              fabric[hemisphere_index(input_group_source(s / 2))], column,
              direction, "native VXM input");
          port.consume_segment(t, s);
        }
  }
  std::uint16_t issued_stages(std::size_t sl) const { return issued_stages_.at(sl); }
  std::uint16_t arithmetic_stages(std::size_t sl) const { return arithmetic_stages_.at(sl); }
  void tick(std::ostream *os = nullptr,
            std::optional<std::size_t> log_tile = {}) {
    issued_stages_ = {};
    arithmetic_stages_ = {};
    for (auto &v : outputs_)
      v.clear();
    topk_was_active_ = topk_.active();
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
      auto in = std::move(input_[t]);
      input_[t] = {};
      const auto pre = tiles_[t].output();
      const bool load_ready = tiles_[t].idle();
      if (buffers_[t].ready()) {
        const auto &b = buffers_[t].bundle();
        for (unsigned s = 0; s < 32; ++s)
          for (unsigned l = 0; l < kLanes; ++l)
            in.stream[s][l] = b[l][s];
        buffers_[t].release_after_issue();
      }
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
      const auto &out = tiles_[t].tick(in);
      issued_stages_[t] = out.issued_stages;
      arithmetic_stages_[t] = out.arithmetic_stages;
      controls_[t] = next;
      if (next.fault || out.fault)
        throw std::logic_error("native VXM tile/controller fault");
      if (next.done)
        finished_[t] = true;
      const auto& pins = registered_output_ ? pre : out;
      for (unsigned s = 0; s < 16; s += 2)
        if (pins.valid[s] && pins.valid[s + 1]) {
          Output o{s, 2};
          for (unsigned l = 0; l < kLanes; ++l) {
            o.byte_values[l][0] = pins.bytes[s][l];
            o.byte_values[l][1] = pins.bytes[s + 1][l];
          }
          outputs_[t].push_back(o);
        }
      if (os && (!log_tile || *log_tile == t) &&
          (in.configure || in.execute || out.done))
        *os << "native VXM cycle=" << cycle_ << " SL=" << t
            << " load=" << bool(in.configure) << " execute=" << in.execute
            << " done=" << out.done << '\n';
    }
    if (active_ && std::ranges::all_of(finished_, [](bool b) { return b; }) &&
        std::ranges::all_of(tiles_, [](const auto &t) { return t.idle(); }))
      active_ = false;
    ++cycle_;
  }

private:
  bool registered_output_{};
  std::array<rtl::VxmTile, kTileCount> tiles_;
  std::array<std::uint16_t, kTileCount> issued_stages_{}, arithmetic_stages_{};
  std::array<rtl::VxmController, kTileCount> controllers_;
  std::array<rtl::VxmController::Output, kTileCount> controls_{};
  std::array<rtl::VxmTile::Input, kTileCount> input_{};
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
  std::uint64_t owner_{}, cycle_{}, command_cycle_{};
  bool active_{}, topk_was_active_{};
};
} // namespace ftlpu
