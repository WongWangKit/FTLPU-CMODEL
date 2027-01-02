#pragma once
#include "ftlpu/mxm/program.hpp"
#include "ftlpu/core/stream_port.hpp"
#include <bit>

namespace ftlpu {
// Whole-chip bridge to the same native model used by RTL block tests.
class Mxm {
public:
  bool idle() const { return !pending_ && core_.idle(); }
  // Native sequencers may deliver an empty input between macro issues.
  bool occupied() const {
    if (pending_) {
      const auto& i = *pending_;
      if (!i.run || i.compute_enqueue || i.load_enqueue || i.parameter_enqueue ||
          i.dequant_enqueue || i.backend_enqueue || i.compute_launch || i.load_launch ||
          i.parameter_launch || i.dequant_launch || i.backend_launch) return true;
    }
    return !core_.idle();
  }
  void enable_timing() { core_.enable_timing(); timing_ = true; }
  void reset() { core_.reset(); pending_.reset(); }
  rtl::MxmCore &core() { return core_; }
  const rtl::MxmCore &core() const { return core_; }
  std::uint32_t result_stream() const { return result_stream_; }
  void configure(const MxmProgram &program) {
    if (!idle()) throw std::logic_error("configure busy native MXM");
    const auto next = mxm_program_config(program);
    // Port changes preserve resident weights, parameters and accumulator SRAM.
    if (config_.weight_q_stream != next.weight_q_stream ||
        config_.weight_parameter_streams != next.weight_parameter_streams) {
      core_.bind_weight_streams(next.weight_q_stream, next.weight_parameter_streams);
      config_ = next;
    }
    result_stream_ = program.result_stream;
  }
  void issue(rtl::MxmCore::Input input) {
    if (pending_) throw std::logic_error("duplicate native MXM issue edge");
    const auto &ready = core_.output().enqueue_ready;
    const std::array<bool, 5> enq{bool(input.compute_enqueue), bool(input.load_enqueue),
      bool(input.parameter_enqueue), bool(input.dequant_enqueue), bool(input.backend_enqueue)};
    for (unsigned i = 0; i < 5; ++i)
      if (enq[i] && !ready[i]) throw std::logic_error("native MXM enqueue queue full");
    pending_ = std::move(input);
  }
  void tick(StreamRegisterFabric &fabric, std::size_t activation_column,
            std::size_t weight_column, StreamDirection weight_direction,
            std::size_t result_column) {
    if (!needs_edge()) return;
    Edge edge;
    sample(fabric, activation_column, weight_column, weight_direction, edge);
    evaluate(edge);
    publish(fabric, weight_column, weight_direction, result_column);
  }
private:
  friend class MxmDispatch;
  struct Edge {
    rtl::MxmCore::Input input;
    bool reuse_activation{}, reuse_weight{};
  };

  bool needs_edge() {
    if (!core_.quiet()) return true;
    if (!pending_) return false;
    const auto& p = *pending_;
    // A program queue may keep issuing empty words during a gap. These
    // still occupy the issue edge (duplicate issue is checked in issue()).
    if (!p.run || p.compute_enqueue || p.load_enqueue || p.parameter_enqueue ||
        p.dequant_enqueue || p.backend_enqueue || p.compute_launch || p.load_launch ||
        p.parameter_launch || p.dequant_launch || p.backend_launch)
      return true;
    pending_.reset();
    return false;
  }

  void sample(StreamRegisterFabric &fabric, std::size_t activation_column,
              std::size_t weight_column, StreamDirection weight_direction, Edge& edge) {
    auto& in = edge.input;
    if (pending_) in = std::move(*pending_);
    pending_.reset();
    edge.reuse_activation = in.activation.empty();
    if (edge.reuse_activation) in.activation.swap(activation_ports_);
    in.activation.resize(config_.rows);
    const bool sparse = timing_ && fabric.segment_events_enabled() &&
                        config_.terms == hw::kLanesPerTile;
    if (sparse) valid_lanes_.resize(config_.rows);
    else valid_lanes_.clear();
    const bool reuse = edge.reuse_weight = in.weight.empty();
    if (reuse) in.weight.swap(weight_ports_);
    in.weight.resize(config_.rows);
    if (weight_column >= fabric.column_count())
      throw std::out_of_range("stream input port column is outside fabric");
    const auto &before = core_.output();
    for (std::size_t r = 0; r < config_.rows; ++r) {
      if (r < before.compute.size() && before.compute[r]) {
        const auto stream = StreamId::from_packed(before.compute[r]->activation_stream);
        if (sparse) {
          const auto next = stream.direction() == StreamDirection::East ?
              StreamId::East(stream.index()+1) : StreamId::West(stream.index()+1);
          const auto* lo = fabric.read_event_segment(activation_column, r, stream, true);
          const auto* hi = fabric.read_event_segment(activation_column, r, next, true);
          if (!lo || !hi) throw std::logic_error("native MXM activation missing at SL " + std::to_string(r));
          for (std::size_t lane = 0; lane < config_.terms; ++lane)
            if ((*lo)[lane].vector_tag != (*hi)[lane].vector_tag)
              throw std::logic_error("native MXM activation missing/misaligned at SL " + std::to_string(r));
          in.activation[r].emplace();
        } else {
          // Values are sampled from pre-edge SRs. Only rows with an actual
          // compute command may consult this reusable scratch storage.
          if (!in.activation[r]) in.activation[r].emplace();
          auto& a = *in.activation[r];
          a.resize(config_.terms);
          const auto* low = fabric.packed_view(activation_column, r, stream);
          if (low && config_.terms == hw::kLanesPerTile &&
              stream.index() + 1 < hw::kStreamsPerDirection) {
            const auto other = StreamId::from_packed(stream.packed() + 1);
            const auto* high = fabric.packed_view(activation_column, r, other);
            if (high && high->tag == low->tag) {
              for (std::size_t i = 0; i < hw::kLanesPerTile; ++i)
                a[i] = low->bytes[i] | (std::uint16_t(high->bytes[i]) << 8);
              fabric.consume_segment(activation_column, r, stream, "native MXM activation");
              fabric.consume_segment(activation_column, r, other, "native MXM activation");
            } else {
              read_cells(fabric, activation_column, r, stream, a);
            }
          } else {
            read_cells(fabric, activation_column, r, stream, a);
          }
        }
      }
      if ((r < before.parameter.size() && before.parameter[r]) ||
          (r < before.dequant.size() && before.dequant[r])) {
        // Snapshot only the input streams addressed by this row's command.
        // The decoder still validates every consumed lane and collision.
        auto sample = [&](std::size_t s) {
          if (sparse) {
            const auto id = weight_direction == StreamDirection::East ? StreamId::East(s) : StreamId::West(s);
            valid_lanes_[r][s] = static_cast<std::uint32_t>(fabric.event_valid_lanes(weight_column, r, id));
            return;
          }
          auto &bytes = in.weight[r][s];
          bytes.resize(config_.terms);
          const auto id = weight_direction == StreamDirection::East ?
              StreamId::East(s) : StreamId::West(s);
          if (const auto* p = fabric.packed_view(weight_column, r, id)) {
            for (std::size_t i = 0; i < config_.terms; ++i) bytes[i] = p->bytes[i];
            return;
          }
          const auto& segment = fabric.segment_view(weight_column, r, id);
          for (std::size_t lane = 0; lane < config_.terms; ++lane) {
            if (segment[lane].valid) bytes[lane] = segment[lane].data;
            else if (reuse) bytes[lane].reset();
          }
        };
        if (before.parameter[r])
          for (auto s : core_.config().weight_parameter_streams) sample(s);
        if (before.dequant[r]) {
          if (before.dequant[r]->format == rtl::WeightFormat::Bf16Direct) {
            sample(rtl::Config::raw_weight_lo);
            sample(rtl::Config::raw_weight_hi);
          } else {
            sample(core_.config().weight_q_stream);
          }
        }
      }
    }
  }

  // This phase touches only this core, its private ports and this edge.
  // SR reads, consumption masks, staged writes and observers stay serial.
  void evaluate(Edge& edge) {
    core_.tick(edge.input, valid_lanes_);
    if (edge.reuse_weight) edge.input.weight.swap(weight_ports_);
    if (edge.reuse_activation) edge.input.activation.swap(activation_ports_);
  }

  void publish(StreamRegisterFabric &fabric, std::size_t weight_column,
               StreamDirection weight_direction, std::size_t result_column) {
    const auto& out = core_.output();
    if (out.fault) throw std::logic_error("native MXM timing/data/backend fault");
    for (std::size_t r = 0; r < config_.rows; ++r)
      for (std::size_t s = 0; s < rtl::Config::streams; ++s)
        if (const auto mask = out.weight_consume[r][s]) {
          const auto id = weight_direction == StreamDirection::East ?
              StreamId::East(s) : StreamId::West(s);
          if (mask == ((std::uint64_t{1} << hw::kLanesPerTile) - 1) &&
              fabric.segment_valid(weight_column, r, id))
            fabric.consume_segment(weight_column, r, id, "native MXM weights");
          else
            for (std::size_t lane = 0; lane < config_.terms; ++lane)
              if ((mask & (std::uint32_t{1} << lane)) && fabric.cell(weight_column, r, lane, id).valid)
                fabric.consume(weight_column, r, lane, id, "native MXM weights");
        }
    const auto result = StreamId::from_packed(result_stream_);
    if (result_column >= fabric.column_count())
      throw std::out_of_range("stream output port column is outside fabric");
    for (std::size_t col = 0; col < config_.columns; ++col) {
      const auto &r = out.result[col];
      if (!r.values) continue;
      const auto bytes = r.bf16 ? 2u : 4u;
      bool bulk = config_.outputs == hw::kLanesPerTile &&
          r.values->size() == config_.outputs && result.index() + bytes <= hw::kStreamsPerDirection;
      for (unsigned b = 0; bulk && b < bytes; ++b)
        bulk &= !fabric.staged_any(result_column, col, StreamId::from_packed(result.packed()+b));
      if (bulk) {
        for (unsigned b = 0; b < bytes; ++b) {
          StreamPayloadTileSegment data;
          for (std::size_t l = 0; l < hw::kLanesPerTile; ++l)
            data[l] = std::uint8_t((*r.values)[l] >> (8*b));
          fabric.stage_payload_segment(result_column, col, StreamId::from_packed(result.packed()+b),
                                       data, r.tag, "native MXM result", false, true);
        }
        continue;
      }
      // Retain lane-major error order on partial writes and collisions.
      StreamOutputPort output(fabric, result_column, result.direction(), "native MXM result");
      for (std::size_t lane = 0; lane < config_.outputs; ++lane)
        for (unsigned byte = 0; byte < bytes; ++byte)
          output.write_cell(col, lane, result.index() + byte,
            StreamCell::Valid(std::uint8_t(r.values->at(lane) >> (8 * byte)), true, r.tag));
    }
  }
  static void read_cells(StreamRegisterFabric& fabric, std::size_t column, std::size_t r,
                         StreamId stream, std::vector<std::uint16_t>& values) {
    StreamInputPort activation(fabric, column, stream.direction(), "native MXM activation");
    for (std::size_t lane = 0; lane < values.size(); ++lane) {
      const auto lo = activation.consume_cell(r, lane, stream.index());
      const auto hi = activation.consume_cell(r, lane, stream.index() + 1);
      if (!lo.valid || !hi.valid || lo.vector_tag != hi.vector_tag)
        throw std::logic_error("native MXM activation missing/misaligned at SL " + std::to_string(r));
      values[lane] = std::uint16_t(lo.data) | (std::uint16_t(hi.data) << 8);
    }
  }
  decltype(rtl::MxmCore::Input::activation) activation_ports_;
  std::vector<rtl::WeightDequantizer::Consume> valid_lanes_;
  bool timing_{};
  rtl::Config config_;
  rtl::MxmCore core_;
  std::optional<rtl::MxmCore::Input> pending_;
  std::vector<rtl::MxmCore::Streams> weight_ports_;
  std::uint32_t result_stream_{48};
};
} // namespace ftlpu
