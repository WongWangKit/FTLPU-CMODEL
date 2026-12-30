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
    if (timing_ && !occupied() && !core_.output().compute.empty()) {
      pending_.reset();
      return;
    }
    auto in = pending_ ? std::move(*pending_) : rtl::MxmCore::Input{};
    pending_.reset();
    const bool sparse = timing_ && fabric.segment_events_enabled() && config_.terms == hw::kLanesPerTile;
    if (sparse) {
      valid_lanes_.resize(config_.rows);
      in.activation.swap(activation_scratch_);
      in.activation.clear();
    } else {
      valid_lanes_.clear();
      in.weight.resize(config_.rows);
    }
    in.activation.resize(config_.rows);
    StreamInputPort weight(fabric, weight_column, weight_direction, timing_ ? "MXM weights" : "native MXM weights");
    const auto &before = core_.output();
    for (std::size_t r = 0; r < config_.rows; ++r) {
      if (r < before.compute.size() && before.compute[r]) {
        const auto stream = StreamId::from_packed(before.compute[r]->activation_stream);
        StreamInputPort activation(fabric, activation_column, stream.direction(), timing_ ? "MXM activation" : "native MXM activation");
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
          std::vector<std::uint16_t> a;
          if (!timing_) a.resize(config_.terms);
          for (std::size_t lane = 0; lane < config_.terms; ++lane) {
            const auto lo = activation.consume_cell(r, lane, stream.index());
            const auto hi = activation.consume_cell(r, lane, stream.index() + 1);
            if (!lo.valid || !hi.valid || lo.vector_tag != hi.vector_tag)
              throw std::logic_error("native MXM activation missing/misaligned at SL " + std::to_string(r));
            if (!timing_) a[lane] = std::uint16_t(lo.data) | (std::uint16_t(hi.data) << 8);
          }
          in.activation[r] = std::move(a);
        }
      }
      if ((r < before.parameter.size() && before.parameter[r]) ||
          (r < before.dequant.size() && before.dequant[r])) {
        auto sample = [&](std::size_t s) {
          if (sparse) {
            const auto id = weight_direction == StreamDirection::East ? StreamId::East(s) : StreamId::West(s);
            valid_lanes_[r][s] = static_cast<std::uint32_t>(fabric.event_valid_lanes(weight_column, r, id));
            return;
          }
          auto &bytes = in.weight[r][s];
          bytes.resize(config_.terms);
          for (std::size_t lane = 0; lane < config_.terms; ++lane) {
            const auto &cell = weight.cell(r, lane, s);
            if (cell.valid) bytes[lane] = cell.data;
            else bytes[lane].reset();
          }
        };
        if (!timing_) {
          for (std::size_t s = 0; s < rtl::Config::streams; ++s) sample(s);
        } else {
          // Only these ports can be referenced by this edge's decoder.
          if (before.parameter[r])
            for (auto s : config_.weight_parameter_streams) sample(s);
          if (before.dequant[r]) {
            if (before.dequant[r]->format == rtl::WeightFormat::Bf16Direct) {
              sample(rtl::Config::raw_weight_lo);
              sample(rtl::Config::raw_weight_hi);
            } else sample(config_.weight_q_stream);
          }
        }
      }
    }
    const auto &out = core_.tick(in, valid_lanes_);
    if (sparse) in.activation.swap(activation_scratch_);
    if (out.fault) throw std::logic_error("native MXM timing/data/backend fault");
    for (std::size_t r = 0; r < config_.rows; ++r)
      for (std::size_t s = 0; s < rtl::Config::streams; ++s) {
        auto mask = out.weight_consume[r][s];
        if (timing_ && mask == (std::uint64_t{1} << hw::kLanesPerTile) - 1)
          fabric.consume_segment(weight_column, r,
              weight_direction == StreamDirection::East ? StreamId::East(s) : StreamId::West(s),
              "MXM weights");
        else for (; mask; mask &= mask - 1)
          weight.consume_cell(r, std::countr_zero(mask), s);
      }
    const auto result = StreamId::from_packed(result_stream_);
    StreamOutputPort output(fabric, result_column, result.direction(), timing_ ? "MXM result" : "native MXM result");
    for (std::size_t col = 0; col < config_.columns; ++col) {
      const auto &r = out.result[col];
      if (!r.values) continue;
      const auto bytes = r.bf16 ? 2u : 4u;
      for (std::size_t lane = 0; lane < config_.outputs; ++lane)
        for (unsigned byte = 0; byte < bytes; ++byte)
          output.write_cell(col, lane, result.index() + byte,
            StreamCell::Valid(std::uint8_t(r.values->at(lane) >> (8 * byte)), true, r.tag));
    }
  }
private:
  std::vector<rtl::WeightDequantizer::Consume> valid_lanes_;
  std::vector<std::optional<std::vector<std::uint16_t>>> activation_scratch_;
  bool timing_{};
  rtl::Config config_;
  rtl::MxmCore core_;
  std::optional<rtl::MxmCore::Input> pending_;
  std::uint32_t result_stream_{48};
};
} // namespace ftlpu
