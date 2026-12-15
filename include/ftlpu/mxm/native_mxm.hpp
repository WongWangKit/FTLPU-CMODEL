#pragma once
#include "ftlpu/mxm/program.hpp"
#include "ftlpu/core/stream_port.hpp"

namespace ftlpu {
// Whole-chip bridge to the same native model used by RTL block tests.
// No IS/Direct16 implementation or alternate one-hop datapath exists here.
class Mxm {
public:
  bool idle() const { return !pending_ && core_.idle(); }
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
    auto in = pending_ ? std::move(*pending_) : rtl::MxmCore::Input{};
    pending_.reset();
    in.activation.resize(config_.rows);
    in.weight.resize(config_.rows);
    StreamInputPort weight(fabric, weight_column, weight_direction, "native MXM weights");
    const auto &before = core_.output();
    for (std::size_t r = 0; r < config_.rows; ++r) {
      if (r < before.compute.size() && before.compute[r]) {
        const auto stream = StreamId::from_packed(before.compute[r]->activation_stream);
        StreamInputPort activation(fabric, activation_column, stream.direction(), "native MXM activation");
        std::vector<std::uint16_t> a(config_.terms);
        for (std::size_t lane = 0; lane < config_.terms; ++lane) {
          const auto lo = activation.consume_cell(r, lane, stream.index());
          const auto hi = activation.consume_cell(r, lane, stream.index() + 1);
          if (!lo.valid || !hi.valid || lo.vector_tag != hi.vector_tag)
            throw std::logic_error("native MXM activation missing/misaligned at SL " + std::to_string(r));
          a[lane] = std::uint16_t(lo.data) | (std::uint16_t(hi.data) << 8);
        }
        in.activation[r] = std::move(a);
      }
      if ((r < before.parameter.size() && before.parameter[r]) ||
          (r < before.dequant.size() && before.dequant[r])) {
        if (r < before.dequant.size() && before.dequant[r] &&
            before.dequant[r]->format == rtl::WeightFormat::RawBf16) {
          for (std::size_t lane = 0; lane < config_.terms; ++lane) {
            const auto &lo = weight.cell(r, lane, config_.weight_q_stream);
            const auto &hi = weight.cell(r, lane, config_.weight_parameter_streams[0]);
            if (!lo.valid || !hi.valid || lo.vector_tag != hi.vector_tag)
              throw std::logic_error("native MXM raw BF16 missing/misaligned at SL " + std::to_string(r));
          }
        }
        for (std::size_t s = 0; s < rtl::Config::streams; ++s) {
          auto &bytes = in.weight[r][s];
          bytes.resize(config_.terms);
          for (std::size_t lane = 0; lane < config_.terms; ++lane) {
            const auto &cell = weight.cell(r, lane, s);
            if (cell.valid) bytes[lane] = cell.data;
          }
        }
      }
    }
    const auto &out = core_.tick(in);
    if (out.fault) throw std::logic_error("native MXM timing/data/backend fault");
    for (std::size_t r = 0; r < config_.rows; ++r)
      for (std::size_t s = 0; s < rtl::Config::streams; ++s)
        for (std::size_t lane = 0; lane < config_.terms; ++lane)
          if (out.weight_consume[r][s] & (std::uint32_t{1} << lane))
            weight.consume_cell(r, lane, s);
    const auto result = StreamId::from_packed(result_stream_);
    StreamOutputPort output(fabric, result_column, result.direction(), "native MXM result");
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
  rtl::Config config_;
  rtl::MxmCore core_;
  std::optional<rtl::MxmCore::Input> pending_;
  std::uint32_t result_stream_{48};
};
} // namespace ftlpu
