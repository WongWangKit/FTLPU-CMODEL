#pragma once
#ifdef FTLPU_EXPERIMENTAL_VXM_COLUMNS
#include "ftlpu/vxm/column_program.hpp"
#include "ftlpu/vxm/resident_controller.hpp"
#include <bit>

namespace ftlpu::rtl {

// One NVX2 lane. A request reserves one fixed edge on the column's single
// retirement port. Each mask bit is a distinct multiplier at that stage,
// not repeated use of one multiplier. LUT ports are reserved at issue.
class VxmColumnAlu {
  static constexpr unsigned depth = hw::config::kVxmSpecialCycles;
  static_assert(depth == 8 && hw::config::kVxmBasicCycles == 1 &&
                hw::config::kVxmMultiplyCycles == 2);
  unsigned column_, head_{}, pending_{};
  struct Slot {
    std::optional<VxmAlu::Result> result;
    unsigned multipliers{};
  };
  std::array<Slot, depth> pipe_{};
  unsigned occupied_{};

  unsigned multiply_mask(VxmOperation op) const {
    if (op == VxmOperation::Multiply)
      return 0x01; // standalone product, retired on the next edge
    if (op < VxmOperation::Special0)
      return 0;
    switch (vxm_column_lut(column_, op)) {
    case 0: return 0xfb; // exp: range x2, index, polynomial x3, coefficient
    case 1: return 0x26; // reciprocal: interpolation, m*y, correction
    case 2: return 0x56; // rsqrt: interpolation, y*y, m*sq, correction
    default: return 0x7e; // log: u, polynomial x3, p, exponent
    }
  }

public:
  explicit VxmColumnAlu(unsigned column) : column_(column) {
    if (column >= 16)
      throw std::invalid_argument("VXM physical column");
  }
  bool idle() const { return !pending_; }
  unsigned multiplier_stages() const { return occupied_; }
  std::optional<VxmAlu::Result> tick(std::optional<VxmAlu::Request> request,
                                     const LaneLuts &luts) {
    if (request) {
      const unsigned age = vxm_operation_cycles(request->operation) - 1;
      auto &slot = pipe_[(head_ + age) % depth];
      if (slot.result)
        throw std::logic_error("VXM column result port collision");
      slot.result = VxmAlu::evaluate(column_, *request, luts);
      ++pending_;
      for (unsigned mask = multiply_mask(request->operation); mask; mask &= mask - 1) {
        const auto bit = mask & (0u - mask);
        auto &reservation = pipe_[(head_ + std::countr_zero(bit)) % depth];
        if (reservation.multipliers & bit)
          throw std::logic_error("VXM column multiplier collision");
        reservation.multipliers |= bit;
      }
    }
    auto &now = pipe_[head_];
    auto result = now.result;
    occupied_ = now.multipliers;
    now = {};
    head_ = (head_ + 1) % depth;
    if (result)
      --pending_;
    return result;
  }
};

// One forward path per physical producer and one capture path per input
// pair. A tap reads a fixed register in a finite delay line. The circular
// indexing only avoids copying all registers on each edge. Row tags and
// tap counts check the hardware schedule, never select an alternate row.
class VxmColumnEngine {
  using Vector = VxmTile::Vector;
  static constexpr unsigned lanes = VxmTile::kLanes;
  struct Cell {
    Vector data{};
    unsigned edge{}, row{}, taps{};
  };
  struct Line {
    std::vector<Cell> stages;
    unsigned depth{}, readers{}, live{};
    void reserve(unsigned latency) {
      if (!latency || latency > kVxmColumnMaxDelay + 29)
        throw std::logic_error("VXM column delay line outside physical depth");
      depth = std::max(depth, latency);
      ++readers;
    }
    void capture(unsigned edge, unsigned row, const Vector &v) {
      if (!readers)
        return;
      auto &cell = stages[edge % stages.size()];
      if (cell.taps)
        throw std::logic_error("VXM column SR overwrite");
      cell = {v, edge, row, readers};
      ++live;
    }
    const Vector &tap(unsigned edge, unsigned row, unsigned age) {
      if (!age || age > depth || age > edge)
        throw std::logic_error("VXM column invalid tap");
      auto &cell = stages[(edge - age) % stages.size()];
      if (!cell.taps || cell.edge != edge - age || cell.row != row)
        throw std::logic_error("VXM column missing SR token");
      if (!--cell.taps)
        --live;
      return cell.data;
    }
  };
  std::array<Line, 16> links_{}, inputs_{};
  std::array<unsigned, 16> samples_{}, widths_{};
  std::array<Vector, 16> feedback_{};
  std::array<unsigned, 16> pending_{};
  std::vector<VxmColumnAlu> alu_;
  VxmTile::Output out_{};
  unsigned count_{}, interval_{}, expected_{}, launches_{};
  bool configured_{};

  bool due(unsigned edge, unsigned start) const {
    return edge >= start && (edge - start) % interval_ == 0 &&
           (edge - start) / interval_ < count_;
  }
  void configure(const VxmColumnProgram &p, const VxmController::Command &cmd) {
    if (configured_)
      throw std::logic_error("VXM column reload before drain");
    if (alu_.empty())
      for (unsigned s = 0; s < 16; ++s)
        for (unsigned l = 0; l < lanes; ++l)
          alu_.emplace_back(s);
    count_ = cmd.count;
    interval_ = cmd.interval;
    expected_ = launches_ = 0;
    samples_.fill(0);
    for (auto *set : {&links_, &inputs_})
      for (auto &line : *set)
        line.depth = line.readers = 0;
    for (unsigned s = 0; s < 16; ++s) {
      const auto &c = p.columns[s];
      if (!c.active)
        continue;
      expected_ += count_;
      for (const auto *arg : {&c.lhs, &c.rhs}) {
        const unsigned k = arg->index;
        if (arg->source == VxmColumnSource::Stream) {
          auto &sample = samples_.at(k);
          const unsigned age = 1 + arg->delay;
          if (arg->delay > kVxmColumnMaxDelay || c.issue < age + 2 ||
              (sample && sample != c.issue - age))
            throw std::logic_error("VXM external tap timing");
          sample = c.issue - age;
          widths_[k] = 2 * vxm_column_pairs(arg->format);
          inputs_[k].reserve(age);
        } else if (arg->source == VxmColumnSource::Column) {
          if (s == k && arg == &c.rhs) continue;
          const auto arrival = vxm_column_result(p.columns.at(k));
          const auto wire = vxm_column_distance(k, s);
          if (c.issue < arrival + wire ||
              c.issue - arrival - wire > kVxmColumnMaxDelay)
            throw std::logic_error("VXM internal tap timing");
          links_[k].reserve(c.issue - arrival);
        }
      }
    }
    for (auto *set : {&links_, &inputs_})
      for (auto &line : *set)
        line.stages.resize(line.depth + 1);
    configured_ = true;
  }

  Vector operand(const VxmColumnInput &arg, const VxmColumnProgram &p,
                 unsigned edge, unsigned row) {
    Vector v{};
    switch (arg.source) {
    case VxmColumnSource::None:
      return v;
    case VxmColumnSource::Immediate:
      v.fill(arg.bits);
      break;
    case VxmColumnSource::Stream:
      v = inputs_[arg.index].tap(edge, row, 1 + arg.delay);
      break;
    case VxmColumnSource::Column:
      v = links_[arg.index].tap(edge, row,
              edge - row * interval_ - vxm_column_result(p.columns[arg.index]));
      break;
    }
    if (arg.format != Format::Fp32)
      for (auto &bits : v)
        bits = vxmath::convert(true, arg.format, Format::Fp32, bits).bits;
    return v;
  }

public:
  using LutPorts = std::array<std::array<bool, lanes>, hw::config::kVxmLutFunctions>;
  bool idle() const { return !configured_; }
  const VxmTile::Output &output() const { return out_; }
  std::array<bool, 32> required_streams(unsigned edge) const {
    std::array<bool, 32> r{};
    if (configured_)
      for (unsigned i = 0; i < 16; ++i)
        if (samples_[i] && due(edge, samples_[i]))
          for (unsigned b = 0; b < widths_[i]; ++b)
            r[2 * i + b] = true;
    return r;
  }

  const VxmTile::Output &tick(unsigned edge, const VxmColumnProgram &p,
                             const VxmController::Command &cmd, bool load,
                             bool execute, const VxmTile::Input &in,
                             const VxmTile &tile) {
    LutPorts ports{};
    out_ = {};
    if (load)
      configure(p, cmd);
    if (!configured_)
      return out_;
    if (execute != due(edge, 2))
      throw std::logic_error("VXM column launch timing");
    if (execute)
      ++launches_;
    for (unsigned i = 0; i < 16; ++i) {
      if (!samples_[i] || !due(edge, samples_[i]))
        continue;
      Vector v{};
      for (unsigned b = 0; b < widths_[i]; ++b) {
        const auto sr = 2 * i + b;
        for (unsigned l = 0; l < lanes; ++l) {
          auto byte = in.stream[sr][l];
          if (!byte)
            throw std::logic_error("VXM column missing external stream pair");
          v[l] |= std::uint32_t(*byte) << (8 * b);
        }
        out_.consume[sr] = true;
      }
      inputs_[i].capture(edge, (edge - samples_[i]) / interval_, v);
    }

    for (unsigned s = 0; s < 16; ++s) {
      const auto &c = p.columns[s];
      if (!c.active)
        continue;
      const bool issue = due(edge, c.issue);
      if (!issue && !pending_[s])
        continue;
      const unsigned row = issue ? (edge - c.issue) / interval_ : 0;
      Vector a{}, b{}, result{};
      if (issue) {
        if (row >= launches_)
          throw std::logic_error("VXM column issue without launch");
        a = operand(c.lhs, p, edge, row);
        if (vxm_column_reduce(c, s)) {
          if (row) b = feedback_[s];
          else b.fill(c.op == VxmOperation::Max ? 0xff800000u : 0u);
        } else {
          b = operand(c.rhs, p, edge, row);
        }
        ++pending_[s];
        out_.issued_stages |= std::uint16_t(1u << s);
        if (c.op != VxmOperation::Bypass)
          out_.arithmetic_stages |= std::uint16_t(1u << s);
      }
      const auto result_edge = vxm_column_result(c);
      const bool complete = due(edge, result_edge);
      const unsigned tag = complete ? (edge - result_edge) / interval_ : 0;
      for (unsigned l = 0; l < lanes; ++l) {
        const auto &luts = tile.lane_luts(l);
        std::optional<VxmAlu::Request> request;
        if (issue) {
          if (c.op >= VxmOperation::Special0) {
            const auto f = vxm_column_lut(s, c.op);
            if (luts[f].configured &&
                VxmArithmetic::requires_lut(f, Format::Fp32, a[l])) {
              if (ports[f][l])
                throw std::logic_error("VXM superlane LUT collision");
              ports[f][l] = true;
            }
          }
          request = VxmAlu::Request{c.op, Format::Fp32, a[l], b[l], std::uint16_t(row)};
        }
        auto y = alu_[s * lanes + l].tick(request, luts);
        if (bool(y) != complete || (y && (y->fault || y->tag != tag)))
          throw std::logic_error("VXM column ALU retirement fault");
        if (y)
          result[l] = c.output == Format::Fp32 ? y->bits :
              vxmath::convert(true, Format::Fp32, c.output, y->bits).bits;
      }
      if (!complete)
        continue;
      if (!pending_[s])
        throw std::logic_error("VXM column retirement without issue");
      --pending_[s];
      links_[s].capture(edge, tag, result);
      const bool reduce = vxm_column_reduce(c, s);
      if (reduce) feedback_[s] = result;
      if (c.emit && (!reduce || tag + 1 == count_)) {
        const auto base = c.output_pair * 2;
        for (unsigned byte = 0; byte < 2 * vxm_column_pairs(c.output); ++byte) {
          if (out_.valid.at(base + byte))
            throw std::logic_error("VXM column output SR collision");
          out_.valid[base + byte] = true;
          for (unsigned l = 0; l < lanes; ++l)
            out_.bytes[base + byte][l] = std::uint8_t(result[l] >> (byte * 8));
        }
      }
      --expected_;
    }
    if (!expected_) {
      if (launches_ != count_ ||
          std::ranges::any_of(alu_, [](const auto &a) { return !a.idle(); }))
        throw std::logic_error("VXM column ALU not drained");
      for (auto *set : {&links_, &inputs_})
        for (const auto &line : *set)
          if (line.live)
            throw std::logic_error("VXM column undrained SR");
      configured_ = false;
      out_.done = true;
    }
    return out_;
  }
};
} // namespace ftlpu::rtl
#endif
