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

  unsigned multiply_mask(VxmOperation op, unsigned function) const {
    if (op == VxmOperation::Multiply)
      return 0x01; // standalone product, retired on the next edge
    if (op < VxmOperation::Special0)
      return 0;
    switch (function) {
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
  template <class Banks>
  std::optional<VxmAlu::Result> tick(std::optional<VxmAlu::Request> request,
                                     const Banks &luts,
                                     unsigned selector = VxmColumn::implicit_function) {
    if (request) {
      const auto &r = *request;
      const bool explicit_function = selector != VxmColumn::implicit_function;
      if (explicit_function && (!kVxmAllColumnSpecial ||
          selector >= hw::config::kVxmLutFunctions || r.operation != VxmOperation::Special0))
        throw std::invalid_argument("NVX2 column ALU function");
      const auto function = explicit_function ? selector : vxm_column_lut(column_, r.operation);
      const unsigned age = vxm_operation_cycles(request->operation) - 1;
      auto &slot = pipe_[(head_ + age) % depth];
      if (slot.result)
        throw std::logic_error("VXM column result port collision");
      if (!explicit_function) {
        slot.result = VxmAlu::evaluate(column_, r, luts);
      } else {
        VxmAlu::Result y{0, r.tag, false};
        const auto &bank = luts[function];
        switch (function) {
        case 0:
          y.bits = VxmArithmetic::exp(r.format, r.lhs, bank, y.fault);
          break;
        case 1:
        case 2:
          y.bits = VxmArithmetic::reciprocal_or_rsqrt(function == 2, r.format, r.lhs,
                                                     bank, y.fault);
          break;
        case 3:
          y.bits = VxmArithmetic::log(r.format, r.lhs, bank, y.fault);
          break;
        }
        slot.result = y;
      }
      ++pending_;
      for (unsigned mask = multiply_mask(request->operation, function); mask; mask &= mask - 1) {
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

// Each input pair has one sampling register. Every producer has a forward
// path with one stage per physical hop, including the existing return wire.
// A consumer can only see its own position, never an older register.
class VxmColumnEngine {
  using Vector = VxmTile::Vector;
  static constexpr unsigned lanes = VxmTile::kLanes;
  struct Token {
    Vector data;
    unsigned row; // Diagnostic only, never used to select a register.
  };
  using Register = std::optional<Token>;
  struct Path {
    std::vector<Register> hops;
    void advance(const Register &result) {
      if (hops.empty()) return;
      for (auto i = hops.size() - 1; i > 0; --i)
        hops[i] = hops[i - 1];
      hops[0] = result;
    }
  };
  std::array<Path, 16> links_{};
  std::array<Register, 16> inputs_{};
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
  void configure(const VxmColumnProgram &p, const VxmController::Command &cmd, bool timing) {
    if (configured_)
      throw std::logic_error("VXM column reload before drain");
    validate_vxm_columns(p, cmd.count, cmd.interval);
    if (!timing && alu_.empty())
      for (unsigned s = 0; s < 16; ++s)
        for (unsigned l = 0; l < lanes; ++l)
          alu_.emplace_back(s);
    count_ = cmd.count;
    interval_ = cmd.interval;
    expected_ = launches_ = 0;
    samples_.fill(0);
    inputs_.fill(std::nullopt);
    std::array<unsigned, 16> lengths{};
    for (unsigned s = 0; s < 16; ++s) {
      const auto &c = p.columns[s];
      if (!c.active)
        continue;
      expected_ += count_;
      for (const auto *arg : {&c.lhs, &c.rhs}) {
        const unsigned k = arg->index;
        if (arg->source == VxmColumnSource::Stream) {
          samples_[k] = c.issue - 1;
          widths_[k] = 2 * vxm_column_pairs(arg->format);
        } else if (arg->source == VxmColumnSource::Column && s != k) {
          lengths[k] = std::max(lengths[k], vxm_column_distance(k, s));
        }
      }
    }
    for (unsigned k = 0; k < links_.size(); ++k)
      links_[k].hops.assign(lengths[k], std::nullopt);
    configured_ = true;
  }

  static const Vector &read_register(const Register &reg, unsigned row) {
    if (!reg || reg->row != row)
      throw std::logic_error("VXM column missing SR token");
    return reg->data;
  }

  Vector operand(const VxmColumnInput &arg, unsigned consumer, unsigned row) const {
    Vector v{};
    switch (arg.source) {
    case VxmColumnSource::None:
      return v;
    case VxmColumnSource::Immediate:
      v.fill(arg.bits);
      break;
    case VxmColumnSource::Stream:
      v = read_register(inputs_[arg.index], row);
      break;
    case VxmColumnSource::Column:
      v = read_register(links_[arg.index].hops.at(
              vxm_column_distance(arg.index, consumer) - 1), row);
      break;
    }
    if (arg.format != Format::Fp32)
      for (auto &bits : v)
        bits = vxmath::convert(true, arg.format, Format::Fp32, bits).bits;
    return v;
  }

public:
  using LutPorts = std::array<std::array<bool, lanes>, kVxmColumnLutPorts>;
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
                             const VxmTile &tile, bool timing = false) {
    LutPorts ports{};
    out_ = {};
    if (load)
      configure(p, cmd, timing);
    if (!configured_)
      return out_;
    if (execute != due(edge, 2))
      throw std::logic_error("VXM column launch timing");
    if (execute)
      ++launches_;
    // Read the preceding edge first, independent of column iteration order.
    std::array<Register, 16> results{};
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
        // The validated column schedule fixes issue, retirement, reduction
        // and LUT reservations. Check producer row tags even without ALUs.
        if (timing) {
          for (const auto* arg : {&c.lhs, &c.rhs}) {
            if (arg->source == VxmColumnSource::Stream)
              read_register(inputs_[arg->index], row);
            if (arg->source == VxmColumnSource::Column && arg->index != s)
              read_register(links_[arg->index].hops.at(vxm_column_distance(arg->index, s) - 1), row);
          }
        } else a = operand(c.lhs, s, row);
        if (vxm_column_reduce(c, s)) {
          if (row) b = feedback_[s];
          else b.fill(c.op == VxmOperation::Max ? 0xff800000u : 0u);
        } else if (!timing) {
          b = operand(c.rhs, s, row);
        }
        ++pending_[s];
        out_.issued_stages |= std::uint16_t(1u << s);
        if (c.op != VxmOperation::Bypass)
          out_.arithmetic_stages |= std::uint16_t(1u << s);
      }
      const auto result_edge = vxm_column_result(c);
      const bool complete = due(edge, result_edge);
      const unsigned tag = complete ? (edge - result_edge) / interval_ : 0;
      if (!timing) for (unsigned l = 0; l < lanes; ++l) {
        const auto luts = tile.column_luts(l, s);
        std::optional<VxmAlu::Request> request;
        if (issue) {
          if (c.op >= VxmOperation::Special0) {
            const auto f = vxm_column_lut(s, c);
            if (luts[f].configured &&
                VxmArithmetic::requires_lut(f, Format::Fp32, a[l])) {
              const auto port = vxm_column_lut_port(s, f);
              if (ports[port][l])
                throw std::logic_error("VXM superlane LUT collision");
              ports[port][l] = true;
            }
          }
          request = VxmAlu::Request{c.op, Format::Fp32, a[l], b[l], std::uint16_t(row)};
        }
        auto y = alu_[s * lanes + l].tick(request, luts, c.special_function);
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
      results[s] = Token{result, tag};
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
    // Clock every hop even on bubbles. Only a global compute freeze stops
    // the clock. A new sample replaces the preceding one on this same edge.
    for (unsigned s = 0; s < links_.size(); ++s)
      links_[s].advance(results[s]);
    for (unsigned i = 0; i < 16; ++i) {
      inputs_[i].reset();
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
      inputs_[i] = Token{v, (edge - samples_[i]) / interval_};
    }

    if (!expected_) {
      if (launches_ != count_ ||
          std::ranges::any_of(alu_, [](const auto &a) { return !a.idle(); }))
        throw std::logic_error("VXM column ALU not drained");
      for (const auto &path : links_)
        for (const auto &hop : path.hops)
          if (hop)
            throw std::logic_error("VXM column undrained SR");
      configured_ = false;
      out_.done = true;
    }
    return out_;
  }
};
} // namespace ftlpu::rtl
#endif
