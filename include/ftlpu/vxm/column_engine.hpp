#pragma once
#ifdef FTLPU_EXPERIMENTAL_VXM_COLUMNS
#include "ftlpu/vxm/column_program.hpp"
#include "ftlpu/vxm/column_vector.hpp"
#include "ftlpu/vxm/resident_controller.hpp"
#include <bit>

namespace ftlpu::rtl {

// The column issues all its lanes on the same edge, with the same opcode,
// tag, result latency and multiplier reservations. Clock that control once.
// The scalar test port and the whole-column engine use the same checks.
// Data, LUT access decisions and arithmetic faults remain lane-local.
template<class Result> class VxmColumnPipe {
  static constexpr unsigned depth = hw::config::kVxmSpecialCycles;
  static_assert(depth == 8 && hw::config::kVxmBasicCycles == 1 &&
                hw::config::kVxmMultiplyCycles == 2);
  unsigned column_, head_{}, pending_{};
  struct Slot {
    std::optional<Result> result;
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
  explicit VxmColumnPipe(unsigned column) : column_(column) {
    if (column >= 16)
      throw std::invalid_argument("VXM physical column");
  }
  bool idle() const { return !pending_; }
  unsigned multiplier_stages() const { return occupied_; }

  template<class Evaluate>
  std::optional<Result> advance(bool issue, VxmOperation op, unsigned selector,
                                Evaluate evaluate) {
    if (issue) {
      const bool explicit_function = selector != VxmColumn::implicit_function;
      if (explicit_function && (!kVxmAllColumnSpecial ||
          selector >= hw::config::kVxmLutFunctions || op != VxmOperation::Special0))
        throw std::invalid_argument("NVX2 column ALU function");
      const auto function = explicit_function ? selector : vxm_column_lut(column_, op);
      const unsigned age = vxm_operation_cycles(op) - 1;
      auto &slot = pipe_[(head_ + age) % depth];
      if (slot.result)
        throw std::logic_error("VXM column result port collision");
      slot.result = evaluate(column_, function, explicit_function);
      ++pending_;
      for (unsigned mask = multiply_mask(op, function); mask; mask &= mask - 1) {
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
    now.result.reset();
    now.multipliers = 0;
    head_ = (head_ + 1) % depth;
    if (result)
      --pending_;
    return result;
  }
};

class VxmColumnAlu : public VxmColumnPipe<VxmAlu::Result> {
public:
  using VxmColumnPipe<VxmAlu::Result>::VxmColumnPipe;

  template<class Banks>
  static VxmAlu::Result evaluate(unsigned column, const VxmAlu::Request& r, const Banks& luts,
                                 unsigned function, bool explicit_function) {
    if (!explicit_function) return VxmAlu::evaluate(column, r, luts);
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
    return y;
  }
  template <class Banks>
  std::optional<VxmAlu::Result> tick(std::optional<VxmAlu::Request> request,
                                     const Banks &luts,
                                     unsigned selector = VxmColumn::implicit_function) {
    return advance(bool(request), request ? request->operation : VxmOperation::Bypass, selector,
                   [&](unsigned s, unsigned f, bool specified) {
                     return evaluate(s, *request, luts, f, specified);
                   });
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
    std::size_t head{};
    void reset(unsigned length) {
      hops.assign(length, std::nullopt);
      head = 0;
    }
    // Logical hop zero is the most recent edge, including a bubble.
    // The exact validated depth and the final drain check are unchanged.
    const Register &at(unsigned index) const {
      if (index >= hops.size()) return hops.at(index);
      const auto k = head + index;
      return hops[k < hops.size() ? k : k - hops.size()];
    }
    void advance(const Register &result) {
      if (hops.empty()) return;
      head = head ? head - 1 : hops.size() - 1;
      hops[head] = result;
    }
  };
  std::array<Path, 16> links_{};
  std::array<Register, 16> inputs_{};
  std::array<unsigned, 16> samples_{}, widths_{};
  std::array<Vector, 16> feedback_{};
  std::array<unsigned, 16> pending_{};
  struct ColumnResult {
    Vector values;
    std::uint16_t tag;
    bool fault;
  };
  std::vector<VxmColumnPipe<ColumnResult>> alu_;
  VxmTile::Output out_{};
  unsigned count_{}, interval_{}, expected_{}, launches_{};
  bool configured_{};

  bool due(unsigned edge, unsigned start) const {
    if (edge < start) return false;
    const auto delta = edge - start;
    return interval_ == 1 ? delta < count_
                          : delta % interval_ == 0 && delta / interval_ < count_;
  }
  void configure(const VxmColumnProgram &p, const VxmController::Command &cmd, bool timing) {
    if (configured_)
      throw std::logic_error("VXM column reload before drain");
    validate_vxm_columns(p, cmd.count, cmd.interval);
    if (!timing && alu_.empty()) {
      alu_.reserve(16);
      for (unsigned s = 0; s < 16; ++s)
        alu_.emplace_back(s);
    }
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
      links_[k].reset(lengths[k]);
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
      v = read_register(links_[arg.index].at(
              vxm_column_distance(arg.index, consumer) - 1), row);
      break;
    }
    if (arg.format != Format::Fp32)
      vxmath::convert_lanes(v, arg.format, Format::Fp32);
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
              read_register(links_[arg->index].at(vxm_column_distance(arg->index, s) - 1), row);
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
      if (!timing) {
        const auto retired = alu_[s].advance(issue, c.op, c.special_function,
            [&](unsigned column, unsigned f, bool specified) {
              ColumnResult y{{}, std::uint16_t(row), false};
              if (c.op < VxmOperation::Special0) {
                vxmath::basic_lanes(y.values, c.op, a, b);
                return y;
              }
              for (unsigned l = 0; l < lanes; ++l) {
                const auto luts = tile.column_luts(l, column);
                if (luts[f].configured &&
                    VxmArithmetic::requires_lut(f, Format::Fp32, a[l])) {
                  const auto port = vxm_column_lut_port(column, f);
                  if (ports[port][l])
                    throw std::logic_error("VXM superlane LUT collision");
                  ports[port][l] = true;
                }
                const auto lane = VxmColumnAlu::evaluate(column,
                    {c.op, Format::Fp32, a[l], b[l], y.tag}, luts, f, specified);
                y.values[l] = lane.bits;
                y.fault |= lane.fault;
              }
              return y;
            });
        if (bool(retired) != complete || (retired && (retired->fault || retired->tag != tag)))
          throw std::logic_error("VXM column ALU retirement fault");
        if (!complete)
          continue;
        result = retired->values;
        if (c.output != Format::Fp32)
          vxmath::convert_lanes(result, Format::Fp32, c.output);
      } else if (!complete) {
        continue;
      }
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
