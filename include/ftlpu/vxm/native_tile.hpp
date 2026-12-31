#pragma once
#include "ftlpu/core/hardware_params.hpp"
#include "ftlpu/sr/activation_quantizer.hpp"
#include "ftlpu/vxm/native_datapath.hpp"
#include "ftlpu/vxm/program_limits.hpp"
namespace ftlpu::rtl {
class VxmTile {
public:
  static constexpr std::size_t kLanes = hw::kLanesPerTile;
  struct Configuration {
    VxmGlobalConfig global;
    std::array<bool, 8> active{};
    std::array<std::uint8_t, 8> words{};
  };
  struct Phase {
    bool first = true, last = true, accumulate = false, output = true;
    bool output_each = false;
  };
  using Vector = std::array<std::uint32_t, kLanes>;
  struct Input {
    std::optional<Configuration> configure;
    bool execute = false;
    Phase phase;
    std::array<std::optional<std::uint32_t>, 8> immediate{};
    std::array<std::array<std::optional<std::uint8_t>, kLanes>, 32> stream{};
    std::array<bool, 16> output_ready;
    Input() { output_ready.fill(true); }
  };
  struct Output {
    std::array<bool, 32> consume{};
    std::array<bool, 16> valid{};
    std::uint16_t issued_stages{}, arithmetic_stages{};
    std::array<std::array<std::uint8_t, kLanes>, 16> bytes{};
    std::array<std::optional<Vector>, 16> tail{};
    bool execute_ready = false, configure_ready = true, done = false,
         fault = false;
  };
  static constexpr unsigned kLutCopies = hw::config::kVxmLutCopies;
  static constexpr unsigned kStagesPerCopy = hw::config::kVxmStagesPerLutCopy;
  static_assert(kLutCopies * kStagesPerCopy == 16 && kStagesPerCopy == 4);
  VxmTile() : luts_(kLutCopies) {
    for (unsigned s = 0; s < 16; ++s)
      for (unsigned l = 0; l < kLanes; ++l)
        alu_.emplace_back(s);
  }
  void reset() {
    for (auto &a : alu_)
      a.reset();
    for (auto &a : lhs_)
      for (auto &b : a)
        b.reset();
    for (auto &a : rhs_)
      for (auto &b : a)
        b.reset();
    heads_ = {};
    decoded_ = {};
    metadata_ = {};
    completed_ = {};
    token_ = {};
    feedback_ = {};
    accumulator_ = {};
    output_ = {};
    output_high_ = {};
    final_seen_ = false;
    out_ = {};
    configured_ = false;
    fault_ = false;
    for (auto &copy : luts_)
      for (auto &lane : copy)
        for (auto &bank : lane) {
          bank.configured = false;
          bank.minimum = 0;
          bank.width = 0x3c00;
        }
  }
  bool idle() const {
    for (const auto &head : heads_)
      if (!head.empty())
        return false;
    for (unsigned s = 0; s < 16; ++s)
      if (!metadata_[s].empty() || completed_[s] || token_[s])
        return false;
    for (const auto &o : output_)
      if (o)
        return false;
    return true;
  }
  void configure_lut(unsigned bank, unsigned row, std::uint64_t value,
                     std::uint16_t minimum, std::uint16_t width) {
    if (bank >= hw::config::kVxmLutFunctions ||
        row >= hw::config::kVxmLutEntries)
      throw std::out_of_range("LUT coordinate");
    if (!idle())
      throw std::logic_error("LUT configuration while execution is active");
    if ((bank == 0 && value > 0x3ffffff) ||
        ((bank == 1 || bank == 2) && value >> 32) || (bank == 3 && value >> 50))
      throw std::invalid_argument("LUT row width");
    // One physical read port per lane/function in each four-column group.
    for (auto &copy : luts_)
      for (auto &lane : copy) {
        lane[bank].configured = true;
        lane[bank].row[row] = value;
        lane[bank].minimum = minimum;
        lane[bank].width = width;
      }
  }
  const LaneLuts &lane_luts(unsigned lane, unsigned copy = 0) const {
    return luts_.at(copy).at(lane);
  }
  const Output &output() const { return out_; }

  std::array<bool, 32> required_streams() const {
    std::array<bool, 32> required{};
    for (unsigned b = 0; b < 8; ++b) {
      if (heads_[b].empty())
        continue;
      const auto &d = *decoded_[2 * b];
      const bool next = heads_[b].size() > 1 && can_issue_head(b, d);
      if (d.lhs == OperandSource::Stream && (!lhs_[b][0].ready() || next))
        required[4 * b] = required[4 * b + 1] = true;
      if (d.rhs == OperandSource::Stream && (!rhs_[b][0].ready() || next))
        required[4 * b + 2] = required[4 * b + 3] = true;
    }
    return required;
  }

  const Output &tick(const Input &in) {
    Output o;
    o.fault = fault_;
    const bool config_ready = idle();
    const bool launch = in.execute && !in.configure && launch_ready();
    if (in.execute && !launch)
      o.fault = true;

    // Free a complete output pair before accepting a replacement. A blocked
    // high half holds the pair and backpressures only its own chain.
    for (unsigned b = 0; b < 8; ++b) {
      if (!output_[b] || !in.output_ready[2 * b] || !in.output_ready[2 * b + 1])
        continue;
      if (configuration_.global.output_format() == Format::Fp32 &&
          !output_high_[b])
        output_high_[b] = true;
      else {
        output_[b].reset();
        output_high_[b] = false;
      }
    }

    // Walk toward the heads. A successor may consume its old token and
    // receive a replacement on this edge, never execute the replacement.
    std::array<std::optional<Token>, 16> feedback_write{};
    for (int s = 15; s >= 0; --s) {
      if (!decoded_[s])
        continue;
      const auto &d = *decoded_[s];
      if (completed_[s] && !retire(s, d, feedback_write[s]))
        continue;
      auto &fifo = metadata_[s];
      const unsigned b = s / 2;
      const bool have_input = d.head ? !heads_[b].empty() : bool(token_[s]);
      if (!have_input && fifo.empty())
        continue;
      Token t;
      Vector rhs{};
      const bool issue = have_input && operands(s, d, in, t, rhs, o);
      if (issue) {
        fifo.push(t.side);
        o.issued_stages |= std::uint16_t(1u << s);
        if (d.operation != VxmOperation::Bypass)
          o.arithmetic_stages |= std::uint16_t(1u << s);
        if (d.head) {
          heads_[b].pop();
          if (d.lhs == OperandSource::Feedback)
            feedback_[s + length() - 1].reset();
          for (auto &v : lhs_[b])
            v.reset();
          for (auto &v : rhs_[b])
            v.reset();
        } else
          token_[s].reset();
      }
      // Replacement input can be sampled as the old operands issue.
      if (d.head && !heads_[b].empty()) {
        if (d.lhs == OperandSource::Stream)
          capture(in, 4 * b, configuration_.global.lhs_bits, lhs_[b], o);
        if (d.rhs == OperandSource::Stream)
          capture(in, 4 * b + 2, configuration_.global.rhs_bits, rhs_[b], o);
      }
      if (!issue && fifo.empty())
        continue;
      for (unsigned l = 0; l < kLanes; ++l) {
        std::optional<VxmAlu::Request> req;
        if (issue)
          req = VxmAlu::Request{d.operation, configuration_.global.compute,
                                t.value[l], rhs[l], 0};
        auto result =
            alu_[s * kLanes + l].tick(req, luts_[s / kStagesPerCopy][l]);
        if (!result)
          continue;
        if (!l) {
          completed_[s].emplace().side = fifo.front();
          fifo.pop();
        }
        o.fault |= result->fault;
        completed_[s]->value[l] = result->bits;
      }
      if (completed_[s] && d.tail) {
        const auto &c = *completed_[s];
        if (!acc_write(s, d, c.side.phase) || c.side.phase.last)
          o.tail[s] = c.value;
        final_seen_ |= c.side.phase.last;
      }
    }
    for (unsigned s = 0; s < 16; ++s)
      if (feedback_write[s])
        feedback_[s] = feedback_write[s];

    if (in.configure) {
      if (!config_ready)
        o.fault = true;
      else
        configure(*in.configure, o);
    }
    if (launch)
      for (unsigned b = 0; b < 8; ++b)
        if (decoded_[2 * b] && decoded_[2 * b]->head)
          heads_[b].push(in.phase);

    for (unsigned b = 0; b < 8; ++b) {
      if (!output_[b])
        continue;
      const auto lo = vxmFirstOutputStream(b);
      o.valid[lo] = o.valid[lo + 1] = true;
      for (unsigned l = 0; l < kLanes; ++l) {
        const auto value = (*output_[b])[l] >> (output_high_[b] ? 16 : 0);
        o.bytes[lo][l] = std::uint8_t(value);
        o.bytes[lo + 1][l] = std::uint8_t(value >> 8);
      }
    }
    fault_ = o.fault;
    o.configure_ready = idle();
    o.done = final_seen_ && o.configure_ready;
    if (o.done)
      final_seen_ = false;
    o.execute_ready = !in.configure && launch_ready();
    out_ = std::move(o);
    return out_;
  }

private:
  // Size each stage at configuration time. Basic operations need one slot,
  // Multiply two and a fully occupied special pipeline eight. No result
  // vectors or LUT values are duplicated in the sideband FIFO.
  template <class T> class Fifo {
  public:
    void configure(unsigned depth) {
      entries_.resize(depth);
      read_ = used_ = 0;
    }
    bool empty() const { return !used_; }
    bool full() const { return used_ == entries_.size(); }
    unsigned size() const { return used_; }
    const T &front() const {
      if (empty())
        throw std::logic_error("VXM FIFO underflow");
      return entries_[read_];
    }
    void push(const T &value) {
      if (full())
        throw std::logic_error("VXM FIFO overflow");
      entries_[(read_ + used_) % entries_.size()] = value;
      ++used_;
    }
    void pop() {
      if (empty())
        throw std::logic_error("VXM FIFO underflow");
      read_ = (read_ + 1) % entries_.size();
      --used_;
    }

  private:
    std::vector<T> entries_;
    unsigned read_{}, used_{};
  };
  struct Metadata {
    Vector original{}, auxiliary{};
    Phase phase;
  };
  struct Token {
    Vector value{};
    Metadata side;
  };

  unsigned length() const { return 2u << configuration_.global.chain; }

  bool launch_ready() const {
    if (!configured_ || fault_)
      return false;
    bool active = false;
    for (unsigned b = 0; b < 8; ++b)
      if (decoded_[2 * b] && decoded_[2 * b]->head) {
        if (heads_[b].full())
          return false;
        active = true;
      }
    return active;
  }

  void configure(const Configuration &cfg, Output &o) {
    static_assert(hw::config::kVxmSpecialMetadataDepth ==
                  hw::config::kVxmSpecialCycles);
    configuration_ = cfg;
    const auto &g = cfg.global;
    g.encode();
    if (g.lhs_bits != unsigned(g.lhs == Format::Fp32) ||
        g.rhs_bits != unsigned(g.rhs == Format::Fp32))
      o.fault = true;
    decoded_ = {};
    for (unsigned s = 0; s < 16; ++s) {
      if (cfg.active[s % 8] != cfg.active[(s - s % length()) % 8])
        o.fault = true;
      if (!cfg.active[s % 8])
        continue;
      try {
        const auto d = VxmLocal::decode(s, g.chain, cfg.words[s % 8]);
        decoded_[s] = d;
        metadata_[s].configure(vxm_operation_cycles(d.operation));
        // Capture, issue, registered ready and one cycle of mirror skew.
        // The fourth phase keeps the leading head fed when both queues
        // filled before the first SR data arrived.
        if (d.head)
          heads_[s / 2].configure(hw::config::kVxmHeadPhaseDepth);
      } catch (const std::invalid_argument &) {
        o.fault = true;
      }
    }
    configured_ = !o.fault;
  }

  bool retire(unsigned s, const VxmLocal &d,
              std::optional<Token> &feedback_write) {
    const auto &c = *completed_[s];
    const auto &p = c.side.phase;
    const bool acc = acc_write(s, d, p);
    if (!acc || p.last) {
      if (!d.tail) {
        if (token_[s + 1])
          return false;
        token_[s + 1] = c;
      } else if (p.output && (p.last || (p.output_each && !p.accumulate))) {
        auto &out = output_[vxmOutputBlock(s)];
        if (out)
          return false;
        out = c.value;
        if (configuration_.global.bf16_output)
          for (auto &v : *out)
            v = ActivationQuantizer::bf16(v);
      } else
        feedback_write = c;
    }
    // A consecutive reduction reads this just-retired value on the same edge.
    if (acc)
      accumulator_[s] = c.value;
    completed_[s].reset();
    return true;
  }

  bool can_issue_head(unsigned b, const VxmLocal &d) const {
    return (d.lhs != OperandSource::Stream || lhs_[b][0].ready()) &&
           (d.lhs != OperandSource::Feedback ||
            feedback_[2 * b + length() - 1]) &&
           (d.rhs != OperandSource::Stream || rhs_[b][0].ready());
  }

  bool operands(unsigned s, const VxmLocal &d, const Input &in, Token &t,
                Vector &rhs, Output &o) const {
    const auto &g = configuration_.global;
    const auto imm = in.immediate[s % 8];
    if ((d.lhs == OperandSource::Immediate ||
         d.rhs == OperandSource::Immediate) &&
        !imm)
      return false;
    const unsigned b = s / 2;
    if (d.head) {
      if (!can_issue_head(b, d))
        return false;
      if (d.lhs == OperandSource::Feedback)
        t = *feedback_[s + length() - 1];
      t.side.phase = heads_[b].front();
      bool available = true;
      for (unsigned l = 0; l < kLanes; ++l) {
        if (d.lhs == OperandSource::Stream)
          t.value[l] =
              convert(lhs_[b][l].value(), g.lhs, g.compute, o.fault, available);
        else if (d.lhs == OperandSource::Immediate)
          t.value[l] = *imm;
        rhs[l] = d.rhs == OperandSource::Stream
                     ? convert(rhs_[b][l].value(), g.rhs, g.compute, o.fault,
                               available)
                     : *imm;
      }
      if (d.lhs != OperandSource::Feedback) {
        t.side.original = t.value;
        t.side.auxiliary = rhs;
      }
      return available;
    }
    t = *token_[s];
    if (d.rhs == OperandSource::Original)
      rhs = t.side.original;
    else if (d.rhs == OperandSource::Auxiliary)
      rhs = t.side.auxiliary;
    else if (d.rhs == OperandSource::Immediate)
      rhs.fill(*imm);
    else if (t.side.phase.first && acc_write(s, d, t.side.phase)) {
      if (d.operation == VxmOperation::Max)
        rhs.fill(g.compute == Format::Fp32   ? 0xff800000
                 : g.compute == Format::Bf16 ? 0xff80
                                             : 0xfc00);
    } else {
      if (!accumulator_[s])
        return false;
      rhs = *accumulator_[s];
    }
    return true;
  }
  static bool acc_write(unsigned s, const VxmLocal &d, Phase phase) {
    return phase.accumulate && (s % 2) &&
           (d.operation == VxmOperation::Add ||
            d.operation == VxmOperation::Max) &&
           d.rhs == OperandSource::Accumulator;
  }
  static std::uint32_t convert(std::uint32_t value, Format from, Format to,
                               bool &fault, bool &available) {
    const auto c = vxmath::convert(true, from, to, value);
    fault = fault || c.fault;
    available = available && c.valid;
    return c.bits;
  }
  static void capture(const Input &in, unsigned stream, unsigned bits,
                      std::array<VxmInput, kLanes> &values, Output &o) {
    bool available = true;
    for (unsigned l = 0; l < kLanes; ++l)
      available = available && in.stream[stream][l] && in.stream[stream + 1][l];
    if (!available)
      return;
    bool consumed = false;
    for (unsigned l = 0; l < kLanes; ++l)
      consumed =
          values[l].tick(std::uint16_t(*in.stream[stream][l]) |
                             (std::uint16_t(*in.stream[stream + 1][l]) << 8),
                         bits) ||
          consumed;
    if (consumed)
      o.consume[stream] = o.consume[stream + 1] = true;
  }
  Configuration configuration_{};
  bool configured_ = false, fault_ = false;
  std::vector<std::array<LaneLuts, kLanes>> luts_;
  std::vector<VxmAlu> alu_;
  std::array<std::array<VxmInput, kLanes>, 8> lhs_, rhs_;
  bool final_seen_ = false;
  std::array<std::optional<VxmLocal>, 16> decoded_{};
  std::array<Fifo<Phase>, 8> heads_{};
  std::array<Fifo<Metadata>, 16> metadata_{};
  std::array<std::optional<Token>, 16> token_, feedback_, completed_;
  std::array<std::optional<Vector>, 16> accumulator_;
  std::array<std::optional<Vector>, 8> output_{};
  std::array<bool, 8> output_high_{};
  Output out_;
};
} // namespace ftlpu::rtl
