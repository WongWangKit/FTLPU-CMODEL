#pragma once
#include "ftlpu/vxm/program_limits.hpp"
#include "ftlpu/core/hardware_params.hpp"
#include "ftlpu/vxm/native_datapath.hpp"
#include <bitset>
#include <bit>
namespace ftlpu::rtl {
// Local stream binding. Opcodes 0..5 issue on the selected basic ALU,
// 6..9 on the group's private EXP, reciprocal, rsqrt or log SFU port.
struct LocalSlot : VxmLocal {
  unsigned opcode;
  static LocalSlot bind(unsigned s, unsigned chain, unsigned word) {
    const auto d = VxmLocal::decode(s, chain, word);
    const auto op = unsigned(d.operation);
    return {d, op >= 6 && s % 4 == 3 ? op + 1 : op};
  }
  unsigned encode() const {
    unsigned mux = head ? unsigned(lhs) + 4 * unsigned(rhs) :
                   rhs == OperandSource::Original ? 0 :
                   rhs == OperandSource::Auxiliary ? 1 :
                   rhs == OperandSource::Immediate ? 2 : 3;
    return opcode | (mux << 4);
  }
  static unsigned control(unsigned q, unsigned chain, unsigned slot) {
    const unsigned op = slot & 15, mux = slot >> 4;
    const auto word = (op == 9 ? 0x26u : op >= 7 ? op - 1 : op) |
                      (mux << ((q & 1) || q % (2 << chain) == 0 ? 3 : 5));
    if (word > 255 || bind(q, chain, word).encode() != slot)
      throw std::invalid_argument("invalid NVX3 group operand or SFU binding");
    return word;
  }
  std::uint32_t evaluate(Format f, std::uint32_t a, std::uint32_t b,
                         const LaneLuts &lut, bool &fault) const {
    switch (opcode) {
    case 6: return VxmArithmetic::exp(f, a, lut[0], fault);
    case 7: case 8:
      return VxmArithmetic::reciprocal_or_rsqrt(opcode == 8, f, a, lut[opcode-6], fault);
    case 9: return VxmArithmetic::log(f, a, lut[3], fault);
    default: return vxmath::basic(operation, f, a, b);
    }
  }
};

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
    std::uint16_t issued_stages{}, arithmetic_stages{}, feedback{};
    std::uint8_t sfu{}, forwarded{};
    std::array<std::array<std::uint8_t, kLanes>, 16> bytes{};
    std::array<std::optional<Vector>, 16> tail{};
    bool execute_ready = false, configure_ready = true, done = false,
         fault = false;
  };
  void reset() {
    for (auto &a : lhs_)
      for (auto &b : a)
        b.reset();
    for (auto &a : rhs_)
      for (auto &b : a)
        b.reset();
    pipeline_ = {};
    values_ = {};
    out_ = {};
    configured_ = false;
    const auto reset_banks = [](auto &banks) {
      for (auto &lane : banks)
        for (auto &bank : lane) {
          bank.configured = false;
          bank.minimum = 0;
          bank.width = 0x3c00;
        }
    };
    reset_banks(luts_);
    for (auto &copy : group_copies_) reset_banks(copy);
  }
  bool idle() const {
    return !configured_ || pipeline_.idle();
  }
  void configure_lut(unsigned bank, unsigned row, std::uint64_t value,
                     std::uint16_t minimum, std::uint16_t width) {
    if (bank >= hw::config::kVxmLutFunctions || row >= hw::config::kVxmLutEntries)
      throw std::out_of_range("LUT coordinate");
    if (!idle())
      throw std::logic_error("LUT configuration while execution is active");
    if ((bank == 0 && value > 0x3ffffff) || ((bank == 1 || bank == 2) && value >> 32) || (bank == 3 && value >> 50))
      throw std::invalid_argument("LUT row width");
    const auto broadcast = [&](auto &banks, unsigned index) {
      for (auto &lane : banks) {
        lane[index].configured = true;
        lane[index].row[row] = value;
        lane[index].minimum = minimum;
        lane[index].width = width;
      }
    };
    broadcast(luts_, bank);
    for (auto &copy : group_copies_) broadcast(copy, bank);
  }
  const LaneLuts &group_luts(unsigned group, unsigned lane) const {
    return group ? group_copies_.at(group - 1).at(lane) : lane_luts(lane);
  }
  const LaneLuts &lane_luts(unsigned lane) const { return luts_.at(lane); }
  const Output &output() const { return out_; }
  std::uint32_t required_mask() const {
    if (!configured_) return 0;
    std::uint32_t mask = 0;
    for (auto heads = pipeline_.pending & pipeline_.heads; heads; heads &= heads - 1) {
      const unsigned s = std::countr_zero(heads);
      const auto &d = pipeline_.local[s];
      if (!d.head) continue;
      const unsigned b=s/2;
      if(d.lhs==OperandSource::Stream && !lhs_[b][0].ready()) mask |= 3u << (4*b);
      if(d.rhs==OperandSource::Stream && !rhs_[b][0].ready()) mask |= 3u << (4*b+2);
    }
    return mask;
  }
  std::array<bool, 32> required_streams() const {
    std::array<bool, 32> required{};
    for (auto mask = required_mask(); mask; mask &= mask - 1)
      required[std::countr_zero(mask)] = true;
    return required;
  }
  // The fabric validates every lane before presenting a stream. A single
  // pair counter suffices for the shared one- or two-beat handshake.
  const Output &tick_segments(const Input &in, std::uint32_t valid) {
    return advance<false>(in, &valid);
  }
  const Output &tick(const Input &in, bool timing = false) {
    return timing ? advance<false>(in, nullptr) : advance<true>(in, nullptr);
  }

private:
  struct Token {
    Vector value{}, original{}, auxiliary{};
  };
  struct GroupState {
    Token result[2], sr[2], feedback[2];
    Vector accumulator[2], output;
  };
  std::array<GroupState, 8> values_{};
  static bool acc_write(unsigned s, const VxmLocal &d, Phase phase) {
    return phase.accumulate && (s % 2) &&
           (d.operation == VxmOperation::Add ||
            d.operation == VxmOperation::Max) &&
           d.rhs == OperandSource::Accumulator;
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
  // Shared issue calendar for numerical and timing-only execution.
  // Each bit denotes a whole stage: all lanes must accept a pair together.
  // Completion, writeback and forwarding are separate edges. A stage may
  // accept another request on its writeback edge, reading pre-edge state.
  struct LocalPipeline {
    static constexpr unsigned depth = std::max({
        vxm_operation_cycles(VxmOperation::Add),
        vxm_operation_cycles(VxmOperation::Multiply),
        vxm_operation_cycles(VxmOperation::Special0)});
    std::array<unsigned, depth> returns{};
    unsigned slot{}, active{}, heads{}, tails{}, arithmetic{}, last_tail{};
    unsigned pending{}, inflight{}, completed{}, end{}, tokens{}, token_end{};
    unsigned feedback{}, accumulators{}, outputs{}, high{}, acc_write{};
    std::array<LocalSlot, 16> local{};
    std::array<Phase, 16> phases{};
    Phase launch{};
    bool idle() const {
      return !(pending | inflight | completed | tokens | outputs);
    }
    void bind(const Configuration &cfg) {
      active = heads = tails = arithmetic = last_tail = 0;
      for (unsigned s = 0; s < 16; ++s) {
        if (!cfg.active[s % 8]) continue;
        const auto bit = 1u << s;
        const auto d = LocalSlot::bind(s, cfg.global.chain, cfg.words[s % 8]);
        local[s] = d;
        active |= bit;
        if (d.head) heads |= bit;
        if (d.tail) { tails |= bit; last_tail = bit; }
        if (d.operation != VxmOperation::Bypass) arithmetic |= bit;
      }
    }
  } pipeline_;

  template<bool numeric>
  const Output &advance(const Input &in, const std::uint32_t *segments) {
    auto &q = pipeline_;
    auto &o = out_;
    o.consume = {};
    o.valid = {};
    o.issued_stages = o.arithmetic_stages = 0;
    o.done = false;
    o.sfu = o.forwarded = o.feedback = 0;
    const bool can_load = q.idle();
    const bool can_launch = configured_ && !in.configure && !q.pending && q.tails;
    const unsigned length = 2u << configuration_.global.chain;
    for (auto bits = q.outputs; bits; bits &= bits - 1) {
      const unsigned b = std::countr_zero(bits), mask = 1u << b;
      if (!in.output_ready[b * 2] || !in.output_ready[b * 2 + 1]) continue;
      if (configuration_.global.compute == Format::Fp32 && !(q.high & mask))
        q.high |= mask;
      else {
        q.high &= ~mask;
        q.outputs &= ~mask;
      }
    }

    unsigned forward = 0, forward_end = 0, feedback = 0, writes = 0;
    for (auto bits = q.completed; bits; bits &= bits - 1) {
      const unsigned s = std::countr_zero(bits), bit = 1u << s;
      const auto &p = q.phases[s];
      o.tail[s].reset();
      if (q.acc_write & bit) {
        writes |= bit;
        if (!p.last) continue;
      }
      if (!(q.tails & bit)) {
        forward |= bit << 1;
        forward_end |= (q.end & bit) << 1;
      } else if (p.output && (p.last || (p.output_each && !p.accumulate))) {
        const auto port = 1u << vxmOutputBlock(s);
        if (q.outputs & port) o.fault = true;
        q.outputs |= port;
        if constexpr (numeric) values_[s/2].output = values_[s/2].result[s%2].value;
      } else feedback |= bit;
    }
    // On a writeback+issue edge the new operation still reads the
    // previous accumulator and SR. Snapshot only the retiring tokens.
    std::array<Token, 16> retire;
    if constexpr (numeric)
      for (auto mask = q.completed; mask; mask &= mask-1) {
        const unsigned s = std::countr_zero(mask);
        retire[s] = values_[s/2].result[s%2];
      }
    for (auto bits = q.pending & (q.heads | q.tokens); bits; bits &= bits - 1) {
      const unsigned s = std::countr_zero(bits), bit = 1u << s, b = s / 2;
      const auto &d = q.local[s];
      const bool acc = acc_write(s, d, q.launch);
      bool ready = !(q.inflight & bit);
      if (d.lhs == OperandSource::Immediate || d.rhs == OperandSource::Immediate)
        ready &= in.immediate[s % 8].has_value();
      if (d.head) {
        if (d.lhs == OperandSource::Feedback) ready &= bool(q.feedback & (bit << (length - 1)));
        if (d.lhs == OperandSource::Stream) ready &= lhs_[b][0].ready();
        if (d.rhs == OperandSource::Stream) ready &= rhs_[b][0].ready();
        if (!ready) {
          const auto accept = [&](unsigned first, unsigned width, auto &lanes) {
            if constexpr (numeric) {
              capture(in, first, width, lanes, o);
              return;
            }
            if (segments) {
              if (((*segments >> first) & 3u) != 3u) return;
            } else {
              for (unsigned l = 0; l < kLanes; ++l)
                if (!in.stream[first][l] || !in.stream[first + 1][l]) return;
            }
            if (lanes[0].tick(0, width))
              o.consume[first] = o.consume[first + 1] = true;
          };
          if (d.lhs == OperandSource::Stream)
            accept(b * 4, configuration_.global.lhs_bits, lhs_[b]);
          if (d.rhs == OperandSource::Stream)
            accept(b * 4 + 2, configuration_.global.rhs_bits, rhs_[b]);
          continue;
        }
        if (d.lhs == OperandSource::Feedback) q.feedback &= ~(bit << (length - 1));

      } else {
        if (d.rhs == OperandSource::Accumulator && !(acc && q.launch.first))
          ready &= bool(q.accumulators & bit);
        if (!ready) continue;
        q.tokens &= ~bit;
      }
      if (d.opcode >= 6) o.sfu |= 1u << b;
      if (d.lhs == OperandSource::Feedback ||
          (d.rhs == OperandSource::Accumulator && !(acc && q.launch.first)))
        o.feedback |= bit;
      if constexpr (numeric) {
        auto &group = values_[b];
        auto &result = group.result[s%2];
        if (!d.head) result = group.sr[s%2];
        else if (d.lhs == OperandSource::Feedback) {
          const auto tail = s + length - 1;
          result = values_[tail/2].feedback[tail%2];
        }
        const auto &g = configuration_.global;
        const auto imm = in.immediate[s%8].value_or(0);
        const auto convert = [&](unsigned value, Format from) {
          const auto c = vxmath::convert(true, from, g.compute, value);
          o.fault |= c.fault || !c.valid;
          return c.bits;
        };
        for (unsigned lane = 0; lane < kLanes; ++lane) {
          auto &a = result.value[lane];
          unsigned rhs = imm;
          if (d.head) {
            if (d.rhs == OperandSource::Stream) rhs = convert(rhs_[b][lane].value(), g.rhs);
            if (d.lhs != OperandSource::Feedback) {
              a = d.lhs == OperandSource::Stream ? convert(lhs_[b][lane].value(), g.lhs) : imm;
              result.original[lane] = a;
              result.auxiliary[lane] = rhs;
            }
          } else if (d.rhs == OperandSource::Original) rhs = result.original[lane];
          else if (d.rhs == OperandSource::Auxiliary) rhs = result.auxiliary[lane];
          else if (d.rhs == OperandSource::Accumulator) {
            if (acc && q.launch.first)
              rhs = d.operation != VxmOperation::Max ? 0 :
                    g.compute == Format::Fp32 ? 0xff800000 :
                    g.compute == Format::Bf16 ? 0xff80 : 0xfc00;
            else rhs = group.accumulator[s%2][lane];
          }
          a = d.evaluate(g.compute, a, rhs, group_luts(b, lane), o.fault);
        }
      }
      if (d.head) {
        for (unsigned l = 0; l < (numeric ? kLanes : 1u); ++l) {
          lhs_[b][l].reset();
          rhs_[b][l].reset();
        }
      }
      const bool last = d.head ? (bit << (length - 1)) == q.last_tail && q.launch.last
                               : bool(q.token_end & bit);
      q.end = (q.end & ~bit) | (last ? bit : 0u);
      q.acc_write = (q.acc_write & ~bit) | (acc ? bit : 0u);
      q.phases[s] = q.launch;
      q.pending &= ~bit;
      q.inflight |= bit;
      q.returns[(q.slot + vxm_operation_cycles(d.operation) - 1) % q.depth] |= bit;
      o.issued_stages |= static_cast<std::uint16_t>(bit);
    }
    o.arithmetic_stages = static_cast<std::uint16_t>(o.issued_stages & q.arithmetic);
    for (auto m = o.sfu; m; m &= m-1)
      o.arithmetic_stages &= ~(2u << (2 * std::countr_zero(unsigned(m))));
    for (auto m = forward; m; m &= m-1) {
      const unsigned s = std::countr_zero(m);
      if (!(s & 1)) o.forwarded |= 1u << (s/2 - 1);
      if constexpr (numeric) values_[s/2].sr[s%2] = retire[s-1];
    }
    if constexpr (numeric) {
      for (auto m = feedback | writes; m; m &= m-1) {
        const unsigned s = std::countr_zero(m);
        if (feedback & (1u << s)) values_[s/2].feedback[s%2] = retire[s];
        if (writes & (1u << s)) values_[s/2].accumulator[s%2] = retire[s].value;
      }
    }
    if ((q.tokens & forward) || (q.feedback & feedback)) o.fault = true;
    q.tokens |= forward;
    q.token_end = (q.token_end & ~forward) | forward_end;
    q.feedback |= feedback;
    q.accumulators |= writes;
    q.completed = q.returns[q.slot];
    q.returns[q.slot] = 0;
    q.slot = (q.slot + 1) % q.depth;
    q.inflight &= ~q.completed;
    o.done = bool(q.completed & q.last_tail & q.end);
    for (auto bits = q.completed & q.tails; bits; bits &= bits - 1) {
      const unsigned s = std::countr_zero(bits);
      if (!(q.acc_write & (1u << s)) || q.phases[s].last) {
        if constexpr (numeric) o.tail[s] = values_[s/2].result[s%2].value;
        else o.tail[s].emplace();
      }
    }
    if (in.configure) {
      if (!can_load) o.fault = true;
      else {
        configuration_ = *in.configure;
        const auto &g = configuration_.global;
        g.encode();
        if (g.lhs_bits != (g.lhs == Format::Fp32) || g.rhs_bits != (g.rhs == Format::Fp32))
          o.fault = true;
        q.bind(configuration_);
        configured_ = true;
        for (auto &block : lhs_) for (auto &x : block) x.reset();
        for (auto &block : rhs_) for (auto &x : block) x.reset();
      }
    }
    if (in.execute) {
      if (!can_launch) o.fault = true;
      else { q.pending = q.active; q.launch = in.phase; }
    }
    for (auto bits = q.outputs; bits; bits &= bits - 1) {
      const auto stream = vxmFirstOutputStream(std::countr_zero(bits));
      o.valid[stream] = o.valid[stream + 1] = true;
      if constexpr (numeric) {
        const unsigned b = std::countr_zero(bits);
        for (unsigned l = 0; l < kLanes; ++l) {
          const auto value = values_[b].output[l] >> ((q.high & (1u << b)) ? 16 : 0);
          o.bytes[stream][l] = std::uint8_t(value);
          o.bytes[stream+1][l] = std::uint8_t(value >> 8);
        }
      }
    }
    o.configure_ready = q.idle();
    o.execute_ready = configured_ && !in.configure && !q.pending && q.tails;
    return o;
  }
  Configuration configuration_{};
  bool configured_ = false;
  std::array<LaneLuts, kLanes> luts_{};
  // Group 0 reuses the original banks. Each other SFU has one private copy.
  std::vector<std::array<LaneLuts, kLanes>> group_copies_{7};
  std::array<std::array<VxmInput, kLanes>, 8> lhs_, rhs_;
  Output out_;
};
} // namespace ftlpu::rtl
