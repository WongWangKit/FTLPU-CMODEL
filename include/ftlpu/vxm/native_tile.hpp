#pragma once
#include "ftlpu/vxm/program_limits.hpp"
#include "ftlpu/core/hardware_params.hpp"
#include "ftlpu/vxm/native_datapath.hpp"
#ifdef FTLPU_EXPERIMENTAL_VXM_COLUMNS
#include "ftlpu/vxm/column_lut.hpp"
#endif
#include <bitset>
#include <bit>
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
  VxmTile() {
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
    pending_ = {};
    chain_ = {};
    metadata_ = {};
    completed_ = {};
    token_ = {};
    feedback_ = {};
    accumulator_ = {};
    output_ = {};
    output_high_ = {};
    phase_ = {};
    out_ = {};
    configured_ = false;
    fault_ = false;
    const auto reset_banks = [](auto &banks) {
      for (auto &lane : banks)
        for (auto &bank : lane) {
          bank.configured = false;
          bank.minimum = 0;
          bank.width = 0x3c00;
        }
    };
    reset_banks(luts_);
#ifdef FTLPU_EXPERIMENTAL_VXM_GROUPS
    for (auto &copy : group_copies_) reset_banks(copy);
#endif
#if defined(FTLPU_EXPERIMENTAL_VXM_DUAL_LUT) || defined(FTLPU_EXPERIMENTAL_VXM_ALL_SPECIAL)
    reset_banks(column_copies_);
#endif
  }
  bool idle() const {
    if (!configured_) return true;
    if (chain_.enabled) return chain_.idle();
    for (unsigned s = 0; s < 16; ++s)
      if (pending_[s] || metadata_[s] || completed_[s] || token_[s])
        return false;
    for (const auto &o : output_)
      if (o)
        return false;
    return true;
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
#ifdef FTLPU_EXPERIMENTAL_VXM_GROUPS
    for (auto &copy : group_copies_) broadcast(copy, bank);
#endif
#if defined(FTLPU_EXPERIMENTAL_VXM_DUAL_LUT) || defined(FTLPU_EXPERIMENTAL_VXM_ALL_SPECIAL)
    for (unsigned i = bank; i < kVxmColumnExtraBanks; i += hw::config::kVxmLutFunctions)
      broadcast(column_copies_, i);
#endif
  }
#ifdef FTLPU_EXPERIMENTAL_VXM_GROUPS
  const LaneLuts &group_luts(unsigned group, unsigned lane) const {
    return group ? group_copies_.at(group - 1).at(lane) : lane_luts(lane);
  }
#endif
  const LaneLuts &lane_luts(unsigned lane) const { return luts_.at(lane); }
#ifdef FTLPU_EXPERIMENTAL_VXM_COLUMNS
  struct ColumnBanks {
    const VxmTile &tile;
    unsigned lane, column;
    const LutBank &operator[](unsigned function) const {
#if defined(FTLPU_EXPERIMENTAL_VXM_DUAL_LUT) || defined(FTLPU_EXPERIMENTAL_VXM_ALL_SPECIAL)
      const auto port = vxm_column_lut_port(column, function);
      if (port >= hw::config::kVxmLutFunctions)
        return tile.column_copies_.at(lane).at(port - hw::config::kVxmLutFunctions);
#endif
      return tile.lane_luts(lane).at(function);
    }
  };
  ColumnBanks column_luts(unsigned lane, unsigned column) const {
    return {*this, lane, column};
  }
#endif
  const Output &output() const { return out_; }
  std::uint32_t required_mask() const {
    if (!configured_) return 0;
    std::uint32_t mask = 0;
    auto heads = chain_.enabled ? chain_.pending & chain_.heads : 0xffffu;
    for (; heads; heads &= heads - 1) {
      const unsigned s = std::countr_zero(heads);
      if (!chain_.enabled && (!configured_ || !configuration_.active[s%8] || !pending_[s])) continue;
      const auto d=chain_.enabled ? chain_.local[s] :
          VxmLocal::decode(s,configuration_.global.chain,configuration_.words[s%8]);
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
    return tick_chain(in, &valid);
  }
  const Output &tick(const Input &in, bool timing = false) {
    if (timing) return tick_chain(in, nullptr);
    Output o;
    o.fault = fault_;
    const auto& before_token = token_;
    const auto& before_feedback = feedback_;
    auto next_token = token_, next_feedback = feedback_;
    auto next_accumulator = accumulator_;
    auto next_pending = pending_;
    auto next_metadata = metadata_;
    auto next_completed = completed_;
    std::array<std::optional<Token>, 16> forwarding{}, feedback_write{};
    std::array<std::array<bool, kLanes>, hw::config::kVxmLutFunctions> lut_port{};
    const unsigned length = 2u << configuration_.global.chain;
    int tail_stage = -1;
    for (unsigned s = 0; s < 16; ++s)
      if (configuration_.active[s % 8] && s % length == length - 1)
        tail_stage = int(s);
    const bool launch_ready = configured_ &&
                              std::none_of(pending_.begin(), pending_.end(),
                                           [](bool v) { return v; }) &&
                              tail_stage >= 0 && !in.configure;
    const bool config_ready = idle();
    // Consume the PRE-edge output beat atomically. FP32 uses the same
    // pair for the high half on the next edge, under independent ready.
    for (unsigned block = 0; block < 8; ++block)
      if (output_[block] && in.output_ready[2 * block] &&
          in.output_ready[2 * block + 1]) {
        if (configuration_.global.compute == Format::Fp32 &&
            !output_high_[block])
          output_high_[block] = true;
        else {
          output_[block].reset();
          output_high_[block] = false;
        }
      }
    for (unsigned s = 0; s < 16; ++s) {
      std::optional<VxmLocal> decoded;
      if (configured_ && configuration_.active[s % 8]) {
        try {
          decoded = VxmLocal::decode(s, configuration_.global.chain,
                                     configuration_.words[s % 8]);
        } catch (const std::invalid_argument &) {
          o.fault = true;
        }
      }
      const auto old_complete = completed_[s];
      if (old_complete) {
        const auto &c = *old_complete;
        next_metadata[s].reset();
        next_completed[s].reset();
        if (c.acc_write)
          next_accumulator[s] = c.token.value;
        const bool emit = !c.acc_write || c.phase.last;
        if (decoded && emit) {
          if (!decoded->tail) {
            forwarding[s + 1] = c.token;
          } else if (c.phase.output && (c.phase.last ||
                     (c.phase.output_each && !c.phase.accumulate))) {
            if (output_[vxmOutputBlock(s)])
              o.fault = true;
            output_[vxmOutputBlock(s)] = c.token.value;
            output_high_[vxmOutputBlock(s)] = false;
          } else
            feedback_write[s] = c.token;
        }
      }
      std::array<std::optional<VxmAlu::Request>, kLanes> requests;
      std::optional<Metadata> accepted;
      if (decoded && pending_[s] && (!metadata_[s] || old_complete)) {
        Token t;
        Vector rhs{};
        bool available = true;
        const auto &d = *decoded;
        const unsigned block = s / 2;
        const unsigned feedback_stage = s + length - 1;
        for (unsigned l = 0; l < kLanes; ++l) {
          const auto immediate = in.immediate[s % 8];
          auto get_immediate = [&]() {
            if (!immediate)
              available = false;
            return immediate.value_or(0);
          };
          if (d.head) {
            if (d.lhs == OperandSource::Feedback) {
              if (!before_feedback[feedback_stage])
                available = false;
              else {
                t.value[l] = before_feedback[feedback_stage]->value[l];
                t.original[l] = before_feedback[feedback_stage]->original[l];
                t.auxiliary[l] = before_feedback[feedback_stage]->auxiliary[l];
              }
            } else if (d.lhs == OperandSource::Stream) {
              if (!lhs_[block][l].ready())
                available = false;
              else
                t.value[l] =
                    convert(lhs_[block][l].value(), configuration_.global.lhs,
                            configuration_.global.compute, o.fault, available);
            } else
              t.value[l] = get_immediate();
            if (d.rhs == OperandSource::Stream) {
              if (!rhs_[block][l].ready())
                available = false;
              else
                rhs[l] =
                    convert(rhs_[block][l].value(), configuration_.global.rhs,
                            configuration_.global.compute, o.fault, available);
            } else
              rhs[l] = get_immediate();
            if (d.lhs != OperandSource::Feedback) {
              t.original[l] = t.value[l];
              t.auxiliary[l] = rhs[l];
            }
          } else {
            if (!before_token[s]) {
              available = false;
              continue;
            }
            t = *before_token[s];
            if (d.rhs == OperandSource::Original)
              rhs[l] = t.original[l];
            else if (d.rhs == OperandSource::Auxiliary)
              rhs[l] = t.auxiliary[l];
            else if (d.rhs == OperandSource::Immediate)
              rhs[l] = get_immediate();
            else if (acc_write(s, d, phase_[s]) && phase_[s].first)
              rhs[l] = d.operation == VxmOperation::Max
                           ? (configuration_.global.compute == Format::Fp32
                                  ? 0xff800000
                              : configuration_.global.compute == Format::Bf16
                                  ? 0xff80
                                  : 0xfc00)
                           : 0;
            else {
              if (!accumulator_[s])
                available = false;
              else
                rhs[l] = (*accumulator_[s])[l];
            }
          }
          if (!alu_[s * kLanes + l].ready())
            available = false;
        }
        if (available) {
          if (unsigned(d.operation) > 5) {
            const unsigned function =
                s % 4 == 1                              ? 0
                : d.operation == VxmOperation::Special0 ? 1
                : d.operation == VxmOperation::Special1 ? 2
                                                        : 3;
            for (unsigned l = 0; l < kLanes; ++l)
              if (luts_[l][function].configured &&
                  VxmArithmetic::requires_lut(
                      function, configuration_.global.compute, t.value[l])) {
                if (lut_port[function][l])
                  throw std::logic_error(
                      "two stages request the same function/lane LUT port; "
                      "compiler schedule is illegal");
                lut_port[function][l] = true;
              }
          }
          t.end = d.head ? (s == unsigned(tail_stage + 1 - length) &&
                            phase_[s].last)
                         : t.end;
          accepted = Metadata{t, phase_[s], acc_write(s, d, phase_[s])};
          o.issued_stages |= std::uint16_t(1u << s);
          if (d.operation != VxmOperation::Bypass)
            o.arithmetic_stages |= std::uint16_t(1u << s);
          for (unsigned l = 0; l < kLanes; ++l)
            requests[l] =
                VxmAlu::Request{d.operation, configuration_.global.compute,
                                t.value[l], rhs[l], 0};
          next_pending[s] = false;
          if (!d.head)
            next_token[s].reset();
          else {
            if (d.lhs == OperandSource::Feedback)
              next_feedback[feedback_stage].reset();
            for (auto &x : lhs_[block])
              x.reset();
            for (auto &x : rhs_[block])
              x.reset();
          }
        }
      }
      if (accepted)
        next_metadata[s] = accepted;
      std::optional<Metadata> completed;
      for (unsigned l = 0; l < kLanes; ++l) {
        const auto result = alu_[s * kLanes + l].tick(requests[l], luts_[l]);
        if (result) {
          o.fault = o.fault || result->fault;
          const auto meta = accepted ? accepted : metadata_[s];
          if (!meta) {
            o.fault = true;
            continue;
          }
          if (!completed)
            completed = meta;
          completed->token.value[l] = result->bits;
        }
      }
      if (completed) {
        next_completed[s] = completed;
        if (decoded && decoded->tail &&
            (!completed->acc_write || completed->phase.last))
          o.tail[s] = completed->token.value;
        if (int(s) == tail_stage && completed->token.end)
          o.done = true;
      }
      // Capture only when a pending chain head needs that source. The
      // ready bit becomes visible after this edge, so it cannot execute
      // against the same-edge byte capture.
      if (decoded && decoded->head && pending_[s] && !accepted) {
        const unsigned block = s / 2;
        if (decoded->lhs == OperandSource::Stream)
          capture(in, block * 4, configuration_.global.lhs_bits, lhs_[block],
                  o);
        if (decoded->rhs == OperandSource::Stream)
          capture(in, block * 4 + 2, configuration_.global.rhs_bits,
                  rhs_[block], o);
      }
    }
    for (unsigned s = 0; s < 16; ++s) {
      if (forwarding[s]) {
        if (next_token[s])
          o.fault = true;
        next_token[s] = forwarding[s];
      }
      if (feedback_write[s]) {
        if (next_feedback[s])
          o.fault = true;
        next_feedback[s] = feedback_write[s];
      }
    }
    token_ = std::move(next_token);
    feedback_ = std::move(next_feedback);
    accumulator_ = std::move(next_accumulator);
    pending_ = next_pending;
    metadata_ = std::move(next_metadata);
    completed_ = std::move(next_completed);
    if (in.configure) {
      if (!config_ready)
        o.fault = true;
      else {
        configuration_ = *in.configure;
        configuration_.global.encode();
        configured_ = true;
        const auto &g = configuration_.global;
        if (g.lhs_bits != (g.lhs == Format::Fp32 ? 1 : 0) ||
            g.rhs_bits != (g.rhs == Format::Fp32 ? 1 : 0))
          o.fault = true;
        for (auto &block : lhs_)
          for (auto &l : block)
            l.reset();
        for (auto &block : rhs_)
          for (auto &l : block)
            l.reset();
      }
    }
    if (in.execute) {
      if (!launch_ready)
        o.fault = true;
      else
        for (unsigned s = 0; s < 16; ++s) {
          pending_[s] = configuration_.active[s % 8];
          phase_[s] = in.phase;
        }
    }
    for (unsigned block = 0; block < 8; ++block)
      if (output_[block]) {
        o.valid[vxmFirstOutputStream(block)] = o.valid[vxmFirstOutputStream(block) + 1] = true;
        for (unsigned l = 0; l < kLanes; ++l) {
          const auto value =
              (*output_[block])[l] >> (output_high_[block] ? 16 : 0);
          o.bytes[vxmFirstOutputStream(block)][l] = std::uint8_t(value);
          o.bytes[vxmFirstOutputStream(block) + 1][l] = std::uint8_t(value >> 8);
        }
      }
    bool has_tail = false;
    const auto new_length = 2u << configuration_.global.chain;
    for (unsigned s = 0; s < 16; ++s)
      has_tail = has_tail || (configuration_.active[s % 8] &&
                              s % new_length == new_length - 1);
    fault_ = o.fault;
    o.configure_ready = idle();
    o.execute_ready = configured_ && !in.configure &&
                      std::none_of(pending_.begin(), pending_.end(),
                                   [](bool v) { return v; }) &&
                      has_tail;
    out_ = std::move(o);
    return out_;
  }

private:
  struct Token {
    Vector value{}, original{}, auxiliary{};
    bool end = false;
  };
  struct Metadata {
    Token token;
    Phase phase;
    bool acc_write = false;
  };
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
  // NVX1 timing follows the same controller handshakes as the numerical tile.
  // Each bit denotes a whole stage: all lanes must accept a pair together.
  // Completion, writeback and forwarding are separate edges. A stage may
  // accept another request on its writeback edge, reading pre-edge state.
  struct ChainEvents {
    static constexpr unsigned depth = std::max({
        vxm_operation_cycles(VxmOperation::Add),
        vxm_operation_cycles(VxmOperation::Multiply),
        vxm_operation_cycles(VxmOperation::Special0)});
    std::array<unsigned, depth> returns{};
    unsigned slot{}, active{}, heads{}, tails{}, arithmetic{}, last_tail{};
    unsigned pending{}, inflight{}, completed{}, end{}, tokens{}, token_end{};
    unsigned feedback{}, accumulators{}, outputs{}, high{}, acc_write{};
    std::array<VxmLocal, 16> local{};
    std::array<Phase, 16> phases{};
    Phase launch{};
    bool enabled{};
    bool idle() const {
      return !(pending | inflight | completed | tokens | outputs);
    }
    void bind(const Configuration &cfg) {
      active = heads = tails = arithmetic = last_tail = 0;
      for (unsigned s = 0; s < 16; ++s) {
        if (!cfg.active[s % 8]) continue;
        const auto bit = 1u << s;
        const auto d = VxmLocal::decode(s, cfg.global.chain, cfg.words[s % 8]);
        local[s] = d;
        active |= bit;
        if (d.head) heads |= bit;
        if (d.tail) { tails |= bit; last_tail = bit; }
        if (d.operation != VxmOperation::Bypass) arithmetic |= bit;
      }
    }
  } chain_;

  const Output &tick_chain(const Input &in, const std::uint32_t *segments) {
    auto &q = chain_;
    q.enabled = true;
    auto &o = out_;
    o.consume = {};
    o.valid = {};
    o.issued_stages = o.arithmetic_stages = 0;
    o.done = false;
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
      } else feedback |= bit;
    }
    unsigned lut_ports = 0;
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
        lhs_[b][0].reset();
        rhs_[b][0].reset();
      } else {
        if (d.rhs == OperandSource::Accumulator && !(acc && q.launch.first))
          ready &= bool(q.accumulators & bit);
        if (!ready) continue;
        q.tokens &= ~bit;
      }
      if (d.operation >= VxmOperation::Special0) {
        const unsigned fn = s % 4 == 1 ? 0 : d.operation == VxmOperation::Special0 ? 1
                            : d.operation == VxmOperation::Special1 ? 2 : 3;
        // configure_lut broadcasts the same configured flag to every lane.
        if (luts_[0][fn].configured) {
          if (lut_ports & (1u << fn))
            throw std::logic_error("Fast cannot resolve data-dependent LUT port sharing");
          lut_ports |= 1u << fn;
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
      if (!(q.acc_write & (1u << s)) || q.phases[s].last) o.tail[s].emplace();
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
    }
    o.configure_ready = q.idle();
    o.execute_ready = configured_ && !in.configure && !q.pending && q.tails;
    return o;
  }
  Configuration configuration_{};
  bool configured_ = false, fault_ = false;
  std::array<LaneLuts, kLanes> luts_{};
#ifdef FTLPU_EXPERIMENTAL_VXM_GROUPS
  // Group 0 reuses the original banks. Each other SFU has one private copy.
  std::vector<std::array<LaneLuts, kLanes>> group_copies_{7};
#endif
#if defined(FTLPU_EXPERIMENTAL_VXM_DUAL_LUT) || defined(FTLPU_EXPERIMENTAL_VXM_ALL_SPECIAL)
  std::vector<std::array<LutBank, kVxmColumnExtraBanks>> column_copies_{kLanes};
#endif
  std::vector<VxmAlu> alu_;
  std::array<std::array<VxmInput, kLanes>, 8> lhs_, rhs_;
  std::array<bool, 16> pending_{};
  std::array<Phase, 16> phase_{};
  std::array<std::optional<Token>, 16> token_, feedback_;
  std::array<std::optional<Metadata>, 16> metadata_, completed_;
  std::array<std::optional<Vector>, 16> accumulator_;
  std::array<std::optional<Vector>, 8> output_{};
  std::array<bool, 8> output_high_{};
  Output out_;
};
} // namespace ftlpu::rtl
