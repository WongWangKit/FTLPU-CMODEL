#pragma once
#include "ftlpu/mxm/native_instruction.hpp"
#include "ftlpu/mxm/native_dequant.hpp"
#include "ftlpu/core/pipeline.hpp"
#include "ftlpu/core/narrow_dot.hpp"
#include <algorithm>
#include <array>
#include <deque>
#include <optional>
#include <vector>

namespace ftlpu::rtl {
struct Value {
  std::uint32_t bits = 0;
  std::uint16_t tag = 0;
  bool alignment_lost = false;
};
struct Activation {
  std::vector<std::uint16_t> values;
  bool buffer = false;
  std::uint16_t tag = 0;
};
struct Weight {
  std::vector<std::uint16_t> values;
  bool buffer = false;
};
class Supercell {
public:
  struct Input {
    std::optional<Activation> activation;
    std::optional<Weight> weight;
    std::vector<std::optional<Value>> below;
  };
  struct Output {
    std::optional<Activation> activation;
    std::optional<Weight> weight;
    std::vector<std::optional<Value>> dot, partial;
    std::array<bool, Config::weight_buffers> ready{};
    bool weight_accepted = false, fault = false;
  };
  explicit Supercell(Config c = {}, bool bottom = true, bool last = false)
      : c_(c), bottom_(bottom), last_(last) {
    c_.validate();
    for (auto &b : weights_) b.resize(c.outputs * c.terms);
    batch_ = fp::batch_dot(c.terms, c.outputs);
    if (batch_)
      for (auto &b : transposed_) b.resize(c.outputs * c.terms);
    out_.dot.resize(c.outputs);
    out_.partial.resize(c.outputs);
    for (auto &p : dots_) p.resize(c.outputs);
    for (auto &p : adds_) p.resize(c.outputs);
  }
  const Output &output() const { return out_; }
  bool idle() const { return !out_.activation && !out_.weight && !dot_live_ && !add_live_; }
  void reset() {
    count_ = head_ = {};
    dot_live_ = add_live_ = dot_cursor_ = add_cursor_ = 0;
    for (auto &p : dots_) std::fill(p.begin(), p.end(), std::nullopt);
    for (auto &p : adds_) std::fill(p.begin(), p.end(), std::nullopt);
    out_ = Output{};
    out_.dot.resize(c_.outputs);
    out_.partial.resize(c_.outputs);
  }
  const Output &tick(const Input &in) {
    return tick_ports(in.activation, in.weight, in.below);
  }

  // Each stage has one parallel register for all outputs. The last stage
  // lives in out_; exchanging whole registers retains per-lane validity.
  const Output &tick_ports(const std::optional<Activation>& activation,
                           const std::optional<Weight>& weight,
                           std::span<const std::optional<Value>> below) {
    if (activation && activation->values.size() != c_.terms)
      throw std::invalid_argument("activation shape");
    if (weight && weight->values.size() != c_.terms)
      throw std::invalid_argument("weight shape");
    out_.weight_accepted = false;
    const bool ab = activation && activation->buffer;
    std::size_t pos = head_[ab];
    std::array<fp::Dot, 16> parallel;
    const bool batched = batch_ && activation && count_[ab] == c_.outputs &&
        batch_(activation->values.data(), transposed_[ab].data(), parallel.data());
    bool dot_valid = false, add_valid = false;
    for (std::size_t n = 0; n < c_.outputs; ++n) {
      auto& d = out_.dot[n];
      auto& merged = out_.partial[n];
      const Value* b = n < below.size() && below[n] ? &*below[n] : nullptr;
      const bool mismatch = !bottom_ &&
          (bool(d) != bool(b) || (d && b && d->tag != b->tag));
      out_.fault |= mismatch;
      if (d && !mismatch) {
        merged = Value{fp::add(d->bits, bottom_ ? 0 : b->bits), d->tag, false};
        add_valid = true;
      } else {
        merged.reset();
      }
      if (activation && n < count_[ab]) {
        const auto v = batched ? parallel[pos] : fp::dot(activation->values,
            {weights_[ab].data() + pos * c_.terms, c_.terms});
        d = Value{v.bits, activation->tag, v.alignment_lost};
        dot_valid = true;
        if (++pos == c_.outputs) pos = 0;
      } else {
        if (activation) out_.fault = true;
        d.reset();
      }
    }
    advance(out_.dot, dots_, dot_cursor_, dot_live_, dot_valid);
    advance(out_.partial, adds_, add_cursor_, add_live_, add_valid);
    out_.activation = activation;
    if (weight && (!activation || ab != weight->buffer)) {
      const auto b = weight->buffer;
      out_.weight_accepted = true;
      // Old tail is forwarded before this same row becomes the new head.
      auto& head = head_[b];
      head = (head ? head : c_.outputs) - 1;
      auto* row = weights_[b].data() + head * c_.terms;
      if (!last_ && count_[b] == c_.outputs) {
        if (!out_.weight) out_.weight.emplace();
        out_.weight->buffer = b;
        out_.weight->values.assign(row, row + c_.terms);
      } else {
        out_.weight.reset();
      }
      std::copy_n(weight->values.data(), c_.terms, row);
      if (batch_)
        for (std::size_t j = 0; j < c_.terms; ++j)
          transposed_[b][j*c_.outputs + head] = row[j];
      if (count_[b] < c_.outputs) ++count_[b];
      out_.ready[b] = count_[b] == c_.outputs;
    } else {
      out_.weight.reset();
      if (weight) out_.fault = true;
    }
    return out_;
  }

private:
  using Lanes = std::vector<std::optional<Value>>;
  template<std::size_t N>
  static void advance(Lanes& out, std::array<Lanes,N>& pipe,
                      std::size_t& cursor, std::size_t& live, bool valid) {
    if constexpr (N) {
      out.swap(pipe[cursor]);
      if (++cursor == N) cursor = 0;
    }
    if (valid) live = N + 1;
    else if (live) --live;
  }
  Config c_;
  bool bottom_, last_;
  std::array<std::vector<std::uint16_t>, Config::weight_buffers> weights_;
  std::array<std::vector<std::uint16_t>, Config::weight_buffers> transposed_;
  fp::BatchDot batch_ = nullptr;
  std::array<std::size_t, Config::weight_buffers> count_{}, head_{};
  std::array<Lanes, Config::dot_stages - 1> dots_;
  std::array<Lanes, Config::partial_add_stages - 1> adds_;
  std::size_t dot_cursor_ = 0, add_cursor_ = 0, dot_live_ = 0, add_live_ = 0;
  Output out_;
};

// D1 samples the selected bytes and snapshots the operands. CModel computes
// the exact payload at D1 and delays it through D4; the receiving Supercell
// uses that output on the next edge (D5).
class WeightDequantizer {
public:
  using Bytes = std::vector<std::optional<std::uint8_t>>;
  using Streams = std::array<Bytes, Config::streams>;
  using Consume = std::array<std::uint32_t, Config::streams>;

  struct Input {
    std::optional<ParamLoadInstruction> load;
    std::optional<DequantInstruction> dequant;
    bool weight_buffer = false;
  };
  struct Output {
    bool accepted = false, parameter_accepted = false, fault = false;
    std::optional<Weight> weight;
    Consume consume{};
  };
  explicit WeightDequantizer(Config c = {})
      : c_(c), pipe_(Config::dequant_stages - 1) {
    c_.validate();
    for (auto& w : data_) w.values.resize(c_.terms);
  }
  void reset() {
    parameters_ = {};
    flush();
  }
  void flush() {
    recycle_output();
    cursor_ = 0;
    pipe_.reset();
    direct_pipe_.reset();
    out_ = {};
  } // run=0 retains parameter buffers
  const Output &output() const { return out_; }
  bool parameter_ready(bool buffer) const { return bool(parameters_[buffer]); }
  bool idle() const { return !pipe_.busy() && !direct_pipe_.busy(); }
  void bind_streams(std::size_t q, const std::array<std::size_t, 5> &parameters) {
    if (!idle()) throw std::logic_error("rebind busy weight ingress");
    auto next = c_;
    next.weight_q_stream = q; next.weight_parameter_streams = parameters;
    next.validate(); c_ = next;
  }

  const Output &tick(const Input &in, const Streams &streams = {}, bool timing = false,
                     const Consume* valid_lanes = nullptr) {
    if (valid_lanes && !timing) throw std::logic_error("MXM lane masks require timing mode");
    const auto ready = [&](std::size_t s, std::size_t count) {
      const auto mask = lane_mask(count);
      return valid_lanes ? ((*valid_lanes)[s] & mask) == mask : available(streams[s], count);
    };
    Output o;
    o.fault = out_.fault;
    const bool direct = in.dequant && in.dequant->format == WeightFormat::Bf16Direct;
    bool collision = in.dequant && in.load && !direct &&
                     in.load->parameter_buffer == in.dequant->parameter_buffer;
    if (direct && in.load) {
      const auto count = parameter_bytes(*in.load);
      for (unsigned i = 0; i < count; ++i) {
        const auto sr = c_.weight_parameter_streams[i];
        collision |= sr == Config::raw_weight_lo || sr == Config::raw_weight_hi;
      }
    }
    std::optional<std::size_t> w, raw;
    auto& x = data_[cursor_];
    if (direct) {
      const auto &lo = streams[Config::raw_weight_lo];
      const auto &hi = streams[Config::raw_weight_hi];
      o.accepted = !in.dequant->parameter_buffer && !collision &&
                   ready(Config::raw_weight_lo, c_.terms) && ready(Config::raw_weight_hi, c_.terms);
      if (o.accepted) {
        o.consume[Config::raw_weight_lo] = o.consume[Config::raw_weight_hi] = lane_mask(c_.terms);
        raw = cursor_;
        x.buffer = in.weight_buffer;
        for (unsigned l = 0; !timing && l < c_.terms; ++l)
          x.values[l] = std::uint16_t((*hi[l] << 8) | *lo[l]);
      }
    } else if (in.dequant) {
      const auto format = in.dequant->format;
      auto &p = parameters_[in.dequant->parameter_buffer];
      const bool packed = format == WeightFormat::Fp4E2M1;
      const auto required = packed ? (c_.terms + 1) / 2 : c_.terms;
      const auto &q = streams[c_.weight_q_stream];
      o.accepted = !collision && p && format_matches(format, *p) &&
                   ready(c_.weight_q_stream, required);
      if (o.accepted) {
        o.consume[c_.weight_q_stream] = lane_mask(required);
        w = cursor_;
        x.buffer = in.weight_buffer;
        if (!timing) {
          if (!p->has_values) throw std::logic_error("MXM timing parameters have no values");
          if (format == WeightFormat::Int8 && p->uniform) {
            for (std::size_t lane = 0; lane < c_.terms; ++lane)
              x.values[lane] = p->decode_int8(*q[lane]);
          } else {
            for (std::size_t lane = 0; lane < c_.terms; ++lane) {
              const auto bits = packed ? (*q[lane / 2] >> ((lane % 2) * 4)) & 15
                                       : *q[lane];
              const auto &entry = p->lanes[lane];
              x.values[lane] = fp::dequant(format, bits, entry.zero, p->scale_mode,
                                           entry.scale, entry.block_scale);
            }
        }
        }
      }
    }
    if (in.load && !collision)
      o.parameter_accepted = load(*in.load, streams, o.consume, valid_lanes);
    o.fault |= (in.dequant && !o.accepted) || (in.load && !o.parameter_accepted);
    // The previous edge's output has now been sampled. Delay only slot
    // indices. Quantized and direct beats still compete at the same edge.
    recycle_output();
    const auto a = pipe_.tick(w);
    const auto b = direct_pipe_.tick(raw);
    if (a && b) {
      o.fault = true;
    } else if (a || b) {
      output_slot_ = a ? *a : *b;
      o.weight = std::move(data_[output_slot_]);
    }
    if (++cursor_ == data_.size()) cursor_ = 0;
    out_ = std::move(o);
    return out_;
  }

private:
  struct LaneParameters {
    std::uint32_t scale = 0;
    std::uint8_t block_scale = 0, zero = 0;
    bool operator==(const LaneParameters&) const = default;
  };
  struct Parameters {
    WeightScaleMode scale_mode;
    bool has_zero;
    std::array<LaneParameters,32> lanes{};
    bool uniform = true, has_values = true;
    // Pure memoization within one load of this parameter buffer. A failed
    // load leaves the previous snapshot intact. Mixed lanes and other formats
    // always evaluate the original per-lane operation.
    std::array<std::uint64_t,4> valid{};
    std::array<std::uint16_t,256> decoded{};
    std::uint16_t decode_int8(std::uint8_t raw) {
      auto& mask = valid[raw >> 6];
      const auto bit = std::uint64_t{1} << (raw & 63);
      if (!(mask & bit)) {
        const auto& p = lanes[0];
        decoded[raw] = fp::dequant(WeightFormat::Int8, raw, p.zero, scale_mode,
                                   p.scale, p.block_scale);
        mask |= bit;
      }
      return decoded[raw];
    }
  };
  static bool available(const Bytes &bytes, std::size_t count) {
    return bytes.size() >= count &&
           std::all_of(bytes.begin(), bytes.begin() + count,
                       [](const auto &byte) { return byte.has_value(); });
  }
  static std::uint32_t lane_mask(std::size_t count) {
    return std::uint32_t((std::uint64_t{1} << count) - 1);
  }
  static bool format_matches(WeightFormat format, const Parameters &p) {
    switch (format) {
    case WeightFormat::Int8:
      return p.scale_mode != WeightScaleMode::NvFp4;
    case WeightFormat::Fp4E2M1:
      return !p.has_zero;
    case WeightFormat::Fp8E4M3Fn:
      return !p.has_zero && p.scale_mode != WeightScaleMode::NvFp4;
    default:
      return false;
    }
  }
  static unsigned parameter_bytes(ParamLoadInstruction cmd) {
    const unsigned scale = cmd.scale_mode == WeightScaleMode::Bf16 ? 2 :
                           cmd.scale_mode == WeightScaleMode::Ue8m0 ? 1 : 4;
    return scale + (cmd.zero_mode == WeightZeroMode::Int8 ||
                    cmd.scale_mode == WeightScaleMode::NvFp4);
  }
  bool load(ParamLoadInstruction command, const Streams &streams,
            Consume &consume, const Consume* valid_lanes) {
    const bool explicit_zero = command.zero_mode == WeightZeroMode::Int8;
    const bool block = command.scale_mode == WeightScaleMode::NvFp4;
    if (command.zero_mode != WeightZeroMode::Implicit &&
        (!explicit_zero || !c_.weight_zero_point_enable || block))
      return false;
    unsigned scale_bytes;
    switch (command.scale_mode) {
    case WeightScaleMode::Bf16: scale_bytes = 2; break;
    case WeightScaleMode::Ue8m0: scale_bytes = 1; break;
    case WeightScaleMode::Fp32:
    case WeightScaleMode::NvFp4: scale_bytes = 4; break;
    default: return false;
    }
    const auto count = parameter_bytes(command);
    const auto &bindings = c_.weight_parameter_streams;
    for (unsigned byte = 0; byte < count; ++byte)
      if (valid_lanes ? (((*valid_lanes)[bindings[byte]] & lane_mask(c_.terms)) != lane_mask(c_.terms))
                      : !available(streams[bindings[byte]], c_.terms))
        return false;
    auto& p = parameters_[command.parameter_buffer].emplace(Parameters{});
    p.scale_mode = command.scale_mode;
    p.has_zero = explicit_zero;
    p.has_values = !valid_lanes;
    for (std::size_t lane = 0; !valid_lanes && lane < c_.terms; ++lane) {
      auto &entry = p.lanes[lane];
      for (unsigned byte = 0; byte < scale_bytes; ++byte)
        entry.scale |= std::uint32_t(*streams[bindings[byte]][lane]) << (8 * byte);
      if (command.scale_mode == WeightScaleMode::Bf16)
        entry.scale <<= 16;
      if (explicit_zero)
        entry.zero = *streams[bindings[scale_bytes]][lane];
      if (block)
        entry.block_scale = *streams[bindings[scale_bytes]][lane];
      p.uniform &= entry == p.lanes[0];
    }
    for (unsigned byte = 0; byte < count; ++byte)
      consume[bindings[byte]] = lane_mask(c_.terms);
    return true;
  }

  Config c_;
  std::array<std::optional<Parameters>, Config::parameter_buffers> parameters_{};
  // The extra slot separates this cycle's input from the last observable
  // output even when the shorter of the two pipelines has depth one.
  static constexpr auto slots = std::max(Config::dequant_stages, Config::bf16_direct_stages);
  std::array<Weight,slots> data_{};
  std::size_t cursor_{}, output_slot_{};
  void recycle_output() {
    if (out_.weight) data_[output_slot_] = std::move(*out_.weight);
  }
  Pipeline<std::size_t> pipe_;
  Pipeline<std::size_t> direct_pipe_{Config::bf16_direct_stages - 1};
  Output out_;
};

// An explicit command is launched per edge. Queued commands and launches are
// separate in the core wrapper; the backend never delays a command to await A.
class Accumulator {
public:
  struct Request {
    BackendInstruction instruction;
    std::optional<std::uint16_t> tag;
  };
  struct BankEvent {
    bool valid = false, write = false;
    std::size_t row = 0;
  };
  struct Output {
    std::optional<std::vector<std::uint32_t>> values;
    bool bf16 = false, fault = false;
    std::uint16_t address = 0, tag = 0;
    std::array<BankEvent, Config::accumulator_banks> bank{};
  };
  explicit Accumulator(Config c = {})
      : c_(c),
        memory_(c.accumulator_depth, std::vector<std::uint32_t>(c.outputs)),
        initialized_(c.accumulator_depth, false) {
    c_.validate();
  }
  void flush() {
    for (auto& p : pending_) p.active = false;
    used_ = cursor_ = 0;
    fault_ = false;
  }
  void reset() {
    flush();
    std::fill(initialized_.begin(), initialized_.end(), false);
  }
  void initialize(std::size_t a, const std::vector<std::uint32_t> &v) {
    check(v);
    memory_.at(a) = v;
    initialized_.at(a) = true;
  }
  const auto &memory(std::size_t a) const { return memory_.at(a); }
  bool idle() const { return used_ == 0; }
  Output tick(std::optional<Request> launch = {},
              const std::optional<std::vector<Value>>& partial = {}, bool timing = false) {
    Output o;
    tick_into(o, launch, partial, timing);
    return o;
  }

private:
  friend class MxmCore;
  // The core samples the previous result before this call. Reuse its
  // vector only as storage; all visible metadata belongs to this edge.
  void tick_into(Output& o, const std::optional<Request>& launch,
                 const std::optional<std::vector<Value>>& partial, bool timing = false) {
    bool emitted = false;
    o.bank = {};
    o.bf16 = false;
    o.address = o.tag = 0;
    o.fault = fault_;
    // One request per edge, with fixed retirement latency. A bubble never
    // changes the age of another request. Preserve each slot's batch storage.
    constexpr std::size_t latency = Config::backend_latency;
    if (launch) {
      launch->instruction.encode(c_);
      auto& slot = pending_[cursor_];
      slot.request = *launch;
      slot.active = true;
      slot.valid = slot.ok = slot.reserved = false;
      ++used_;
    }
    auto at_age = [&](std::size_t age) -> Pending* {
      if (age > latency) return nullptr;
      auto& slot = pending_[(cursor_ + pending_.size() - age) % pending_.size()];
      return slot.active ? &slot : nullptr;
    };
    auto* first = at_age(1);
    auto* capture = at_age(3);
    auto* retire = at_age(latency);
    auto* writeback = retire && retire->valid && writes(retire->request.instruction.operation)
        ? retire : nullptr;
    const bool collision = first &&
                           accumulates(first->request.instruction.operation) &&
                           writeback &&
                           first->request.instruction.address % Config::accumulator_banks ==
                               writeback->request.instruction.address % Config::accumulator_banks;
    bool hazard = false;
    if (first && (accumulates(first->request.instruction.operation) ||
                  writes(first->request.instruction.operation)))
      for (const auto &p : pending_)
        if (p.active && &p != first && p.reserved &&
            p.request.instruction.address == first->request.instruction.address)
          hazard = true;
    o.fault =
        o.fault || collision || hazard || (bool(capture) != bool(partial));
    auto advance = [&](Pending& p, std::size_t age) {
      const auto cmd = p.request.instruction;
      const bool acc = accumulates(cmd.operation);
      if (age == 1) {
        p.ok = !collision && !hazard;
        if (acc && p.ok) {
          access(o, cmd.address, false);
          if (!initialized_[cmd.address]) {
            o.fault = true;
            p.ok = false;
          } else
            p.b = memory_[cmd.address];
        }
        p.reserved = p.ok && writes(cmd.operation);
      }
      // A is available after L2 and is sampled at L3. The C++ tick
      // represents that sampling edge, exactly like the SV adder A1.
      if (age == 3) {
        if (!partial || partial->size() != c_.outputs) {
          o.fault = true;
          return;
        }
        if (!p.ok)
          return;
        p.result.resize(c_.outputs);
        p.valid = true;
        if (!p.request.tag)
          p.request.tag = partial->front().tag;
        for (std::size_t n = 0; n < c_.outputs; ++n) {
          if ((*partial)[n].tag != *p.request.tag) {
            o.fault = true;
            p.valid = false;
          }
          p.result[n] = (*partial)[n].bits;
        }
        if (acc && !timing) {
#ifdef FTLPU_X86_DOT
          if (c_.outputs == 16 && fp::narrow_available()) {
            fp::add_packet(p.result.data(), p.b.data(), p.result.data());
          } else
#endif
          {
            for (std::size_t n = 0; n < c_.outputs; ++n)
              p.result[n] = fp::add(p.result[n], p.b[n]);
          }
        }
      }
      if (age == Config::backend_latency && p.valid) {
        if (cmd.operation == BackendOperation::Store ||
            cmd.operation == BackendOperation::AccStore) {
          if (!collision && access(o, cmd.address, true)) {
            memory_[cmd.address].swap(p.result);
            initialized_[cmd.address] = true;
          }
        } else {
          if (emitted) o.fault = true;
          emitted = true;
          if (!o.values) o.values.emplace();
          // Every lane of this slot is rewritten at its next capture.
          o.values->swap(p.result);
          o.bf16 = cmd.bf16;
          o.address = cmd.address;
          o.tag = p.request.tag.value_or(0);
          if (cmd.bf16 && !timing)
            for (auto &x : *o.values)
              x = fp::mxm_bf16(x);
        }
      }
    };
    // Retire in the same (oldest first) order as the launch queue. Only
    // three ages have an action, and a coincident stage is evaluated once.
    if (retire) advance(*retire, latency);
    if (capture && capture != retire) advance(*capture, 3);
    if (first && first != retire) advance(*first, 1);
    if (retire) {
      retire->active = false;
      --used_;
    }
    if (++cursor_ == pending_.size()) cursor_ = 0;
    if (!emitted) o.values.reset();
    fault_ = o.fault;
  }

  struct Pending {
    bool active = false;
    Request request{};
    std::vector<std::uint32_t> b, result;
    bool valid = false, ok = false, reserved = false;
  };
  static bool accumulates(BackendOperation op) {
    return op == BackendOperation::AccStore || op == BackendOperation::AccOut;
  }
  static bool writes(BackendOperation op) {
    return op == BackendOperation::Store || op == BackendOperation::AccStore;
  }
  void check(const std::vector<std::uint32_t> &v) const {
    if (v.size() != c_.outputs)
      throw std::invalid_argument("accumulator batch shape");
  }
  bool access(Output &o, std::size_t address, bool write) {
    auto &b = o.bank[address % Config::accumulator_banks];
    if (b.valid) {
      o.fault = true;
      return false;
    }
    b = {true, write, address / Config::accumulator_banks};
    return true;
  }
  Config c_;
  std::vector<std::vector<std::uint32_t>> memory_;
  std::vector<bool> initialized_;
  std::array<Pending, Config::backend_latency + 1> pending_{};
  std::size_t cursor_ = 0, used_ = 0;
  bool fault_ = false;
};
} // namespace ftlpu::rtl
