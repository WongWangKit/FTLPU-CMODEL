#pragma once
#include <cstring>
#include "ftlpu/core/avx2_packet.hpp"
#include "ftlpu/mxm/native_datapath.hpp"

namespace ftlpu::rtl {
#ifdef FTLPU_HOST_AVX2
// Private representation of a 16-output Supercell. The vertical register's
// tag is necessarily uniform: every valid lane in a dot comes from one
// activation, and a partial with a different tag must fault, never propagate.
// Keep separate valid masks for partial loads and error/drain edges.
class PacketPipe {
public:
  struct ActivationPort {
    std::array<std::uint16_t,16> words{};
    fp::NarrowOperand packed{};
    bool valid{}, buffer{};
    std::uint16_t tag{};
    void assign(const std::optional<Activation>& a) {
      valid = bool(a);
      if (!valid) return;
      if (a->values.size()!=16) throw std::invalid_argument("activation shape");
      std::copy_n(a->values.data(),16,words.data());
      buffer = a->buffer;
      tag = a->tag;
#ifdef FTLPU_X86_DOT
      if (fp::narrow_available()) fp::prepare_packet_operand(packed,words.data());
      else
#endif
        fp::prepare_operand(packed,words.data());
    }
  };
  // The horizontal registers form a fixed-depth delay. Advancing a row
  // moves its head once, including bubbles. Weights still cascade through
  // the selected bank, independently of this activation link.
  class ActivationLine {
  public:
    explicit ActivationLine(std::size_t columns) : line_(columns) {
      if (!columns) throw std::invalid_argument("empty MXM activation row");
    }
    void reset() {
      head_ = 0;
      for (auto& x : line_) x.valid = false;
    }
    void advance(const std::optional<Activation>& a) {
      head_ = head_ ? head_ - 1 : line_.size() - 1;
      line_[head_].assign(a);
    }
    const ActivationPort& at(std::size_t column) const {
      const auto i = head_ + column;
      return line_[i < line_.size() ? i : i - line_.size()];
    }
  private:
    std::vector<ActivationPort> line_;
    std::size_t head_{};
  };
  struct WeightPort {
    std::array<std::uint16_t,16> words{};
    bool valid{}, buffer{};
    void assign(const std::optional<Weight>& w) {
      valid = bool(w);
      if (!valid) return;
      if (w->values.size()!=16) throw std::invalid_argument("weight shape");
      std::copy_n(w->values.data(),16,words.data());
      buffer = w->buffer;
    }
  };
  struct Status {
    std::uint16_t mask{}, tag{}, lost{};
  };
  struct Register : Status {
    const std::uint32_t* bits{};
  };
  struct alignas(64) Bank {
    // Keep the hot coefficient tile on cache-line boundaries. No decoded
    // operand is visible across a load into the selected weight bank.
    std::array<std::uint16_t,256> data{};
    // Keep the occupancy and decoder state on the same cache line.
    fp::NarrowWeights decoded{};
    unsigned head{}, count{};
    void clear() { count = head = 0; decoded.prepared = false; }
    template<bool Avx2>
    FTLPU_HOST_INLINE void compute(const ActivationPort& a, Status& d, std::uint32_t* bits) {
      d.mask = std::uint16_t((1u << count) - 1);
      d.tag = a.tag;
      d.lost = 0;
      if (count==16) {
        if constexpr (Avx2) {
          if (!decoded.prepared) fp::prepare_weights(decoded,data.data(),head,true);
          if (fp::narrow_dot_avx2(a.packed,decoded,bits)) return;
        }
#ifdef FTLPU_X86_DOT
        else {
          if (!decoded.prepared) fp::prepare_packet_weights(decoded,data.data(),head);
          if (fp::narrow_dot(a.packed,decoded,bits)) return;
        }
#endif
      }
      compute_aligned(a,d,bits);
    }
    // Wide exponent ranges require the RTL alignment window and the loss
    // flag for each output. Reuse the general vector kernel in that case.
    // Reconstruct the logical order from this edge's weight rotation, not
    // the coefficient cache (it may only contain the compact representation).
    FTLPU_HOST_NOINLINE void compute_aligned(const ActivationPort& a, Status& d, std::uint32_t* bits) const {
      if (count == 16) {
        if (auto batch = fp::batch_dot(16,16)) {
          alignas(64) std::uint16_t columns[256];
          fp::Dot result[16];
          for (unsigned i=0; i<16; ++i) {
            const auto* row = data.data()+16*((head+i)&15);
            for (unsigned j=0; j<16; ++j) columns[j*16+i] = row[j];
          }
          if (batch(a.words.data(), columns, result)) {
            for (unsigned i=0; i<16; ++i) {
              bits[i] = result[i].bits;
              if (result[i].alignment_lost) d.lost |= std::uint16_t(1u<<i);
            }
            return;
          }
        }
      }
      // Exceptional values and faulted partial banks use the same scalar
      // NaN/Inf precedence and validity rules as the generic supercell.
      for (unsigned i=0; i<count; ++i) {
        const auto* row = data.data() + 16*((head+i)&15);
        const auto v = fp::dot(a.words,{row,16});
        bits[i] = v.bits;
        if (v.alignment_lost) d.lost |= std::uint16_t(1u<<i);
      }
    }
  };
  using Banks = std::array<Bank,Config::weight_buffers>;
  // All cells clock on the same array edge. A skipped local update has
  // no live dot or partial, so its invalid slots can rotate with the rest.
  struct Phase {
    unsigned dot{}, add{};
    void advance() {
      if (++dot == Config::dot_stages) dot = 0;
      if (++add == Config::partial_add_stages) add = 0;
    }
    unsigned sum() const { return Config::dot_stages + add; }
  };
  struct alignas(64) Payload { std::uint32_t bits[16]{}; };
  static constexpr auto planes = Config::dot_stages + Config::partial_add_stages;
  Register partial(Phase phase, const Payload& slot) const {
    return {adds_[phase.add], slot.bits};
  }
  Register dot(Phase phase, const Payload& slot) const {
    return {dots_[phase.dot], slot.bits};
  }
  bool idle() const { return !activation_valid && !weight.valid && !live_; }
  void reset(Banks& banks) {
    activation_valid = weight.valid = fault = false;
    live_ = 0;
    for (auto& w:banks) w.clear();
    for (auto& d:dots_) d.mask = 0;
    for (auto& p:adds_) p.mask = 0;
  }
  // The 32-byte weight port starts at the cache-line aligned pipe base.
  WeightPort weight;
  bool activation_valid{};
  bool fault{};

  template<bool Avx2 = false>
  FTLPU_HOST_INLINE
  void tick(Phase phase, Payload& product, Payload& sum, Banks& banks,
            const ActivationPort& a, const WeightPort& w,
            Register below, bool last, bool host_gradual = fp::gradual_underflow()) {
    // The ring phase of an all-invalid pipeline is unobservable. Still
    // sample the vertical port, since an unmatched partial is a fault.
    if (!a.valid && !w.valid && idle() && !below.mask) return;
    // Read the old last stage before it becomes this cycle's insertion
    // slot. The next index is the post-edge output (also for depth one).
    auto& d = dots_[phase.dot];
    auto& p = adds_[phase.add];
    p.tag = d.tag;
    p.mask = d.mask;
    if (below.bits) {
      const bool wrong = d.mask && below.mask && d.tag!=below.tag;
      fault |= d.mask!=below.mask || wrong;
      p.mask = wrong ? 0 : std::uint16_t(d.mask & below.mask);
    }
    if (p.mask) {
      if constexpr (Avx2) fp::add_packet_avx2(product.bits,below.bits,sum.bits);
#ifdef FTLPU_X86_DOT
      else fp::add_packet(product.bits,below.bits,sum.bits,host_gradual);
#else
      static_assert(Avx2, "Host compiler only supports AVX2 packets");
#endif
    }
    if (live_) --live_;
    if (p.mask) live_ = std::max(live_,unsigned(adds_.size()));

    activation_valid = a.valid;
    if (a.valid) {
      auto& bank = banks[a.buffer];
      fault |= bank.count!=16;
      bank.compute<Avx2>(a,d,product.bits);
      if (d.mask) live_ = std::max(live_,unsigned(dots_.size()));
    } else {
      d.mask = 0;
    }

    weight.valid = false;
    if (!w.valid) return;
    if (a.valid && w.buffer==a.buffer) {
      fault = true;
      return;
    }
    auto& bank = banks[w.buffer];
    bank.head = (bank.head+15)&15;
    auto* row = bank.data.data()+bank.head*16;
    if (bank.count==16) {
      if (!last) {
        weight.valid = true;
        weight.buffer = w.buffer;
        std::memcpy(weight.words.data(), row, sizeof(std::uint16_t) * 16);
      }
    } else ++bank.count;
    std::memcpy(row, w.words.data(), sizeof(std::uint16_t) * 16);
    bank.decoded.prepared = false;
  }

private:
  std::array<Status,Config::dot_stages> dots_{};
  std::array<Status,Config::partial_add_stages> adds_{};
  unsigned live_{};
};

// A single-cell owner for differential testing. The core lays out vertical
// pipes contiguously and stores both banks in a separate backing array.
class PacketCell : public PacketPipe {
  Banks weights_{};
  Payload storage_[planes];
  Phase phase_;
public:
  Register partial() const { return PacketPipe::partial(phase_,storage_[phase_.sum()]); }
  Register dot() const { return PacketPipe::dot(phase_,storage_[phase_.dot]); }
  void reset() { phase_ = {}; PacketPipe::reset(weights_); }
  template<bool Avx2 = false>
  void tick(const ActivationPort& a, const WeightPort& w,
            Register below, bool last) {
    if constexpr (Avx2) {
      fp::PacketRoundScope rounding;
      PacketPipe::tick<true>(phase_, storage_[phase_.dot], storage_[phase_.sum()],
                             weights_, a, w, below, last);
    } else {
      PacketPipe::tick(phase_, storage_[phase_.dot], storage_[phase_.sum()],
                       weights_, a, w, below, last);
    }
    phase_.advance();
  }
};
#endif
} // namespace ftlpu::rtl
