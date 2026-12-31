#pragma once
#include "ftlpu/vxm/group_program.hpp"
#include <utility>
#include "ftlpu/vxm/group_wave_engine.hpp"

namespace ftlpu::rtl {
// One superlane. A direction is indexed by its source hemisphere. Each
// 16-bit track reaches one group's tap. Past the tap, its first pair is
// reused for that group's result travelling in the same direction.
class VxmGroupEngine {
  using Timing = VxmGroupTiming;
  using Vector = VxmTile::Vector;
  static constexpr unsigned lanes = VxmTile::kLanes;
  static_assert(hw::kHemispheres == 2 && hw::kStreamsPerDirection == 32);
  static_assert(hw::config::kVxmBasicCycles == 1 &&
                hw::config::kVxmMultiplyCycles == 2 &&
                hw::config::kVxmSpecialCycles == 8);
  using Pair = std::array<std::uint16_t, lanes>;
  using Wire = std::optional<Pair>;
  using Tracks = std::array<Wire, 16>;
  using Ports = std::array<Tracks, 2>;
  std::array<Ports, 7> sr_{};
  Ports input_{}, tap_{}, result_{}, high_{};
  std::array<std::array<unsigned, 16>, 2> capture_{};
  static void send(Wire &dest, Pair value) {
    if (dest)
      throw std::logic_error("NVX3 occupied SR pair");
    dest = value;
  }
  static Pair take(Wire &src) {
    if (!src)
      throw std::logic_error("NVX3 missing SR pair");
    auto pair = *src;
    src.reset();
    return pair;
  }

  struct Token {
    unsigned row{};
    Vector value{}, original{}, auxiliary{}, extra{}, local_a{}, local_b{};
  };
  struct Stage {
    unsigned group{}, index{};
    bool special{}, local_tap{};
    std::optional<Token> link;
    // One retirement slot per physical pipeline stage. A new request
    // reuses the retiring slot after forwarding its previous result.
    std::vector<std::optional<Token>> pipe;
    Vector accumulator{};
    unsigned feedback_rows{};
    Stage(unsigned g, unsigned i, bool sf, bool local, std::size_t latency)
        : group(g), index(i), special(sf), local_tap(local), pipe(latency) {}
  };
  struct Chain {
    unsigned head;
    std::vector<Stage> stages;
  };
  std::vector<Chain> chains_;
  std::array<bool, Timing::issue - Timing::launch> launches_{};
  unsigned started_{}, completed_{}, pending_{}, count_, interval_, last_;
  VxmGroupProgram p_;
  std::optional<VxmWaveEngine> wave_;
  VxmTile::Output out_{};

  void bind(Hemisphere side, unsigned pair, unsigned when) {
    auto &slot = capture_[hemisphere_index(side)][pair];
    if (slot)
      throw std::invalid_argument("NVX3 duplicate input tap");
    slot = when - 1 - Timing::distance(side, pair / 2);
  }
  static Hemisphere opposite(Hemisphere side) {
    return side == Hemisphere::East ? Hemisphere::West : Hemisphere::East;
  }
  void build(unsigned h) {
    const unsigned base = h / 2;
    bind(p_.source(h), 2 * base, Timing::issue);
    if (p_.uses(GroupSource::Auxiliary))
      bind(p_.source(h, true), 2 * base + 1, Timing::issue);
    if (p_.uses(GroupSource::Extra))
      bind(opposite(p_.source(h)), 2 * base, Timing::issue);
    const unsigned next = Timing::issue + Timing::span(p_, 0);
    if (p_.uses(GroupSource::LocalA))
      bind(p_.source(h), 2 * base + 2, next);
    if (p_.uses(GroupSource::LocalB))
      bind(p_.source(h, true), 2 * base + 3, next);
    auto &path = chains_.emplace_back(Chain{h, {}}).stages;
    for (unsigned i = 0; i < p_.length; i += 2) {
      const auto g = base + i / 2;
      const auto pos = p_.sf[i / 2].position;
      const auto first = path.size();
      auto special = [&](GroupPlacement at) {
        if (pos == at)
          path.emplace_back(g, i / 2, true, false,
                            hw::config::kVxmSpecialCycles);
      };
      special(GroupPlacement::Before);
      path.emplace_back(g, i, false, false, vxm_operation_cycles(p_.q[i].op));
      special(GroupPlacement::Between);
      if (p_.length > 1)
        path.emplace_back(g, i + 1, false, false,
                          vxm_operation_cycles(p_.q[i + 1].op));
      special(GroupPlacement::After);
      if (i)
        path[first].local_tap = true;
    }
  }

  Vector operand(Hemisphere side, unsigned pair, Format f) {
    const auto data = take(tap_[hemisphere_index(side)][pair]);
    Vector v;
    for (unsigned l = 0; l < lanes; ++l)
      v[l] = vxmath::widen(data[l], f);
    return v;
  }
  Token start(unsigned h) {
    const unsigned pair = 2 * (h / 2);
    Token t;
    t.row = started_;
    t.value = t.original = operand(p_.source(h), pair, p_.lhs);
    if (p_.uses(GroupSource::Auxiliary))
      t.auxiliary = operand(p_.source(h, true), pair + 1, p_.rhs);
    if (p_.uses(GroupSource::Extra))
      t.extra = operand(opposite(p_.source(h)), pair, p_.rhs);
    return t;
  }
  void finish(const Token &t, unsigned h, unsigned g) {
    const auto d = hemisphere_index(opposite(p_.destination(h)));
    Pair low{}, high{};
    for (unsigned l = 0; l < lanes; ++l) {
      const auto v = vxmath::narrow(t.value[l], p_.output);
      low[l] = std::uint16_t(v);
      high[l] = std::uint16_t(v >> 16);
    }
    send(result_[d][2 * g], low);
    if (p_.output == Format::Fp32)
      send(high_[d][2 * g], high);
  }

  void issue(Stage &s, Token &t, unsigned h, const VxmTile &tile, bool timing) {
    if (s.local_tap) {
      forwarded |= 1u << (s.group - 1);
      if (p_.uses(GroupSource::LocalA))
        t.local_a = operand(p_.source(h), 2 * s.group, p_.lhs);
      if (p_.uses(GroupSource::LocalB))
        t.local_b = operand(p_.source(h, true), 2 * s.group + 1, p_.rhs);
    }
    if (s.special) {
      const auto bit = 1u << s.group;
      if (sfu & bit)
        throw std::logic_error("NVX3 SFU collision");
      sfu |= bit;
      if (timing)
        return;
      const auto fn = p_.sf[s.index].function;
      for (unsigned l = 0; l < lanes; ++l) {
        auto &x = t.value[l];
        const auto &bank = tile.group_luts(s.group, l)[unsigned(fn)];
        bool fault = false;
        switch (fn) {
        case GroupFunction::Exp:
          x = VxmArithmetic::exp(Format::Fp32, x, bank, fault);
          break;
        case GroupFunction::Reciprocal:
        case GroupFunction::Rsqrt:
          x = VxmArithmetic::reciprocal_or_rsqrt(fn == GroupFunction::Rsqrt,
                                                 Format::Fp32, x, bank, fault);
          break;
        case GroupFunction::Log:
          x = VxmArithmetic::log(Format::Fp32, x, bank, fault);
          break;
        }
        if (fault)
          throw std::logic_error("NVX3 SFU arithmetic fault");
      }
      return;
    }
    const auto bit = 1u << (h + s.index);
    if (out_.issued_stages & bit)
      throw std::logic_error("NVX3 ALU collision");
    out_.issued_stages |= bit;
    const auto &a = p_.q[s.index];
    if (a.op != VxmOperation::Bypass)
      out_.arithmetic_stages |= bit;
    if (a.rhs == GroupSource::Accumulator) {
      if (s.feedback_rows != t.row)
        throw std::logic_error("NVX3 feedback not ready");
      if (t.row)
        feedback |= bit;
      else
        s.accumulator.fill(a.op == VxmOperation::Max ? 0xff800000u : 0u);
    }
    if (timing)
      return;
    for (unsigned l = 0; l < lanes; ++l) {
      std::uint32_t b = 0;
      switch (a.rhs) {
      case GroupSource::None:
        break;
      case GroupSource::Previous:
        b = t.value[l];
        break;
      case GroupSource::Original:
        b = t.original[l];
        break;
      case GroupSource::Auxiliary:
        b = t.auxiliary[l];
        break;
      case GroupSource::Extra:
        b = t.extra[l];
        break;
      case GroupSource::LocalA:
        b = t.local_a[l];
        break;
      case GroupSource::LocalB:
        b = t.local_b[l];
        break;
      case GroupSource::Immediate:
        b = a.immediate;
        break;
      case GroupSource::Accumulator:
        b = s.accumulator[l];
        break;
      }
      t.value[l] = vxmath::basic(a.op, Format::Fp32, t.value[l], b);
    }
  }
  void retire(Chain &chain, unsigned i, Token &t) {
    auto &s = chain.stages[i];
    if (!s.special && p_.q[s.index].rhs == GroupSource::Accumulator) {
      s.accumulator = t.value;
      ++s.feedback_rows;
      if (t.row + 1 < count_)
        return;
    }
    if (i + 1 == chain.stages.size()) {
      finish(t, chain.head, s.group);
      ++completed_;
    } else {
      auto &next = chain.stages[i + 1].link;
      if (next)
        throw std::logic_error("NVX3 forward link collision");
      next = t;
    }
  }

  template <class Emit> void shift(Emit emit) {
    // Traverse opposite to travel so a value crosses exactly one boundary.
    for (unsigned d = 0; d < 2; ++d) {
      for (unsigned hop = 8; hop--;) {
        const unsigned g =
            d == hemisphere_index(Hemisphere::West) ? hop : 7 - hop;
        const unsigned incoming = d ? g - 1 : g, outgoing = d ? g : g - 1;
        auto &src = hop ? sr_[incoming][d] : input_[d];
        for (unsigned pair = 0; pair < 16; ++pair) {
          auto &wire = src[pair];
          if (!wire)
            continue;
          if (pair / 2 == g)
            send(tap_[d][pair], take(wire));
          else if (hop == 7)
            emit(opposite(Hemisphere(d)), pair, take(wire));
          else
            send(sr_[outgoing][d][pair], take(wire));
        }
        auto &y = result_[d][2 * g];
        if (y) {
          if (hop == 7)
            emit(opposite(Hemisphere(d)), 2 * g, take(y));
          else
            send(sr_[outgoing][d][2 * g], take(y));
        }
      }
    }
  }
  bool empty() const {
    const auto clear = [](const Ports &ports) {
      for (auto &side : ports)
        for (auto &pair : side)
          if (pair)
            return false;
      return true;
    };
    if (pending_ || !clear(tap_) || !clear(high_))
      return false;
    for (const auto &reg : sr_)
      if (!clear(reg))
        return false;
    for (const auto &c : chains_)
      for (const auto &s : c.stages)
        if (s.link)
          return false;
    return true;
  }

public:
  std::uint8_t sfu{}, forwarded{};
  std::uint16_t feedback{};
  VxmGroupEngine(const VxmGroupProgram &p, unsigned count, unsigned interval)
      : count_(count), interval_(interval),
        last_(Timing::last(p, count, interval)), p_(p) {
    if (p.wave) {
      wave_.emplace(*p.wave,count,interval,capture_);
      return;
    }
    for (unsigned h = 0; h < 16; ++h)
      if (p.heads >> h & 1)
        build(h);
  }
  const auto &output() const { return out_; }
  std::uint32_t requested(unsigned d, unsigned edge) const {
    std::uint32_t mask = 0;
    for (unsigned i = 0; i < 16; ++i) {
      const unsigned at = capture_[d][i];
      if (!at || edge < at || (edge - at) % interval_)
        continue;
      const unsigned row = (edge - at) / interval_;
      if (row >= count_)
        continue;
      // A reduction in the first pair passes only the final row to G+1.
      if (p_.length == 4 && (i / 2 & 1) &&
          (p_.q[0].rhs == GroupSource::Accumulator ||
           p_.q[1].rhs == GroupSource::Accumulator) &&
          row + 1 != count_)
        continue;
      mask |= 3u << (2 * i);
    }
    return mask;
  }
  void sample(unsigned d, unsigned pair, Pair v) { send(input_[d][pair], v); }

  template <class Emit>
  void tick(unsigned edge, bool execute, const VxmTile &tile, bool timing,
            Emit emit) {
    out_ = {};
    sfu = forwarded = 0;
    feedback = 0;
    if (wave_) {
      wave_->tick(*p_.wave,edge,execute,tile,timing,out_,sfu,feedback,forwarded,
                  [&](unsigned d,unsigned q){return take(input_[d][q]);},emit);
      return;
    }
    result_ = std::exchange(high_, Ports{});
    auto &slot = launches_[edge % launches_.size()];
    const bool fire = std::exchange(slot, execute);
    if (fire &&
        (started_ >= count_ || edge != Timing::issue + started_ * interval_))
      throw std::logic_error("NVX3 issue phase");
    for (auto &c : chains_) {
      if (fire)
        c.stages.front().link = start(c.head);
      // Retire before reading this ALU's accumulator. Downstream stages
      // have already run, so FP32 links always cost one registered edge.
      for (unsigned i = unsigned(c.stages.size()); i--;) {
        auto &s = c.stages[i];
        auto &due = s.pipe[edge % s.pipe.size()];
        if (due) {
          retire(c, i, *due);
          due.reset();
          --pending_;
        }
        if (s.link) {
          issue(s, *s.link, c.head, tile, timing);
          due = std::exchange(s.link, std::nullopt);
          ++pending_;
        }
      }
    }
    if (fire)
      ++started_;
    shift(emit);
    if (edge == last_) {
      if (started_ != count_ ||
          completed_ != chains_.size() * (p_.reduction() ? 1 : count_) ||
          !empty())
        throw std::logic_error("NVX3 incomplete drain");
      out_.done = true;
    }
  }
};
} // namespace ftlpu::rtl
