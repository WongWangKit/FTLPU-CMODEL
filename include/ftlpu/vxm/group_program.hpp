#pragma once
#include "ftlpu/core/hemisphere.hpp"
#include "ftlpu/vxm/resident_controller.hpp"
#include <bit>
#include "ftlpu/vxm/group_wave.hpp"

namespace ftlpu {
// NVX3 adapts new_vxm_fzd's broadcast Q[i % L] and pair routing to native
// commands. One SFU selector per pair, independent of either basic opcode.
inline constexpr std::uint32_t kVxmGroupMagic = 0x3358564e;
enum class GroupSource : unsigned {
  None,
  Original,
  Auxiliary,
  Immediate,
  Accumulator,
  Extra,
  LocalA,
  LocalB,
  Previous
};
enum class GroupRoute : unsigned { West, East, CrossWest, CrossEast };
enum class GroupPlacement : unsigned { Off, Before, Between, After };
enum class GroupFunction : unsigned { Exp, Reciprocal, Rsqrt, Log };

struct VxmGroupProgram {
  struct Basic {
    rtl::VxmOperation op{};
    GroupSource rhs{};
    std::uint32_t immediate{};
    bool operator==(const Basic &) const = default;
  };
  struct Special {
    GroupPlacement position{};
    GroupFunction function{};
    bool operator==(const Special &) const = default;
  };
  std::optional<VxmWave> wave;
  unsigned length = 1;
  std::uint16_t heads = 0xffff;
  GroupRoute route{};
  bool swap_output{};
  rtl::Format lhs{}, rhs{}, output{};
  std::array<Basic, 4> q{};
  std::array<Special, 2> sf{};
  bool operator==(const VxmGroupProgram &) const = default;

  Hemisphere source(unsigned h, bool b = false) const {
    const bool east = (unsigned(route) & 1) ^ (length == 1 && (h & 1)) ^
                      (b && unsigned(route) >= 2);
    return east ? Hemisphere::East : Hemisphere::West;
  }
  Hemisphere destination(unsigned h) const {
    return (swap_output ^ (length == 1 ? (h & 1) : h >= 8)) ? Hemisphere::East
                                                            : Hemisphere::West;
  }
  bool uses(GroupSource src) const {
    for (auto &a : q)
      if (a.rhs == src)
        return true;
    return false;
  }
  bool reduction() const { return uses(GroupSource::Accumulator); }
};

inline void validate_vxm_groups(const VxmGroupProgram &p, unsigned count,
                                unsigned ii) {
  if (p.wave) {
    VxmGroupProgram canonical;
    canonical.wave=p.wave;
    if (p!=canonical) throw std::invalid_argument("NVX3 mixed wave and broadcast");
    return p.wave->validate(count,ii);
  }
  using O = rtl::VxmOperation;
  using S = GroupSource;
  if (!count || count > kVxmResidentMaxCount || !ii || ii > 255 ||
      (p.length != 1 && p.length != 2 && p.length != 4) || !p.heads ||
      unsigned(p.route) > 3 || unsigned(p.lhs) > 1 || unsigned(p.rhs) > 1 ||
      unsigned(p.output) > 2)
    throw std::invalid_argument("NVX3 shape/format");
  for (unsigned h = 0; h < 16; ++h)
    if ((p.heads >> h & 1) && h % p.length)
      throw std::invalid_argument("NVX3 unaligned chain");
  unsigned reductions = 0;
  for (unsigned i = 0; i < 4; ++i) {
    const auto &a = p.q[i];
    if (a.op > O::Max || a.rhs > S::Previous ||
        ((a.op == O::Bypass || a.op == O::Negate) != (a.rhs == S::None)) ||
        (a.rhs != S::Immediate && a.immediate) ||
        (a.rhs == S::Extra && !(i & 1)) ||
        ((a.rhs == S::LocalA || a.rhs == S::LocalB) && i < 2) ||
        (i >= p.length && a != VxmGroupProgram::Basic{}))
      throw std::invalid_argument("NVX3 basic ALU or source");
    if (a.rhs == S::Accumulator &&
        (++reductions > 1 || (a.op != O::Add && a.op != O::Max) ||
         rtl::vxm_operation_cycles(a.op) != 1))
      throw std::invalid_argument(
          "NVX3 feedback requires one single-cycle ADD/MAX");
  }
  if (!reductions && p.output == rtl::Format::Fp32 && count > 1 && ii < 2)
    throw std::invalid_argument("NVX3 FP32 output pair busy");
  for (unsigned i = 0; i < 2; ++i) {
    const auto &s = p.sf[i];
    if (unsigned(s.position) > 3 || unsigned(s.function) > 3 ||
        ((s.position == GroupPlacement::Off || i * 2 >= p.length) &&
         s != VxmGroupProgram::Special{}))
      throw std::invalid_argument("NVX3 SFU selector");
    if (p.length == 1 && s.position != GroupPlacement::Off &&
        (s.position == GroupPlacement::Between ||
         (p.heads & (p.heads >> 1) & 0x5555)))
      throw std::invalid_argument("NVX3 one SFU per pair");
  }
}

// Edges relative to acceptance at one SL. Inputs on both ends of the SR
// line are skewed so each operand reaches its own tap one edge before use.
struct VxmGroupTiming {
  static constexpr unsigned launch = 3, issue = launch + 1 + 7 + 1;
  static constexpr unsigned distance(Hemisphere h, unsigned g) {
    return h == Hemisphere::West ? g : 7 - g;
  }
  static unsigned span(const VxmGroupProgram &p, unsigned pair) {
    unsigned n = 0;
    for (unsigned i = 2 * pair; i < 2 * pair + 2 && i < p.length; ++i)
      n += rtl::vxm_operation_cycles(p.q[i].op) + 1;
    if (p.sf[pair].position != GroupPlacement::Off)
      n += hw::config::kVxmSpecialCycles + 1;
    return n;
  }
  static unsigned result(const VxmGroupProgram &p, unsigned h) {
    return issue + span(p, 0) + span(p, 1) - 1 +
           distance(p.destination(h), (h + p.length - 1) / 2);
  }
  static unsigned last(const VxmGroupProgram &p, unsigned count, unsigned ii) {
    if (p.wave) return p.wave->last(count,ii);
    unsigned n = 0;
    for (unsigned h = 0; h < 16; ++h)
      if (p.heads >> h & 1)
        n = std::max(n, result(p, h));
    return n + (count - 1) * ii + (p.output == rtl::Format::Fp32);
  }
};

inline void encode_vxm_groups(std::vector<std::uint32_t> &w,
                              const VxmGroupProgram &p, unsigned count,
                              unsigned ii, bool per_token) {
  validate_vxm_groups(p, count, ii);
  if (p.wave) {
    WaveTable table;
    return encode_wave(w,table,*p.wave,count,ii,per_token);
  }
  w.push_back(std::countr_zero(p.length) | count << 2 | ii << 12 |
              unsigned(p.route) << 20 | unsigned(p.swap_output) << 22 |
              unsigned(p.lhs) << 23 | unsigned(p.rhs) << 24 |
              unsigned(p.output) << 25 | unsigned(per_token) << 27);
  w.push_back(p.heads);
  for (unsigned i = 0; i < p.length; ++i) {
    w.push_back(unsigned(p.q[i].op) | unsigned(p.q[i].rhs) << 3);
    if (p.q[i].rhs == GroupSource::Immediate)
      w.push_back(p.q[i].immediate);
  }
  for (unsigned i = 0; i < (p.length + 1) / 2; ++i)
    w.push_back(unsigned(p.sf[i].position) | unsigned(p.sf[i].function) << 2);
}
template <class Get>
VxmGroupProgram decode_vxm_groups(Get &get, std::uint32_t &count,
                                  std::uint32_t &ii, bool &per_token,
                                  std::vector<VxmWave> *templates=nullptr) {
  VxmGroupProgram p;
  auto header = get(0x1fffffff);
  if (header & (1u<<28)) {
    if ((header&0x17f00003u)!=kWaveTag) throw std::invalid_argument("NVX3 wave header");
    count=header>>2&1023;
    ii=header>>12&255;
    per_token=header>>27&1;
    std::vector<VxmWave> local;
    p.wave=decode_wave(get,templates ? *templates : local);
    validate_vxm_groups(p,count,ii);
    return p;
  }
  p.length = 1u << (header & 3);
  if (p.length > 4)
    throw std::invalid_argument("NVX3 chain length");
  count = header >> 2 & 1023;
  ii = header >> 12 & 255;
  p.route = GroupRoute(header >> 20 & 3);
  p.swap_output = header >> 22 & 1;
  p.lhs = rtl::Format(header >> 23 & 1);
  p.rhs = rtl::Format(header >> 24 & 1);
  p.output = rtl::Format(header >> 25 & 3);
  per_token = header >> 27;
  p.heads = std::uint16_t(get(0xffff));
  for (unsigned i = 0; i < p.length; ++i) {
    auto a = get(127);
    p.q[i] = {rtl::VxmOperation(a & 7), GroupSource(a >> 3)};
    if (p.q[i].rhs == GroupSource::Immediate)
      p.q[i].immediate = get();
  }
  for (unsigned i = 0; i < (p.length + 1) / 2; ++i) {
    auto s = get(15);
    p.sf[i] = {GroupPlacement(s & 3), GroupFunction(s >> 2)};
  }
  validate_vxm_groups(p, count, ii);
  return p;
}
} // namespace ftlpu
