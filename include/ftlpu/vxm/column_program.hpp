#pragma once
#ifdef FTLPU_EXPERIMENTAL_VXM_COLUMNS
#include "ftlpu/vxm/native_tile.hpp"
#include <array>
#include <cstdint>
#include <stdexcept>

namespace ftlpu {
enum class VxmColumnSource : std::uint8_t { None, Stream, Column, Immediate };

struct VxmColumnInput {
  VxmColumnSource source = VxmColumnSource::None;
  unsigned index = 0; // external two-byte pair, or physical producer column
  rtl::Format format = rtl::Format::Fp32;
  std::uint32_t bits = 0; // immediate, in compute format
  unsigned delay = 0; // external tap only. Internal delay follows from issue.
};

struct VxmColumn {
  bool active = false;
  rtl::VxmOperation op = rtl::VxmOperation::Bypass;
  VxmColumnInput lhs{}, rhs{};
  rtl::Format output = rtl::Format::Fp32;
  bool emit = false;
  unsigned issue = 0; // relative to command acceptance plus superlane skew
  unsigned output_pair = 0;
};

struct VxmColumnProgram {
  unsigned first_column = 0;
  std::array<VxmColumn, 16> columns{};
};

inline constexpr unsigned kVxmColumnMaxDelay = 127;
inline constexpr unsigned kVxmColumnMaxIssue = 1023;
inline constexpr unsigned vxm_column_distance(unsigned from, unsigned to) {
  // Forward taps are one register per hop. A physical return from 15 to
  // 0 spans all fifteen pitches. Only the cut before first_column is open.
  return from <= to ? to - from : (15 - from) + 15 + to;
}
inline constexpr unsigned vxm_column_result(const VxmColumn &c) {
  return c.issue + rtl::vxm_operation_cycles(c.op) - 1;
}
inline constexpr bool vxm_column_binary(rtl::VxmOperation op) {
  using O = rtl::VxmOperation;
  return op == O::Add || op == O::Subtract || op == O::Multiply || op == O::Max;
}
inline constexpr unsigned vxm_column_lut(unsigned col, rtl::VxmOperation op) {
  using O = rtl::VxmOperation;
  return op == O::Special0 ? (col % 4 == 1 ? 0u : 1u)
       : op == O::Special1 ? 2u : 3u;
}

inline unsigned vxm_column_last_result(const VxmColumnProgram &p,
                                       unsigned count, unsigned interval) {
  unsigned last = 0;
  for (const auto &c : p.columns)
    if (c.active)
      last = std::max(last, vxm_column_result(c));
  return last + (count - 1) * interval;
}

inline void validate_vxm_columns(const VxmColumnProgram &p, unsigned count,
                                 unsigned interval) {
  using S = VxmColumnSource;
  using F = rtl::Format;
  using O = rtl::VxmOperation;
  if (!count || count > kVxmResidentMaxCount || !interval || interval > 255 ||
      p.first_column >= 16)
    throw std::invalid_argument("NVX2 issue fields");

  std::array<unsigned, 16> sample{};
  std::array<bool, 16> consumed{};
  const auto rank = [&](unsigned col) { return (col + 16 - p.first_column) % 16; };
  const auto collision = [&](unsigned t, unsigned u) {
    const auto span = t > u ? t - u : u - t;
    return span % interval == 0 && span / interval < count;
  };
  const auto empty = [](const VxmColumnInput &in) {
    return in.source == S::None && !in.index && !in.delay && !in.bits &&
           in.format == F::Fp32;
  };
  bool emitted = false;
  for (unsigned j = 0; j < 16; ++j) {
    const auto &c = p.columns[j];
    if (!c.active) {
      if (c.op != O::Bypass || c.issue || !empty(c.lhs) || !empty(c.rhs) ||
          c.emit || c.output != F::Fp32 || c.output_pair)
        throw std::invalid_argument("NVX2 inactive column has payload");
      continue;
    }
    if (c.issue < 3 || c.issue > kVxmColumnMaxIssue ||
        (c.output != F::Fp32 && c.output != F::Bf16) ||
        (c.emit ? c.output_pair > 7 || c.output != F::Bf16 : c.output_pair != 0))
      throw std::invalid_argument("NVX2 issue or output format");
    if (unsigned(c.op) > unsigned(O::Log) ||
        (c.op == O::Special0 && !(j & 1)) ||
        (c.op > O::Special0 && j % 4 != 3))
      throw std::invalid_argument("NVX2 unsupported operation at physical column");
    const bool special = c.op >= O::Special0;
    const auto latency = rtl::vxm_operation_cycles(c.op);
    if (count > 1 && interval < (special ? latency : std::max(1u,latency-1)))
      throw std::invalid_argument("NVX2 repeat would overwrite an active ALU");
    const auto input = [&](const VxmColumnInput &a) {
      if (a.index >= 16 || a.delay > kVxmColumnMaxDelay ||
          (a.source != S::Stream && a.delay) ||
          (a.source != S::Immediate && a.bits))
        throw std::invalid_argument("NVX2 input fields");
      switch (a.source) {
      case S::Stream: {
        if (a.format != F::Bf16 || c.issue < 3 + a.delay)
          throw std::invalid_argument("NVX2 external source format or time");
        unsigned t = c.issue - 1 - a.delay;
        if (sample[a.index] && sample[a.index] != t)
          throw std::invalid_argument("NVX2 stream has conflicting sample times");
        sample[a.index] = t;
        break;
      }
      case S::Column: {
        const auto &src = p.columns[a.index];
        if (!src.active || rank(a.index) >= rank(j) || src.output != a.format)
          throw std::invalid_argument("NVX2 column order or format");
        unsigned arrival = vxm_column_result(src) + vxm_column_distance(a.index,j);
        if (c.issue < arrival || c.issue - arrival > kVxmColumnMaxDelay)
          throw std::invalid_argument("NVX2 internal SR delay");
        consumed[a.index] = true;
        break;
      }
      case S::Immediate:
        if (a.index || a.format != F::Fp32)
          throw std::invalid_argument("NVX2 immediate format");
        break;
      default:
        throw std::invalid_argument("NVX2 missing or invalid input");
      }
    };
    input(c.lhs);
    if (vxm_column_binary(c.op))
      input(c.rhs);
    else if (!empty(c.rhs))
      throw std::invalid_argument("NVX2 unary column has a second operand");
    emitted |= c.emit;
    // One LUT bank per function and lane is shared by an adjacent pair
    // of superlanes. Include the skew and all overlapping repetitions.
    for (unsigned i = 0; i < j; ++i) {
      const auto &x = p.columns[i];
      if (!x.active) continue;
      if (c.emit && x.emit && c.output_pair == x.output_pair &&
          collision(vxm_column_result(c),vxm_column_result(x)))
        throw std::invalid_argument("NVX2 output SR collision");
      if (special && x.op >= O::Special0 &&
          vxm_column_lut(i,x.op) == vxm_column_lut(j,c.op) &&
          (collision(c.issue,x.issue) || collision(c.issue+1,x.issue) ||
           collision(c.issue,x.issue+1)))
        throw std::invalid_argument("NVX2 shared LUT collision");
    }
    if (special && interval == 1 && count > 1)
      throw std::invalid_argument("NVX2 repeated shared LUT collision");
  }
  if (!emitted)
    throw std::invalid_argument("NVX2 missing output");
  for (unsigned j=0;j<16;++j)
    if (p.columns[j].active && !p.columns[j].emit && !consumed[j])
      throw std::invalid_argument("NVX2 unused column result");
}

// NVX2 keeps the three-word NVX1 header and every legacy run verbatim.
// Bit 1 of the per_token word distinguishes column runs. After start/tag,
// count/interval/first_column/active, each active physical column contributes
// two words and one literal word for each immediate operand.
inline std::size_t vxm_column_record_words(const VxmColumnProgram &p) {
  std::size_t n = 6;
  for (const auto &c : p.columns)
    if (c.active)
      n += 2 + (c.lhs.source == VxmColumnSource::Immediate) +
               (c.rhs.source == VxmColumnSource::Immediate);
  return n;
}
inline void encode_vxm_columns(std::vector<std::uint32_t> &w,
                               const VxmColumnProgram &p) {
  unsigned active = 0;
  for (unsigned i = 0; i < 16; ++i)
    active |= unsigned(p.columns[i].active) << i;
  w.push_back(p.first_column);
  w.push_back(active);
  const auto wire = [](const VxmColumnInput &a) {
    return unsigned(a.source) | (a.index << 2) |
           (unsigned(a.format == rtl::Format::Bf16) << 6) | (a.delay << 7);
  };
  for (const auto &c : p.columns) {
    if (!c.active) continue;
    w.push_back(unsigned(c.op) | (unsigned(c.output == rtl::Format::Bf16) << 4) |
                (unsigned(c.emit) << 5) | (c.output_pair << 6) | (c.issue << 9));
    w.push_back(wire(c.lhs) | (wire(c.rhs) << 14));
    for (const auto *a : {&c.lhs, &c.rhs})
      if (a->source == VxmColumnSource::Immediate)
        w.push_back(a->bits);
  }
}

template <typename Reader>
inline VxmColumnProgram decode_vxm_columns(Reader &get) {
  VxmColumnProgram p;
  p.first_column = get(15);
  const auto active = get(65535);
  for (unsigned i = 0; i < 16; ++i) {
    auto &c = p.columns[i];
    c.active = (active >> i) & 1;
    if (!c.active) continue;
    const auto control = get(0x7ffff);
    c.op = rtl::VxmOperation(control & 15);
    c.output = (control & 16) ? rtl::Format::Bf16 : rtl::Format::Fp32;
    c.emit = control & 32;
    c.output_pair = (control >> 6) & 7;
    c.issue = control >> 9;
    auto wire = get(0xfffffff);
    for (auto *a : {&c.lhs, &c.rhs}) {
      a->source = VxmColumnSource(wire & 3);
      a->index = (wire >> 2) & 15;
      a->format = (wire & 64) ? rtl::Format::Bf16 : rtl::Format::Fp32;
      a->delay = (wire >> 7) & 127;
      if (a->source == VxmColumnSource::Immediate)
        a->bits = get();
      wire >>= 14;
    }
  }
  return p;
}
} // namespace ftlpu
#endif
