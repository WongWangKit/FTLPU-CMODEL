#pragma once
#include "ftlpu/core/float_bits.hpp"
#include "ftlpu/core/stream_fabric.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <deque>
#include <optional>
#include <vector>

namespace ftlpu::rtl {
enum class QuantMode : unsigned {
  Fp8Block32,
  Fp4Block32,
  Fp4Block16,
  NvFp4Block16,
  Fp8Block128,
  Bf16 = hw::config::kVxmBf16QuantMode
};

enum class QuantScaleFormat : unsigned { E8M0, E4M3, Fp32, NvFp4 };

struct QuantScaleLoadInstruction {
  QuantScaleFormat format{};
  unsigned source = 0;
  bool buffer = false;
  std::uint32_t encode() const {
    if (unsigned(format) > 3 || source >= 64 ||
        (format == QuantScaleFormat::NvFp4 && source % 32 == 31))
      throw std::invalid_argument("invalid quantization scale load");
    return unsigned(buffer) | unsigned(format) << 1 | source << 3;
  }
  static QuantScaleLoadInstruction decode(std::uint32_t word) {
    if (word >> 9)
      throw std::invalid_argument("reserved scale load bits");
    QuantScaleLoadInstruction result{QuantScaleFormat((word >> 1) & 3),
                                     (word >> 3) & 63, bool(word & 1)};
    result.encode();
    return result;
  }
  bool operator==(const QuantScaleLoadInstruction &) const = default;
};

struct QuantInstruction {
  QuantMode mode{};
  bool fp32_input = false;
  // Packed E/W SR selectors. The source is the least significant byte plane.
  unsigned source = 0, data = 0, scale = 1;
  bool buffer = false;

  bool uses_scale() const { return mode != QuantMode::Bf16; }
  QuantScaleFormat scale_format() const {
    switch (mode) {
    case QuantMode::Fp8Block32:
    case QuantMode::Fp4Block32:
      return QuantScaleFormat::E8M0;
    case QuantMode::Fp4Block16:
      return QuantScaleFormat::E4M3;
    case QuantMode::NvFp4Block16:
      return QuantScaleFormat::NvFp4;
    case QuantMode::Fp8Block128:
      return QuantScaleFormat::Fp32;
    case QuantMode::Bf16:
      throw std::invalid_argument("BF16 conversion has no scale");
    }
    throw std::invalid_argument("reserved quantization mode");
  }

  bool fp4() const {
    return mode == QuantMode::Fp4Block32 || mode == QuantMode::Fp4Block16 ||
           mode == QuantMode::NvFp4Block16;
  }
  unsigned group() const {
    if (!uses_scale())
      return hw::kLanesPerTile;
    if (mode == QuantMode::Fp8Block128)
      return 128;
    if (mode == QuantMode::Fp4Block16 || mode == QuantMode::NvFp4Block16)
      return 16;
    return 32;
  }
  unsigned planes() const { return fp32_input ? 4 : 2; }
  std::uint32_t encode() const {
    // BF16 repurposes the two destination fields as low/high byte planes.
    if ((!uses_scale() && (!fp32_input || buffer)) ||
        unsigned(mode) > unsigned(QuantMode::Bf16) || source >= 64 ||
        source % 32 + planes() > 32 || data >= 64 || scale >= 64 ||
        data == scale)
      throw std::invalid_argument(
          "invalid activation quantization instruction");
    return unsigned(mode) | (unsigned(fp32_input) << 3) | (source << 4) |
           (data << 10) | (scale << 16) | (unsigned(buffer) << 22);
  }
  static QuantInstruction decode(std::uint32_t word) {
    if (word >> 23)
      throw std::invalid_argument("reserved quantization bits");
    QuantInstruction q{QuantMode(word & 7), bool(word & 8),
                       (word >> 4) & 63,    (word >> 10) & 63,
                       (word >> 16) & 63,   bool((word >> 22) & 1)};
    q.encode();
    return q;
  }
  bool operator==(const QuantInstruction &) const = default;
};

// Compiler-expanded single-beat commands. An empty optional in the queue
// reserves an issue slot. A disabled clock holds the head in place.
template <class Instruction> class QuantCommandQueue {
public:
  explicit QuantCommandQueue(std::size_t depth = 16) : depth_(depth) {
    if (!depth)
      throw std::invalid_argument("zero quantization queue depth");
  }
  bool ready() const { return slots_.size() < depth_; }
  bool empty() const { return slots_.empty(); }
  void reset() { slots_.clear(); }
  void enqueue(std::optional<std::uint32_t> word) {
    if (!ready())
      throw std::overflow_error("quantization queue full");
    slots_.push_back(word ? std::optional{Instruction::decode(*word)}
                          : std::nullopt);
  }
  std::optional<Instruction> issue(bool enabled = true) {
    if (!enabled || empty())
      return {};
    auto head = slots_.front();
    slots_.pop_front();
    return head;
  }

private:
  std::size_t depth_;
  std::deque<std::optional<Instruction>> slots_;
};

using QuantIssueQueue = QuantCommandQueue<QuantInstruction>;
using QuantScaleIssueQueue = QuantCommandQueue<QuantScaleLoadInstruction>;

class ActivationQuantizer {
  static constexpr std::size_t lanes = hw::kLanesPerTile;
  using Segment = StreamPayloadTileSegment;
  struct Slot {
    QuantScaleFormat format;
    std::uint32_t block_bits;
    // For NVFP4 the effective divisor also includes the tensor scale.
    std::uint32_t tensor_bits;
    double divisor() const {
      switch (format) {
      case QuantScaleFormat::E8M0:
        return std::ldexp(1.0, int(block_bits) - 127);
      case QuantScaleFormat::Fp32:
        return std::bit_cast<float>(block_bits);
      case QuantScaleFormat::E4M3:
        return magnitude(block_bits, false);
      case QuantScaleFormat::NvFp4:
        return magnitude(block_bits, false) * std::bit_cast<float>(tensor_bits);
      }
      throw std::logic_error("invalid quantization scale format");
    }
  };
  struct Write {
    std::size_t due;
    unsigned stream;
    Segment data{};
    std::optional<std::pair<unsigned, Segment>> second;
  };
  struct Row {
    std::array<std::optional<Slot>, 2> slots{};
    std::optional<QuantInstruction> command;
    std::size_t elements = 0;
    Segment packed{};
    std::deque<Write> pending;
  };
  struct Commands {
    std::optional<QuantInstruction> execute;
    std::optional<QuantScaleLoadInstruction> load;
  };

public:
  // Both the direct VXM tail and the SR instruction use this lane converter.
  // The direct input precedes serialization and needs no SR read or scale.
  static std::uint16_t bf16(std::uint32_t bits) {
    return fp::activation_bf16(bits);
  }
  // SR commands share one ordered writeback schedule.
  static constexpr std::size_t latency = (128 + lanes - 1) / lanes + 2;
  explicit ActivationQuantizer(std::size_t rows = hw::kTileRows)
      : rows_(rows), wave_(rows) {
    if (!rows)
      throw std::invalid_argument("quantizer needs a superlane");
  }
  void reset() {
    std::fill(rows_.begin(), rows_.end(), Row{});
    std::fill(wave_.begin(), wave_.end(), Commands{});
    cycle_ = 0;
  }
  bool idle() const {
    return std::none_of(wave_.begin() + 1, wave_.end(),
                        [](auto &q) { return q.load || q.execute; }) &&
           std::all_of(rows_.begin(), rows_.end(), [](auto &r) {
             return r.elements == 0 && r.pending.empty();
           });
  }

  // Sample the current SRs; stage writes for the caller's single fabric commit.
  // Shift from row zero. Slots in wave_[1..] contain future local executions.
  void tick(StreamRegisterFabric &fabric, std::size_t column,
            std::optional<QuantInstruction> issue = {},
            std::optional<QuantScaleLoadInstruction> load = {}) {
    if (issue || load) {
      if (rows_.size() > hw::kTileRows || lanes < 4 || lanes % 2)
        throw std::invalid_argument("unsupported quantization SR geometry");
      if (load)
        load->encode();
      if (issue) {
        issue->encode();
        if (issue->group() % lanes)
          throw std::invalid_argument(
              "quantization group does not fit SR geometry");
      }
    }
    wave_[0] = {issue, load};
    for (std::size_t r = 0; r < rows_.size(); ++r) {
      auto &row = rows_[r];
      const auto &[execute, param] = wave_[r];
      if (param && execute && execute->uses_scale() &&
          param->buffer == execute->buffer)
        throw std::logic_error(
            "same-cycle quantization scale read/write collision");
      if (row.command && row.command != execute)
        throw std::logic_error(
            "quantization command changed or missing inside a group");
      if (execute && execute->uses_scale()) {
        const auto &slot = row.slots[execute->buffer];
        if (!slot || slot->format != execute->scale_format())
          throw std::logic_error(
              "quantization scale slot empty or format mismatch");
      }
      if (param)
        row.slots[param->buffer] = read_slot(fabric, column, r, *param);
      if (execute)
        capture(fabric, column, r, row, *execute);
      if (!row.pending.empty() && row.pending.front().due == cycle_) {
        const auto &w = row.pending.front();
        fabric.stage_payload_segment(column, r, StreamId::from_packed(w.stream),
                                     w.data, 0, "activation quantizer");
        if (w.second)
          fabric.stage_payload_segment(
              column, r, StreamId::from_packed(w.second->first),
              w.second->second, 0, "activation quantizer second plane");
        row.pending.pop_front();
      }
    }
    for (std::size_t r = rows_.size() - 1; r > 0; --r)
      wave_[r] = wave_[r - 1];
    ++cycle_;
  }

private:
  static double magnitude(unsigned code, bool fp4) {
    constexpr std::array<double, 8> fp4_values{0, .5, 1, 1.5, 2, 3, 4, 6};
    if (fp4)
      return fp4_values[code];
    const auto v = fp::e4m3fn(static_cast<std::uint8_t>(code));
    return std::ldexp(double(v.magnitude), v.exponent);
  }

  // Positive codes are monotonic. At a midpoint choose the even encoding.
  static unsigned nearest(double value, bool fp4) {
    const unsigned last = fp4 ? 7 : 126;
    if (value >= magnitude(last, fp4))
      return last;
    unsigned lo = 0, hi = last;
    while (lo < hi) {
      const auto mid = (lo + hi) / 2;
      if (magnitude(mid, fp4) < value)
        lo = mid + 1;
      else
        hi = mid;
    }
    if (!lo)
      return 0;
    const double mid = (magnitude(lo, fp4) + magnitude(lo - 1, fp4)) / 2;
    return value < mid || (value == mid && (lo & 1)) ? lo - 1 : lo;
  }

  static unsigned quantize(float x, double scale, bool fp4) {
    if (std::isnan(x))
      return fp4 ? 0 : 127;
    return (std::signbit(x) ? (fp4 ? 8u : 128u) : 0u) |
           nearest(std::abs(double(x)) / scale, fp4);
  }

  // Parameters use one scalar per SR segment. Consume all valid padding
  // lanes as well so a loaded parameter does not propagate to the next slice.
  static std::uint32_t read_scalar(StreamRegisterFabric &fabric,
                                   std::size_t column, std::size_t row,
                                   unsigned stream, unsigned bytes) {
    const auto id = StreamId::from_packed(stream);
    std::uint32_t bits = 0;
    for (unsigned lane = 0; lane < lanes; ++lane) {
      const auto &cell = fabric.cell(column, row, lane, id);
      if (lane >= bytes && !cell.valid)
        continue;
      fabric.consume(column, row, lane, id, "quantization scale load");
      if (lane < bytes)
        bits |= std::uint32_t(cell.data) << (lane * 8);
    }
    return bits;
  }

  static Slot read_slot(StreamRegisterFabric &fabric, std::size_t column,
                        std::size_t row,
                        const QuantScaleLoadInstruction &load) {
    const bool fp32 = load.format == QuantScaleFormat::Fp32;
    const auto raw =
        read_scalar(fabric, column, row, load.source, fp32 ? 4 : 1);
    Slot slot{load.format, raw, 0};
    switch (load.format) {
    case QuantScaleFormat::E8M0:
      if (raw == 255)
        throw std::invalid_argument("reserved E8M0 scale");
      break;
    case QuantScaleFormat::E4M3:
    case QuantScaleFormat::NvFp4:
      if (raw == 0 || raw > 126)
        throw std::invalid_argument("invalid E4M3 scale");
      if (load.format == QuantScaleFormat::NvFp4)
        slot.tensor_bits = read_scalar(fabric, column, row, load.source + 1, 4);
      break;
    case QuantScaleFormat::Fp32:
      break;
    }
    const double divisor = slot.divisor();
    if (!(divisor > 0) || !std::isfinite(divisor))
      throw std::invalid_argument(
          "quantization scale must be positive and finite");
    return slot;
  }

  void capture(StreamRegisterFabric &fabric, std::size_t col, std::size_t r,
               Row &row, const QuantInstruction &q) {
    const auto &slot = row.slots[q.buffer];
    const double divisor = q.uses_scale() ? slot->divisor() : 1;
    Segment high{};
    const bool second_half = q.fp4() && (row.elements / lanes) % 2;
    if (!second_half)
      row.packed = {};
    for (std::size_t lane = 0; lane < lanes; ++lane) {
      std::uint32_t bits = 0;
      for (unsigned p = 0; p < q.planes(); ++p) {
        auto id = StreamId::from_packed(q.source + p);
        fabric.consume(col, r, lane, id, "activation quantizer");
        bits |= std::uint32_t(fabric.cell(col, r, lane, id).data) << (8 * p);
      }
      if (!q.uses_scale()) {
        const auto rounded = bf16(bits);
        row.packed[lane] = std::uint8_t(rounded);
        high[lane] = std::uint8_t(rounded >> 8);
        continue;
      }
      const auto x = std::bit_cast<float>(q.fp32_input ? bits : bits << 16);
      const auto v = quantize(x, divisor, q.fp4());
      if (q.fp4()) {
        const auto k = (second_half ? lanes : 0) + lane;
        row.packed[k / 2] |= std::uint8_t(v << (4 * (k % 2)));
      } else {
        row.packed[lane] = std::uint8_t(v);
      }
    }
    const bool last = row.elements + lanes == q.group();
    if (!q.fp4() || second_half || last) {
      Write out{cycle_ + latency, q.data, row.packed, {}};
      if (!q.uses_scale())
        out.second = std::pair{q.scale, high};
      else if (row.elements == 0 || (second_half && row.elements == lanes)) {
        Segment metadata{};
        const unsigned bytes = slot->format == QuantScaleFormat::Fp32 ? 4 : 1;
        for (unsigned i = 0; i < bytes; ++i)
          metadata[i] = std::uint8_t(slot->block_bits >> (8 * i));
        out.second = std::pair{q.scale, metadata};
      }
      row.pending.push_back(out);
    }
    if (last) {
      row.elements = 0;
      row.command.reset();
    } else {
      row.elements += lanes;
      row.command = q;
    }
  }
  std::vector<Row> rows_;
  std::vector<Commands> wave_;
  std::size_t cycle_ = 0;
};
} // namespace ftlpu::rtl
