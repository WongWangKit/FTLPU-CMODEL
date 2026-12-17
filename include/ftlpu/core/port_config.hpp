#pragma once
#include "ftlpu/core/hardware_params.hpp"
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace ftlpu::rtl {
// Port and whole-chip models share the native configuration and instruction fields.
struct Config {
  std::size_t rows = hw::kTileRows, columns = hw::kTileRows,
              terms = hw::kLanesPerTile, outputs = hw::kLanesPerTile;
  std::size_t mem_depth = hw::kSramDepthRows,
              accumulator_depth = hw::kMxmAccumulatorRows, queue_depth = hw::kIcuMxmIqDepth;
  static constexpr std::size_t lanes = hw::kLanesPerTile, streams = hw::config::kMxmWeightStreamCount;
  static constexpr std::size_t weight_buffers = hw::config::kMxmWeightBuffers;
  static constexpr std::size_t parameter_buffers = hw::config::kMxmParameterBuffers;
  // Byte stream bindings at each MXM row ingress. The last five bindings
  // are shared by the different parameter layouts.
  static constexpr unsigned raw_weight_lo = hw::config::kMxmBf16DirectStreams[0];
  static constexpr unsigned raw_weight_hi = hw::config::kMxmBf16DirectStreams[1];
  std::size_t weight_q_stream = hw::config::kMxmQuantizedWeightStream;
  std::array<std::size_t, 5> weight_parameter_streams = hw::config::kMxmParameterStreams<std::size_t>;
  bool weight_zero_point_enable = hw::config::kMxmZeroPointEnable;
  static constexpr auto compute_hop = hw::config::kMxmInstructionHop;
  static constexpr auto result_hop = hw::config::kMxmResultHop;
  static constexpr auto dot_stages = hw::config::kMxmDotStages;
  static constexpr auto partial_add_stages = hw::config::kMxmPartialAddStages;
  // Count the ingress sampling edge (L1) and the first cell write edge.
  static constexpr std::size_t dequant_stages = hw::config::kMxmDequantStages;
  static constexpr std::size_t bf16_direct_stages = hw::config::kMxmBf16DirectStages;
  static constexpr std::size_t raw_bf16_stages = bf16_direct_stages;
  static constexpr std::size_t add_stages = 3;
  static constexpr std::size_t accumulator_banks = hw::config::kMxmBanksPerResultGroup;
  static constexpr std::size_t read_to_write = hw::config::kMxmAccumulatorReadToWriteCycles;
  static constexpr std::size_t backend_latency = 1 + read_to_write; // read at launch + 1
  static Config profile(unsigned width) {
    Config c;
    c.accumulator_depth = 1024;
    if (width == 16) {
      c.rows = c.columns = 2;
      c.mem_depth = 1024;
    } else if (width == 32) {
      c.rows = c.columns = 4;
      c.mem_depth = hw::kPhysicalVectorBytes==32 ? hw::kSramDepthRows : 2048;
    } else if (width == 64) {
      c.rows = c.columns = 8;
      c.mem_depth = 2048;
    } else
      throw std::invalid_argument("RTL profile must be 16/32/64");
    return c;
  }
  void validate() const {
    if (!rows || rows > 64 || columns != rows || !terms || !outputs ||
        columns * outputs > 65535 || terms > 32 || mem_depth < 16 ||
        mem_depth > 32768 || (mem_depth & (mem_depth - 1)) ||
        accumulator_depth < accumulator_banks || accumulator_depth > 65536 ||
        accumulator_depth % accumulator_banks || !queue_depth)
      throw std::invalid_argument("unsupported native RTL geometry");
    if (weight_q_stream >= streams)
      throw std::invalid_argument("invalid MXM weight stream binding");
    std::array<bool, streams> used{};
    used[weight_q_stream] = true;
    for (auto stream : weight_parameter_streams) {
      if (stream >= streams || used[stream])
        throw std::invalid_argument("invalid MXM weight stream binding");
      used[stream] = true;
    }
  }
  unsigned address_bits() const {
    unsigned b = 0;
    for (auto n = accumulator_depth - 1; n; n >>= 1)
      ++b;
    return b ? b : 1;
  }
};
} // namespace ftlpu::rtl
