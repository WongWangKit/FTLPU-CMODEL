#pragma once
#include "ftlpu/core/hardware_params.hpp"
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace ftlpu::rtl {
// Native replacement blocks, matching lpu_native_config_pkg and
// lpu_mxm_config_pkg. Legacy whole-chip codecs have a separate ABI.
struct Config {
  std::size_t rows = hw::kTileRows, columns = hw::kTileRows,
              terms = hw::kLanesPerTile, outputs = hw::kLanesPerTile;
  std::size_t mem_depth = hw::kSramDepthRows,
              accumulator_depth = hw::kMxmAccumulatorRows, queue_depth = 16;
  static constexpr std::size_t lanes = 8, streams = 32;
  // Byte stream bindings at each MXM row ingress. The last five bindings
  // are shared by the different parameter layouts.
  static constexpr unsigned raw_weight_lo = 6, raw_weight_hi = 7;
  std::size_t weight_q_stream = 0;
  std::array<std::size_t, 5> weight_parameter_streams{1, 2, 3, 4, 5};
  bool weight_zero_point_enable = true;
  static constexpr std::size_t compute_hop = 3, result_hop = 1;
  static constexpr std::size_t dot_stages = 9, partial_add_stages = 3;
  static constexpr std::size_t dequant_stages = 5, add_stages = 3;
  // Raw BF16 bypasses scale/dequant. The first cell samples on D3.
  static constexpr std::size_t raw_bf16_stages = 3;
  static constexpr std::size_t read_to_write = 5, backend_latency = 6;
  static Config profile(unsigned width) {
    Config c;
    c.accumulator_depth = 1024;
    if (width == 16) {
      c.rows = c.columns = 2;
      c.mem_depth = 1024;
    } else if (width == 32) {
      c.rows = c.columns = 4;
      c.mem_depth = 2048;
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
        accumulator_depth < 2 || accumulator_depth > 65536 ||
        accumulator_depth % 2 || !queue_depth)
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
