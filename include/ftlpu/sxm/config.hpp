#pragma once
#include "ftlpu/core/hardware_params.hpp"
#include <cstddef>

namespace ftlpu::sxm_config {
inline constexpr std::size_t superlanes = hw::kTileRows;
inline constexpr std::size_t lanes = hw::kLanesPerTile;
inline constexpr std::size_t byte_planes = 2;
static_assert(superlanes > 0 && lanes > 0);
inline constexpr std::size_t transpose_arrays_per_superlane = 1;
inline constexpr std::size_t transpose_latency = lanes;
inline constexpr std::size_t transpose_issue_interval = lanes;
inline constexpr std::size_t instruction_superlane_skew = 1;
inline constexpr std::size_t transpose_data_bits = superlanes * lanes * lanes * byte_planes * 8;
// Only controls are queued here; all jobs share the single array in each SL.
inline constexpr std::size_t transpose_control_slots = (superlanes + 2 * lanes - 2) / lanes + 1;
inline constexpr std::size_t rotate_issue_interval = 1;
inline constexpr std::size_t rotate_switch_latency = 1;
inline constexpr std::size_t rotate_latency = superlanes;
inline constexpr std::size_t rotate_input_delay(std::size_t sl) { return superlanes - 1 - sl; }
inline constexpr std::size_t rotate_output_delay(std::size_t sl) { return sl; }
// Input triangle + one switch register per SL + output triangle.
inline constexpr std::size_t rotate_segment_registers = superlanes * superlanes;
inline constexpr std::size_t rotate_data_bits = rotate_segment_registers * lanes * byte_planes * 8;
} // namespace ftlpu::sxm_config
