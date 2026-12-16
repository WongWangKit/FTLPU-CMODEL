#pragma once
#include "ftlpu/core/hardware_params.hpp"
#include <bit>
#include <cstddef>
#include <cstdint>

namespace ftlpu {
enum class SxmTransposeArchitecture { MemBuffered, Fifo };
inline constexpr auto kDefaultSxmArchitecture = hw::config::kSxmUseFifo
    ? SxmTransposeArchitecture::Fifo : SxmTransposeArchitecture::MemBuffered;
} // namespace ftlpu

namespace ftlpu::sxm_config {
inline constexpr std::size_t superlanes = hw::kTileRows;
inline constexpr std::size_t lanes = hw::kLanesPerTile;
inline constexpr auto byte_planes = hw::config::kSxmBytePlanes;
static_assert(byte_planes == 2, "SXM encodes one or two byte planes");
static_assert(superlanes > 0 && lanes > 0);
inline constexpr auto transpose_storage = hw::config::kSxmTransposeStorage;
static_assert(transpose_storage == "shift_register");
inline constexpr auto transpose_arrays_per_superlane = hw::config::kSxmTransposeArraysPerSuperlane;
static_assert(transpose_arrays_per_superlane == 1);
inline constexpr std::size_t transpose_latency = lanes;
inline constexpr std::size_t transpose_issue_interval = lanes;
inline constexpr std::size_t instruction_superlane_skew = 1;
inline constexpr std::size_t transpose_data_bits = superlanes * lanes * lanes * byte_planes * 8;
// Only controls are queued here; all jobs share the single array in each SL.
inline constexpr std::size_t transpose_control_slots = (superlanes + 2 * lanes - 2) / lanes + 1;
inline constexpr std::size_t rotate_issue_interval = 1;
inline constexpr auto rotate_mux_inputs = hw::config::kSxmRotateMuxInputs;
inline constexpr auto rotate_mux_levels_per_cycle = hw::config::kSxmRotateMuxLevelsPerCycle;
static_assert(rotate_mux_inputs == 2 && rotate_mux_levels_per_cycle > 0);
inline constexpr std::size_t rotate_mux_levels = std::bit_width(superlanes - 1);
// Register the final group even when it is partial. A single SL keeps one pass-through register.
inline constexpr std::size_t rotate_switch_latency = rotate_mux_levels == 0
    ? 1 : 1 + (rotate_mux_levels - 1) / rotate_mux_levels_per_cycle;
inline constexpr std::size_t rotate_latency = superlanes - 1 + rotate_switch_latency;
inline constexpr std::size_t rotate_input_delay(std::size_t sl) { return superlanes - 1 - sl; }
inline constexpr std::size_t rotate_output_delay(std::size_t sl) { return sl; }
// Two alignment triangles plus one segment per SL at every pipeline boundary.
inline constexpr std::size_t rotate_segment_registers =
    superlanes * (superlanes - 1 + rotate_switch_latency);
inline constexpr std::size_t rotate_data_bits = rotate_segment_registers * lanes * byte_planes * 8;
} // namespace ftlpu::sxm_config

namespace ftlpu::sxm_fifo {
inline constexpr int lanes = hw::kLanesPerTile;
constexpr int superlanes = hw::kTileRows;
constexpr int width = lanes * superlanes;
constexpr int skew = superlanes - 1;
constexpr bool binary_exchange = (superlanes & (superlanes - 1)) == 0;
// A binary butterfly retains its original latency. An arbitrary-width line
// reverses each active contiguous interval in at most superlanes layers.
constexpr int exchange_stages = binary_exchange ? superlanes - 1 : superlanes;

// Packets entering an exchange wave from one matrix share source + target.
// Its participating wires form the interval [first,last]. Alternating adjacent
// swaps for the length of that interval reverse it, including for odd lengths.
constexpr int interval_exchange_port(int stage, int port, int sum, int count) {
    const int first = sum < count ? 0 : sum - (count - 1);
    const int last = sum < count ? sum : count - 1;
    if (stage >= last - first + 1) return port;
    const int neighbor = ((port + stage) % 2 == 0) ? port + 1 : port - 1;
    return neighbor < first || neighbor > last ? port : neighbor;
}
// The SR interface already supplies one cycle of skew per superlane.
// SL0 bypasses the input delay and the last SL bypasses the output delay.
inline constexpr int fifo_step = hw::config::kSxmFifoStep;
static_assert(fifo_step == lanes - 1);
constexpr int input_delay(int sl) { return fifo_step * sl; }
constexpr int output_delay(int sl) { return input_delay(skew - sl); }
// Local capture and the two alignment FIFOs contribute width - (SLs - 1)
// cycles along the first output path. The adjacent exchange for a non-power
// of two has one more stage than the binary network.
constexpr std::int64_t first_output_cycle(std::int64_t vector_width, std::int64_t superlane_count) {
    const bool binary = (superlane_count & (superlane_count - 1)) == 0;
    return vector_width + (binary ? 0 : 1);
}
constexpr int output_offset = static_cast<int>(first_output_cycle(width, superlanes));
static_assert(output_offset == lanes + exchange_stages + output_delay(0));
constexpr int execution_cycles = output_offset + width + skew;
} // namespace ftlpu::sxm_fifo
