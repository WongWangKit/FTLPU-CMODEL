#pragma once
#include "ftlpu/core/hardware_params.hpp"
#include <cstdint>

namespace ftlpu::sxm_fifo {
constexpr int lanes = hw::kLanesPerTile;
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
constexpr int input_delay(int sl) { return (lanes - 1) * sl; }
constexpr int output_delay(int sl) { return input_delay(skew - sl); }
// Local capture and the two alignment FIFOs contribute width - (SLs - 1)
// cycles along the first output path. The adjacent exchange for a non-power
// of two has one more stage than the binary network.
constexpr std::int64_t first_output_cycle(std::int64_t vector_width, std::int64_t superlane_count) {
    const bool binary = (superlane_count & (superlane_count - 1)) == 0;
    return vector_width + (binary ? 0 : 1);
}
constexpr int output_offset = first_output_cycle(width, superlanes);
static_assert(output_offset == lanes + exchange_stages + output_delay(0));
constexpr int execution_cycles = output_offset + width + skew;
}
