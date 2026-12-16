#pragma once
#include "ftlpu/core/hardware_params.hpp"
#include <cmath>
#include <cstdint>

namespace ftlpu {
template <class System>
void initialize_native_vxm_lut_defaults(System &system) {
  for (unsigned i = 0; i < hw::config::kVxmLutEntries; ++i) {
    const double x = -0.5 + double(i) / 64, m = 1. + double(i) / 64,
                 n = 1. + double(i % 32) / 32, odd = i / 32 ? 2. : 1.;
    system.initialize_native_vxm_lut(
        0, i, std::llround(std::exp(x) * (1ull << 25)), 0xb800, 0x2400);
    system.initialize_native_vxm_lut(
        1, i,
        (std::uint64_t(std::llround(32768 / (m * m))) << 16) |
            std::uint64_t(std::llround(32768 / m)));
    system.initialize_native_vxm_lut(
        2, i,
        (std::uint64_t(
             std::llround(32768 / (2 * std::sqrt(odd) * n * std::sqrt(n))))
         << 16) |
            std::uint64_t(std::llround(32768 / std::sqrt(odd * n))));
    system.initialize_native_vxm_lut(
        3, i,
        (std::uint64_t(std::llround(std::log(m) * (1ull << 28))) << 22) |
            std::uint64_t(std::llround((1ull << 21) / m)));
  }
}
} // namespace ftlpu
