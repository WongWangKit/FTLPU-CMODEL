#pragma once
#include <cstdint>
#include <optional>
#include <stdexcept>

namespace ftlpu::rtl {
// Repeat belongs to this macro layer. The primitive instruction encoders
// contain no COUNT. at() has no implicit stalls and never postpones a beat.
template <class Instruction> struct Macro {
  std::uint64_t start = 0, count = 1, interval = 1;
  Instruction primitive{};
  std::int64_t address_step = 0;
  std::optional<Instruction> at(std::uint64_t cycle) const {
    if (!count || !interval)
      throw std::invalid_argument("macro count/interval must be positive");
    if (cycle < start || (cycle - start) % interval)
      return {};
    const auto i = (cycle - start) / interval;
    if (i >= count)
      return {};
    auto result = primitive;
    auto induced = [&](std::uint64_t base, std::uint64_t limit) {
      if (address_step >= 0) {
        const auto step = std::uint64_t(address_step);
        if (base > limit || (step && i > (limit - base) / step))
          throw std::out_of_range("macro address induction");
        return std::uint16_t(base + i * step);
      }
      const auto step = std::uint64_t(0) - std::uint64_t(address_step);
      if (base > limit || i > base / step)
        throw std::out_of_range("macro address induction");
      return std::uint16_t(base - i * step);
    };
    if constexpr (requires { result.address; }) {
      result.address = induced(primitive.address, 65535);
    } else if constexpr (requires { result.row; }) {
      result.row = induced(primitive.row, 32767);
    } else if (address_step)
      throw std::invalid_argument("primitive has no address induction field");
    return result;
  }
};
} // namespace ftlpu::rtl
