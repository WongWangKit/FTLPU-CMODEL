#pragma once
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace ftlpu::rtl {
struct MemInstruction {
  bool write = false, preserve = false, delay3 = false, west = false;
  std::uint16_t row = 0;
  std::uint8_t stream = 0;
  std::uint32_t encode(std::size_t depth) const {
    if (row >= depth || stream >= 32 || (preserve && !write))
      throw std::invalid_argument("illegal native MEM instruction");
    return (std::uint32_t(preserve) << 31) | (std::uint32_t(delay3) << 30) |
           (std::uint32_t(row) << 15) | (std::uint32_t(west) << 8) |
           (std::uint32_t(stream) << 3) | write;
  }
  static MemInstruction decode(std::uint32_t word, std::size_t depth,
                               bool raw = true) {
    if ((word & 7) > 1 || (!raw && (word & 0x7e00)) ||
        ((word >> 15) & 0x7fff) >= depth || ((word >> 31) && !(word & 1)))
      throw std::invalid_argument("illegal native MEM word");
    return {bool(word & 1),
            bool(word >> 31),
            bool((word >> 30) & 1),
            bool((word >> 8) & 1),
            std::uint16_t((word >> 15) & 0x7fff),
            std::uint8_t((word >> 3) & 31)};
  }
};
} // namespace ftlpu::rtl
