#pragma once

#include "ftlpu/core/hardware_params.hpp"
#include <algorithm>
#include <bit>
#include <cstdint>
#include <stdexcept>

// Offline inspection of the IWColumn Direct16 wire format from e262278.
// This is NOT an NMX2 command or an alternative execution path.
namespace ftlpu::legacy {
template <unsigned Columns = hw::kMxmSupercellsPerPlane,
          unsigned Lanes = hw::kLanesPerTile>
struct IwColumnDirect16 {
  static_assert(Columns && Lanes);
  static constexpr unsigned column_bits = std::max<unsigned>(2, std::bit_width(Columns - 1));
  static constexpr unsigned inner_bits = std::max<unsigned>(3, std::bit_width(Lanes - 1));
  static constexpr unsigned mode = 3 + column_bits;
  static constexpr unsigned inner = mode + 1;
  static constexpr unsigned direct = inner + inner_bits;
  static constexpr unsigned stream = direct + 1;
  static constexpr unsigned template_bits = Lanes > 8 ? stream + 6 : 16;
  static_assert(stream + 6 < 64);

  bool buffer;
  unsigned column, lane, sr;

  constexpr std::uint64_t pack() const {
    if (column >= Columns || lane >= Lanes || sr >= hw::kEastStreams - 1)
      throw std::out_of_range("IWColumn Direct16 column, lane or SR pair");
    const std::uint64_t word = (std::uint64_t(buffer) << 2) |
        (std::uint64_t(column) << 3) | (1ull << mode) |
        (std::uint64_t(lane) << inner) | (1ull << direct) |
        (std::uint64_t(sr) << stream);
    if (word >> template_bits)
      throw std::invalid_argument("IWColumn does not fit legacy template");
    return word;
  }

  static constexpr IwColumnDirect16 unpack(std::uint64_t word) {
    IwColumnDirect16 value{bool(word & 4),
        unsigned((word >> 3) & ((1ull << column_bits) - 1)),
        unsigned((word >> inner) & ((1ull << inner_bits) - 1)),
        unsigned((word >> stream) & 63)};
    if (value.pack() != word)
      throw std::invalid_argument("not a canonical IWColumn Direct16 template");
    return value;
  }
};
} // namespace ftlpu::legacy
