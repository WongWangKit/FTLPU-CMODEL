#pragma once

#include "ftlpu/core/hardware_params.hpp"
#include "ftlpu/core/stream.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>

namespace ftlpu {

// One single-port SRAM bank owned by one MEM functional slice. Its row depth
// comes from the hardware target JSON, and every row spans all configured
// tiles.
//
// MEM instructions address rows.  As an instruction travels through a tile,
// that tile reads or writes its own contiguous lane segment of the row.
class Sram {
public:
    static constexpr std::size_t kRows = hw::kSramDepthRows;
    static constexpr std::size_t kBytesPerRow = hw::kSramRowBytes;
    static constexpr std::size_t kBytesPerTileSegment = hw::kLanesPerTile;
    static constexpr std::size_t kCapacityBytes = kRows * kBytesPerRow;

    Sram();
    Sram(std::size_t tiles, std::size_t depth);
    ~Sram();
    Sram(Sram&&) noexcept;
    Sram& operator=(Sram&&) noexcept;
    Sram(const Sram&) = delete;
    Sram& operator=(const Sram&) = delete;

    void set_active_rows(std::size_t rows);
    std::size_t active_rows() const noexcept { return active_rows_; }
    void clear();
    std::uint8_t byte(std::size_t row, std::size_t byte_offset) const;
    void set_byte(std::size_t row, std::size_t byte_offset, std::uint8_t value);
    StreamPayloadTileSegment read_segment(std::size_t tile, std::size_t row) const;
    void write_segment(
        std::size_t tile,
        std::size_t row,
        const StreamPayloadTileSegment& values);

private:
    static constexpr std::size_t kPageBytes = 4096;
    using Page = std::array<std::uint8_t, kPageBytes>;

    void check_row(std::size_t row) const;
    std::size_t tile_byte_offset(std::size_t tile) const;
    std::size_t flat_index(std::size_t row, std::size_t byte_offset) const;
    Page& ensure_page(std::size_t page);

    std::size_t tiles_, depth_, active_rows_;
    std::vector<std::unique_ptr<Page>> pages_;
};

inline StreamPayloadTileSegment Sram::read_segment(std::size_t tile, std::size_t row) const
{
    const auto byte_offset = tile_byte_offset(tile);
    check_row(row);
    StreamPayloadTileSegment result{};
    const auto index = row * tiles_ * kBytesPerTileSegment + byte_offset;
    // Physical SR words are contiguous. Check the address once for each
    // sampled tile, retaining sparse zero pages and odd segment widths.
    if (kPageBytes % kBytesPerTileSegment == 0 ||
        index % kPageBytes + result.size() <= kPageBytes) {
        if (const auto& page = pages_[index / kPageBytes])
            std::memcpy(result.data(), page->data() + index % kPageBytes, result.size());
    } else {
        for (std::size_t lane = 0; lane < result.size(); ++lane)
            result[lane] = byte(row, byte_offset + lane);
    }
    return result;
}

inline void Sram::write_segment(
    std::size_t tile,
    std::size_t row,
    const StreamPayloadTileSegment& values)
{
    const auto byte_offset = tile_byte_offset(tile);
    check_row(row);
    const auto index = row * tiles_ * kBytesPerTileSegment + byte_offset;
    if (kPageBytes % kBytesPerTileSegment == 0 ||
        index % kPageBytes + values.size() <= kPageBytes) {
        const auto page = index / kPageBytes;
        auto* storage = pages_[page].get();
        if (!storage) {
            if (values == StreamPayloadTileSegment{}) return;
            storage = &ensure_page(page);
        }
        std::memcpy(storage->data() + index % kPageBytes, values.data(), values.size());
    } else {
        for (std::size_t lane = 0; lane < values.size(); ++lane)
            set_byte(row, byte_offset + lane, values[lane]);
    }
}

inline void Sram::check_row(std::size_t row) const
{
    if (row >= active_rows_) {
        throw std::out_of_range("SRAM row is outside the configured slice SRAM");
    }
}

inline std::size_t Sram::tile_byte_offset(std::size_t tile) const
{
    if (tile >= tiles_) {
        throw std::out_of_range("SRAM tile is outside the configured MEM slice");
    }
    return tile * kBytesPerTileSegment;
}

} // namespace ftlpu
