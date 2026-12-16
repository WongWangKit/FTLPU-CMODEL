#pragma once

#include "ftlpu/core/stream.hpp"
#include "ftlpu/sxm/config.hpp"
#include <algorithm>
#include <array>
#include <cstddef>

namespace ftlpu {
// One SL. A shift clocks every cell from the neighbour below or to the right.
// The only external inputs are on the bottom and right edges.
class SxmTransposeShiftArray {
public:
    using Planes = std::array<StreamTileSegment, sxm_config::byte_planes>;
    enum class Direction { Up, Left };

    static constexpr Direction perpendicular(Direction direction) {
        return direction == Direction::Up ? Direction::Left : Direction::Up;
    }

    Planes clock(Direction direction, const Planes& input) {
        if (direction == Direction::Up)
            return shift(rows_, input);

        Planes output{};
        for (std::size_t row = 0; row < rows_.size(); ++row)
            for (std::size_t p = 0; p < input.size(); ++p)
                output[p][row] = shift(rows_[row][p], input[p][row]);
        return output;
    }

private:
    std::array<Planes, sxm_config::lanes> rows_{};

    // Vertical chains move a full row together. Horizontal chains shift
    // each row's byte planes in parallel. Sample the old edge before moving.
    template<class Chain>
    static typename Chain::value_type shift(Chain& chain, const typename Chain::value_type& input) {
        auto output = chain.front();
        std::shift_left(chain.begin(), chain.end(), 1);
        chain.back() = input;
        return output;
    }
};
} // namespace ftlpu
