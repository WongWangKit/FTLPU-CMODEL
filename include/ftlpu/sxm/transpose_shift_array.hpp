#pragma once

#include "ftlpu/core/stream.hpp"
#include "ftlpu/sxm/config.hpp"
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
        // A shift changes one common origin for the entire register file.
        // Only the departing edge gets new payload. The perpendicular
        // origin still applies after a partial fill or a direction change.
        Planes output;
        if (direction == Direction::Up) {
            auto& first = rows_[row_];
            if (column_ == 0) {
                output = first;
                first = input;
            } else {
                for (std::size_t lane = 0; lane < rows_.size(); ++lane)
                    for (std::size_t p = 0; p < input.size(); ++p) {
                        auto& v = first[p][(column_ + lane) % rows_.size()];
                        output[p][lane] = v;
                        v = input[p][lane];
                    }
            }
            row_ = (row_ + 1) % rows_.size();
        } else {
            for (std::size_t lane = 0; lane < rows_.size(); ++lane)
                for (std::size_t p = 0; p < input.size(); ++p) {
                    auto& v = rows_[(row_ + lane) % rows_.size()][p][column_];
                    output[p][lane] = v;
                    v = input[p][lane];
                }
            column_ = (column_ + 1) % rows_.size();
        }
        return output;
    }

private:
    std::array<Planes, sxm_config::lanes> rows_{};
    std::size_t row_ = 0, column_ = 0;
};
} // namespace ftlpu
