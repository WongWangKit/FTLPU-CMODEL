#pragma once
#include "ftlpu/core/hardware_params.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>

namespace ftlpu {
// Streaming union of half-open intervals, in nondecreasing start order.
// Sampling the same unit twice on one edge or nested reservations must
// never consume two cycles of the physical resource.
struct BusyIntervals {
    std::uint64_t cycles{}, intervals{}, last_begin{}, end{};
    void add(std::uint64_t first, std::uint64_t stop) {
        if (first < last_begin || stop < first)
            throw std::logic_error("out-of-order unit activity");
        if (stop == first) return;
        if (!intervals || first > end) ++intervals;
        last_begin = first;
        if (stop > end) {
            cycles += stop - std::max(first, end);
            end = stop;
        }
    }
};

struct UnitActivity {
    std::uint64_t ticks{};
    std::array<BusyIntervals, hw::kMxmCount> mxm{}, compute{};
    std::array<BusyIntervals, hw::kVxmAluCount> arithmetic{};
#ifdef FTLPU_EXPERIMENTAL_VXM_GROUPS
    std::array<BusyIntervals, 8> sfu{};
#endif
    BusyIntervals vxm{};
    std::array<BusyIntervals, hw::kHemispheres> mem{}, sxm{}, sr{}, dma{};
    void observe(BusyIntervals& counter, bool active) {
        if (active) counter.add(ticks, ticks + 1);
    }
};
} // namespace ftlpu
