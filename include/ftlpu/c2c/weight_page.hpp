#pragma once

#include "ftlpu/icu/location.hpp"
#include "ftlpu/routing/expert_weight_descriptor.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ftlpu {

// Host-side scheduling metadata only. Reuse the physical segment and its
// existing codec. A request is not an authorization to issue on a DMA lane.
struct WeightPageSegment {
    ExpertWeightSegment physical;
    std::size_t lane{}, ddr_stride{hw::kPhysicalVectorBytes}, row_stride{1};
};

struct WeightPageId {
    std::uint64_t generation{}, page{};
    friend bool operator==(WeightPageId, WeightPageId) = default;
};

struct WeightPageRequest {
    WeightPageId id;
    std::vector<WeightPageSegment> segments;
    std::vector<IcuLocation> consumers;
    std::size_t event_tag{};
};

} // namespace ftlpu
