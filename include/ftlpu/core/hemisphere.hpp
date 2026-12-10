#pragma once

#include "ftlpu/core/hardware_params.hpp"

#include <array>
#include <cstddef>
#include <stdexcept>

namespace ftlpu {

enum class Hemisphere : std::size_t {
    East = 0,
    West = 1,
};

constexpr std::size_t hemisphere_index(Hemisphere hemisphere)
{
    return static_cast<std::size_t>(hemisphere);
}

constexpr std::size_t physical_hemisphere_index(Hemisphere hemisphere)
{
    const auto index = hemisphere_index(hemisphere);
    if (index >= hw::kHemispheres)
        throw std::out_of_range("hemisphere is absent from the configured target");
    return index;
}

template<typename Factory>
auto make_hemisphere_array(Factory factory)
{
    static_assert(hw::kHemispheres == 1 || hw::kHemispheres == 2);
    if constexpr (hw::kHemispheres == 1)
        return std::array{factory(Hemisphere::East)};
    else
        return std::array{factory(Hemisphere::East), factory(Hemisphere::West)};
}

constexpr const char* hemisphere_name(Hemisphere hemisphere)
{
    return hemisphere == Hemisphere::East ? "east" : "west";
}

constexpr const char* hemisphere_short_name(Hemisphere hemisphere)
{
    return hemisphere == Hemisphere::East ? "E" : "W";
}

} // namespace ftlpu
