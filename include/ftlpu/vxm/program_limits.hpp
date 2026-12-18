#pragma once
#include <cstddef>

namespace ftlpu {
// Each pair of physical stages drives one two-byte output port.
constexpr std::size_t vxmOutputBlock(std::size_t stage) { return stage / 2; }
constexpr std::size_t vxmFirstOutputStream(std::size_t block) { return block * 2; }
inline constexpr std::size_t kVxmProgramMaxRuns = 4096;
// Ten-bit resident command count, shared by planning, serialization and RTL simulation.
inline constexpr unsigned kVxmResidentMaxCount = (1u << 10) - 1;
}
