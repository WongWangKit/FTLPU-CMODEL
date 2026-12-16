#pragma once

#include "ftlpu/vxm/topk_instruction.hpp"

#include <array>
#include <cstdint>
#include <stdexcept>

namespace ftlpu::isa {

// The distributed 96-bit control queues carry Top-K and the common ICU
// envelope only. Arithmetic programs use the NVX1 codec in vxm/program.hpp.
struct EncodedVxmIcuWord { std::array<std::uint32_t, 3> lanes{}; };
static_assert(sizeof(EncodedVxmIcuWord) == 12);

inline EncodedVxmIcuWord encode_vxm_icu_instruction(const VxmTopKInstruction& instruction)
{
    const auto word = encode_vxm_topk(instruction) << 2;
    return {{static_cast<std::uint32_t>(word), static_cast<std::uint32_t>(word >> 32), 0}};
}

inline VxmTopKInstruction decode_vxm_icu_instruction(const EncodedVxmIcuWord& word)
{
    if ((word.lanes[0] & 3U) || word.lanes[2])
        throw std::invalid_argument("invalid VXM Top-K envelope or reserved bits");
    const auto control = std::uint64_t(word.lanes[0]) | (std::uint64_t(word.lanes[1]) << 32);
    return decode_vxm_topk(control >> 2);
}

} // namespace ftlpu::isa
