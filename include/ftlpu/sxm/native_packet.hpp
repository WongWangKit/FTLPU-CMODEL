#pragma once
#include "ftlpu/core/instruction_codec.hpp"
#include <span>
#include <vector>

namespace ftlpu::isa {
struct SxmImemWord {
  std::array<std::uint32_t, 3> lanes{};
};

// All stream operations occupy exactly one 96-bit i-MEM word.
inline SxmImemWord encode_sxm_word(const SxmInstruction& op) {
    return {{op.opcode == SxmOpcode::VectorRotate ? 4u : 0u,
             encode_sxm_stream_operand(op), 0}};
}

inline std::vector<SxmImemWord> encode_sxm_packet(const SxmInstruction& op) {
    return {encode_sxm_word(op)};
}

inline SxmInstruction decode_sxm_packet(std::span<const SxmImemWord> packet) {
    if (packet.size() != 1)
        throw std::invalid_argument("SXM requires one 96-bit native word");
    const auto& lanes = packet.front().lanes;
    if (lanes[0] != 0 && lanes[0] != 4)
        throw std::invalid_argument("unsupported native SXM header");
    if (lanes[2])
        throw std::invalid_argument("reserved SXM payload");
    return decode_sxm_stream_operand(lanes[0] == 4 ? SxmOpcode::VectorRotate
                                                   : SxmOpcode::LocalTransposeToStream,
                                     lanes[1]);
}
} // namespace ftlpu::isa
