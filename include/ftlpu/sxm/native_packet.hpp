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

// Native SXM loop occupies one existing 96-bit instruction. First issue
// coincides with dispatch, so even a gapless sequence uses only one IQ read.
// The rotation starts again from the encoded operand on every outer row.
inline constexpr std::uint32_t kSxmLoop = 1u << 31;
struct SxmLoop {
    unsigned inner, ii, outer, period, modulus, step;
    void validate(const SxmInstruction& op) const {
        if (op.opcode == SxmOpcode::FifoTranspose ||
            inner < 2 || inner > 256 || !ii || ii > 256 ||
            !outer || outer > 4096 || period > 65535 ||
            (outer == 1 ? period != 0 : period <= (inner-1)*ii) ||
            modulus > hw::kTileRows || modulus > 255 ||
            (modulus ? (op.opcode != SxmOpcode::VectorRotate ||
                        op.shift_distance >= modulus || !step || step >= modulus)
                     : step != 0))
            throw std::invalid_argument("invalid SXM native loop");
    }
};
inline SxmImemWord encode_sxm_loop(const SxmInstruction& op, SxmLoop d) {
    d.validate(op);
    auto word = encode_sxm_word(op);
    word.lanes[0] |= kSxmLoop | ((d.inner-1)<<3) | ((d.ii-1)<<11) | ((d.outer-1)<<19);
    word.lanes[2] = d.period | (d.modulus<<16) | (d.step<<24);
    return word;
}
inline std::pair<SxmInstruction,SxmLoop> decode_sxm_loop(SxmImemWord word) {
    const auto h = word.lanes[0], tail = word.lanes[2];
    if (!(h & kSxmLoop) || (h & 3)) throw std::invalid_argument("invalid SXM loop tag");
    SxmLoop d{1+((h>>3)&255),1+((h>>11)&255),1+((h>>19)&4095),
              tail&65535,(tail>>16)&255,tail>>24};
    word.lanes[0] &= 4;
    word.lanes[2] = 0;
    auto op = decode_sxm_packet(std::span(&word,1));
    d.validate(op);
    return {op,d};
}
} // namespace ftlpu::isa
