#pragma once
#include "ftlpu/core/instruction_codec.hpp"
#include <span>

namespace ftlpu::isa {
struct SxmImemWord {
  std::array<std::uint32_t, 3> lanes{};
};
inline constexpr std::size_t sxm_full_words =
    (SxmEncodingLayout::kRawWords + 1 + 2) / 3;
inline std::size_t sxm_packet_length(const SxmImemWord &word) {
  if (word.lanes[0] == 0 || word.lanes[0] == 4 || word.lanes[0] == 12 ||
      word.lanes[0] == 16)
    return 1;
  if (word.lanes[0] == 8)
    return sxm_full_words;
  throw std::invalid_argument("invalid native SXM header");
}
// One native T/P command with consecutive stream selectors and, for P,
// a source-tile selector per destination tile (lanes stay in place).
inline SxmInstruction decode_sxm_tile_selectors(const SxmImemWord &w) {
  const bool permute = w.lanes[0] == 16;
  const auto fields = w.lanes[1], map = w.lanes[2];
  if ((fields >> 22) || (!permute && map))
    throw std::invalid_argument("reserved SXM selector bits");
  auto streams = [](unsigned base, unsigned count) {
    if (!count || base + count > hw::kStreams)
      throw std::invalid_argument("invalid SXM stream range");
    SxmInstruction::StreamList v;
    for (unsigned i = 0; i < count; ++i)
      v.push_back({base + i});
    return v;
  };
  auto src = streams(fields & 63, (fields >> 12) & 31);
  auto dst = streams((fields >> 6) & 63, (fields >> 17) & 31);
  if (!permute)
    return SxmInstruction::Transpose(std::move(src), std::move(dst));
  SxmInstruction::PermuteMap lanes{};
  if constexpr (hw::kTileRows <= 8) {
    if constexpr (hw::kTileRows < 8)
      if (map >> (4 * hw::kTileRows))
        throw std::invalid_argument("reserved SXM tile selectors");
    for (unsigned t = 0; t < hw::kTileRows; ++t) {
      auto source = (map >> (4 * t)) & 15;
      if (source >= hw::kTileRows)
        throw std::invalid_argument("invalid SXM source tile");
      for (unsigned l = 0; l < hw::kLanesPerTile; ++l)
        lanes[t * hw::kLanesPerTile + l] = source * hw::kLanesPerTile + l;
    }
  } else
    throw std::invalid_argument("SXM tile selectors exceed one word");
  return SxmInstruction::Permute(std::move(src), std::move(dst), lanes);
}
inline std::vector<SxmImemWord> encode_sxm_packet(const SxmInstruction &op) {
  if (op.is_stream_operation()) {
    return {{{op.opcode == SxmOpcode::VectorRotate ? 4u : 0u,
              encode_sxm_stream_operand(op), 0}}};
  }
  auto raw = encode_sxm_instruction(op);
  if ((op.opcode == SxmOpcode::Transpose ||
       (op.opcode == SxmOpcode::Permute && hw::kTileRows <= 8)) &&
      !op.src_streams.empty() && !op.dst_streams.empty()) {
    const auto fields =
        op.src_streams[0].stream | (op.dst_streams[0].stream << 6) |
        (op.src_streams.size() << 12) | (op.dst_streams.size() << 17);
    if (op.src_streams.front().stream + op.src_streams.size() <= hw::kStreams &&
        op.dst_streams.front().stream + op.dst_streams.size() <= hw::kStreams) {
      SxmImemWord compact{{op.opcode == SxmOpcode::Transpose ? 12u : 16u,
                           static_cast<unsigned>(fields), 0}};
      if constexpr (hw::kTileRows <= 8)
        if (op.opcode == SxmOpcode::Permute)
          for (unsigned t = 0; t < hw::kTileRows; ++t)
            compact.lanes[2] |= unsigned(op.permute_map[t * hw::kLanesPerTile] /
                                         hw::kLanesPerTile)
                                << (4 * t);
      if (encode_sxm_instruction(decode_sxm_tile_selectors(compact)).words ==
          raw.words)
        return {compact};
    }
  }
  std::vector<SxmImemWord> packet(sxm_full_words);
  packet[0].lanes[0] = 8;
  for (std::size_t i = 0; i < raw.words.size(); ++i)
    packet[(i + 1) / 3].lanes[(i + 1) % 3] = raw.words[i];
  return packet;
}
inline SxmInstruction decode_sxm_packet(std::span<const SxmImemWord> packet) {
  if (packet.empty() || packet.size() != sxm_packet_length(packet.front()))
    throw std::invalid_argument("invalid native SXM length");
  if (packet[0].lanes[0] == 12 || packet[0].lanes[0] == 16)
    return decode_sxm_tile_selectors(packet[0]);
  if (packet.size() == 1) {
    if (packet[0].lanes[2])
      throw std::invalid_argument("reserved SXM payload");
    return decode_sxm_stream_operand(packet[0].lanes[0] == 4
                                         ? SxmOpcode::VectorRotate
                                         : SxmOpcode::LocalTransposeToStream,
                                     packet[0].lanes[1]);
  }
  EncodedSxmInstruction raw{};
  for (std::size_t i = 0; i < raw.words.size(); ++i)
    raw.words[i] = packet[(i + 1) / 3].lanes[(i + 1) % 3];
  for (auto i = raw.words.size() + 1; i < packet.size() * 3; ++i)
    if (packet[i / 3].lanes[i % 3])
      throw std::invalid_argument("reserved SXM padding");
  return decode_sxm_instruction(raw);
}
} // namespace ftlpu::isa
