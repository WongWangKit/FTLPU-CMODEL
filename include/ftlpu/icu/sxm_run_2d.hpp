#pragma once

#include "ftlpu/core/instruction_codec.hpp"
#include "ftlpu/icu/fu_3d_codec.hpp"
#include "ftlpu/icu/packet_bit_codec.hpp"
#include "ftlpu/sxm/instruction.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace ftlpu {

// Transpose and Permute have independent physical ICU queues. Their packets
// therefore carry only the fields consumed by that queue. The ICU repeats the
// tile operation over at most two outer launch coordinates.
struct SxmIcuRun2DInstruction {
    IcuLoop3D loop{};
    SxmInstruction instruction{};
    // Add this modulo-vector-width delta after each launch.
    std::size_t permute_map_stride{0};
    // The encoded native shift is a right rotation. Each outer iteration
    // selects the next diagonal to the right and rotates data one further left.
    bool rotate_next_diagonal{false};

    std::size_t rotation_at(std::size_t outer) const
    {
        const auto first = instruction.shift_distance;
        return rotate_next_diagonal
            ? (first + hw::kTileRows - outer % hw::kTileRows) % hw::kTileRows : first;
    }

    static SxmIcuRun2DInstruction Run2D(
        std::size_t startCycle,
        std::array<std::size_t, 2> counts,
        std::array<std::size_t, 2> cycleStrides,
        SxmInstruction instruction,
        std::size_t permuteMapStride = 0)
    {
        return {{startCycle, {counts[0], counts[1], 1},
                    {cycleStrides[0], cycleStrides[1], 1}},
            std::move(instruction), permuteMapStride};
    }
};

namespace detail {

inline void validate_sxm_stream_range(
    const SxmInstruction::StreamList& streams,
    std::size_t expectedCount, const char* role)
{
    if (streams.size() != expectedCount)
        throw std::invalid_argument(
            std::string("SXM ") + role + " requires "
            + std::to_string(expectedCount) + " consecutive streams");
    if (streams.empty()) return;
    if (streams.front().stream >= hw::kStreams
        || streams.front().stream + streams.size() > hw::kStreams)
        throw std::invalid_argument(
            std::string("SXM ") + role + " stream range is outside hardware");
    for (std::size_t index = 0; index < streams.size(); ++index) {
        if (streams[index].stream != streams.front().stream + index)
            throw std::invalid_argument(
                std::string("SXM ") + role
                + " streams must be one consecutive hardware range");
    }
}

inline void validate_sxm_icu_run_2d_loop(
    const SxmIcuRun2DInstruction& instruction)
{
    validate_icu_loop_3d(instruction.loop);
    if (instruction.rotate_next_diagonal && instruction.instruction.opcode != SxmOpcode::VectorRotate)
        throw std::invalid_argument("diagonal shift generation requires VectorRotate");
    if (instruction.loop.counts[2] != 1
        || instruction.loop.cycle_strides[2] != 1)
        throw std::invalid_argument(
            "SXM RUN_2D cannot carry a third launch counter");
    if (instruction.permute_map_stride >= SxmInstruction::kTotalLanes
        || instruction.permute_map_stride % hw::kLanesPerTile != 0)
        throw std::invalid_argument(
            "SXM RUN_2D permute-map stride must be a physical tile-lane multiple within the vector");
}

inline void validate_sxm_transpose_icu_run_2d_instruction(
    const SxmIcuRun2DInstruction& run)
{
    validate_sxm_icu_run_2d_loop(run);
    const auto& instruction = run.instruction;
    if (instruction.opcode == SxmOpcode::LocalTransposeToStream) {
        instruction.validate_stream_operation();
        if (run.permute_map_stride != 0)
            throw std::invalid_argument("stream operation has a fixed rotation per RUN");
        return;
    }
    if (instruction.opcode != SxmOpcode::Transpose)
        throw std::invalid_argument(
            "SXM transpose RUN_2D requires a Transpose instruction");
    if (run.permute_map_stride != 0)
        throw std::invalid_argument(
            "SXM transpose RUN_2D cannot carry a permute-map stride");
    if (instruction.output_row != SxmInstruction::kAllOutputRows
        || instruction.output_tile != SxmInstruction::kAllOutputTiles)
        throw std::invalid_argument(
            "SXM transpose RUN_2D cannot carry permute output selectors");
    const auto sourceCount =
        instruction.input_row == SxmInstruction::kAllInputRows && instruction.dst_streams.size()!=2
        ? 2 * hw::kLanesPerTile : std::size_t {2};
    if (instruction.input_row != SxmInstruction::kAllInputRows
        && instruction.input_row != SxmInstruction::kBroadcastInputRows
        && instruction.input_row >= hw::kLanesPerTile)
        throw std::invalid_argument(
            "SXM transpose input row is outside the physical tile");
    validate_sxm_stream_range(
        instruction.src_streams, sourceCount, "transpose source");
    validate_sxm_stream_range(
        instruction.dst_streams, instruction.input_row == SxmInstruction::kAllInputRows && instruction.src_streams.size()==2 ? 2 : 2 * hw::kLanesPerTile,
        "transpose destination");
}

inline void validate_sxm_permute_icu_run_2d_instruction(
    const SxmIcuRun2DInstruction& run)
{
    validate_sxm_icu_run_2d_loop(run);
    const auto& instruction = run.instruction;
    if (instruction.opcode == SxmOpcode::VectorRotate) {
        instruction.validate_stream_operation();
        if (run.permute_map_stride != 0)
            throw std::invalid_argument("stream operation has a fixed rotation per RUN");
        return;
    }
    if (instruction.opcode != SxmOpcode::Permute)
        throw std::invalid_argument(
            "SXM permute RUN_2D requires a Permute instruction");
    if (instruction.input_row != SxmInstruction::kAllInputRows)
        throw std::invalid_argument(
            "SXM permute RUN_2D cannot carry a transpose input selector");
    if (instruction.output_row != SxmInstruction::kAllOutputRows
        && instruction.output_row > 15)
        throw std::invalid_argument(
            "SXM permute output row is outside the physical tile");
    if (instruction.output_tile != SxmInstruction::kAllOutputTiles
        && instruction.output_tile >= hw::kTileRows)
        throw std::invalid_argument(
            "SXM permute output tile is outside the physical SXM");
    validate_sxm_stream_range(
        instruction.src_streams, 2 * hw::kLanesPerTile,
        "permute source");
    validate_sxm_stream_range(
        instruction.dst_streams, 2 * hw::kLanesPerTile,
        "permute destination");
    for (const auto source : instruction.permute_map) {
        if (source >= SxmInstruction::kTotalLanes)
            throw std::invalid_argument(
                "SXM permute map source is outside the physical vector plane");
    }
}

inline void validate_sxm_icu_run_2d_instruction(
    const SxmIcuRun2DInstruction& instruction)
{
    if (instruction.instruction.opcode == SxmOpcode::Transpose || instruction.instruction.opcode == SxmOpcode::LocalTransposeToStream)
        validate_sxm_transpose_icu_run_2d_instruction(instruction);
    else if (instruction.instruction.opcode == SxmOpcode::Permute || instruction.instruction.opcode == SxmOpcode::VectorRotate)
        validate_sxm_permute_icu_run_2d_instruction(instruction);
    else
        throw std::invalid_argument(
            "SXM RUN_2D supports only the physical transpose and permute queues");
}

} // namespace detail

namespace isa {

namespace sxm_run_2d_codec_detail {

// Version 0 retains the [3:2] word index. Wide Permute uses version 1 and
// [4:2] indices for up to eight words; SXM has no local operation in bit 4.
// Transpose keeps two words. Permute length is fixed for each hardware target.
template <typename Packet>
void initialize_headers(Packet& packet)
{
    static_assert(Packet::kWordCount <= 8);
    constexpr std::uint32_t version = Packet::kWordCount > 4 ? 1 : 0;
    for (std::size_t word = 0; word < Packet::kWordCount; ++word)
        packet.words[word].lanes[0] =
            static_cast<std::uint32_t>(IcuCommandOpcode::Extended)
            | (static_cast<std::uint32_t>(word) << 2)
            | (std::uint32_t {1} << 6) | (version << 7);
    packet.words[0].lanes[2] |= std::uint32_t {2} << 24;
}

template <typename Packet>
void validate_headers(const Packet& packet, const char* message)
{
    static_assert(Packet::kWordCount <= 8);
    constexpr std::uint32_t version = Packet::kWordCount > 4 ? 1 : 0;
    if (((packet.words[0].lanes[2] >> 24) & 0xfU) != 2U)
        throw std::logic_error(message);
    for (std::size_t word = 0; word < Packet::kWordCount; ++word) {
        const auto expected =
            static_cast<std::uint32_t>(IcuCommandOpcode::Extended)
            | (static_cast<std::uint32_t>(word) << 2)
            | (std::uint32_t {1} << 6) | (version << 7);
        if ((packet.words[word].lanes[0] & 0xffU) != expected)
            throw std::logic_error(message);
    }
}

template <typename Packet>
void encode_loop(Packet& packet, const SxmIcuRun2DInstruction& instruction)
{
    namespace codec = fu_3d_codec_detail;
    codec::write_unsigned(packet, 0, 24, instruction.loop.wait_cycle,
        "SXM RUN_2D wait_cycle exceeds 24 bits");
    for (std::size_t dimension = 0; dimension < 2; ++dimension) {
        codec::write_unsigned(packet, 24 + 16 * dimension, 16,
            instruction.loop.counts[dimension] - 1,
            "SXM RUN_2D count");
        codec::write_unsigned(packet, 56 + 24 * dimension, 24,
            instruction.loop.cycle_strides[dimension],
            "SXM RUN_2D cycle stride");
    }
}

template <typename Packet>
SxmIcuRun2DInstruction decode_loop(const Packet& packet,
    SxmInstruction instruction, std::size_t permuteMapStride = 0)
{
    namespace codec = fu_3d_codec_detail;
    auto result = SxmIcuRun2DInstruction::Run2D(
        0,
        {static_cast<std::size_t>(codec::read_unsigned(packet, 24, 16)) + 1,
            static_cast<std::size_t>(codec::read_unsigned(packet, 40, 16)) + 1},
        {static_cast<std::size_t>(codec::read_unsigned(packet, 56, 24)),
            static_cast<std::size_t>(codec::read_unsigned(packet, 80, 24))},
        std::move(instruction), permuteMapStride);
    result.loop.wait_cycle = static_cast<std::size_t>(
        codec::read_unsigned(packet, 0, 24));
    return result;
}

inline SxmInstruction::StreamList stream_range(
    std::size_t base, std::size_t count)
{
    auto result = SxmInstruction::StreamList{};
    result.reserve(count);
    for (std::size_t index = 0; index < count; ++index)
        result.push_back(SxmStreamId {base + index});
    return result;
}

} // namespace sxm_run_2d_codec_detail

struct EncodedSxmIcuRun2DWord {
    std::array<std::uint32_t, 3> lanes{};
};

struct EncodedSxmTransposeIcuRun2DPacket {
    static constexpr std::size_t kWordBits = 96;
    static constexpr std::size_t kWordCount = 2;
    static constexpr std::size_t kLanesPerWord = 3;
    static constexpr std::size_t kHeaderBits = 8;
    static constexpr std::size_t kPayloadBitsPerWord = 88;
    std::array<EncodedSxmIcuRun2DWord, kWordCount> words{};
};

struct EncodedSxmPermuteIcuRun2DPacket {
    static constexpr std::size_t kWordBits = 96;
    // Four subtype bits are removed from word zero's logical payload. Keep
    // the established four-word packet at 32 lanes; 64 lanes need six words.
    static constexpr std::size_t kRequiredWords =
        (SxmEncodingLayout::kUsedBits + 4 + 87) / 88;
    static constexpr bool kLegacyMapFits = kRequiredWords <= 8;
    // A larger geometry can still execute one- and two-word stream rotations.
    static constexpr std::size_t kWordCount = kLegacyMapFits
        ? std::max<std::size_t>(4, kRequiredWords) : EncodedSxmTransposeIcuRun2DPacket::kWordCount;
    static constexpr std::size_t kLanesPerWord = 3;
    static constexpr std::size_t kHeaderBits = 8;
    static constexpr std::size_t kPayloadBitsPerWord = 88;
    std::array<EncodedSxmIcuRun2DWord, kWordCount> words{};
};

static_assert(sizeof(EncodedSxmIcuRun2DWord) == 96 / 8);
static_assert(sizeof(EncodedSxmTransposeIcuRun2DPacket) == 2 * 96 / 8);
static_assert(sizeof(EncodedSxmPermuteIcuRun2DPacket)
    == EncodedSxmPermuteIcuRun2DPacket::kWordCount * 96 / 8);
static_assert(std::is_trivially_copyable_v<EncodedSxmTransposeIcuRun2DPacket>);
static_assert(std::is_trivially_copyable_v<EncodedSxmPermuteIcuRun2DPacket>);

// Both queues use the existing short ICU loop envelope. Only the active words
// enter i-MEM, including on targets with a wider legacy block-permute packet.
template <> inline constexpr bool supports_short_icu_packet<EncodedSxmTransposeIcuRun2DPacket> = true;
template <> inline constexpr bool supports_short_icu_packet<EncodedSxmPermuteIcuRun2DPacket> = true;
template <> constexpr std::size_t short_icu_tail_bits<EncodedSxmTransposeIcuRun2DPacket>() { return kSxmStreamOperandBits; }
template <> constexpr std::size_t short_icu_tail_bits<EncodedSxmPermuteIcuRun2DPacket>() { return kSxmStreamOperandBits; }

template <typename Packet>
Packet encode_sxm_stream_run(const SxmIcuRun2DInstruction& run)
{
    unsigned rank = 0;
    for (auto count : run.loop.counts) if (count > 1) ++rank;
    EncodedSxmTransposeIcuRun2DPacket small{};
    initialize_short_icu_packet(small, run.rotate_next_diagonal ? 1 : 0, rank);
    encode_short_icu_loop(small, run.loop, rank);
    const auto offset = short_icu_used_bits<Packet>(rank) - kSxmStreamOperandBits;
    fu_3d_codec_detail::write_unsigned(small, offset, kSxmStreamOperandBits,
        encode_sxm_stream_operand(run.instruction), "SXM stream operands");
    Packet packet{};
    std::copy(small.words.begin(), small.words.end(), packet.words.begin());
    return packet;
}

template <typename Packet>
SxmIcuRun2DInstruction decode_sxm_stream_run(const Packet& packet, SxmOpcode operation)
{
    EncodedSxmTransposeIcuRun2DPacket small{};
    std::copy_n(packet.words.begin(), small.words.size(), small.words.begin());
    const auto loop = decode_short_icu_loop(small);
    const auto rank = short_icu_rank(small.words[0]);
    const auto offset = short_icu_used_bits<Packet>(rank) - kSxmStreamOperandBits;
    namespace codec = fu_3d_codec_detail;
    const unsigned mode = (small.words[0].lanes[0] >> 4) & 3u;
    if (mode > 1 || (mode == 1 && operation != SxmOpcode::VectorRotate))
        throw std::logic_error("reserved SXM stream operation header");
    codec::require_reserved_zero(packet, offset+kSxmStreamOperandBits, "reserved SXM stream operation payload");
    auto instruction = decode_sxm_stream_operand(operation,
        codec::read_unsigned(small, offset, kSxmStreamOperandBits));
    SxmIcuRun2DInstruction run{loop, std::move(instruction), 0, mode == 1};
    ::ftlpu::detail::validate_sxm_icu_run_2d_instruction(run);
    return run;
}

inline EncodedSxmTransposeIcuRun2DPacket
encode_sxm_transpose_icu_run_2d_instruction(
    const SxmIcuRun2DInstruction& instruction)
{
    ::ftlpu::detail::validate_sxm_transpose_icu_run_2d_instruction(instruction);
    namespace codec = fu_3d_codec_detail;
    if (instruction.instruction.is_stream_operation()) return encode_sxm_stream_run<EncodedSxmTransposeIcuRun2DPacket>(instruction);
    EncodedSxmTransposeIcuRun2DPacket packet{};
    sxm_run_2d_codec_detail::initialize_headers(packet);
    sxm_run_2d_codec_detail::encode_loop(packet, instruction);
    codec::write_unsigned(packet, 104, 6,
        instruction.instruction.src_streams.front().stream,
        "SXM transpose source stream base");
    codec::write_unsigned(packet, 110, 6,
        instruction.instruction.dst_streams.front().stream,
        "SXM transpose destination stream base");
    const auto inputRow =
        instruction.instruction.input_row == SxmInstruction::kAllInputRows
        ? (instruction.instruction.dst_streams.size()==2 ? 15 : hw::kLanesPerTile) : instruction.instruction.input_row;
    codec::write_unsigned(packet, 116, 4, inputRow,
        "SXM transpose input row");
    return packet;
}

inline SxmIcuRun2DInstruction decode_sxm_transpose_icu_run_2d_instruction(
    const EncodedSxmTransposeIcuRun2DPacket& packet)
{
    namespace codec = fu_3d_codec_detail;
    if (short_icu_rank(packet.words[0]) >= 0) return decode_sxm_stream_run(packet, SxmOpcode::LocalTransposeToStream);
    sxm_run_2d_codec_detail::validate_headers(
        packet, "invalid SXM transpose RUN_2D packet header");
    codec::require_reserved_zero(
        packet, 120, "SXM transpose RUN_2D reserved field is non-zero");
    const auto inputRow = static_cast<std::size_t>(
        codec::read_unsigned(packet, 116, 4));
    const bool wide = inputRow == 15;
    if (inputRow > hw::kLanesPerTile && inputRow != SxmInstruction::kBroadcastInputRows && !wide)
        throw std::logic_error("encoded SXM transpose input row is invalid");
    const auto sourceCount = inputRow == hw::kLanesPerTile
        ? 2 * hw::kLanesPerTile : std::size_t {2};
    auto instruction = SxmInstruction::Transpose(
        sxm_run_2d_codec_detail::stream_range(
            static_cast<std::size_t>(codec::read_unsigned(packet, 104, 6)),
            sourceCount),
        sxm_run_2d_codec_detail::stream_range(
            static_cast<std::size_t>(codec::read_unsigned(packet, 110, 6)),
            wide ? 2 : 2 * hw::kLanesPerTile));
    instruction.input_row = inputRow == hw::kLanesPerTile || wide
        ? SxmInstruction::kAllInputRows : inputRow;
    auto result = sxm_run_2d_codec_detail::decode_loop(
        packet, std::move(instruction));
    ::ftlpu::detail::validate_sxm_transpose_icu_run_2d_instruction(result);
    return result;
}

inline EncodedSxmPermuteIcuRun2DPacket
encode_sxm_permute_icu_run_2d_instruction(
    const SxmIcuRun2DInstruction& instruction)
{
    ::ftlpu::detail::validate_sxm_permute_icu_run_2d_instruction(instruction);
    namespace codec = fu_3d_codec_detail;
    if (instruction.instruction.is_stream_operation()) return encode_sxm_stream_run<EncodedSxmPermuteIcuRun2DPacket>(instruction);
    if constexpr (!EncodedSxmPermuteIcuRun2DPacket::kLegacyMapFits)
        throw std::invalid_argument("legacy SXM permutation map exceeds the eight-word RUN format");
    EncodedSxmPermuteIcuRun2DPacket packet{};
    sxm_run_2d_codec_detail::initialize_headers(packet);
    sxm_run_2d_codec_detail::encode_loop(packet, instruction);
    codec::write_unsigned(packet, 104, 6,
        instruction.instruction.src_streams.front().stream,
        "SXM permute source stream base");
    codec::write_unsigned(packet, 110, 6,
        instruction.instruction.dst_streams.front().stream,
        "SXM permute destination stream base");
    for (std::size_t lane = 0; lane < SxmInstruction::kTotalLanes; ++lane)
        codec::write_unsigned(packet, SxmEncodingLayout::kMapOffset + lane * SxmEncodingLayout::kLaneBits,
            SxmEncodingLayout::kLaneBits,
            instruction.instruction.permute_map[lane],
            "SXM permute map source");
    const auto outputRow =
        instruction.instruction.output_row == SxmInstruction::kAllOutputRows
        ? hw::kLanesPerTile : instruction.instruction.output_row;
    const auto outputTile =
        instruction.instruction.output_tile == SxmInstruction::kAllOutputTiles
        ? hw::kTileRows : instruction.instruction.output_tile;
    codec::write_unsigned(packet, SxmEncodingLayout::kOutputRowOffset, 4, outputRow,
        "SXM permute output row");
    codec::write_unsigned(packet, SxmEncodingLayout::kOutputTileOffset, SxmEncodingLayout::kTileBits, outputTile,
        "SXM permute output tile");
    codec::write_unsigned(packet, SxmEncodingLayout::kStrideOffset, SxmEncodingLayout::kStrideBits,
        instruction.permute_map_stride / hw::kLanesPerTile,
        "SXM RUN_2D permute-map group stride");
    return packet;
}

inline SxmIcuRun2DInstruction decode_sxm_permute_icu_run_2d_instruction(
    const EncodedSxmPermuteIcuRun2DPacket& packet)
{
    namespace codec = fu_3d_codec_detail;
    if (short_icu_rank(packet.words[0]) >= 0) return decode_sxm_stream_run(packet, SxmOpcode::VectorRotate);
    if constexpr (!EncodedSxmPermuteIcuRun2DPacket::kLegacyMapFits)
        throw std::logic_error("legacy SXM permutation map exceeds the eight-word RUN format");
    sxm_run_2d_codec_detail::validate_headers(
        packet, "invalid SXM permute RUN_2D packet header");
    codec::require_reserved_zero(
        packet, SxmEncodingLayout::kUsedBits, "SXM permute RUN_2D reserved field is non-zero");
    auto map = SxmInstruction::PermuteMap{};
    for (std::size_t lane = 0; lane < map.size(); ++lane)
        map[lane] = static_cast<std::size_t>(
            codec::read_unsigned(packet, SxmEncodingLayout::kMapOffset + lane * SxmEncodingLayout::kLaneBits,
                SxmEncodingLayout::kLaneBits));
    auto instruction = SxmInstruction::Permute(
        sxm_run_2d_codec_detail::stream_range(
            static_cast<std::size_t>(codec::read_unsigned(packet, 104, 6)),
            2 * hw::kLanesPerTile),
        sxm_run_2d_codec_detail::stream_range(
            static_cast<std::size_t>(codec::read_unsigned(packet, 110, 6)),
            2 * hw::kLanesPerTile),
        map);
    const auto outputRow = static_cast<std::size_t>(
        codec::read_unsigned(packet, SxmEncodingLayout::kOutputRowOffset, 4));
    const auto outputTile = static_cast<std::size_t>(
        codec::read_unsigned(packet, SxmEncodingLayout::kOutputTileOffset, SxmEncodingLayout::kTileBits));
    if (outputRow > 15 || outputTile > hw::kTileRows)
        throw std::logic_error("encoded SXM permute output selector is invalid");
    instruction.output_row = outputRow == hw::kLanesPerTile
        ? SxmInstruction::kAllOutputRows : outputRow;
    instruction.output_tile = outputTile == hw::kTileRows
        ? SxmInstruction::kAllOutputTiles : outputTile;
    const auto mapStride = static_cast<std::size_t>(
        codec::read_unsigned(packet, SxmEncodingLayout::kStrideOffset, SxmEncodingLayout::kStrideBits)) * hw::kLanesPerTile;
    auto result = sxm_run_2d_codec_detail::decode_loop(
        packet, std::move(instruction), mapStride);
    ::ftlpu::detail::validate_sxm_permute_icu_run_2d_instruction(result);
    return result;
}

} // namespace isa
} // namespace ftlpu
