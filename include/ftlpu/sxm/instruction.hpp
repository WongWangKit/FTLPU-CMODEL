#pragma once

#include "ftlpu/core/hardware_params.hpp"

#include <array>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ftlpu {

enum class SxmOpcode {
    ShiftSelect,
    Distribute,
    Transpose,
    Permute,
    LocalTransposeToStream,
    VectorRotate,
};

enum class SxmShiftSource {
    Unshifted,
    NorthShifted,
    SouthShifted,
};

struct SxmStreamId {
    std::size_t stream{0};
};

inline bool operator==(SxmStreamId lhs, SxmStreamId rhs)
{
    return lhs.stream == rhs.stream;
}

inline bool operator!=(SxmStreamId lhs, SxmStreamId rhs)
{
    return !(lhs == rhs);
}

struct SxmInstruction {
    static constexpr std::size_t kZeroFill = static_cast<std::size_t>(-1);
    static constexpr std::size_t kAllOutputRows = static_cast<std::size_t>(-1);
    static constexpr std::size_t kAllInputRows = static_cast<std::size_t>(-1);
    // Select one byte-stream pair and fan it out to every transpose row.
    // Selector 8 retains the existing all-rows encoding; 9 is broadcast.
    static constexpr std::size_t kBroadcastInputRows = 9;
    // Selectors 9..15 emit row 0..6 and release the complete input block.
    // Row 7 already releases it; selector 8 remains all rows.
    static constexpr std::size_t kConsumeOutputRowBase = 9;
    static constexpr std::size_t kAllOutputTiles = static_cast<std::size_t>(-1);
    static constexpr std::size_t kTotalLanes = hw::kTileRows * hw::kLanesPerTile;

    using LaneMap = std::array<std::size_t, hw::kLanesPerTile>;
    using PermuteMap = std::array<std::size_t, kTotalLanes>;
    using StreamList = std::vector<SxmStreamId>;

    SxmOpcode opcode{SxmOpcode::ShiftSelect};
    SxmShiftSource shift_source{SxmShiftSource::Unshifted};
    std::size_t shift_distance{1};
    LaneMap lane_map{};
    PermuteMap permute_map{};
    std::size_t output_row{kAllOutputRows};
    std::size_t input_row{kAllInputRows};
    std::size_t output_tile{kAllOutputTiles};
    StreamList src_streams{};
    StreamList dst_streams{};

    bool is_stream_operation() const noexcept
    {
        return opcode == SxmOpcode::LocalTransposeToStream || opcode == SxmOpcode::VectorRotate;
    }

    // One byte stream or a consecutive low/high pair carrying a 16-bit element.
    static SxmInstruction StreamOperation(SxmOpcode operation, SxmStreamId src,
        SxmStreamId dst, std::size_t planes, std::size_t rotation = 0)
    {
        if ((operation != SxmOpcode::LocalTransposeToStream && operation != SxmOpcode::VectorRotate)
            || (planes != 1 && planes != 2) || rotation >= hw::kTileRows
            || (operation == SxmOpcode::LocalTransposeToStream && rotation != 0))
            throw std::invalid_argument("invalid SXM stream operation");
        for (auto base : {src.stream, dst.stream})
            if (base >= hw::kStreams || base % hw::kStreamsPerDirection + planes > hw::kStreamsPerDirection)
                throw std::invalid_argument("SXM stream range crosses direction boundary");
        SxmInstruction instruction{};
        instruction.opcode = operation;
        instruction.shift_distance = rotation;
        for (std::size_t p = 0; p < planes; ++p) {
            instruction.src_streams.push_back({src.stream+p});
            instruction.dst_streams.push_back({dst.stream+p});
        }
        return instruction;
    }

    bool is_fifo_transpose() const noexcept {
        if (opcode != SxmOpcode::Transpose || input_row != kAllInputRows ||
            output_row != kAllOutputRows || output_tile != kAllOutputTiles)
            return false;
        const auto is_pair = [](const StreamList& ports) {
            if (ports.size() != 2) return false;
            const auto lo = ports[0].stream, hi = ports[1].stream;
            return hi < hw::kStreams && lo < hw::kStreams && hi == lo + 1 &&
                   lo / hw::kStreamsPerDirection == hi / hw::kStreamsPerDirection;
        };
        return is_pair(src_streams) && is_pair(dst_streams);
    }

    void validate_stream_operation() const
    {
        if (src_streams.empty() || dst_streams.empty())
            throw std::invalid_argument("missing SXM stream");
        const auto expected = StreamOperation(opcode, src_streams.front(), dst_streams.front(),
            src_streams.size(), shift_distance);
        if (src_streams != expected.src_streams || dst_streams != expected.dst_streams)
            throw std::invalid_argument("SXM byte planes must be consecutive");
    }

    static SxmInstruction LocalTranspose(SxmStreamId src, SxmStreamId dst, std::size_t planes = 2)
    {
        return StreamOperation(SxmOpcode::LocalTransposeToStream, src, dst, planes);
    }

    static SxmInstruction VectorRotate(SxmStreamId src, SxmStreamId dst,
        std::size_t distance, std::size_t planes = 2)
    {
        return StreamOperation(SxmOpcode::VectorRotate, src, dst, planes, distance);
    }

    static SxmInstruction Distribute(SxmStreamId src, SxmStreamId dst, LaneMap map)
    {
        SxmInstruction instruction{};
        instruction.opcode = SxmOpcode::Distribute;
        instruction.lane_map = map;
        instruction.src_streams = {src};
        instruction.dst_streams = {dst};
        return instruction;
    }

    static SxmInstruction Transpose(StreamList srcs, StreamList dsts)
    {
        SxmInstruction instruction{};
        instruction.opcode = SxmOpcode::Transpose;
        instruction.src_streams = std::move(srcs);
        instruction.dst_streams = std::move(dsts);
        return instruction;
    }

    static SxmInstruction ShiftSelect(
        StreamList srcs,
        StreamList dsts,
        SxmShiftSource source,
        std::size_t distance = 1)
    {
        SxmInstruction instruction{};
        instruction.opcode = SxmOpcode::ShiftSelect;
        instruction.shift_source = source;
        instruction.shift_distance = distance;
        instruction.src_streams = std::move(srcs);
        instruction.dst_streams = std::move(dsts);
        return instruction;
    }

    static SxmInstruction Permute(
        StreamList srcs,
        StreamList dsts,
        PermuteMap map)
    {
        SxmInstruction instruction{};
        instruction.opcode = SxmOpcode::Permute;
        instruction.permute_map = map;
        instruction.src_streams = std::move(srcs);
        instruction.dst_streams = std::move(dsts);
        return instruction;
    }
};

} // namespace ftlpu
