#pragma once

#include "ftlpu/core/hardware_params.hpp"

#include <cstddef>
#include <stdexcept>
#include <vector>

namespace ftlpu {

// Keep the existing stream opcode values. The earlier opcodes are reserved.
enum class SxmOpcode {
    LocalTransposeToStream = 4,
    VectorRotate = 5,
    FifoTranspose = 6,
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
    using StreamList = std::vector<SxmStreamId>;

    SxmOpcode opcode{SxmOpcode::LocalTransposeToStream};
    std::size_t shift_distance{};
    StreamList src_streams{};
    StreamList dst_streams{};

    bool is_transpose() const noexcept
    {
        return opcode == SxmOpcode::LocalTransposeToStream || opcode == SxmOpcode::FifoTranspose;
    }

    bool is_stream_operation() const noexcept
    {
        return is_transpose() || opcode == SxmOpcode::VectorRotate;
    }

    // One byte stream or a consecutive low/high pair carrying a 16-bit element.
    static SxmInstruction StreamOperation(SxmOpcode operation, SxmStreamId src,
        SxmStreamId dst, std::size_t planes, std::size_t rotation = 0)
    {
        if ((operation != SxmOpcode::LocalTransposeToStream && operation != SxmOpcode::VectorRotate
             && operation != SxmOpcode::FifoTranspose)
            || (planes != 1 && planes != 2) || rotation >= hw::kTileRows
            || (operation == SxmOpcode::FifoTranspose && planes != 2)
            || (operation != SxmOpcode::VectorRotate && rotation != 0))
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

    static SxmInstruction FifoTranspose(SxmStreamId src, SxmStreamId dst)
    {
        return StreamOperation(SxmOpcode::FifoTranspose, src, dst, 2);
    }

    static SxmInstruction VectorRotate(SxmStreamId src, SxmStreamId dst,
        std::size_t distance, std::size_t planes = 2)
    {
        return StreamOperation(SxmOpcode::VectorRotate, src, dst, planes, distance);
    }
};

} // namespace ftlpu
