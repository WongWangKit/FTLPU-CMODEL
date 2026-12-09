#pragma once
#include "ftlpu/core/instruction_codec.hpp"
#include <numeric>
#include <algorithm>

namespace ftlpu {
struct MemIcuWriteRead2DInstruction {
    std::size_t start_wait{0};
    std::array<std::size_t, 2> counts{1, 1};
    std::array<std::size_t, 2> write_cycle_strides{1, 1};
    std::array<std::size_t, 2> read_cycle_strides{1, 1};
    std::size_t read_start_offset{1};
    std::size_t base_address{0};
    std::array<std::int64_t, 2> address_strides{0, 0};
    std::size_t write_stream{0};
    std::size_t read_stream_base{0};
    std::int64_t read_stream_outer_stride{0};
};


namespace detail {
inline std::size_t mem_icu_write_read_2d_last_issue_cycle(
    const MemIcuWriteRead2DInstruction& instruction) noexcept
{
    const auto lastWrite = instruction.start_wait
        + (instruction.counts[0] - 1) * instruction.write_cycle_strides[0]
        + (instruction.counts[1] - 1) * instruction.write_cycle_strides[1];
    const auto lastRead = instruction.start_wait + instruction.read_start_offset
        + (instruction.counts[0] - 1) * instruction.read_cycle_strides[0]
        + (instruction.counts[1] - 1) * instruction.read_cycle_strides[1];
    return std::max(lastWrite, lastRead);
}

inline void validate_mem_icu_write_read_2d_instruction(
    const MemIcuWriteRead2DInstruction& instruction)
{
    constexpr auto cycleLimit = std::size_t {1} << 24;
    constexpr auto countLimit = std::size_t {1} << 16;
    if (instruction.start_wait >= cycleLimit
        || instruction.read_start_offset >= cycleLimit
        || instruction.base_address >= hw::kSramDepthRows)
        throw std::invalid_argument(
            "MEM WRITE_READ_2D wait, offset, or base is out of range");
    static_cast<void>(StreamId::from_packed(instruction.write_stream));
    static_cast<void>(StreamId::from_packed(instruction.read_stream_base));
    if (instruction.read_stream_outer_stride < -32
        || instruction.read_stream_outer_stride > 31)
        throw std::invalid_argument(
            "MEM WRITE_READ_2D read stream stride exceeds 6 bits");

    const auto validateSweep = [&](const std::array<std::size_t, 2>& strides) {
        for (std::size_t dim = 0; dim < 2; ++dim)
            if (instruction.counts[dim] == 0
                || instruction.counts[dim] > countLimit
                || strides[dim] == 0 || strides[dim] >= cycleLimit)
                throw std::invalid_argument(
                    "MEM WRITE_READ_2D count or cycle stride is out of range");
        const auto innerSpan = (instruction.counts[0] - 1) * strides[0];
        if (instruction.counts[1] > 1 && strides[1] <= innerSpan)
            throw std::invalid_argument(
                "MEM WRITE_READ_2D sweep overlaps its own issue cycles");
        return innerSpan + (instruction.counts[1] - 1) * strides[1];
    };
    const auto writeSpan = validateSweep(instruction.write_cycle_strides);
    const auto readSpan = validateSweep(instruction.read_cycle_strides);
    if (instruction.start_wait + writeSpan >= cycleLimit
        || instruction.start_wait + instruction.read_start_offset
                + readSpan >= cycleLimit)
        throw std::invalid_argument(
            "MEM WRITE_READ_2D relative cycle span exceeds 24 bits");

    // The same coordinate must have been written before it is read. Because
    // this difference is affine, its minimum occurs at a rectangle corner.
    auto minReadAfterWrite = static_cast<std::int64_t>(
        instruction.read_start_offset);
    for (std::size_t dim = 0; dim < 2; ++dim) {
        const auto difference = static_cast<std::int64_t>(
            instruction.read_cycle_strides[dim])
            - static_cast<std::int64_t>(
                instruction.write_cycle_strides[dim]);
        if (difference < 0)
            minReadAfterWrite +=
                static_cast<std::int64_t>(instruction.counts[dim] - 1)
                * difference;
    }
    if (minReadAfterWrite <= 0)
        throw std::invalid_argument(
            "MEM WRITE_READ_2D may read a coordinate before its write");

    const auto lastReadStream = static_cast<std::int64_t>(
        instruction.read_stream_base)
        + static_cast<std::int64_t>(instruction.counts[1] - 1)
            * instruction.read_stream_outer_stride;
    if (lastReadStream < 0
        || lastReadStream >= static_cast<std::int64_t>(hw::kStreams))
        throw std::invalid_argument(
            "MEM WRITE_READ_2D read stream induction is out of range");

    for (std::size_t dim = 0; dim < 2; ++dim)
        if (instruction.address_strides[dim] < -(std::int64_t {1} << 19)
            || instruction.address_strides[dim]
                >= (std::int64_t {1} << 19))
            throw std::invalid_argument(
                "MEM WRITE_READ_2D address stride exceeds 20 bits");
    for (std::size_t i : {std::size_t {0}, instruction.counts[0] - 1})
        for (std::size_t j : {std::size_t {0}, instruction.counts[1] - 1}) {
            const auto address = static_cast<std::int64_t>(
                instruction.base_address)
                + static_cast<std::int64_t>(i)
                    * instruction.address_strides[0]
                + static_cast<std::int64_t>(j)
                    * instruction.address_strides[1];
            if (address < 0
                || address >= static_cast<std::int64_t>(hw::kSramDepthRows))
                throw std::invalid_argument(
                    "MEM WRITE_READ_2D affine address exceeds bank rows");
        }

    // A compact conservative proof of no row overwrite: addresses are
    // injective over the rectangle. A future ISA may permit safe row reuse.
    const auto a = instruction.address_strides[0] < 0
        ? -instruction.address_strides[0]
        : instruction.address_strides[0];
    const auto b = instruction.address_strides[1] < 0
        ? -instruction.address_strides[1]
        : instruction.address_strides[1];
    if ((instruction.counts[0] > 1 && a == 0)
        || (instruction.counts[1] > 1 && b == 0))
        throw std::invalid_argument(
            "MEM WRITE_READ_2D row reuse is not statically proven safe");
    if (a != 0 && b != 0) {
        const auto divisor = std::gcd(a, b);
        if (b / divisor <= static_cast<std::int64_t>(
                instruction.counts[0] - 1)
            && a / divisor <= static_cast<std::int64_t>(
                instruction.counts[1] - 1))
            throw std::invalid_argument(
                "MEM WRITE_READ_2D row reuse is not statically proven safe");
    }

    // Either all writes finish before reads begin, or the two periodic
    // sweeps occupy disjoint residue classes. Both proofs avoid enumerating
    // a potentially 65536 x 65536 domain during packet decode.
    if (instruction.read_start_offset <= writeSpan) {
        std::size_t period = 0;
        for (std::size_t dim = 0; dim < 2; ++dim) {
            if (instruction.counts[dim] <= 1) continue;
            period = std::gcd(period,
                instruction.write_cycle_strides[dim]);
            period = std::gcd(period,
                instruction.read_cycle_strides[dim]);
        }
        if (period == 0
            || instruction.read_start_offset % period == 0)
            throw std::invalid_argument(
                "MEM WRITE_READ_2D single-port conflict is not statically excluded");
    }
}

inline MemInstruction expand_mem_icu_write_read_2d_instruction(
    const MemIcuWriteRead2DInstruction& instruction,
    std::size_t inner, std::size_t outer, bool read)
{
    const auto address = static_cast<std::size_t>(
        static_cast<std::int64_t>(instruction.base_address)
        + static_cast<std::int64_t>(inner)
            * instruction.address_strides[0]
        + static_cast<std::int64_t>(outer)
            * instruction.address_strides[1]);
    if (read)
        return MemInstruction::Read(address, static_cast<std::size_t>(
            static_cast<std::int64_t>(instruction.read_stream_base)
            + static_cast<std::int64_t>(outer)
                * instruction.read_stream_outer_stride));
    return MemInstruction::Write(address, instruction.write_stream);
}

} // namespace detail
} // namespace ftlpu
