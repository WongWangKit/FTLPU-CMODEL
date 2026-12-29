#pragma once

#include "ftlpu/core/hardware_params.hpp"
#include "ftlpu/icu/instruction.hpp"
#include "ftlpu/mem/instruction.hpp"
#include "ftlpu/sxm/instruction.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace ftlpu {

namespace isa {

// FTLPU hardware ISA encoding for the modeled slice.
//
// MEM instruction word (32b):
//   [2:0] opcode, [8:3] stream, [14:9] map stream,
//   [15 + address_bits - 1:15] bank-local SRAM row address; remaining bits
//   through [29] are reserved. [30] selects three edges per Superlane hop.
//   [31] preserves a Write input for passive forwarding. The distributed ICU
//   queue identifies one of the slice's two single-port SRAM banks.
// ICU queue command 32b:
//   NOP    [1:0] opcode, [31:2] cycle count.
//   Repeat [1:0] opcode, [11:2] count, [19:12] interval,
//          [31:20] signed MEM address stride.
// SXM control (geometry-derived number of 32-bit words; 13 at 32 lanes):
//   header, 16 source selectors, 16 destination selectors, 8 lane-map
//   selectors, and one cross-tile permute selector per physical lane. The packet avoids
//   host-sized vector/index fields in the hardware-facing ISA.
using EncodedMemInstruction = std::uint64_t;
using EncodedIcuCommand = std::uint32_t;

struct EncodedIcuRepeat2D {
    std::array<std::uint32_t, 3> words{};
};


// Standalone stream encoding: operation tag and compact SR operand.
// Native ICU words use the 96-bit envelope in sxm/native_packet.hpp.
struct EncodedSxmInstruction {
    std::array<std::uint32_t, 2> words{};
};

enum class IcuCommandOpcode : std::uint8_t {
    Instruction = 0,
    Nop = 1,
    Repeat = 2,
    Extended = 3,
};

namespace detail {

inline std::uint32_t float_to_bits(float value)
{
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

inline float bits_to_float(std::uint32_t bits)
{
    float value = 0.0f;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

inline void require_unsigned_fit(std::uint64_t value, std::uint64_t max, const char* field)
{
    if (value > max) {
        throw std::out_of_range(field);
    }
}

inline void require_signed_fit(std::int64_t value, std::int64_t min, std::int64_t max, const char* field)
{
    if (value < min || value > max) {
        throw std::out_of_range(field);
    }
}

inline std::uint64_t low_bits(std::uint64_t word, unsigned shift, std::uint64_t mask)
{
    return (word >> shift) & mask;
}

inline void require_reserved_zero(std::uint64_t word, std::uint64_t used_mask, const char* instruction)
{
    if ((word & ~used_mask) != 0) {
        throw std::logic_error(instruction);
    }
}

} // namespace detail

// The port probe may select a different physical depth from the build profile.
inline std::uint64_t mem_row_mask(std::size_t depth)
{
    if (!depth || depth > 32768 || (depth & (depth - 1)))
        throw std::invalid_argument("invalid MEM instruction depth");
    return depth - 1;
}

inline EncodedMemInstruction encode_mem_instruction(
    const MemInstruction& instruction, std::size_t depth = hw::kSramDepthRows)
{
    constexpr std::uint64_t kOpcodeMask = 0x7;
    constexpr std::uint64_t kStreamMask = 0x3f;
    const auto kAddressMask = mem_row_mask(depth);

    detail::require_unsigned_fit(
        static_cast<std::uint64_t>(instruction.opcode),
        kOpcodeMask,
        "MEM opcode does not fit encoded instruction");
    detail::require_unsigned_fit(
        static_cast<std::uint64_t>(instruction.stream),
        kStreamMask,
        "MEM stream does not fit encoded instruction");
    detail::require_unsigned_fit(
        static_cast<std::uint64_t>(instruction.address),
        kAddressMask,
        "MEM row address does not fit encoded instruction");
    if (instruction.preserve_stream
        && instruction.opcode != MemOpcode::Write)
        throw std::logic_error(
            "only MEM Write can preserve its input stream");
    detail::require_unsigned_fit(
        static_cast<std::uint64_t>(instruction.map_stream),
        kStreamMask,
        "MEM map stream does not fit encoded instruction");
    return static_cast<std::uint64_t>(
        static_cast<std::uint64_t>(instruction.opcode)
        | (static_cast<std::uint64_t>(instruction.stream) << 3)
        | (static_cast<std::uint64_t>(instruction.map_stream) << 9)
        | (static_cast<std::uint64_t>(instruction.address) << 15)
        | (static_cast<std::uint64_t>(instruction.delay3) << 30)
        | (static_cast<std::uint64_t>(instruction.preserve_stream) << 31));
}

inline MemInstruction decode_mem_instruction(
    EncodedMemInstruction word, std::size_t depth = hw::kSramDepthRows,
    std::size_t tiles = hw::kTileRows)
{
    const auto address_mask = mem_row_mask(depth);
    const auto opcode = static_cast<MemOpcode>(detail::low_bits(word, 0, 0x7));
    const auto stream = static_cast<std::size_t>(detail::low_bits(word, 3, 0x3f));
    const auto address = static_cast<std::size_t>(
        detail::low_bits(word, 15, address_mask));
    const std::uint64_t kUsedMask = 0xc0007fffull | (address_mask << 15);
    detail::require_reserved_zero(word, kUsedMask, "encoded MEM instruction has non-zero reserved bits");
    const auto map_stream = static_cast<std::size_t>(detail::low_bits(word, 9, 0x3f));
    const bool preserve_stream = detail::low_bits(word, 31, 0x1) != 0;
    const bool delay3 = detail::low_bits(word, 30, 0x1) != 0;
    if (preserve_stream && opcode != MemOpcode::Write)
        throw std::logic_error(
            "only encoded MEM Write can preserve its input stream");
    switch (opcode) {
    case MemOpcode::Read:
        return MemInstruction::Read(address, stream).with_delay3(delay3);
    case MemOpcode::DiagonalRead:
    case MemOpcode::DiagonalWrite:
        check_diagonal_row_group(address, depth, tiles);
        return MemInstruction{opcode, address, stream, 0}.with_delay3(delay3);
    case MemOpcode::Write:
        return (preserve_stream
            ? MemInstruction::WriteTap(address, stream)
            : MemInstruction::Write(address, stream)).with_delay3(delay3);
    case MemOpcode::Gather:
        return MemInstruction::Gather(stream, map_stream).with_delay3(delay3);
    case MemOpcode::Scatter:
        return MemInstruction::Scatter(stream, map_stream).with_delay3(delay3);
    }
    throw std::logic_error("unknown encoded MEM opcode");
}

namespace detail {
inline void require_default_float(float value, const char* field)
{
    if (value != 1.0f) throw std::logic_error(field);
}

inline void require_zero_float(float value, const char* field)
{
    if (value != 0.0f) throw std::logic_error(field);
}

} // namespace detail

// T/P queue identity supplies the operation. The same compact operand bits
// are used in native Macro v1 templates and the standalone FU representation.
inline constexpr unsigned kSxmStreamOperandBits = 13 + hw::kSxmGroupStrideBits;
// Extended MEM opcode 2 is reserved in the native ISA. Inside a Macro
// template it introduces a 16-bit compact header (including the prefix).
inline constexpr unsigned kMemCompactEscape = 2;
inline MemInstruction decode_mem_compact_header(std::uint32_t header) {
    const auto opcode = (header >> 6) & 3u;
    const auto native = (opcode < 2 ? opcode : opcode + 3) |
        (((header >> 8) & 63u) << 3) | ((header >> 14) << 30);
    if ((header & 15u) != (1u | kMemCompactEscape << 1) ||
        (opcode < 2 && !(header & 0x4000u)) ||
        (opcode != 1 && (header & 0x8000u)))
        throw std::invalid_argument("invalid compact MEM template flags");
    return decode_mem_instruction(native);
}

inline std::uint32_t encode_sxm_stream_operand(const SxmInstruction& instruction)
{
    instruction.validate_stream_operation();
    return static_cast<std::uint32_t>(instruction.src_streams.front().stream
        | (instruction.dst_streams.front().stream << 6)
        | ((instruction.src_streams.size() - 1) << 12)
        // T never rotates. Selector 1 with two planes encodes the full FIFO matrix.
        | ((instruction.opcode == SxmOpcode::FifoTranspose ? 1u : instruction.shift_distance) << 13));
}

inline SxmInstruction decode_sxm_stream_operand(SxmOpcode operation, std::uint64_t bits)
{
    if (bits >> kSxmStreamOperandBits)
        throw std::logic_error("nonzero reserved SXM stream operand bits");
    if (operation == SxmOpcode::LocalTransposeToStream && (bits >> 12) == 3u)
        return SxmInstruction::FifoTranspose({static_cast<std::size_t>(bits & 63u)},
            {static_cast<std::size_t>((bits >> 6) & 63u)});
    return SxmInstruction::StreamOperation(operation, {static_cast<std::size_t>(bits & 63u)},
        {static_cast<std::size_t>((bits >> 6) & 63u)}, 1 + ((bits >> 12) & 1u), bits >> 13);
}

inline constexpr std::uint32_t kSxmTransposeTag = (30u << 6) | 2u;
inline constexpr std::uint32_t kSxmRotateTag = (30u << 6) | 3u;

inline EncodedSxmInstruction encode_sxm_instruction(const SxmInstruction& instruction)
{
    const auto tag = instruction.opcode == SxmOpcode::VectorRotate ? kSxmRotateTag : kSxmTransposeTag;
    return {{tag, encode_sxm_stream_operand(instruction)}};
}

inline SxmInstruction decode_sxm_instruction(const EncodedSxmInstruction& encoded)
{
    const auto tag = encoded.words[0];
    if (tag != kSxmTransposeTag && tag != kSxmRotateTag)
        throw std::invalid_argument("unsupported SXM instruction tag");
    return decode_sxm_stream_operand(tag == kSxmRotateTag ? SxmOpcode::VectorRotate
        : SxmOpcode::LocalTransposeToStream, encoded.words[1]);
}

inline EncodedIcuCommand encode_icu_nop(std::size_t cycles)
{
    constexpr std::uint64_t kCountMask = 0x3fffffffull;
    detail::require_unsigned_fit(cycles, kCountMask, "ICU NOP cycle count does not fit encoded command");
    return static_cast<std::uint32_t>(
        static_cast<std::uint64_t>(IcuCommandOpcode::Nop)
        | (static_cast<std::uint64_t>(cycles) << 2));
}

inline EncodedIcuCommand encode_icu_repeat(const IcuRepeat& repeat)
{
    constexpr std::uint64_t kCountMask = 0x3ffull;
    constexpr std::uint64_t kIntervalMask = 0xffull;
    constexpr auto kStrideMin = static_cast<std::int64_t>(-2048);
    constexpr auto kStrideMax = static_cast<std::int64_t>(2047);
    detail::require_unsigned_fit(repeat.count, kCountMask, "ICU Repeat count does not fit encoded command");
    detail::require_unsigned_fit(repeat.interval, kIntervalMask, "ICU Repeat interval does not fit encoded command");
    detail::require_signed_fit(
        repeat.address_stride,
        kStrideMin,
        kStrideMax,
        "ICU Repeat address stride does not fit encoded command");

    return static_cast<std::uint32_t>(
        static_cast<std::uint64_t>(IcuCommandOpcode::Repeat)
        | (static_cast<std::uint64_t>(repeat.count) << 2)
        | (static_cast<std::uint64_t>(repeat.interval) << 12)
        | (static_cast<std::uint64_t>(static_cast<std::uint16_t>(repeat.address_stride) & 0x0fffu) << 20));
}

inline EncodedIcuRepeat2D encode_icu_repeat_2d(const IcuRepeat2D& repeat)
{
    detail::require_unsigned_fit(repeat.inner_count, 0x3ff,
        "ICU Repeat2D inner count does not fit encoded command");
    detail::require_unsigned_fit(repeat.outer_count, 0x3ff,
        "ICU Repeat2D outer count does not fit encoded command");
    detail::require_unsigned_fit(repeat.inner_interval, 0xffff,
        "ICU Repeat2D inner interval does not fit encoded command");
    detail::require_unsigned_fit(repeat.outer_interval, 0xffff,
        "ICU Repeat2D outer interval does not fit encoded command");
    detail::require_signed_fit(repeat.inner_stride, -32768, 32767,
        "ICU Repeat2D inner stride does not fit encoded command");
    detail::require_signed_fit(repeat.outer_stride, -32768, 32767,
        "ICU Repeat2D outer stride does not fit encoded command");
    if (repeat.inner_count == 0 || repeat.outer_count == 0
        || repeat.inner_interval == 0 || repeat.outer_interval == 0
        || repeat.inner_count * repeat.outer_count <= 1
        || (repeat.outer_count > 1
            && repeat.outer_interval
                <= (repeat.inner_count - 1) * repeat.inner_interval)) {
        throw std::invalid_argument("ICU Repeat2D has an invalid iteration space");
    }

    EncodedIcuRepeat2D encoded;
    auto write = [&](std::size_t offset, std::size_t width,
                     std::uint64_t value) {
        for (std::size_t bit = 0; bit < width; ++bit) {
            if ((value & (std::uint64_t {1} << bit)) != 0)
                encoded.words[(offset + bit) / 32]
                    |= std::uint32_t {1} << ((offset + bit) % 32);
        }
    };
    write(0, 2, static_cast<std::uint64_t>(IcuCommandOpcode::Extended));
    write(2, 10, repeat.inner_count);
    write(12, 10, repeat.outer_count);
    write(22, 16, repeat.inner_interval);
    write(38, 16, repeat.outer_interval);
    write(54, 16, static_cast<std::uint16_t>(repeat.inner_stride));
    write(70, 16, static_cast<std::uint16_t>(repeat.outer_stride));
    write(86, 2, static_cast<std::uint8_t>(repeat.induction_target));
    write(88, 4, 1); // Extended-control subtype: Repeat2D.
    return encoded;
}

inline IcuCommandOpcode decode_icu_command_opcode(EncodedIcuCommand command)
{
    return static_cast<IcuCommandOpcode>(command & 0x3u);
}

inline std::size_t decode_icu_nop_cycles(EncodedIcuCommand command)
{
    if (decode_icu_command_opcode(command) != IcuCommandOpcode::Nop) {
        throw std::logic_error("encoded ICU command is not NOP");
    }
    return static_cast<std::size_t>((command >> 2) & 0x3fffffffull);
}

inline IcuRepeat decode_icu_repeat(EncodedIcuCommand command)
{
    if (decode_icu_command_opcode(command) != IcuCommandOpcode::Repeat) {
        throw std::logic_error("encoded ICU command is not Repeat");
    }
    auto stride = static_cast<std::int32_t>((command >> 20) & 0x0fffu);
    if ((stride & 0x800) != 0) {
        stride |= ~0x0fff;
    }
    return IcuRepeat {
        static_cast<std::size_t>((command >> 2) & 0x3ffull),
        static_cast<std::size_t>((command >> 12) & 0xffull),
        stride,
    };
}

inline IcuRepeat2D decode_icu_repeat_2d(const EncodedIcuRepeat2D& encoded)
{
    auto read = [&](std::size_t offset, std::size_t width) {
        std::uint64_t value = 0;
        for (std::size_t bit = 0; bit < width; ++bit) {
            if ((encoded.words[(offset + bit) / 32]
                    & (std::uint32_t {1} << ((offset + bit) % 32))) != 0)
                value |= std::uint64_t {1} << bit;
        }
        return value;
    };
    if (read(0, 2) != static_cast<std::uint8_t>(IcuCommandOpcode::Extended)
        || read(88, 4) != 1)
        throw std::logic_error("encoded ICU control is not Repeat2D");
    auto signed16 = [&](std::size_t offset) {
        return static_cast<std::int16_t>(read(offset, 16));
    };
    const auto repeat = IcuRepeat2D {
        static_cast<std::size_t>(read(2, 10)),
        static_cast<std::size_t>(read(22, 16)),
        signed16(54),
        static_cast<std::size_t>(read(12, 10)),
        static_cast<std::size_t>(read(38, 16)),
        signed16(70),
        static_cast<IcuInductionTarget>(read(86, 2)),
    };
    if (repeat.inner_count == 0 || repeat.outer_count == 0
        || repeat.inner_interval == 0 || repeat.outer_interval == 0
        || repeat.inner_count * repeat.outer_count <= 1
        || repeat.induction_target
            > IcuInductionTarget::MemAddress)
        throw std::logic_error("encoded ICU Repeat2D has invalid fields");
    return repeat;
}

} // namespace isa

} // namespace ftlpu
