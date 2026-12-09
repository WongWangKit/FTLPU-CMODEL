#pragma once

#include "ftlpu/core/hardware_params.hpp"
#include "ftlpu/core/stream.hpp"

#include <cstddef>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ftlpu {

enum class MemOpcode {
    Read = 0,
    Write = 1,
    // Opcode 2 was the retired dual-port ReadWrite instruction.
    Gather = 3,
    Scatter = 4,
    DiagonalRead = 5,
    DiagonalWrite = 6,
};

inline bool is_diagonal_mem_access(MemOpcode opcode)
{
    return opcode == MemOpcode::DiagonalRead || opcode == MemOpcode::DiagonalWrite;
}

inline void check_diagonal_row_group(std::size_t address)
{
    if (address >= hw::kSramDepthRows / hw::kTileRows * hw::kTileRows)
        throw std::out_of_range("MEM diagonal access requires a complete row group");
}

struct MemInstruction {
    MemOpcode opcode{MemOpcode::Read};
    // Bank-local SRAM row address, not a byte address. The target JSON sets
    // the valid range; the ICU queue selects the bank.
    std::size_t address{0};

    // Packed ISA selector retained for codec compatibility:
    //   0..31  = E0..E31
    //   32..63 = W0..W31
    // Architectural code should call stream_id()/map_stream_id().
    std::size_t stream{0};
    std::size_t map_stream{0};
    // A tap write observes the stream without suppressing passive forwarding.
    bool preserve_stream{false};
    // Control sideband, attached after ISA decode; never encoded in a FU word.
    std::uint64_t transport_generation{0};
    std::uint32_t transport_launch{0};
    // Local MEM pipeline state initialized at SL0, never encoded by the ICU.
    std::size_t diagonal_phase{0};
    // Routing sideband, attached after decode; never encoded in a FU word.
    std::uint64_t routing_owner{0}, routing_transfer{0};
    std::uint64_t expert_task_generation{0},expert_task_id{0};
    // Per-instruction vertical propagation: short=1 edge, long=3 edges.
    // SRAM response timing and the horizontal SR routes are independent.
    bool delay3{false};

    MemInstruction with_delay3(bool enabled = true) const
    {
        auto result = *this;
        result.delay3 = enabled;
        return result;
    }

    StreamId stream_id() const
    {
        return StreamId::from_packed(stream);
    }

    StreamId map_stream_id() const
    {
        return StreamId::from_packed(map_stream);
    }

    static MemInstruction Read(std::size_t address, StreamId stream)
    {
        return MemInstruction {MemOpcode::Read, address, stream.packed(), 0};
    }

    static MemInstruction Read(std::size_t address, std::size_t packed_stream)
    {
        return Read(address, StreamId::from_packed(packed_stream));
    }

    // The root address selects a phase within an aligned group of S rows.
    // Each following Superlane reads the next phase of the same group.
    static MemInstruction DiagonalRead(std::size_t address, StreamId stream)
    {
        check_diagonal_row_group(address);
        return MemInstruction {MemOpcode::DiagonalRead, address, stream.packed(), 0};
    }

    static MemInstruction DiagonalWrite(std::size_t address, StreamId stream)
    {
        check_diagonal_row_group(address);
        return MemInstruction {MemOpcode::DiagonalWrite, address, stream.packed(), 0};
    }

    static MemInstruction Write(std::size_t address, StreamId stream)
    {
        return MemInstruction {MemOpcode::Write, address, stream.packed(), 0};
    }

    static MemInstruction Write(std::size_t address, std::size_t packed_stream)
    {
        return Write(address, StreamId::from_packed(packed_stream));
    }

    static MemInstruction WriteTap(std::size_t address, StreamId stream)
    {
        auto instruction = Write(address, stream);
        instruction.preserve_stream = true;
        return instruction;
    }

    static MemInstruction WriteTap(
        std::size_t address, std::size_t packed_stream)
    {
        return WriteTap(address, StreamId::from_packed(packed_stream));
    }

    static MemInstruction Gather(StreamId stream, StreamId map_stream)
    {
        return MemInstruction {MemOpcode::Gather, 0, stream.packed(), map_stream.packed()};
    }

    static MemInstruction Gather(std::size_t packed_stream, std::size_t packed_map_stream)
    {
        return Gather(
            StreamId::from_packed(packed_stream),
            StreamId::from_packed(packed_map_stream));
    }

    static MemInstruction Scatter(StreamId stream, StreamId map_stream)
    {
        return MemInstruction {MemOpcode::Scatter, 0, stream.packed(), map_stream.packed()};
    }

    static MemInstruction Scatter(std::size_t packed_stream, std::size_t packed_map_stream)
    {
        return Scatter(
            StreamId::from_packed(packed_stream),
            StreamId::from_packed(packed_map_stream));
    }
};

template <typename T>
struct MemStreamWord {
    std::size_t stream{0};
    StreamWord<T> word{};

    StreamId stream_id() const
    {
        return StreamId::from_packed(stream);
    }
};

// Small generic scalar MEM helper retained for unit-level experimentation.
// The full 4x52 MEM functional-slice model is MemArrayModel in mem_array.hpp.
template <typename T>
class MemSlice {
public:
    MemSlice(std::vector<T> memory, std::size_t vector_length)
        : memory_(std::move(memory))
        , vector_length_(vector_length)
    {
        if (vector_length_ == 0) {
            throw std::invalid_argument("MemSlice vector length must be non-zero");
        }
    }

    void reset()
    {
        busy_ = false;
        address_ = 0;
        remaining_ = 0;
        stream_ = 0;
        output_.reset();
    }

    bool busy() const
    {
        return busy_;
    }

    const std::optional<MemStreamWord<T>>& output() const
    {
        return output_;
    }

    void issue(const MemInstruction& instruction)
    {
        if (busy_) {
            throw std::logic_error("MemSlice instruction issued while busy");
        }
        if (instruction.opcode != MemOpcode::Read) {
            throw std::logic_error("MemSlice currently implements Read only");
        }
        if (instruction.address > memory_.size()
            || vector_length_ > memory_.size() - instruction.address) {
            throw std::out_of_range("MemSlice Read range is outside memory");
        }

        address_ = instruction.address;
        remaining_ = vector_length_;
        stream_ = instruction.stream;
        busy_ = true;
        output_.reset();
    }

    void tick()
    {
        output_.reset();

        if (!busy_) {
            return;
        }

        output_ = MemStreamWord<T> {
            stream_,
            StreamWord<T> {
                memory_[address_],
                remaining_ == 1,
            },
        };

        ++address_;
        --remaining_;
        busy_ = remaining_ != 0;
    }

private:
    std::vector<T> memory_{};
    std::size_t vector_length_{0};
    bool busy_{false};
    std::size_t address_{0};
    std::size_t remaining_{0};
    std::size_t stream_{0};
    std::optional<MemStreamWord<T>> output_{};
};

} // namespace ftlpu
