#pragma once

#include "ftlpu/core/instruction_codec.hpp"
#include "ftlpu/core/port_config.hpp"
#include "ftlpu/mem/mem_array.hpp"

namespace ftlpu::rtl {

// Expose one bank of the array on raw pins. Wiring and byte packing live
// here. Storage, Gather, command propagation and execution belong to Bank.
class MemPort {
public:
    struct Stream {
        bool valid = false;
        std::uint64_t data = 0;
    };
    struct Event {
        bool valid = false;
        MemInstruction instruction{};
    };
    struct Response {
        bool valid = false, west = false;
        std::uint8_t stream = 0;
        std::uint64_t data = 0;
    };
    struct Outputs {
        std::vector<Event> executed;
        std::vector<Response> read;
        std::vector<bool> consume, fault;
        bool busy = false;
    };

    explicit MemPort(const Config& config = {})
        : tiles_(checked_tiles(config)), bank_(tiles_, config.mem_depth, 1) {}

    void reset() { bank_.reset_execution_state(); }
    void initialize(std::size_t tile, std::size_t row, std::uint64_t value)
    {
        bank_.sram.write_segment(tile, row, unpack(value));
    }
    std::uint64_t memory(std::size_t tile, std::size_t row) const
    {
        return pack(bank_.sram.read_segment(tile, row));
    }

    // The stand-alone caller is the sole address producer for this port.
    // Queue the row before issuing a Gather. The raw port has no retry FIFO.
    bool push_gather_address(std::size_t row, std::uint64_t tag = 0)
    {
        return bank_.push_gather_address(row, owner, tag);
    }

    Outputs tick(std::optional<std::uint32_t> raw = {},
                 const std::vector<Stream>& input = {})
    {
        Outputs out;
        out.executed.resize(tiles_);
        out.read.resize(tiles_);
        out.consume.resize(tiles_);
        out.fault.resize(tiles_);
        if (raw) {
            try {
                auto op = isa::decode_mem_instruction(*raw, bank_.sram.active_rows(), tiles_);
                if (op.opcode == MemOpcode::Gather) op.routing_owner = owner;
                if (op.opcode == MemOpcode::Scatter || !bank_.issue(0, op))
                    out.fault[0] = true;
            } catch (const std::logic_error&) {
                out.fault[0] = true;
            }
        }
        out.busy = bank_.busy();
        bank_.execute(
            [&](auto t, const MemInstruction& op) { out.executed[t] = {true, op}; },
            [&](auto t, const MemInstruction& op, const auto& bytes) {
                const auto id = op.stream_id();
                out.read[t] = {true, id.direction() == StreamDirection::West,
                               static_cast<std::uint8_t>(id.index()), pack(bytes)};
            },
            [&](auto t, const MemInstruction& op, auto store) {
                if (t < input.size() && input[t].valid) {
                    store(unpack(input[t].data));
                    out.consume[t] = !op.preserve_stream;
                } else if (!op.preserve_stream) {
                    out.fault[t] = true;
                }
            });
        bank_.advance();
        return out;
    }

private:
    static_assert(hw::kLanesPerTile == 8);
    static constexpr std::uint64_t owner = 1;

    static std::size_t checked_tiles(const Config& config)
    {
        config.validate();
        if (config.rows != 2 && config.rows != 4 && config.rows != 8)
            throw std::invalid_argument("MEM supports 2/4/8 Superlanes");
        return config.rows;
    }
    static StreamPayloadTileSegment unpack(std::uint64_t data)
    {
        StreamPayloadTileSegment bytes{};
        for (std::size_t i = 0; i < bytes.size(); ++i)
            bytes[i] = static_cast<std::uint8_t>(data >> (8 * i));
        return bytes;
    }
    static std::uint64_t pack(const StreamPayloadTileSegment& bytes)
    {
        std::uint64_t data = 0;
        for (std::size_t i = 0; i < bytes.size(); ++i)
            data |= std::uint64_t(bytes[i]) << (8 * i);
        return data;
    }

    std::size_t tiles_;
    MemArrayModel::Bank bank_;
};
} // namespace ftlpu::rtl
