#pragma once

#include "ftlpu/core/hardware_params.hpp"
#include "ftlpu/core/stream_fabric.hpp"
#include "ftlpu/core/stream_port.hpp"
#include "ftlpu/mem/instruction.hpp"
#include "ftlpu/mem/sram.hpp"
#include "ftlpu/icu/instruction.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <iomanip>
#include <limits>
#include <optional>
#include <ostream>
#include <string>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ftlpu {

// Maps the SR boundaries surrounding the groups of four MEM slices
// into arbitrary physical SR column IDs in a whole-chip StreamRegisterFabric.
class MemStreamPortMap {
public:
    using BoundaryColumns =
        std::array<std::size_t, hw::kMemBoundaryStreamRegisterColumns>;

    static MemStreamPortMap BetweenBoundaries()
    {
        BoundaryColumns columns{};
        for (std::size_t i = 0; i < columns.size(); ++i) {
            columns[i] = i;
        }
        return MemStreamPortMap(columns);
    }

    explicit MemStreamPortMap(BoundaryColumns columns)
        : columns_(std::move(columns))
    {
    }

    std::size_t input_column(
        std::size_t mem_slice,
        StreamDirection direction) const
    {
        const auto group = group_for(mem_slice);
        return direction == StreamDirection::East
            ? columns_[group]
            : columns_[group + 1];
    }

    std::size_t output_column(
        std::size_t mem_slice,
        StreamDirection direction) const
    {
        const auto group = group_for(mem_slice);
        return direction == StreamDirection::East
            ? columns_[group + 1]
            : columns_[group];
    }

    void validate_for(const StreamRegisterFabric& fabric) const
    {
        for (const auto column : columns_) {
            if (column >= fabric.column_count()) {
                throw std::out_of_range("MEM SR boundary maps outside stream-register fabric");
            }
        }
    }

private:
    static std::size_t group_for(std::size_t mem_slice)
    {
        if (mem_slice >= hw::kMemSliceColumns) {
            throw std::out_of_range("MEM slice is outside the configured hemisphere");
        }
        return mem_slice / hw::kMemSlicesPerGroup;
    }

    BoundaryColumns columns_{};
};

class MemArrayModel {
public:
    static constexpr std::uint64_t kResidentWeightOwner=UINT64_MAX-1;
    void begin_expert_output(std::uint64_t generation,std::uint64_t task) {
        expert_output_generation_=generation;expert_output_task_=task;expert_output_segments_=0;
    }
    std::uint64_t expert_output_segments(std::uint64_t generation,std::uint64_t task) const {
        return generation==expert_output_generation_ && task==expert_output_task_ ? expert_output_segments_ : 0;
    }
    using InstructionSlot = std::optional<MemInstruction>;

    // Both the fabric and the raw port drive this exact bank. Each channel
    // has one issue slot at SL0 and two relay slots per boundary. The fabric
    // services its read channel before write. A raw column has one channel.
    class Bank {
        // Phase-major storage keeps each executing channel's vertical wave
        // contiguous. The two relay planes remain distinct physical state.
        struct Address {
            std::size_t row;
            std::uint64_t owner, tag;
        };

    public:
        Bank() : Bank(hw::kTileRows, hw::kSramDepthRows, 2) {}
        Bank(std::size_t tiles, std::size_t depth, std::size_t channels)
            : sram(tiles, depth), tiles_(tiles), slots_(tiles * channels), stages_(3 * slots_),
              tile_mask_(tiles && tiles <= 64 && channels <= 2 ?
                         ~std::uint64_t{0} >> (64 - tiles) : 0) {}

        void reset_execution_state()
        {
            for (auto& stage : stages_) stage = {};
            in_flight_ = origin_ = phase_ = 0;
            rotating_ = use_events_;
            occupied_ = {};
            long_hops_ = false;
            addresses_.clear();
        }

        // The rotating and explicit relays implement the same clock edges.
        // Retain a selectable reference for differential checks, including
        // diagonal and delay3 trains. Never reinterpret a live register bank.
        void enable_events(bool enabled = true) {
            if (in_flight_) throw std::logic_error("change MEM event mode on a live bank");
            rotating_ = use_events_ = enabled;
        }

        const InstructionSlot& instruction(std::size_t channel, std::size_t tile) const
        {
            if (tile >= tiles_) throw std::out_of_range("MEM tile out of range");
            return phase_slot(channel * tiles_ + physical(tile));
        }

        template<class Predicate>
        bool busy(Predicate match) const
        {
            if (!in_flight_) return false;
            for (std::size_t i = 0; i < slots_; ++i)
                for (std::size_t phase = 0; phase < 3; ++phase) {
                    const auto& op = stages_[phase * slots_ + i];
                    if (op && match(*op)) return true;
                }
            return false;
        }

        bool busy() const { return in_flight_ != 0; }
        bool has_addresses() const { return !addresses_.empty(); }

        bool push_gather_address(std::size_t row, std::uint64_t owner, std::uint64_t tag)
        {
            if (!owner || row >= sram.active_rows())
                throw std::invalid_argument("invalid Gather address owner/range");
            if (addresses_.size() == hw::config::kMemGatherAddressDepth) return false;
            addresses_.push_back({row, owner, tag});
            return true;
        }

        // No address means the queue retains its Gather until a later edge.
        bool issue(std::size_t channel, MemInstruction instruction)
        {
            if (phase_slot(channel * tiles_ + origin_)) return false;
            if (is_diagonal_mem_access(instruction.opcode)) {
                check_diagonal_row_group(instruction.address, sram.active_rows(), tiles_);
                instruction.diagonal_phase = instruction.address % tiles_;
            }
            if (instruction.opcode == MemOpcode::Gather) {
                if (addresses_.empty()) return false;
                const auto& address = addresses_.front();
                if (instruction.routing_owner != address.owner)
                    throw std::logic_error("Gather address/instruction owner mismatch");
                instruction.address = address.row;
                instruction.routing_transfer = address.tag;
                addresses_.pop_front();
            }
            // A uniform wave has a fixed spacing between execute slots.
            // Mixed hops and diagonal addresses need the explicit edge
            // logic, including the illegal 3-to-1 transition check.
            if (!in_flight_) long_hops_ = instruction.delay3;
            if (rotating_ && (long_hops_ != instruction.delay3 ||
                              is_diagonal_mem_access(instruction.opcode)))
                materialize();
            stages_[phase_ * slots_ + channel * tiles_ + origin_] = instruction;
            if (rotating_ && tile_mask_) occupied_[phase_][channel] |= 1;
            ++in_flight_;
            return true;
        }

        // Port-specific callbacks move bytes to/from the SR fabric or the
        // raw pins. A missing tap input leaves its SRAM segment unchanged.
        template<class Trace, class Read, class Write>
        void execute(Trace trace, Read read, Write write)
        {
            if (!in_flight_) return;
            const auto visit = [&](std::size_t tile, const MemInstruction& op) {
                trace(tile, op);
                switch (op.opcode) {
                case MemOpcode::Read:
                case MemOpcode::DiagonalRead:
                case MemOpcode::Gather:
                    read(tile, op, sram.read_segment(tile, op.address));
                    break;
                case MemOpcode::Write:
                case MemOpcode::DiagonalWrite:
                    write(tile, op, [&](const StreamPayloadTileSegment& bytes) {
                        sram.write_segment(tile, op.address, bytes);
                    });
                    break;
                case MemOpcode::Scatter:
                    throw std::logic_error("lane-wise Scatter is not implemented");
                }
            };
            const auto* wave = stages_.data() + phase_ * slots_;
            for (std::size_t base = 0, channel = 0; base < slots_;
                 base += tiles_, ++channel) {
                if (rotating_ && tile_mask_) {
                    // A live wave need not be dense (e.g. repeat with II>1).
                    // Visit the original channel/SL order, never the ring order.
                    auto mask = occupied_[phase_][channel];
                    while (mask) {
                        const auto tile = std::countr_zero(mask);
                        visit(tile, *wave[base + physical(tile)]);
                        mask &= mask - 1;
                    }
                } else {
                    for (std::size_t tile = 0; tile < tiles_; ++tile) {
                        const auto& op = wave[base + physical(tile)];
                        if (op) visit(tile, *op);
                    }
                }
            }
        }

        void advance()
        {
            if (!in_flight_) return;
            if (rotating_) {
                const auto tail = origin_ ? origin_ - 1 : tiles_ - 1;
                for (std::size_t i = tail; i < slots_; i += tiles_) {
                    auto& last = stages_[phase_ * slots_ + i];
                    in_flight_ -= last.has_value();
                    last.reset();
                }
                // Each phase visits one SL per *visit* to that phase. In
                // delay3 mode the next two edges use their own masks.
                if (tile_mask_) {
                    auto& live = occupied_[phase_];
                    live[0] = (live[0] << 1) & tile_mask_;
                    live[1] = (live[1] << 1) & tile_mask_;
                }
                // The linear order is SL0, d1, d2, SL1, d1, d2, ...
                // In a long train one edge rotates one slot, not one SL.
                // Two unused positions after the last SL stay empty.
                if (!in_flight_) origin_ = phase_ = 0;
                else if (phase_) --phase_;
                else {
                    origin_ = tail;
                    phase_ = long_hops_ ? 2 : 0;
                }
                return;
            }
            // An issued op occupies exactly one of execute/d1/d2 until it
            // exits the last tile. Gather addresses are separate state.
            std::size_t retired = 0;
            for (std::size_t base = 0; base < slots_; base += tiles_) {
                retired += stages_[base + tiles_ - 1].has_value();
                for (std::size_t t = tiles_ - 1; t > 0; --t) {
                    auto& execute = stages_[base + t];
                    auto& d1 = stages_[slots_ + base + t];
                    auto& d2 = stages_[2 * slots_ + base + t];
                    auto incoming = stages_[base + t - 1];
                    if (incoming && !incoming->delay3 && (d1 || d2))
                        throw StaticScheduleError("unsafe MEM 3-to-1 schedule: pending long instruction");
                    // Only crossings advance the phase, never relay cycles.
                    if (incoming && is_diagonal_mem_access(incoming->opcode)) {
                        if (++incoming->diagonal_phase == tiles_) {
                            incoming->diagonal_phase = 0;
                            incoming->address -= tiles_ - 1;
                        } else {
                            ++incoming->address;
                        }
                    }
                    execute = d2;
                    d2 = d1;
                    d1.reset();
                    if (incoming) {
                        if (incoming->delay3) d1 = incoming;
                        else execute = incoming;
                    }
                }
                stages_[base].reset();
            }
            in_flight_ -= retired;
            if (!in_flight_) rotating_ = use_events_;
        }

        Sram sram;

    private:
        std::size_t physical(std::size_t tile) const {
            auto index = tile + origin_;
            return index < tiles_ ? index : index - tiles_;
        }
        const InstructionSlot& phase_slot(std::size_t index) const {
            if (index >= slots_) throw std::out_of_range("MEM channel out of range");
            return stages_[phase_ * slots_ + index];
        }
        // Re-establish stage-local execute/d1/d2 on a change in hop mode.
        // After aligning the head tile, each missing relay is either in the
        // same tile or its predecessor. Descending order preserves both.
        void materialize()
        {
            for (std::size_t base = 0; base < slots_; base += tiles_) {
                if (origin_) {
                    for (unsigned p = 0; p < 3; ++p) {
                        auto first = stages_.begin() + p * slots_ + base;
                        std::rotate(first, first + origin_, first + tiles_);
                    }
                }
                if (long_hops_) {
                    for (std::size_t t = tiles_; t--;) {
                        const auto read = [&](unsigned delay) -> InstructionSlot {
                            if (!t && delay) return {};
                            const auto offset = 3*t + phase_ - delay;
                            return stages_[(offset%3)*slots_ + base + offset/3];
                        };
                        const auto execute = read(0), d1 = read(2), d2 = read(1);
                        stages_[base + t] = execute;
                        stages_[slots_ + base + t] = d1;
                        stages_[2 * slots_ + base + t] = d2;
                    }
                }
            }
            origin_ = phase_ = 0;
            occupied_ = {};
            rotating_ = false;
        }
        std::size_t tiles_, origin_{}, phase_{};
        bool long_hops_{};
        bool use_events_{true}, rotating_{true};
        std::size_t slots_;
        std::vector<InstructionSlot> stages_;
        std::uint64_t tile_mask_{};
        std::array<std::array<std::uint64_t, 2>, 3> occupied_{};
        std::size_t in_flight_{};
        std::deque<Address> addresses_;
    };

    enum class MissingStreamPolicy {
        Error,
        ZeroFill,
    };

    // Main preserves upstream schedules. RegisteredR1 samples at A and stages
    // that immutable response at the next evaluate(), for fabric commit B.
    enum class ReadTiming { Main, RegisteredR1 };

    struct MemTransfer {
        enum class Kind {
            StoreStreamToSram,
            LoadSramToStream,
        };

        Kind kind{Kind::StoreStreamToSram};
        std::size_t mem_slice{0};
        std::size_t bank{0};
        std::size_t tile{0};
        std::size_t sr_column{0};
        StreamId stream{StreamId::East(0)};
        std::size_t address{0};
        std::uint64_t vector_tag{0};
        StreamPayloadTileSegment bytes{};
    };

    struct InstructionTrace {
        std::size_t mem_slice{0};
        std::size_t bank{0};
        std::size_t tile{0};
        MemInstruction instruction{};
    };

    explicit MemArrayModel(
        MemStreamPortMap ports = MemStreamPortMap::BetweenBoundaries(),
        MissingStreamPolicy missing_stream_policy = MissingStreamPolicy::Error,
        ReadTiming read_timing = ReadTiming::Main)
        : ports_(std::move(ports))
        , missing_stream_policy_(missing_stream_policy)
        , read_timing_(read_timing)
    {
    }

    void reset()
    {
        reset_execution_state();
        for (auto& slice : banks_)
            for (auto& bank : slice) bank.sram.clear();
    }

    void enable_bank_events() {
        if (!idle()) throw std::logic_error("enable MEM events on a drained array");
        bank_events_ = true;
    }

    void advance_empty(std::size_t n) {
        if (!bank_events_ || !idle()) throw std::logic_error("cannot skip live MEM");
        cycle_ += n;
        compute_cycle_ += n;
        staged_read_responses_.clear();
        consumed_mem_.clear();
        last_transport_commit_segments_ = 0;
    }

    void reset_execution_state()
    {
        cycle_ = 0;
        compute_cycle_ = 0;
        live_banks_.fill(0);
        for (auto& slice : instruction_queues_) {
            for (auto& bank : slice)
                for (auto& queue : bank) queue.clear();
        }
        for (auto& slice : banks_)
            for (auto& bank : slice) bank.reset_execution_state();
        executed_mem_.clear();
        executed_instructions_.clear();
        transport_commits_.clear();
        transport_hint_ = {};
        read_responses_.clear();
        staged_read_responses_.clear();
        consumed_mem_.clear();
        pending_compute_read_ = false;
        pending_transport_read_ = false;
        last_transport_commit_segments_ = 0;
        expert_output_generation_=expert_output_task_=expert_output_segments_=0;
        control_pending_.reset(); control_response_.reset(); routing_commits_.clear();
        for(auto& s:routing_owners_)s.fill(0);
    }

    void set_sram_depth_rows(std::size_t rows)
    {
        for (auto& slice : banks_)
            for (auto& bank : slice) bank.sram.set_active_rows(rows);
    }

    std::size_t cycle() const noexcept
    {
        return cycle_;
    }

    const MemStreamPortMap& ports() const noexcept
    {
        return ports_;
    }

    bool idle() const noexcept
    {
        if (has_pending_read_responses()) return false;
        if(control_pending_ || control_response_) return false;
        if (bank_events_)
            return std::none_of(live_banks_.begin(), live_banks_.end(), [](auto bits) { return bits != 0; });
        for (const auto& slice : instruction_queues_)
            for (const auto& bank : slice)
                for (const auto& queue : bank)
                    if (!queue.empty()) return false;
        for (const auto& slice : banks_)
            for (const auto& bank : slice)
                if (bank.busy() || bank.has_addresses()) return false;
        return true;
    }

    bool compute_idle(std::uint64_t ignored_routing_owner = 0) const noexcept
    {
        if (pending_compute_read_) return false;
        const auto busy = [ignored_routing_owner](const MemInstruction& instruction) {
            return !instruction.transport_generation &&
                (!ignored_routing_owner || instruction.routing_owner != ignored_routing_owner);
        };
        if (bank_events_) return live_banks_idle(busy);
        for (const auto& slice : banks_)
            for (const auto& bank : slice)
                if (bank.busy(busy)) return false;
        for (const auto& slice : instruction_queues_)
            for (const auto& bank : slice)
                for (const auto& queue : bank)
                    for (const auto& instruction : queue)
                        if (busy(instruction)) return false;

        return true;
    }

    bool transport_idle() const noexcept
    {
        if (pending_transport_read_) return false;
        if (bank_events_) return live_banks_idle([](const auto& i) { return i.transport_generation != 0; });
        for (const auto& slice : banks_)
            for (const auto& bank : slice)
                if (bank.busy([](const auto& i) { return i.transport_generation != 0; })) return false;
        for (const auto& slice : instruction_queues_)
            for (const auto& bank : slice)
                for (const auto& queue : bank)
                    for (const auto& instruction : queue)
                        if (instruction.transport_generation) return false;

        return true;
    }

    // Launch IDs belong to a program. Only a drained program switch may
    // retire their ownership, independently of SRAM contents and time.
    void reset_program_transport_commits()
    {
        if (!idle()) throw std::logic_error("MEM program has not drained");
        transport_commits_.clear();
        transport_hint_ = {};
    }

    void configure_transport_commit(std::uint64_t generation, std::uint32_t launch,
        std::size_t slice, std::size_t bank, std::size_t vectors)
    {
        check_mem_slice(slice); check_bank(bank);
        if (!generation || !launch || !vectors || transport_commits_.size() >= 65535
            || vectors > std::numeric_limits<std::uint64_t>::max() / hw::kTileRows)
            throw std::invalid_argument("invalid or oversized MEM commit scoreboard");
        for (const auto& s : transport_commits_)
            if (s.launch == launch && s.slice == slice && s.bank == bank)
                throw std::invalid_argument("duplicate MEM commit scoreboard owner");
        transport_commits_.push_back({generation, launch, slice, bank,
            static_cast<std::uint64_t>(vectors) * hw::kTileRows, 0});
    }

    std::uint64_t transport_committed_segments(std::uint64_t generation,
        std::uint32_t launch, std::size_t slice, std::size_t bank) const
    {
        for (const auto& s : transport_commits_)
            if (s.generation == generation && s.launch == launch
                && s.slice == slice && s.bank == bank) return s.committed;
        throw std::invalid_argument("unregistered MEM commit scoreboard owner");
    }

    // Physical SRAM writes, independent of optional debug trace capture.
    std::size_t last_transport_commit_segments() const noexcept
    {
        return last_transport_commit_segments_;
    }

    void enqueue_instruction(std::size_t mem_slice, MemInstruction instruction)
    {
        enqueue_instruction(mem_slice, 0, std::move(instruction));
    }

    void enqueue_instruction(
        std::size_t mem_slice,
        std::size_t bank,
        MemInstruction instruction)
    {
        check_mem_slice(mem_slice);
        check_bank(bank);
        if (is_diagonal_mem_access(instruction.opcode)) {
            check_diagonal_row_group(instruction.address, banks_[mem_slice][bank].sram.active_rows());
        }
        const std::size_t port = instruction.opcode == MemOpcode::Write
            || instruction.opcode == MemOpcode::DiagonalWrite
            || instruction.opcode == MemOpcode::Scatter ? 1 : 0;
        const bool resident_read=routing_owners_[mem_slice][bank]==kResidentWeightOwner && instruction.opcode==MemOpcode::Read;
        if(routing_owners_[mem_slice][bank] && instruction.routing_owner!=routing_owners_[mem_slice][bank] && !resident_read)
            throw StaticScheduleError("MEM issue conflicts with routing bank ownership; wait at a drained boundary");
        instruction_queues_[mem_slice][bank][port].push_back(
            std::move(instruction));
        const auto id = mem_slice * hw::kMemBanksPerSlice + bank;
        live_banks_[id / 64] |= std::uint64_t{1} << (id % 64);
    }

    void set_sram_byte(
        std::size_t mem_slice,
        std::size_t row,
        std::size_t byte_offset,
        std::uint8_t value)
    {
        set_sram_byte(mem_slice, 0, row, byte_offset, value);
    }

    void set_sram_byte(
        std::size_t mem_slice,
        std::size_t bank,
        std::size_t row,
        std::size_t byte_offset,
        std::uint8_t value)
    {
        check_mem_slice(mem_slice);
        check_bank(bank);
        banks_[mem_slice][bank].sram.set_byte(row, byte_offset, value);
    }

    std::uint8_t sram_byte(
        std::size_t mem_slice,
        std::size_t row,
        std::size_t byte_offset) const
    {
        return sram_byte(mem_slice, 0, row, byte_offset);
    }

    std::uint8_t sram_byte(
        std::size_t mem_slice,
        std::size_t bank,
        std::size_t row,
        std::size_t byte_offset) const
    {
        check_mem_slice(mem_slice);
        check_bank(bank);
        return banks_[mem_slice][bank].sram.byte(row, byte_offset);
    }

    void set_sram_lane_byte(
        std::size_t mem_slice,
        std::size_t tile,
        std::size_t row,
        std::size_t lane,
        std::uint8_t value)
    {
        set_sram_lane_byte(mem_slice, 0, tile, row, lane, value);
    }

    void set_sram_lane_byte(
        std::size_t mem_slice,
        std::size_t bank,
        std::size_t tile,
        std::size_t row,
        std::size_t lane,
        std::uint8_t value)
    {
        check_tile(tile);
        check_lane(lane);
        set_sram_byte(
            mem_slice, bank, row,
            tile * hw::kLanesPerTile + lane, value);
    }

    std::uint8_t sram_lane_byte(
        std::size_t mem_slice,
        std::size_t tile,
        std::size_t row,
        std::size_t lane) const
    {
        return sram_lane_byte(mem_slice, 0, tile, row, lane);
    }

    std::uint8_t sram_lane_byte(
        std::size_t mem_slice,
        std::size_t bank,
        std::size_t tile,
        std::size_t row,
        std::size_t lane) const
    {
        check_tile(tile);
        check_lane(lane);
        return sram_byte(
            mem_slice, bank, row,
            tile * hw::kLanesPerTile + lane);
    }

    const InstructionSlot& instruction_at(std::size_t mem_slice, std::size_t tile) const
    {
        return instruction_at(mem_slice, 0, tile);
    }

    const InstructionSlot& instruction_at(
        std::size_t mem_slice,
        std::size_t bank,
        std::size_t tile) const
    {
        check_mem_slice(mem_slice);
        check_bank(bank);
        check_tile(tile);
        const auto& column = banks_[mem_slice][bank];
        const auto& read = column.instruction(0, tile);
        return read ? read : column.instruction(1, tile);
    }

    const std::vector<MemTransfer>& executed_transfers() const noexcept
    {
        return executed_mem_;
    }

    const std::vector<InstructionTrace>& executed_instructions() const noexcept
    {
        return executed_instructions_;
    }

    ReadTiming read_timing() const noexcept { return read_timing_; }

    // RegisteredR1 outputs after the most recent sampling edge A. These
    // snapshots are independent of trace capture and are staged at the next
    // evaluate(), for the owning fabric's edge B commit. No SRAM re-read.
    // Main mode has no pending response queue; both response views stay empty.
    const std::vector<MemTransfer>& read_responses() const noexcept
    {
        return read_responses_;
    }

    // Observation of the old registered outputs used by this evaluate().
    // This is not an additional response pipeline stage.
    const std::vector<MemTransfer>& staged_read_responses() const noexcept
    {
        return staged_read_responses_;
    }

    const std::vector<MemTransfer>& consumed_transfers() const noexcept
    {
        return consumed_mem_;
    }

    bool has_pending_read_responses() const noexcept
    {
        return !read_responses_.empty();
    }

    struct ControlResponse { StreamPayloadTileSegment bytes{}; };
    struct ControlTrace {std::size_t slice{},bank{},tile{},row{};bool write{};StreamPayloadTileSegment bytes{};};
    const std::optional<ControlTrace>& last_control_transfer() const {return last_control_trace_;}
    bool routing_bank_idle(std::size_t slice,std::size_t bank) const {
        check_mem_slice(slice);check_bank(bank);
        for(const auto& q:instruction_queues_[slice][bank])if(!q.empty())return false;
        if (banks_[slice][bank].busy()) return false;
        return !control_pending_ || control_pending_->slice!=slice || control_pending_->bank!=bank;
    }
    bool routing_bank_owned(std::size_t slice,std::size_t bank) const {check_mem_slice(slice);check_bank(bank);return routing_owners_[slice][bank]!=0 && routing_owners_[slice][bank]!=kResidentWeightOwner;}
    void retain_weight_bank(std::size_t slice,std::size_t bank,std::uint64_t owner) {
        if(routing_owners_[slice][bank]!=owner || !routing_bank_idle(slice,bank))throw std::logic_error("retain undrained weight bank");
        routing_owners_[slice][bank]=kResidentWeightOwner;
    }
    void release_weight_bank(std::size_t slice,std::size_t bank) {
        if(routing_owners_[slice][bank]!=kResidentWeightOwner || !routing_bank_idle(slice,bank))throw std::logic_error("release active weight readers");
        routing_owners_[slice][bank]=0;
    }
    bool routing_bank_available(std::size_t slice,std::size_t bank) const {
        check_mem_slice(slice);check_bank(bank);
        return !routing_owners_[slice][bank] && routing_bank_idle(slice,bank);
    }
    bool acquire_routing_bank(std::size_t slice,std::size_t bank,std::uint64_t owner) {
        check_mem_slice(slice);check_bank(bank);
        if(!owner)throw std::invalid_argument("routing owner is zero");
        if(routing_owners_[slice][bank])return routing_owners_[slice][bank]==owner;
        if(!routing_bank_idle(slice,bank))return false;
        routing_owners_[slice][bank]=owner;return true;
    }
    void release_routing_bank(std::size_t slice,std::size_t bank,std::uint64_t owner) {
        if(routing_owners_[slice][bank]!=owner || !routing_bank_idle(slice,bank) || banks_[slice][bank].has_addresses())
            throw std::logic_error("routing bank released before drain");
        routing_owners_[slice][bank]=0;
    }
    // One finite control request/response slot. A request uses the existing
    // single-port bank and accesses one physical tile segment, not a tensor.
    bool issue_control(std::size_t slice,std::size_t bank,std::size_t tile,std::size_t row,
        std::uint64_t owner,bool write,StreamPayloadTileSegment bytes,std::size_t latency) {
        check_mem_slice(slice);check_bank(bank);check_tile(tile);
        if(!owner || routing_owners_[slice][bank]!=owner || !latency)throw std::logic_error("control request without bank ownership");
        if(row>=banks_[slice][bank].sram.active_rows())throw std::out_of_range("routing control SRAM row");
        if(control_pending_ || control_response_ || !routing_bank_idle(slice,bank))return false;
        control_pending_=ControlPending{slice,bank,tile,row,latency,write,bytes};return true;
    }
    std::optional<ControlResponse> take_control_response() {
        auto r=control_response_;control_response_.reset();return r;
    }
    bool push_gather_address(std::size_t slice,std::size_t bank,std::size_t row,
        std::uint64_t owner,std::uint64_t tag) {
        check_mem_slice(slice);check_bank(bank);
        if (routing_owners_[slice][bank] != owner)
            throw std::invalid_argument("invalid Gather address owner");
        if (!banks_[slice][bank].push_gather_address(row, owner, tag)) return false;
        const auto id = slice * hw::kMemBanksPerSlice + bank;
        live_banks_[id / 64] |= std::uint64_t{1} << (id % 64);
        return true;
    }
    std::size_t routing_commit_count(std::uint64_t owner,std::uint64_t tag) const {
        for(const auto& c:routing_commits_)if(c.owner==owner && c.tag==tag)return c.count;return 0;
    }
    void retire_routing_commit(std::uint64_t owner,std::uint64_t tag) {
        std::erase_if(routing_commits_,[&](const auto& c){return c.owner==owner && c.tag==tag;});
    }

    // Evaluate one MEM cycle against the current SR state.  This method never
    // propagates or commits the SR fabric: the owning system performs one
    // global fabric commit after all functional slices have evaluated. Main
    // stages reads immediately, preserving upstream timing. RegisteredR1 first
    // stages the PRE-edge response, then samples this edge's reads. Writes
    // consume this cycle's current in both modes.
    void evaluate(StreamRegisterFabric& fabric, bool capture_trace = true)
    {
        ports_.validate_for(fabric);
        if (!fabric.cycle_open()) {
            throw std::logic_error("MemArrayModel::evaluate requires an open SR cycle");
        }

        if (bank_events_ && !capture_trace && idle()) {
            executed_mem_.clear();
            executed_instructions_.clear();
            last_control_trace_.reset();
            capture_trace_ = false;
            advance_empty(1);
            return;
        }

        executed_mem_.clear();
        executed_instructions_.clear();
        last_transport_commit_segments_ = 0;
        consumed_mem_.clear();
        staged_read_responses_.swap(read_responses_);
        read_responses_.clear();
        pending_compute_read_ = false;
        pending_transport_read_ = false;
        if (bank_events_ && fabric.segment_events_enabled() && !staged_read_responses_.empty())
            fabric.stage_read_batch(staged_read_responses_);
        else for (const auto& response : staged_read_responses_) {
            fabric.stage_payload_segment(response.sr_column, response.tile, response.stream,
                response.bytes, response.vector_tag, "MEM Read");
        }
        last_control_trace_.reset();
        dispatch_from_queues();
        capture_trace_ = capture_trace;
        execute_current_instructions(fabric);
        if(control_pending_) {
            auto& p=*control_pending_;
            if(--p.remaining==0) {
                if(p.write)banks_[p.slice][p.bank].sram.write_segment(p.tile,p.row,p.bytes);
                control_response_=ControlResponse{p.write?p.bytes:banks_[p.slice][p.bank].sram.read_segment(p.tile,p.row)};
                last_control_trace_=ControlTrace{p.slice,p.bank,p.tile,p.row,p.write,control_response_->bytes};
                control_pending_.reset();
            }
        }
        for_live_banks([&](std::size_t s, std::size_t b) { advance_bank(s, b); });
        ++cycle_;
        ++compute_cycle_;
    }

    // Common page HOLD supports only generation-owned RX stores. Each
    // physical bank is either clocked by that transport or completely
    // frozen, including its SL0 issue queue and both delay3 relay slots.
    // Validate the complete mask before committing any writes. An R1 read
    // captured before HOLD remains latched until the next compute edge.
    void evaluate_transport_only(StreamRegisterFabric& fabric, bool capture_trace = true)
    {
        ports_.validate_for(fabric);
        if (!fabric.cycle_open())
            throw std::logic_error("MEM HOLD requires an open SR cycle");
        if (pending_transport_read_ || control_pending_ || control_response_)
            throw StaticScheduleError("unsupported MEM response during compute HOLD");
        std::array<std::array<bool, hw::kMemBanksPerSlice>, hw::kMemSliceColumns> clock{};
        for (std::size_t s = 0; s < banks_.size(); ++s) {
            for (std::size_t b = 0; b < banks_[s].size(); ++b) {
                const auto& bank = banks_[s][b];
                if (routing_owners_[s][b] || bank.has_addresses())
                    throw StaticScheduleError("routing MEM ownership during compute HOLD");
                const auto id = s * hw::kMemBanksPerSlice + b;
                if (!(live_banks_[id / 64] & (std::uint64_t{1} << (id % 64)))) continue;
                bool compute = false, transport = false;
                const auto classify = [&](const MemInstruction& op) {
                    if (!op.transport_generation) compute = true;
                    else {
                        if (!op.transport_launch || op.opcode != MemOpcode::Write
                            || op.preserve_stream || op.routing_owner)
                            throw StaticScheduleError("compute HOLD requires an owned RX store");
                        transport = true;
                    }
                };
                for (const auto& queue : instruction_queues_[s][b])
                    for (const auto& op : queue) classify(op);
                bank.busy([&](const auto& op) { classify(op); return false; });
                if (!transport) continue;
                if (compute || std::any_of(read_responses_.begin(), read_responses_.end(),
                    [=](const auto& r) { return r.mem_slice == s && r.bank == b; }))
                    throw StaticScheduleError("transport conflicts with frozen computation MEM bank");
                clock[s][b] = true;
            }
        }
        executed_mem_.clear();
        executed_instructions_.clear();
        consumed_mem_.clear();
        staged_read_responses_.clear();
        last_transport_commit_segments_ = 0;
        last_control_trace_.reset();
        capture_trace_ = capture_trace;
        for (std::size_t s = 0; s < banks_.size(); ++s) {
            for (std::size_t b = 0; b < banks_[s].size(); ++b) {
                if (!clock[s][b]) continue;
                auto& bank = banks_[s][b];
                auto& stores = instruction_queues_[s][b][1];
                if (!stores.empty()) {
                    if (stores.size() != 1 || !bank.issue(1, stores.front()))
                        throw StaticScheduleError("transport MEM issue port busy during compute HOLD");
                    stores.pop_front();
                }
                execute_bank(fabric, s, b);
                advance_bank(s, b);
            }
        }
        ++cycle_;
    }

    void log_cycle(std::ostream& os, std::optional<std::size_t> log_tile = std::nullopt) const
    {
        if (log_tile.has_value()) {
            check_tile(*log_tile);
        }
        os << "mem cycle " << (cycle_ == 0 ? 0 : cycle_ - 1) << '\n';
        log_instructions(os, log_tile);
        log_mem(os, log_tile);
    }

private:
    static void check_mem_slice(std::size_t mem_slice)
    {
        if (mem_slice >= hw::kMemSliceColumns) {
            throw std::out_of_range("MEM slice is outside the configured hemisphere");
        }
    }

    static void check_tile(std::size_t tile)
    {
        if (tile >= hw::kTileRows) {
            throw std::out_of_range("tile is outside the configured MEM slice");
        }
    }

    static void check_bank(std::size_t bank)
    {
        if (bank >= hw::kMemBanksPerSlice) {
            throw std::out_of_range(
                "bank is outside the configured MEM slice");
        }
    }

    static void check_lane(std::size_t lane)
    {
        if (lane >= hw::kLanesPerTile) {
            throw std::out_of_range("lane is outside the 8-byte MEM tile segment");
        }
    }

    static const char* direction_name(StreamDirection direction) noexcept
    {
        return direction == StreamDirection::East ? "E" : "W";
    }

    static const char* opcode_name(MemOpcode opcode) noexcept
    {
        switch (opcode) {
        case MemOpcode::Read:
            return "Read";
        case MemOpcode::DiagonalRead:
            return "DiagonalRead";
        case MemOpcode::DiagonalWrite:
            return "DiagonalWrite";
        case MemOpcode::Write:
            return "Write";
        case MemOpcode::Gather:
            return "Gather";
        case MemOpcode::Scatter:
            return "Scatter";
        }
        return "Unknown";
    }

    static void print_instruction(std::ostream& os, const MemInstruction& instruction)
    {
        os << opcode_name(instruction.opcode);
        switch (instruction.opcode) {
        case MemOpcode::Read:
        case MemOpcode::DiagonalRead:
        case MemOpcode::DiagonalWrite:
        case MemOpcode::Write:
            os << "(a=" << instruction.address << ",s=" << instruction.stream << ")";
            break;
        case MemOpcode::Gather:
        case MemOpcode::Scatter:
            os << "(s=" << instruction.stream << ",map=" << instruction.map_stream << ")";
            break;
        }
    }

    // Keep the original slice -> bank -> port traversal, including the
    // separate issue, execution and commit passes. A failed Gather stays
    // live even if it has no address and no instructions in the relay.
    template<class F>
    void for_live_banks(F fn) const
    {
        for (std::size_t w=0; w<live_banks_.size(); ++w) {
            auto mask = live_banks_[w];
            while (mask) {
                const auto i = 64*w + std::countr_zero(mask);
                fn(i / hw::kMemBanksPerSlice, i % hw::kMemBanksPerSlice);
                mask &= mask - 1;
            }
        }
    }

    template<class Predicate>
    bool live_banks_idle(Predicate match) const
    {
        bool busy = false;
        for_live_banks([&](std::size_t s, std::size_t b) {
            if (busy) return;
            busy = banks_[s][b].busy(match);
            for (const auto& q : instruction_queues_[s][b])
                busy |= std::any_of(q.begin(), q.end(), match);
        });
        return !busy;
    }

    void advance_bank(std::size_t s, std::size_t b)
    {
        auto& bank = banks_[s][b];
        bank.advance();
        const auto& q = instruction_queues_[s][b];
        if (!bank.busy() && !bank.has_addresses() && q[0].empty() && q[1].empty()) {
            const auto id = s * hw::kMemBanksPerSlice + b;
            live_banks_[id / 64] &= ~(std::uint64_t{1} << (id % 64));
        }
    }

    void dispatch_from_queues()
    {
        for_live_banks([&](std::size_t s, std::size_t b) {
            for (std::size_t p = 0; p < 2; ++p) {
                auto& queue = instruction_queues_[s][b][p];
                if (!queue.empty() && banks_[s][b].issue(p, queue.front()))
                    queue.pop_front();
            }
        });
    }

    void execute_current_instructions(StreamRegisterFabric& fabric)
    {
        for_live_banks([&](std::size_t s, std::size_t b) { execute_bank(fabric, s, b); });
    }

    void execute_bank(StreamRegisterFabric& fabric, std::size_t s, std::size_t b)
    {
        banks_[s][b].execute(
            [&](auto tile, const auto& op) {
                if (capture_trace_) executed_instructions_.push_back({s, b, tile, op});
            },
            [&](auto tile, const auto& op, const auto& bytes) {
                execute_read(fabric, s, b, tile, op, bytes);
            },
            [&](auto tile, const auto& op, auto store) {
                execute_write(fabric, s, b, tile, op, store);
            });
    }

    void execute_read(
        StreamRegisterFabric& fabric,
        std::size_t mem_slice,
        std::size_t bank,
        std::size_t tile,
        const MemInstruction& instruction,
        const StreamPayloadTileSegment& bytes)
    {
        const auto stream = instruction.stream_id();
        const auto sr_column = ports_.output_column(mem_slice, stream.direction());
        const auto physical_address = instruction.address;
        const auto vector_tag = instruction.routing_transfer ? instruction.routing_transfer
            : static_cast<std::uint64_t>(compute_cycle_) * hw::kTileRows + tile;

        if (read_timing_ == ReadTiming::RegisteredR1) {
            read_responses_.push_back(MemTransfer {
                MemTransfer::Kind::LoadSramToStream,
                mem_slice, bank, tile, sr_column, stream,
                physical_address, vector_tag, bytes,
            });
            if (instruction.transport_generation) pending_transport_read_ = true;
            else pending_compute_read_ = true;
        } else {
            fabric.stage_payload_segment(sr_column, tile, stream, bytes, vector_tag, "MEM Read");
        }

        // Keep execution trace at the SRAM sampling edge. The response and
        // staged-response accessors distinguish output and fabric phases.
        if (capture_trace_) {
            executed_mem_.push_back(MemTransfer {
                MemTransfer::Kind::LoadSramToStream,
                mem_slice,
                bank,
                tile,
                sr_column,
                stream,
                physical_address,
                vector_tag,
                bytes,
            });
        }
    }

    template<class Store>
    void execute_write(
        StreamRegisterFabric& fabric,
        std::size_t mem_slice,
        std::size_t bank,
        std::size_t tile,
        const MemInstruction& instruction,
        Store store)
    {
        const auto stream = instruction.stream_id();
        const auto sr_column = ports_.input_column(mem_slice, stream.direction());
        StreamPayloadTileSegment bytes{};
        std::uint64_t vector_tag = 0;
        using Source = StreamRegisterFabric::PayloadSource;
        const auto source = fabric.sample_payload(sr_column, tile, stream,
            instruction.preserve_stream, bytes, vector_tag);
        if (source != Source::Missing) {
            if (instruction.transport_generation && source != Source::Transport)
                throw std::logic_error("transport MEM write consumed computation SR data");
            if (!instruction.preserve_stream && (!bank_events_ || capture_trace_)) {
                consumed_mem_.push_back(MemTransfer {
                    MemTransfer::Kind::StoreStreamToSram,
                    mem_slice, bank, tile, sr_column, stream,
                    instruction.address, vector_tag, bytes,
                });
            }
        } else if (instruction.transport_generation) {
            throw std::logic_error("transport MEM commit has no valid C2C payload");
        } else if (instruction.preserve_stream) {
            // A tap is a conditional observation of an existing stream.  The
            // ICU command traverses every tile, but only the tile carrying the
            // selected stream may update SRAM.
            return;
        } else if (missing_stream_policy_ == MissingStreamPolicy::Error) {
            StreamInputPort input(fabric, sr_column, stream.direction(), "MEM Write");
            std::string valid_streams;
            for (std::size_t candidate = 0;
                 candidate < hw::kStreamsPerDirection; ++candidate) {
                if (!input.segment_valid(tile, candidate)) continue;
                if (!valid_streams.empty()) valid_streams += ",";
                valid_streams += std::to_string(candidate);
            }
            std::string valid_tiles;
            for (std::size_t candidate = 0;
                 candidate < hw::kTileRows; ++candidate) {
                if (!input.segment_valid(candidate, stream.index())) continue;
                if (!valid_tiles.empty()) valid_tiles += ",";
                valid_tiles += std::to_string(candidate);
            }
            std::string valid_cells;
            for (std::size_t candidate_tile = 0;
                 candidate_tile < hw::kTileRows; ++candidate_tile) {
                for (std::size_t candidate_stream = 0;
                     candidate_stream < hw::kStreamsPerDirection;
                     ++candidate_stream) {
                    if (!input.segment_valid(
                            candidate_tile, candidate_stream))
                        continue;
                    if (!valid_cells.empty()) valid_cells += ",";
                    valid_cells += std::to_string(candidate_tile) + ":"
                        + std::to_string(candidate_stream);
                }
            }
            std::string stream_columns;
            for (std::size_t candidate_column = 0;
                 candidate_column < fabric.column_count();
                 ++candidate_column) {
                for (std::size_t candidate_tile = 0;
                     candidate_tile < hw::kTileRows; ++candidate_tile) {
                    if (!fabric.segment_valid(
                            candidate_column, candidate_tile, stream))
                        continue;
                    if (!stream_columns.empty()) stream_columns += ",";
                    stream_columns += std::to_string(candidate_column) + ":"
                        + std::to_string(candidate_tile);
                }
            }
            std::string staged_stream_columns;
            std::string last_stream_column_cycles;
            for (std::size_t candidate_column = 0;
                 candidate_column < fabric.column_count();
                 ++candidate_column) {
                for (std::size_t candidate_tile = 0;
                     candidate_tile < hw::kTileRows; ++candidate_tile) {
                    if (!last_stream_column_cycles.empty())
                        last_stream_column_cycles += ";";
                    last_stream_column_cycles +=
                        std::to_string(candidate_column) + ":"
                        + std::to_string(candidate_tile) + "="
                        + fabric.last_segment_cycles(
                            candidate_column, candidate_tile, stream);
                    if (!fabric.staged_segment_valid(
                            candidate_column, candidate_tile, stream))
                        continue;
                    if (!staged_stream_columns.empty())
                        staged_stream_columns += ",";
                    staged_stream_columns +=
                        std::to_string(candidate_column) + ":"
                        + std::to_string(candidate_tile);
                }
            }
            throw std::logic_error(
                "MEM Write reached an invalid stream segment: slice="
                + std::to_string(mem_slice)
                + " bank=" + std::to_string(bank)
                + " tile=" + std::to_string(tile)
                + " sr_column=" + std::to_string(sr_column)
                + " stream=" + std::to_string(stream.packed())
                + " address=" + std::to_string(instruction.address)
                + " valid_stream_indices_at_tile="
                + (valid_streams.empty() ? "none" : valid_streams)
                + " valid_tiles_for_stream="
                + (valid_tiles.empty() ? "none" : valid_tiles)
                + " valid_cells_at_column="
                + (valid_cells.empty() ? "none" : valid_cells)
                + " stream_columns="
                + (stream_columns.empty() ? "none" : stream_columns)
                + " staged_stream_columns="
                + (staged_stream_columns.empty()
                    ? "none" : staged_stream_columns)
                + " last_target_segment_cycles="
                + fabric.last_segment_cycles(sr_column, tile, stream)
                + " last_stream_column_cycles="
                + last_stream_column_cycles);
        }

        if(instruction.routing_owner && vector_tag!=instruction.routing_transfer)
            throw std::logic_error("indirect MEM write consumed a different vector tag");
        if(instruction.expert_task_id && (instruction.expert_task_generation!=expert_output_generation_ || instruction.expert_task_id!=expert_output_task_))
            throw std::logic_error("stale expert output SRAM commit");
        store(bytes);
        if(instruction.expert_task_id)++expert_output_segments_;
        if(instruction.routing_owner) {
            auto it=std::find_if(routing_commits_.begin(),routing_commits_.end(),[&](const auto& c){return c.owner==instruction.routing_owner && c.tag==instruction.routing_transfer;});
            if(it==routing_commits_.end()){if(routing_commits_.size()==8)throw std::logic_error("routing commit scoreboard full");routing_commits_.push_back({instruction.routing_owner,instruction.routing_transfer,1});}
            else ++it->count;
        }
        if (instruction.transport_generation) {
            // A launch normally commits many consecutive segments on this
            // bank. Cache the index, never an address into the growable list.
            auto& hint = transport_hint_[mem_slice][bank];
            const auto matches = [&](const auto& s) {
                return s.generation == instruction.transport_generation
                    && s.launch == instruction.transport_launch
                    && s.slice == mem_slice && s.bank == bank;
            };
            if (hint >= transport_commits_.size() || !matches(transport_commits_[hint])) {
                auto it = std::find_if(transport_commits_.begin(), transport_commits_.end(), matches);
                if (it == transport_commits_.end())
                    throw std::logic_error("unbound or duplicate transport SRAM commit");
                hint = std::size_t(it - transport_commits_.begin());
            }
            auto& entry = transport_commits_[hint];
            if (entry.committed >= entry.expected)
                throw std::logic_error("unbound or duplicate transport SRAM commit");
            ++entry.committed;
            ++last_transport_commit_segments_;
        }
        if (capture_trace_) {
            executed_mem_.push_back(MemTransfer {
                MemTransfer::Kind::StoreStreamToSram,
                mem_slice,
                bank,
                tile,
                sr_column,
                stream,
                instruction.address,
                vector_tag,
                bytes,
            });
        }
    }

    static void print_hex_bytes(std::ostream& os, const StreamPayloadTileSegment& bytes)
    {
        const auto old_flags = os.flags();
        const auto old_fill = os.fill();
        os << std::hex << std::setfill('0');
        for (const auto byte : bytes) {
            os << std::setw(2) << static_cast<unsigned>(byte);
        }
        os.flags(old_flags);
        os.fill(old_fill);
    }

    void log_instructions(std::ostream& os, std::optional<std::size_t> log_tile) const
    {
        os << "  instructions:";
        bool any = false;
        for (const auto& trace : executed_instructions_) {
            if (!log_tile.has_value() || trace.tile == *log_tile) {
                any = true;
                break;
            }
        }
        if (!any) {
            os << " idle\n";
            return;
        }
        os << '\n';
        for (const auto& trace : executed_instructions_) {
            if (log_tile.has_value() && trace.tile != *log_tile) {
                continue;
            }
            os << "    c" << trace.mem_slice << ".b" << trace.bank
               << ".t" << trace.tile << '=';
            print_instruction(os, trace.instruction);
            os << '\n';
        }
    }

    void log_mem(std::ostream& os, std::optional<std::size_t> log_tile) const
    {
        os << "  mem:";
        bool any = false;
        for (const auto& transfer : executed_mem_) {
            if (!log_tile.has_value() || transfer.tile == *log_tile) {
                any = true;
                break;
            }
        }
        if (!any) {
            os << " idle\n";
            return;
        }
        os << '\n';
        for (const auto& transfer : executed_mem_) {
            if (log_tile.has_value() && transfer.tile != *log_tile) {
                continue;
            }
            os << "    c" << transfer.mem_slice << ".b" << transfer.bank
               << ".t" << transfer.tile << ' '
               << (transfer.kind == MemTransfer::Kind::StoreStreamToSram
                       ? "store"
                       : "load")
               << ' ' << direction_name(transfer.stream.direction()) << transfer.stream.index()
               << " addr=" << transfer.address
               << " tag=" << transfer.vector_tag << " bytes=0x";
            print_hex_bytes(os, transfer.bytes);
            os << '\n';
        }
    }

    MemStreamPortMap ports_;
    MissingStreamPolicy missing_stream_policy_{MissingStreamPolicy::Error};
    ReadTiming read_timing_{ReadTiming::Main};
    std::vector<std::array<Bank, hw::kMemBanksPerSlice>> banks_{hw::kMemSliceColumns};
    // Reuse the common one-instruction queue across edges. Larger queued
    // programs remain unbounded. Compact only after a substantial prefix
    // has retired, so a long stream never retains its entire history.
    class PortQueue {
        std::vector<MemInstruction> pending_;
        std::size_t head_{};

    public:
        bool empty() const { return pending_.empty(); }
        std::size_t size() const { return pending_.size() - head_; }
        const MemInstruction& front() const { return pending_[head_]; }
        using const_iterator = std::vector<MemInstruction>::const_iterator;
        const_iterator begin() const { return pending_.begin() + head_; }
        const_iterator end() const { return pending_.end(); }
        void clear() { pending_.clear(); head_ = 0; }
        void pop_front() {
            if (++head_ == pending_.size()) clear();
        }
        void push_back(MemInstruction op) {
            if (head_ >= 64 && head_ >= size()) {
                pending_.erase(pending_.begin(), pending_.begin() + head_);
                head_ = 0;
            }
            pending_.push_back(std::move(op));
        }
    };
    static constexpr auto bank_count = hw::kMemBanksPerSlice * hw::kMemSliceColumns;
    bool bank_events_{};
    std::array<std::uint64_t, (bank_count + 63) / 64> live_banks_{};
    std::array<
        std::array<std::array<PortQueue, 2>,
            hw::kMemBanksPerSlice>,
        hw::kMemSliceColumns> instruction_queues_{};
    std::vector<MemTransfer> executed_mem_{};
    std::vector<InstructionTrace> executed_instructions_{};
    std::vector<MemTransfer> read_responses_{};
    std::vector<MemTransfer> staged_read_responses_{};
    std::vector<MemTransfer> consumed_mem_{};
    bool pending_compute_read_{false};
    bool pending_transport_read_{false};
    std::size_t cycle_{0};
    std::size_t compute_cycle_{0};
    bool capture_trace_{true};
    struct TransportCommitState {
        std::uint64_t generation;
        std::uint32_t launch;
        std::size_t slice, bank;
        std::uint64_t expected, committed;
    };
    std::vector<TransportCommitState> transport_commits_{};
    std::array<std::array<std::size_t, hw::kMemBanksPerSlice>,
               hw::kMemSliceColumns> transport_hint_{};
    std::size_t last_transport_commit_segments_{0};
    std::uint64_t expert_output_generation_{},expert_output_task_{},expert_output_segments_{};
    struct ControlPending {std::size_t slice,bank,tile,row,remaining;bool write;StreamPayloadTileSegment bytes;};
    std::optional<ControlPending> control_pending_{};
    std::optional<ControlResponse> control_response_{};
    std::optional<ControlTrace> last_control_trace_{};
    std::array<std::array<std::uint64_t,hw::kMemBanksPerSlice>,hw::kMemSliceColumns> routing_owners_{};
    struct RoutingCommit {std::uint64_t owner,tag;std::size_t count;};
    std::vector<RoutingCommit> routing_commits_{};
};

} // namespace ftlpu
