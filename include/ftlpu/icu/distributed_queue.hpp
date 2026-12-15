#pragma once

#include "ftlpu/c2c/icu_instruction.hpp"
#include "ftlpu/icu/instruction.hpp"
#include "ftlpu/icu/vxm_instruction.hpp"
#include "ftlpu/routing/instruction.hpp"
#include "ftlpu/icu/mem_macro_image.hpp"
#include "ftlpu/icu/mem_write_read.hpp"
#include "ftlpu/icu/macro_bitstream_decoder.hpp"
#include "ftlpu/icu/queue_control.hpp"
#include "ftlpu/mem/slice.hpp"
#include "ftlpu/mxm/control_slice.hpp"
#include "ftlpu/sxm/native_packet.hpp"
#include "ftlpu/vxm/compact_instruction.hpp"
#include "ftlpu/vxm/topk_instruction.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <queue>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace ftlpu {

template <typename FuncInstruction>
struct IcuMacroInstruction {
    IcuMacroSchedule schedule{};
    FuncInstruction instruction{};
};

template <typename FuncInstruction>
struct IcuStreamNdInstruction {
    IcuStreamNdSchedule schedule{};
    FuncInstruction instruction{};
};

template <typename FuncInstruction>
struct IcuStreamProgramBodyEntry {
    std::size_t cycle_offset{0};
    std::array<std::int64_t, IcuStreamNdSchedule::kMaxRank>
        operand_strides{0, 0, 0};
    FuncInstruction instruction{};
};

// One queue-local launch domain shared by a short functional-unit program.
// Each body entry has its own issue offset and affine operand induction.
template <typename FuncInstruction>
struct IcuStreamProgramInstruction {
    static constexpr std::size_t kMaxBodyEntries = 16;

    IcuStreamNdSchedule schedule{};
    std::vector<IcuStreamProgramBodyEntry<FuncInstruction>> body{};
};

using IcuMemSliceProgramEntry = IcuStreamProgramBodyEntry<MemInstruction>;
using IcuMemSliceProgram = IcuStreamProgramInstruction<MemInstruction>;

template <typename FuncInstruction>
struct IcuSynchronizedInstruction {
    std::size_t count{0};
    std::size_t synchronization_tag{0};
    std::size_t transport_delay{0};
    // Minimum number of ICU clock cycles for which this command owns the
    // queue after activation. Early C2C completion waits out the reservation;
    // late completion extends it. This keeps the following static schedule
    // aligned without a second MEM command stream.
    std::size_t reservation_cycles{1};
    std::int64_t address_stride{0};
    FuncInstruction instruction{};
};

enum class IcuQueueRole : std::uint8_t {
    // Software-only compatibility executor for historical absolute schedules.
    Legacy,
    Mem,
    MxmLoad,
    MxmDequant,
    MxmCompute,
    Vxm,
    SxmTranspose,
    SxmPermute,
    C2cTx,
    C2cRx,
    C2cDma,
    Routing,
};


constexpr bool is_sxm_queue_role(IcuQueueRole role) noexcept
{
    return role == IcuQueueRole::SxmTranspose
        || role == IcuQueueRole::SxmPermute;
}

template <typename FuncInstruction>
using LegacyIqEntry = std::variant<IcuControlInstruction, FuncInstruction,
    IcuMacroInstruction<FuncInstruction>,
    IcuStreamNdInstruction<FuncInstruction>,
    IcuStreamProgramInstruction<FuncInstruction>,
    IcuSynchronizedInstruction<FuncInstruction>>;

template <typename FuncInstruction, IcuQueueRole Role>
struct IqEntryForRole;

template <typename FuncInstruction>
struct IqEntryForRole<FuncInstruction, IcuQueueRole::Legacy> {
    using Type = LegacyIqEntry<FuncInstruction>;
};

template <typename FuncInstruction>
struct IqEntryForRole<FuncInstruction, IcuQueueRole::Mem> {
    using Type = IcuRawImemWord96;
};

template <typename FuncInstruction>
struct IqEntryForRole<FuncInstruction, IcuQueueRole::MxmLoad> {
    using Type = IcuRawImemWord128;
};

template <typename FuncInstruction>
struct IqEntryForRole<FuncInstruction, IcuQueueRole::MxmDequant> {
    using Type = IcuRawImemWord128;
};

template <typename FuncInstruction>
struct IqEntryForRole<FuncInstruction, IcuQueueRole::MxmCompute> {
    using Type = IcuRawImemWord128;
};

template <typename FuncInstruction>
struct IqEntryForRole<FuncInstruction, IcuQueueRole::Vxm> {
    using Type = isa::EncodedVxmIcuWord;
};

template <typename FuncInstruction>
struct IqEntryForRole<FuncInstruction, IcuQueueRole::SxmTranspose> {
    using Type = isa::SxmImemWord;
};

template <typename FuncInstruction>
struct IqEntryForRole<FuncInstruction, IcuQueueRole::SxmPermute>
    : IqEntryForRole<FuncInstruction, IcuQueueRole::SxmTranspose> {};

template <typename FuncInstruction>
struct IqEntryForRole<FuncInstruction, IcuQueueRole::C2cTx> {
    using Type = C2cEndpointIcuPacket;
};

template <typename FuncInstruction>
struct IqEntryForRole<FuncInstruction, IcuQueueRole::C2cRx> {
    using Type = C2cEndpointIcuPacket;
};

template <typename FuncInstruction>
struct IqEntryForRole<FuncInstruction, IcuQueueRole::C2cDma> {
    using Type = C2cEndpointIcuPacket;
};

template <typename F> struct IqEntryForRole<F,IcuQueueRole::Routing> {using Type=RoutingWord;};

template <typename FuncInstruction,
    IcuQueueRole Role = IcuQueueRole::Legacy>
using IqEntry = typename IqEntryForRole<FuncInstruction, Role>::Type;

// A synchronized MEM transfer is a physical pair of 96-bit i-MEM words: the
// synchronization header followed by one native MEM instruction word.
struct EncodedMemIcuSynchronizedPacket {
    static constexpr std::size_t kWordBits = 96;
    static constexpr std::size_t kWordCount = 2;
    std::array<IcuRawImemWord96, kWordCount> words{};
};

static_assert(sizeof(EncodedMemIcuSynchronizedPacket) == 24,
    "a synchronized MEM packet must occupy exactly two 96-bit words");


struct IcuProgramDescriptor {
    std::size_t base_pc{0};
    // Physical instruction-memory extent in words.
    std::size_t instruction_count{0};
};

enum class IcuQueueAction : std::uint8_t {
    Idle,
    WaitingForStart,
    PrefetchOnly,
    FunctionalIssue,
    Nop,
    NopWait,
    RepeatIssue,
    RepeatWait,
    Repeat2DIssue,
    Repeat2DWait,
    MacroIssue,
    MacroWait,
    MemStreamNdIssue,
    MemStreamNdWait,
    MemSliceProgramIssue,
    MemSliceProgramWait,
    MxmStreamNdIssue,
    MxmStreamNdWait,
    VxmStreamNdIssue,
    VxmStreamNdWait,
    SxmTileProgramIssue,
    SxmTileProgramWait,
    PacketDecodeWait,
    ProgramPaused,
    SynchronizedWait,
    SynchronizedDelay,
    SynchronizedIssue,
    SyncWait,
    SyncRelease,
    EventWait,
    EventRelease,
    Notify,
    Underflow,
};

struct IcuQueueCycleTrace {
    std::size_t cycle{0};
    std::optional<std::size_t> fetch_started_pc{};
    std::optional<std::size_t> fetch_completed_pc{};
    std::optional<std::size_t> issue_pc{};
    std::optional<std::size_t> packet_decode_header_pc{};
    std::size_t packet_decode_word_count{0};
    std::size_t iq_before{0};
    std::size_t iq_after{0};
    IcuQueueAction action{IcuQueueAction::Idle};
};

namespace detail {

template <typename RawWord>
constexpr std::size_t raw_icu_word_bits = sizeof(RawWord) * 8;

template <typename RawWord>
void write_raw_icu_bits(RawWord& word, std::size_t offset,
    unsigned width, std::uint64_t value)
{
    if (width > 64 || offset > raw_icu_word_bits<RawWord>
        || width > raw_icu_word_bits<RawWord> - offset)
        throw std::logic_error("ICU raw-word bit write is out of range");
    for (unsigned bit = 0; bit < width; ++bit) {
        if (((value >> bit) & 1U) != 0) {
            const auto position = offset + bit;
            word.lanes[position / 32]
                |= std::uint32_t {1} << (position % 32);
        }
    }
}

template <typename RawWord>
std::uint64_t read_raw_icu_bits(const RawWord& word,
    std::size_t offset, unsigned width)
{
    if (width > 64 || offset > raw_icu_word_bits<RawWord>
        || width > raw_icu_word_bits<RawWord> - offset)
        throw std::logic_error("ICU raw-word bit read is out of range");
    std::uint64_t value = 0;
    for (unsigned bit = 0; bit < width; ++bit) {
        const auto position = offset + bit;
        if ((word.lanes[position / 32]
                & (std::uint32_t {1} << (position % 32))) != 0)
            value |= std::uint64_t {1} << bit;
    }
    return value;
}

template <typename RawWord>
bool raw_icu_bits_are_zero(const RawWord& word,
    std::size_t begin, std::size_t end)
{
    if (begin > end || end > raw_icu_word_bits<RawWord>)
        throw std::logic_error("ICU raw-word zero check is out of range");
    for (auto bit = begin; bit < end; ++bit) {
        if ((word.lanes[bit / 32]
                & (std::uint32_t {1} << (bit % 32))) != 0)
            return false;
    }
    return true;
}

template <typename RawWord>
isa::IcuCommandOpcode raw_icu_opcode(const RawWord& word) noexcept
{
    return static_cast<isa::IcuCommandOpcode>(word.lanes[0] & 3U);
}

template <typename RawWord>
std::uint8_t raw_icu_extended_subtype(const RawWord& word)
{
    return static_cast<std::uint8_t>(
        read_raw_icu_bits(word, 88, 4));
}

template <typename FuncInstruction>
FuncInstruction apply_icu_repeat_stride(
    FuncInstruction instruction,
    std::int64_t,
    std::size_t)
{
    return instruction;
}

inline MemInstruction apply_icu_repeat_stride(
    MemInstruction instruction,
    std::int64_t address_stride,
    std::size_t repeat_index)
{
    const auto delta = address_stride * static_cast<std::int64_t>(repeat_index);
    const auto address = static_cast<std::int64_t>(instruction.address);
    if (delta < 0 && address < -delta) {
        throw std::out_of_range("ICU MEM Repeat address stride underflow");
    }
    instruction.address = static_cast<std::size_t>(address + delta);
    return instruction;
}

inline MxmControlInstruction apply_icu_repeat_stride(
    MxmControlInstruction instruction,
    std::int64_t address_stride,
    std::size_t repeat_index)
{
    if (address_stride == 0) return instruction;
    const auto delta = address_stride
        * static_cast<std::int64_t>(repeat_index);
    if (instruction.opcode == MxmControlOpcode::Compute
        || instruction.opcode == MxmControlOpcode::AccumulatorRead
        || (instruction.opcode == MxmControlOpcode::IS
            && instruction.decode_operation
                == MxmIsOperation::StreamCompute)) {
        const auto address = static_cast<std::int64_t>(
            instruction.accumulator_address) + delta;
        if (address < 0)
            throw std::out_of_range(
                "ICU MXM Repeat accumulator-address stride underflow");
        MxmControlInstruction::check_accumulator_address(
            static_cast<std::size_t>(address));
        instruction.accumulator_address = static_cast<std::size_t>(address);
        return instruction;
    }
    if (instruction.opcode == MxmControlOpcode::IW) {
        const auto column = static_cast<std::int64_t>(
            instruction.weight_column) + delta;
        if (column < 0
            || column >= static_cast<std::int64_t>(hw::kMxmColumns))
            throw std::out_of_range(
                "ICU MXM Repeat weight-column stride is outside the MXM");
        instruction.weight_column = static_cast<std::size_t>(column);
        return instruction;
    }
    throw std::invalid_argument(
        "ICU MXM Repeat stride requires compute, accumulator-read, or IW");
}

template <typename FuncInstruction>
FuncInstruction apply_icu_repeat_2d_stride(
    FuncInstruction instruction,
    IcuInductionTarget target,
    std::int64_t delta)
{
    if (target != IcuInductionTarget::None || delta != 0)
        throw std::invalid_argument(
            "ICU Repeat2D induction target is invalid for this queue");
    return instruction;
}

inline MemInstruction apply_icu_repeat_2d_stride(
    MemInstruction instruction,
    IcuInductionTarget target,
    std::int64_t delta)
{
    if (target == IcuInductionTarget::None) {
        if (delta != 0)
            throw std::invalid_argument(
                "ICU Repeat2D has a stride without a MEM induction target");
        return instruction;
    }
    if (target != IcuInductionTarget::MemAddress)
        throw std::invalid_argument(
            "ICU Repeat2D induction target is invalid for a MEM queue");
    return apply_icu_repeat_stride(instruction, delta, 1);
}

inline MxmControlInstruction apply_icu_repeat_2d_stride(
    MxmControlInstruction instruction,
    IcuInductionTarget target,
    std::int64_t delta)
{
    if (target == IcuInductionTarget::None) {
        if (delta != 0)
            throw std::invalid_argument(
                "ICU Repeat2D has a stride without an MXM induction target");
        return instruction;
    }
    if (target == IcuInductionTarget::MxmWeightColumn) {
        if (instruction.opcode != MxmControlOpcode::IW)
            throw std::invalid_argument(
                "ICU Repeat2D weight-column induction requires an MXM IW instruction");
        // Column loads use a five-bit linear column counter. Supercell
        // loads retain their original two-bit counter. Both are real native
        // IW fields; advancing a column propagates the inner-column carry.
        const bool linear = instruction.weight_load_mode == MxmWeightLoadMode::Vector;
        const auto column = static_cast<std::int64_t>(linear
            ? instruction.weight_column * hw::kLanesPerTile + instruction.weight_inner_column
            : instruction.weight_column) + delta;
        const auto limit = linear ? hw::kMxmColumns : hw::kMxmSupercellsPerPlane;
        if (column < 0 || column >= static_cast<std::int64_t>(limit))
            throw std::out_of_range("ICU Repeat2D MXM weight-column induction is outside the MXM");
        instruction.weight_column = static_cast<std::size_t>(linear ? column / hw::kLanesPerTile : column);
        if (linear) instruction.weight_inner_column = column % hw::kLanesPerTile;
        return instruction;
    }
    if (target == IcuInductionTarget::MxmAccumulatorAddress) {
        if (instruction.opcode != MxmControlOpcode::Compute
            && instruction.opcode != MxmControlOpcode::AccumulatorRead
            && !(instruction.opcode == MxmControlOpcode::IS
                && instruction.decode_operation
                    == MxmIsOperation::StreamCompute))
            throw std::invalid_argument(
                "ICU Repeat2D accumulator induction requires an MXM compute, accumulator-read, or decode-stream-compute instruction");
        const auto address =
            static_cast<std::int64_t>(instruction.accumulator_address)
            + delta;
        if (address < 0)
            throw std::out_of_range(
                "ICU Repeat2D MXM accumulator-address induction underflow");
        MxmControlInstruction::check_accumulator_address(
            static_cast<std::size_t>(address));
        instruction.accumulator_address = static_cast<std::size_t>(address);
        return instruction;
    }
    throw std::invalid_argument(
        "ICU Repeat2D induction target is invalid for an MXM queue");
}

} // namespace detail

// One independently scheduled ICU endpoint. The instruction memory is local
// to this queue, so runtime fetches never consume MEM capacity or data Stream
// Register bandwidth. InstructionBits, ImemDepth and IqDepth are architectural
// parameters and may differ between function types.
template <
    typename FuncInstruction,
    std::size_t InstructionBits,
    std::size_t ImemDepth,
    std::size_t IqDepth,
    std::size_t FetchLatency = hw::kIcuFetchLatencyCycles,
    std::size_t MacroContextDepth = IqDepth,
    IcuQueueRole QueueRole = IcuQueueRole::Legacy,
    std::size_t MacroReservoirWords = hw::kIcuMacroReservoirWords,
    std::size_t MacroDecodeWindowBits = (InstructionBits < hw::kIcuMacroDecodeWindowBits
        ? InstructionBits : hw::kIcuMacroDecodeWindowBits),
    std::size_t MacroDdbDepth = hw::kIcuMacroDdbDepth,
    std::size_t MacroAdmissionLookahead = hw::kIcuMacroAdmissionLookahead,
    std::size_t MacroDdbRunCapacity = hw::kIcuMacroDdbRunCapacity,
    std::size_t MacroImemRequestInitiationInterval =
        hw::kIcuMacroImemRequestInitiationIntervalCycles>
class DistributedIcuQueue {
public:
    using FunctionalInstruction = FuncInstruction;
    using Entry = IqEntry<FuncInstruction, QueueRole>;
    using RawImemWord = IcuRawImemWord<InstructionBits>;
    using MacroDecoder = IcuMacroV1Decoder<
        FuncInstruction, InstructionBits, FetchLatency,
        MacroReservoirWords, MacroDecodeWindowBits, MacroDdbDepth,
        MacroAdmissionLookahead, MacroDdbRunCapacity,
        MacroImemRequestInitiationInterval>;

    static_assert(
        InstructionBits >= 32,
        "every distributed ICU word must hold a 32-bit ICU control command");
    static_assert(ImemDepth > 0);
    static_assert(IqDepth > 0);
    static_assert(FetchLatency > 0);
    static_assert(MacroContextDepth > 0);
    static_assert(QueueRole == IcuQueueRole::Legacy
            || (QueueRole == IcuQueueRole::Routing && std::is_same_v<FuncInstruction,RoutingInstruction>)
            || (QueueRole == IcuQueueRole::Mem
                && std::is_same_v<FuncInstruction, MemInstruction>)
            || (QueueRole == IcuQueueRole::MxmLoad
                && std::is_same_v<FuncInstruction,
                    MxmControlInstruction>)
            || (QueueRole == IcuQueueRole::MxmDequant
                && std::is_same_v<FuncInstruction,
                    MxmDequantInstruction>)
            || (QueueRole == IcuQueueRole::MxmCompute
                && std::is_same_v<FuncInstruction,
                    MxmControlInstruction>)
            || (QueueRole == IcuQueueRole::Vxm
                && std::is_same_v<FuncInstruction,
                    VxmCompactInstruction>)
            || (is_sxm_queue_role(QueueRole)
                && std::is_same_v<FuncInstruction, SxmInstruction>)
            || ((QueueRole == IcuQueueRole::C2cTx
                    || QueueRole == IcuQueueRole::C2cRx)
                && std::is_same_v<FuncInstruction, C2cInstruction>)
            || (QueueRole == IcuQueueRole::C2cDma
                && std::is_same_v<FuncInstruction,
                    C2cDmaInstruction>),
        "the ICU queue role does not match its native instruction type");
    static_assert(MacroReservoirWords >= 2);
    static_assert(MacroDecodeWindowBits > 0
        && MacroDecodeWindowBits <= InstructionBits);
    static_assert(MacroDdbDepth > 0);
    static_assert(MacroDdbRunCapacity > 0);
    static_assert(MacroImemRequestInitiationInterval > 0);

    static constexpr std::size_t instruction_bits = InstructionBits;
    static constexpr std::size_t imem_depth = ImemDepth;
    static constexpr std::size_t iq_depth = IqDepth;
    static constexpr std::size_t fetch_latency = FetchLatency;
    static constexpr std::size_t macro_context_depth = MacroContextDepth;
    static constexpr IcuQueueRole queue_role = QueueRole;
    static constexpr std::size_t macro_reservoir_words =
        MacroReservoirWords;
    static constexpr std::size_t macro_decode_window_bits =
        MacroDecodeWindowBits;
    static constexpr std::size_t macro_ddb_depth = MacroDdbDepth;
    static constexpr std::size_t macro_ddb_run_capacity =
        MacroDdbRunCapacity;
    static constexpr std::size_t macro_admission_lookahead =
        MacroAdmissionLookahead;
    static constexpr std::size_t macro_imem_read_latency = FetchLatency;
    static constexpr std::size_t macro_imem_request_initiation_interval =
        MacroImemRequestInitiationInterval;
    static constexpr std::size_t macro_context_expand_width = 1;
    static constexpr std::size_t macro_context_bits =
        IcuPackedActiveMacroContext256::bit_count;
    static constexpr std::size_t macro_context_words =
        IcuPackedActiveMacroContext256::word_count;
    static constexpr std::size_t macro_issue_compare_width =
        MacroContextDepth;
    static constexpr std::size_t macro_issue_cycle_bits =
        std::numeric_limits<std::uint32_t>::digits;

    void reset()
    {
        task_owned_=false;task_running_=false;task_preparing_=false;task_output_queue_=false;task_bindings_.clear();task_parameters_={};
        pending_mem_macros_.clear();
        host_last_native_.reset();
        imem_.clear();
        short_nop_slots_ = 0;
        raw_imem_.clear();
        raw_macro_mode_ = false;
        raw_macro_word_count_ = 0;
        macro_decoder_.reset();
        reset_execution();
        raw_compatibility_cycle_ = 0;
        raw_compatibility_cycle_known_ = true;
        configured_ = false;
        cycle_ = 0;
    }

    void reset_execution()
    {
        iq_.clear();
        iq_pcs_.clear();
        pending_fetches_.clear();
        short_word_address_.reset();
        last_dispatched_.reset();
        repeat_instruction_.reset();
        repeat_2d_instruction_.reset();
        nop_remaining_ = 0;
        repeat_remaining_ = 0;
        repeat_interval_ = 1;
        repeat_cooldown_ = 0;
        repeat_address_stride_ = 0;
        repeat_index_ = 0;
        repeat_2d_active_ = false;
        repeat_2d_inner_ = 0;
        repeat_2d_outer_ = 0;
        repeat_2d_cooldown_ = 0;
        if (active_macro_storage_)
            for (auto& context : *active_macro_storage_) context.reset();
        active_macro_count_ = 0;
        macro_remaining_points_ = 0;
        peak_active_macros_ = 0;
        active_stream_nd_ = {};
        stream_nd_remaining_points_ = 0;
        synchronized_instruction_.reset();
        synchronized_remaining_ = 0;
        synchronized_index_ = 0;
        synchronized_elapsed_cycles_ = 0;
        synchronized_waiting_ = false;
        synchronized_descriptor_pc_.reset();
        synchronized_issued_count_ = 0;
        synchronized_completed_count_ = 0;
        last_dispatched_pc_.reset();
        notification_tokens_ = 0;
        synchronized_notifications_.clear();
        notify_emitted_ = false;
        fetch_pc_ = 0;
        queue_controls_ = {};
        queue_transport_executor_ = {};
        queue_control_end_cycle_ = 0;
        queue_control_wait_cycles_ = 0;
        queue_control_physical_cycles_ = 0;
        program_end_pc_ = 0;
        fetched_count_ = 0;
        issued_count_ = 0;
        launched_ = false;
        underflowed_ = false;
        if (raw_macro_mode_) rebuild_macro_decoder();
    }

    void write_imem(std::size_t address, Entry entry)
    {
        if (!pending_mem_macros_.empty()) throw StaticScheduleError("cannot mix native and macro MEM");
        if (launched_) {
            throw StaticScheduleError(
                "ICU local i-MEM cannot be modified after program launch");
        }
        if (address >= ImemDepth) {
            std::ostringstream os;
            os << "ICU i-MEM address " << address
               << " exceeds configured depth " << ImemDepth
               << " for " << InstructionBits << "-bit instructions";
            throw StaticScheduleError(os.str());
        }
        if (!raw_imem_.empty())
            throw StaticScheduleError(
                "ICU queue cannot mix semantic and raw i-MEM storage");
        if (imem_.size() <= address) {
            imem_.resize(address + 1);
        }
        imem_[address] = std::move(entry);
    }

    // Hardware-facing write path. Lane 0 carries word bits [31:0], and every
    // field is consumed low-bit first. Raw Macro words and semantic Entry
    // objects are intentionally mutually exclusive within one queue image.
    void write_raw_imem(std::size_t address, RawImemWord word)
    {
        if (launched_)
            throw StaticScheduleError(
                "ICU raw i-MEM cannot be modified after program launch");
        if (address >= ImemDepth)
            throw StaticScheduleError(
                "ICU raw i-MEM address exceeds configured depth");
        if (!imem_.empty())
            throw StaticScheduleError(
                "ICU queue cannot mix raw and semantic i-MEM storage");
        if (raw_imem_.size() <= address)
            raw_imem_.resize(address + 1);
        raw_imem_[address] = std::move(word);
    }

    void configure_raw_macro(
        IcuMacroQueueKind kind, std::size_t word_count)
    {
        if constexpr (QueueRole == IcuQueueRole::Vxm)
            throw StaticScheduleError("VXM requires native instructions");
        if constexpr (is_sxm_queue_role(QueueRole)) {
            // A FIFO test may drive a standalone queue. The whole-chip
            // loader additionally checks the selected architecture.
            constexpr auto expected = QueueRole == IcuQueueRole::SxmTranspose
                ? IcuMacroQueueKind::SxmTranspose : IcuMacroQueueKind::SxmPermute;
            if (kind != expected)
                throw StaticScheduleError("SXM queue role does not match macro image");
        }
        if (word_count == 0 || word_count > ImemDepth
            || word_count > raw_imem_.size())
            throw StaticScheduleError(
                "ICU raw Macro image has an invalid word count");
        std::vector<RawImemWord> image;
        image.reserve(word_count);
        for (std::size_t address = 0; address < word_count; ++address) {
            if (!raw_imem_[address].has_value())
                throw StaticScheduleError(
                    "ICU raw Macro image contains an unwritten word");
            image.push_back(*raw_imem_[address]);
        }

        raw_macro_mode_ = false;
        reset_execution();
        raw_macro_kind_ = kind;
        raw_macro_word_count_ = word_count;
        raw_macro_mode_ = true;
        macro_decoder_ = std::make_unique<MacroDecoder>(kind, std::move(image));
        configured_ = true;
        launched_ = true;
    }

    void load_raw_macro(
        IcuMacroQueueKind kind, const std::vector<RawImemWord>& image)
    {
        if (launched_)
            throw StaticScheduleError(
                "ICU raw i-MEM cannot be replaced after program launch");
        raw_imem_.clear();
        for (std::size_t address = 0; address < image.size(); ++address)
            write_raw_imem(address, image[address]);
        configure_raw_macro(kind, image.size());
    }

    bool raw_macro_mode() const noexcept { return raw_macro_mode_ || !pending_mem_macros_.empty(); }
    void reserve_task_queue(bool output=false) {
        if(cycle_ || issued_count_)throw StaticScheduleError("reserving a queue after execution");
        if (short_nop_slots_)
            throw StaticScheduleError("expert task record-PC bindings require full-width native VXM storage");
        task_owned_=true;task_running_=task_preparing_=false;task_output_queue_=output;
    }
    void begin_task(MacroTaskParameters parameters,const std::vector<MacroTaskBinding> &bindings) {
        if(!task_owned_ || task_running_ || task_preparing_)throw StaticScheduleError("task queue is not available");
        validate_macro_task_bindings(bindings);
        if (!raw_macro_mode_) {
            if constexpr (QueueRole == IcuQueueRole::Vxm) {
                for (const auto &b : bindings)
                    if (b.target != MacroBindingTarget::NativeRepeatCount
                        || b.record >= imem_.size() || !imem_[b.record]
                        || detail::raw_icu_opcode(*imem_[b.record]) != isa::IcuCommandOpcode::Instruction
                        || is_vxm_topk(isa::decode_vxm_icu_instruction(*imem_[b.record])))
                        throw StaticScheduleError("native VXM binding requires an ALU instruction");
            } else if (!bindings.empty()) {
                throw StaticScheduleError("native task bindings are only supported for VXM");
            }
        }
        task_parameters_=parameters;task_bindings_=bindings;
        if(raw_macro_mode_) {
            reset_execution();
            // Unbound queues retain their normal decoder, including SXM's
            // dedicated Active Context codec.
            if (!bindings.empty())
                macro_decoder_->configure_task_bindings(parameters,bindings);
            configured_=launched_=true;
        } else {
            if constexpr(QueueRole!=IcuQueueRole::Vxm && !is_sxm_queue_role(QueueRole))
                throw StaticScheduleError("task MEM/MXM queues must be packed Macro");
            configure({0,imem_.size()});
        }
        cycle_=0;task_preparing_=true;
    }
    void prepare_task_cycle() {
        if(!task_preparing_)throw StaticScheduleError("task queue is not preparing");
        prime_frontend_cycle();
    }
    bool task_ready() const {
        if(!task_preparing_)return false;
        if(raw_macro_mode_)return macro_ready_impl();
        return configured_ && pending_fetches_.empty() && (fetch_pc_==program_end_pc_ || iq_.size()==IqDepth);
    }
    void launch_task(std::size_t cycle_advance = 0) {
        if(!task_ready())throw StaticScheduleError("launching unprimed task queue");
        if (cycle_advance && !raw_macro_mode_) {
            if constexpr (QueueRole == IcuQueueRole::Vxm) {
                if (iq_.empty() ||
                    detail::raw_icu_opcode(iq_.front()) != isa::IcuCommandOpcode::Nop)
                    throw StaticScheduleError("expert launch advance requires an initial VXM NOP");
                auto delay = decode_control_word(iq_.front());
                if (delay.count <= cycle_advance)
                    throw StaticScheduleError("expert launch advance exceeds initial VXM NOP");
                iq_.front().lanes[0] = isa::encode_icu_nop(delay.count - cycle_advance);
            } else {
                throw StaticScheduleError("expert launch advance requires packed Macro or native VXM");
            }
        }
        cycle_ = cycle_advance;
        task_preparing_=false;task_running_=true;
    }
    void finish_task() {
        if(!task_running_ || !done())throw StaticScheduleError("finishing an active task queue");
        task_running_=false;
    }
    bool task_uses_alternate_weight_bank() const {
        return task_running_ && task_parameters_.alternate_weight_bank;
    }

    const RawImemWord& read_raw_imem(std::size_t address) const
    {
        if (address >= raw_imem_.size() || !raw_imem_[address])
            throw std::out_of_range("raw i-MEM word has not committed");
        return *raw_imem_[address];
    }
    void configure_queue_controls(std::vector<IcuQueueControl> controls,
        std::size_t capacity, std::size_t cache_depth, std::size_t read_latency,
        std::uint32_t end_cycle = 0)
    {
        if (!raw_macro_mode_ || cycle_ != 0 || queue_control_physical_cycles_ != 0)
            throw StaticScheduleError("queue controls require a pre-launch Raw Macro queue");
        queue_controls_.configure(std::move(controls),capacity,cache_depth,read_latency);
        queue_control_end_cycle_=end_cycle;
    }
    void configure_shared_queue_controls(IcuQueueControlPool& pool, std::vector<IcuQueueControl> controls,
        std::size_t limit, std::uint32_t end_cycle)
    {
        if (!raw_macro_mode_ || cycle_ || queue_control_physical_cycles_)
            throw StaticScheduleError("shared controls require a pre-launch Raw Macro queue");
        queue_controls_.configure_shared(pool,std::move(controls),limit);
        queue_control_end_cycle_=end_cycle;
    }
    struct QueueTransportResult {
        std::optional<FuncInstruction> instruction;
        bool retired{false};
        IcuQueueAction action{IcuQueueAction::SynchronizedWait};
        std::optional<std::size_t> issue_pc{};
    };
    void set_queue_transport_executor(std::function<QueueTransportResult(std::uint32_t)> executor)
    { queue_transport_executor_ = std::move(executor); }
    bool queue_transport_due() const noexcept
    {
        const auto* entry=queue_controls_.cached_due(cycle_);
        return entry && entry->opcode == kQueueControlMemPacket;
    }
    // The inactive Native transport store can fetch and capture responses,
    // but cannot execute a packet before its queue-local ownership boundary.
    void prefetch_transport_cycle()
    {
        ensure_configured();
        begin_trace(IcuQueueAction::ProgramPaused);
        commit_ready_fetch(); begin_fetch_if_possible(); age_pending_fetches();
        age_synchronized_notifications(); finish_trace();
    }
    std::size_t queue_control_wait_cycles() const noexcept { return queue_control_wait_cycles_; }
    std::size_t queue_control_physical_cycles() const noexcept { return queue_control_physical_cycles_; }
    std::size_t queue_controls_retired() const noexcept { return queue_controls_.retired(); }

    bool raw_macro_ready() const noexcept
    {
        if(task_owned_ && !task_preparing_ && !task_running_)return true;
        return macro_ready_impl();
    }
    bool macro_ready_impl() const noexcept {
        return raw_macro_mode_ && static_cast<bool>(macro_decoder_)
            && macro_decoder_->primed()
            && queue_controls_.primed()
            && (!macro_decoder_->has_pending_cycle_zero()
                || active_macro_count_ == MacroContextDepth);
    }

    void prefetch_raw_macro()
    {
        materialize_mem_macros();
        if (!raw_macro_mode_ || !static_cast<bool>(macro_decoder_))
            throw StaticScheduleError(
                "ICU queue is not configured for a raw Macro image");
        // The issue clock is stopped during priming. Finish the initial
        // cycle-zero admission without pre-allocating far-future contexts.
        accept_decoded_macro(macro_decoder_->tick(
            0, active_macro_count_, MacroContextDepth,
            earliest_active_macro_release_cycle()), false);
        queue_controls_.prime_cycle();
    }

    const IcuMacroDecoderStatistics& macro_decoder_statistics() const noexcept
    {
        static const IcuMacroDecoderStatistics empty{};
        return static_cast<bool>(macro_decoder_)
            ? macro_decoder_->statistics() : empty;
    }

    IcuMacroDdbLayout macro_ddb_layout() const noexcept
    {
        return static_cast<bool>(macro_decoder_)
            ? macro_decoder_->ddb_layout() : IcuMacroDdbLayout{};
    }

    void write_imem(std::size_t address, FuncInstruction instruction)
    {
        if constexpr (QueueRole == IcuQueueRole::Legacy) {
            write_imem(address, Entry {std::in_place_type<FuncInstruction>,
                                    std::move(instruction)});
        } else {
            write_imem(address, encode_native_word(instruction));
        }
    }

    void write_imem_control(
        std::size_t address, IcuControlInstruction instruction)
    {
        if constexpr (QueueRole == IcuQueueRole::Legacy) {
            write_imem(address,
                Entry {std::in_place_type<IcuControlInstruction>,
                    instruction});
        } else {
            write_imem(address, encode_control_word(instruction));
        }
    }

    void load_imem(std::size_t base, std::vector<Entry> program)
    {
        if (base > ImemDepth || program.size() > ImemDepth - base) {
            throw StaticScheduleError("ICU program exceeds configured i-MEM depth");
        }
        for (std::size_t index = 0; index < program.size(); ++index) {
            write_imem(base + index, std::move(program[index]));
        }
    }

    // Compatibility/configuration helper: append compiler output to local
    // i-MEM. It does not inject an instruction directly into the runtime IQ.
    void append_program(Entry entry)
    {
        const auto address = imem_.size();
        write_imem(address, std::move(entry));
        configured_ = false;
    }

    void append_program(FuncInstruction instruction)
    {
        if constexpr (QueueRole == IcuQueueRole::Legacy) {
            append_program(Entry {std::in_place_type<FuncInstruction>,
                std::move(instruction)});
        } else if constexpr (QueueRole == IcuQueueRole::C2cTx
            || QueueRole == IcuQueueRole::C2cRx
            || QueueRole == IcuQueueRole::C2cDma) {
            throw std::logic_error(
                "C2C raw ICU queues require a packed hardware packet");
        } else if constexpr (is_sxm_queue_role(QueueRole)) {
            const auto packet = isa::encode_sxm_packet(instruction);
            if (packet.size() > ImemDepth - imem_.size())
                throw StaticScheduleError("SXM i-MEM overflow");
            auto next = raw_compatibility_cycle_after(1, "native SXM");
            for (const auto& word : packet)
                append_program(word);
            commit_raw_compatibility_cycle(next);
        } else {
            const auto word = encode_native_word(instruction);
            const auto nextCompatibilityCycle =
                raw_compatibility_cycle_after(1, "native ICU instruction");
            append_program(word);
            commit_raw_compatibility_cycle(nextCompatibilityCycle);
        }
    }

    void append_control(IcuControlInstruction instruction)
    {
        if constexpr (QueueRole == IcuQueueRole::Mem || is_sxm_queue_role(QueueRole) || QueueRole == IcuQueueRole::Vxm) {
            if (instruction.opcode == IcuControlOpcode::Repeat || instruction.opcode == IcuControlOpcode::Repeat2D) {
                append_native_copies(instruction);
                return;
            }
        }
        if constexpr (QueueRole == IcuQueueRole::Legacy) {
            append_program(Entry {std::in_place_type<IcuControlInstruction>,
                instruction});
        } else {
            const auto word = encode_control_word(instruction);
            auto nextCompatibilityCycle = raw_compatibility_cycle_;
            auto nextCompatibilityCycleKnown =
                raw_compatibility_cycle_known_;
            if (nextCompatibilityCycleKnown) {
                switch (instruction.opcode) {
                case IcuControlOpcode::Nop:
                    nextCompatibilityCycle = checked_compatibility_add(
                        nextCompatibilityCycle, instruction.count,
                        "ICU NOP compatibility cursor");
                    break;
                case IcuControlOpcode::Repeat:
                    nextCompatibilityCycle = checked_compatibility_add(
                        nextCompatibilityCycle,
                        checked_compatibility_multiply(instruction.count,
                            instruction.interval,
                            "ICU Repeat compatibility cursor"),
                        "ICU Repeat compatibility cursor");
                    break;
                case IcuControlOpcode::Repeat2D:
                    nextCompatibilityCycle = checked_compatibility_add(
                        nextCompatibilityCycle,
                        repeat_2d_final_offset(instruction.repeat_2d),
                        "ICU Repeat2D compatibility cursor");
                    break;
                case IcuControlOpcode::Notify:
                    nextCompatibilityCycle = checked_compatibility_add(
                        nextCompatibilityCycle, 1,
                        "ICU Notify compatibility cursor");
                    break;
                case IcuControlOpcode::Sync:
                case IcuControlOpcode::WaitEvent:
                    // Their release time depends on an external event. An
                    // absolute legacy launch cannot be translated after one.
                    nextCompatibilityCycleKnown = false;
                    break;
                }
            }
            append_program(word);
            raw_compatibility_cycle_ = nextCompatibilityCycle;
            raw_compatibility_cycle_known_ =
                nextCompatibilityCycleKnown;
        }
    }

    // Compatibility surface used by the existing schedule builders. These
    // calls append to local i-MEM; runtime IQ entries are still produced only
    // by the modeled fetch frontend.
    void push_instruction(FuncInstruction instruction)
    {
        append_program(instruction);
        host_last_native_=std::move(instruction);
    }

    void push_nop(std::size_t cycles)
    {
        if (cycles != 0) append_control(IcuControlInstruction::Nop(cycles));
    }

    void push_repeat(IcuRepeat repeat)
    {
        if (repeat.count != 0) {
            append_control(IcuControlInstruction::Repeat(
                repeat.count, repeat.interval, repeat.address_stride));
        }
    }

    void push_repeat_2d(IcuRepeat2D repeat)
    {
        append_control(IcuControlInstruction::Repeat2D(repeat));
    }

    void push_macro(
        IcuMacroSchedule schedule, FuncInstruction instruction)
    {
        if constexpr (QueueRole == IcuQueueRole::Mem) {
            if (launched_ || !imem_.empty() || !raw_imem_.empty())
                throw StaticScheduleError("cannot mix MEM macro and another program");
            (void)IcuActiveMacroContextCodec256<MemInstruction>::pack_initial(schedule,instruction);
            pending_mem_macros_.push_back({schedule,std::move(instruction)});
        } else if constexpr (QueueRole != IcuQueueRole::Legacy) {
            throw std::invalid_argument(
                "legacy ICU macro entries are not encoded on FU raw-word queues");
        } else {
            validate_macro_schedule(schedule);
            append_program(Entry {std::in_place_type<
                IcuMacroInstruction<FuncInstruction>>,
                IcuMacroInstruction<FuncInstruction> {
                    schedule, std::move(instruction)}});
        }
    }

    void push_mem_stream_nd(IcuMemStreamNdSchedule schedule,
        FuncInstruction instruction)
    {
        if constexpr (QueueRole != IcuQueueRole::Legacy) {
            throw std::invalid_argument(
                "legacy MEM_STREAM_ND is not encoded on FU raw-word queues");
        } else if constexpr (!std::is_same_v<FuncInstruction, MemInstruction>) {
            throw std::invalid_argument(
                "MEM_STREAM_ND is valid only on a MEM ICU queue");
        } else {
            if (schedule.induction_target != IcuInductionTarget::None
                && schedule.induction_target
                    != IcuInductionTarget::MemAddress)
                throw std::invalid_argument(
                    "MEM_STREAM_ND requires MEM-address induction");
            schedule.induction_target = IcuInductionTarget::MemAddress;
            validate_stream_nd_schedule(schedule);
            append_program(Entry {std::in_place_type<
                IcuStreamNdInstruction<FuncInstruction>>,
                IcuStreamNdInstruction<FuncInstruction> {
                    schedule, std::move(instruction)}});
        }
    }

    void push_mem_slice_program(IcuMemSliceProgram program)
    {
        if constexpr (QueueRole != IcuQueueRole::Legacy) {
            throw std::invalid_argument(
                "legacy MEM_SLICE_PROGRAM is not encoded on FU raw-word queues");
        } else if constexpr (!std::is_same_v<FuncInstruction, MemInstruction>) {
            throw std::invalid_argument(
                "MEM_SLICE_PROGRAM is valid only on a MEM ICU queue");
        } else {
            validate_stream_program(program);
            append_program(Entry {std::in_place_type<
                IcuStreamProgramInstruction<FuncInstruction>>,
                std::move(program)});
        }
    }

    void push_mxm_stream_nd(IcuMxmStreamNdSchedule schedule,
        FuncInstruction instruction)
    {
        if constexpr (QueueRole != IcuQueueRole::Legacy) {
            throw std::invalid_argument(
                "legacy MXM_STREAM_ND is not encoded on FU raw-word queues");
        } else if constexpr (!std::is_same_v<FuncInstruction,
                          MxmControlInstruction>
            && !std::is_same_v<FuncInstruction,
                MxmDequantInstruction>) {
            throw std::invalid_argument(
                "MXM_STREAM_ND is valid only on an MXM ICU queue");
        } else {
            validate_stream_nd_schedule(schedule);
            const bool hasOperandInduction = std::any_of(
                schedule.operand_strides.begin(),
                schedule.operand_strides.begin() + schedule.rank,
                [](std::int64_t stride) { return stride != 0; });
            if (!hasOperandInduction)
                schedule.induction_target = IcuInductionTarget::None;
            if constexpr (std::is_same_v<FuncInstruction,
                              MxmDequantInstruction>) {
                if (hasOperandInduction)
                    throw std::invalid_argument(
                        "MXM dequant STREAM_ND cannot induce an operand");
            } else if (hasOperandInduction) {
                if (schedule.induction_target
                        == IcuInductionTarget::MxmWeightColumn
                    && instruction.opcode != MxmControlOpcode::IW)
                    throw std::invalid_argument(
                        "MXM load STREAM_ND induction requires IW");
                if (schedule.induction_target
                        == IcuInductionTarget::MxmAccumulatorAddress
                    && instruction.opcode != MxmControlOpcode::Compute
                    && instruction.opcode
                        != MxmControlOpcode::AccumulatorRead
                    && !(instruction.opcode == MxmControlOpcode::IS
                        && instruction.decode_operation
                            == MxmIsOperation::StreamCompute))
                    throw std::invalid_argument(
                        "MXM compute STREAM_ND induction requires compute, accumulator-read, or decode-stream-compute");
            }
            append_program(Entry {std::in_place_type<
                IcuStreamNdInstruction<FuncInstruction>>,
                IcuStreamNdInstruction<FuncInstruction> {
                    schedule, std::move(instruction)}});
        }
    }

    void push_mem_write_read_2d(MemIcuWriteRead2DInstruction instruction)
        requires(
            std::is_same_v<FuncInstruction, MemInstruction> && QueueRole == IcuQueueRole::Mem)
    {
        detail::validate_mem_icu_write_read_2d_instruction(instruction);
        const auto& d = instruction;
        const auto next_cycle = raw_compatibility_cycle_after(
            detail::mem_icu_write_read_2d_last_issue_cycle(d) + 1, "MEM read/write sweep");
        if (!next_cycle)
            throw StaticScheduleError("MEM sweep needs a known start cycle");
        std::vector<MemMacro> commands;
        for (std::size_t outer = 0; outer < d.counts[1]; ++outer) {
            for (bool read : { false, true }) {
                const auto& strides = read ? d.read_cycle_strides : d.write_cycle_strides;
                auto op = detail::expand_mem_icu_write_read_2d_instruction(d, 0, outer, read);
                const auto start = raw_compatibility_cycle_ + d.start_wait + outer * strides[1]
                    + (read ? d.read_start_offset : 0);
                commands.push_back({ { start, d.counts[0], strides[0], d.address_strides[0], 1,
                                         1, 0, IcuInductionTarget::MemAddress },
                    op });
            }
        }
        std::stable_sort(commands.begin(), commands.end(),
            [](auto& a, auto& b) { return a.schedule.start_cycle < b.schedule.start_cycle; });
        for (const auto& macro : commands)
            push_macro(macro.schedule, macro.instruction);
        commit_raw_compatibility_cycle(next_cycle);
    }

    void push_encoded_c2c_endpoint_packet(
        const C2cEndpointIcuPacket& packet)
        requires (QueueRole == IcuQueueRole::C2cTx
            || QueueRole == IcuQueueRole::C2cRx)
    {
        if constexpr (QueueRole == IcuQueueRole::C2cTx)
            (void)C2cIcuPacketCodec::decode_tx(packet);
        else
            (void)C2cIcuPacketCodec::decode_rx(packet);
        const auto nextCompatibilityCycle =
            raw_compatibility_cycle_after(1, "C2C endpoint instruction");
        append_program(packet);
        commit_raw_compatibility_cycle(nextCompatibilityCycle);
    }

    void push_encoded_c2c_dma_packet(
        const C2cDmaIcuPacket& packet)
        requires (QueueRole == IcuQueueRole::C2cDma)
    {
        (void)C2cIcuPacketCodec::decode_dma(packet);
        if (imem_.size() > ImemDepth
            || packet.words.size() > ImemDepth - imem_.size())
            throw StaticScheduleError(
                "C2C DMA packet exceeds configured local i-MEM depth");
        const auto nextCompatibilityCycle =
            raw_compatibility_cycle_after(1, "C2C DMA instruction");
        for (const auto& word : packet.words)
            append_program(word);
        commit_raw_compatibility_cycle(nextCompatibilityCycle);
    }

    // Loader-facing physical-word ingress. The caller presents a header
    // followed immediately by its continuation word. Every call writes one
    // real 96-bit local-iMEM slot.
    void push_encoded_c2c_dma_word(
        const C2cEndpointIcuPacket& word)
        requires (QueueRole == IcuQueueRole::C2cDma)
    {
        append_program(word);
    }

    void push_vxm_stream_nd(IcuVxmStreamNdSchedule schedule,
        FuncInstruction instruction)
    {
        if constexpr (QueueRole == IcuQueueRole::Vxm) {
            validate_stream_nd_schedule(schedule);
            const bool hasOperandInduction = std::any_of(
                schedule.operand_strides.begin(),
                schedule.operand_strides.begin() + schedule.rank,
                [](std::int64_t stride) { return stride != 0; });
            if (hasOperandInduction
                || schedule.induction_target != IcuInductionTarget::None)
                throw std::invalid_argument(
                    "VXM_STREAM_ND cannot induce a compact-config operand");
            if (schedule.rank > 2)
                throw std::invalid_argument(
                    "VXM host schedule supports up to two dimensions");
            const auto absoluteStartCycle = schedule.start_cycle;
            schedule.start_cycle = 0;
            const auto secondCount = schedule.rank == 2
                ? schedule.counts[1] : std::size_t {1};
            const auto secondStride = schedule.rank == 2
                ? schedule.cycle_strides[1] : std::size_t {1};
            append_raw_compatibility_start_nop(
                absoluteStartCycle, "legacy VXM_STREAM_ND");
            std::size_t next = 0;
            for (std::size_t outer=0; outer<secondCount; ++outer)
                for (std::size_t inner=0; inner<schedule.counts[0]; ++inner) {
                    const auto at=outer*secondStride+inner*schedule.cycle_strides[0];
                    if (at<next) throw StaticScheduleError("overlapping native issues");
                    push_nop(at-next);
                    push_instruction(instruction);
                    next=at+1;
                }
        } else if constexpr (QueueRole != IcuQueueRole::Legacy) {
            throw std::invalid_argument(
                "legacy VXM_STREAM_ND is not encoded on FU raw-word queues");
        } else if constexpr (!std::is_same_v<FuncInstruction,
                          VxmCompactInstruction>) {
            throw std::invalid_argument(
                "VXM_STREAM_ND is valid only on a VXM ICU queue");
        } else {
            validate_stream_nd_schedule(schedule);
            const bool hasOperandInduction = std::any_of(
                schedule.operand_strides.begin(),
                schedule.operand_strides.begin() + schedule.rank,
                [](std::int64_t stride) { return stride != 0; });
            if (hasOperandInduction
                || schedule.induction_target != IcuInductionTarget::None)
                throw std::invalid_argument(
                    "VXM_STREAM_ND cannot induce a compact-config operand");
            append_program(Entry {std::in_place_type<
                IcuStreamNdInstruction<FuncInstruction>>,
                IcuStreamNdInstruction<FuncInstruction> {
                    schedule, std::move(instruction)}});
        }
    }

    void push_sxm_tile_program(IcuSxmTileProgramSchedule schedule,
        FuncInstruction instruction)
    {
        if constexpr (is_sxm_queue_role(QueueRole)) {
            validate_stream_nd_schedule(schedule);
            const bool hasOperandInduction = std::any_of(
                schedule.operand_strides.begin(),
                schedule.operand_strides.begin() + schedule.rank,
                [](std::int64_t stride) { return stride != 0; });
            if (hasOperandInduction
                || schedule.induction_target != IcuInductionTarget::None)
                throw std::invalid_argument(
                    "SXM_TILE_PROGRAM cannot induce an instruction field");
            if (schedule.rank > 2)
                throw std::invalid_argument(
                    "SXM host schedule supports up to two dimensions");
            const auto absoluteStartCycle = schedule.start_cycle;
            schedule.start_cycle = 0;
            const auto secondCount = schedule.rank == 2
                ? schedule.counts[1] : std::size_t {1};
            const auto secondStride = schedule.rank == 2
                ? schedule.cycle_strides[1] : std::size_t {1};
            append_raw_compatibility_start_nop(
                absoluteStartCycle, "legacy SXM_TILE_PROGRAM");
            std::size_t next = 0;
            for (std::size_t outer=0; outer<secondCount; ++outer)
                for (std::size_t inner=0; inner<schedule.counts[0]; ++inner) {
                    const auto at=outer*secondStride+inner*schedule.cycle_strides[0];
                    if (at<next) throw StaticScheduleError("overlapping native issues");
                    push_nop(at-next);
                    push_instruction(instruction);
                    next=at+1;
                }
        } else if constexpr (QueueRole != IcuQueueRole::Legacy) {
            throw std::invalid_argument(
                "legacy SXM_TILE_PROGRAM is not encoded on FU raw-word queues");
        } else if constexpr (!std::is_same_v<FuncInstruction, SxmInstruction>) {
            throw std::invalid_argument(
                "SXM_TILE_PROGRAM is valid only on an SXM ICU queue");
        } else {
            validate_stream_nd_schedule(schedule);
            const bool hasOperandInduction = std::any_of(
                schedule.operand_strides.begin(),
                schedule.operand_strides.begin() + schedule.rank,
                [](std::int64_t stride) { return stride != 0; });
            if (hasOperandInduction
                || schedule.induction_target != IcuInductionTarget::None)
                throw std::invalid_argument(
                    "SXM_TILE_PROGRAM cannot induce an instruction field");
            append_program(Entry {std::in_place_type<
                IcuStreamNdInstruction<FuncInstruction>>,
                IcuStreamNdInstruction<FuncInstruction> {
                    schedule, std::move(instruction)}});
        }
    }

    void push_synchronized(std::size_t count,
        std::size_t synchronization_tag, std::size_t transport_delay,
        std::int64_t address_stride,
        FuncInstruction instruction,
        std::size_t reservation_cycles = 1)
    {
        if (count == 0)
            throw std::invalid_argument(
                "ICU synchronized instruction count must be non-zero");
        if constexpr (QueueRole != IcuQueueRole::Legacy) {
            append_synchronized_packet(count, synchronization_tag,
                transport_delay, reservation_cycles, address_stride,
                instruction);
            raw_compatibility_cycle_known_ = false;
        } else {
            append_program(Entry {std::in_place_type<
                IcuSynchronizedInstruction<FuncInstruction>>,
                IcuSynchronizedInstruction<FuncInstruction> {count,
                    synchronization_tag, transport_delay, reservation_cycles,
                    address_stride, std::move(instruction)}});
        }
    }

    std::optional<FuncInstruction> dispatch_next()
    {
        if(task_owned_ && !task_running_) {
            notify_emitted_=false;begin_trace(IcuQueueAction::ProgramPaused);finish_trace();return std::nullopt;
        }
        auto result=tick();
        if constexpr(std::is_same_v<FuncInstruction,MemInstruction>) {
            if(result && task_output_queue_ && result->opcode==MemOpcode::Write) {
                result->expert_task_generation=task_parameters_.generation;result->expert_task_id=task_parameters_.task_id;
            }
        }
        return result;
    }

    // Physical response capture remains live while all execution coordinates,
    // decoder FSMs, loop state and logical deadlines are held.
    void hold_compute_cycle()
    {
        ensure_configured();
        notify_emitted_ = false;
        begin_trace(IcuQueueAction::ProgramPaused);
        if (raw_macro_mode_) {
            macro_decoder_->hold_cycle();
        } else {
            commit_ready_fetch();
            age_pending_fetches();
        }
        age_synchronized_notifications();
        finish_trace();
    }

    // Arms the configured local i-MEM/IQ state without consuming a cycle.
    // Cross-queue producers use this before delivering a cycle-zero event so
    // lazy queue launch cannot clear a notification that hardware has already
    // presented.
    void launch()
    {
        ensure_configured();
    }

    void configure(IcuProgramDescriptor descriptor)
    {
        if (descriptor.base_pc > ImemDepth
            || descriptor.instruction_count
                > ImemDepth - descriptor.base_pc
            || descriptor.base_pc + descriptor.instruction_count
                > imem_.size()) {
            throw StaticScheduleError(
                "ICU program descriptor exceeds initialized local i-MEM");
        }
        reset_execution();
        short_nop_slots_ = 0;
        fetch_pc_ = descriptor.base_pc;
        program_end_pc_ = descriptor.base_pc + descriptor.instruction_count;
        configured_ = true;
        launched_ = true;
    }

    std::size_t short_nop_slots() const noexcept { return short_nop_slots_; }

    void configure_short_nops(std::size_t words, std::size_t slots)
        requires (QueueRole == IcuQueueRole::Vxm)
    {
        if (!slots || (slots-1)/3+1 != words || words > imem_.size())
            throw StaticScheduleError("invalid VXM short-NOP extent");
        std::size_t records = 0;
        for (std::size_t pc=0; pc<slots;) {
            const auto head = read_imem(pc/3).lanes[pc%3];
            const unsigned length = (head & 3u) == 1 ? 1 : 3;
            if (length > slots-pc)
                throw StaticScheduleError("truncated VXM short-NOP record");
            pc += length;
            ++records;
        }
        const auto last = read_imem(words-1);
        for (auto i=slots; i<3*words; ++i)
            if (last.lanes[i%3]) throw StaticScheduleError("nonzero VXM padding");
        configure({0,words});
        short_nop_slots_ = program_end_pc_ = slots;
        short_records_left_ = records;
    }

    // Read committed physical storage without fetching or executing it.
    Entry read_committed_imem(std::size_t address) const { return read_imem(address); }
    bool frontend_ready() const {
        if(task_owned_ && !task_preparing_ && !task_running_)return true;
        if (raw_macro_mode_) return raw_macro_ready();
        return configured_ && pending_fetches_.empty()
            && (fetch_pc_ == program_end_pc_ || iq_.size() == IqDepth);
    }
    void prime_frontend_cycle() {
        if (raw_macro_mode_) { if (!raw_macro_ready()) prefetch_raw_macro(); return; }
        if (!configured_ || frontend_ready()) return;
        commit_ready_fetch(); begin_fetch_if_possible(); age_pending_fetches();
    }

    // A resource owner can hold command execution while the finite frontend
    // keeps fetching. Clear the previous issue trace even when IQ is full.
    void hold_and_prefetch_cycle() {
        if(task_owned_ && !task_preparing_ && !task_running_){begin_trace(IcuQueueAction::ProgramPaused);finish_trace();return;}
        ensure_configured();
        notify_emitted_ = false;
        begin_trace(IcuQueueAction::ProgramPaused);
        prime_frontend_cycle();
        age_synchronized_notifications();
        finish_trace();
    }

    void configure_all()
    {
        configure(IcuProgramDescriptor {0, imem_.size()});
    }

    // Represents compiler/loader controlled pre-launch time. Each call is one
    // frontend cycle: a local i-MEM read completes after FetchLatency cycles.
    void prefetch_only()
    {
        ensure_configured();
        begin_trace(IcuQueueAction::PrefetchOnly);
        commit_ready_fetch();
        begin_fetch_if_possible();
        age_pending_fetches();
        finish_trace();
        age_synchronized_notifications();
        ++cycle_;
    }

    std::optional<FuncInstruction> tick()
    {
        ensure_configured();
        if (raw_macro_mode_) return tick_raw_macro();
        notify_emitted_ = false;
        begin_trace(IcuQueueAction::Idle);
        commit_ready_fetch();

        auto result = dispatch_ready_entry();

        begin_fetch_if_possible();
        age_pending_fetches();
        finish_trace();
        age_synchronized_notifications();
        ++cycle_;
        return result;
    }

    // While the executable program is held for a runtime dependency, this mode
    // advances the fetch frontend and relative notification ages, and permits
    // only an in-order MEM_WRITE_SYNC already at the queue head to make
    // progress. Ordinary program state and logical time do not advance, and
    // the synchronized packet never bypasses an earlier command in the same
    // i-MEM stream.
    std::optional<FuncInstruction> tick_transport_only()
    {
        if constexpr (QueueRole != IcuQueueRole::Mem) {
            throw std::logic_error(
                "transport-only ticking is defined only for MEM ICU queues");
        } else {
            ensure_configured();
            if (raw_macro_mode_) {
                hold_compute_cycle();
                return std::nullopt;
            }
            notify_emitted_ = false;
            begin_trace(IcuQueueAction::ProgramPaused);
            commit_ready_fetch();

            auto result = std::optional<FuncInstruction> {};
            if (synchronized_instruction_.has_value()
                || (!iq_.empty()
                    && is_synchronized_entry(iq_.front()))) {
                result = tick_synchronized();
            }

            begin_fetch_if_possible();
            age_pending_fetches();
            finish_trace();
            age_synchronized_notifications();
            return result;
        }
    }

    std::optional<FuncInstruction> dispatch()
    {
        return tick();
    }

    void set_external_event_probe(std::function<bool(std::size_t)> probe) {external_event_probe_=std::move(probe);}
    void notify()
    {
        ++notification_tokens_;
    }

    void notify(std::size_t synchronization_tag)
    {
        synchronized_notifications_.push_back(
            TaggedNotification {synchronization_tag, 0});
    }

    bool take_notify()
    {
        const auto emitted = notify_emitted_;
        notify_emitted_ = false;
        return emitted;
    }

    // The shared C2C receive path has no payload buffer between the SR fabric
    // and MEM.  Do not admit a vector until the matching MEM_WRITE_SYNC is at
    // the queue head (or already active); otherwise an early RX token can be
    // latched while its transient stream payload passes the destination.
    bool accepts_synchronized_notification(
        std::size_t synchronization_tag) const
    {
        if constexpr (QueueRole != IcuQueueRole::Mem) {
            return false;
        } else {
            if (synchronized_instruction_.has_value())
                return synchronized_instruction_->synchronization_tag
                    == synchronization_tag;
            if (nop_remaining_ != 0 || repeat_remaining_ != 0
                || repeat_2d_active_ || (active_macro_count_ != 0)
                || !active_stream_nd_.empty()
                || iq_.empty())
                return false;
            if (detail::raw_icu_opcode(iq_.front())
                != isa::IcuCommandOpcode::Extended)
                return false;
            if (detail::raw_icu_extended_subtype(iq_.front())
                != kSynchronizedExtendedSubtype)
                return false;
            return decode_synchronized_header(iq_.front())
                       .synchronization_tag
                == synchronization_tag;
        }
    }

    bool blocked_on_sync() const
    {
        if (raw_macro_mode_) {
            const auto* control=queue_controls_.cached_due(cycle_);
            return control && ((control->opcode == IcuControlOpcode::Sync && !notification_tokens_)
                || (control->opcode == IcuControlOpcode::WaitEvent
                    && !has_tagged_notification(control->operand)));
        }
        if (nop_remaining_ != 0 || repeat_remaining_ != 0
            || repeat_2d_active_
            || active_macro_count_ != 0
            || !active_stream_nd_.empty()) {
            return false;
        }
        auto lacksTaggedNotification = [&](std::size_t tag) {
            return std::none_of(synchronized_notifications_.begin(),
                synchronized_notifications_.end(),
                [&](const TaggedNotification& notification) {
                    return notification.tag == tag;
                });
        };
        if (synchronized_instruction_.has_value()) {
            return synchronized_waiting_
                && lacksTaggedNotification(
                    synchronized_instruction_->synchronization_tag);
        }
        if (iq_.empty()) return false;
        if constexpr (QueueRole == IcuQueueRole::Legacy) {
            if (const auto* descriptor = std::get_if<
                    IcuSynchronizedInstruction<FuncInstruction>>(
                        &iq_.front()))
                return lacksTaggedNotification(
                    descriptor->synchronization_tag);
            const auto* control =
                std::get_if<IcuControlInstruction>(&iq_.front());
            if (control == nullptr) return false;
            if (control->opcode == IcuControlOpcode::Sync)
                return notification_tokens_ == 0;
            if (control->opcode != IcuControlOpcode::WaitEvent)
                return false;
            return lacksTaggedNotification(control->event_tag);
        } else {
            if (detail::raw_icu_opcode(iq_.front())
                != isa::IcuCommandOpcode::Extended)
                return false;
            const auto subtype =
                detail::raw_icu_extended_subtype(iq_.front());
            if (subtype == kSyncExtendedSubtype)
                return notification_tokens_ == 0;
            if (subtype == kSynchronizedExtendedSubtype)
                return lacksTaggedNotification(
                    decode_synchronized_header(iq_.front())
                        .synchronization_tag);
            if (subtype != kWaitEventExtendedSubtype)
                return false;
            const auto control = decode_control_word(iq_.front());
            return lacksTaggedNotification(control.event_tag);
        }
    }

    // True only when this queue has reached the matching tagged barrier and
    // still lacks its release token.  Runtime page synchronization uses this
    // to rendezvous producer and consumer ICUs before releasing an epoch;
    // merely latching a token in a queue that is still executing an earlier
    // command would let another ICU run ahead of its data source.
    bool blocked_on_event(std::size_t event_tag) const
    {
        if (raw_macro_mode_) {
            const auto* control=queue_controls_.cached_due(cycle_);
            return control && control->opcode == IcuControlOpcode::WaitEvent
                && control->operand == event_tag && !has_tagged_notification(event_tag);
        }
        if (synchronized_instruction_.has_value()
            || nop_remaining_ != 0 || repeat_remaining_ != 0
            || repeat_2d_active_ || (active_macro_count_ != 0)
            || !active_stream_nd_.empty()
            || iq_.empty())
            return false;
        const auto lacksNotification = [&]() {
            return std::none_of(synchronized_notifications_.begin(),
                synchronized_notifications_.end(),
                [&](const TaggedNotification& notification) {
                    return notification.tag == event_tag;
                });
        };
        if constexpr (QueueRole == IcuQueueRole::Legacy) {
            const auto* control =
                std::get_if<IcuControlInstruction>(&iq_.front());
            return control != nullptr
                && control->opcode == IcuControlOpcode::WaitEvent
                && control->event_tag == event_tag
                && lacksNotification();
        } else {
            if (detail::raw_icu_opcode(iq_.front())
                    != isa::IcuCommandOpcode::Extended
                || detail::raw_icu_extended_subtype(iq_.front())
                    != kWaitEventExtendedSubtype)
                return false;
            const auto control = decode_control_word(iq_.front());
            return control.event_tag == event_tag && lacksNotification();
        }
    }

    // Raw i-MEM surface for pager clients. A packet is appended as its two
    // physical words after validating both the synchronized header and the
    // native word. It is intentionally available only on the MEM queue.
    using EncodedSynchronizedPacket = std::array<Entry, 2>;
    static constexpr std::size_t synchronized_packet_word_count = 2;

    static Entry encode_control_raw_word(
        const IcuControlInstruction& instruction)
        requires (QueueRole != IcuQueueRole::Legacy)
    {
        return encode_control_word(instruction);
    }

    static IcuControlInstruction decode_control_raw_word(
        const Entry& word)
        requires (QueueRole != IcuQueueRole::Legacy)
    {
        return decode_control_word(word);
    }

    static EncodedSynchronizedPacket encode_synchronized_raw_packet(
        std::size_t count, std::size_t synchronization_tag,
        std::size_t transport_delay, std::int64_t address_stride,
        const FuncInstruction& instruction,
        std::size_t reservation_cycles = 1)
    {
        if constexpr (QueueRole != IcuQueueRole::Mem) {
            throw std::logic_error(
                "raw synchronized packets are only defined for MEM ICU queues");
        } else {
            if (instruction.opcode != MemOpcode::Write
                && instruction.opcode != MemOpcode::Read)
                throw std::invalid_argument(
                    "MEM synchronized packet must carry a read or write template");
            return {encode_synchronized_header(count, synchronization_tag,
                        transport_delay, reservation_cycles, address_stride),
                encode_native_word(instruction)};
        }
    }

    void push_encoded_synchronized_packet(
        const EncodedSynchronizedPacket& packet)
    {
        if constexpr (QueueRole != IcuQueueRole::Mem) {
            throw std::logic_error(
                "raw synchronized packets are only accepted by MEM ICU queues");
        } else {
            insert_encoded_synchronized_packet(imem_.size(), packet);
        }
    }

    // Linker surface for placing a two-word MEM_READ_SYNC/MEM_WRITE_SYNC packet into an
    // already assembled, but not launched, local i-MEM image. Insertion is
    // atomic and may occur only at a coarse-instruction packet boundary.
    void insert_encoded_synchronized_packet(std::size_t address,
        const EncodedSynchronizedPacket& packet)
    {
        if constexpr (QueueRole != IcuQueueRole::Mem) {
            throw std::logic_error(
                "raw synchronized packets are only accepted by MEM ICU queues");
        } else {
            (void)decode_synchronized_header(packet[0]);
            if (detail::raw_icu_opcode(packet[1])
                != isa::IcuCommandOpcode::Instruction)
                throw std::logic_error(
                    "synchronized MEM template is not a native FU word");
            const auto instruction = decode_native_word(packet[1]);
            if (instruction.opcode != MemOpcode::Write
                && instruction.opcode != MemOpcode::Read)
                throw std::logic_error(
                    "synchronized MEM packet must carry a read or write template");
            if (launched_)
                throw StaticScheduleError(
                    "ICU local i-MEM cannot be modified after program launch");
            if (address > imem_.size())
                throw StaticScheduleError(
                    "ICU synchronized insertion address is outside local i-MEM");
            if (imem_.size() > ImemDepth
                || kSynchronizedPacketWordCount
                    > ImemDepth - imem_.size())
                throw StaticScheduleError(
                    "ICU synchronized packet exceeds configured local i-MEM depth");
            validate_imem_packet_boundary(address);

            auto updated = imem_;
            updated.insert(updated.begin()
                    + static_cast<std::ptrdiff_t>(address),
                kSynchronizedPacketWordCount, std::nullopt);
            updated[address] = packet[0];
            updated[address + 1] = packet[1];
            imem_.swap(updated);
            configured_ = false;
            raw_compatibility_cycle_known_ = false;
        }
    }

    bool done() const
    {
        if (!pending_mem_macros_.empty()) return false;
        if(task_owned_ && !task_running_)return true;
        if (!configured_) {
            return imem_.empty() && raw_imem_.empty();
        }
        if (raw_macro_mode_)
            return static_cast<bool>(macro_decoder_) && macro_decoder_->done()
                && active_macro_count_ == 0 && queue_controls_.done()
                && cycle_ >= queue_control_end_cycle_;
        return fetch_pc_ == program_end_pc_
            && pending_fetches_.empty()
            && iq_.empty()
            && nop_remaining_ == 0
            && repeat_remaining_ == 0
            && !repeat_2d_active_ && active_macro_count_ == 0
            && active_stream_nd_.empty()
            && !synchronized_instruction_.has_value();
    }

    bool running() const { return !done(); }
    bool underflowed() const noexcept { return underflowed_; }
    std::size_t cycle() const noexcept { return cycle_; }
    std::size_t imem_occupancy() const noexcept
    {
        return raw_macro_mode_ ? raw_macro_word_count_ : imem_.size();
    }
    std::size_t iq_occupancy() const noexcept { return iq_.size(); }
    std::size_t pending_fetch_count() const noexcept
    {
        return pending_fetches_.size();
    }
    std::size_t fetch_pc() const noexcept { return fetch_pc_; }
    std::size_t fetched_count() const noexcept
    {
        return raw_macro_mode_ && static_cast<bool>(macro_decoder_)
            ? macro_decoder_->statistics().fetched_words : fetched_count_;
    }
    std::size_t issued_count() const noexcept { return issued_count_; }
    std::size_t active_macro_count() const noexcept { return active_macro_count_; }
    std::size_t synchronized_issued_count() const noexcept
    {
        return synchronized_issued_count_;
    }
    std::size_t synchronized_completed_count() const noexcept
    {
        return synchronized_completed_count_;
    }
    std::size_t peak_active_macros() const noexcept
    {
        return peak_active_macros_;
    }
    const IcuQueueCycleTrace& last_trace() const noexcept
    {
        return last_trace_;
    }
    const std::optional<FuncInstruction>& last_dispatched() const noexcept
    {
        return last_dispatched_;
    }
    std::size_t free_iq_entries() const noexcept
    {
        return IqDepth - iq_.size() - pending_fetch_count();
    }
    std::size_t pending_issue_cycles() const noexcept
    {
        if (repeat_remaining_ == 0) {
            if (repeat_2d_active_)
                return nop_remaining_ + repeat_2d_cooldown_
                    + repeat_2d_remaining_points();
            return nop_remaining_;
        }
        return nop_remaining_ + repeat_cooldown_ + 1
            + (repeat_remaining_ - 1) * repeat_interval_;
    }
    std::size_t queued_count() const noexcept
    {
        if (!configured_) {
            return imem_.size();
        }
        if (raw_macro_mode_ && static_cast<bool>(macro_decoder_))
            return (macro_decoder_->done() ? 0
                    : macro_decoder_->command_count()
                        - macro_decoder_->decoded_count()
                        + macro_decoder_->pending_decoded_contexts())
                + macro_remaining_points();
        return iq_.size() + pending_fetches_.size()
            + (short_nop_slots_ ? short_records_left_ : program_end_pc_ - fetch_pc_)
            + repeat_remaining_ + nop_remaining_
            + repeat_2d_remaining_points()
            + macro_remaining_points()
            + stream_nd_remaining_points()
            + synchronized_remaining_;
    }

private:
    // Legacy host-side convenience for uncompressed native queues. Only the
    // resulting native words and timing NOPs are visible to the device.
    void append_native_copies(const IcuControlInstruction& command)
    {
        if (!host_last_native_)
            throw StaticScheduleError("repeat builder needs a native instruction");
        const auto base = *host_last_native_;
        IcuRepeat2D d = command.repeat_2d;
        if (command.opcode == IcuControlOpcode::Repeat) {
            if (command.count >= ImemDepth)
                throw StaticScheduleError("native copies exceed i-MEM");
            d = { command.count + 1, command.interval, command.address_stride, 1, 1, 0,
                QueueRole == IcuQueueRole::Mem ? IcuInductionTarget::MemAddress
                                               : IcuInductionTarget::None };
        }
        if (!d.inner_count || !d.outer_count || !d.inner_interval || !d.outer_interval
            || d.inner_count > ImemDepth / d.outer_count)
            throw StaticScheduleError("invalid native copy dimensions");
        // A nonzero address step must fit the physical SRAM range on its first use.
        if constexpr (QueueRole == IcuQueueRole::Mem) {
            auto valid_step = [](std::size_t n, std::int64_t step) {
                const auto limit = static_cast<std::int64_t>(hw::kSramDepthRows);
                return n <= 1 || (step > -limit && step < limit);
            };
            if (!valid_step(d.inner_count, d.inner_stride)
                || !valid_step(d.outer_count, d.outer_stride))
                throw StaticScheduleError("MEM native copy address stride exceeds SRAM");
        } else if ((d.inner_count > 1 && d.inner_stride)
            || (d.outer_count > 1 && d.outer_stride)) {
            throw StaticScheduleError("native FU has no address induction");
        }
        auto end = repeat_2d_final_offset(d);
        auto next_cycle = raw_compatibility_cycle_after(end, "native copies");
        std::vector<Entry> image;
        std::size_t previous = 0;
        auto last = base;
        for (std::size_t outer = 0; outer < d.outer_count; ++outer) {
            for (std::size_t inner = 0; inner < d.inner_count; ++inner) {
                if (!inner && !outer)
                    continue;
                const auto at = outer * d.outer_interval + inner * d.inner_interval;
                if (at <= previous)
                    throw StaticScheduleError("overlapping native copies");
                if (at > previous + 1)
                    image.push_back(
                        encode_control_word(IcuControlInstruction::Nop(at - previous - 1)));
                auto delta = static_cast<std::int64_t>(outer) * d.outer_stride
                    + static_cast<std::int64_t>(inner) * d.inner_stride;
                last = detail::apply_icu_repeat_2d_stride(base, d.induction_target, delta);
                if constexpr (is_sxm_queue_role(QueueRole)) {
                    auto packet = isa::encode_sxm_packet(last);
                    image.insert(image.end(), packet.begin(), packet.end());
                } else
                    image.push_back(encode_native_word(last));
                if (image.size() > ImemDepth - imem_.size())
                    throw StaticScheduleError("native copies exceed i-MEM");
                previous = at;
            }
        }
        for (const auto& word : image)
            append_program(word);
        host_last_native_ = last;
        commit_raw_compatibility_cycle(next_cycle);
    }
    static constexpr std::uint8_t kRepeat2DExtendedSubtype = 1;
    std::function<bool(std::size_t)> external_event_probe_{};
    static constexpr std::uint8_t kSyncExtendedSubtype = 3;
    static constexpr std::uint8_t kNotifyExtendedSubtype = 4;
    static constexpr std::uint8_t kWaitEventExtendedSubtype = 5;
    static constexpr std::uint8_t kSynchronizedExtendedSubtype = 6;
    static constexpr std::size_t kExtendedSubtypeOffset = 88;
    static constexpr unsigned kExtendedSubtypeBits = 4;
    static constexpr std::size_t kExtendedTagOffset = 2;
    static constexpr unsigned kExtendedTagBits = 64;
    static constexpr std::size_t kSynchronizedPacketWordCount = 2;

    // SYNCHRONIZED word 0 (one fixed-width FU raw word):
    //   [1:0]   Extended envelope
    //   [17:2]  issue count minus one
    //   [33:18] notification tag
    //   [49:34] transport delay
    //   [63:50] signed native-address stride
    //   [87:64] reserved queue window minus one
    //   [91:88] subtype 6
    // Word 1 is a normal Instruction-envelope native FU template.
    struct DecodedSynchronizedHeader {
        std::size_t count{0};
        std::size_t synchronization_tag{0};
        std::size_t transport_delay{0};
        std::size_t reservation_cycles{1};
        std::int64_t address_stride{0};
    };

    static Entry encode_synchronized_header(std::size_t count,
        std::size_t synchronizationTag, std::size_t transportDelay,
        std::size_t reservationCycles, std::int64_t addressStride)
    {
        static_assert(QueueRole != IcuQueueRole::Legacy);
        constexpr auto kMaxCount = std::size_t {1} << 16;
        constexpr auto kMax16 = std::size_t {0xffff};
        constexpr auto kMaxReservation = std::size_t {1} << 24;
        constexpr auto kStrideMin = -(std::int64_t {1} << 13);
        constexpr auto kStrideMax = (std::int64_t {1} << 13) - 1;
        if (count == 0 || count > kMaxCount)
            throw std::out_of_range(
                "ICU synchronized count does not fit raw command");
        if (synchronizationTag > kMax16)
            throw std::out_of_range(
                "ICU synchronized tag does not fit raw command");
        if (transportDelay > kMax16)
            throw std::out_of_range(
                "ICU synchronized transport delay does not fit raw command");
        if (reservationCycles == 0 || reservationCycles > kMaxReservation)
            throw std::out_of_range(
                "ICU synchronized reservation does not fit raw command");
        if (addressStride < kStrideMin || addressStride > kStrideMax)
            throw std::out_of_range(
                "ICU synchronized address stride does not fit raw command");

        Entry word{};
        detail::write_raw_icu_bits(word, 0, 2,
            static_cast<std::uint8_t>(isa::IcuCommandOpcode::Extended));
        detail::write_raw_icu_bits(word, 2, 16, count - 1);
        detail::write_raw_icu_bits(word, 18, 16, synchronizationTag);
        detail::write_raw_icu_bits(word, 34, 16, transportDelay);
        constexpr auto kStrideMask = (std::uint64_t {1} << 14) - 1;
        detail::write_raw_icu_bits(word, 50, 14,
            static_cast<std::uint64_t>(addressStride) & kStrideMask);
        detail::write_raw_icu_bits(word, 64, 24, reservationCycles - 1);
        detail::write_raw_icu_bits(word, kExtendedSubtypeOffset,
            kExtendedSubtypeBits, kSynchronizedExtendedSubtype);
        return word;
    }

    static DecodedSynchronizedHeader decode_synchronized_header(
        const Entry& word)
    {
        static_assert(QueueRole != IcuQueueRole::Legacy);
        if (detail::raw_icu_opcode(word)
                != isa::IcuCommandOpcode::Extended
            || detail::raw_icu_extended_subtype(word)
                != kSynchronizedExtendedSubtype)
            throw std::logic_error(
                "encoded ICU raw word is not a synchronized header");
        if (!detail::raw_icu_bits_are_zero(word, 92, InstructionBits))
            throw std::logic_error(
                "encoded ICU synchronized header has non-zero reserved bits");

        constexpr auto kStrideWidth = 14U;
        constexpr auto kStrideSign =
            std::uint64_t {1} << (kStrideWidth - 1);
        constexpr auto kStrideMask =
            (std::uint64_t {1} << kStrideWidth) - 1;
        const auto strideBits =
            detail::read_raw_icu_bits(word, 50, kStrideWidth);
        const auto stride = (strideBits & kStrideSign) == 0
            ? static_cast<std::int64_t>(strideBits)
            : -static_cast<std::int64_t>(
                ((~strideBits) & kStrideMask) + 1);
        return DecodedSynchronizedHeader {
            static_cast<std::size_t>(
                detail::read_raw_icu_bits(word, 2, 16)) + 1,
            static_cast<std::size_t>(
                detail::read_raw_icu_bits(word, 18, 16)),
            static_cast<std::size_t>(
                detail::read_raw_icu_bits(word, 34, 16)),
            static_cast<std::size_t>(
                detail::read_raw_icu_bits(word, 64, 24)) + 1,
            stride};
    }

    static void validate_native_instruction_role(
        const FuncInstruction& instruction)
    {
        if constexpr (QueueRole == IcuQueueRole::MxmLoad) {
            const auto isLoadInstruction =
                instruction.opcode == MxmControlOpcode::IW
                || (instruction.opcode == MxmControlOpcode::IS
                    && instruction.decode_operation
                        == MxmIsOperation::LoadActivation);
            if (!isLoadInstruction) {
                throw std::invalid_argument(
                    "MXM LOAD ICU native queue accepts only IW and "
                    "IsLoadActivation instructions");
            }
        } else if constexpr (QueueRole == IcuQueueRole::MxmCompute) {
            const auto isComputeInstruction =
                instruction.opcode == MxmControlOpcode::Compute
                || instruction.opcode == MxmControlOpcode::AccumulatorRead
                || (instruction.opcode == MxmControlOpcode::IS
                    && instruction.decode_operation
                        == MxmIsOperation::StreamCompute);
            if (!isComputeInstruction) {
                throw std::invalid_argument(
                    "MXM COMPUTE ICU native queue accepts only Compute, "
                    "AccumulatorRead, and IsStreamCompute instructions");
            }
        }
    }

    static Entry encode_native_word(const FuncInstruction& instruction)
    {
        if constexpr (QueueRole == IcuQueueRole::Legacy) {
            throw std::logic_error(
                "legacy ICU entries do not use the raw-word encoder");
        } else {
            validate_native_instruction_role(instruction);
            if constexpr (QueueRole == IcuQueueRole::Routing) return encode_routing_instruction(instruction);
            if constexpr (QueueRole == IcuQueueRole::Vxm) return isa::encode_vxm_icu_instruction(instruction);
            if constexpr (is_sxm_queue_role(QueueRole)) {
                auto packet=isa::encode_sxm_packet(instruction);
                if (packet.size()!=1) throw std::invalid_argument("multiword SXM requires the packet writer");
                return packet.front();
            }
            Entry word{};
            std::uint64_t encoded = 0;
            if constexpr (QueueRole == IcuQueueRole::Mem) {
                encoded = isa::encode_mem_instruction(instruction);
            } else if constexpr (QueueRole == IcuQueueRole::MxmLoad
                || QueueRole == IcuQueueRole::MxmCompute) {
                encoded = isa::encode_mxm_instruction(instruction);
            } else if constexpr (QueueRole == IcuQueueRole::MxmDequant) {
                encoded = isa::encode_mxm_dequant_instruction(instruction);
            } else if constexpr (QueueRole == IcuQueueRole::Vxm
                || is_sxm_queue_role(QueueRole)) {
                throw std::invalid_argument(
                    "unsupported native ICU word");
            } else if constexpr (QueueRole == IcuQueueRole::C2cTx
                || QueueRole == IcuQueueRole::C2cRx
                || QueueRole == IcuQueueRole::C2cDma) {
                throw std::invalid_argument(
                    "C2C raw queues require endpoint/DMA packets");
            }
            // Global envelope opcode Instruction is zero. The FU-native word
            // begins immediately above it at physical bit two.
            detail::write_raw_icu_bits(word, 2, 64, encoded);
            return word;
        }
    }

    static FuncInstruction decode_native_word(const Entry& word)
    {
        if constexpr (QueueRole == IcuQueueRole::Legacy) {
            throw std::logic_error(
                "legacy ICU entries do not use the raw-word decoder");
        } else if constexpr (QueueRole == IcuQueueRole::Routing) {
            return decode_routing_instruction(word);
        } else if constexpr (QueueRole == IcuQueueRole::Mem) {
            if (!detail::raw_icu_bits_are_zero(
                    word, 66, InstructionBits))
                throw std::logic_error(
                    "encoded MEM ICU native word has non-zero reserved bits");
            return isa::decode_mem_instruction(
                detail::read_raw_icu_bits(word, 2, 64));
        } else if constexpr (QueueRole == IcuQueueRole::MxmLoad
            || QueueRole == IcuQueueRole::MxmCompute) {
            if (!detail::raw_icu_bits_are_zero(
                    word, 66, InstructionBits))
                throw std::logic_error(
                    "encoded MXM ICU native word has non-zero reserved bits");
            auto instruction = isa::decode_mxm_instruction(
                detail::read_raw_icu_bits(word, 2, 64));
            validate_native_instruction_role(instruction);
            return instruction;
        } else if constexpr (QueueRole == IcuQueueRole::MxmDequant) {
            if (!detail::raw_icu_bits_are_zero(
                    word, 18, InstructionBits))
                throw std::logic_error(
                    "encoded MXM dequant ICU native word has non-zero reserved bits");
            return isa::decode_mxm_dequant_instruction(
                static_cast<isa::EncodedMxmDequantInstruction>(
                    detail::read_raw_icu_bits(word, 2, 16)));
        } else if constexpr (QueueRole == IcuQueueRole::Vxm) {
            const auto packet = isa::decode_vxm_icu_instruction(word);
            if (is_vxm_topk(packet)) (void)decode_vxm_topk(packet);
            return packet;
        } else if constexpr (is_sxm_queue_role(QueueRole)) {
            return isa::decode_sxm_packet(std::span(&word,1));
        } else if constexpr (QueueRole == IcuQueueRole::C2cTx) {
            return C2cIcuPacketCodec::decode_tx(word).to_legacy();
        } else if constexpr (QueueRole == IcuQueueRole::C2cRx) {
            // SRAM placement is owned by the synchronized MEM write packet.
            return C2cIcuPacketCodec::decode_rx(word).to_legacy(0, 1);
        } else if constexpr (QueueRole == IcuQueueRole::C2cDma) {
            throw std::logic_error(
                "C2C DMA native decode requires two consecutive words");
        } else {
            static_cast<void>(word);
            throw std::invalid_argument(
                "unsupported native ICU word");
        }
    }

    static Entry encode_control_word(const IcuControlInstruction& control)
    {
        if constexpr (QueueRole == IcuQueueRole::Legacy) {
            throw std::logic_error(
                "legacy ICU entries do not use the raw-word encoder");
        } else {
            Entry word{};
            switch (control.opcode) {
            case IcuControlOpcode::Nop:
                word.lanes[0] = isa::encode_icu_nop(control.count);
                return word;
            case IcuControlOpcode::Repeat:
                word.lanes[0] = isa::encode_icu_repeat(IcuRepeat {
                    control.count, control.interval,
                    control.address_stride});
                return word;
            case IcuControlOpcode::Repeat2D: {
                const auto encoded =
                    isa::encode_icu_repeat_2d(control.repeat_2d);
                std::copy(encoded.words.begin(), encoded.words.end(),
                    word.lanes.begin());
                return word;
            }
            case IcuControlOpcode::Sync:
            case IcuControlOpcode::Notify:
            case IcuControlOpcode::WaitEvent: {
                const auto subtype = control.opcode
                        == IcuControlOpcode::Sync
                    ? kSyncExtendedSubtype
                    : control.opcode == IcuControlOpcode::Notify
                    ? kNotifyExtendedSubtype
                    : kWaitEventExtendedSubtype;
                detail::write_raw_icu_bits(word, 0, 2,
                    static_cast<std::uint8_t>(
                        isa::IcuCommandOpcode::Extended));
                detail::write_raw_icu_bits(word,
                    kExtendedTagOffset, kExtendedTagBits,
                    static_cast<std::uint64_t>(control.event_tag));
                detail::write_raw_icu_bits(word,
                    kExtendedSubtypeOffset, kExtendedSubtypeBits,
                    subtype);
                return word;
            }
            }
            throw std::logic_error("unknown ICU control opcode");
        }
    }

    static IcuControlInstruction decode_control_word(const Entry& word)
    {
        if constexpr (QueueRole == IcuQueueRole::Legacy) {
            throw std::logic_error(
                "legacy ICU entries do not use the raw-word decoder");
        } else {
            const auto opcode = detail::raw_icu_opcode(word);
            if (opcode == isa::IcuCommandOpcode::Nop) {
                if (!detail::raw_icu_bits_are_zero(
                        word, 32, InstructionBits))
                    throw std::logic_error(
                        "encoded ICU NOP has non-zero reserved bits");
                return IcuControlInstruction::Nop(
                    isa::decode_icu_nop_cycles(word.lanes[0]));
            }
            if constexpr (QueueRole == IcuQueueRole::Mem || is_sxm_queue_role(QueueRole) || QueueRole==IcuQueueRole::Vxm) {
                if (opcode==isa::IcuCommandOpcode::Repeat || (opcode==isa::IcuCommandOpcode::Extended &&
                    detail::raw_icu_extended_subtype(word)==kRepeat2DExtendedSubtype))
                    throw StaticScheduleError("repeat descriptors retired on this FU queue");
            }
            if (opcode == isa::IcuCommandOpcode::Repeat) {
                if (!detail::raw_icu_bits_are_zero(
                        word, 32, InstructionBits))
                    throw std::logic_error(
                        "encoded ICU Repeat has non-zero reserved bits");
                const auto repeat = isa::decode_icu_repeat(word.lanes[0]);
                return IcuControlInstruction::Repeat(repeat.count,
                    repeat.interval, repeat.address_stride);
            }
            if (opcode != isa::IcuCommandOpcode::Extended)
                throw std::logic_error(
                    "encoded ICU raw word is not a control command");

            const auto subtype =
                detail::raw_icu_extended_subtype(word);
            if (subtype == kRepeat2DExtendedSubtype) {
                if (!detail::raw_icu_bits_are_zero(
                        word, 92, InstructionBits))
                    throw std::logic_error(
                        "encoded ICU Repeat2D has non-zero reserved bits");
                isa::EncodedIcuRepeat2D encoded{};
                std::copy_n(word.lanes.begin(), encoded.words.size(),
                    encoded.words.begin());
                return IcuControlInstruction::Repeat2D(
                    isa::decode_icu_repeat_2d(encoded));
            }
            if (subtype != kSyncExtendedSubtype
                && subtype != kNotifyExtendedSubtype
                && subtype != kWaitEventExtendedSubtype)
                throw std::logic_error(
                    "encoded ICU Extended subtype is unsupported");
            if (!detail::raw_icu_bits_are_zero(word, 66, 88)
                || !detail::raw_icu_bits_are_zero(
                    word, 92, InstructionBits))
                throw std::logic_error(
                    "encoded ICU Extended control has non-zero reserved bits");
            const auto tag = static_cast<std::size_t>(
                detail::read_raw_icu_bits(
                    word, kExtendedTagOffset, kExtendedTagBits));
            if (subtype == kSyncExtendedSubtype)
                return IcuControlInstruction::Sync();
            if (subtype == kNotifyExtendedSubtype)
                return IcuControlInstruction::Notify();
            return IcuControlInstruction::WaitEvent(tag);
        }
    }

    void append_synchronized_packet(std::size_t count,
        std::size_t synchronizationTag, std::size_t transportDelay,
        std::size_t reservationCycles, std::int64_t addressStride,
        const FuncInstruction& instruction)
    {
        static_assert(QueueRole != IcuQueueRole::Legacy);
        // Encode both words before touching i-MEM so validation failures and
        // capacity failures can never leave a partial command behind.
        const auto header = encode_synchronized_header(count,
            synchronizationTag, transportDelay, reservationCycles,
            addressStride);
        const auto native = encode_native_word(instruction);
        if (launched_)
            throw StaticScheduleError(
                "ICU local i-MEM cannot be modified after program launch");
        if (imem_.size() > ImemDepth
            || kSynchronizedPacketWordCount
                > ImemDepth - imem_.size())
            throw StaticScheduleError(
                "ICU synchronized packet exceeds configured local i-MEM depth");

        const auto base = imem_.size();
        imem_.resize(base + kSynchronizedPacketWordCount);
        imem_[base] = header;
        imem_[base + 1] = native;
        configured_ = false;
    }

    static std::size_t checked_compatibility_add(std::size_t lhs,
        std::size_t rhs, const char* command)
    {
        if (rhs > std::numeric_limits<std::size_t>::max() - lhs)
            throw std::overflow_error(
                std::string(command) + " overflows");
        return lhs + rhs;
    }

    static std::size_t checked_compatibility_multiply(std::size_t lhs,
        std::size_t rhs, const char* command)
    {
        if (lhs != 0
            && rhs > std::numeric_limits<std::size_t>::max() / lhs)
            throw std::overflow_error(
                std::string(command) + " overflows");
        return lhs * rhs;
    }

    static std::size_t repeat_2d_final_offset(const IcuRepeat2D& repeat)
    {
        const auto innerOffset = checked_compatibility_multiply(
            repeat.inner_count - 1, repeat.inner_interval,
            "ICU Repeat2D inner compatibility cursor");
        const auto outerOffset = checked_compatibility_multiply(
            repeat.outer_count - 1, repeat.outer_interval,
            "ICU Repeat2D outer compatibility cursor");
        return checked_compatibility_add(innerOffset, outerOffset,
            "ICU Repeat2D compatibility cursor");
    }

    std::optional<std::size_t> raw_compatibility_cycle_after(
        std::size_t delta, const char* command) const
    {
        if constexpr (QueueRole == IcuQueueRole::Legacy) {
            static_cast<void>(delta);
            static_cast<void>(command);
            return std::nullopt;
        } else {
            if (!raw_compatibility_cycle_known_)
                return std::nullopt;
            return checked_compatibility_add(
                raw_compatibility_cycle_, delta, command);
        }
    }

    void commit_raw_compatibility_cycle(
        std::optional<std::size_t> nextCycle) noexcept
    {
        if constexpr (QueueRole != IcuQueueRole::Legacy) {
            if (nextCycle.has_value())
                raw_compatibility_cycle_ = *nextCycle;
        }
    }

    void append_raw_compatibility_start_nop(
        std::size_t absoluteStartCycle, const char* command)
    {
        static_assert(QueueRole != IcuQueueRole::Legacy);
        if (!raw_compatibility_cycle_known_) {
            // The preceding hardware WAIT_EVENT/SYNC is the timing boundary:
            // once it releases, the first following FU domain starts
            // immediately.  Its legacy absolute start therefore establishes
            // a fresh compatibility epoch for translating later domains; it
            // must not become an absolute-cycle comparison in the ICU.
            raw_compatibility_cycle_ = absoluteStartCycle;
            raw_compatibility_cycle_known_ = true;
            return;
        }
        if (absoluteStartCycle < raw_compatibility_cycle_) {
            auto message = std::ostringstream {};
            message << command << " starts at legacy cycle "
                    << absoluteStartCycle << " before the queue-local "
                    << "compatibility cursor " << raw_compatibility_cycle_;
            throw StaticScheduleError(message.str());
        }
        push_nop(absoluteStartCycle - raw_compatibility_cycle_);
    }

    void rebuild_macro_decoder()
    {
        if (!raw_macro_mode_) {
            macro_decoder_.reset();
            return;
        }
        std::vector<RawImemWord> image;
        image.reserve(raw_macro_word_count_);
        for (std::size_t address = 0;
             address < raw_macro_word_count_; ++address) {
            if (address >= raw_imem_.size()
                || !raw_imem_[address].has_value())
                throw StaticScheduleError(
                    "ICU raw Macro image contains an unwritten word");
            image.push_back(*raw_imem_[address]);
        }
        macro_decoder_ = std::make_unique<MacroDecoder>(raw_macro_kind_, std::move(image));
    }

    void accept_decoded_macro(
        std::optional<DecodedIcuMacroContext<FuncInstruction>> decoded,
        bool execution_started)
    {
        if (!decoded.has_value()) return;
        if (active_macro_count_ >= MacroContextDepth)
            throw std::logic_error(
                "Macro decoder produced a context while the context RAM was full");
        validate_macro_schedule(decoded->schedule);
        if (execution_started && decoded->schedule.start_cycle <= cycle_) {
            std::ostringstream os;
            os << "ICU Macro decoder missed start cycle "
               << decoded->schedule.start_cycle << " at cycle " << cycle_;
            throw StaticScheduleError(os.str());
        }
        activate_macro(
            IcuMacroInstruction<FuncInstruction>{
                decoded->schedule, std::move(decoded->instruction)},
            decoded->record_index, decoded->admission_cycle);
    }

    std::optional<FuncInstruction> tick_raw_macro()
    {
        notify_emitted_ = false;
        begin_trace(IcuQueueAction::MacroWait);
        queue_controls_.begin_cycle();
        while (const auto* boundary=queue_controls_.due(cycle_)) {
            if (boundary->opcode == kQueueControlMemPacket) {
                if (!queue_transport_executor_)
                    throw StaticScheduleError("queue transport boundary has no Native executor");
                auto transport=queue_transport_executor_(boundary->operand);
                last_trace_.action=transport.action;
                last_trace_.issue_pc=transport.issue_pc;
                if (transport.instruction) {
                    last_dispatched_=transport.instruction;
                    last_dispatched_pc_=transport.issue_pc;
                    ++issued_count_;
                }
                if (transport.retired) queue_controls_.retire();
                macro_decoder_->hold_cycle(); queue_controls_.end_cycle();
                age_synchronized_notifications(); ++queue_control_physical_cycles_;
                finish_trace();
                return std::move(transport.instruction);
            }
            IcuControlInstruction control;
            control.opcode=boundary->opcode; control.event_tag=boundary->operand;
            const auto result=execute_synchronization(control);
            if (result != ControlResult::Wait) queue_controls_.retire();
            if (result == ControlResult::Continue) continue;
            queue_control_wait_cycles_ += result == ControlResult::Wait;
            macro_decoder_->hold_cycle();
            queue_controls_.end_cycle();
            age_synchronized_notifications();
            ++queue_control_physical_cycles_;
            finish_trace();
            return std::nullopt;
        }

        // Contexts visible at the beginning of the cycle may issue. A context
        // decoded in this cycle is written afterwards and becomes visible on
        // the next cycle, matching a one-write-port context RAM without bypass.
        auto result = issue_active_macro();
        accept_decoded_macro(macro_decoder_->tick(
            cycle_, active_macro_count_, MacroContextDepth,
            earliest_active_macro_release_cycle()), true);

        finish_trace();
        queue_controls_.end_cycle();
        age_synchronized_notifications();
        ++queue_control_physical_cycles_;
        ++cycle_;
        return result;
    }

    struct TaggedNotification {
        std::size_t tag{0};
        // Age is relative to this token's arrival. A 16-bit transport delay
        // needs one extra state for the hardware-visible D+1 boundary.
        std::size_t age_cycles{0};
    };

    static constexpr std::size_t kMaxTaggedNotificationAge =
        std::size_t {1} << 16;

    void age_synchronized_notifications() noexcept
    {
        for (auto& notification : synchronized_notifications_)
            if (notification.age_cycles < kMaxTaggedNotificationAge)
                ++notification.age_cycles;
    }

    struct PendingFetch {
        std::size_t pc{0};
        Entry entry;
        std::size_t remaining_cycles{FetchLatency};
    };

    void begin_trace(IcuQueueAction action)
    {
        last_trace_ = IcuQueueCycleTrace{};
        last_trace_.cycle = cycle_;
        last_trace_.iq_before = iq_.size();
        last_trace_.action = action;
    }

    void finish_trace()
    {
        last_trace_.iq_after = iq_.size();
    }

    void materialize_mem_macros()
    {
        if constexpr (QueueRole == IcuQueueRole::Mem) {
            if (!pending_mem_macros_.empty()) {
                const auto words = encode_mem_macro_image(pending_mem_macros_);
                load_raw_macro(IcuMacroQueueKind::Mem, words);
                pending_mem_macros_.clear();
            }
        }
    }
    void ensure_configured()
    {
        materialize_mem_macros();
        if (!configured_) {
            if (!raw_imem_.empty())
                throw StaticScheduleError("ICU raw i-MEM image must be configured before launch");
            configure_all();
            // Direct CModel enqueue calls represent a program already loaded
            // before cycle zero. Prime the finite IQ; all subsequent refills
            // still traverse the modeled local one-instruction/cycle frontend.
            while (iq_.size() < IqDepth && fetch_pc_ < program_end_pc_) {
                iq_.push_back(read_imem(fetch_pc_++));
                iq_pcs_.push_back(fetch_pc_ - 1);
                ++fetched_count_;
            }
        }
    }

    Entry read_imem(std::size_t address) const
    {
        if (address >= imem_.size() || !imem_[address].has_value()) {
            throw StaticScheduleError("ICU fetched an uninitialized local i-MEM address");
        }
        auto word = *imem_[address];
        if constexpr (QueueRole == IcuQueueRole::Vxm) {
            if (task_owned_ && (task_preparing_ || task_running_)) {
                for (const auto& binding : task_bindings_) {
                    if (binding.record != address) continue;
                    const auto packet = isa::decode_vxm_icu_instruction(word);
                    const auto rows = macro_task_binding_value(binding, task_parameters_,
                        VxmCompactInstructionCodec::repeat_count(packet));
                    return isa::encode_vxm_icu_instruction(
                        VxmCompactInstructionCodec::with_repeat_count(packet, rows));
                }
            }
        }
        return word;
    }

    void commit_ready_fetch()
    {
        while (!pending_fetches_.empty()
               && pending_fetches_.front().remaining_cycles == 0) {
            if (iq_.size() == IqDepth) {
                throw std::logic_error("ICU frontend committed into a full IQ");
            }
            iq_.push_back(std::move(pending_fetches_.front().entry));
            iq_pcs_.push_back(pending_fetches_.front().pc);
            last_trace_.fetch_completed_pc = pending_fetches_.front().pc;
            pending_fetches_.pop_front();
            ++fetched_count_;
        }
    }

    void begin_fetch_if_possible()
    {
        if (!launched_ || fetch_pc_ == program_end_pc_
            || free_iq_entries() == 0) {
            return;
        }
        last_trace_.fetch_started_pc = fetch_pc_;
        if constexpr (QueueRole == IcuQueueRole::Vxm) {
            if (short_nop_slots_) {
                const auto start = fetch_pc_;
                Entry decoded{};
                // A sequential straddling packet begins in the retained
                // word. At most one new physical SRAM word is read per cycle.
                auto slot = [&](std::size_t pc) {
                    if (short_word_address_ != pc/3) {
                        short_word_ = read_imem(pc/3);
                        short_word_address_ = pc/3;
                    }
                    return short_word_.lanes[pc%3];
                };
                decoded.lanes[0] = slot(fetch_pc_++);
                if ((decoded.lanes[0]&3u) != 1) {
                    decoded.lanes[1] = slot(fetch_pc_++);
                    decoded.lanes[2] = slot(fetch_pc_++);
                }
                pending_fetches_.push_back({start,decoded,FetchLatency});
                --short_records_left_;
                return;
            }
        }
        pending_fetches_.push_back(PendingFetch {
            fetch_pc_, read_imem(fetch_pc_), FetchLatency+(task_owned_ && !task_bindings_.empty()?1:0)});
        ++fetch_pc_;
    }

    void age_pending_fetches()
    {
        for (auto& fetch : pending_fetches_) {
            if (fetch.remaining_cycles != 0) {
                --fetch.remaining_cycles;
            }
        }
    }

    std::optional<FuncInstruction> dispatch_ready_entry()
    {
        if (nop_remaining_ > 0) {
            --nop_remaining_;
            last_trace_.action = IcuQueueAction::NopWait;
            return std::nullopt;
        }
        if (repeat_remaining_ > 0) {
            return tick_repeat();
        }
        if (repeat_2d_active_) {
            return tick_repeat_2d();
        }
        if constexpr (QueueRole != IcuQueueRole::Legacy) {
            return dispatch_ready_raw_entry();
        } else {
        if (!active_stream_nd_.empty()
            || (!iq_.empty() && std::holds_alternative<
                IcuStreamNdInstruction<FuncInstruction>>(iq_.front()))
            || (!iq_.empty() && std::holds_alternative<
                IcuStreamProgramInstruction<FuncInstruction>>(
                    iq_.front())))
            return tick_stream_nd();
        if (synchronized_instruction_.has_value()
            || (!iq_.empty() && std::holds_alternative<
                IcuSynchronizedInstruction<FuncInstruction>>(iq_.front())))
            return tick_synchronized();
        if (active_macro_count_ != 0
            || (!iq_.empty() && std::holds_alternative<
                IcuMacroInstruction<FuncInstruction>>(iq_.front())))
            return tick_macros();
        if (iq_.empty()) {
            if (fetch_pc_ != program_end_pc_ || pending_fetch_count() != 0) {
                underflowed_ = true;
                last_trace_.action = IcuQueueAction::Underflow;
                std::ostringstream os;
                os << "ICU IQ underflow at cycle " << cycle_
                   << "; compiler did not prefetch before the scheduled issue";
                throw StaticScheduleError(os.str());
            }
            return std::nullopt;
        }

        if (auto* instruction = std::get_if<FuncInstruction>(&iq_.front())) {
            auto result = std::move(*instruction);
            last_trace_.issue_pc = iq_pcs_.front();
            last_trace_.action = IcuQueueAction::FunctionalIssue;
            last_dispatched_pc_ = iq_pcs_.front();
            iq_.pop_front();
            iq_pcs_.pop_front();
            last_dispatched_ = result;
            ++issued_count_;
            return result;
        }

        const auto control = std::get<IcuControlInstruction>(iq_.front());
        return execute_control(control);
        }
    }

    std::optional<FuncInstruction> dispatch_ready_raw_entry()
    {
        static_assert(QueueRole != IcuQueueRole::Legacy);
        // An active decoded command owns the single issue port. A following
        // raw packet stays at the IQ head until that command retires.
        if constexpr (QueueRole == IcuQueueRole::Mem) {
            if (synchronized_instruction_.has_value())
                return tick_synchronized();
        }
        if constexpr (QueueRole == IcuQueueRole::Mem) {
            if (!iq_.empty() && is_synchronized_entry(iq_.front()))
                return tick_synchronized();
        }
        if (iq_.empty()) {
            if (fetch_pc_ != program_end_pc_ || pending_fetch_count() != 0) {
                underflowed_ = true;
                last_trace_.action = IcuQueueAction::Underflow;
                std::ostringstream os;
                os << "ICU IQ underflow at cycle " << cycle_
                   << "; compiler did not prefetch before the scheduled issue";
                throw StaticScheduleError(os.str());
            }
            return std::nullopt;
        }

        const auto opcode = detail::raw_icu_opcode(iq_.front());
        if (opcode == isa::IcuCommandOpcode::Instruction) {
            if constexpr (QueueRole == IcuQueueRole::C2cDma)
                return dispatch_c2c_dma_packet();
            if constexpr (is_sxm_queue_role(QueueRole)) {
                auto length = isa::sxm_packet_length(iq_.front());
                auto pc = iq_pcs_.front();
                if (length > program_end_pc_ - pc)
                    throw StaticScheduleError("truncated native SXM");
                if (length > iq_.size()) {
                    last_trace_.action = IcuQueueAction::PacketDecodeWait;
                    return {};
                }
                std::vector<isa::SxmImemWord> packet(iq_.begin(), iq_.begin() + length);
                auto op = isa::decode_sxm_packet(packet);
                bool transpose = op.opcode == SxmOpcode::Transpose
                    || op.opcode == SxmOpcode::LocalTransposeToStream;
                const bool permute
                    = op.opcode == SxmOpcode::Permute || op.opcode == SxmOpcode::VectorRotate;
                if ((!transpose && !permute)
                    || transpose != (QueueRole == IcuQueueRole::SxmTranspose))
                    throw StaticScheduleError("SXM queue mismatch");
                for (std::size_t i = 0; i < length; ++i) {
                    iq_.pop_front();
                    iq_pcs_.pop_front();
                }
                last_trace_.issue_pc = pc;
                last_dispatched_pc_ = pc;
                last_dispatched_ = op;
                last_trace_.action = IcuQueueAction::FunctionalIssue;
                ++issued_count_;
                return op;
            }
            FuncInstruction result{};
            try {
                result = decode_native_word(iq_.front());
            } catch (const std::exception& error) {
                std::ostringstream os;
                os << "failed to decode FU native word at PC "
                   << iq_pcs_.front() << ": " << error.what();
                throw StaticScheduleError(os.str());
            }
            last_trace_.issue_pc = iq_pcs_.front();
            last_trace_.action = IcuQueueAction::FunctionalIssue;
            last_dispatched_pc_ = iq_pcs_.front();
            iq_.pop_front();
            iq_pcs_.pop_front();
            last_dispatched_ = result;
            ++issued_count_;
            return result;
        }

        IcuControlInstruction control{};
        try {
            control = decode_control_word(iq_.front());
        } catch (const std::exception& error) {
            std::ostringstream os;
            os << "failed to decode FU control word at PC "
               << iq_pcs_.front() << ": " << error.what();
            throw StaticScheduleError(os.str());
        }
        return execute_control(control);
    }

    std::optional<FuncInstruction> dispatch_c2c_dma_packet()
        requires (QueueRole == IcuQueueRole::C2cDma)
    {
        constexpr auto wordCount = C2cDmaIcuPacket::kWordCount;
        const auto headerPc = iq_pcs_.front();
        if (headerPc >= program_end_pc_
            || wordCount > program_end_pc_ - headerPc) {
            std::ostringstream os;
            os << "truncated C2C DMA packet at header PC " << headerPc
               << "; expected two consecutive 96-bit words";
            throw StaticScheduleError(os.str());
        }
        if (iq_.size() < wordCount) {
            last_trace_.issue_pc = headerPc;
            last_trace_.action = IcuQueueAction::PacketDecodeWait;
            return std::nullopt;
        }
        if (iq_pcs_.size() < wordCount || iq_pcs_[1] != headerPc + 1)
            throw StaticScheduleError(
                "C2C DMA packet words are not consecutive in local i-MEM");

        C2cDmaIcuPacket packet {};
        packet.words[0] = iq_[0];
        packet.words[1] = iq_[1];
        FuncInstruction result {};
        try {
            result = C2cIcuPacketCodec::decode_dma(packet).to_legacy();
        } catch (const std::exception& error) {
            std::ostringstream os;
            os << "failed to decode C2C DMA packet at PC " << headerPc
               << ": " << error.what();
            throw StaticScheduleError(os.str());
        }
        for (std::size_t word = 0; word < wordCount; ++word) {
            iq_.pop_front();
            iq_pcs_.pop_front();
        }
        last_trace_.issue_pc = headerPc;
        last_trace_.packet_decode_header_pc = headerPc;
        last_trace_.packet_decode_word_count = wordCount;
        last_trace_.action = IcuQueueAction::FunctionalIssue;
        last_dispatched_pc_ = headerPc;
        last_dispatched_ = result;
        ++issued_count_;
        return result;
    }

    enum class ControlResult { Wait, Retire, Continue };

    bool has_tagged_notification(std::size_t tag) const
    {
        return std::ranges::any_of(synchronized_notifications_,
            [tag](const auto& token) { return token.tag == tag; });
    }

    // Shared semantics for real IQ control words and public-table controls.
    // Storage retirement is intentionally outside this function.
    ControlResult execute_synchronization(const IcuControlInstruction& control)
    {
        switch (control.opcode) {
        case IcuControlOpcode::Sync:
            if (!notification_tokens_) {
                last_trace_.action=IcuQueueAction::SyncWait;
                return ControlResult::Wait;
            }
            --notification_tokens_;
            last_trace_.action=IcuQueueAction::SyncRelease;
            return ControlResult::Retire;
        case IcuControlOpcode::WaitEvent: {
            const auto token=std::ranges::find_if(synchronized_notifications_,
                [&](const auto& value) { return value.tag == control.event_tag; });
            if (token == synchronized_notifications_.end() && external_event_probe_ && external_event_probe_(control.event_tag)) {
                last_trace_.action=IcuQueueAction::EventRelease;return ControlResult::Continue;
            }
            if (token == synchronized_notifications_.end()) {
                last_trace_.action=IcuQueueAction::EventWait;
                return ControlResult::Wait;
            }
            synchronized_notifications_.erase(token);
            last_trace_.action=IcuQueueAction::EventRelease;
            return ControlResult::Continue;
        }
        case IcuControlOpcode::Notify:
            notify_emitted_=true;
            last_trace_.action=IcuQueueAction::Notify;
            return ControlResult::Retire;
        default: throw StaticScheduleError("not a synchronization control");
        }
    }

    std::optional<FuncInstruction> execute_control(
        const IcuControlInstruction& control)
    {
        switch (control.opcode) {
        case IcuControlOpcode::Nop:
            last_trace_.issue_pc = iq_pcs_.front();
            last_trace_.action = IcuQueueAction::Nop;
            iq_.pop_front();
            iq_pcs_.pop_front();
            nop_remaining_ = control.count;
            if (nop_remaining_ > 0) {
                --nop_remaining_;
            }
            return std::nullopt;
        case IcuControlOpcode::Repeat:
            return begin_repeat(control);
        case IcuControlOpcode::Repeat2D:
            return begin_repeat_2d(control);
        case IcuControlOpcode::Sync:
        case IcuControlOpcode::Notify:
        case IcuControlOpcode::WaitEvent: {
            last_trace_.issue_pc = iq_pcs_.front();
            const auto result=execute_synchronization(control);
            if (result == ControlResult::Wait) return std::nullopt;
            iq_.pop_front();
            iq_pcs_.pop_front();
            // WAIT_EVENT gates the following ICU command; it does not own the
            // FU issue port.  When the tagged token is already available and
            // the consumer is prefetched, release and dispatch that consumer
            // in the same cycle.  A missing token still stalls this queue.
            if (result == ControlResult::Continue && !iq_.empty())
                return dispatch_ready_entry();
            return std::nullopt;
        }
        }
        throw std::logic_error("unknown ICU control opcode");
    }

    std::optional<FuncInstruction> begin_repeat(
        const IcuControlInstruction& control)
    {
        if (control.interval == 0) {
            throw std::invalid_argument("ICU Repeat interval must be at least one cycle");
        }
        if (!last_dispatched_.has_value()) {
            throw std::logic_error("ICU Repeat needs a prior functional instruction in the same IQ");
        }
        last_trace_.issue_pc = iq_pcs_.front();
        iq_.pop_front();
        iq_pcs_.pop_front();
        if (control.count == 0) {
            return std::nullopt;
        }
        repeat_remaining_ = control.count;
        repeat_instruction_ = *last_dispatched_;
        repeat_interval_ = control.interval;
        repeat_cooldown_ = control.interval - 1;
        repeat_address_stride_ = control.address_stride;
        repeat_index_ = 1;
        return tick_repeat();
    }

    std::optional<FuncInstruction> tick_repeat()
    {
        if (repeat_cooldown_ > 0) {
            --repeat_cooldown_;
            last_trace_.action = IcuQueueAction::RepeatWait;
            return std::nullopt;
        }
        auto result = detail::apply_icu_repeat_stride(
            *repeat_instruction_, repeat_address_stride_, repeat_index_);
        --repeat_remaining_;
        ++repeat_index_;
        if (repeat_remaining_ > 0) {
            repeat_cooldown_ = repeat_interval_ - 1;
        }
        last_dispatched_ = result;
        last_trace_.issue_pc = last_dispatched_pc_;
        last_trace_.action = IcuQueueAction::RepeatIssue;
        ++issued_count_;
        return result;
    }

    bool try_activate_front_synchronized()
    {
        if constexpr (QueueRole == IcuQueueRole::Legacy) {
            throw std::logic_error(
                "legacy ICU queue has no raw synchronized packet");
        } else {
            if (iq_.empty() || !is_synchronized_entry(iq_.front()))
                throw std::logic_error(
                    "ICU synchronized decoder lost its packet header");
            const auto headerPc = iq_pcs_.front();
            if (headerPc >= program_end_pc_
                || kSynchronizedPacketWordCount
                    > program_end_pc_ - headerPc) {
                std::ostringstream os;
                os << "truncated ICU synchronized packet at header PC "
                   << headerPc << "; expected "
                   << kSynchronizedPacketWordCount
                   << " consecutive local i-MEM words";
                throw StaticScheduleError(os.str());
            }
            if (iq_.size() < kSynchronizedPacketWordCount)
                return false;
            if (iq_pcs_.size() < kSynchronizedPacketWordCount)
                throw std::logic_error(
                    "ICU IQ entry/PC bookkeeping diverged");
            if (iq_pcs_[1] != headerPc + 1) {
                std::ostringstream os;
                os << "ICU synchronized packet at header PC "
                   << headerPc << " has a non-consecutive native word PC";
                throw StaticScheduleError(os.str());
            }

            DecodedSynchronizedHeader header{};
            FuncInstruction instruction{};
            try {
                header = decode_synchronized_header(iq_[0]);
                if (detail::raw_icu_opcode(iq_[1])
                    != isa::IcuCommandOpcode::Instruction)
                    throw std::logic_error(
                        "synchronized template is not a native FU word");
                instruction = decode_native_word(iq_[1]);
            } catch (const std::exception& error) {
                std::ostringstream os;
                os << "failed to decode ICU synchronized packet at header PC "
                   << headerPc << ": " << error.what();
                throw StaticScheduleError(os.str());
            }

            synchronized_instruction_ =
                IcuSynchronizedInstruction<FuncInstruction> {
                    header.count, header.synchronization_tag,
                    header.transport_delay, header.reservation_cycles,
                    header.address_stride, std::move(instruction)};
            synchronized_remaining_ = header.count;
            synchronized_index_ = 0;
            synchronized_elapsed_cycles_ = 0;
            synchronized_waiting_ = true;
            synchronized_descriptor_pc_ = headerPc;
            for (std::size_t word = 0;
                 word < kSynchronizedPacketWordCount; ++word) {
                iq_.pop_front();
                iq_pcs_.pop_front();
            }
            return true;
        }
    }

    std::optional<FuncInstruction> tick_synchronized()
    {
        if (!synchronized_instruction_.has_value()) {
            if constexpr (QueueRole == IcuQueueRole::Legacy) {
                auto* descriptor = std::get_if<
                    IcuSynchronizedInstruction<FuncInstruction>>(
                        &iq_.front());
                if (descriptor == nullptr)
                    throw std::logic_error(
                        "ICU synchronized dispatcher lost its descriptor");
                synchronized_instruction_ = std::move(*descriptor);
                synchronized_remaining_ =
                    synchronized_instruction_->count;
                synchronized_index_ = 0;
                synchronized_elapsed_cycles_ = 0;
                synchronized_waiting_ = true;
                synchronized_descriptor_pc_ = iq_pcs_.front();
                iq_.pop_front();
                iq_pcs_.pop_front();
            } else {
                if (!try_activate_front_synchronized()) {
                    last_trace_.action =
                        IcuQueueAction::SynchronizedWait;
                    return std::nullopt;
                }
            }
        }

        const auto finishReservationCycle = [&]() {
            ++synchronized_elapsed_cycles_;
            if (synchronized_remaining_ == 0
                && synchronized_elapsed_cycles_
                    >= synchronized_instruction_->reservation_cycles) {
                ++synchronized_completed_count_;
                synchronized_instruction_.reset();
                synchronized_descriptor_pc_.reset();
            }
        };

        if (synchronized_remaining_ == 0) {
            last_trace_.issue_pc = synchronized_descriptor_pc_;
            last_trace_.action = IcuQueueAction::SynchronizedDelay;
            finishReservationCycle();
            return std::nullopt;
        }

        if (synchronized_waiting_) {
            const auto notification = std::find_if(
                synchronized_notifications_.begin(),
                synchronized_notifications_.end(),
                [&](const TaggedNotification& candidate) {
                    return candidate.tag
                        == synchronized_instruction_->synchronization_tag;
                });
            if (notification == synchronized_notifications_.end()) {
                last_trace_.issue_pc = synchronized_descriptor_pc_;
                last_trace_.action = IcuQueueAction::SynchronizedWait;
                finishReservationCycle();
                return std::nullopt;
            }

            // Notifications age independently while earlier vectors cross the
            // SR fabric. The ICU compares only a token-local age with the
            // descriptor's relative delay; it never needs a global cycle.
            if (notification->age_cycles
                < synchronized_instruction_->transport_delay + 1) {
                last_trace_.issue_pc = synchronized_descriptor_pc_;
                last_trace_.action = IcuQueueAction::SynchronizedDelay;
                finishReservationCycle();
                return std::nullopt;
            }
            synchronized_notifications_.erase(notification);
            synchronized_waiting_ = false;
        }

        auto result = detail::apply_icu_repeat_stride(
            synchronized_instruction_->instruction,
            synchronized_instruction_->address_stride,
            synchronized_index_);
        ++synchronized_index_;
        --synchronized_remaining_;
        last_dispatched_ = result;
        last_dispatched_pc_ = synchronized_descriptor_pc_;
        last_trace_.issue_pc = synchronized_descriptor_pc_;
        last_trace_.action = IcuQueueAction::SynchronizedIssue;
        ++issued_count_;
        ++synchronized_issued_count_;
        if (synchronized_remaining_ != 0) {
            synchronized_waiting_ = true;
        }
        finishReservationCycle();
        return result;
    }

    std::optional<FuncInstruction> begin_repeat_2d(
        const IcuControlInstruction& control)
    {
        const auto& repeat = control.repeat_2d;
        if (!last_dispatched_.has_value())
            throw std::logic_error(
                "ICU Repeat2D needs a prior functional instruction");
        if (repeat.inner_count == 0 || repeat.outer_count == 0
            || repeat.inner_interval == 0 || repeat.outer_interval == 0
            || repeat.inner_count * repeat.outer_count <= 1
            || (repeat.outer_count > 1
                && repeat.outer_interval
                    <= (repeat.inner_count - 1) * repeat.inner_interval))
            throw std::invalid_argument(
                "ICU Repeat2D has an invalid iteration space");
        last_trace_.issue_pc = iq_pcs_.front();
        iq_.pop_front();
        iq_pcs_.pop_front();
        repeat_2d_ = repeat;
        repeat_2d_instruction_ = *last_dispatched_;
        repeat_2d_outer_ = 0;
        repeat_2d_inner_ = repeat.inner_count > 1 ? 1 : 0;
        if (repeat.inner_count == 1) repeat_2d_outer_ = 1;
        repeat_2d_active_ = true;
        const auto firstOffset = repeat_2d_issue_offset();
        repeat_2d_cooldown_ = firstOffset - 1;
        return tick_repeat_2d();
    }

    std::optional<FuncInstruction> tick_repeat_2d()
    {
        if (repeat_2d_cooldown_ > 0) {
            --repeat_2d_cooldown_;
            last_trace_.action = IcuQueueAction::Repeat2DWait;
            return std::nullopt;
        }
        const auto delta = static_cast<std::int64_t>(repeat_2d_inner_)
                * repeat_2d_.inner_stride
            + static_cast<std::int64_t>(repeat_2d_outer_)
                * repeat_2d_.outer_stride;
        auto result = detail::apply_icu_repeat_2d_stride(
            *repeat_2d_instruction_, repeat_2d_.induction_target, delta);
        last_trace_.issue_pc = last_dispatched_pc_;
        last_trace_.action = IcuQueueAction::Repeat2DIssue;
        last_dispatched_ = result;
        ++issued_count_;

        const auto previousOffset = repeat_2d_issue_offset();
        ++repeat_2d_inner_;
        if (repeat_2d_inner_ == repeat_2d_.inner_count) {
            repeat_2d_inner_ = 0;
            ++repeat_2d_outer_;
        }
        if (repeat_2d_outer_ == repeat_2d_.outer_count) {
            repeat_2d_active_ = false;
        } else {
            const auto nextOffset = repeat_2d_issue_offset();
            repeat_2d_cooldown_ = nextOffset - previousOffset - 1;
        }
        return result;
    }

    std::size_t repeat_2d_issue_offset() const noexcept
    {
        return repeat_2d_outer_ * repeat_2d_.outer_interval
            + repeat_2d_inner_ * repeat_2d_.inner_interval;
    }

    std::size_t repeat_2d_remaining_points() const noexcept
    {
        if (!repeat_2d_active_) return 0;
        return (repeat_2d_.outer_count - repeat_2d_outer_ - 1)
                * repeat_2d_.inner_count
            + repeat_2d_.inner_count - repeat_2d_inner_;
    }

    void validate_imem_packet_boundary(std::size_t address) const
    {
        std::size_t pc = 0;
        while (pc < address) {
            if (pc >= imem_.size() || !imem_[pc].has_value())
                throw StaticScheduleError(
                    "ICU synchronized insertion crosses an uninitialized i-MEM word");
            const auto& word = *imem_[pc];
            std::size_t packetWords = 1;
            if constexpr (QueueRole == IcuQueueRole::Mem) {
                if (is_synchronized_entry(word))
                    packetWords = kSynchronizedPacketWordCount;
            }
            if (packetWords > imem_.size() - pc)
                throw StaticScheduleError(
                    "ICU synchronized insertion follows a truncated i-MEM packet");
            for (std::size_t offset = 0; offset < packetWords; ++offset)
                if (!imem_[pc + offset].has_value())
                    throw StaticScheduleError(
                        "ICU synchronized insertion crosses an uninitialized i-MEM packet");
            if (address < pc + packetWords)
                throw StaticScheduleError(
                    "ICU synchronized insertion address splits an i-MEM packet");
            pc += packetWords;
        }
        if (pc != address)
            throw StaticScheduleError(
                "ICU synchronized insertion address is not an i-MEM packet boundary");
    }

    static bool is_synchronized_entry(const Entry& entry) noexcept
    {
        if constexpr (QueueRole != IcuQueueRole::Legacy) {
            return detail::raw_icu_opcode(entry)
                    == isa::IcuCommandOpcode::Extended
                && detail::raw_icu_extended_subtype(entry)
                    == kSynchronizedExtendedSubtype;
        } else {
            static_cast<void>(entry);
            return false;
        }
    }


    static void validate_stream_nd_schedule(
        const IcuStreamNdSchedule& schedule)
    {
        if (schedule.rank == 0
            || schedule.rank > IcuMemStreamNdSchedule::kMaxRank)
            throw std::invalid_argument(
                "STREAM_ND rank must be between one and three");

        std::size_t lowerSpan = 0;
        std::size_t points = 1;
        for (std::size_t dimension = 0;
             dimension < schedule.rank; ++dimension) {
            const auto count = schedule.counts[dimension];
            const auto stride = schedule.cycle_strides[dimension];
            if (count == 0 || stride == 0)
                throw std::invalid_argument(
                    "STREAM_ND counts and cycle strides must be non-zero");
            if (dimension != 0 && count > 1 && stride <= lowerSpan)
                throw std::invalid_argument(
                    "STREAM_ND dimensions overlap in issue time");
            if (count > std::numeric_limits<std::size_t>::max() / points)
                throw std::overflow_error(
                    "STREAM_ND iteration count overflows");
            points *= count;
            const auto steps = count - 1;
            if (steps != 0
                && stride > (std::numeric_limits<std::size_t>::max()
                    - lowerSpan) / steps)
                throw std::overflow_error(
                    "STREAM_ND cycle span overflows");
            lowerSpan += steps * stride;
        }
        if (schedule.start_cycle
            > std::numeric_limits<std::size_t>::max() - lowerSpan)
            throw std::overflow_error(
                "STREAM_ND final issue cycle overflows");
        const bool hasOperandInduction = std::any_of(
            schedule.operand_strides.begin(),
            schedule.operand_strides.begin() + schedule.rank,
            [](std::int64_t stride) { return stride != 0; });
        if (hasOperandInduction
            && schedule.induction_target == IcuInductionTarget::None)
            throw std::invalid_argument(
                "STREAM_ND operand stride requires an induction target");
    }

    struct ActiveStreamNd {
        IcuStreamNdInstruction<FuncInstruction> stream;
        std::size_t pc{0};
        std::array<std::size_t, IcuStreamNdSchedule::kMaxRank>
            indices{};
        bool mem_slice_program{false};

        std::size_t issue_cycle() const noexcept
        {
            auto result = stream.schedule.start_cycle;
            for (std::size_t dimension = 0;
                 dimension < stream.schedule.rank; ++dimension)
                result += indices[dimension]
                    * stream.schedule.cycle_strides[dimension];
            return result;
        }

        std::int64_t operand_delta() const noexcept
        {
            auto result = std::int64_t {0};
            for (std::size_t dimension = 0;
                 dimension < stream.schedule.rank; ++dimension)
                result += static_cast<std::int64_t>(indices[dimension])
                    * stream.schedule.operand_strides[dimension];
            return result;
        }

        bool advance() noexcept
        {
            for (std::size_t dimension = 0;
                 dimension < stream.schedule.rank; ++dimension) {
                ++indices[dimension];
                if (indices[dimension]
                    != stream.schedule.counts[dimension])
                    return true;
                indices[dimension] = 0;
            }
            return false;
        }
    };

    static void validate_stream_program(
        const IcuStreamProgramInstruction<FuncInstruction>& program)
    {
        if constexpr (!std::is_same_v<FuncInstruction, MemInstruction>) {
            throw std::invalid_argument(
                "MEM_SLICE_PROGRAM is valid only on a MEM ICU queue");
        } else {
            if (program.body.empty()
                || program.body.size()
                    > IcuMemSliceProgram::kMaxBodyEntries)
                throw std::invalid_argument(
                    "MEM_SLICE_PROGRAM body must contain between one and sixteen entries");
            if (program.schedule.induction_target
                    != IcuInductionTarget::None
                || std::any_of(program.schedule.operand_strides.begin(),
                    program.schedule.operand_strides.end(),
                    [](std::int64_t stride) { return stride != 0; }))
                throw std::invalid_argument(
                    "MEM_SLICE_PROGRAM launch domain cannot carry operand induction");
            validate_stream_nd_schedule(program.schedule);
            for (const auto& entry : program.body) {
                if (entry.cycle_offset
                    > std::numeric_limits<std::size_t>::max()
                        - program.schedule.start_cycle)
                    throw std::overflow_error(
                        "MEM_SLICE_PROGRAM body start cycle overflows");
                auto schedule = program.schedule;
                schedule.start_cycle += entry.cycle_offset;
                schedule.operand_strides = entry.operand_strides;
                schedule.induction_target = IcuInductionTarget::MemAddress;
                validate_stream_nd_schedule(schedule);
            }
        }
    }

    struct LaterStreamNdIssue {
        bool operator()(const ActiveStreamNd& lhs,
            const ActiveStreamNd& rhs) const noexcept
        {
            return lhs.issue_cycle() > rhs.issue_cycle();
        }
    };

    std::optional<FuncInstruction> tick_stream_nd()
    {
        if (!iq_.empty()) {
            if (auto* stream = std::get_if<
                    IcuStreamNdInstruction<FuncInstruction>>(
                        &iq_.front())) {
                validate_stream_nd_schedule(stream->schedule);
                if (cycle_ > stream->schedule.start_cycle) {
                    std::ostringstream os;
                    os << "STREAM_ND missed start cycle "
                       << stream->schedule.start_cycle << " at cycle "
                       << cycle_;
                    throw StaticScheduleError(os.str());
                }
                std::size_t points = 1;
                for (std::size_t dimension = 0;
                     dimension < stream->schedule.rank; ++dimension)
                    points *= stream->schedule.counts[dimension];
                stream_nd_remaining_points_ += points;
                active_stream_nd_.push(ActiveStreamNd {
                    std::move(*stream), iq_pcs_.front(), {}, false});
                iq_.pop_front();
                iq_pcs_.pop_front();
            } else if (auto* program = std::get_if<
                           IcuStreamProgramInstruction<FuncInstruction>>(
                           &iq_.front())) {
                validate_stream_program(*program);
                std::size_t firstIssue =
                    std::numeric_limits<std::size_t>::max();
                for (const auto& entry : program->body)
                    firstIssue = std::min(firstIssue,
                        program->schedule.start_cycle
                            + entry.cycle_offset);
                if (cycle_ > firstIssue) {
                    std::ostringstream os;
                    os << "MEM_SLICE_PROGRAM missed first issue cycle "
                       << firstIssue << " at cycle " << cycle_;
                    throw StaticScheduleError(os.str());
                }
                std::size_t points = 1;
                for (std::size_t dimension = 0;
                     dimension < program->schedule.rank; ++dimension)
                    points *= program->schedule.counts[dimension];
                const auto pc = iq_pcs_.front();
                for (auto& entry : program->body) {
                    auto schedule = program->schedule;
                    schedule.start_cycle += entry.cycle_offset;
                    schedule.operand_strides = entry.operand_strides;
                    schedule.induction_target =
                        IcuInductionTarget::MemAddress;
                    stream_nd_remaining_points_ += points;
                    active_stream_nd_.push(ActiveStreamNd {
                        IcuStreamNdInstruction<FuncInstruction> {
                            schedule, std::move(entry.instruction)},
                        pc, {}, true});
                }
                iq_.pop_front();
                iq_pcs_.pop_front();
            } else if (!active_stream_nd_.empty()) {
                throw StaticScheduleError(
                    "ICU mixes an in-flight STREAM_ND with legacy commands");
            }
        }

        constexpr bool isMem =
            std::is_same_v<FuncInstruction, MemInstruction>;
        constexpr bool isVxm =
            std::is_same_v<FuncInstruction, VxmCompactInstruction>;
        constexpr bool isSxm =
            std::is_same_v<FuncInstruction, SxmInstruction>;
        if (active_stream_nd_.empty()
            || active_stream_nd_.top().issue_cycle() > cycle_) {
            last_trace_.action = isMem
                ? (!active_stream_nd_.empty()
                            && active_stream_nd_.top().mem_slice_program
                        ? IcuQueueAction::MemSliceProgramWait
                        : IcuQueueAction::MemStreamNdWait)
                : isVxm ? IcuQueueAction::VxmStreamNdWait
                : isSxm ? IcuQueueAction::SxmTileProgramWait
                        : IcuQueueAction::MxmStreamNdWait;
            return std::nullopt;
        }
        if (active_stream_nd_.top().issue_cycle() < cycle_)
            throw StaticScheduleError(
                "STREAM_ND expansion missed an issue cycle");
        auto due = active_stream_nd_.top();
        active_stream_nd_.pop();
        if (!active_stream_nd_.empty()
            && active_stream_nd_.top().issue_cycle() == cycle_)
            throw StaticScheduleError(
                "overlapping STREAM_ND descriptors issue on one ICU queue cycle");

        auto result = detail::apply_icu_repeat_2d_stride(
            due.stream.instruction,
            due.stream.schedule.induction_target, due.operand_delta());
        last_dispatched_ = result;
        last_dispatched_pc_ = due.pc;
        last_trace_.issue_pc = due.pc;
        last_trace_.action = isMem
            ? (due.mem_slice_program
                    ? IcuQueueAction::MemSliceProgramIssue
                    : IcuQueueAction::MemStreamNdIssue)
            : isVxm ? IcuQueueAction::VxmStreamNdIssue
            : isSxm ? IcuQueueAction::SxmTileProgramIssue
                    : IcuQueueAction::MxmStreamNdIssue;
        ++issued_count_;
        --stream_nd_remaining_points_;
        if (due.advance()) active_stream_nd_.push(std::move(due));
        return result;
    }

    std::size_t stream_nd_remaining_points() const noexcept
    {
        return stream_nd_remaining_points_;
    }

    static void validate_macro_schedule(const IcuMacroSchedule& schedule)
    {
        if (schedule.inner_count == 0 || schedule.outer_count == 0
            || schedule.inner_interval == 0
            || schedule.outer_interval == 0) {
            throw std::invalid_argument(
                "ICU macro has an invalid iteration space");
        }
        constexpr auto maxCycle = static_cast<std::size_t>(
            std::numeric_limits<std::uint32_t>::max());
        const auto innerSteps = schedule.inner_count - 1;
        if (schedule.start_cycle > maxCycle
            || (innerSteps != 0
                && schedule.inner_interval > maxCycle / innerSteps)) {
            throw std::overflow_error(
                "ICU macro issue cycle exceeds the physical 32-bit range");
        }
        const auto innerSpan = innerSteps * schedule.inner_interval;
        if (schedule.outer_count > 1
            && schedule.outer_interval <= innerSpan) {
            throw std::invalid_argument(
                "ICU macro has an invalid iteration space");
        }
        const auto outerSteps = schedule.outer_count - 1;
        if (innerSpan > maxCycle - schedule.start_cycle
            || (outerSteps != 0
                && schedule.outer_interval
                    > (maxCycle - schedule.start_cycle - innerSpan)
                        / outerSteps)) {
            throw std::overflow_error(
                "ICU macro issue cycle exceeds the physical 32-bit range");
        }
    }

    using ActiveMacroCodec =
        IcuActiveMacroContextCodec256<FuncInstruction>;
    using PackedActiveMacro = typename ActiveMacroCodec::Packed;

    // record_index and admission_cycle are CModel observability sidecars. They
    // are indexed by the physical slot but are not part of the 256-bit RAM.
    struct ActiveMacroSlot {
        PackedActiveMacro payload{};
        std::size_t pc{0};
        std::size_t admission_cycle{0};

        bool valid() const noexcept
        {
            return ActiveMacroCodec::valid(payload);
        }

        std::size_t issue_cycle() const
        {
            return ActiveMacroCodec::issue_cycle(payload);
        }

        std::size_t release_cycle() const
        {
            return ActiveMacroCodec::release_cycle(payload);
        }

        void reset() noexcept
        {
            payload = {};
            pc = 0;
            admission_cycle = 0;
        }
    };

    using ActiveMacroStorage =
        std::array<ActiveMacroSlot, MacroContextDepth>;

    std::optional<FuncInstruction> tick_macros()
    {
        // Existing contexts observe the cycle boundary before a new context is
        // admitted.  This keeps admission off the current-cycle match path and
        // also lets a completing context return its slot for same-cycle reuse.
        auto result = issue_active_macro();

        if (!iq_.empty()) {
            if (auto* macro = std::get_if<
                    IcuMacroInstruction<FuncInstruction>>(&iq_.front())) {
                validate_macro_schedule(macro->schedule);
                if (cycle_ > macro->schedule.start_cycle) {
                    std::ostringstream os;
                    os << "ICU macro missed start cycle "
                       << macro->schedule.start_cycle << " at cycle "
                       << cycle_;
                    throw StaticScheduleError(os.str());
                }
                if (active_macro_count_ >= MacroContextDepth) {
                    if (macro->schedule.start_cycle <= cycle_) {
                        std::ostringstream os;
                        os << "ICU Macro context capacity "
                           << MacroContextDepth
                           << " is exhausted at cycle " << cycle_;
                        throw StaticScheduleError(os.str());
                    }
                } else {
                    activate_macro(
                        std::move(*macro), iq_pcs_.front(), cycle_);
                    iq_.pop_front();
                    iq_pcs_.pop_front();
                }
            } else if (active_macro_count_ != 0) {
                throw StaticScheduleError(
                    "ICU queue mixes an in-flight macro with legacy commands");
            }
        }

        return result;
    }

    void activate_macro(
        IcuMacroInstruction<FuncInstruction> macro, std::size_t pc,
        std::size_t admission_cycle)
    {
        if (active_macro_count_ >= MacroContextDepth)
            throw std::logic_error(
                "activate Macro into a full Active Context RAM");
        if (!active_macro_storage_)
            active_macro_storage_ = std::make_unique<ActiveMacroStorage>();
        auto slot = active_macro_storage_->end();
        for (auto it = active_macro_storage_->begin();
             it != active_macro_storage_->end(); ++it) {
            if (!it->valid()) {
                slot = it;
                break;
            }
        }
        if (slot == active_macro_storage_->end())
            throw std::logic_error(
                "Active Context RAM credit disagrees with its valid bits");

        auto payload = ActiveMacroCodec::pack_initial(
            macro.schedule, macro.instruction);
        macro_remaining_points_ += macro.schedule.inner_count
            * macro.schedule.outer_count;
        *slot = ActiveMacroSlot{
            std::move(payload), pc, admission_cycle};
        ++active_macro_count_;
        peak_active_macros_ = std::max(
            peak_active_macros_, active_macro_count_);
    }

    std::optional<FuncInstruction> issue_active_macro()
    {
        if (active_macro_count_ == 0) {
            last_trace_.action = IcuQueueAction::MacroWait;
            return std::nullopt;
        }
        std::optional<std::size_t> selectedSlot;
        for (std::size_t slot = 0; slot < MacroContextDepth; ++slot) {
            const auto& active = (*active_macro_storage_)[slot];
            if (!active.valid()) continue;
            if (active.issue_cycle() < cycle_)
                throw StaticScheduleError(
                    "ICU macro expansion missed an issue cycle");
            if (active.issue_cycle() != cycle_) continue;
            if (selectedSlot.has_value())
                throw StaticScheduleError(
                    "overlapping ICU macros issue on the same queue cycle");
            selectedSlot = slot;
        }

        if (!selectedSlot.has_value()) {
            last_trace_.action = IcuQueueAction::MacroWait;
            return std::nullopt;
        }
        auto& dueSlot = (*active_macro_storage_)[*selectedSlot];
        auto due = ActiveMacroCodec::unpack(dueSlot.payload);
        auto result = due.instruction;
        last_dispatched_ = result;
        last_dispatched_pc_ = dueSlot.pc;
        last_trace_.issue_pc = dueSlot.pc;
        last_trace_.action = IcuQueueAction::MacroIssue;
        ++issued_count_;
        --macro_remaining_points_;

        const bool complete = ActiveMacroCodec::advance_after_issue(due);
        if (!complete) {
            dueSlot.payload = ActiveMacroCodec::pack(due);
        } else if (raw_macro_mode_ && static_cast<bool>(macro_decoder_)) {
            macro_decoder_->record_context_completion(
                dueSlot.admission_cycle, cycle_);
        }
        if (complete) {
            dueSlot.reset();
            --active_macro_count_;
        }
        return result;
    }

    std::optional<std::size_t> earliest_active_macro_release_cycle() const
    {
        // Active Context RAM is shallow in hardware; this models the parallel
        // minimum reduction across its statically known release-cycle fields.
        if (active_macro_count_ == 0) return std::nullopt;
        std::optional<std::size_t> result;
        for (const auto& active : *active_macro_storage_) {
            if (!active.valid()) continue;
            const auto release = active.release_cycle();
            result = result.has_value()
                ? std::min(*result, release)
                : std::optional<std::size_t>{release};
        }
        return result;
    }

    std::size_t macro_remaining_points() const noexcept
    {
        return macro_remaining_points_;
    }

    std::vector<std::optional<Entry>> imem_{};
    std::size_t short_nop_slots_{};
    std::size_t short_records_left_{};
    std::optional<std::size_t> short_word_address_;
    isa::EncodedVxmIcuWord short_word_{};
    std::vector<std::optional<RawImemWord>> raw_imem_{};
    IcuMacroQueueKind raw_macro_kind_{IcuMacroQueueKind::Mem};
    IcuQueueControlFrontend queue_controls_{};
    std::uint32_t queue_control_end_cycle_{0};
    std::function<QueueTransportResult(std::uint32_t)> queue_transport_executor_{};
    std::size_t queue_control_wait_cycles_{0};
    std::size_t queue_control_physical_cycles_{0};
    std::size_t raw_macro_word_count_{0};
    std::optional<FuncInstruction> host_last_native_{};
    std::vector<MemMacro> pending_mem_macros_{};
    bool raw_macro_mode_{false};
    std::unique_ptr<MacroDecoder> macro_decoder_{};
    std::deque<Entry> iq_{};
    std::deque<std::size_t> iq_pcs_{};
    std::deque<PendingFetch> pending_fetches_{};
    std::optional<FuncInstruction> last_dispatched_{};
    std::optional<FuncInstruction> repeat_instruction_{};
    std::optional<FuncInstruction> repeat_2d_instruction_{};
    // Active Context RAM is a fixed-depth physical structure. Its valid and
    // next-issue fields form a flat compare array against the current cycle;
    // the payload is selected only for the unique matching slot. Heap
    // allocation is a host-model detail that keeps dormant queue objects
    // small and does not model dynamically sized hardware.
    std::unique_ptr<ActiveMacroStorage> active_macro_storage_{};
    std::size_t active_macro_count_{0};
    std::size_t macro_remaining_points_{0};
    std::size_t peak_active_macros_{0};
    std::priority_queue<ActiveStreamNd,
        std::vector<ActiveStreamNd>, LaterStreamNdIssue>
        active_stream_nd_{};
    std::size_t stream_nd_remaining_points_{0};
    std::optional<IcuSynchronizedInstruction<FuncInstruction>>
        synchronized_instruction_{};
    std::optional<std::size_t> synchronized_descriptor_pc_{};
    std::size_t synchronized_remaining_{0};
    std::size_t synchronized_index_{0};
    std::size_t synchronized_elapsed_cycles_{0};
    bool synchronized_waiting_{false};
    std::optional<std::size_t> last_dispatched_pc_{};
    std::size_t nop_remaining_{0};
    std::size_t repeat_remaining_{0};
    std::size_t repeat_interval_{1};
    std::size_t repeat_cooldown_{0};
    std::int64_t repeat_address_stride_{0};
    std::size_t repeat_index_{0};
    IcuRepeat2D repeat_2d_{};
    bool repeat_2d_active_{false};
    std::size_t repeat_2d_inner_{0};
    std::size_t repeat_2d_outer_{0};
    std::size_t repeat_2d_cooldown_{0};
    std::size_t notification_tokens_{0};
    std::deque<TaggedNotification> synchronized_notifications_{};
    bool notify_emitted_{false};
    std::size_t fetch_pc_{0};
    std::size_t program_end_pc_{0};
    std::size_t fetched_count_{0};
    std::size_t issued_count_{0};
    std::size_t synchronized_issued_count_{0};
    std::size_t synchronized_completed_count_{0};
    // Simulator trace/error timestamp. Raw physical queue roles never compare
    // this value to decide when to issue; only the software Legacy role does.
    std::size_t cycle_{0};
    // Compiler compatibility only. Physical ICU packets never observe this
    // value: old absolute starts are converted to queue-local NOPs before the
    // zero-relative packet is appended. QueueRole::Legacy remains the
    // explicitly non-hardware simulation path with absolute scheduling.
    std::size_t raw_compatibility_cycle_{0};
    bool raw_compatibility_cycle_known_{true};
    bool configured_{false};
    bool launched_{false};
    bool underflowed_{false};
    IcuQueueCycleTrace last_trace_{};
    bool task_owned_{},task_running_{},task_preparing_{},task_output_queue_{};
    MacroTaskParameters task_parameters_{};
    std::vector<MacroTaskBinding> task_bindings_;
};

} // namespace ftlpu
