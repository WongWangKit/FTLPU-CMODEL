#pragma once
#include "ftlpu/rtl/mxm.hpp"

#include "ftlpu/core/hardware_params.hpp"
#include "ftlpu/mxm/array.hpp"
#include "ftlpu/mxm/supercell.hpp"
#include "ftlpu/mxm/weight_dequantizer.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <iomanip>
#include <optional>
#include <ostream>
#include <stdexcept>
#include <streambuf>
#include <string>

namespace ftlpu {

enum class MxmControlOpcode {
    IW = 0,
    Compute = 1,
    AccumulatorRead = 2,
    IS = 3,
};

enum class MxmIsOperation {
    LoadActivation = 0,
    StreamCompute = 1,
};

enum class MxmIsMode {
    Vector = 0,
    Block = 1,
};

enum class MxmAccumulatorDestination {
    Sram = 0,
    Stream = 1,
};

enum class MxmAccumulatorOutputFormat {
    Float32 = 0,
    BFloat16 = 1,
};

struct MxmControlInstruction {
    MxmControlOpcode opcode{MxmControlOpcode::IW};
    std::size_t weight_buffer{0};
    std::size_t weight_stream_base{0};
    std::size_t stream_base{0};
    std::size_t activation_stream_base{0};
    std::size_t weight_column{0};
    std::size_t accumulator_address{0};
    std::size_t accumulator_row_stride{1};
    MxmAccumulatorDestination accumulator_destination{
        MxmAccumulatorDestination::Stream};
    bool accumulator_clear{true};
    MxmWeightLoadMode weight_load_mode{MxmWeightLoadMode::Block};
    MxmWeightInputMode weight_input_mode{
        MxmWeightInputMode::Int8DequantBf16};
    std::size_t weight_inner_column{0};
    MxmDataFormat data_format{MxmDataFormat::Float16};
    MxmAccumulatorOutputFormat accumulator_output_format{
        MxmAccumulatorOutputFormat::Float32};
    MxmIsOperation decode_operation{MxmIsOperation::LoadActivation};
    MxmIsMode is_mode{MxmIsMode::Block};

    static MxmControlInstruction IW(
        std::size_t weight_buffer = 0,
        std::size_t weight_column = 0,
        MxmWeightInputMode weight_input_mode =
            MxmWeightInputMode::Int8DequantBf16,
        std::size_t weight_stream_base = 0)
    {
        check_weight_buffer(weight_buffer);
        check_column(weight_column);
        check_weight_stream_base(weight_stream_base, weight_input_mode,
            MxmWeightLoadMode::Block);
        auto instruction = MxmControlInstruction {};
        instruction.opcode = MxmControlOpcode::IW;
        instruction.weight_buffer = weight_buffer;
        instruction.weight_column = weight_column;
        instruction.weight_input_mode = weight_input_mode;
        instruction.weight_stream_base = weight_stream_base;
        return instruction;
    }

    static MxmControlInstruction IWDirect16(
        std::size_t weight_buffer = 0,
        std::size_t weight_column = 0,
        std::size_t weight_stream_base = 0)
    {
        return IW(
            weight_buffer,
            weight_column,
            MxmWeightInputMode::Direct16,
            weight_stream_base);
    }

    static MxmControlInstruction IWColumn(
        std::size_t weight_buffer,
        std::size_t weight_column,
        std::size_t weight_inner_column,
        MxmWeightInputMode weight_input_mode =
            MxmWeightInputMode::Int8DequantBf16,
        std::size_t weight_stream_base = 0)
    {
        check_weight_buffer(weight_buffer);
        check_column(weight_column);
        check_inner_column(weight_inner_column);
        auto instruction = IW(
            weight_buffer,
            weight_column,
            weight_input_mode,
            weight_input_mode == MxmWeightInputMode::PackedFp4Ue8m0 ? 1 : 0);
        instruction.weight_load_mode = MxmWeightLoadMode::Vector;
        instruction.weight_inner_column = weight_inner_column;
        instruction.weight_stream_base = weight_stream_base;
        check_weight_stream_base(weight_stream_base, weight_input_mode,
            MxmWeightLoadMode::Vector);
        return instruction;
    }

    static MxmControlInstruction IWColumnDirect16(
        std::size_t weight_buffer,
        std::size_t weight_column,
        std::size_t weight_inner_column,
        std::size_t weight_stream_base = 0)
    {
        return IWColumn(
            weight_buffer,
            weight_column,
            weight_inner_column,
            MxmWeightInputMode::Direct16,
            weight_stream_base);
    }

    static MxmControlInstruction Compute(
        std::size_t weight_buffer = 0,
        std::size_t activation_stream_base = 0,
        std::size_t stream_base = 0,
        std::size_t accumulator_address = 0,
        std::size_t accumulator_row_stride = 1,
        MxmAccumulatorDestination accumulator_destination =
            MxmAccumulatorDestination::Stream,
        MxmDataFormat data_format = MxmDataFormat::Float16,
        bool accumulator_clear = true,
        MxmAccumulatorOutputFormat accumulator_output_format =
            MxmAccumulatorOutputFormat::Float32)
    {
        check_weight_buffer(weight_buffer);
        check_activation_stream_base(activation_stream_base);
        check_stream_base(stream_base, accumulator_output_format);
        auto instruction = MxmControlInstruction {};
        instruction.opcode = MxmControlOpcode::Compute;
        instruction.weight_buffer = weight_buffer;
        instruction.stream_base = stream_base;
        instruction.activation_stream_base = activation_stream_base;
        instruction.accumulator_address = accumulator_address;
        instruction.accumulator_row_stride = accumulator_row_stride;
        instruction.accumulator_destination = accumulator_destination;
        instruction.accumulator_clear = accumulator_clear;
        instruction.data_format = data_format;
        instruction.accumulator_output_format = accumulator_output_format;
        return instruction;
    }

    static MxmControlInstruction AccumulatorRead(
        std::size_t accumulator_address,
        std::size_t stream_base = 0,
        bool clear = true,
        MxmAccumulatorOutputFormat accumulator_output_format =
            MxmAccumulatorOutputFormat::Float32,
        MxmAccumulatorDestination accumulator_destination =
            MxmAccumulatorDestination::Stream)
    {
        check_accumulator_address(accumulator_address);
        check_accumulator_read_stream_base(
            stream_base, accumulator_output_format);
        auto instruction = MxmControlInstruction {};
        instruction.opcode = MxmControlOpcode::AccumulatorRead;
        instruction.stream_base = stream_base;
        instruction.accumulator_address = accumulator_address;
        instruction.accumulator_clear = clear;
        instruction.accumulator_output_format = accumulator_output_format;
        instruction.accumulator_destination = accumulator_destination;
        return instruction;
    }

    static MxmControlInstruction IsLoadActivation(
        std::size_t activation_buffer = 0,
        std::size_t activation_stream_base = 0,
        MxmDataFormat data_format = MxmDataFormat::BFloat16,
        MxmIsMode is_mode = MxmIsMode::Block)
    {
        check_weight_buffer(activation_buffer);
        check_data_format(data_format);
        check_is_mode(is_mode);
        check_decode_activation_stream_base(
            activation_stream_base, is_mode);
        auto instruction = MxmControlInstruction {};
        instruction.opcode = MxmControlOpcode::IS;
        instruction.decode_operation = MxmIsOperation::LoadActivation;
        instruction.weight_buffer = activation_buffer;
        instruction.activation_stream_base = activation_stream_base;
        instruction.data_format = data_format;
        instruction.is_mode = is_mode;
        return instruction;
    }

    static MxmControlInstruction IsStreamCompute(
        std::size_t activation_buffer,
        std::size_t output_stream_base = 0,
        MxmDataFormat data_format = MxmDataFormat::BFloat16,
        std::size_t accumulator_address = 0,
        std::size_t accumulator_column = 0,
        MxmAccumulatorDestination accumulator_destination =
            MxmAccumulatorDestination::Stream,
        bool accumulator_clear = true,
        MxmIsMode is_mode = MxmIsMode::Block)
    {
        check_weight_buffer(activation_buffer);
        check_data_format(data_format);
        check_is_mode(is_mode);
        check_accumulator_address(accumulator_address);
        check_column(accumulator_column);
        check_accumulator_address(accumulator_address
            + (accumulator_column + hw::kMxmIsColumns - 1) / hw::kMxmSupercellsPerPlane);
        if (accumulator_destination
            == MxmAccumulatorDestination::Stream) {
            if (hw::kMxmIsColumns != hw::kMxmSupercellsPerPlane || accumulator_column != 0)
                throw std::invalid_argument("partial IS results must remain in ACC; use AccumulatorRead after assembling a complete vector");
            check_decode_output_stream_base(output_stream_base);
        }
        auto instruction = MxmControlInstruction {};
        instruction.opcode = MxmControlOpcode::IS;
        instruction.decode_operation = MxmIsOperation::StreamCompute;
        instruction.weight_buffer = activation_buffer;
        instruction.stream_base = output_stream_base;
        instruction.data_format = data_format;
        instruction.accumulator_address = accumulator_address;
        instruction.weight_column = accumulator_column;
        instruction.accumulator_destination = accumulator_destination;
        instruction.accumulator_clear = accumulator_clear;
        instruction.is_mode = is_mode;
        return instruction;
    }

    static void check_weight_buffer(std::size_t weight_buffer)
    {
        if (weight_buffer >= MxmSupercell::kWeightBuffers) {
            throw std::out_of_range("MXM weight buffer is outside the two-buffer set");
        }
    }

    static void check_column(std::size_t column)
    {
        if (column >= hw::kMxmSupercellsPerPlane) {
            throw std::out_of_range("MXM weight column is outside the array");
        }
    }

    static void check_inner_column(std::size_t column)
    {
        if (column >= hw::kMxmSupercellColumns) {
            throw std::out_of_range(
                "MXM weight inner column is outside the supercell");
        }
    }

    static void check_weight_load(
        MxmWeightLoadMode mode,
        std::size_t inner_column)
    {
        switch (mode) {
        case MxmWeightLoadMode::Block:
            if (!hw::kMxmSupportsWsBlock)
                throw std::invalid_argument("WS-block is disabled by the hardware configuration");
            if (inner_column != 0) {
                throw std::invalid_argument(
                    "MXM full-supercell IW cannot select an inner column");
            }
            return;
        case MxmWeightLoadMode::Vector:
            if (!hw::kMxmSupportsWsVector)
                throw std::invalid_argument("WS-vector is disabled by the hardware configuration");
            check_inner_column(inner_column);
            return;
        }
        throw std::invalid_argument("MXM weight load mode is invalid");
    }

    static void check_weight_input_mode(MxmWeightInputMode mode)
    {
        switch (mode) {
        case MxmWeightInputMode::PackedFp4Ue8m0:
        case MxmWeightInputMode::Fp8DequantBf16:
        case MxmWeightInputMode::Int8DequantBf16:
        case MxmWeightInputMode::Direct16:
            return;
        }
        throw std::invalid_argument("MXM weight input mode is invalid");
    }

    static void check_weight_stream_base(std::size_t stream_base,
        MxmWeightInputMode input_mode, MxmWeightLoadMode load_mode)
    {
        check_weight_input_mode(input_mode);
        if (input_mode == MxmWeightInputMode::PackedFp4Ue8m0) {
            // The packed load template selects the two fixed native RTL ports.
            const auto required = load_mode == MxmWeightLoadMode::Vector ? 0u : 1u;
            if (stream_base != required)
                throw std::invalid_argument("packed FP4 requires weight SR0 and parameter SR1");
            return;
        }
        const auto stream_count = load_mode == MxmWeightLoadMode::Vector
            ? input_mode != MxmWeightInputMode::Direct16 ? 1 : 2
            : input_mode != MxmWeightInputMode::Direct16
            ? hw::kMxmInt8LoadStreamsPerCycle
            : hw::kMxmLoadStreamsPerCycle;
        if (stream_base + stream_count > hw::kEastStreams) {
            throw std::out_of_range(
                "MXM weight stream range is outside the east stream set");
        }
    }

    static void check_data_format(MxmDataFormat format)
    {
        switch (format) {
        case MxmDataFormat::Float16:
        case MxmDataFormat::BFloat16:
            return;
        }
        throw std::invalid_argument("MXM data format is invalid");
    }

    static void check_activation_stream_base(
        std::size_t activation_stream_base)
    {
        const auto stream_count = hw::kMxmActivationStreamsPerVector;
        if (activation_stream_base + stream_count > hw::kEastStreams) {
            throw std::out_of_range(
                "MXM activation stream range is outside the east stream set");
        }
    }

    static void check_stream_base(
        std::size_t stream_base,
        MxmAccumulatorOutputFormat output_format =
            MxmAccumulatorOutputFormat::Float32)
    {
        const auto stream_count = output_format == MxmAccumulatorOutputFormat::BFloat16
            ? sizeof(std::uint16_t)
            : sizeof(float);
        if (stream_base + stream_count > hw::kWestStreams) {
            throw std::out_of_range(
                "MXM output stream range is outside the west stream set");
        }
    }

    static void check_accumulator_read_stream_base(
        std::size_t stream_base,
        MxmAccumulatorOutputFormat output_format =
            MxmAccumulatorOutputFormat::Float32)
    {
        const auto stream_count = output_format == MxmAccumulatorOutputFormat::BFloat16
            ? sizeof(std::uint16_t)
            : sizeof(float);
        if (stream_base + stream_count > hw::kWestStreams) {
            throw std::out_of_range(
                "MXM accumulator read stream range is outside the west stream set");
        }
    }

    static void check_accumulator_address(std::size_t address)
    {
        const auto rows = hw::kMxmAccumulatorRows;
        if (address >= rows) {
            throw std::out_of_range(
                "MXM accumulator address " + std::to_string(address)
                + " is outside the configured " + std::to_string(rows)
                + "-row SRAM");
        }
    }

    static void check_is_mode(MxmIsMode layout)
    {
        if (layout != MxmIsMode::Vector
            && layout != MxmIsMode::Block) {
            throw std::out_of_range("MXM decode layout is invalid");
        }
        if ((layout == MxmIsMode::Vector
                && !hw::kMxmSupportsIsVector)
            || (layout == MxmIsMode::Block
                && !hw::kMxmSupportsIsBlock)) {
            throw std::invalid_argument(
                "MXM decode layout is disabled by the hardware configuration");
        }
    }

    static void check_decode_activation_stream_base(
        std::size_t activation_stream_base,
        MxmIsMode layout = MxmIsMode::Block)
    {
        check_is_mode(layout);
        const auto kActivationStreams = sizeof(std::uint16_t);
        if (activation_stream_base + kActivationStreams
            > hw::kEastStreams) {
            throw std::out_of_range(
                "MXM decode activation stream range is outside the east stream set");
        }
    }

    static void check_decode_output_stream_base(std::size_t stream_base)
    {
        constexpr auto kOutputStreams = sizeof(std::uint16_t);
        if (stream_base + kOutputStreams > hw::kWestStreams) {
            throw std::out_of_range(
                "MXM decode output stream range is outside the west stream set");
        }
    }
};

class MxmControlSlice {
public:
    using WeightInput = MxmWeightInput;
    using InstructionSlot = std::optional<MxmControlInstruction>;
    using DequantInstructionSlot = std::optional<MxmDequantInstruction>;
    using WeightInputSlot = std::optional<WeightInput>;
    using WeightInputProvider = std::function<WeightInput(std::size_t)>;
    using ScaleInputProvider = std::function<std::uint16_t(std::size_t,std::size_t)>;

    struct ComputePulse {
        std::size_t weight_buffer{0};
        std::size_t activation_stream_base{0};
        std::size_t stream_base{0};
        std::size_t accumulator_address{0};
        std::size_t accumulator_row_stride{1};
        MxmAccumulatorDestination accumulator_destination{
            MxmAccumulatorDestination::Stream};
        bool accumulator_clear{true};
        MxmDataFormat data_format{MxmDataFormat::Float16};
        MxmAccumulatorOutputFormat accumulator_output_format{
            MxmAccumulatorOutputFormat::Float32};
    };

    struct DecodeActivationLoadPulse {
        std::size_t activation_buffer{0};
        std::size_t stream_base{0};
        MxmDataFormat data_format{MxmDataFormat::BFloat16};
        MxmIsMode layout{MxmIsMode::Block};
    };

    struct IsStreamComputePulse {
        std::size_t activation_buffer{0};
        std::size_t output_stream_base{0};
        MxmDataFormat data_format{MxmDataFormat::BFloat16};
        std::size_t accumulator_address{0};
        std::size_t accumulator_column{0};
        MxmAccumulatorDestination accumulator_destination{
            MxmAccumulatorDestination::Stream};
        bool accumulator_clear{true};
        MxmDequantInstruction dequant{};
        std::uint64_t wave_id{0};
        MxmIsMode layout{MxmIsMode::Block};
    };

    struct AccumulatorReadPulse {
        std::size_t address{0};
        std::size_t stream_base{0};
        bool clear{true};
        MxmAccumulatorOutputFormat output_format{
            MxmAccumulatorOutputFormat::Float32};
        MxmAccumulatorDestination destination{
            MxmAccumulatorDestination::Stream};
    };

    explicit MxmControlSlice(MxmArray& array)
        : array_(array)
    {
    }

    bool idle() const noexcept
    {
        for (const auto& row : fp4_destinations_)
            for (const auto& dst : row) if (dst) return false;
        if (!load_instruction_queue_.empty() || !compute_instruction_queue_.empty()
            || !dequant_instruction_queue_.empty()) return false;
        for (const auto& row : load_instruction_rows_) if (row) return false;
        for (const auto& row : compute_instruction_rows_) if (row) return false;
        for (const auto& row : dequant_instruction_rows_) if (row) return false;
        return true;
    }

    void reset()
    {
        for (auto& pipe : fp4_dequant_) pipe.reset();
        for (auto& row : fp4_destinations_) row.fill(std::nullopt);
        traced_load_={};traced_compute_={};
        load_instruction_queue_.clear();
        dequant_instruction_queue_.clear();
        registered_scale_.fill(std::nullopt);
        compute_instruction_queue_.clear();
        for (auto& slot : load_instruction_rows_) {
            slot.reset();
        }
        for (auto& slot : compute_instruction_rows_) {
            slot.reset();
        }
        for (auto& slot : dequant_instruction_rows_) {
            slot.reset();
        }
        for (auto& slot : weight_inputs_) {
            slot.reset();
        }
        compute_pulses_.fill(false);
        for (auto& pulse : compute_pulse_details_) {
            pulse.reset();
        }
        for (auto& pulse : accumulator_read_pulse_details_) {
            pulse.reset();
        }
        for (auto& pulse : decode_activation_load_pulse_details_) {
            pulse.reset();
        }
        for (auto& pulse : decode_stream_compute_pulse_details_) {
            pulse.reset();
        }
        for (auto& buffer : loaded_cells_) {
            for (auto& row : buffer) {
                row.fill(false);
            }
        }
        cycle_ = 0;
    }

    std::size_t cycle() const
    {
        return cycle_;
    }

    void issue_south(MxmControlInstruction instruction)
    {
        check_instruction(instruction);
        if (instruction.opcode == MxmControlOpcode::IW
            || (instruction.opcode == MxmControlOpcode::IS
                && instruction.decode_operation
                    == MxmIsOperation::LoadActivation)) {
            load_instruction_queue_.push_back(instruction);
        } else {
            compute_instruction_queue_.push_back(instruction);
        }
    }

    void issue_dequant_south(MxmDequantInstruction instruction)
    {
        dequant_instruction_queue_.push_back(instruction);
    }

    void set_weight_input(std::size_t tile, WeightInput input)
    {
        check_tile(tile);
        if (weight_inputs_[tile].has_value()) {
            throw std::logic_error("MXM tile weight input is occupied");
        }
        weight_inputs_[tile] = input;
    }

    const InstructionSlot& instruction_at(std::size_t tile) const
    {
        check_tile(tile);
        return load_instruction_rows_[tile];
    }

    const InstructionSlot& compute_instruction_at(std::size_t tile) const
    {
        check_tile(tile);
        return compute_instruction_rows_[tile];
    }
    void enable_cycle_trace(bool enabled=true){cycle_trace_enabled_=enabled;}
    const InstructionSlot& last_load_execution(std::size_t tile) const {check_tile(tile);return traced_load_[tile];}
    const InstructionSlot& last_compute_execution(std::size_t tile) const {check_tile(tile);return traced_compute_[tile];}

    const DequantInstructionSlot& dequant_instruction_at(
        std::size_t tile) const
    {
        check_tile(tile);
        return dequant_instruction_rows_[tile];
    }

    const WeightInputSlot& weight_input_at(std::size_t tile) const
    {
        check_tile(tile);
        return weight_inputs_[tile];
    }

    bool compute_active(std::size_t tile) const
    {
        check_tile(tile);
        return compute_pulses_[tile];
    }

    std::optional<std::size_t> output_stream_base(std::size_t tile) const
    {
        check_tile(tile);
        return compute_pulse_details_[tile].has_value()
            ? std::optional<std::size_t> {compute_pulse_details_[tile]->stream_base}
            : std::nullopt;
    }

    bool loaded_cell(std::size_t tile, std::size_t column) const
    {
        return loaded_cell(0, tile, column);
    }

    bool loaded_cell(std::size_t weight_buffer, std::size_t tile, std::size_t column) const
    {
        check_tile(tile);
        check_column(column);
        MxmControlInstruction::check_weight_buffer(weight_buffer);
        return loaded_cells_[weight_buffer][tile][column];
    }

    std::optional<std::size_t> compute_weight_buffer(std::size_t tile) const
    {
        check_tile(tile);
        return compute_pulse_details_[tile].has_value()
            ? std::optional<std::size_t> {compute_pulse_details_[tile]->weight_buffer}
            : std::nullopt;
    }

    std::optional<std::size_t> compute_activation_stream_base(std::size_t tile) const
    {
        check_tile(tile);
        return compute_pulse_details_[tile].has_value()
            ? std::optional<std::size_t> {compute_pulse_details_[tile]->activation_stream_base}
            : std::nullopt;
    }

    std::optional<ComputePulse> compute_pulse(std::size_t tile) const
    {
        check_tile(tile);
        return compute_pulse_details_[tile];
    }

    std::optional<AccumulatorReadPulse> accumulator_read_pulse(
        std::size_t tile) const
    {
        check_tile(tile);
        return accumulator_read_pulse_details_[tile];
    }

    std::optional<DecodeActivationLoadPulse> decode_activation_load_pulse(
        std::size_t tile) const
    {
        check_tile(tile);
        return decode_activation_load_pulse_details_[tile];
    }

    std::optional<IsStreamComputePulse> decode_stream_compute_pulse(
        std::size_t tile) const
    {
        check_tile(tile);
        return decode_stream_compute_pulse_details_[tile];
    }

    void tick(std::ostream& os, bool print_matrix = true, std::optional<std::size_t> log_tile = std::nullopt)
    {
        tick(os, nullptr, print_matrix, log_tile);
    }

    void tick(
        std::ostream& os,
        const WeightInputProvider& weight_provider,
        bool print_matrix = true,
        std::optional<std::size_t> log_tile = std::nullopt,
        const ScaleInputProvider& scale_provider = {})
    {
        if (log_tile.has_value()) {
            check_tile(*log_tile);
        }
        dispatch_load_instruction();
        dispatch_dequant_instruction();
        dispatch_compute_instruction();
        if(cycle_trace_enabled_){traced_load_=load_instruction_rows_;traced_compute_=compute_instruction_rows_;}
        fill_missing_weight_inputs(weight_provider);
        os << "mxm_control cycle " << cycle_ << '\n';
        execute(os, print_matrix, log_tile, scale_provider);
        advance();
        ++cycle_;
    }

private:
    static void check_tile(std::size_t tile)
    {
        if (tile >= hw::kMxmSupercellsPerPlane) {
            throw std::out_of_range("MXM control tile is outside the configured array");
        }
    }

    static void check_column(std::size_t column)
    {
        if (column >= hw::kMxmSupercellsPerPlane) {
            throw std::out_of_range("MXM control supercell column is outside the configured array");
        }
    }

    static void check_instruction(const MxmControlInstruction& instruction)
    {
        MxmControlInstruction::check_weight_buffer(instruction.weight_buffer);
        if (instruction.opcode == MxmControlOpcode::Compute) {
            MxmControlInstruction::check_data_format(
                instruction.data_format);
            MxmControlInstruction::check_activation_stream_base(
                instruction.activation_stream_base);
            MxmControlInstruction::check_stream_base(
                instruction.stream_base,
                instruction.accumulator_output_format);
            MxmControlInstruction::check_accumulator_address(
                instruction.accumulator_address);
            if (instruction.accumulator_row_stride == 0) {
                throw std::invalid_argument(
                    "MXM accumulator row stride must be at least one");
            }
        } else if (instruction.opcode == MxmControlOpcode::IS) {
            MxmControlInstruction::check_data_format(
                instruction.data_format);
            MxmControlInstruction::check_is_mode(
                instruction.is_mode);
            if (instruction.decode_operation
                == MxmIsOperation::LoadActivation) {
                MxmControlInstruction::check_decode_activation_stream_base(
                    instruction.activation_stream_base,
                    instruction.is_mode);
            } else if (instruction.decode_operation
                == MxmIsOperation::StreamCompute) {
                MxmControlInstruction::check_accumulator_address(
                    instruction.accumulator_address);
                MxmControlInstruction::check_column(
                    instruction.weight_column);
                MxmControlInstruction::check_accumulator_address(
                    instruction.accumulator_address
                    + (instruction.weight_column + hw::kMxmIsColumns - 1)
                        / hw::kMxmSupercellsPerPlane);
                if (instruction.accumulator_destination
                    == MxmAccumulatorDestination::Stream) {
                    if (hw::kMxmIsColumns != hw::kMxmSupercellsPerPlane
                        || instruction.weight_column != 0)
                        throw std::invalid_argument("partial IS results must remain in ACC; use AccumulatorRead after assembling a complete vector");
                    MxmControlInstruction::check_decode_output_stream_base(
                        instruction.stream_base);
                }
            } else {
                throw std::invalid_argument(
                    "MXM decode operation is invalid");
            }
        } else if (instruction.opcode == MxmControlOpcode::AccumulatorRead) {
            MxmControlInstruction::check_accumulator_address(
                instruction.accumulator_address);
            MxmControlInstruction::check_accumulator_read_stream_base(
                instruction.stream_base,
                instruction.accumulator_output_format);
        } else {
            MxmControlInstruction::check_column(instruction.weight_column);
            MxmControlInstruction::check_weight_load(
                instruction.weight_load_mode,
                instruction.weight_inner_column);
            MxmControlInstruction::check_weight_input_mode(
                instruction.weight_input_mode);
        }
    }

    class NullStream {
    public:
        std::ostream& stream()
        {
            return stream_;
        }

    private:
        class Buffer : public std::streambuf {
        public:
            int overflow(int c) override
            {
                return c;
            }
        };

        Buffer buffer_{};
        std::ostream stream_{&buffer_};
    };

    void dispatch_load_instruction()
    {
        if (load_instruction_rows_[0].has_value() || load_instruction_queue_.empty()) {
            return;
        }
        load_instruction_rows_[0] = load_instruction_queue_.front();
        load_instruction_queue_.pop_front();
    }

    void dispatch_compute_instruction()
    {
        if (compute_instruction_rows_[0].has_value() || compute_instruction_queue_.empty()) {
            return;
        }
        compute_instruction_rows_[0] = compute_instruction_queue_.front();
        compute_instruction_queue_.pop_front();
    }

    void dispatch_dequant_instruction()
    {
        if (dequant_instruction_rows_[0].has_value()
            || dequant_instruction_queue_.empty()) {
            return;
        }
        dequant_instruction_rows_[0] =
            dequant_instruction_queue_.front();
        dequant_instruction_queue_.pop_front();
    }

    void fill_missing_weight_inputs(const WeightInputProvider& weight_provider)
    {
        if (!weight_provider) {
            return;
        }

        for (std::size_t tile = 0; tile < hw::kMxmSupercellsPerPlane; ++tile) {
            const auto& instruction = load_instruction_rows_[tile];
            if (!instruction.has_value()
                || instruction->opcode != MxmControlOpcode::IW
                || weight_inputs_[tile].has_value()) {
                continue;
            }
            weight_inputs_[tile] = weight_provider(tile);
        }
    }

    // Block-form packed IW loads an E8M0 parameter bank. Column-form IW
    // consumes packed E2M1 bytes. Its low column bit selects the parameter
    // bank; the independent weight-buffer selector still addresses WS A/B.
    bool tick_fp4(std::size_t tile,const InstructionSlot& iw,std::ostream& os) {
        const bool issue=iw && iw->opcode==MxmControlOpcode::IW &&
            iw->weight_input_mode==MxmWeightInputMode::PackedFp4Ue8m0;
        auto& destinations=fp4_destinations_[tile];
        if (!issue && std::none_of(destinations.begin(),destinations.end(),
                [](const auto& destination){return destination.has_value();})) return false;
        auto& engine=fp4_dequant_[tile];
        const auto ready=destinations.back();
        // The supercell samples the registered D4 result on D5.
        if (ready) {
            const auto& w=engine.output().weight;
            if (!w || w->buffer!=ready->weight_buffer)
                throw std::logic_error("packed FP4 destination and RTL pipeline out of phase");
            if (iw && iw->weight_input_mode!=MxmWeightInputMode::PackedFp4Ue8m0 &&
                iw->opcode==MxmControlOpcode::IW && iw->weight_column==ready->weight_column)
                throw std::logic_error("two weight writes target the same MXM supercell");
            MxmArray::InputVector payload{};
            for (std::size_t lane=0;lane<hw::kLanesPerTile;++lane)
                payload[lane][ready->weight_inner_column]=MxmArray::Supercell::InputWord{
                    w->values.at(lane),lane+1==hw::kLanesPerTile};
            array_.tick_cell_iw_load(tile,ready->weight_column,
                MxmInstruction::IWColumn(w->buffer,ready->weight_inner_column),payload,os);
            loaded_cells_[w->buffer][tile][ready->weight_column]=
                array_.cell(tile,ready->weight_column).weight_buffer_valid(w->buffer);
        }
        for (std::size_t i=destinations.size()-1;i>0;--i) destinations[i]=destinations[i-1];
        destinations.front().reset();
        rtl::WeightDequantizer::Input ctl{};
        rtl::WeightDequantizer::Streams streams{};
        if (issue) {
            const bool param=iw->weight_load_mode==MxmWeightLoadMode::Block;
            const auto count=param?hw::kLanesPerTile:(hw::kLanesPerTile+1)/2;
            if (!weight_inputs_[tile]) throw std::logic_error("packed FP4 port has no data");
            for (std::size_t lane=0;lane<count;++lane) {
                const auto word=(*weight_inputs_[tile])[lane][0];
                if (!word || word->data>255) throw std::logic_error("invalid packed MXM byte");
                streams[iw->weight_stream_base].push_back(static_cast<std::uint8_t>(word->data));
            }
            weight_inputs_[tile].reset();
            if (param)
                ctl.load=rtl::ParamLoadInstruction{rtl::WeightScaleMode::Ue8m0,rtl::WeightZeroMode::Implicit,bool(iw->weight_buffer)};
            else {
                ctl.dequant=rtl::DequantInstruction{rtl::WeightFormat::Fp4E2M1,bool(iw->weight_inner_column%2)};
                ctl.weight_buffer=iw->weight_buffer;
                destinations.front()=iw;
            }
        }
        if (engine.tick(ctl,streams).fault)
            throw std::logic_error("RTL rejected packed FP4 operation or missing UE8M0 parameters");
        return issue;
    }

    void execute(std::ostream& os, bool print_matrix, std::optional<std::size_t> log_tile,
                 const ScaleInputProvider& scale_provider)
    {
        compute_pulses_.fill(false);
        for (auto& pulse : compute_pulse_details_) {
            pulse.reset();
        }
        for (auto& pulse : accumulator_read_pulse_details_) {
            pulse.reset();
        }
        for (auto& pulse : decode_activation_load_pulse_details_) {
            pulse.reset();
        }
        for (auto& pulse : decode_stream_compute_pulse_details_) {
            pulse.reset();
        }
        bool any = false;
        bool any_logged = false;
        for (std::size_t tile = 0; tile < hw::kMxmSupercellsPerPlane; ++tile) {
            const auto& instruction = load_instruction_rows_[tile];
            auto dequant_instruction = dequant_instruction_rows_[tile];
            if (dequant_instruction && dequant_instruction->loads_scale()) {
                if (!scale_provider) throw std::logic_error("MXM scale load has no stream provider");
                registered_scale_[tile] = scale_provider(tile,
                    dequant_instruction->scale_bf16-MxmDequantInstruction::kLoadScaleBase);
                dequant_instruction.reset();
            } else if (dequant_instruction && dequant_instruction->scale_bf16 == MxmDequantInstruction::kUseScale) {
                if (!registered_scale_[tile]) throw std::logic_error("MXM used uninitialized scale register");
                dequant_instruction = MxmDequantInstruction::ScaleBits(*registered_scale_[tile]);
            }
            bool dequant_consumed = false;
            const bool packed=tick_fp4(tile,instruction,os);
            if (instruction.has_value() && !packed) {
                any = true;
                const auto should_log = !log_tile.has_value() || tile == *log_tile;
                if (should_log) {
                    any_logged = true;
                    os << "  tile " << tile << " ";
                }
                if (instruction->opcode == MxmControlOpcode::IW) {
                    const auto needs_dequant =
                        instruction->weight_input_mode
                        != MxmWeightInputMode::Direct16;
                    dequant_consumed = needs_dequant;
                    if (needs_dequant != dequant_instruction.has_value()) {
                        throw std::logic_error(
                            needs_dequant
                                ? "MXM INT8 IW reached tile without a matching Dequant instruction"
                                : "MXM Dequant instruction cannot accompany a Direct16 IW");
                    }
                    if (!weight_inputs_[tile].has_value()) {
                        throw std::logic_error("MXM IW reached tile without local weight input");
                    }

                    if (should_log) {
                        os << "IW b" << instruction->weight_buffer
                           << " col=" << instruction->weight_column;
                        if (instruction->weight_load_mode
                            == MxmWeightLoadMode::Vector) {
                            os << " inner=" << instruction->weight_inner_column;
                        }
                        if (needs_dequant) {
                            os << (instruction->weight_input_mode == MxmWeightInputMode::Fp8DequantBf16 ? " fp8 scale=" : " int8 scale=")
                               << dequant_instruction->scale();
                        } else {
                            os << " direct16";
                        }
                        os << " inject ";
                    }
                    const auto column = instruction->weight_column;
                    const auto input = dequantizer_.convert(
                        *weight_inputs_[tile],
                        instruction->weight_load_mode,
                        instruction->weight_inner_column,
                        instruction->weight_input_mode,
                        dequant_instruction.value_or(
                            MxmDequantInstruction {}));
                    const auto load = instruction->weight_load_mode
                            == MxmWeightLoadMode::Vector
                        ? MxmInstruction::IWColumn(
                              instruction->weight_buffer,
                              instruction->weight_inner_column)
                        : MxmInstruction::IW(instruction->weight_buffer);
                    weight_inputs_[tile].reset();

                    any = true;
                    if (should_log) {
                        any_logged = true;
                        os << "  tile " << tile << " weight b" << instruction->weight_buffer
                           << " col=" << column;
                        if (instruction->weight_load_mode
                            == MxmWeightLoadMode::Vector) {
                            os << " inner=" << instruction->weight_inner_column;
                        }
                        os << " ";
                        array_.tick_cell_iw_load(
                            tile, column, load, input, os);
                    } else {
                        static NullStream null_stream;
                        array_.tick_cell_iw_load(
                            tile,
                            column,
                            load,
                            input,
                            null_stream.stream());
                    }
                    loaded_cells_[instruction->weight_buffer][tile][column]
                        = array_.cell(tile, column).weight_buffer_valid(
                            instruction->weight_buffer);
                } else if (
                    instruction->opcode == MxmControlOpcode::IS
                    && instruction->decode_operation
                        == MxmIsOperation::LoadActivation) {
                    if (should_log) {
                        os << "IsLoadActivation b"
                           << instruction->weight_buffer
                           << " stream="
                           << instruction->activation_stream_base
                           << " format="
                           << mxm_data_format_name(
                                  instruction->data_format)
                           << " layout="
                           << (instruction->is_mode
                                       == MxmIsMode::Block
                                   ? "is-block"
                                   : "is-vector")
                           << '\n';
                    }
                    decode_activation_load_pulse_details_[tile] =
                        DecodeActivationLoadPulse {
                            instruction->weight_buffer,
                            instruction->activation_stream_base,
                            instruction->data_format,
                            instruction->is_mode};
                }
            }

            const auto& compute_instruction = compute_instruction_rows_[tile];
            if (compute_instruction.has_value()) {
                any = true;
                const auto should_log = !log_tile.has_value() || tile == *log_tile;
                if (should_log) {
                    any_logged = true;
                }
                if (compute_instruction->opcode == MxmControlOpcode::Compute) {
                    if (should_log) {
                        os << "  tile " << tile << " Compute b"
                           << compute_instruction->weight_buffer
                           << " stream=" << compute_instruction->activation_stream_base
                           << " format="
                           << mxm_data_format_name(
                                  compute_instruction->data_format)
                           << " acc=" << compute_instruction->accumulator_address
                           << " out=" << compute_instruction->stream_base << '\n';
                    }
                    compute_pulses_[tile] = true;
                    compute_pulse_details_[tile] = ComputePulse {
                        compute_instruction->weight_buffer,
                        compute_instruction->activation_stream_base,
                        compute_instruction->stream_base,
                        compute_instruction->accumulator_address,
                        compute_instruction->accumulator_row_stride,
                        compute_instruction->accumulator_destination,
                        compute_instruction->accumulator_clear,
                        compute_instruction->data_format,
                        compute_instruction->accumulator_output_format,
                    };
                } else if (
                    compute_instruction->opcode == MxmControlOpcode::IS
                    && compute_instruction->decode_operation
                        == MxmIsOperation::StreamCompute) {
                    if (!dequant_instruction.has_value()) {
                        throw std::logic_error(
                            "MXM decode StreamCompute reached tile without a matching Dequant instruction");
                    }
                    dequant_consumed = true;
                    if (should_log) {
                        os << "  tile " << tile
                           << " IsStreamCompute b"
                           << compute_instruction->weight_buffer
                           << " weight_streams=E0..E31"
                           << " scale="
                           << dequant_instruction->scale()
                           << " layout="
                           << (compute_instruction->is_mode
                                       == MxmIsMode::Block
                                   ? "is-block"
                                   : "is-vector")
                           << " acc="
                           << compute_instruction->accumulator_address
                           << ':' << compute_instruction->weight_column
                           << (compute_instruction->accumulator_destination
                                   == MxmAccumulatorDestination::Sram
                               ? " dst=sram"
                               : " dst=stream");
                        if (compute_instruction->accumulator_destination
                            == MxmAccumulatorDestination::Stream) {
                            os << " out=W"
                               << compute_instruction->stream_base
                               << "..W"
                               << compute_instruction->stream_base
                                      + sizeof(std::uint16_t) - 1;
                        }
                        os << '\n';
                    }
                    decode_stream_compute_pulse_details_[tile] =
                        IsStreamComputePulse {
                            compute_instruction->weight_buffer,
                            compute_instruction->stream_base,
                            compute_instruction->data_format,
                            compute_instruction->accumulator_address,
                            compute_instruction->weight_column,
                            compute_instruction->accumulator_destination,
                            compute_instruction->accumulator_clear,
                            *dequant_instruction,
                            cycle_ - tile,
                            compute_instruction->is_mode};
                } else if (
                    compute_instruction->opcode
                    == MxmControlOpcode::AccumulatorRead) {
                    if (should_log) {
                        os << "  tile " << tile << " AccumulatorRead address="
                           << compute_instruction->accumulator_address
                           << " out=" << compute_instruction->stream_base
                           << (compute_instruction->accumulator_clear
                                   ? " clear" : " retain")
                           << (compute_instruction->accumulator_destination
                                       == MxmAccumulatorDestination::Stream
                                   ? " dst=stream" : " dst=sram")
                           << '\n';
                    }
                    accumulator_read_pulse_details_[tile] =
                        AccumulatorReadPulse {
                            compute_instruction->accumulator_address,
                            compute_instruction->stream_base,
                            compute_instruction->accumulator_clear,
                            compute_instruction->accumulator_output_format,
                            compute_instruction->accumulator_destination};
                }
            }
            if (dequant_instruction.has_value() && !dequant_consumed) {
                throw std::logic_error(
                    "MXM Dequant instruction reached tile without a matching INT8 weight consumer");
            }
        }

        if (!any || (log_tile.has_value() && !any_logged)) {
            os << "  idle\n";
        }
        if (print_matrix) {
            print_load_matrix(os, loaded_cells_, log_tile);
        }
    }

    static void print_load_matrix(
        std::ostream& os,
        const std::array<
            std::array<std::array<bool, hw::kMxmSupercellsPerPlane>, hw::kMxmSupercellsPerPlane>,
            MxmSupercell::kWeightBuffers>& loaded,
        std::optional<std::size_t> log_tile)
    {
        os << "  load_matrix:\n";
        const auto first_tile = log_tile.value_or(0);
        const auto end_tile = log_tile.has_value() ? first_tile + 1 : hw::kMxmSupercellsPerPlane;
        for (std::size_t buffer = 0; buffer < MxmSupercell::kWeightBuffers; ++buffer) {
            os << "    buffer " << buffer << ":\n";
            for (std::size_t tile = first_tile; tile < end_tile; ++tile) {
                os << "      row " << tile << ": ";
                for (std::size_t column = 0; column < hw::kMxmSupercellsPerPlane; ++column) {
                    os << (loaded[buffer][tile][column] ? 'L' : '.');
                }
                os << '\n';
            }
        }
    }

    void advance()
    {
        for (std::size_t tile = hw::kMxmSupercellsPerPlane - 1; tile > 0; --tile) {
            load_instruction_rows_[tile] = load_instruction_rows_[tile - 1];
            dequant_instruction_rows_[tile] =
                dequant_instruction_rows_[tile - 1];
            compute_instruction_rows_[tile] = compute_instruction_rows_[tile - 1];
        }
        load_instruction_rows_[0].reset();
        dequant_instruction_rows_[0].reset();
        compute_instruction_rows_[0].reset();
    }

    MxmArray& array_;
    MxmWeightDequantizer dequantizer_{};
    std::array<rtl::WeightDequantizer,hw::kMxmSupercellsPerPlane> fp4_dequant_;
    std::array<std::array<InstructionSlot,rtl::Config::dequant_stages-1>,hw::kMxmSupercellsPerPlane> fp4_destinations_{};
    std::deque<MxmControlInstruction> load_instruction_queue_{};
    std::deque<MxmDequantInstruction> dequant_instruction_queue_{};
    std::deque<MxmControlInstruction> compute_instruction_queue_{};
    std::array<InstructionSlot, hw::kMxmSupercellsPerPlane> load_instruction_rows_{};
    bool cycle_trace_enabled_{};
    std::array<InstructionSlot, hw::kMxmSupercellsPerPlane> traced_load_{},traced_compute_{};
    std::array<DequantInstructionSlot, hw::kMxmSupercellsPerPlane>
        dequant_instruction_rows_{};
    std::array<std::optional<std::uint16_t>, hw::kMxmSupercellsPerPlane> registered_scale_{};
    std::array<InstructionSlot, hw::kMxmSupercellsPerPlane> compute_instruction_rows_{};
    std::array<WeightInputSlot, hw::kMxmSupercellsPerPlane> weight_inputs_{};
    std::array<bool, hw::kMxmSupercellsPerPlane> compute_pulses_{};
    std::array<std::optional<ComputePulse>, hw::kMxmSupercellsPerPlane> compute_pulse_details_{};
    std::array<std::optional<AccumulatorReadPulse>, hw::kMxmSupercellsPerPlane>
        accumulator_read_pulse_details_{};
    std::array<
        std::optional<DecodeActivationLoadPulse>,
        hw::kMxmSupercellsPerPlane>
        decode_activation_load_pulse_details_{};
    std::array<
        std::optional<IsStreamComputePulse>,
        hw::kMxmSupercellsPerPlane>
        decode_stream_compute_pulse_details_{};
    std::array<
        std::array<std::array<bool, hw::kMxmSupercellsPerPlane>, hw::kMxmSupercellsPerPlane>,
        MxmSupercell::kWeightBuffers> loaded_cells_{};
    std::size_t cycle_{0};
};

} // namespace ftlpu
