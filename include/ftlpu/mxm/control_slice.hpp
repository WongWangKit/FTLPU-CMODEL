#pragma once

#include "ftlpu/mxm/weight_dequantizer.hpp"

#include <cstddef>
#include <stdexcept>

namespace ftlpu {

// Source-level descriptors for SOFTWARE's affine_domains.hpp only. These
// describe legacy operands, NOT NMX2 capabilities, wire opcodes or cycles.
// Execution remains exclusively in the five queues of MxmProgram.
enum class MxmWeightLoadMode { Block, Vector };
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

    static void check_weight_buffer(std::size_t index) {
        if (index >= rtl::Config::weight_buffers) throw std::out_of_range("MXM buffer");
    }
    static void check_column(std::size_t col) {
        if (col >= hw::kMxmSupercellsPerPlane) throw std::out_of_range("MXM column");
    }
    static void check_accumulator_address(std::size_t row) {
        if (row >= hw::kMxmAccumulatorRows) throw std::out_of_range("MXM accumulator row");
    }
    static void check_data_format(MxmDataFormat format) {
        if (format != MxmDataFormat::Float16 && format != MxmDataFormat::BFloat16)
            throw std::invalid_argument("MXM data format");
    }
    static void check_is_mode(MxmIsMode mode) {
        if (mode != MxmIsMode::Block && mode != MxmIsMode::Vector)
            throw std::invalid_argument("MXM IS mode");
    }

    static MxmControlInstruction IW(std::size_t buffer = 0, std::size_t col = 0,
        MxmWeightInputMode mode = MxmWeightInputMode::Int8DequantBf16,
        std::size_t base = 0)
    {
        return load(buffer, col, mode, base, MxmWeightLoadMode::Block, 0);
    }
    static MxmControlInstruction IWDirect16(std::size_t buffer = 0,
        std::size_t col = 0, std::size_t base = 0)
    {
        return IW(buffer, col, MxmWeightInputMode::Direct16, base);
    }
    static MxmControlInstruction IWColumn(std::size_t buffer, std::size_t col,
        std::size_t inner, MxmWeightInputMode mode = MxmWeightInputMode::Int8DequantBf16,
        std::size_t base = 0)
    {
        return load(buffer, col, mode, base, MxmWeightLoadMode::Vector, inner);
    }

    static MxmControlInstruction AccumulatorRead(std::size_t row,
        std::size_t base = 0, bool clear = true,
        MxmAccumulatorOutputFormat output = MxmAccumulatorOutputFormat::Float32,
        MxmAccumulatorDestination dest = MxmAccumulatorDestination::Stream)
    {
        check_accumulator_address(row);
        if (output != MxmAccumulatorOutputFormat::Float32 &&
            output != MxmAccumulatorOutputFormat::BFloat16)
            throw std::invalid_argument("MXM output format");
        if (dest != MxmAccumulatorDestination::Stream && dest != MxmAccumulatorDestination::Sram)
            throw std::invalid_argument("MXM accumulator destination");
        check_range(base, output == MxmAccumulatorOutputFormat::Float32 ? 4 : 2, hw::kWestStreams);
        MxmControlInstruction op;
        op.opcode = MxmControlOpcode::AccumulatorRead;
        op.accumulator_address = row;
        op.stream_base = base;
        op.accumulator_clear = clear;
        op.accumulator_output_format = output;
        op.accumulator_destination = dest;
        return op;
    }

    static MxmControlInstruction Compute(std::size_t buffer = 0,
        std::size_t activation = 0, std::size_t base = 0, std::size_t row = 0,
        std::size_t stride = 1, MxmAccumulatorDestination dest = MxmAccumulatorDestination::Stream,
        MxmDataFormat format = MxmDataFormat::Float16, bool clear = true,
        MxmAccumulatorOutputFormat output = MxmAccumulatorOutputFormat::Float32)
    {
        check_weight_buffer(buffer);
        check_data_format(format);
        check_range(activation, 2, hw::kEastStreams);
        auto op = AccumulatorRead(row, base, clear, output, dest);
        op.opcode = MxmControlOpcode::Compute;
        op.weight_buffer = buffer;
        op.activation_stream_base = activation;
        op.accumulator_row_stride = stride;
        op.data_format = format;
        return op;
    }

    static MxmControlInstruction IsLoadActivation(std::size_t buffer = 0,
        std::size_t activation = 0, MxmDataFormat format = MxmDataFormat::BFloat16,
        MxmIsMode mode = MxmIsMode::Block)
    {
        check_weight_buffer(buffer);
        check_data_format(format);
        check_is_mode(mode);
        check_range(activation, 2, hw::kEastStreams);
        MxmControlInstruction op;
        op.opcode = MxmControlOpcode::IS;
        op.weight_buffer = buffer;
        op.activation_stream_base = activation;
        op.data_format = format;
        op.is_mode = mode;
        return op;
    }

    static MxmControlInstruction IsStreamCompute(std::size_t buffer,
        std::size_t base = 0, MxmDataFormat format = MxmDataFormat::BFloat16,
        std::size_t row = 0, std::size_t col = 0,
        MxmAccumulatorDestination dest = MxmAccumulatorDestination::Stream,
        bool clear = true, MxmIsMode mode = MxmIsMode::Block)
    {
        auto op = IsLoadActivation(buffer, 0, format, mode);
        check_column(col);
        check_accumulator_address(row);
        if (dest == MxmAccumulatorDestination::Stream) {
            if (col != 0) throw std::invalid_argument("partial IS output");
            check_range(base, 2, hw::kWestStreams);
        } else if (dest != MxmAccumulatorDestination::Sram) {
            throw std::invalid_argument("MXM accumulator destination");
        }
        op.decode_operation = MxmIsOperation::StreamCompute;
        op.stream_base = base;
        op.accumulator_address = row;
        op.weight_column = col;
        op.accumulator_destination = dest;
        op.accumulator_clear = clear;
        return op;
    }

private:
    static void check_range(std::size_t base, std::size_t count, std::size_t limit) {
        if (base > limit || count > limit - base) throw std::out_of_range("MXM stream range");
    }
    static MxmControlInstruction load(std::size_t buffer, std::size_t col,
        MxmWeightInputMode mode, std::size_t base, MxmWeightLoadMode shape, std::size_t inner)
    {
        check_weight_buffer(buffer);
        check_column(col);
        if (inner >= hw::kMxmSupercellColumns) throw std::out_of_range("MXM inner column");
        if (mode != MxmWeightInputMode::Direct16 && mode != MxmWeightInputMode::Int8DequantBf16
            && mode != MxmWeightInputMode::Fp8DequantBf16)
            throw std::invalid_argument("MXM weight input mode");
        // Width of a legacy logical operand, not the physical NMX2 load rate.
        const auto cols = shape == MxmWeightLoadMode::Block ? hw::kMxmSupercellColumns : 1;
        check_range(base, cols * (mode == MxmWeightInputMode::Direct16 ? 2 : 1), hw::kEastStreams);
        MxmControlInstruction op;
        op.weight_buffer = buffer;
        op.weight_column = col;
        op.weight_input_mode = mode;
        op.weight_stream_base = base;
        op.weight_load_mode = shape;
        op.weight_inner_column = inner;
        return op;
    }
};

} // namespace ftlpu
