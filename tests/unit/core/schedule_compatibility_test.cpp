#include "ftlpu/c2c/weight_page.hpp"
#include "ftlpu/mem/slice.hpp"
#include "ftlpu/sxm/fifo_timing.hpp"
#include "ftlpu/core/instruction_codec.hpp" // Historical runtime inclusion path.
#include "ftlpu/mxm/native_dequant.hpp"
#include "ftlpu/mxm/program.hpp"
#include "ftlpu/system/tsp_slice_system.hpp"

#include <cassert>
#include <limits>
#include <memory>
#include <type_traits>

using namespace ftlpu;

template<class Error, class F>
static void rejects(F f)
{
    try { f(); } catch (const Error&) { return; }
    throw std::logic_error("expected a rejected schedule operand");
}

int main()
{
    const WeightPageId id{3, 0x200000005ull};
    const WeightPageRequest page{id, {{{0x100000000ull, 3, 0, 0, 0, 0}, 0}}};
    assert(page.id == id && page.id != (WeightPageId{4, id.page}));
    const auto& segment = page.segments.front();
    assert(segment.ddr_stride == hw::kPhysicalVectorBytes && segment.row_stride == 1);
    const auto decoded = decode_expert_weight_segment(expert_weight_segment_words(segment.physical));
    assert(decoded.ddr_address == 0x100000000ull && decoded.fabric_stream == pins::data_sr[0]);
    assert(MemInstruction::WriteTap(0, StreamId::East(0)).preserve_stream);
    using Queue = InstructionControlUnit::MemIcu;
    static_assert(std::is_same_v<isa::EncodedMemIcuWord, Queue::Entry>);
    const auto nop = Queue::encode_control_raw_word(IcuControlInstruction::Nop(5));
    const isa::EncodedMemIcuWord raw{{nop.lanes[0], nop.lanes[1], nop.lanes[2]}};
    const auto op = Queue::decode_control_raw_word(raw);
    assert(op.opcode == IcuControlOpcode::Nop && op.count == 5);
    using Timing = MemArrayModel::ReadTiming;
    auto chip = std::make_unique<TspSliceSystem>();
    auto& east = chip->mem_array(Hemisphere::East);
    auto& west = chip->mem_array(Hemisphere::West);
    assert(east.read_timing() == Timing::Main && west.read_timing() == Timing::Main);
    rejects<std::invalid_argument>([&] { chip->set_mem_read_timing(static_cast<Timing>(9)); });
    chip->set_mem_read_timing(Timing::RegisteredR1);
    assert(east.read_timing() == Timing::RegisteredR1 && west.read_timing() == Timing::RegisteredR1);
    assert(west.bank_writes_drained(0, 0));
    west.enqueue_instruction(0, MemInstruction::Write(0, StreamId::West(0)));
    assert(!west.bank_writes_drained(0, 0) && east.bank_writes_drained(0, 0));
    rejects<std::logic_error>([&] { chip->set_mem_read_timing(Timing::Main); });
    assert(east.read_timing() == Timing::RegisteredR1 && west.read_timing() == Timing::RegisteredR1);
    static_assert(sxm_config::transpose_latency == hw::kLanesPerTile);
    static_assert(!std::is_convertible_v<MxmControlInstruction, MxmCommandRun>);
    static_assert(!std::is_convertible_v<MxmDequantInstruction, rtl::DequantInstruction>);

    using Op = MxmControlInstruction;
    using Mode = MxmWeightInputMode;
    using Format = MxmDataFormat;
    auto col = Op::IWColumn(0, 0, 1, Mode::Direct16, hw::kEastStreams - 2);
    assert(col.weight_inner_column == 1 && col.weight_load_mode == MxmWeightLoadMode::Vector);
    assert(Op::IWDirect16().weight_input_mode == Mode::Direct16);
    assert(Op::Compute(0, 0, 0, 4).accumulator_address == 4);
    assert(Op::AccumulatorRead(0).opcode == MxmControlOpcode::AccumulatorRead);
    assert(Op::IsLoadActivation().decode_operation == MxmIsOperation::LoadActivation);
    assert(Op::IsStreamCompute(0).decode_operation == MxmIsOperation::StreamCompute);
    rejects<std::out_of_range>([] { Op::IW(rtl::Config::weight_buffers); });
    rejects<std::out_of_range>([] { Op::IW(0, hw::kMxmSupercellsPerPlane); });
    rejects<std::out_of_range>([] { Op::IWColumn(0, 0, hw::kMxmSupercellColumns); });
    rejects<std::out_of_range>([] { Op::AccumulatorRead(hw::kMxmAccumulatorRows); });
    rejects<std::out_of_range>([] { Op::Compute(0, std::numeric_limits<std::size_t>::max()); });
    rejects<std::out_of_range>([] { Op::IWColumn(0, 0, 0, Mode::Direct16, hw::kEastStreams - 1); });
    rejects<std::invalid_argument>([] { Op::IsStreamCompute(0, 0, Format::BFloat16, 0, 1); });

    const auto scale = MxmDequantInstruction::Scale(0.5f);
    assert(scale.scale_bf16 == 0x3f00 && MxmDequantInstruction::ScaleBits(0x3f00).scale() == 0.5f);
    assert(rtl::fp::dequant(2, 0, scale.scale_bf16) == 0x3f80);
    const auto select = [](Mode m, bool bank) {
        return mxm_dequant_selector(m, Format::BFloat16, bank).encode();
    };
    assert(select(Mode::Int8DequantBf16, true) == 1);
    assert(select(Mode::Fp8DequantBf16, true) == 5);
    assert(select(Mode::Direct16, false) == 6); // BF16, never FP4
    rejects<std::invalid_argument>([&] { select(Mode::Direct16, true); });
    rejects<std::invalid_argument>([&] { select(static_cast<Mode>(3), false); });
    rejects<std::invalid_argument>([] {
        mxm_dequant_selector(Mode::Direct16, Format::Float16, false);
    });
}
