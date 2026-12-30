#include "ftlpu/system/tsp_slice_system.hpp"
#include <iostream>
#include <memory>

static void run(bool timing) {
  using namespace ftlpu;
  auto sys = std::make_unique<TspSliceSystem>();
  if (timing) sys->enable_fast_timing();
  const auto side = Hemisphere::East;
  auto &fabric = sys->stream_fabric(side);
  const auto col = sys->stream_layout().vxm_input.column;
  rtl::QuantInstruction q{rtl::QuantMode::Fp8Block32, false, 36, 10, 11};
  constexpr auto beats = 32 / hw::kLanesPerTile;
  auto &iq = sys->icu().quantize_iq(side);
  constexpr std::size_t base = 17, dest = 42;
  constexpr unsigned groups = 2;
  auto &load_iq = sys->icu().quant_scale_iq(side);
  auto parameter_mem = InstructionControlUnit::mem_queue(side, 3);
  for (unsigned group = 0; group < groups; ++group) {
    for (std::size_t r = 0; r < hw::kTileRows; ++r)
      sys->initialize_mem_sram_lane_byte(side, 3, r, base + group, 0,
                                         127 + group);
    sys->icu().enqueue_mem(
        parameter_mem, MemInstruction::Read(base + group, StreamId::West(12)));
  }
  // MEM requests at C0,C1. Load A at C1; load B and execute A at C2.
  load_iq.push_nop(1);
  for (unsigned group = 0; group < groups; ++group)
    load_iq.push_instruction({rtl::QuantScaleFormat::E8M0, 44, bool(group)});
  for (unsigned slice = 0; slice < 2; ++slice) {
    auto queue = InstructionControlUnit::mem_queue(side, slice);
    sys->icu().enqueue_mem_nop(queue, 1);
    for (unsigned b = 0; b < groups * beats; ++b) {
      for (std::size_t r = 0; r < hw::kTileRows; ++r)
        for (std::size_t l = 0; l < hw::kLanesPerTile; ++l)
          sys->initialize_mem_sram_lane_byte(side, slice, r, base + b, l,
                                             slice ? 0x43 : 0xe0);
      sys->icu().enqueue_mem(
          queue, MemInstruction::Read(base + b, StreamId::West(4 + slice)));
    }
  }
  auto sink = InstructionControlUnit::mem_queue(side, 2);
  sys->icu().enqueue_mem_nop(sink, 3 + rtl::ActivationQuantizer::latency);
  for (unsigned b = 0; b < groups * beats; ++b)
    sys->icu().enqueue_mem(sink,
                           MemInstruction::Write(dest + b, StreamId::East(10)));
  iq.push_nop(2);
  for (unsigned t = 0; t < groups * beats; ++t) {
    q.buffer = t >= beats;
    iq.push_instruction(q);
  }
  for (std::size_t t = 0; t < groups * beats + hw::kTileRows +
                                  rtl::ActivationQuantizer::latency + 3;
       ++t) {
    sys->tick({});
    for (std::size_t r = 0; r < hw::kTileRows; ++r) {
      const auto first = 2 + r + rtl::ActivationQuantizer::latency;
      bool expected = t >= first && t < first + groups * beats;
      auto value = fabric.cell(col, r, 0, StreamId::East(10));
      auto scale = fabric.cell(col, r, 0, StreamId::East(11));
      const bool second = t >= first + beats;
      if (value.valid != expected ||
          (!timing && expected && value.data != (second ? 118 : 126)) ||
          scale.valid != (t == first || t == first + beats) ||
          (!timing && scale.valid && scale.data != (second ? 128 : 127)))
        throw std::runtime_error("unexpected quantizer writeback at cycle " +
                                 std::to_string(t));
    }
  }
  for (unsigned b = 0; b < groups * beats; ++b)
    for (std::size_t r = 0; r < hw::kTileRows; ++r)
      for (std::size_t l = 0; l < hw::kLanesPerTile; ++l)
        if (!timing && sys->read_mem_sram_lane_byte(side, 2, r, dest + b, l) !=
            (b >= beats ? 118 : 126))
          throw std::runtime_error("quantized data did not reach MEM SRAM");
  if (sys->passive_bridge_transfer_count(side, 4) ||
      sys->passive_bridge_transfer_count(side, 5) ||
      sys->passive_bridge_transfer_count(side, 12))
    throw std::runtime_error(
        "consumed quantizer operands crossed the passive bridge");
}

int main() try {
  run(false);
  run(true);
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
