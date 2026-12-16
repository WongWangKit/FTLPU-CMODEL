#pragma once
#include "ftlpu/icu/active_macro_context.hpp"
#include "ftlpu/icu/macro_bitstream_decoder.hpp"
#include <span>

namespace ftlpu {
struct MemMacro {
  IcuMacroSchedule schedule;
  MemInstruction instruction;
};

// Macro v1 reference assembler. Each descriptor uses a full native template;
// repeats and address induction occupy one context independent of trip count.
inline std::vector<IcuRawImemWord96>
encode_mem_macro_image(std::span<const MemMacro> macros) {
  if (macros.size() > 0xffffff)
    throw std::invalid_argument("MEM macro count");
  std::vector<IcuRawImemWord96> words(1);
  words[0].lanes[0] = 7u | (static_cast<unsigned>(macros.size()) << 4);
  if (macros.empty())
    return words;
  std::size_t cursor = 96;
  auto emit = [&](std::uint32_t value, unsigned width) {
    for (unsigned b = 0; b < width; ++b, ++cursor) {
      if (cursor / 96 == words.size())
        words.emplace_back();
      words[cursor / 96].lanes[(cursor % 96) / 32] |= ((value >> b) & 1u)
                                                      << (cursor % 32);
    }
  };
  emit(0, 3); // empty delta dictionary
  auto previous_cycle = macros[0].schedule.start_cycle;
  auto previous_address = macros[0].instruction.address;
  emit(static_cast<std::uint32_t>(previous_cycle), 32);
  emit(static_cast<std::uint32_t>(previous_address),
       std::bit_width(hw::kSramDepthRows - 1));
  for (std::size_t i = 0; i < macros.size(); ++i) {
    auto [s, op] = macros[i];
    (void)IcuActiveMacroContextCodec256<MemInstruction>::pack_initial(s, op);
    if (s.start_cycle < previous_cycle)
      throw std::invalid_argument("unsorted MEM macros");
    auto address = op.address;
    op.address = 0; // supplied by the initial operand or following delta
    emit(0, 1);
    emit(1, 1); // one run, extended native template
    emit(static_cast<std::uint32_t>(isa::encode_mem_instruction(op)), 32);
    emit(s.inner_count, 32);
    emit(s.inner_interval, 32);
    emit(s.inner_stride, 32);
    emit(s.outer_count, 32);
    emit(s.outer_interval, 32);
    emit(s.outer_stride, 32);
    emit(static_cast<unsigned>(s.induction_target), 2);
    if (i) {
      emit(31, 5);
      emit(1, 1); // absolute-width delta escape
      emit(s.start_cycle - previous_cycle, 32);
      emit(static_cast<std::uint32_t>(address) -
               static_cast<std::uint32_t>(previous_address),
           32);
    }
    previous_cycle = s.start_cycle;
    previous_address = address;
  }
  return words;
}
} // namespace ftlpu
