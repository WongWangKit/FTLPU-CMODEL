#pragma once
#include "ftlpu/icu/active_macro_context.hpp"
#include "ftlpu/icu/macro_bitstream_decoder.hpp"
#include <span>
#include <tuple>

namespace ftlpu {
struct MemMacro {
  IcuMacroSchedule schedule;
  MemInstruction instruction;
};

// Macro v1: the default keeps one template per command. AffineRun uses
// one extended template and dictionary entry 0 for an entire regular run.
// This only compresses the image, not the number of dispatched contexts.
enum class MemMacroEncoding { Explicit, AffineRun };
inline std::vector<IcuRawImemWord96>
encode_mem_macro_image(std::span<const MemMacro> macros, MemMacroEncoding encoding) {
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
  const bool affine = encoding == MemMacroEncoding::AffineRun && macros.size() > 1;
  emit(affine ? 1 : 0, 3);
  auto signature = [](MemMacro m) {
    m.instruction.address = 0;
    const auto& s = m.schedule;
    return std::make_tuple(isa::encode_mem_instruction(m.instruction),
        s.inner_count, s.inner_interval, s.inner_stride,
        s.outer_count, s.outer_interval, s.outer_stride, s.induction_target);
  };
  auto step = [](const MemMacro& a, const MemMacro& b) {
    return std::pair{b.schedule.start_cycle - a.schedule.start_cycle,
                     std::int64_t(b.instruction.address) - std::int64_t(a.instruction.address)};
  };
  if (affine) {
    auto [dt, da] = step(macros[0], macros[1]);
    if (macros.size() > 65536 || !dt || dt >= (1u << 22) ||
        da < -8192 || da >= 8192 || macros[0].schedule.start_cycle > UINT32_MAX)
      throw std::invalid_argument("MEM affine run outside Macro v1 field range");
    emit(dt, 22);
    emit(static_cast<std::uint32_t>(da), 14);
  }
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
    if (affine && i) {
      if (s.start_cycle > UINT32_MAX || signature(macros[i]) != signature(macros[0]) ||
          step(macros[i-1], macros[i]) != step(macros[0], macros[1]))
        throw std::invalid_argument("irregular MEM affine run");
      emit(0, 1); // dictionary index 0
      continue;
    }
    emit(affine, 1);
    if (affine) emit(macros.size()-1, 16);
    emit(1, 1); // extended native template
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
inline std::vector<IcuRawImemWord96>
encode_mem_macro_image(std::span<const MemMacro> macros) {
  return encode_mem_macro_image(macros, MemMacroEncoding::Explicit);
}
} // namespace ftlpu
