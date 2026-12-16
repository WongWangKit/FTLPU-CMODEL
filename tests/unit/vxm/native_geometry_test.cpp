#include "ftlpu/vxm/slice.hpp"
#include <bit>
#include <iostream>
#include <memory>

using namespace ftlpu;

static void verify(unsigned chain, rtl::Format format) {
  auto slice = std::make_unique<VxmSlice>();
  VxmCommand command;
  auto &cfg = command.resident.config;
  cfg.global.chain = chain;
  cfg.global.compute = cfg.global.lhs = cfg.global.rhs = format;
  const unsigned beats = format == rtl::Format::Fp32 ? 2 : 1;
  cfg.global.lhs_bits = cfg.global.rhs_bits = beats == 2;
  const unsigned length = 2u << chain;
  for (unsigned q = 0; q < length; ++q)
    cfg.active[q] = true;
  cfg.words[0] = static_cast<std::uint8_t>(rtl::VxmOperation::Negate);
  slice->issue_native(command);
  std::array<unsigned, VxmSlice::kTileCount> sent{}, first{};
  std::array<std::array<unsigned, 2>, VxmSlice::kTileCount> received{};
  std::array<unsigned, VxmSlice::kTileCount> issued{}, arithmetic{};
  auto value = [format](unsigned tile, unsigned lane) {
    const unsigned id = tile * VxmSlice::kLanes + lane;
    if (format == rtl::Format::Fp32) return 0x3f800001u + 17 * id;
    return (format == rtl::Format::Bf16 ? 0x3f80u : 0x3c00u) + id;
  };
  for (unsigned cycle = 0; cycle < 100 + VxmSlice::kTileCount; ++cycle) {
    for (unsigned t = 0; t < VxmSlice::kTileCount; ++t) {
      if (!slice->expects_input(t)) continue;
      if (sent[t] >= beats) throw std::runtime_error("unexpected input request");
      VxmSlice::StreamMatrix in{};
      for (unsigned l = 0; l < VxmSlice::kLanes; ++l)
        for (unsigned s = 0; s < in[l].size(); ++s)
          in[l][s] = std::uint8_t(value(t, l) >> (16 * sent[t] + 8 * (s % 2)));
      slice->set_stream_inputs(t, in);
      ++sent[t];
    }
    slice->tick();
    for (unsigned t = 0; t < VxmSlice::kTileCount; ++t) {
      issued[t] += std::popcount(slice->issued_stages(t));
      arithmetic[t] += std::popcount(slice->arithmetic_stages(t));
    }
    for (unsigned t = 0; t < VxmSlice::kTileCount; ++t)
      for (const auto &out : slice->outputs_at(t)) {
        if (out.stream != length - 2 && out.stream != 8 + length - 2)
          throw std::runtime_error("unexpected output stream");
        auto &beat = received[t][out.stream >= 8];
        if (beat >= beats) throw std::runtime_error("unexpected output beat");
        if (!first[t]) first[t] = cycle;
        for (unsigned l = 0; l < VxmSlice::kLanes; ++l) {
          const auto actual = out.byte_values[l][0] | (unsigned(out.byte_values[l][1]) << 8);
          const unsigned negated = value(t, l) ^ (beats == 2 ? 0x80000000u : 0x8000u);
          if (actual != ((negated >> (16 * beat)) & 0xffff))
            throw std::runtime_error("native VXM lane or FP32 beat mismatch");
        }
        ++beat;
      }
    if (slice->idle()) break;
  }
  for (unsigned t = 0; t < VxmSlice::kTileCount; ++t)
    if (issued[t] != 2 * length || arithmetic[t] != 2 || !slice->idle() || sent[t] != beats || received[t][0] != beats ||
        received[t][1] != beats || first[t] != first[0] + t)
      throw std::runtime_error("incomplete or mistimed native VXM wave");
}

int main() {
  for (unsigned chain = 0; chain < 3; ++chain)
    for (auto format : {rtl::Format::Fp16, rtl::Format::Bf16, rtl::Format::Fp32})
      verify(chain, format);
  std::cout << "PASS native VXM " << VxmSlice::kTileCount << "x" << VxmSlice::kLanes
            << " chain depths 2/4/8, FP16/BF16/FP32\n";
}
