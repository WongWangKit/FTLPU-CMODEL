#pragma once
#include "ftlpu/core/float_bits.hpp"
#include "ftlpu/mxm/native_instruction.hpp"

namespace ftlpu::rtl::fp {
inline std::uint16_t dequant(WeightFormat format, std::uint8_t q,
                             std::uint8_t zero, WeightScaleMode mode,
                             std::uint32_t scale, std::uint8_t block_scale) {
  WeightOperand weight{};
  switch (format) {
  case WeightFormat::Int8: {
    const int difference = int(std::int8_t(q)) - int(std::int8_t(zero));
    weight = {unsigned(difference < 0 ? -difference : difference), 0,
              difference < 0};
    break;
  }
  case WeightFormat::Fp4E2M1: {
    const unsigned e = (q >> 1) & 3;
    weight = {(e ? 2u : 0u) + (q & 1u), e ? int(e) - 2 : -1,
              bool(q & 8)};
    break;
  }
  case WeightFormat::Fp8E4M3Fn:
    weight = e4m3fn(q);
    break;
  default:
    throw std::invalid_argument("reserved weight format");
  }
  const auto block = mode == WeightScaleMode::NvFp4
                         ? e4m3fn(block_scale)
                         : WeightOperand{1, 0, false};
  WeightOperand factor;
  if (mode == WeightScaleMode::Ue8m0) {
    factor = {1, int(scale & 255) - 127, false, (scale & 255) == 255};
  } else {
    const unsigned e = (scale >> 23) & 255;
    factor = {(e ? 0x800000u : 0) + (scale & 0x7fffff),
              e ? int(e) - 150 : -149, bool(scale >> 31),
              nan(scale), inf(scale)};
  }
  const auto sign = std::uint16_t((weight.sign ^ block.sign ^ factor.sign) << 15);
  const auto magnitude =
      std::uint64_t(weight.magnitude) * block.magnitude * factor.magnitude;
  if (weight.nan || block.nan || factor.nan || (factor.inf && !magnitude))
    return 0x7fc0;
  if (factor.inf)
    return sign | 0x7f80;
  if (!magnitude)
    return sign;

  // Round directly to BF16, including the subnormal range. Keep the exact
  // integer product until this step to avoid FP32/BF16 double rounding.
  const int exponent = weight.exponent + block.exponent + factor.exponent;
  const int leading = int(lead(magnitude));
  int biased = leading + exponent + 127;
  const int shift = biased > 0 ? leading - 7 : -133 - exponent;
  if (shift >= 64)
    return sign;
  auto rounded = shift <= 0 ? magnitude << -shift : magnitude >> shift;
  if (shift > 0) {
    const auto half = std::uint64_t(1) << (shift - 1);
    const auto remainder = magnitude & ((half << 1) - 1);
    if (remainder > half || (remainder == half && (rounded & 1)))
      ++rounded;
  }
  if (biased <= 0)
    return sign | std::uint16_t(rounded);
  if (rounded == 256) {
    rounded >>= 1;
    ++biased;
  }
  return sign | (biased >= 255 ? 0x7f80 :
                                 std::uint16_t((biased << 7) | (rounded & 127)));
}

inline std::uint16_t dequant(std::uint8_t q, std::uint8_t zero,
                             std::uint16_t scale) {
  return dequant(WeightFormat::Int8, q, zero, WeightScaleMode::Bf16,
                 std::uint32_t(scale) << 16, 0);
}
} // namespace ftlpu::rtl::fp
