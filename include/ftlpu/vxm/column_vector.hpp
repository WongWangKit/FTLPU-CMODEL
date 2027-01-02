#pragma once
#include "ftlpu/core/host_vector.hpp"
#include "ftlpu/vxm/native_datapath.hpp"

namespace ftlpu::rtl::vxmath {
#ifdef FTLPU_X86_DOT
// A vector contains independent physical lanes of a single column, for one
// issue only. Preserve Bypass/Negate payloads, arithmetic NaN canonicalization,
// and the special (+0) outcome of Max on any pair of zeroes.
__attribute__((target("avx512f")))
inline void basic512(std::uint32_t *out, VxmOperation op, const std::uint32_t *lhs,
                     const std::uint32_t *rhs, __mmask16 lanes) {
  constexpr int rne = _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC;
  const auto a = _mm512_maskz_loadu_epi32(lanes, lhs);
  const auto b = _mm512_maskz_loadu_epi32(lanes, rhs);
  const auto x = _mm512_castsi512_ps(a), y = _mm512_castsi512_ps(b);
  const auto magnitude = _mm512_set1_epi32(0x7fffffff);
  const auto inf = _mm512_set1_epi32(0x7f800000);
  __m512i result;
  __mmask16 invalid{};
  switch (op) {
  case VxmOperation::Bypass:
    result = a;
    break;
  case VxmOperation::Negate:
    result = _mm512_xor_si512(a, _mm512_set1_epi32(-2147483647 - 1));
    break;
  case VxmOperation::Max: {
    const auto ax = _mm512_and_si512(a, magnitude);
    const auto bx = _mm512_and_si512(b, magnitude);
    invalid = _mm512_cmpgt_epi32_mask(_mm512_max_epi32(ax,bx), inf);
    const auto nonzero = _mm512_cmpneq_epi32_mask(_mm512_or_si512(ax, bx),
                                                  _mm512_setzero_si512());
    result = _mm512_castps_si512(_mm512_maskz_max_round_ps(nonzero, x, y, _MM_FROUND_NO_EXC));
    break;
  }
  case VxmOperation::Add:
  case VxmOperation::Subtract:
  case VxmOperation::Multiply:
    result = _mm512_castps_si512(op == VxmOperation::Add ? _mm512_add_round_ps(x, y, rne)
                               : op == VxmOperation::Subtract ? _mm512_sub_round_ps(x, y, rne)
                                                              : _mm512_mul_round_ps(x, y, rne));
    invalid = _mm512_cmpgt_epi32_mask(_mm512_and_si512(result, magnitude), inf);
    break;
  default:
    throw std::invalid_argument("not a basic operation");
  }
  _mm512_mask_storeu_epi32(out, lanes,
      _mm512_mask_mov_epi32(result, invalid, _mm512_set1_epi32(fp::qnan)));
}

// Integer-only. Widening applies DAZ, narrowing rounds before flushing small
// results (a subnormal input can round up into the smallest normal BF16).
__attribute__((target("avx512f")))
inline void bf16_lanes(std::uint32_t *data, bool widen, __mmask16 lanes) {
  auto x = _mm512_maskz_loadu_epi32(lanes, data);
  if (widen) x = _mm512_slli_epi32(x, 16);
  const auto sign = _mm512_srli_epi32(x,31);
  const auto nan = _mm512_cmpgt_epi32_mask(
      _mm512_and_si512(x, _mm512_set1_epi32(0x7fffffff)), _mm512_set1_epi32(0x7f800000));
  auto high = _mm512_srli_epi32(x,16);
  if (!widen) {
    const auto tie = _mm512_and_si512(high, _mm512_set1_epi32(1));
    x = _mm512_add_epi32(x, _mm512_add_epi32(_mm512_set1_epi32(0x7fff), tie));
    high = _mm512_srli_epi32(x,16);
  }
  const auto normal = _mm512_test_epi32_mask(high, _mm512_set1_epi32(0x7f80));
  const auto signed_zero = _mm512_slli_epi32(sign,15);
  auto v = _mm512_mask_mov_epi32(signed_zero, normal, high);
  v = _mm512_mask_mov_epi32(v, nan, _mm512_or_si512(signed_zero, _mm512_set1_epi32(0x7fc0)));
  _mm512_mask_storeu_epi32(data, lanes, widen ? _mm512_slli_epi32(v, 16) : v);
}
#endif

template<std::size_t N>
inline void basic_lanes(std::array<std::uint32_t, N> &out, VxmOperation op,
                        const std::array<std::uint32_t, N> &a,
                        const std::array<std::uint32_t, N> &b) {
#ifdef FTLPU_X86_DOT
  if constexpr (N > 0 && N <= 16) {
    if (__builtin_cpu_supports("avx512f") && fp::gradual_underflow())
      return basic512(out.data(), op, a.data(), b.data(), __mmask16((1u << N) - 1));
  }
#endif
  for (unsigned i = 0; i < N; ++i)
    out[i] = basic(op, Format::Fp32, a[i], b[i]);
}

template<std::size_t N>
inline void convert_lanes(std::array<std::uint32_t, N> &data, Format from, Format to) {
#ifdef FTLPU_X86_DOT
  if constexpr (N > 0 && N <= 16) {
    if (__builtin_cpu_supports("avx512f") &&
        ((from == Format::Bf16 && to == Format::Fp32) ||
         (from == Format::Fp32 && to == Format::Bf16)))
      return bf16_lanes(data.data(), from == Format::Bf16, __mmask16((1u << N) - 1));
  }
#endif
  for (auto &bits : data) bits = convert(true, from, to, bits).bits;
}
} // namespace ftlpu::rtl::vxmath
