#pragma once
#include "ftlpu/core/float_bits.hpp"
#include <array>
#include "ftlpu/core/host_vector.hpp"

namespace ftlpu::rtl::fp {

// A batch represents parallel outputs in ONE native Supercell. Each output
// uses its own common exponent and exactly the RTL 64-bit alignment window.
// No horizontal FP reductions, contraction, or host rounding-mode dependence.
using BatchDot = bool (*)(const std::uint16_t*, const std::uint16_t*, Dot*);

inline Dot finish_dot(std::uint64_t sum, int biased_max, unsigned position, bool lost) {
  if (!sum) return {0, lost};
  const bool negative = sum >> 63;
  const auto mag = negative ? std::uint64_t(0) - sum : sum;
  const auto l = lead(mag);
  return {pack(negative, biased_max - 254 + int(l) - int(position),
               mag << (63 - l)), lost};
}

#ifdef FTLPU_X86_DOT
// The aligned accumulator is a signed integer times 2^(E-254-58).
// When even a one-bit residue is normal and the rounded maximum still
// fits, a single signed conversion followed by an exponent adjustment is
// the same RNE as finish_dot(). Subnormal and overflow boundaries retain
// the integer jam/pack path. Exactly cancelled lanes must remain +0.
__attribute__((target("avx512f,avx512dq")))
inline bool finish_normal_octet(__m512i sum, const std::int32_t* exponent,
                                __mmask8 lost, Dot* out) {
  const auto e = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(exponent));
  const auto shift = _mm256_sub_epi32(e, _mm256_set1_epi32(254+58));
  const auto unsafe = _mm256_or_si256(
      _mm256_cmpgt_epi32(_mm256_set1_epi32(-126),shift),
      _mm256_cmpgt_epi32(shift,_mm256_set1_epi32(64)));
  if (_mm256_movemask_ps(_mm256_castsi256_ps(unsafe))) return false;
  const auto rounded = _mm256_castps_si256(_mm512_cvt_roundepi64_ps(
      sum, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
  const auto zero = _mm256_cmpeq_epi32(rounded,_mm256_setzero_si256());
  const auto bits = _mm256_andnot_si256(zero,
      _mm256_add_epi32(rounded,_mm256_slli_epi32(shift,23)));
  alignas(32) std::uint32_t values[8];
  _mm256_store_si256(reinterpret_cast<__m256i*>(values),bits);
  for (unsigned i=0; i<8; ++i) out[i] = {values[i], bool((lost >> i) & 1)};
  return true;
}

// The BF16 mantissa product p is in [2^14,2^16). Let h = p >> 15.
// Its exponent, offset by 254, is ex + ey + h. The leading bit cancels:
// (p << (position-14-h)) >> (maximum-ex-ey-h) is exactly
// (p << (position-14)) >> (maximum-ex-ey). Both shifts are unsigned;
// large right shifts yield zero and every discarded bit is observable.
// Keep the scalar exceptional-input path for NaNs, infinities and 0*Inf.
template<unsigned N>
__attribute__((target("avx512f,avx512bw")))
inline bool dot_avx512(const std::uint16_t* a, const std::uint16_t* transposed, Dot* out) {
  static_assert(N == 16);
  constexpr unsigned pos = 58;
  const auto zero = _mm512_setzero_si512();
  const auto exp_mask = _mm512_set1_epi32(255);
  __m512i product[N], base[N];
  auto maximum = zero;
  __mmask16 special = 0;
  for (unsigned j = 0; j < N; ++j) {
    const auto x = a[j];
    const auto ex = (x >> 7) & 255;
    if (ex == 255) return false;
    const auto y = _mm512_cvtepu16_epi32(
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(transposed + j*N)));
    const auto ey = _mm512_and_si512(_mm512_srli_epi32(y, 7), exp_mask);
    special |= _mm512_cmpeq_epi32_mask(ey, exp_mask);
    const auto live = ex ? _mm512_cmpneq_epi32_mask(ey, zero) : 0;
    const auto mant = _mm512_or_si512(_mm512_and_si512(y, _mm512_set1_epi32(127)),
                                      _mm512_set1_epi32(128));
    const auto p = _mm512_maskz_mullo_epi32(live, mant, _mm512_set1_epi32(128 + (x & 127)));
    const auto e = _mm512_maskz_add_epi32(live, ey, _mm512_set1_epi32(ex));
    maximum = _mm512_max_epi32(maximum, _mm512_add_epi32(e, _mm512_srli_epi32(p, 15)));
    // Store sign in bit 31. Magnitude is kept unsigned until after alignment.
    product[j] = _mm512_or_si512(p, _mm512_slli_epi32(
        _mm512_xor_si512(y, _mm512_set1_epi32(x)), 16));
    base[j] = e;
  }
  if (special) return false;
  alignas(64) std::int32_t exponent[N];
  _mm512_store_si512(exponent, maximum);
  for (unsigned half = 0; half < 2; ++half) {
    auto sum = zero;
    __mmask8 lost = 0;
    for (unsigned j = 0; j < N; ++j) {
      const auto delta = _mm512_sub_epi32(maximum, base[j]);
      const auto d = _mm512_cvtepu32_epi64(half ? _mm512_extracti64x4_epi64(delta, 1)
                                                 : _mm512_castsi512_si256(delta));
      const auto p = _mm512_cvtepi32_epi64(half ? _mm512_extracti64x4_epi64(product[j], 1)
                                                 : _mm512_castsi512_si256(product[j]));
      const auto m = _mm512_slli_epi64(_mm512_and_si512(p, _mm512_set1_epi64(65535)), pos-14);
      const auto aligned = _mm512_srlv_epi64(m, d);
      lost |= _mm512_cmpneq_epi64_mask(m, _mm512_sllv_epi64(aligned, d));
      const auto sign = _mm512_cmplt_epi64_mask(p, zero);
      sum = _mm512_add_epi64(sum, _mm512_mask_sub_epi64(aligned, sign, zero, aligned));
    }
    if (__builtin_cpu_supports("avx512dq") &&
        finish_normal_octet(sum,exponent+8*half,lost,out+8*half)) continue;
    alignas(64) std::uint64_t values[8];
    _mm512_store_si512(values, sum);
    for (unsigned i = 0; i < 8; ++i) {
      const auto k = 8*half+i;
      out[k] = finish_dot(values[i], exponent[k], pos, (lost >> i) & 1);
    }
  }
  return true;
}

#endif

#ifdef FTLPU_HOST_AVX2
template<unsigned N>
FTLPU_AVX2_KERNEL
inline bool dot_avx2(const std::uint16_t* a, const std::uint16_t* transposed, Dot* out) {
  static_assert(N == 8 || N == 16);
  constexpr unsigned pos = N == 16 ? 58 : 59;
  const auto zero = _mm256_setzero_si256();
  for (unsigned k = 0; k < N; k += 8) {
    __m256i prod[N], exp[N];
    auto maximum = zero, special = zero;
    for (unsigned j = 0; j < N; ++j) {
      const auto x = a[j];
      const auto ex = (x >> 7) & 255;
      if (ex == 255) return false;
      const auto y = _mm256_cvtepu16_epi32(
          _mm_loadu_si128(reinterpret_cast<const __m128i*>(transposed + j*N + k)));
      const auto mask = _mm256_set1_epi32(255);
      const auto ey = _mm256_and_si256(_mm256_srli_epi32(y, 7), mask);
      special = _mm256_or_si256(special, _mm256_cmpeq_epi32(ey, mask));
      const auto valid = ex ? _mm256_cmpgt_epi32(ey, zero) : zero;
      const auto my = _mm256_or_si256(_mm256_and_si256(y, _mm256_set1_epi32(127)),
                                      _mm256_set1_epi32(128));
      const auto p = _mm256_and_si256(valid, _mm256_mullo_epi32(my, _mm256_set1_epi32(128 + (x & 127))));
      const auto e = _mm256_and_si256(valid, _mm256_add_epi32(ey, _mm256_set1_epi32(ex)));
      maximum = _mm256_max_epi32(maximum, _mm256_add_epi32(e, _mm256_srli_epi32(p, 15)));
      prod[j] = _mm256_or_si256(p, _mm256_slli_epi32(_mm256_xor_si256(y, _mm256_set1_epi32(x)), 16));
      exp[j] = e;
    }
    if (!_mm256_testz_si256(special, special)) return false;
    alignas(32) std::int32_t exponent[8];
    _mm256_store_si256(reinterpret_cast<__m256i*>(exponent), maximum);
    for (unsigned half = 0; half < 2; ++half) {
      auto sum = zero, lost = zero;
      for (unsigned j = 0; j < N; ++j) {
        const auto delta = _mm256_sub_epi32(maximum, exp[j]);
        const auto d = _mm256_cvtepu32_epi64(half ? _mm256_extracti128_si256(delta,1)
                                                   : _mm256_castsi256_si128(delta));
        const auto p = _mm256_cvtepi32_epi64(half ? _mm256_extracti128_si256(prod[j],1)
                                                   : _mm256_castsi256_si128(prod[j]));
        const auto m = _mm256_slli_epi64(_mm256_and_si256(p, _mm256_set1_epi64x(65535)), pos-14);
        const auto v = _mm256_srlv_epi64(m, d);
        lost = _mm256_or_si256(lost, _mm256_xor_si256(m, _mm256_sllv_epi64(v, d)));
        const auto sign = _mm256_cmpgt_epi64(zero, p);
        sum = _mm256_add_epi64(sum, _mm256_sub_epi64(_mm256_xor_si256(v, sign), sign));
      }
      alignas(32) std::uint64_t values[4], discarded[4];
      _mm256_store_si256(reinterpret_cast<__m256i*>(values), sum);
      _mm256_store_si256(reinterpret_cast<__m256i*>(discarded), lost);
      for (unsigned i = 0; i < 4; ++i)
        out[k+4*half+i] = finish_dot(values[i], exponent[4*half+i], pos, discarded[i] != 0);
    }
  }
  return true;
}
#endif

inline BatchDot batch_dot(unsigned terms, unsigned outputs) {
#ifdef FTLPU_HOST_AVX2
  if (terms != outputs) return nullptr;
#ifdef FTLPU_X86_DOT
  if (terms == 16 && __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw"))
    return dot_avx512<16>;
#endif
  if (has_avx2()) {
    if (terms == 16) return dot_avx2<16>;
    if (terms == 8) return dot_avx2<8>;
  }
#endif
  return nullptr;
}
} // namespace ftlpu::rtl::fp
