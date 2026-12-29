#pragma once
#include "ftlpu/core/batch_dot.hpp"
#include <algorithm>
#include <limits>

namespace ftlpu::rtl::fp {
// Rebase an entire 16-term operand onto its smallest nonzero exponent.
// A finite BF16 value becomes a signed integer * 2^(base-127-7). The
// maximum integer here is 255 << 21. Nonzero exponents range over at
// most 21 positions per operand, so the RTL alignment distance <= 43.
// The leading product bit is at 14 or 15 and the RTL window at 58:
// not a single product can lose a bit. 16 signed products fit in int64.
// Fail closed to the original aligned path for every other exponent set.
struct NarrowOperand {
  std::int32_t coeff[16];
  int base = 0;
};

struct NarrowWeights {
  // One 64-byte record per term, in logical output order.
  std::int32_t coeff[16][16];
  int base = 0;
  bool prepared = false;
};

template<unsigned Count>
inline int narrow_base(const std::uint16_t* data) {
  unsigned low = 255, high = 0;
  for (unsigned i=0; i<Count; ++i) {
    const unsigned e = (data[i] >> 7) & 255;
    if (e) low = std::min(low,e);
    high = std::max(high,e);
  }
  if (!high) return 127;
  return high==255 || high-low>21 ? 0 : int(low);
}
inline std::int32_t narrow_integer(std::uint16_t x, int base) {
  const int exp = (x >> 7) & 255;
  if (!exp) return 0; // Same DAZ as dot().
  const int m = (128 + (x & 127)) << (exp - base);
  return x & 0x8000 ? -m : m;
}
inline void prepare_operand(NarrowOperand& out, const std::uint16_t* data) {
  out.base = narrow_base<16>(data);
  if (out.base)
    for (unsigned i=0; i<16; ++i) out.coeff[i] = narrow_integer(data[i],out.base);
}
inline void prepare_weights(NarrowWeights& out,const std::uint16_t* row_major, unsigned head) {
  out.prepared = true;
  out.base = narrow_base<256>(row_major);
  if (!out.base) return;
  for (unsigned n=0; n<16; ++n) {
    const auto* row = row_major + 16 * ((head+n)&15);
    for (unsigned j=0; j<16; ++j)
      out.coeff[j][n] = narrow_integer(row[j],out.base);
  }
}
inline bool narrow_available() {
#ifdef FTLPU_X86_DOT
  return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512dq");
#else
  return false;
#endif
}
#ifdef FTLPU_X86_DOT
__attribute__((target("avx512f,avx512dq")))
inline bool narrow_dot(const NarrowOperand& a, const NarrowWeights& b, std::uint32_t* dst) {
  const int scale = a.base + b.base - 254 - 14;
  // In this interval all nonzero sums, even after complete cancellation
  // except for a single bit, round to normal finite binary32 values.
  if (!a.base || !b.base || scale < -126 || scale > 65) return false;
  auto even = _mm512_setzero_si512(), odd = even;
  for (unsigned i=0; i<16; ++i) {
    const auto x = _mm512_set1_epi32(a.coeff[i]);
    const auto y = _mm512_loadu_si512(b.coeff[i]);
    even = _mm512_add_epi64(even,_mm512_mul_epi32(x,y));
    odd = _mm512_add_epi64(odd,_mm512_mul_epi32(x,_mm512_srli_epi64(y,32)));
  }
  // Same single RNE rounding as pack(). Apply the exact power of two
  // after rounding, preserving +0. SAE ignores the host rounding mode.
  constexpr int rn = _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC;
  const auto low = _mm512_cvt_roundepi64_ps(even,rn);
  const auto high = _mm512_cvt_roundepi64_ps(odd,rn);
  const auto interleaved = _mm512_permutexvar_epi32(
      _mm512_setr_epi32(0,8,1,9,2,10,3,11,4,12,5,13,6,14,7,15),
      _mm512_castps_si512(_mm512_insertf32x8(_mm512_castps256_ps512(low),high,1)));
  const auto valid = _mm512_cmpneq_epi32_mask(interleaved,_mm512_setzero_si512());
  _mm512_storeu_si512(dst,_mm512_maskz_add_epi32(valid,interleaved,
      _mm512_set1_epi32(int(std::uint32_t(scale)<<23))));
  return true;
}

__attribute__((target("avx512f")))
inline void add_packet(const std::uint32_t* a,const std::uint32_t* b,std::uint32_t* out) {
  // The partial-adder uses IEEE RNE, gradual underflow and a canonical
  // quiet NaN. Do not inherit FTZ/DAZ from a host embedding the simulator.
  if (_mm_getcsr() & ((1u << 15) | (1u << 6))) {
    for (unsigned i=0; i<16; ++i) out[i] = add(a[i],b ? b[i] : 0);
    return;
  }
  const auto x = _mm512_loadu_si512(a);
  const auto y = b ? _mm512_loadu_si512(b) : _mm512_setzero_si512();
  const auto s = _mm512_castps_si512(_mm512_add_round_ps(
      _mm512_castsi512_ps(x),_mm512_castsi512_ps(y),
      _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
  const auto invalid = _mm512_cmpgt_epi32_mask(
      _mm512_and_si512(s,_mm512_set1_epi32(0x7fffffff)),_mm512_set1_epi32(0x7f800000));
  _mm512_storeu_si512(out,_mm512_mask_mov_epi32(s,invalid,_mm512_set1_epi32(qnan)));
}
#endif
} // namespace ftlpu::rtl::fp
