#pragma once
#include "ftlpu/core/batch_dot.hpp"
#include <algorithm>
#include <limits>
#include <bit>
#include <cstdlib>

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
  std::int32_t pairs[8], upper[8];
  std::uint64_t magnitude_sum = 0;
  bool compact = false, split = false;
  std::uint16_t extended_base = 0;
  int base = 0;
};

struct NarrowWeights {
  // A record contains either one wide term or two packed signed terms,
  // in physical output order. Both layouts fit in the same host storage.
  std::int32_t coeff[16][16];
  std::uint32_t largest = 0;
  bool compact = false;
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
inline std::int32_t pair16(int x, int y) {
  return std::bit_cast<std::int32_t>((std::uint32_t(x) & 65535u) | (std::uint32_t(y) << 16));
}
inline void prepare_operand(NarrowOperand& out, const std::uint16_t* data) {
  out.extended_base = 0;
  out.base = narrow_base<16>(data);
  out.compact = out.split = false;
  if (!out.base) return;
  out.magnitude_sum = 0;
  unsigned largest = 0;
  for (unsigned i=0; i<16; ++i) {
    out.coeff[i] = narrow_integer(data[i],out.base);
    const auto v = unsigned(std::abs(out.coeff[i]));
    largest = std::max(largest,v);
    out.magnitude_sum += v;
  }
  out.compact = largest <= 32767;
  if (out.compact) {
    for (unsigned i=0; i<8; ++i) out.pairs[i] = pair16(out.coeff[i*2],out.coeff[i*2+1]);
  } else if (largest < (1u<<28)-4096) {
    // Exact balanced radix 8192. The signed upper limb fits in 16 bits.
    // The lower limb is in [-4096,4095] even for negative inputs.
    out.split = true;
    for (unsigned i=0; i<8; ++i) {
      const auto x = out.coeff[2*i], y = out.coeff[2*i+1];
      const auto hx = (x+4096)>>13, hy = (y+4096)>>13;
      out.pairs[i] = pair16(x-hx*8192,y-hy*8192);
      out.upper[i] = pair16(hx,hy);
    }
  }
}
inline void prepare_weights(NarrowWeights& out,const std::uint16_t* row_major, unsigned head,
                            [[maybe_unused]] bool avx2_pairs = false) {
  out.prepared = true;
  out.base = narrow_base<256>(row_major);
  out.compact = false;
  if (!out.base) return;
  out.largest = 0;
  for (unsigned n=0; n<16; ++n) {
    const auto* row = row_major + 16 * ((head+n)&15);
    for (unsigned j=0; j<16; ++j) {
      out.coeff[j][n] = narrow_integer(row[j],out.base);
      out.largest = std::max(out.largest,unsigned(std::abs(out.coeff[j][n])));
    }
  }
#ifdef FTLPU_X86_DOT
  avx2_pairs |= bool(__builtin_cpu_supports("avx512vnni"));
#endif
#ifdef FTLPU_HOST_AVX2
  if (out.largest <= 32767 && avx2_pairs) {
    for (unsigned j=0; j<8; ++j)
      for (unsigned n=0; n<16; ++n)
        out.coeff[j][n] = pair16(out.coeff[2*j][n],out.coeff[2*j+1][n]);
    out.compact = true;
  }
#endif
}
#ifdef FTLPU_X86_DOT
// The caller has already selected the 16-term packet core on AVX-512F/DQ.
// Invalid exponents still take the original alignment-aware path. With
// zero exponent the variable shift is out of range and produces zero.
__attribute__((target("avx512f")))
inline __m512i integer_terms(__m512i raw, __m512i exp, int base) {
  const auto mantissa = _mm512_or_si512(_mm512_and_si512(raw,_mm512_set1_epi32(127)),
                                        _mm512_set1_epi32(128));
  const auto mag = _mm512_sllv_epi32(mantissa,_mm512_sub_epi32(exp,_mm512_set1_epi32(base)));
  const auto neg = _mm512_test_epi32_mask(raw,_mm512_set1_epi32(0x8000));
  return _mm512_mask_sub_epi32(mag,neg,_mm512_setzero_si512(),mag);
}

// An activation wider than the usual 21-bit spread can still be exact
// against compact weights. Reuse the four blocks of eight 32-bit words
// only when base == 0. Each word contains two balanced 13-bit digits.
inline void prepare_extended(NarrowOperand& out, const std::uint16_t* data, int low) {
  for (unsigned i=0; i<8; ++i) {
    auto term = [low](std::uint16_t x) -> std::int64_t {
      const auto exp = (x >> 7) & 255;
      if (!exp) return 0;
      auto v = std::int64_t(128 + (x&127)) << (exp-low);
      return x & 0x8000 ? -v : v;
    };
    auto x = term(data[2*i]), y = term(data[2*i+1]);
    auto next = [&]() {
      auto hx = (x+4096)>>13, hy = (y+4096)>>13;
      const auto v = pair16(int(x-hx*8192),int(y-hy*8192));
      x = hx; y = hy;
      return v;
    };
    out.pairs[i] = next();
    out.upper[i] = next();
    out.coeff[i] = next();
    out.coeff[i+8] = pair16(int(x),int(y));
  }
  out.extended_base = std::uint16_t(low);
}

__attribute__((target("avx512f")))
inline void prepare_packet_operand(NarrowOperand& out, const std::uint16_t* data) {
  const auto raw = _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(data)));
  const auto exp = _mm512_and_si512(_mm512_srli_epi32(raw,7),_mm512_set1_epi32(255));
  const auto high = _mm512_reduce_max_epi32(exp);
  const auto live = _mm512_cmpneq_epi32_mask(exp,_mm512_setzero_si512());
  const int low = live ? _mm512_mask_reduce_min_epi32(live,exp) : 127;
  const int span = high-low;
  out.base = high == 255 || span > 21 ? 0 : low;
  out.compact = out.split = false;
  out.extended_base = 0;
  if (!out.base) {
    if (high != 255 && span <= 36 && __builtin_cpu_supports("avx512vnni"))
      prepare_extended(out,data,low);
    return;
  }
  const auto values = integer_terms(raw,exp,low);
  _mm512_storeu_si512(out.coeff,values);
  const auto mag = _mm512_abs_epi32(values);
  // The largest possible integer at span 20 is 255 << 20. At span 21
  // summing 16 terms needs a 33rd bit, and neither packed path applies.
  const auto sums = _mm512_add_epi64(
      _mm512_and_si512(mag,_mm512_set1_epi64(0xffffffffLL)),_mm512_srli_epi64(mag,32));
  out.magnitude_sum = _mm512_reduce_add_epi64(sums);
  if (span > 20) return;
  if (span <= 7) {
    out.compact = true;
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out.pairs),_mm512_cvtepi32_epi16(values));
  } else {
    out.split = true;
    const auto hi = _mm512_srai_epi32(_mm512_add_epi32(values,_mm512_set1_epi32(4096)),13);
    const auto lo = _mm512_sub_epi32(values,_mm512_slli_epi32(hi,13));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out.pairs),_mm512_cvtepi32_epi16(lo));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out.upper),_mm512_cvtepi32_epi16(hi));
  }
}

// Compact a whole bank once, after (and only after) its first use. The
// horizontal pair order is the order of the loaded 16-bit weights on x86.
__attribute__((target("avx512f")))
inline void prepare_packet_weights(NarrowWeights& out, const std::uint16_t* data, unsigned head) {
  auto high = _mm512_setzero_si512();
  auto low = _mm512_set1_epi32(255);
  for (unsigned n=0; n<16; ++n) {
    const auto x = _mm512_cvtepu16_epi32(
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data+16*n)));
    const auto e = _mm512_and_si512(_mm512_srli_epi32(x,7),_mm512_set1_epi32(255));
    high = _mm512_max_epi32(high,e);
    low = _mm512_mask_min_epi32(low,_mm512_cmpneq_epi32_mask(e,_mm512_setzero_si512()),low,e);
  }
  const int last = _mm512_reduce_max_epi32(high);
  const int base = last ? _mm512_reduce_min_epi32(low) : 127;
  if (last==255 || last-base>7 || !__builtin_cpu_supports("avx512vnni")) {
    prepare_weights(out,data,head);
    return;
  }
  alignas(64) std::int32_t packed[16*8];
  auto magnitudes = _mm512_setzero_si512();
  for (unsigned n=0; n<16; ++n) {
    const auto row = data+16*((n+head)&15);
    const auto raw = _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(row)));
    const auto e = _mm512_and_si512(_mm512_srli_epi32(raw,7),_mm512_set1_epi32(255));
    const auto values = integer_terms(raw,e,base);
    _mm256_store_si256(reinterpret_cast<__m256i*>(packed+n*8),_mm512_cvtepi32_epi16(values));
    magnitudes = _mm512_max_epi32(magnitudes,_mm512_abs_epi32(values));
  }
  const auto rows = _mm512_setr_epi32(0,8,16,24,32,40,48,56,64,72,80,88,96,104,112,120);
  for (unsigned j=0; j<8; ++j)
    _mm512_storeu_si512(out.coeff[j],_mm512_i32gather_epi32(rows,packed+j,4));
  out.largest = _mm512_reduce_max_epi32(magnitudes);
  out.base = base;
  out.prepared = out.compact = true;
}
#endif

inline bool narrow_available() {
#ifdef FTLPU_X86_DOT
  return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512dq");
#else
  return false;
#endif
}
// Sum of absolute products bounds *all* partial sums, including partials
// in the two independent accumulators. No saturation, wrap or truncation.
inline bool fits_signed_dot(const NarrowOperand& a, const NarrowWeights& b) {
  return a.compact && b.compact && a.magnitude_sum * b.largest <= 0x7fffffffu;
}

// For any subset the low sum is bounded by 16*4096*32767 < INT32_MAX.
// Rounding each coefficient to its high limb adds at most half a unit.
// A failed proof keeps the wide integer path, including exact cancellation.
inline bool fits_split_dot(const NarrowOperand& a, const NarrowWeights& b) {
  return a.split && b.compact && ((a.magnitude_sum >> 13) + 8) * b.largest <= 0x7fffffffu;
}

#ifdef FTLPU_X86_DOT
__attribute__((target("avx512f,avx512vnni")))
inline __m512i dot_pairs(const NarrowOperand& a, const NarrowWeights& b) {
  // Four independent chains expose all eight pairs without changing
  // a rounding point. fits_signed_dot bounds every partial sum by the
  // same absolute product sum, including both integer reductions.
  auto p0 = _mm512_setzero_si512(), p1 = p0, p2 = p0, p3 = p0;
  for (unsigned i=0; i<8; i+=4) {
    p0 = _mm512_dpwssd_epi32(p0,_mm512_set1_epi32(a.pairs[i]),_mm512_loadu_si512(b.coeff[i]));
    p1 = _mm512_dpwssd_epi32(p1,_mm512_set1_epi32(a.pairs[i+1]),_mm512_loadu_si512(b.coeff[i+1]));
    p2 = _mm512_dpwssd_epi32(p2,_mm512_set1_epi32(a.pairs[i+2]),_mm512_loadu_si512(b.coeff[i+2]));
    p3 = _mm512_dpwssd_epi32(p3,_mm512_set1_epi32(a.pairs[i+3]),_mm512_loadu_si512(b.coeff[i+3]));
  }
  return _mm512_add_epi32(_mm512_add_epi32(p0,p1),_mm512_add_epi32(p2,p3));
}

__attribute__((target("avx512f,avx512dq,avx512vnni")))
inline __m512i dot_split(const NarrowOperand& a, const NarrowWeights& b) {
  auto l0 = _mm512_setzero_si512(), l1 = l0, h0 = l0, h1 = l0;
  for (unsigned i=0; i<8; i+=2) {
    auto x = _mm512_loadu_si512(b.coeff[i]);
    auto y = _mm512_loadu_si512(b.coeff[i+1]);
    l0 = _mm512_dpwssd_epi32(l0,_mm512_set1_epi32(a.pairs[i]),x);
    h0 = _mm512_dpwssd_epi32(h0,_mm512_set1_epi32(a.upper[i]),x);
    l1 = _mm512_dpwssd_epi32(l1,_mm512_set1_epi32(a.pairs[i+1]),y);
    h1 = _mm512_dpwssd_epi32(h1,_mm512_set1_epi32(a.upper[i+1]),y);
  }
  // Sign extend both halves before reconstructing. Round only the sum.
  const auto low = _mm512_add_epi32(l0,l1), high = _mm512_add_epi32(h0,h1);
  const auto x = _mm512_add_epi64(_mm512_cvtepi32_epi64(_mm512_castsi512_si256(low)),
      _mm512_slli_epi64(_mm512_cvtepi32_epi64(_mm512_castsi512_si256(high)),13));
  const auto y = _mm512_add_epi64(_mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(low,1)),
      _mm512_slli_epi64(_mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(high,1)),13));
  constexpr int rn = _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC;
  return _mm512_castps_si512(_mm512_insertf32x8(
      _mm512_castps256_ps512(_mm512_cvt_roundepi64_ps(x,rn)),
      _mm512_cvt_roundepi64_ps(y,rn),1));
}

// For 16 terms and weight spread <= 7, activation spread <= 36
// gives a product exponent distance <= 36+7+1. Even a product with
// leading bit 15 has all its low bits inside the RTL window at bit 58:
// maximum - (ex + ey) <= 44. No alignment is lost. The full magnitude
// is at most 16*255*255*2^43 < 2^63. Each balanced-limb accumulation
// is bounded by 16*4096*32640 < 2^31, including all partial sums.
__attribute__((target("avx512f,avx512dq,avx512vnni")))
inline __m512i dot_extended(const NarrowOperand& a, const NarrowWeights& b) {
  auto p0 = _mm512_setzero_si512(), p1 = p0, p2 = p0, p3 = p0;
  for (unsigned i=0; i<8; ++i) {
    const auto coeff = _mm512_loadu_si512(b.coeff[i]);
    p0 = _mm512_dpwssd_epi32(p0,_mm512_set1_epi32(a.pairs[i]),coeff);
    p1 = _mm512_dpwssd_epi32(p1,_mm512_set1_epi32(a.upper[i]),coeff);
    p2 = _mm512_dpwssd_epi32(p2,_mm512_set1_epi32(a.coeff[i]),coeff);
    p3 = _mm512_dpwssd_epi32(p3,_mm512_set1_epi32(a.coeff[i+8]),coeff);
  }
  auto x = _mm512_cvtepi32_epi64(_mm512_castsi512_si256(p0));
  auto y = _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(p0,1));
  for (unsigned i=1; i<4; ++i) {
    const auto p = i==1 ? p1 : i==2 ? p2 : p3;
    x = _mm512_add_epi64(x, _mm512_slli_epi64(_mm512_cvtepi32_epi64(_mm512_castsi512_si256(p)),13*i));
    y = _mm512_add_epi64(y, _mm512_slli_epi64(_mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(p,1)),13*i));
  }
  constexpr int rn = _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC;
  return _mm512_castps_si512(_mm512_insertf32x8(
      _mm512_castps256_ps512(_mm512_cvt_roundepi64_ps(x,rn)),
      _mm512_cvt_roundepi64_ps(y,rn),1));
}

template<bool Compact>
__attribute__((target("avx512f,avx512dq")))
inline __m512i dot_wide(const NarrowOperand& a, const NarrowWeights& b) {
  auto even = _mm512_setzero_si512(), odd = even;
  for (unsigned i=0; i<16; ++i) {
    const auto x = _mm512_set1_epi32(a.coeff[i]);
    auto y = _mm512_loadu_si512(b.coeff[Compact ? i/2 : i]);
    if constexpr (Compact) {
      if (!(i&1)) y = _mm512_slli_epi32(y,16);
      y = _mm512_srai_epi32(y,16);
    }
    even = _mm512_add_epi64(even,_mm512_mul_epi32(x,y));
    odd = _mm512_add_epi64(odd,_mm512_mul_epi32(x,_mm512_srli_epi64(y,32)));
  }
  constexpr int rn = _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC;
  const auto low = _mm512_cvt_roundepi64_ps(even,rn);
  const auto high = _mm512_cvt_roundepi64_ps(odd,rn);
  return _mm512_permutexvar_epi32(
      _mm512_setr_epi32(0,8,1,9,2,10,3,11,4,12,5,13,6,14,7,15),
      _mm512_castps_si512(_mm512_insertf32x8(_mm512_castps256_ps512(low),high,1)));
}

__attribute__((target("avx512f")))
inline void store_normal_dot(__m512i interleaved, int scale, std::uint32_t* dst) {
  const auto valid = _mm512_cmpneq_epi32_mask(interleaved,_mm512_setzero_si512());
  _mm512_storeu_si512(dst,_mm512_maskz_add_epi32(valid,interleaved,
      _mm512_set1_epi32(int(std::uint32_t(scale)<<23))));
}

// Only VNNI-capable hosts prepare compact weights. Keep all packed
// multiply/round/store operations in the same ISA domain as the row loop.
__attribute__((target("avx512f,avx512dq,avx512vnni")))
inline void dot_compact(const NarrowOperand& a, const NarrowWeights& b,
                        int scale, std::uint32_t* dst) {
  constexpr int rn = _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC;
  const auto result = fits_signed_dot(a,b)
      ? _mm512_castps_si512(_mm512_cvt_roundepi32_ps(dot_pairs(a,b),rn))
      : fits_split_dot(a,b) ? dot_split(a,b) : dot_wide<true>(a,b);
  store_normal_dot(result,scale,dst);
}

__attribute__((target("avx512f,avx512dq")))
inline bool narrow_dot(const NarrowOperand& a, const NarrowWeights& b, std::uint32_t* dst) {
  const int scale = a.base + b.base - 254 - 14;
  // In this interval all nonzero sums, even after complete cancellation
  // except for a single bit, round to normal finite binary32 values.
  if (!a.base) {
    const int wider = a.extended_base + b.base - 254 - 14;
    if (!a.extended_base || !b.compact || wider < -126 || wider > 64) return false;
    store_normal_dot(dot_extended(a,b),wider,dst);
    return true;
  }
  if (!b.base || scale < -126 || scale > 65) return false;
  // Same single RNE rounding as pack(). Apply the exact power of two
  // after rounding, preserving +0. SAE ignores the host rounding mode.
  if (b.compact) dot_compact(a,b,scale,dst);
  else store_normal_dot(dot_wide<false>(a,b),scale,dst);
  return true;
}

__attribute__((target("avx512f,avx512dq")))
inline void add_packet(const std::uint32_t* a,const std::uint32_t* b,std::uint32_t* out,
                       bool host_gradual = gradual_underflow()) {
  // The partial-adder uses IEEE RNE, gradual underflow and a canonical
  // quiet NaN. Do not inherit FTZ/DAZ from a host embedding the simulator.
  if (!host_gradual) {
    for (unsigned i=0; i<16; ++i) out[i] = add(a[i],b ? b[i] : 0);
    return;
  }
  const auto x = _mm512_loadu_si512(a);
  const auto y = b ? _mm512_loadu_si512(b) : _mm512_setzero_si512();
  const auto s = _mm512_castps_si512(_mm512_add_round_ps(
      _mm512_castsi512_ps(x),_mm512_castsi512_ps(y),
      _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
  // DQ is part of the packet dispatch guard. Classify qNaN and sNaN
  // without issuing a floating-point comparison on exceptional inputs.
  const auto invalid = _mm512_fpclass_ps_mask(_mm512_castsi512_ps(s), 0x81);
  _mm512_storeu_si512(out,_mm512_mask_mov_epi32(s,invalid,_mm512_set1_epi32(qnan)));
}
#endif
} // namespace ftlpu::rtl::fp
