#pragma once
#include "ftlpu/core/narrow_dot.hpp"

#ifdef FTLPU_X86_DOT
namespace ftlpu::rtl::fp {

// AVX2 has no instruction-local SAE/rounding. Isolate the arithmetic of one
// row on its calling thread, including sticky flags and exception masks.
// All code between these boundaries is simulator code (no client callbacks).
class PacketRoundScope {
  unsigned saved_ = _mm_getcsr();
public:
  PacketRoundScope() {
    // RNE, exceptions masked and gradual underflow. Existing sticky flags
    // have no effect on an operation's value.
    if ((saved_ & 0xffc0u) != 0x1f80u) _mm_setcsr(0x1f80u);
  }
  PacketRoundScope(const PacketRoundScope&) = delete;
  PacketRoundScope& operator=(const PacketRoundScope&) = delete;
  ~PacketRoundScope() { _mm_setcsr(saved_); }
};

// Round the signed integer directly to binary32. In particular do not round
// it via binary64: a lost low bit can decide a tie. Each vector contains
// the even or odd results for one group of eight physical output lanes.
__attribute__((target("avx2")))
inline __m256i convert_interleaved(__m256i even, __m256i odd) {
  alignas(32) std::int64_t x[4], y[4];
  _mm256_store_si256(reinterpret_cast<__m256i*>(x), even);
  _mm256_store_si256(reinterpret_cast<__m256i*>(y), odd);
  const auto round = [](std::int64_t word) {
    return _mm_cvtss_f32(_mm_cvtsi64_ss(_mm_setzero_ps(), word));
  };
  return _mm256_castps_si256(_mm256_setr_ps(
      round(x[0]),round(y[0]),round(x[1]),round(y[1]),
      round(x[2]),round(y[2]),round(x[3]),round(y[3])));
}

// NarrowWeights uses physical output order. A pair of signed int16
// terms fits vpmaddwd without the -32768 * -32768 overflow case. The
// signed-dot and split-dot proofs in narrow_dot.hpp cover every partial
// sum. Otherwise multiply each term separately in signed 64-bit lanes.
__attribute__((target("avx2")))
inline bool narrow_dot_avx2(const NarrowOperand& a, const NarrowWeights& b,
                            std::uint32_t* dst) {
  const int scale = a.base + b.base - 254 - 14;
  if (!a.base || !b.base || scale < -126 || scale > 65) return false;
  const bool packed = b.compact && fits_signed_dot(a,b);
  const bool split = fits_split_dot(a,b);
  const auto zero = _mm256_setzero_si256();
  for (unsigned base = 0; base < 16; base += 8) {
    __m256i bits;
    if (packed || split) {
      auto lo = zero, hi = zero;
      for (unsigned i = 0; i < 8; ++i) {
        const auto w = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(b.coeff[i]+base));
        lo = _mm256_add_epi32(lo, _mm256_madd_epi16(_mm256_set1_epi32(a.pairs[i]),w));
        if (split)
          hi = _mm256_add_epi32(hi, _mm256_madd_epi16(_mm256_set1_epi32(a.upper[i]),w));
      }
      if (packed) {
        bits = _mm256_castps_si256(_mm256_cvtepi32_ps(lo));
      } else {
        // Interleave signed low and high *32-bit* results, then reconstruct
        // the two balanced limbs in int64 before the sole rounding.
        const auto even = _mm256_add_epi64(
            _mm256_mul_epi32(lo,_mm256_set1_epi32(1)),
            _mm256_mul_epi32(hi,_mm256_set1_epi32(8192)));
        const auto odd = _mm256_add_epi64(
            _mm256_mul_epi32(_mm256_srli_epi64(lo,32),_mm256_set1_epi32(1)),
            _mm256_mul_epi32(_mm256_srli_epi64(hi,32),_mm256_set1_epi32(8192)));
        bits = convert_interleaved(even,odd);
      }
    } else {
      auto even = zero, odd = zero;
      for (unsigned i = 0; i < 16; ++i) {
        auto w = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(b.coeff[b.compact ? i/2 : i]+base));
        if (b.compact) {
          if (!(i & 1)) w = _mm256_slli_epi32(w,16);
          w = _mm256_srai_epi32(w,16);
        }
        const auto x = _mm256_set1_epi32(a.coeff[i]);
        even = _mm256_add_epi64(even,_mm256_mul_epi32(x,w));
        odd = _mm256_add_epi64(odd,_mm256_mul_epi32(x,_mm256_srli_epi64(w,32)));
      }
      bits = convert_interleaved(even,odd);
    }
    // The scale bound is the same as for the 512-bit path. Every nonzero
    // rounded result is finite and normal, including after cancellation.
    const auto delta = _mm256_set1_epi32(int(std::uint32_t(scale)<<23));
    const auto result = _mm256_andnot_si256(_mm256_cmpeq_epi32(bits,zero),
                                             _mm256_add_epi32(bits,delta));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst+base), result);
  }
  return true;
}

__attribute__((target("avx2")))
inline void add_packet_avx2(const std::uint32_t* a,const std::uint32_t* b,
                            std::uint32_t* out) {
  for (unsigned i = 0; i < 16; i += 8) {
    const auto x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a+i));
    const auto y = b ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b+i))
                     : _mm256_setzero_si256();
    const auto sum = _mm256_castps_si256(
        _mm256_add_ps(_mm256_castsi256_ps(x),_mm256_castsi256_ps(y)));
    const auto nan = _mm256_cmpgt_epi32(
        _mm256_and_si256(sum,_mm256_set1_epi32(0x7fffffff)),_mm256_set1_epi32(0x7f800000));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out+i),
                        _mm256_blendv_epi8(sum,_mm256_set1_epi32(qnan),nan));
  }
}
} // namespace ftlpu::rtl::fp
#endif
