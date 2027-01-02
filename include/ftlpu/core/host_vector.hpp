#pragma once

// GCC and Clang can specialize both vector widths per function. MSVC x64
// uses explicit AVX2 intrinsics behind a non-inlined row dispatcher. Do not
// enable /arch:AVX2 globally. The scalar binary must work on older machines.
#if !defined(FTLPU_SCALAR_DOT) && defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define FTLPU_X86_DOT 1
#define FTLPU_HOST_AVX2 1
#define FTLPU_AVX2_KERNEL __attribute__((target("avx2")))
#define FTLPU_HOST_NOINLINE __attribute__((noinline))
#define FTLPU_HOST_INLINE __attribute__((always_inline))
#elif !defined(FTLPU_SCALAR_DOT) && defined(_M_X64) && defined(_MSC_VER) && !defined(_M_ARM64EC)
#include <intrin.h>
#include <immintrin.h>
#define FTLPU_HOST_AVX2 1
#define FTLPU_AVX2_KERNEL __declspec(noinline)
#define FTLPU_HOST_NOINLINE __declspec(noinline)
#define FTLPU_HOST_INLINE __forceinline
#endif

#ifdef FTLPU_HOST_AVX2
namespace ftlpu::rtl::fp {
inline bool has_avx2() {
#ifdef FTLPU_X86_DOT
  return __builtin_cpu_supports("avx2");
#else
  static const bool enabled = [] {
    int words[4]{};
    __cpuid(words, 0);
    if (words[0] < 7) return false;
    __cpuidex(words, 1, 0);
    constexpr int osxsave_avx = (1 << 27) | (1 << 28);
    if ((words[2] & osxsave_avx) != osxsave_avx) return false;
    if ((_xgetbv(0) & 6) != 6) return false; // OS must save XMM and YMM.
    __cpuidex(words, 7, 0);
    return (words[1] & (1 << 5)) != 0;
  }();
  return enabled;
#endif
}

template<bool Write = false>
inline void prefetch_packet(const void* address) {
#ifdef FTLPU_X86_DOT
  __builtin_prefetch(address, Write, 3);
#else
  _mm_prefetch(static_cast<const char*>(address), _MM_HINT_T0);
#endif
}

// Test at the point of use. The embedding process can change MXCSR
// between calls to the simulator, independently on each thread.
inline bool gradual_underflow() {
  return !(_mm_getcsr() & ((1u << 15) | (1u << 6)));
}
} // namespace ftlpu::rtl::fp
#endif
