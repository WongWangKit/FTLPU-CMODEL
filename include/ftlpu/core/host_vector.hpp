#pragma once
#if !defined(FTLPU_SCALAR_DOT) && defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define FTLPU_X86_DOT 1
#endif

#ifdef FTLPU_X86_DOT
namespace ftlpu::rtl::fp {
// Test at the point of use. The embedding process can change MXCSR
// between calls to the simulator, independently on each thread.
inline bool gradual_underflow() {
  return !(_mm_getcsr() & ((1u << 15) | (1u << 6)));
}
} // namespace ftlpu::rtl::fp
#endif
