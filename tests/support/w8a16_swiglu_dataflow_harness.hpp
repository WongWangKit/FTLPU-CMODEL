#pragma once
#include "native_kernel_validation.hpp"
namespace ftlpu::test::w8a16_swiglu {
inline int run(bool include_down) {
  return native_kernel::run(include_down ? "ffn" : "swiglu");
}
} // namespace ftlpu::test::w8a16_swiglu
