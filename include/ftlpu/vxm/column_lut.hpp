#pragma once
#include "ftlpu/vxm/native_datapath.hpp"

namespace ftlpu {
// Ports 0..3 are the original EXP, RCP, RSQRT and LOG banks. A copy is
// a real single-read bank with the same configuration as its original.
static_assert(hw::config::kVxmLutFunctions == 4);
inline constexpr bool kVxmAllColumnSpecial =
#ifdef FTLPU_EXPERIMENTAL_VXM_ALL_SPECIAL
    true;
#else
    false;
#endif
inline constexpr unsigned kVxmColumnExtraBanks =
#if defined(FTLPU_EXPERIMENTAL_VXM_ALL_SPECIAL)
    15 * hw::config::kVxmLutFunctions;
#elif defined(FTLPU_EXPERIMENTAL_VXM_DUAL_LUT)
    2;
#else
    0;
#endif
inline constexpr unsigned kVxmColumnLutPorts =
    hw::config::kVxmLutFunctions + kVxmColumnExtraBanks;
inline constexpr unsigned vxm_column_lut_port(unsigned column, unsigned function) {
  if constexpr (kVxmAllColumnSpecial)
    return column * hw::config::kVxmLutFunctions + function;
  return column >= 8 && function < kVxmColumnExtraBanks
             ? hw::config::kVxmLutFunctions + function
             : function;
}
} // namespace ftlpu
