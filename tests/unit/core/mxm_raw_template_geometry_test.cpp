#include "ftlpu/mxm/legacy_iw_template.hpp"
#include <iostream>

using namespace ftlpu;

template <unsigned Columns, unsigned Lanes>
void verify() {
  using Wire = legacy::IwColumnDirect16<Columns, Lanes>;
  for (unsigned lane = 0; lane < Lanes; ++lane) {
    Wire in{true, Columns - 1, lane, Lanes > 8 ? 16u : 0u};
    auto out = Wire::unpack(in.pack());
    if (!out.buffer || out.column != in.column || out.lane != lane || out.sr != in.sr)
      throw std::runtime_error("IWColumn lost a lane, column or SR");
  }
  try {
    Wire::unpack(1ull << Wire::template_bits);
    throw std::runtime_error("reserved bits accepted");
  } catch (const std::invalid_argument &) {}
}

int main() {
  static_assert(legacy::IwColumnDirect16<4, 8>{false, 0, 7, 0}.pack() == 0x3e0);
  static_assert(legacy::IwColumnDirect16<20, 16>{false, 0, 15, 16}.pack() == 0x43f00);
  verify<4, 8>();
  verify<20, 16>();
  verify<hw::kMxmSupercellsPerPlane, hw::kLanesPerTile>();
  std::cout << "PASS offline IWColumn Direct16 wire geometry\n";
}
