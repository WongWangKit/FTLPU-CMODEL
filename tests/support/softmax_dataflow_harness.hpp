#pragma once
#include "native_kernel_validation.hpp"
namespace ftlpu::test::softmax_dataflow {
constexpr std::size_t kRows = 8;
struct Scenario {
  std::string name;
  std::size_t elements{};
  float attention_scale{1};
  std::array<std::size_t, kRows> valid_elements{};
};
inline int run(const Scenario &scenario) {
  try {
    auto chip = std::make_unique<TspSliceSystem>();
    kernels::Native engine(*chip);
    std::vector<float> x(kRows * scenario.elements);
    std::array<unsigned, kRows> valid{};
    for (unsigned r = 0; r < kRows; ++r) {
      valid[r] = scenario.valid_elements[r];
      for (unsigned c = 0; c < scenario.elements; ++c)
        x[r * scenario.elements + c] = (int((r * 7 + c) % 17) - 8) / 4.f;
    }
    const auto output = engine.softmax(x, kRows, scenario.elements, valid,
                                       scenario.attention_scale);
    for (unsigned r = 0; r < kRows; ++r) {
      double sum = 0;
      for (unsigned c = 0; c < valid[r]; ++c)
        sum +=
            std::exp(x[r * scenario.elements + c] * scenario.attention_scale);
      for (unsigned c = 0; c < scenario.elements; ++c)
        native_kernel::close(output[r * scenario.elements + c],
                             c < valid[r]
                                 ? std::exp(x[r * scenario.elements + c] *
                                            scenario.attention_scale) /
                                       sum
                                 : 0,
                             2.e-5f, "masked softmax");
    }
    std::cout << scenario.name
              << " native softmax passed; cycles=" << engine.cycles() << '\n';
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
} // namespace ftlpu::test::softmax_dataflow
