#include "native_kernel_validation.hpp"
// Exercise accumulator persistence across the 256-command scratch batches,
// and token tiling across a physical vector. This is separate from small
// operator fixtures so their reference dimensions stay explicit.
int boundary() try {
  using namespace ftlpu;
  auto chip = std::make_unique<TspSliceSystem>();
  kernels::Native engine(*chip);
  constexpr unsigned rows = 2, columns = 577;
  std::vector<float> x(rows * columns), gamma(columns, 1.f);
  for (unsigned i = 0; i < x.size(); ++i)
    x[i] = (int(i % 19) - 9) / 8.f;
  const auto norm = engine.rmsnorm(x, rows, columns, gamma);
  for (unsigned r = 0; r < rows; ++r) {
    double sum = 0;
    for (unsigned c = 0; c < columns; ++c)
      sum += double(x[r * columns + c]) * x[r * columns + c];
    for (unsigned c = 0; c < columns; ++c)
      test::native_kernel::close(norm[r * columns + c],
                                 x[r * columns + c] /
                                     std::sqrt(sum / columns + 1.e-5),
                                 2.e-5f, "long RMSNorm");
  }
  const std::array<unsigned, rows> valid{577, 513};
  const auto prob = engine.softmax(x, rows, columns, valid, 0.125f);
  for (unsigned r = 0; r < rows; ++r) {
    double sum = 0;
    for (unsigned c = 0; c < valid[r]; ++c)
      sum += std::exp(x[r * columns + c] * 0.125);
    for (unsigned c = 0; c < columns; ++c)
      test::native_kernel::close(
          prob[r * columns + c],
          c < valid[r] ? std::exp(x[r * columns + c] * 0.125) / sum : 0, 2.e-5f,
          "long softmax");
  }
  constexpr unsigned tokens = kernels::Native::width + 3, k = 3, n = 5;
  std::vector<float> a(tokens * k);
  std::vector<std::int8_t> w(k * n);
  for (unsigned i = 0; i < a.size(); ++i)
    a[i] = (int(i % 11) - 5) / 8.f;
  for (unsigned i = 0; i < w.size(); ++i)
    w[i] = int(i % 5) - 2;
  const auto result = engine.projection(a, tokens, k, w, n, 0.125f);
  for (unsigned r = 0; r < tokens; ++r)
    for (unsigned c = 0; c < n; ++c) {
      float ref = 0;
      for (unsigned j = 0; j < k; ++j)
        ref += a[r * k + j] * w[j * n + c] * 0.125f;
      test::native_kernel::close(result[r * n + c], ref, 1.e-6f,
                                 "multi-tile tokens");
    }
  std::cout << "native boundaries passed; physical_cycles=" << engine.cycles()
            << '\n';
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
int main(int argc, char **argv) {
  if (argc > 1 && std::string(argv[1]) == "boundary")
    return boundary();
  return ftlpu::test::native_kernel::run(argc > 1 ? argv[1] : "all");
}
