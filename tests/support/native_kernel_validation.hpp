#pragma once
#include "ftlpu/kernels/native.hpp"
#include <iostream>
#include <string>
namespace ftlpu::test::native_kernel {
inline void close(float a, float b, float tolerance, const char *what) {
  if (!std::isfinite(a) || std::abs(a - b) > tolerance * (1 + std::abs(b)))
    throw std::runtime_error(std::string(what) +
                             " actual=" + std::to_string(a) +
                             " expected=" + std::to_string(b));
}
inline int run(const std::string &which) {
  try {
    const std::array<std::string, 11> modes{
        "all",      "projection", "swiglu",    "rmsnorm",
        "softmax",  "ffn",        "attention", "decode_attention",
        "ffn_full", "layer",      "guards"};
    if (std::find(modes.begin(), modes.end(), which) == modes.end())
      throw std::invalid_argument("unknown native kernel test mode");
    auto chip = std::make_unique<TspSliceSystem>();
    kernels::Native engine(*chip);
    auto reference_projection =
        [](const std::vector<float> &x, unsigned m, unsigned k,
           const std::vector<std::int8_t> &w, unsigned n, float scale) {
          std::vector<float> y(m * n);
          for (unsigned r = 0; r < m; ++r)
            for (unsigned c = 0; c < n; ++c)
              for (unsigned j = 0; j < k; ++j)
                y[r * n + c] += kernels::Native::bf16(x[r * k + j]) *
                                kernels::Native::bf16(w[j * n + c] * scale);
          return y;
        };
    if (which == "ffn" || which == "ffn_full" || which == "all") {
      const unsigned m = which == "ffn_full" ? 1 : 3,
                     h = which == "ffn_full" ? 576 : 35,
                     i = which == "ffn_full" ? 1536 : 37;
      std::vector<float> x(m * h);
      std::vector<std::int8_t> g(h * i), u(h * i), d(i * h);
      for (unsigned n = 0; n < x.size(); ++n)
        x[n] = (int(n % 17) - 8) / 16.f;
      for (unsigned n = 0; n < g.size(); ++n) {
        g[n] = int(n % 7) - 3;
        u[n] = int(n % 5) - 2;
      }
      for (unsigned n = 0; n < d.size(); ++n)
        d[n] = int(n % 9) - 4;
      const auto actual = engine.ffn(x, m, h, i, g, u, d);
      auto expected = reference_projection(x, m, h, g, i, 0.03125f);
      const auto up = reference_projection(x, m, h, u, i, 0.03125f);
      for (unsigned n = 0; n < expected.size(); ++n)
        expected[n] = expected[n] * up[n] / (1 + std::exp(-expected[n]));
      expected = reference_projection(expected, m, i, d, h, 0.03125f);
      for (unsigned n = 0; n < actual.size(); ++n)
        close(actual[n], expected[n], 0.0005f, "native FFN");
    }
    if (which == "attention" || which == "decode_attention" || which == "all") {
      const unsigned m = which == "decode_attention" ? 1 : 3, h = 8,
                     s = which == "decode_attention" ? 129 : 13;
      std::vector<float> q(m * h);
      std::vector<std::int8_t> k(h * s), v(s * h);
      std::vector<unsigned> valid(m, s);
      for (unsigned n = 0; n < q.size(); ++n)
        q[n] = (int(n % 7) - 3) / 8.f;
      for (unsigned n = 0; n < k.size(); ++n)
        k[n] = int(n % 7) - 3;
      for (unsigned n = 0; n < v.size(); ++n)
        v[n] = int(n % 5) - 2;
      if (m > 1)
        valid[1] = s - 4;
      const auto actual = engine.attention(q, m, h, k, s, v, valid);
      auto probabilities = reference_projection(q, m, h, k, s, 0.125f);
      for (unsigned r = 0; r < m; ++r) {
        double sum = 0;
        for (unsigned c = 0; c < valid[r]; ++c)
          sum += std::exp(probabilities[r * s + c] / std::sqrt(float(h)));
        for (unsigned c = 0; c < s; ++c)
          probabilities[r * s + c] =
              c < valid[r]
                  ? std::exp(probabilities[r * s + c] / std::sqrt(float(h))) /
                        sum
                  : 0;
      }
      const auto expected =
          reference_projection(probabilities, m, s, v, h, 0.125f);
      for (unsigned n = 0; n < actual.size(); ++n)
        close(actual[n], expected[n], 0.0005f, "native attention");
    }
    if (which == "layer" || which == "all") {
      // One continuous layer with explicit quantized KV cache, including both
      // residual connections; every stage consumes the preceding device output.
      constexpr unsigned m = 2, h = 16, i = 35, seq = 13;
      constexpr float scale = 0.03125f;
      std::vector<float> x(m * h), gamma(h);
      std::vector<std::int8_t> qweight(h * h), oweight(h * h), key(h * seq),
          value(seq * h), gate(h * i), up(h * i), down(i * h);
      auto fill = [](auto &v, int period) {
        for (unsigned n = 0; n < v.size(); ++n)
          v[n] = int(n % period) - period / 2;
      };
      fill(qweight, 7);
      fill(oweight, 5);
      fill(key, 7);
      fill(value, 5);
      fill(gate, 7);
      fill(up, 5);
      fill(down, 9);
      for (unsigned n = 0; n < x.size(); ++n)
        x[n] = (int(n % 13) - 6) / 8.f;
      for (unsigned n = 0; n < h; ++n)
        gamma[n] = 0.75f + (n % 3) * 0.125f;
      const std::array<unsigned, m> valid{seq - 1, seq};
      const auto norm = engine.rmsnorm(x, m, h, gamma);
      const auto query = engine.projection(norm, m, h, qweight, h, scale);
      const auto attn = engine.attention(query, m, h, key, seq, value, valid);
      const auto projected = engine.projection(attn, m, h, oweight, h, scale);
      const auto residual = engine.residual(x, projected);
      const auto norm2 = engine.rmsnorm(residual, m, h, gamma);
      const auto ff = engine.ffn(norm2, m, h, i, gate, up, down, scale);
      const auto actual = engine.residual(residual, ff);
      auto ref_norm = [&](std::vector<float> a) {
        for (unsigned r = 0; r < m; ++r) {
          double sum = 0;
          for (unsigned c = 0; c < h; ++c)
            sum += double(a[r * h + c]) * a[r * h + c];
          for (unsigned c = 0; c < h; ++c)
            a[r * h + c] = a[r * h + c] * gamma[c] / std::sqrt(sum / h + 1.e-5);
        }
        return a;
      };
      auto reference =
          reference_projection(ref_norm(x), m, h, qweight, h, scale);
      reference = reference_projection(reference, m, h, key, seq, 0.125f);
      for (unsigned r = 0; r < m; ++r) {
        double sum = 0;
        for (unsigned c = 0; c < valid[r]; ++c)
          sum += std::exp(reference[r * seq + c] / std::sqrt(float(h)));
        for (unsigned c = 0; c < seq; ++c)
          reference[r * seq + c] =
              c < valid[r]
                  ? std::exp(reference[r * seq + c] / std::sqrt(float(h))) / sum
                  : 0;
      }
      reference = reference_projection(reference, m, seq, value, h, 0.125f);
      reference = reference_projection(reference, m, h, oweight, h, scale);
      for (unsigned n = 0; n < x.size(); ++n)
        reference[n] += x[n];
      const auto rn = ref_norm(reference);
      auto rg = reference_projection(rn, m, h, gate, i, scale);
      const auto ru = reference_projection(rn, m, h, up, i, scale);
      for (unsigned n = 0; n < rg.size(); ++n)
        rg[n] = rg[n] * ru[n] / (1 + std::exp(-rg[n]));
      const auto rd = reference_projection(rg, m, i, down, h, scale);
      for (unsigned n = 0; n < actual.size(); ++n)
        close(actual[n], reference[n] + rd[n], 0.0005f,
              "continuous native decoder layer");
    }
    if (which == "guards") {
      auto rejected = [](auto fn) {
        try {
          fn();
        } catch (const std::logic_error &) {
          return;
        }
        throw std::runtime_error("invalid native schedule accepted");
      };
      kernels::Native::Frame bad;
      bad.command = kernels::Native::chain();
      bad.command.resident.config.active[2] =
          bad.command.resident.config.active[3] = true;
      const auto before = engine.cycles();
      rejected([&] { engine.execute(std::span(&bad, 1)); });
      if (engine.cycles() != before || !chip->can_load_program())
        throw std::runtime_error("invalid frame modified device");
      auto compact = SystemHardwareConfiguration{};
      compact.sram_depth_rows = 1;
      auto tiny = std::make_unique<TspSliceSystem>(compact);
      kernels::Native small(*tiny);
      bad.command = kernels::Native::chain();
      rejected([&] { small.execute(std::span(&bad, 1)); });
      chip->icu().enqueue_mem_nop(0, 10);
      rejected([&] { kernels::Native competing(*chip); });
    }
    if (which == "projection" || which == "all") {
      constexpr unsigned m = 3, k = 35, n = 37;
      std::vector<float> x(m * k);
      std::vector<std::int8_t> w(k * n);
      for (unsigned i = 0; i < x.size(); ++i)
        x[i] = (int(i % 17) - 8) / 16.f;
      for (unsigned i = 0; i < w.size(); ++i)
        w[i] = int(i % 7) - 3;
      const auto y = engine.projection(x, m, k, w, n, 0.125f);
      for (unsigned r = 0; r < m; ++r)
        for (unsigned c = 0; c < n; ++c) {
          float ref = 0;
          for (unsigned j = 0; j < k; ++j)
            ref += x[r * k + j] * w[j * n + c] * 0.125f;
          close(y[r * n + c], ref, 1.e-6f, "projection");
        }
    }
    if (which == "swiglu" || which == "all") {
      // Alternate output formats without inserting a conversion frame.
      std::array<kernels::Native::Frame, 3> frames{};
      for (unsigned i = 0; i < frames.size(); ++i) {
        auto &f = frames[i];
        f.command = kernels::Native::chain();
        f.command.resident.config.global.bf16_output = i != 1;
        f.lhs.fill(std::bit_cast<float>(0x3f808001u + (i << 16)));
      }
      const auto rounded = engine.execute(frames);
      for (unsigned i = 0; i < frames.size(); ++i)
        for (auto value : rounded[i])
          if (kernels::Native::bits(value) != (i == 1 ? 0x3f818001u : 0x3f810000u + (i << 16)))
            throw std::runtime_error("native BF16 output frame");
      std::vector<float> gate(71), up(71);
      for (unsigned i = 0; i < 71; ++i) {
        gate[i] = (int(i % 25) - 12) / 4.f;
        up[i] = (i % 11 + 1) / 16.f;
      }
      const auto y = engine.swiglu(gate, up);
      for (unsigned i = 0; i < 71; ++i)
        close(y[i], gate[i] * up[i] / (1 + std::exp(-gate[i])), 2.e-5f,
              "SwiGLU");
      const auto z = engine.residual(y, up);
      for (unsigned i = 0; i < 71; ++i)
        close(z[i], y[i] + up[i], 1.e-6f, "residual");
    }
    if (which == "rmsnorm" || which == "all") {
      constexpr unsigned rows = 5, columns = 35;
      std::vector<float> x(rows * columns), gamma(columns);
      for (unsigned i = 0; i < x.size(); ++i)
        x[i] = (int(i % 19) - 9) / 8.f;
      for (unsigned i = 0; i < columns; ++i)
        gamma[i] = 0.75f + (i % 5) / 8.f;
      const auto y = engine.rmsnorm(x, rows, columns, gamma);
      for (unsigned r = 0; r < rows; ++r) {
        double sum = 0;
        for (unsigned c = 0; c < columns; ++c)
          sum += double(x[r * columns + c]) * x[r * columns + c];
        for (unsigned c = 0; c < columns; ++c)
          close(y[r * columns + c],
                x[r * columns + c] * gamma[c] /
                    std::sqrt(sum / columns + 1.e-5),
                2.e-5f, "RMSNorm");
      }
    }
    if (which == "softmax" || which == "all") {
      constexpr unsigned rows = 5, columns = 13;
      std::vector<float> x(rows * columns);
      const std::array<unsigned, rows> valid{13, 10, 7, 4, 1};
      for (unsigned i = 0; i < x.size(); ++i)
        x[i] = (int(i % 17) - 8) / 4.f;
      const auto y = engine.softmax(x, rows, columns, valid, 0.125f);
      for (unsigned r = 0; r < rows; ++r) {
        double sum = 0;
        for (unsigned c = 0; c < valid[r]; ++c)
          sum += std::exp(x[r * columns + c] * 0.125);
        for (unsigned c = 0; c < columns; ++c)
          close(y[r * columns + c],
                c < valid[r] ? std::exp(x[r * columns + c] * 0.125) / sum : 0,
                2.e-5f, "softmax");
      }
    }
    std::cout << "native " << which
              << " passed; physical_cycles=" << engine.cycles() << '\n';
    return 0;
  } catch (const std::exception &e) {
    std::cerr << which << ": " << e.what() << '\n';
    return 1;
  }
}
} // namespace ftlpu::test::native_kernel
