#include "ftlpu/cmodel.hpp"
#include <iostream>
#include <memory>
#include <string>

using namespace ftlpu;
using namespace ftlpu::rtl;

static void check(bool pass, const char *msg) {
  if (!pass)
    throw std::runtime_error(msg);
}

static void drive_scalar(StreamRegisterFabric &fabric, std::size_t row,
                         unsigned stream, std::uint32_t raw, unsigned bytes) {
  for (unsigned lane = 0; lane < bytes; ++lane)
    fabric.initialize_cell(0, row, lane, StreamId::from_packed(stream),
                           StreamCell::Valid(std::uint8_t(raw >> (8 * lane))));
}

static void run(QuantMode mode, bool wide, Hemisphere side) {
  auto model = std::make_unique<CModel>();
  StreamRegisterFabric fabric(1);
  const bool nv = mode == QuantMode::NvFp4Block16;
  QuantInstruction q{mode, wide, 36, 8, 9, false};
  check(QuantInstruction::decode(q.encode()) == q, "codec");
  constexpr auto n = hw::kLanesPerTile;
  auto beats = q.group() / n;
  const auto rows = model->config().rows;
  QuantScaleLoadInstruction load{q.scale_format(), 14, false};
  check(QuantScaleLoadInstruction::decode(load.encode()) == load,
        "scale load codec");
  model->quant_scale_iq(side).enqueue(load.encode());
  constexpr float fp4_values[]{0, -0.f, .25f, .75f, 1.25f, 2.5f, -3.5f, 6};
  constexpr unsigned fp4_codes[]{0, 8, 0, 2, 2, 4, 14, 7};
  constexpr float fp8_values[]{0, -0.f, 1.0625f, 1.1875f, -1.0625f, 2, 4, 448};
  constexpr unsigned fp8_codes[]{0, 128, 56, 58, 184, 64, 72, 126};
  const auto start = 1u;
  for (std::size_t t = 0;
       t < start + beats * 2 + rows + ActivationQuantizer::latency + 2; ++t) {
    if (t >= start && t < start + 2 * beats)
      model->quantize_iq(side).enqueue(q.encode());
    for (std::size_t r = 0; r < rows; ++r) {
      const auto exponent = unsigned(r % 3);
      if (t == r) {
        unsigned raw = q.group() == 128
                           ? std::bit_cast<unsigned>(float(1u << exponent))
                       : q.group() == 16 ? 56 + 8 * exponent
                                         : 127 + exponent;
        drive_scalar(fabric, r, load.source, raw, q.group() == 128 ? 4 : 1);
        if (nv)
          drive_scalar(fabric, r, load.source + 1, std::bit_cast<unsigned>(2.f),
                       4);
      }
      if (t < start + r || t >= start + r + 2 * beats)
        continue;
      auto local = t - start - r;
      for (std::size_t l = 0; l < n; ++l) {
        unsigned idx = (local + l + r) % 8;
        float x = q.fp4() ? fp4_values[idx] : fp8_values[idx];
        x *= float(1u << exponent) * (nv ? 2 : 1);
        auto bits = std::bit_cast<std::uint32_t>(x);
        if (!wide)
          bits >>= 16;
        for (unsigned p = 0; p < q.planes(); ++p)
          fabric.initialize_cell(
              0, r, l, StreamId::from_packed(q.source + p),
              StreamCell::Valid(std::uint8_t(bits >> (8 * p))));
      }
    }
    fabric.begin_cycle();
    model->tick_quantizer(side, fabric, 0);
    fabric.commit_cycle();
    for (std::size_t r = 0; r < rows; ++r) {
      int pos = int(t) - int(start + r + ActivationQuantizer::latency);
      bool present = pos >= 0 && std::size_t(pos) < 2 * beats;
      auto offset = present ? std::size_t(pos) % beats : 0;
      if (q.fp4())
        present &= offset % 2 == 1 || offset + 1 == beats;
      auto data = fabric.segment(0, r, StreamId::East(8));
      auto scale = fabric.segment(0, r, StreamId::East(9));
      bool meta = present && offset == (q.fp4() && beats > 1 ? 1u : 0u);
      for (std::size_t l = 0; l < n; ++l) {
        check(data[l].valid == present, "data cycle");
        check(scale[l].valid == meta, "scale cycle");
        if (present) {
          unsigned expected;
          if (!q.fp4())
            expected = fp8_codes[(pos + l + r) % 8];
          else {
            unsigned first = pos - (offset % 2);
            auto linear = 2 * l;
            auto index = [&](auto k) {
              return (first + k / n + k % n + r) % 8;
            };
            expected = linear / n <= offset % 2
                           ? (fp4_codes[index(linear)] |
                              (fp4_codes[index(linear + 1)] << 4))
                           : 0;
          }
          check(data[l].data == expected, "packed code or RNE");
        }
        if (meta) {
          const auto e = unsigned(r % 3);
          unsigned raw = q.group() == 128
                             ? std::bit_cast<unsigned>(float(1u << e))
                         : q.group() == 16 ? 56 + 8 * e
                                           : 127 + e;
          unsigned expected = l < 4 ? std::uint8_t(raw >> (8 * l)) : 0;
          check(scale[l].data == expected, "scale encoding");
        }
      }
    }
  }
}

static void test_switch() {
  auto model = std::make_unique<CModel>();
  StreamRegisterFabric f(1);
  QuantInstruction fp4{QuantMode::Fp4Block16, false, 32, 8, 9};
  QuantInstruction fp8{QuantMode::Fp8Block32, true, 36, 10, 11, true};
  auto &iq = model->quantize_iq(Hemisphere::East);
  auto rows = model->config().rows;
  const unsigned a = 16 / hw::kLanesPerTile, b = 32 / hw::kLanesPerTile;
  // Two adjacent groups. The new FP8 group contains values between adjacent
  // BF16 codes, so accidental truncation to BF16 changes its FP8 tie result.
  for (int t = -1; t < int(rows + a + b + ActivationQuantizer::latency + 1);
       ++t) {
    if (t == -1)
      model->quant_scale_iq(Hemisphere::East)
          .enqueue(QuantScaleLoadInstruction{fp4.scale_format(), 18, false}
                       .encode());
    if (t == 0)
      model->quant_scale_iq(Hemisphere::East)
          .enqueue(
              QuantScaleLoadInstruction{fp8.scale_format(), 18, true}.encode());
    if (t >= 0 && t < int(a + b))
      iq.enqueue((t < a ? fp4 : fp8).encode());
    for (std::size_t r = 0; r < rows; ++r) {
      if (t + 1 == int(r))
        drive_scalar(f, r, 18, 56, 1);
      if (t == int(r))
        drive_scalar(f, r, 18, 127, 1);
      if (t < int(r) || t >= int(r + a + b))
        continue;
      auto &q = t < r + a ? fp4 : fp8;
      for (unsigned l = 0; l < hw::kLanesPerTile; ++l) {
        unsigned bits = q.fp32_input ? (l == 0 ? 0x3f880001u : 0x43e00000u) : 0;
        for (unsigned p = 0; p < q.planes(); ++p)
          f.initialize_cell(0, r, l, StreamId::from_packed(q.source + p),
                            StreamCell::Valid(std::uint8_t(bits >> (8 * p))));
      }
    }
    f.begin_cycle();
    model->tick_quantizer(Hemisphere::East, f, 0);
    f.commit_cycle();
    for (std::size_t r = 0; r < rows; ++r) {
      int local = int(t) - int(ActivationQuantizer::latency + r);
      if (local == int(a) - 1)
        check(f.cell(0, r, 0, StreamId::East(8)).valid &&
                  f.cell(0, r, 0, StreamId::East(9)).data == 56,
              "zero FP4 group");
      auto cell = f.cell(0, r, 0, StreamId::East(10));
      bool valid = local >= int(a) && local < int(a + b);
      check(cell.valid == valid && (!valid || cell.data == 57),
            "back-to-back FP32 boundary");
    }
  }
  QuantIssueQueue small(1);
  small.enqueue(fp8.encode());
  check(!small.ready() && !small.issue(false) && small.issue() == fp8,
        "issue hold or depth");
  small.enqueue(std::nullopt);
  check(!small.issue() && small.empty(), "NOP");
  bool invalid = false;
  try {
    QuantInstruction::decode(0xf0000000);
  } catch (const std::invalid_argument &) {
    invalid = true;
  }
  check(invalid, "reserved bits");
}

static void test_slot_lifetime() {
  auto model = std::make_unique<CModel>();
  StreamRegisterFabric fabric(1);
  QuantInstruction q{QuantMode::Fp8Block32, true, 0, 8, 9};
  const int beats = 32 / hw::kLanesPerTile;
  const int rows = int(model->config().rows);
  const int latency = int(ActivationQuantizer::latency);
  // group 0 reads A=2 while B=4 loads; group 1 reads B while A is
  // overwritten with 8. Outputs still carry the exact scale used at issue.
  for (int t = -1; t < beats * 3 + rows + latency; ++t) {
    bool load = t == -1 || t == 0 || t == beats;
    if (load)
      model->quant_scale_iq(Hemisphere::East)
          .enqueue(QuantScaleLoadInstruction{QuantScaleFormat::E8M0, 12, t == 0}
                       .encode());
    if (t >= 0 && t < 3 * beats) {
      q.buffer = t / beats == 1;
      model->quantize_iq(Hemisphere::East).enqueue(q.encode());
    }
    for (int r = 0; r < rows; ++r) {
      int local = t - r;
      if (local == -1 || local == 0 || local == beats)
        drive_scalar(fabric, r, 12,
                     local == -1  ? 128
                     : local == 0 ? 129
                                  : 130,
                     1);
      if (local < 0 || local >= 3 * beats)
        continue;
      for (unsigned l = 0; l < hw::kLanesPerTile; ++l) {
        std::uint32_t raw = l == 1   ? 0x7f800000u
                            : l == 2 ? 0x7fc00000u
                                     : 0x41800000u;
        for (unsigned p = 0; p < 4; ++p)
          fabric.initialize_cell(
              0, r, l, StreamId::East(p),
              StreamCell::Valid(std::uint8_t(raw >> (8 * p))));
      }
    }
    fabric.begin_cycle();
    model->tick_quantizer(Hemisphere::East, fabric, 0);
    fabric.commit_cycle();
    for (int r = 0; r < rows; ++r) {
      int pos = t - r - latency;
      bool valid = pos >= 0 && pos < 3 * beats;
      auto data = fabric.cell(0, r, 0, StreamId::East(8));
      auto scale = fabric.cell(0, r, 0, StreamId::East(9));
      check(data.valid == valid && scale.valid == (valid && pos % beats == 0),
            "A/B cadence");
      if (!valid)
        continue;
      check(data.data == 80 - 8 * (pos / beats), "A/B scale substitution");
      if (scale.valid)
        check(scale.data == 128 + pos / beats,
              "in-flight metadata overwritten");
      check(fabric.cell(0, r, 1, StreamId::East(8)).data == 126,
            "Inf saturation");
      check(fabric.cell(0, r, 2, StreamId::East(8)).data == 127,
            "NaN encoding");
    }
  }
}

template <class F> static void expect_error(F f, const std::string &message) {
  try {
    f();
  } catch (const std::logic_error &e) {
    if (std::string(e.what()).find(message) != std::string::npos)
      return;
    throw;
  }
  throw std::runtime_error("missing error: " + message);
}

static void test_bf16() {
  QuantInstruction q{QuantMode::Bf16, true, 36, 8, 9};
  check(QuantInstruction::decode(q.encode()) == q && !q.uses_scale() &&
        (q.encode() & 7) == 5, "BF16 mode encoding");
  expect_error([&] { QuantInstruction::decode(q.encode() & ~8u); }, "invalid");
  expect_error([&] { QuantInstruction::decode(q.encode() | (1u<<22)); }, "invalid");
  expect_error([&] { QuantInstruction::decode(q.encode() | 2u); }, "invalid");
  constexpr unsigned bits[]{0x3f808000, 0x3f818000, 0x3f808001, 0x80000000,
                            0x80010000, 0x7f800000, 0xff800001, 0x7f7fffff};
  constexpr unsigned expected[]{0x3f80, 0x3f82, 0x3f81, 0x8000,
                                0x8000, 0x7f80, 0xffc0, 0x7f80};
  ActivationQuantizer unit(1);
  StreamRegisterFabric f(1);
  constexpr auto latency = ActivationQuantizer::latency;
  for (unsigned t = 0; t < latency + 4; ++t) {
    if (t < 3)
      for (unsigned l = 0; l < hw::kLanesPerTile; ++l)
        for (unsigned p = 0; p < 4; ++p)
          f.initialize_cell(0, 0, l, StreamId::West(4+p),
              StreamCell::Valid(std::uint8_t(bits[(t+l)%8] >> (8*p))));
    f.begin_cycle();
    unit.tick(f, 0, t < 3 ? std::optional(q) : std::nullopt);
    f.commit_cycle();
    for (unsigned l = 0; l < hw::kLanesPerTile; ++l) {
      const auto lo = f.cell(0, 0, l, StreamId::East(8));
      const auto hi = f.cell(0, 0, l, StreamId::East(9));
      check(lo.valid == (t >= latency && t < latency+3) && hi.valid == lo.valid,
            "BF16 writeback timing");
      if (lo.valid)
        check((lo.data | unsigned(hi.data) << 8) == expected[(t-latency+l)%8],
              "BF16 rounding or special value");
    }
  }
  check(unit.idle(), "BF16 instruction did not drain");
}

static void test_invalid_and_reset() {
  QuantInstruction q{QuantMode::Fp8Block32, false, 0, 8, 9};
  const QuantScaleLoadInstruction a{QuantScaleFormat::E8M0, 12, false};
  check(a.encode() == (12u << 3), "scale ISA");
  q.buffer = true;
  check(q.encode() == ((1u << 22) | (9u << 16) | (8u << 10)),
        "execute buffer bit");
  q.buffer = false;
  expect_error([] { QuantInstruction::decode(1u << 23); }, "reserved");
  expect_error([] { QuantScaleLoadInstruction::decode(1u << 9); }, "reserved");
  expect_error(
      [] { QuantScaleLoadInstruction{QuantScaleFormat::NvFp4, 31}.encode(); },
      "invalid");
  // One physical row exposes all local hazards without depending on issue skew.
  ActivationQuantizer unit(1);
  StreamRegisterFabric f(1);
  auto cycle = [&](std::optional<QuantInstruction> run,
                   std::optional<QuantScaleLoadInstruction> load) {
    f.begin_cycle();
    unit.tick(f, 0, run, load);
    f.commit_cycle();
  };
  expect_error([&] { cycle(q, {}); }, "empty");
  f.reset();
  unit.reset();
  expect_error([&] { cycle(q, a); }, "collision");
  f.reset();
  unit.reset();
  drive_scalar(f, 0, 12, 255, 1);
  expect_error([&] { cycle({}, a); }, "reserved E8M0");
  f.reset();
  unit.reset();
  drive_scalar(f, 0, 12, 56, 1);
  cycle({}, QuantScaleLoadInstruction{QuantScaleFormat::E4M3, 12, false});
  expect_error([&] { cycle(q, {}); }, "format mismatch");
  f.reset();
  unit.reset();
  drive_scalar(f, 0, 12, 127, 1);
  cycle({}, a);
  unit.reset();
  expect_error([&] { cycle(q, {}); }, "empty");
}

int main() try {
  for (auto side : {Hemisphere::East, Hemisphere::West})
    for (auto mode :
         {QuantMode::Fp8Block32, QuantMode::Fp4Block32, QuantMode::Fp4Block16,
          QuantMode::NvFp4Block16, QuantMode::Fp8Block128})
      for (bool wide : {false, true})
        run(mode, wide, side);
  test_bf16();
  test_switch();
  test_slot_lifetime();
  test_invalid_and_reset();
  std::cout << "activation quantizer SR cycle and encoding tests passed\n";
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
