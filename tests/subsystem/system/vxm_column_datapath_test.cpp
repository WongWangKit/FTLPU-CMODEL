#include "ftlpu/system/tsp_slice_system.hpp"
#include <cmath>
#include <cstdint>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <stdexcept>
#include <source_location>

using namespace ftlpu;
using O = rtl::VxmOperation;
using F = rtl::Format;
using S = VxmColumnSource;
static void check(bool ok, std::source_location at = std::source_location::current()) {
  if (!ok) {
    std::cerr << "line " << at.line() << std::endl;
    throw std::logic_error("VXM column edge mismatch");
  }
}

static VxmCommand wrapped(unsigned count) {
  VxmCommand c;
  c.resident.output_each = true;
  c.resident.count = count;
  c.resident.interval = 1;
  auto &p = c.columns.emplace();
  p.first_column = 15;
  p.columns[15] = {true, O::Multiply, {S::Stream, 0, F::Bf16},
                   {S::Stream, 0, F::Bf16}, F::Fp32, false, 3};
  p.columns[0] = {true, O::Add, {S::Column, 15},
                  {S::Stream, 1, F::Bf16}, F::Bf16, true, 19, 0};
  p.columns[1] = {true, O::Multiply, {S::Column, 0, F::Bf16},
                  {S::Column, 0, F::Bf16}, F::Bf16, true, 20, 4};
  return c;
}

// Two independent input pairs. Pair 1 arrives 16 edges later than pair 0.
// Column 0 both emits and forwards its result to both inputs of column 1.
static void test_wrap(VxmSlice &v, unsigned rows, bool timing = false) {
  const auto c = wrapped(rows);
  std::ostringstream log;
  v.issue_native(c);
  const auto x = [](unsigned t, unsigned row, unsigned lane) {
    constexpr std::uint16_t data[] = {0,0x8000,0x3f81,0x3fff,0x4000,0x00c0,
      0x007f,0x0080,0x7fc1,0xff81,0x7f80,0xff80,0x3f87,0xbf4a,0x3f74,0x3e40};
    return data[(lane + 3 * t + 5 * row) % 16];
  };
  const unsigned last = rows + 20;
  for (unsigned t = 0; t <= last + VxmSlice::kTileCount; ++t) {
    check(!v.command_ready());
    v.prepare_cycle(timing);
    for (unsigned sl = 0; sl < VxmSlice::kTileCount; ++sl) {
      const auto &request = v.required_streams_at(sl);
      const unsigned r = t - sl - 2;
      const unsigned late = t - sl - 18;
      check(bool(request) == (r < rows || late < rows));
      if (request) {
        for (unsigned b = 0; b < request->size(); ++b)
          check((*request)[b] == (b < 2 ? r < rows : b < 4 && late < rows));
        VxmSlice::StreamMatrix m{};
        for (unsigned l = 0; l < VxmSlice::kLanes; ++l) {
          for (unsigned pair : {0u, 1u}) {
            const unsigned row = pair ? late : r;
            if (row >= rows) continue;
            const auto word = x(sl, row, l);
            m[l][2*pair] = std::uint8_t(word);
            m[l][2*pair+1] = std::uint8_t(word >> 8);
          }
        }
        v.set_stream_inputs(sl, m);
      }
    }
    v.tick(&log, 0, timing);
    for (unsigned sl = 0; sl < VxmSlice::kTileCount; ++sl) {
      const unsigned edge = t - sl;
      const auto &o = v.tile_output(sl);
      check(o.done == (edge == last));
      check(o.consume[0] == (edge - 2 < rows));
      check(o.consume[2] == (edge - 18 < rows));
      unsigned mask = 0;
      for (unsigned s : {0u, 1u, 15u})
        if (edge - c.columns->columns[s].issue < rows)
          mask |= 1u << s;
      check(v.issued_stages(sl) == mask && v.arithmetic_stages(sl) == mask);
      check(o.valid[0] == (edge - 19 < rows) && o.valid[8] == (edge - 21 < rows));
      for (auto &out : v.outputs_at(sl)) {
        check(out.stream == 0 || out.stream == 8);
        if (timing) continue;
        unsigned row = edge - (out.stream == 0 ? 19 : 21);
        for (unsigned l = 0; l < VxmSlice::kLanes; ++l) {
          const auto a = rtl::vxmath::convert(true, F::Bf16, F::Fp32, x(sl, row, l)).bits;
          auto b = rtl::fp::bf16(rtl::fp::add(rtl::fp::multiply(a, a), a), true);
          if (out.stream == 8) {
            auto u = rtl::vxmath::convert(true, F::Bf16, F::Fp32, b).bits;
            b = rtl::fp::bf16(rtl::fp::multiply(u, u), true);
          }
          const auto &actual = out.byte_values[l];
          check(b == (actual[0] | unsigned(actual[1]) << 8));
        }
      }
    }
  }
  check(v.command_ready());
  check(log.str().find(" columns=1") != std::string::npos);
  check(log.str().find(" SL=0 load=1") != std::string::npos);
  check(log.str().find(" SL=0 load=0 execute=0 done=1") != std::string::npos);
}

// Verify the physical SR adapter with two east input pairs and a west
// output. Use adjacent slices across distinct register group boundaries.
static void test_fabric(unsigned rows, unsigned interval, bool use_exp, bool timing = false) {
  auto chip = std::make_unique<TspSliceSystem>();
  if (timing) chip->enable_fast_timing();
  chip->configure_vxm_input_group_source(0, Hemisphere::East);
  chip->configure_vxm_input_group_source(1, Hemisphere::East);
  chip->configure_vxm_output_block_destination(0, Hemisphere::West);
  VxmCommand cmd;
  cmd.resident.output_each = true;
  cmd.resident.count = rows;
  cmd.resident.interval = interval;
  auto &p = cmd.columns.emplace();
  p.first_column = 15;
  p.columns[15] = {true, O::Multiply, {S::Stream, 0, F::Bf16},
                   {S::Stream, 0, F::Bf16}, F::Bf16, false, 37};
  p.columns[0] = {true, O::Add, {S::Column, 15, F::Bf16},
                  {S::Stream, 1, F::Bf16}, F::Bf16, true, 53, 0};
  if (use_exp) {
    p.columns[0].emit = false;
    p.columns[1] = {true, O::Special0, {S::Column, 0, F::Bf16},
                    {}, F::Bf16, true, 54, 0};
    chip->vxm_unit().configure_native_lut(0, 0, 1u << 25);
  }
  auto [program, count] = decode_vxm_program_image(
      encode_vxm_program_image({{{0, cmd, false}}}));
  auto &icu = chip->icu();
  icu.install_vxm_program(program, count);
  icu.launch_vxm_program();
  auto &src = chip->mem_array(Hemisphere::East);
  auto &dst = chip->mem_array(Hemisphere::West);
  const auto sample = [](unsigned r, unsigned t, unsigned l, unsigned k) {
    return std::uint16_t(0x3f00 + ((r * 59 + t * 21 + l * 31 + k * 13) % 256));
  };
  const unsigned slices[] = {3, 4, 38, 39, 19, 20};
  for (unsigned i = 0; i < 6; ++i) {
    const bool read = i < 4;
    const auto s = slices[i];
    const auto side = read ? Hemisphere::East : Hemisphere::West;
    const auto q = InstructionControlUnit::mem_queue(side, s, 1);
    if (read)
      for (unsigned r = 0; r < rows; ++r)
        for (unsigned t = 0; t < hw::kTileRows; ++t)
          for (unsigned l = 0; l < hw::kLanesPerTile; ++l)
            src.set_sram_lane_byte(s, 1, t, r, l,
                std::uint8_t(sample(r, t, l, i / 2) >> (8 * (i % 2))));
    // Capture pair 0 at +36 and pair 1 at +52, one edge before each ALU.
    const unsigned at = read ? (i < 2 ? 35 : 51) - s / 4 : (use_exp ? 62 : 54) + s / 4;
    icu.enqueue_mem_macro(q, {at, 1, 1, 1, rows, interval, 1,
                              IcuInductionTarget::MemAddress},
        read ? MemInstruction::Read(0, StreamId::West(i))
             : MemInstruction::Write(0, StreamId::East(i - 4)));
  }
  icu.prime_raw_macro_frontends();
  for (unsigned i = 0; i < 80 + hw::kTileRows + rows * interval; ++i)
    chip->tick({});
  check(chip->vxm_unit().idle() && icu.program_queues_done());
  if (timing) return;
  for (unsigned r = 0; r < rows; ++r)
    for (unsigned t = 0; t < hw::kTileRows; ++t)
      for (unsigned l = 0; l < hw::kLanesPerTile; ++l) {
        const auto a = rtl::vxmath::widen(sample(r, t, l, 0), F::Bf16);
        const auto b = rtl::vxmath::widen(sample(r, t, l, 1), F::Bf16);
        const auto q = rtl::fp::bf16(rtl::fp::multiply(a, a), true);
        auto expected = rtl::fp::bf16(
            rtl::fp::add(rtl::vxmath::widen(q, F::Bf16), b), true);
        if (use_exp) {
          bool fault = false;
          expected = rtl::fp::bf16(rtl::VxmArithmetic::exp(
              F::Fp32,rtl::vxmath::widen(expected,F::Bf16),
              chip->vxm_unit().native_tile(t).lane_luts(l)[0],fault),true);
          check(!fault);
        }
        const unsigned actual = dst.sram_lane_byte(19, 1, t, r, l) |
            (unsigned(dst.sram_lane_byte(20, 1, t, r, l)) << 8);
        check(expected == actual);
      }
}

static void test_special(VxmSlice &v, unsigned interval, unsigned rows) {
  VxmCommand c;
  c.resident.output_each = true;
  c.resident.interval = interval;
  c.resident.count = rows;
  auto &p = c.columns.emplace();
  p.columns[5] = {true, O::Special0, {S::Stream, 3, F::Bf16}, {}, F::Bf16,
                  true, 37, 5};
  v.configure_native_lut(0, 0, 1u << 25);
  const auto value = [](unsigned sl, unsigned lane, unsigned row) {
    constexpr std::uint16_t data[]{0,0x3e80,0xbe80,0x3f00,0x7f80,0xff80,0x7fc0,0x4000};
    return data[(3 * sl + 5 * lane + row) % 8];
  };
  v.issue_native(c);
  unsigned seen = 0;
  const auto last = vxm_column_last_result(p, c.resident.count, c.resident.interval);
  for (unsigned t = 0; t <= last + VxmSlice::kTileCount; ++t) {
    v.prepare_cycle();
    for (unsigned sl = 0; sl < VxmSlice::kTileCount; ++sl) {
      const auto pos = t - sl - 36;
      const bool due = pos % interval == 0 && pos / interval < rows;
      check(v.expects_input(sl) == due);
      if (due) {
        VxmSlice::StreamMatrix data{};
        for (unsigned l = 0; l < VxmSlice::kLanes; ++l) {
          auto x = value(sl,l,pos / interval);
          data[l][6] = std::uint8_t(x);
          data[l][7] = std::uint8_t(x >> 8);
        }
        v.set_stream_inputs(sl, data);
      }
    }
    v.tick();
    for (unsigned sl = 0; sl < VxmSlice::kTileCount; ++sl) {
      const auto &o = v.tile_output(sl);
      const auto input = t - sl - 37;
      const auto output = t - sl - 44;
      const bool emit = output % interval == 0 && output / interval < rows;
      const unsigned mask = (input % interval == 0 && input / interval < rows) ? 32 : 0;
      check(v.issued_stages(sl) == mask && v.arithmetic_stages(sl) == mask);
      check(o.valid[10] == emit && o.valid[11] == emit);
      if (emit) {
        for (unsigned l = 0; l < VxmSlice::kLanes; ++l) {
          const auto a = rtl::vxmath::widen(value(sl,l,output/interval), F::Bf16);
          bool fault = false;
          const auto y = rtl::VxmArithmetic::exp(
              F::Fp32,a,v.native_tile(sl).lane_luts(l)[0],fault);
          const auto expected = rtl::vxmath::convert(true,F::Fp32,F::Bf16,y).bits;
          check(!fault && expected == (o.bytes[10][l] | (unsigned(o.bytes[11][l]) << 8)));
        }
        ++seen;
      }
      check(o.done == (t == last + sl));
    }
  }
  check(v.command_ready() && seen == c.resident.count * VxmSlice::kTileCount);
}
#ifdef FTLPU_EXPERIMENTAL_VXM_ALL_SPECIAL
// Use the original four arithmetic functions and the native tile's banks as
// the reference. In particular the expected function never comes from the
// physical column number or the decoded program.
static std::uint32_t special_reference(unsigned function, std::uint32_t x,
                                       const rtl::LaneLuts &lut) {
  bool fault = false;
  const auto y = function == 0 ? rtl::VxmArithmetic::exp(F::Fp32, x, lut[0], fault)
               : function == 3 ? rtl::VxmArithmetic::log(F::Fp32, x, lut[3], fault)
               : rtl::VxmArithmetic::reciprocal_or_rsqrt(
                     function == 2, F::Fp32, x, lut[function], fault);
  check(!fault);
  return y;
}

static void test_all_special(VxmSlice &v) {
  const auto check_banks = [&](bool configured) {
    for (unsigned sl = 0; sl < VxmSlice::kTileCount; ++sl)
      for (unsigned l = 0; l < VxmSlice::kLanes; ++l) {
        const auto &tile = v.native_tile(sl);
        for (unsigned f = 0; f < 4; ++f) {
          const auto &ref = tile.lane_luts(l)[f];
          check(ref.configured == configured);
          for (unsigned c = 0; c < 16; ++c) {
            const auto &bank = tile.column_luts(l, c)[f];
            check(bank.configured == configured && bank.minimum == ref.minimum &&
                  bank.width == ref.width);
            if (configured) check(bank.row == ref.row);
            for (unsigned prev = 0; prev < c; ++prev)
              check(&tile.column_luts(l, prev)[f] != &bank);
          }
        }
      }
  };
  v.reset();
  check_banks(false);
  for (unsigned i = 0; i < 64; ++i) {
    const double x = double(i) / 64 - .5, m = 1. + double(i) / 64;
    const double n = 1. + double(i % 32) / 32, odd = i / 32 ? 2. : 1.;
    v.configure_native_lut(0, i, std::llround(std::exp(x) * (1u << 25)),
                           0xb800, 0x2400);
    v.configure_native_lut(1, i, (std::uint64_t(std::llround(32768 / (m * m))) << 16) |
                                 std::uint64_t(std::llround(32768 / m)));
    v.configure_native_lut(2, i,
        (std::uint64_t(std::llround(32768 / (2 * std::sqrt(odd) * n * std::sqrt(n)))) << 16) |
        std::uint64_t(std::llround(32768 / std::sqrt(odd * n))));
    v.configure_native_lut(3, i,
        (std::uint64_t(std::llround(std::log(m) * (1u << 28))) << 22) |
        std::uint64_t(std::llround((1u << 21) / m)));
  }
  check_banks(true);
  // Eight independent pairs fill all sixteen ALUs while fitting the sixteen
  // output bytes. Then expose every column separately in mixed FP32 runs.
  const auto run = [&](unsigned f, bool paired, unsigned base) {
    const unsigned rows = paired ? 320 : 24, groups = paired ? 8 : 4;
    const unsigned bytes = paired ? 2 : 4, issue = 37;
    const unsigned result = issue + (paired ? 15 : 7), last = result + rows - 1;
    auto function = [&](unsigned j) { return paired ? f : (f + j) % 4; };
    auto source = [&](unsigned j) { return paired ? 2 * j : base + j; };
    VxmCommand c;
    c.resident.output_each = true;
    c.resident.count = rows;
    c.resident.interval = 1;
    auto &p = c.columns.emplace();
    for (unsigned j = 0; j < groups; ++j) {
      const unsigned col = source(j);
      p.columns[col] = {true, O::Special0, {S::Stream, col, F::Bf16}, {},
                        F::Fp32, !paired, issue, paired ? 0u : 2 * j, function(j)};
      if (paired)
        p.columns[col + 1] = {true, O::Special0, {S::Column, col}, {},
                              F::Bf16, true, issue + 8, j, f};
    }
    const auto raw = encode_vxm_program_image({{{0, c, false}}});
    const auto decoded = decode_vxm_program_image(raw);
    v.issue_native(decoded.first.runs.at(0).command);
    const auto value = [&](unsigned sl, unsigned l, unsigned j, unsigned row) {
      constexpr unsigned exceptional[] = {0, 0x8000, 0x7f80, 0xff80, 0x7fc1, 0xbf80};
      if (!paired && row < 6) return exceptional[(row + j + l + sl) % 6];
      // Force both levels to perform actual lookups even for log(log(x)).
      return 0x3fa0u + (row + 7 * sl + 11 * l + 17 * j) % 80;
    };
    for (unsigned t = 0; t <= last + VxmSlice::kTileCount; ++t) {
      v.prepare_cycle();
      for (unsigned sl = 0; sl < VxmSlice::kTileCount; ++sl) {
        const unsigned row = t - sl - (issue - 1);
        check(v.expects_input(sl) == (row < rows));
        if (row >= rows) continue;
        VxmSlice::StreamMatrix data{};
        for (unsigned l = 0; l < VxmSlice::kLanes; ++l)
          for (unsigned j = 0; j < groups; ++j) {
            const auto x = value(sl, l, j, row);
            data[l][2 * source(j)] = std::uint8_t(x);
            data[l][2 * source(j) + 1] = std::uint8_t(x >> 8);
          }
        v.set_stream_inputs(sl, data);
      }
      v.tick();
      for (unsigned sl = 0; sl < VxmSlice::kTileCount; ++sl) {
        const unsigned edge = t - sl, row = edge - result;
        const auto &o = v.tile_output(sl);
        unsigned mask = edge - issue < rows ? (paired ? 0x5555u : 15u << base) : 0u;
        if (paired && edge - issue - 8 < rows) mask |= 0xaaaau;
        check(v.issued_stages(sl) == mask && v.arithmetic_stages(sl) == mask);
        check(o.done == (edge == last));
        for (unsigned b = 0; b < 16; ++b) check(o.valid[b] == (row < rows));
        if (row >= rows) continue;
        for (unsigned l = 0; l < VxmSlice::kLanes; ++l)
          for (unsigned j = 0; j < groups; ++j) {
            const auto &lut = v.native_tile(sl).lane_luts(l);
            auto y = rtl::vxmath::widen(value(sl, l, j, row), F::Bf16);
            y = special_reference(function(j), y, lut);
            if (paired) y = rtl::fp::bf16(special_reference(f, y, lut), true);
            for (unsigned b = 0; b < bytes; ++b)
              check(o.bytes[bytes * j + b][l] == std::uint8_t(y >> (8 * b)));
          }
      }
    }
    check(v.command_ready());
  };
  for (unsigned f = 0; f < 4; ++f) {
    run(f, true, 0);
    for (unsigned base = 0; base < 16; base += 4) run(f, false, base);
  }
  v.reset();
  check_banks(false);
}
#elif defined(FTLPU_EXPERIMENTAL_VXM_DUAL_LUT)
// Issue EXP and reciprocal on both halves on every edge. Each half reads
// different coefficients, so sharing an address or result bus is observable.
static void test_dual_lut(VxmSlice &v) {
  constexpr unsigned rows = 320, issue = 37, result = issue + 7;
  constexpr unsigned columns[] = {1, 3, 9, 11}, pairs[] = {0, 1, 8, 9};
  const auto check_banks = [&](bool configured) {
    for (unsigned sl = 0; sl < VxmSlice::kTileCount; ++sl)
      for (unsigned l = 0; l < VxmSlice::kLanes; ++l) {
        const auto &tile = v.native_tile(sl);
        for (unsigned f = 0; f < 4; ++f) {
          const auto &a = tile.column_luts(l, columns[f & 1])[f];
          const auto &b = tile.column_luts(l, columns[2 + (f & 1)])[f];
          check(&a == &tile.lane_luts(l)[f] && (&a != &b) == (f < 2));
          if (f >= 2) continue;
          check(a.configured == configured && b.configured == configured);
          check(a.minimum == b.minimum && a.width == b.width);
          if (configured) check(a.row == b.row);
          else check(a.minimum == 0 && a.width == 0x3c00);
        }
      }
  };
  v.reset();
  check_banks(false);
  for (unsigned i = 0; i < 64; ++i) {
    const double x = double(i) / 64 - .5, m = 1. + double(i) / 64;
    v.configure_native_lut(0, i, std::llround(std::exp(x) * (1u << 25)),
                           0xb800, 0x2400);
    v.configure_native_lut(1, i, (std::uint64_t(std::llround(32768 / (m * m))) << 16) |
                                 std::uint64_t(std::llround(32768 / m)));
  }
  check_banks(true);
  VxmCommand c;
  c.resident.output_each = true;
  c.resident.interval = 1;
  c.resident.count = rows;
  auto &p = c.columns.emplace();
  for (unsigned j = 0; j < 4; ++j)
    p.columns[columns[j]] = {true, O::Special0, {S::Stream, pairs[j], F::Bf16},
                             {}, F::Fp32, true, issue, 2 * j};
  const auto value = [](unsigned sl, unsigned lane, unsigned row, unsigned j) {
    const auto k = row + 3 * sl + 7 * lane;
    if (j & 1) return 0x3f81u + (k + 61 * (j / 2)) % 126;
    return 0x3e00u + k % 96 + (j == 2 ? 0x8000u : 0u);
  };
  v.issue_native(c);
  const auto last = result + rows - 1;
  for (unsigned t = 0; t <= last + VxmSlice::kTileCount; ++t) {
    v.prepare_cycle();
    for (unsigned sl = 0; sl < VxmSlice::kTileCount; ++sl) {
      const auto row = t - sl - (issue - 1);
      check(v.expects_input(sl) == (row < rows));
      if (row >= rows) continue;
      VxmSlice::StreamMatrix data{};
      for (unsigned l = 0; l < VxmSlice::kLanes; ++l)
        for (unsigned j = 0; j < 4; ++j) {
          const auto x = value(sl, l, row, j);
          data[l][2 * pairs[j]] = std::uint8_t(x);
          data[l][2 * pairs[j] + 1] = std::uint8_t(x >> 8);
        }
      v.set_stream_inputs(sl, data);
    }
    v.tick();
    for (unsigned sl = 0; sl < VxmSlice::kTileCount; ++sl) {
      const auto edge = t - sl, row = edge - result;
      const auto &o = v.tile_output(sl);
      const auto mask = edge - issue < rows ? 0x0a0au : 0u;
      check(v.issued_stages(sl) == mask && v.arithmetic_stages(sl) == mask);
      check(o.done == (edge == last));
      for (unsigned b = 0; b < 16; ++b) check(o.valid[b] == (row < rows));
      if (row >= rows) continue;
      for (unsigned l = 0; l < VxmSlice::kLanes; ++l)
        for (unsigned j = 0; j < 4; ++j) {
          const auto x = rtl::vxmath::widen(value(sl, l, row, j), F::Bf16);
          const auto &banks = v.native_tile(sl).lane_luts(l);
          bool fault = false;
          const auto expected = j & 1
              ? rtl::VxmArithmetic::reciprocal_or_rsqrt(false, F::Fp32, x, banks[1], fault)
              : rtl::VxmArithmetic::exp(F::Fp32, x, banks[0], fault);
          check(!fault);
          for (unsigned b = 0; b < 4; ++b)
            check(o.bytes[4 * j + b][l] == std::uint8_t(expected >> (8 * b)));
        }
    }
  }
  check(v.command_ready());
  v.reset();
  check_banks(false);
}
#endif

// Two independent signed W8 identity matrices share the activation edge.
// The second scale bank changes on a descending-N boundary inside one Load.
// Verify both a transparent MEM tap and bare SR forwarding in the same run.
static void test_dual_mxm(bool consume, bool freeze = false) {
  if constexpr (hw::kMxmsPerHemisphere < 2) return;
  constexpr unsigned sls = hw::kTileRows, lanes = hw::kLanesPerTile;
  constexpr unsigned width = sls * lanes, split = width * 4 / 5;
  constexpr unsigned distance = hw::kMemGroups + hw::kC2cToSxmStreamRegisterColumns;
  constexpr unsigned p = 40, compute = p + 2 + width + 16;
  constexpr unsigned result = compute + mxm_first_result_offset;
  constexpr unsigned arrival = result + distance + 2;
  constexpr unsigned tap_slice = 32, dst_slice = 18, group = hw::kMemSlicesPerGroup;
  const unsigned rows = consume ? 1 : width;
  const unsigned tapped = consume ? 1 : rows / 2;
  auto chip = std::make_unique<TspSliceSystem>();
  auto &icu = chip->icu();
  auto &e = chip->mem_array(Hemisphere::East);
  const auto &w = chip->mem_array(Hemisphere::West);
  const auto activation = [](unsigned r, unsigned k) {
    return std::uint16_t(0x3e00 + (23 * r + 31 * k) % 1024);
  };
  const auto read = [&](unsigned slice, unsigned base, unsigned stream,
                        unsigned at, unsigned count) {
    const auto q = InstructionControlUnit::mem_queue(Hemisphere::East, slice, 0);
    icu.enqueue_mem_macro(q, {at - distance + slice / group, count, 1, 1,
                             1, 1, 0, IcuInductionTarget::MemAddress},
        MemInstruction::Read(base, StreamId::East(stream)).with_delay3());
  };
  for (unsigned sl = 0; sl < sls; ++sl)
    for (unsigned l = 0; l < lanes; ++l) {
      const unsigned k = sl * lanes + l;
      for (unsigned unit = 0; unit < 2; ++unit)
        for (unsigned j = 0; j < width; ++j)
          e.set_sram_lane_byte(8 + unit,sl,j,l,std::uint8_t(k == width - 1 - j));
      for (unsigned b = 0; b < 2; ++b) {
        for (unsigned j = 0; j < 3; ++j)
          e.set_sram_lane_byte(4+b,sl,j,l,std::uint8_t((0x3f80 + j*128) >> (8*b)));
        for (unsigned r = 0; r < rows; ++r)
          e.set_sram_lane_byte(b,sl,r,l,std::uint8_t(activation(r,k) >> (8*b)));
      }
    }
  for (unsigned b = 0; b < 2; ++b) {
    read(b,0,30+b,compute,rows);
    read(4+b,0,28+b,p,2);
    read(4+b,2,28+b,p+1+width/2,1);
  }
  for (unsigned unit = 0; unit < 2; ++unit) {
    const unsigned load = p + unit + 1;
    MxmProgram m;
    m.unit = unit;
    m.weight_q_stream = 24 + 2 * unit;
    m.parameter_streams = {28,29,16,17,18};
    m.result_stream = 44 - 4 * unit;
    m.runs = {
      {MxmStream::Parameter, load-1, 1, 1, rtl::ParamLoadInstruction{}.encode()},
      {MxmStream::Load, load, 1, 1, rtl::LoadInstruction{}.encode()},
      {MxmStream::Dequant, load, unit ? split : width, 1, rtl::DequantInstruction{}.encode()},
      {MxmStream::Compute, compute, rows, 1, rtl::ComputeInstruction{30,false}.encode()},
      {MxmStream::Backend, compute+mxm_backend_offset, rows, 1,
       rtl::BackendInstruction{rtl::BackendOperation::DirectOut,0,true}.encode({})}
    };
    if (unit) {
      rtl::ParamLoadInstruction load_param{};
      rtl::DequantInstruction dq{};
      load_param.parameter_buffer = dq.parameter_buffer = true;
      m.runs.push_back({MxmStream::Parameter,load-1+width/2,1,1,load_param.encode()});
      m.runs.push_back({MxmStream::Dequant,load+split,width-split,1,dq.encode()});
    }
    read(8+unit,0,m.weight_q_stream,load,width);
    icu.install_mxm_program(m);
    icu.launch_mxm_program(unit);
    chip->configure_vxm_input_group_source((m.result_stream % 32)/2,Hemisphere::East);
    for (unsigned b = 0; b < 2; ++b) {
      const auto id = StreamId::from_packed(m.result_stream+b);
      const auto q = InstructionControlUnit::mem_queue(Hemisphere::East,tap_slice+b,1-unit);
      icu.enqueue_mem_macro(q,{arrival-1-(tap_slice+b)/group,tapped,1,1,
                               1,1,0,IcuInductionTarget::MemAddress},
          consume && unit ? MemInstruction::Write(0,id) : MemInstruction::WriteTap(0,id));
    }
  }
  VxmCommand c;
  c.resident.count = rows;
  c.resident.interval = 1;
  c.resident.output_each = true;
  c.columns.emplace().columns[2] = {true, O::Subtract, {S::Stream,4,F::Bf16},
                                    {S::Stream,6,F::Bf16}, F::Bf16,true,37,0};
  chip->configure_vxm_output_block_destination(0,Hemisphere::West);
  auto [program,count] = decode_vxm_program_image(
      encode_vxm_program_image({{{arrival-36,c,false}}}));
  icu.install_vxm_program(program,count);
  icu.launch_vxm_program();
  for (unsigned b = 0; b < 2; ++b) {
    const auto q = InstructionControlUnit::mem_queue(Hemisphere::West,dst_slice+b,0);
    icu.enqueue_mem_macro(q,{arrival+2+(dst_slice+b)/group,rows,1,1,
                             1,1,0,IcuInductionTarget::MemAddress},
                          MemInstruction::Write(0,StreamId::East(b)));
  }
  icu.prime_raw_macro_frontends();
  const unsigned stop = arrival + rows / 3;
  constexpr unsigned rx_slice = 7, rx_bank = 1;
  if (freeze) {
    const auto q = InstructionControlUnit::mem_queue(Hemisphere::East,rx_slice,rx_bank);
    icu.set_transport_overlap_enabled(true);
    icu.configure_common_barriers(40, {{compute+1,1},{stop,2},{stop+1,3}},
                                  {{1,{101}},{2,{102}},{3,{103}}});
    icu.notify_common_mem_commit(40,103); // Ready before the third stop.
    icu.push_mem_transport_synchronized_raw(q,
        InstructionControlUnit::encode_mem_synchronized_packet(
            1,90,0,1,MemInstruction::Write(30,StreamId::West(31))));
    icu.configure_mem_transport_owner(q,0,40,90,true);
    e.configure_transport_commit(40,90,rx_slice,rx_bank,1);
    chip->set_compute_hold_enabled(true);
  }
  for (unsigned t=0; t<arrival+rows+2*sls+30; ++t) {
    try {
      if (freeze && (t == compute+1 || t == stop)) {
        const auto before = chip->cycle();
        const auto vxm = chip->vxm_unit().cycle();
        const auto wait = t == stop ? sls + 1 : 5u;
        if (t == stop)
          icu.notify_mem_synchronized(IcuLocation::Mem(Hemisphere::East,rx_slice,rx_bank),90);
        for (unsigned w = 0; w < wait; ++w) {
          if (t == stop && w) {
            // Inject a marked RX segment at the bank's actual input port.
            // The synchronized issue has a one-edge notification delay.
            const auto col = e.ports().input_column(rx_slice,StreamDirection::West);
            for (unsigned l = 0; l < lanes; ++l) {
              auto value = StreamCell::Valid(std::uint8_t(40+w+l),l+1==lanes,90);
              value.transport = true;
              chip->stream_fabric(Hemisphere::East).initialize_cell(
                  col,w-1,l,StreamId::West(31),value);
            }
          }
          chip->tick({});
          check(chip->compute_frozen() && !icu.compute_enabled());
          check(icu.logical_cycle()==t && chip->cycle()==before+w+1);
          check(chip->vxm_unit().cycle()==vxm && e.cycle()==chip->cycle());
          if (t == stop)
            check(e.transport_committed_segments(40,90,rx_slice,rx_bank)==w);
        }
        icu.notify_common_mem_commit(40, t == stop ? 102 : 101);
      }
      chip->tick({});
      check(!chip->compute_frozen() && icu.logical_cycle()==t+1);
    } catch (const std::logic_error &ex) {
      if (consume && t==arrival &&
          std::string(ex.what()).find("missing external stream pair")!=std::string::npos)
        return;
      std::cerr << "dual MXM edge " << t << " expected " << arrival << '\n';
      throw;
    }
    for (unsigned sl=0; sl<sls; ++sl) {
      const auto &out = chip->vxm_unit().tile_output(sl);
      for (unsigned unit=0; unit<2; ++unit) {
        const auto &mx = chip->mxm_unit(unit).core().output().result;
        check(bool(mx[sl].values) == (t-result-sl<rows));
      }
      for (unsigned s : {8u,9u,12u,13u})
        check(out.consume[s] == (t-arrival-sl<rows));
      check(out.valid[0] == (t-arrival-sl-1<rows));
      check(out.done == (t==arrival+rows+sl));
    }
  }
  check(!consume && icu.program_queues_done() && chip->vxm_unit().idle());
  if (freeze) {
    check(icu.common_barrier_wait_cycles()==sls+6);
    for (unsigned sl=0; sl<sls; ++sl)
      for (unsigned l=0; l<lanes; ++l)
        check(e.sram_lane_byte(rx_slice,rx_bank,sl,30,l)==41+sl+l);
  }
  for (unsigned r = 0; r < rows; ++r)
    for (unsigned sl = 0; sl < sls; ++sl)
      for (unsigned l = 0; l < lanes; ++l) {
        const unsigned k = sl * lanes + l;
        const unsigned a = activation(r,k), b = a + (k < width-split ? 256 : 128);
        const unsigned expected = rtl::fp::bf16(rtl::fp::add(b<<16,(a<<16)^0x80000000u),true);
        for (unsigned j=0; j<2; ++j) {
          if (r < tapped) {
            check(e.sram_lane_byte(tap_slice+j,1,sl,r,l) == std::uint8_t(a>>(8*j)));
            check(e.sram_lane_byte(tap_slice+j,0,sl,r,l) == std::uint8_t(b>>(8*j)));
          }
          check(w.sram_lane_byte(dst_slice+j,0,sl,r,l) == std::uint8_t(expected>>(8*j)));
        }
      }
  std::cout << "Dual MXM rows=" << rows << " compute=" << compute << " core=" << result
            << " NVX2 input=" << arrival << " output=" << arrival+1 << '\n';
}
int main() {
  test_dual_mxm(false);
  if constexpr (hw::kCommonBarrierCapacity >= 3) test_dual_mxm(false, true);
  test_dual_mxm(true);
  test_fabric(8,8,false);
  test_fabric(320,1,true);
  test_fabric(8,8,false,true);
  test_fabric(320,1,true,true);
  auto v = std::make_unique<VxmSlice>();
  test_wrap(*v, 320);
  test_wrap(*v, 1);
  test_wrap(*v, 320, true);
  test_wrap(*v, 1, true);
  test_special(*v, 8, 5);
  test_special(*v, 1, 320);
  test_special(*v, 3, 11);
#ifdef FTLPU_EXPERIMENTAL_VXM_ALL_SPECIAL
  test_all_special(*v);
#elif defined(FTLPU_EXPERIMENTAL_VXM_DUAL_LUT)
  test_dual_lut(*v);
#endif
  v->issue_native(wrapped(1));
  try {
    for (int i = 0; i < 4; ++i)
      v->tick();
  } catch (const std::logic_error &) {
    v->reset();
    check(v->command_ready());
    std::cout << "VXM column datapath passed\n";
    return 0;
  }
  throw std::logic_error("missing SR accepted");
}
