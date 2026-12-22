#include "ftlpu/system/tsp_slice_system.hpp"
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
                  {S::Stream, 0, F::Bf16, 0, 16}, F::Bf16, true, 19, 0};
  p.columns[1] = {true, O::Multiply, {S::Column, 0, F::Bf16},
                  {S::Column, 0, F::Bf16}, F::Bf16, true, 20, 4};
  return c;
}

// One physical stream capture, three consumers. The output of column 0
// is both emitted and read twice by column 1. No loop or input reload.
static void test_wrap(VxmSlice &v, unsigned rows) {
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
    v.prepare_cycle();
    for (unsigned sl = 0; sl < VxmSlice::kTileCount; ++sl) {
      const auto &request = v.required_streams_at(sl);
      const unsigned r = t - sl - 2;
      check(bool(request) == (r < rows));
      if (request) {
        check((*request)[0] && (*request)[1]);
        VxmSlice::StreamMatrix m{};
        for (unsigned l = 0; l < VxmSlice::kLanes; ++l) {
          const auto word = x(sl, r, l);
          m[l][0] = std::uint8_t(word);
          m[l][1] = std::uint8_t(word >> 8);
        }
        v.set_stream_inputs(sl, m);
      }
    }
    v.tick(&log, 0);
    for (unsigned sl = 0; sl < VxmSlice::kTileCount; ++sl) {
      const unsigned edge = t - sl;
      const auto &o = v.tile_output(sl);
      check(o.done == (edge == last));
      check(o.consume[0] == (edge - 2 < rows));
      unsigned mask = 0;
      for (unsigned s : {0u, 1u, 15u})
        if (edge - c.columns->columns[s].issue < rows)
          mask |= 1u << s;
      check(v.issued_stages(sl) == mask && v.arithmetic_stages(sl) == mask);
      check(o.valid[0] == (edge - 19 < rows) && o.valid[8] == (edge - 21 < rows));
      for (auto &out : v.outputs_at(sl)) {
        check(out.stream == 0 || out.stream == 8);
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
static void test_fabric(unsigned rows, unsigned interval, bool use_exp) {
  auto chip = std::make_unique<TspSliceSystem>();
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
                  {S::Stream, 1, F::Bf16, 0, 16}, F::Bf16, true, 53, 0};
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
    const unsigned at = read ? 35 - s / 4 : (use_exp ? 62 : 54) + s / 4;
    icu.enqueue_mem_macro(q, {at, 1, 1, 1, rows, interval, 1,
                              IcuInductionTarget::MemAddress},
        read ? MemInstruction::Read(0, StreamId::West(i))
             : MemInstruction::Write(0, StreamId::East(i - 4)));
  }
  icu.prime_raw_macro_frontends();
  for (unsigned i = 0; i < 80 + hw::kTileRows + rows * interval; ++i)
    chip->tick({});
  check(chip->vxm_unit().idle() && icu.program_queues_done());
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
int main() {
  test_fabric(8,8,false);
  test_fabric(320,1,true);
  auto v = std::make_unique<VxmSlice>();
  test_wrap(*v, 320);
  test_wrap(*v, 1);
  test_special(*v, 8, 5);
  test_special(*v, 1, 320);
  test_special(*v, 3, 11);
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
