#include "ftlpu/vxm/program.hpp"
#include "ftlpu/cmodel.hpp"
#include "ftlpu/vxm/column_vector.hpp"
#include <random>

#include <bit>
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace {
using namespace ftlpu;
using namespace ftlpu::rtl;

void check(bool ok, const char *message) {
  if (!ok)
    throw std::runtime_error(message);
}

template <class F> void reject(F f) {
  try {
    f();
  } catch (const std::logic_error &) {
    return;
  }
  throw std::runtime_error("invalid VXM request accepted");
}

static void group_vector_math() {
  using namespace ftlpu::rtl;
  using O = VxmOperation;
  using F = Format;
  VxmTile::Vector a{}, b{}, out{};
  // Cover both signs, signaling and quiet NaNs, cancellations and all BF16
  // widening inputs. Scalar bit routines are independent of the host fenv.
  constexpr std::uint32_t edge[] = {0, 0x80000000, 1, 0x80000001, 0x007fffff, 0x00800000,
      0x3f800000, 0xbf800000, 0x7f800000, 0xff800000, 0x7f812345, 0xffabffff, 0xffc00001,
      0x7f7fffff, 0xff7fffff, 0x007f8000, 0x807f8000, 0x3f808000, 0x3f818000, 0x80800001};
  std::mt19937 rng(913);
  const auto run = [&](unsigned trials) {
    for (unsigned t=0; t<trials; ++t) {
      for (unsigned i=0; i<a.size(); ++i) {
        const auto n = t * a.size() + i;
        a[i] = n < std::size(edge)*std::size(edge) ? edge[n % std::size(edge)] : rng();
        b[i] = n < std::size(edge)*std::size(edge) ? edge[n / std::size(edge)] : rng();
        if (t%47 == 5) b[i] = a[i] ^ 0x80000000u;
      }
      for (auto op : {O::Bypass, O::Negate, O::Add, O::Subtract, O::Multiply, O::Max}) {
        vxmath::basic_lanes(out, op, a, b);
        for (unsigned i=0; i<a.size(); ++i)
          check(out[i] == vxmath::basic(op, F::Fp32, a[i], b[i]), "NVX3 host vector and scalar paths diverged");
      }
      out = a;
      vxmath::convert_lanes(out, F::Fp32, F::Bf16);
      for (unsigned i=0; i<a.size(); ++i) {
        check(out[i] == vxmath::convert(true, F::Fp32, F::Bf16, a[i]).bits, "NVX3 host vector and scalar paths diverged");
        a[i] = 0xa5000000u | std::uint32_t(t*a.size()+i);
      }
      out = a;
      vxmath::convert_lanes(out, F::Bf16, F::Fp32);
      for (unsigned i=0; i<a.size(); ++i)
        check(out[i] == vxmath::convert(true, F::Bf16, F::Fp32, a[i]).bits, "NVX3 host vector and scalar paths diverged");
    }
  };
  run(8192);
#ifdef FTLPU_X86_DOT
  const auto before = _mm_getcsr();
  for (const unsigned control : {0u, 0x2000u, 0x4000u, 0x6000u, 0x8000u, 0x0040u, 0x8040u}) {
    _mm_setcsr((before & ~0xe040u) | control);
    run(512);
    check(_mm_getcsr() == ((before & ~0xe040u) | control), "NVX3 host vector and scalar paths diverged");
  }
  _mm_setcsr(before);
#endif
}

void ready_result_is_live() {
  constexpr unsigned latency = vxm_operation_cycles(VxmOperation::Multiply);
  VxmAlu alu(0);
  LaneLuts tables{};
  VxmAlu::Request r{VxmOperation::Multiply, Format::Fp32, 0x3f800000, 0x40000000, 19};
  for (int i = 0; i < 32; ++i)
    check(!alu.has_result_in_flight() && !alu.tick({}, tables), "idle ALU produced data");
  const auto immediate = alu.tick(r, tables);
  if (latency == 1) {
    check(immediate && !alu.has_result_in_flight(), "single-edge result missing");
    return;
  }
  check(!immediate, "early result");
  for (unsigned edge = 2; edge < latency; ++edge)
    check(alu.has_result_in_flight() && !alu.tick({}, tables), "lost multiply");
  check(alu.ready() && alu.has_result_in_flight(), "ready stage still owes a result");
  auto y = alu.tick({}, tables);
  check(y && y->bits == 0x40000000 && y->tag == 19 && !alu.has_result_in_flight(),
        "wrong retirement or tag");
  alu.tick(r, tables);
  alu.reset();
  check(!alu.has_result_in_flight() && !alu.tick({}, tables), "reset retained ALU result");
}

void log_latency(unsigned stage, Format format) {
  const auto op = VxmLocal::decode(stage, 1, 0x26).operation;
  check(op == VxmOperation::Log, "Log opcode");
  LaneLuts tables{};
  VxmAlu alu(stage);
  const auto run = [&](float x, bool fault = false) {
    const auto raw = vxmath::narrow(std::bit_cast<std::uint32_t>(x), format);
    VxmAlu::Request r{op, format, raw, 0, 42};
    check(alu.ready() && !alu.tick(r, tables), "Log acceptance");
    reject([&] { alu.tick(r, tables); });
    for (unsigned edge = 2; edge < 8; ++edge)
      check(!alu.ready() && !alu.tick({}, tables), "early Log result");
    const auto y = alu.tick({}, tables);
    check(y && y->tag == 42 && y->fault == fault && alu.ready(), "Log edge 8");
    check(!alu.tick({}, tables), "duplicate Log result");
    return std::bit_cast<float>(vxmath::widen(y->bits, format));
  };
  check(run(1.f) == 0.f, "Log near-one bypass");
  check(run(0.f) == -INFINITY && run(INFINITY) == INFINITY, "Log special values");
  check(std::isnan(run(-1.f)), "negative Log");
  check(std::isnan(run(1.5f, true)), "missing Log LUT");

  // At 1.5 the interpolating residual vanishes. Only row 32 in bank 3
  // contributes. Changing its base must change the result on every stage.
  auto &log = tables[3];
  log.configured = true;
  if (format == Format::Fp32) {
    // Smallest positive FP32 normalizes to 1 * 2^-149 and addresses row zero.
    const float smallest = std::bit_cast<float>(std::uint32_t{1});
    check(std::bit_cast<std::uint32_t>(run(smallest)) == 0xc2ce8ed0, "Log FP32 subnormal");
  }
  log.row[32] = std::uint64_t{1} << (28 + 22 - 2);
  check(run(1.5f) == .25f, "Log ignored programmed Q28 coefficient");
  log.row[32] = std::uint64_t{1} << (28 + 22 - 1);
  check(run(1.5f) == .5f, "Log stale coefficient");
}

// Exercise all legal heads directly on the native tile, independent of SXM.
// The head adds two inputs and subsequent stages forward the result.
void concurrent_chains(Format format, unsigned chain) {
  const unsigned length = 2u << chain;
  VxmTile tile, timing, segments;
  const auto step = [&](const VxmTile::Input &input) -> const VxmTile::Output & {
    const auto &a = tile.tick(input);
    const auto &b = timing.tick(input, true);
    std::uint32_t valid = 0;
    for (unsigned s = 0; s < 32; ++s)
      if (std::ranges::all_of(input.stream[s], [](auto x) { return x.has_value(); }))
        valid |= 1u << s;
    auto edge = input;
    edge.stream = {};
    const auto &c = segments.tick_segments(edge, valid & segments.required_mask());
    check(a.done == c.done && a.fault == c.fault && a.execute_ready == c.execute_ready &&
          a.configure_ready == c.configure_ready && a.consume == c.consume && a.valid == c.valid &&
          a.issued_stages == c.issued_stages && a.arithmetic_stages == c.arithmetic_stages &&
          tile.idle() == segments.idle() && tile.required_mask() == segments.required_mask(),
          "VXM segment handshake mismatch");
    check(a.done == b.done && a.fault == b.fault &&
          a.configure_ready == b.configure_ready && a.execute_ready == b.execute_ready &&
          a.issued_stages == b.issued_stages && a.arithmetic_stages == b.arithmetic_stages &&
          a.valid == b.valid && a.consume == b.consume && tile.idle() == timing.idle() &&
          tile.required_streams() == timing.required_streams(), "Fast VXM edge mismatch");
    for (unsigned s = 0; s < 16; ++s)
      check(bool(a.tail[s]) == bool(b.tail[s]), "Fast VXM tail mismatch");
    return a;
  };
  VxmTile::Input in;
  auto &cfg = in.configure.emplace();
  cfg.global.chain = chain;
  cfg.global.compute = cfg.global.lhs = cfg.global.rhs = format;
  cfg.global.lhs_bits = cfg.global.rhs_bits = format == Format::Fp32;
  cfg.active.fill(true);
  for (unsigned h = 0; h < 8; h += length)
    cfg.words[h] = unsigned(VxmOperation::Add);
  check(!step(in).fault && step({}).execute_ready, "pair config");
  in = {};
  in.execute = true;
  check(!step(in).fault, "pair launch");
  const auto raw = [format](float x) {
    return vxmath::narrow(std::bit_cast<std::uint32_t>(x), format);
  };
  const unsigned beats = format == Format::Fp32 ? 2 : 1;
  for (unsigned beat = 0; beat < beats; ++beat) {
    in = {};
    for (unsigned s = 0; s < 32; ++s)
      for (unsigned l = 0; l < VxmTile::kLanes; ++l) {
        const float x = 1 + s / 2 + l;
        in.stream[s][l] = std::uint8_t(raw(x) >> (16 * beat + 8 * (s % 2)));
      }
    const auto &out = step(in);
    check(!out.fault, "chain input fault");
    for (unsigned s = 0; s < 32; ++s)
      check(out.consume[s] == (s % (2 * length) < 4), "wrong chain input stream");
  }
  unsigned seen = 0, done = 0;
  for (unsigned c = 0; c < 16 * length && !tile.idle(); ++c) {
    const auto &out = step({});
    check(!out.fault, "pair evaluation fault");
    done += out.done;
    const bool emitting = out.valid[length - 2];
    for (unsigned s = 0; s < 16; ++s) {
      check(out.valid[s] == (emitting && s % length >= length - 2), "wrong chain output stream");
      if (!out.valid[s])
        continue;
      check(seen < beats, "duplicate pair output");
      for (unsigned l = 0; l < VxmTile::kLanes; ++l) {
        const auto sum = raw(3 + 2 * (s / length) * length + 2 * l);
        check(out.bytes[s][l] == std::uint8_t(sum >> (16 * seen + 8 * (s % 2))),
              "aliased chain or wrong byte order");
      }
    }
    seen += emitting;
  }
  check(seen == beats && done == 1 && tile.idle(), "pair drain");
}

// Incomplete first beat, two resident phases and stalled FP32 output.
// The accumulator is not visible until the edge after writeback.
void timed_accumulator() {
  VxmTile full, fast, segments;
  unsigned count = 0, done = 0;
  for (unsigned edge = 0; edge < 48; ++edge) {
    VxmTile::Input in;
    if (edge == 0) {
      auto &c = in.configure.emplace();
      c.global.compute = Format::Fp32;
      c.active[0] = c.active[1] = true;
      c.words[0] = unsigned(VxmOperation::Multiply);
      c.words[1] = unsigned(VxmOperation::Add) | (3u << 3);
    }
    if (edge == 2 || edge == 13) {
      in.execute = true;
      in.phase = {edge == 2, edge == 13, true, true, false};
    }
    for (auto &stream : in.stream) stream.fill(0);
    if (edge == 3) in.stream[1][0].reset();
    in.output_ready.fill(edge >= 24);
    const auto &a = full.tick(in);
    const auto &b = fast.tick(in, true);
    const auto &c = segments.tick_segments(in, segments.required_mask() & (edge == 3 ? ~2u : ~0u));
    check(a.consume == c.consume && a.valid == c.valid && a.done == c.done &&
          a.arithmetic_stages == c.arithmetic_stages && !c.fault, "partial segment or stall mismatch");
    check(!a.fault && !b.fault && a.done == b.done && a.consume == b.consume &&
          a.valid == b.valid && a.execute_ready == b.execute_ready &&
          a.issued_stages == b.issued_stages && full.idle() == fast.idle(),
          "Fast VXM accumulator or output stall mismatch");
    count += std::popcount(a.arithmetic_stages);
    done += a.done;
  }
  check(count == 8 && done == 1 && full.idle(), "accumulator phases missing");
}

void timed_feedback() {
  VxmTile full, fast;
  unsigned done = 0, emissions = 0;
  for (unsigned edge = 0; edge < 36; ++edge) {
    VxmTile::Input in;
    if (edge == 0 || edge == 15) {
      auto &c = in.configure.emplace();
      c.active[0] = c.active[1] = true;
      // First pair uses immediates. The next pair reads retained feedback.
      c.words[0] = edge == 0 ? 0x28 : 0x30;
    }
    if (edge == 2 || edge == 17) {
      in.execute = true;
      in.phase.output = edge == 17;
    }
    if (edge != 3) in.immediate[0] = 0;
    const auto &a = full.tick(in);
    const auto &b = fast.tick(in, true);
    check(!a.fault && !b.fault && a.done == b.done && a.valid == b.valid &&
          a.issued_stages == b.issued_stages && a.execute_ready == b.execute_ready &&
          full.idle() == fast.idle(), "Fast VXM feedback mismatch");
    done += a.done;
    emissions += a.valid[0];
  }
  check(done == 2 && emissions == 1 && fast.idle(), "feedback lost at configuration");
  fast.reset();
  fast.configure_lut(0, 0, 0, 0, 0x3c00);
  VxmTile::Input config;
  auto &c = config.configure.emplace();
  c.active[0] = c.active[1] = true;
  c.words[0] = 0x28;
  c.words[1] = unsigned(VxmOperation::Special0);
  fast.tick(config, true);
  fast.tick({}, true);
  VxmTile::Input launch;
  launch.execute = true;
  fast.tick(launch, true);
  VxmTile::Input op;
  op.immediate[0] = 0;
  unsigned launches = 0;
  for (unsigned edge = 0; edge < 16; ++edge) {
    const auto &out = fast.tick(op, true);
    check(!out.fault, "independent NVX3 LUT issue");
    if (out.sfu) {
      check(out.sfu == 0x11 && !out.arithmetic_stages, "SFU issue must not consume ALU slots");
      ++launches;
    }
  }
  check(launches == 1 && fast.idle(), "mirrored SFUs did not drain");
}

template<class Word = MemPort::Word>
void native_ports() {
  CModel model;
  static_assert(VxmTile::kLanes == Config::lanes);
  const auto last = hw::kTileRows - 1;
  check(model.vxm(last).idle(), "last VXM superlane not idle");
  Word value{};
  if constexpr (std::is_integral_v<Word>)
    value = 0x8e77665544332211ull;
  else
    for (unsigned l = 0; l < value.size(); ++l) value[l] = 1 + l;
  model.mem().initialize(last, 0, value);
  check(model.mem().memory(last, 0) == value, "truncated MEM port word");
}

void schedule() {
  VxmCommand c;
  c.resident.config.active = {true, true};
  c.resident.count = 2;
  c.resident.interval = 3;
  VxmProgram p{{{2, c, true}, {40, c, false}}};
  VxmProgramQueue q;
  q.install(p, 5);
  q.launch();
  for (unsigned edge = 0; edge <= 40; ++edge) {
    auto cmd = q.tick(true);
    check(bool(cmd) == (edge == 2 || edge == 40), "incorrect run start");
    if (cmd)
      check(cmd->resident.count == (edge == 2 ? 10u : 2u) &&
                cmd->resident.interval == 3, "incorrect repeat binding");
  }
  check(q.done(), "program did not retire");
  q.install(p);
  q.launch();
  q.tick(true);
  q.tick(true);
  reject([&] { q.tick(false); });
  p.runs[0].command.resident.count = 32;
  reject([&] { validate_vxm_program(p, 32); });
}
} // namespace

int main() try {
  for (const auto format : {Format::Fp16, Format::Bf16, Format::Fp32}) {
    for (const unsigned stage : {3, 7, 11, 15})
      log_latency(stage, format);
    for (unsigned chain = 0; chain < 3; ++chain)
      concurrent_chains(format, chain);
  }
  timed_accumulator();
  timed_feedback();
  group_vector_math();
  ready_result_is_live();
  native_ports();
  schedule();
  std::cout << "VXM native ALU, mirrored chains and program timing passed\n";
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
