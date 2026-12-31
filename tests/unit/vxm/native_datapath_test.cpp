#include "ftlpu/vxm/program.hpp"
#include "ftlpu/cmodel.hpp"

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

void log_latency(unsigned stage, Format format) {
  const auto op = VxmLocal::decode(stage, 1, 0x26).operation;
  check(op == VxmOperation::Log, "Log opcode");
  LaneLuts tables{};
  VxmAlu alu(stage);
  const auto run = [&](float x, bool fault = false) {
    const auto raw = vxmath::narrow(std::bit_cast<std::uint32_t>(x), format);
    VxmAlu::Request r{op, format, raw, 0, 42};
    check(alu.ready() && !alu.tick(r, tables), "Log acceptance");
    for (unsigned edge = 2; edge < 8; ++edge)
      check(alu.ready() && !alu.tick({}, tables), "early Log result");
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

// Tags and faults must advance with bubbles, including across ring wrap.
void log_burst() {
  VxmAlu alu(3);
  LaneLuts luts{};
  using Request = VxmAlu::Request;
  constexpr unsigned n = 29;
  const auto input = [](unsigned i) { return i % 7 != 3; };
  for (unsigned i = 0; i < n + 7; ++i) {
    std::optional<Request> req;
    if (i < n && input(i))
      req = Request{VxmOperation::Log, Format::Fp32,
                    i % 2 ? 0x3f800000u : 0x3fc00000u, 0, std::uint16_t(i)};
    if (i == 1)
      reject([&] { alu.tick(Request{VxmOperation::Log, Format::Bf16}, luts); });
    check(alu.ready(), "pipelined Log refused a request");
    const auto y = alu.tick(req, luts);
    check(bool(y) == (i >= 7 && input(i - 7)), "Log bubble or latency");
    if (y)
      check(y->tag == i - 7 && y->fault == !(y->tag % 2) &&
                y->bits == (y->fault ? fp::qnan : 0),
            "Log tag, data or fault misaligned");
  }
  check(alu.idle(), "Log burst did not drain");
  alu.tick(Request{VxmOperation::Log, Format::Bf16, 0x3f80}, luts);
  alu.reset();
  for (unsigned i = 0; i < 8; ++i)
    check(!alu.tick({}, luts), "reset leaked Log result");
}

// Stall just one byte of a pair, then release it. One mirror is independent.
// Both rows and FP32 halves must survive a stall longer than the pipeline.
void backpressure(bool bf16) {
  VxmTile tile;
  VxmTile::Input init;
  auto &c = init.configure.emplace();
  c.global.compute = Format::Fp32;
  c.global.lhs = Format::Bf16;
  c.global.bf16_output = bf16;
  c.active[0] = c.active[1] = true;
  c.words[0] = 32;
  c.words[1] = 6;
  tile.configure_lut(0, 0, 1u << 25, 0, 0x3c00);
  tile.tick(init);
  constexpr unsigned count = 40;
  const unsigned beats = bf16 ? 1 : 2;
  unsigned launched = 0, consumed[2]{}, seen[2]{}, done = 0;
  bool stalled = false;
  for (unsigned cycle = 0; cycle < 200 && !done; ++cycle) {
    VxmTile::Input in;
    const auto &pre = tile.output();
    if (launched && launched < count && !pre.execute_ready)
      stalled = true;
    if (launched < count && pre.execute_ready) {
      in.execute = true;
      in.phase = {launched == 0, launched + 1 == count, false, true, true};
      ++launched;
    }
    in.immediate[0] = 0;
    in.output_ready[1] = cycle < 15 || cycle >= 43;
    if (cycle == 25)
      reject([&] { tile.configure_lut(0, 0, 0, 0, 0); });
    auto sample = [](unsigned row) { return 0x3d00u + row; };
    for (unsigned m = 0; m < 2; ++m) {
      const unsigned lo = 8 * m;
      if (pre.valid[lo] && in.output_ready[lo+1]) {
        bool fault = false;
        auto value = VxmArithmetic::exp(Format::Fp32,
            sample(seen[m]/beats) << 16, tile.lane_luts(0)[0], fault);
        if (bf16) value = fp::bf16(value, true);
        const auto half = (value >> (16*(seen[m]%beats))) & 65535;
        check(!fault && half == (pre.bytes[lo][0] | unsigned(pre.bytes[lo+1][0]) << 8),
              "stalled output skipped or duplicated a beat");
        ++seen[m];
      }
      if (consumed[m] < count)
        for (unsigned l = 0; l < VxmTile::kLanes; ++l) {
          in.stream[16*m][l] = std::uint8_t(sample(consumed[m]));
          in.stream[16*m+1][l] = 0x3d;
        }
    }
    const auto &out = tile.tick(in);
    check(!out.fault, "stall fault");
    for (unsigned m = 0; m < 2; ++m)
      consumed[m] += out.consume[16*m];
    done += out.done;
    if (launched && !done)
      check(!out.configure_ready, "early reconfiguration");
  }
  check(stalled && done == 1 && tile.idle(), "no backpressure or drain");
  for (unsigned m = 0; m < 2; ++m)
    check(consumed[m] == count && seen[m] == count*beats, "stalled beat count");
  c.global.bf16_output = false;
  c.global.compute = Format::Bf16;
  check(!tile.tick(init).fault, "post-drain precision change");
}

// Exercise all legal heads directly on the native tile, independent of SXM.
// The head adds two inputs and subsequent stages forward the result.
void concurrent_chains(Format format, unsigned chain) {
  const unsigned length = 2u << chain;
  VxmTile tile;
  VxmTile::Input in;
  auto &cfg = in.configure.emplace();
  cfg.global.chain = chain;
  cfg.global.compute = cfg.global.lhs = cfg.global.rhs = format;
  cfg.global.lhs_bits = cfg.global.rhs_bits = format == Format::Fp32;
  cfg.active.fill(true);
  for (unsigned h = 0; h < 8; h += length)
    cfg.words[h] = unsigned(VxmOperation::Add);
  check(!tile.tick(in).fault && tile.tick({}).execute_ready, "pair config");
  in = {};
  in.execute = true;
  check(!tile.tick(in).fault, "pair launch");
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
    const auto &out = tile.tick(in);
    check(!out.fault, "chain input fault");
    for (unsigned s = 0; s < 32; ++s)
      check(out.consume[s] == (s % (2 * length) < 4), "wrong chain input stream");
  }
  unsigned seen = 0, done = 0;
  for (unsigned c = 0; c < 16 * length && !tile.idle(); ++c) {
    const auto &out = tile.tick({});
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
  log_burst();
  backpressure(false);
  backpressure(true);
  native_ports();
  schedule();
  std::cout << "VXM native ALU, mirrored chains and program timing passed\n";
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
