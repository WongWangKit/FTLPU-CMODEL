#include "ftlpu/system/tsp_slice_system.hpp"
#include <bit>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>

using namespace ftlpu;
namespace {
using O = rtl::VxmOperation;
using F = rtl::Format;
using S = GroupSource;
using P = GroupPlacement;
using H = Hemisphere;
constexpr unsigned sls = hw::kTileRows, lanes = hw::kLanesPerTile, start = 32;
constexpr H east = H::East, west = H::West;
void check(bool ok, const std::string &msg) {
  if (!ok)
    throw std::runtime_error(msg);
}
template <class Fn> void rejects(Fn fn) {
  try {
    fn();
  } catch (const std::invalid_argument &) {
    return;
  }
  throw std::runtime_error("invalid NVX3 program accepted");
}

std::uint32_t bits(float x) { return std::bit_cast<std::uint32_t>(x); }
std::uint16_t half(float x) { return rtl::fp::fp16(bits(x), true); }
struct Case {
  std::string name;
  VxmGroupProgram p;
  unsigned rows;
  unsigned ii = 1;
};
// MAX has 44 slices per side. Its second bank has a separate queue.
constexpr unsigned out_base = hw::kMemSliceColumns >= 48 ? 32 : 0;
constexpr unsigned out_bank = out_base ? 0 : 1;
struct Port {
  H side;
  unsigned stream, edge, rows, ii;
  bool read;
  unsigned slice() const { return read ? stream : out_base + stream; }
  unsigned dispatch() const {
    return read ? edge - 1 - slice() / 4 : edge + 1 + slice() / 4;
  }
};

// Fixture for L1 binary, unary reductions, L2 SFU placement and L4 local taps.
// Independent port calendar, including SR distance and command skew.
std::vector<Port> calendar(const Case &c) {
  std::vector<Port> ports;
  const auto &p = c.p;
  auto pair = [&](H side, unsigned byte, unsigned at, bool read = true) {
    const auto n = (!read && p.reduction()) ? 1u : c.rows;
    for (unsigned i = 0; i < 2; ++i)
      ports.push_back({side, byte + i, start + at, n, c.ii, read});
  };
  if (p.wave) {
    for (unsigned g=0;g<8;++g) {
      for (H side:{west,east}) {
        const unsigned hops=side==west?g:7-g;
        pair(side,4*g,11-hops);
        pair(side,4*g+2,11-hops);
        pair(side,2*g,(side==west?22:13)+hops,false);
      }
    }
    return ports;
  }
  for (unsigned h = 0; h < 16; ++h) {
    if (!(p.heads >> h & 1))
      continue;
    unsigned g = h / 2;
    H a = (h & 1) ? east : west;
    H b = p.route == GroupRoute::CrossWest ? (a == east ? west : east) : a;
    pair(a, 4 * g, 11 - (a == west ? g : 7 - g));
    if (p.uses(S::Auxiliary))
      pair(b, 4 * g + 2, 11 - (b == west ? g : 7 - g));
    unsigned retire = 13 + (p.q[0].op == O::Multiply);
    if (p.length == 2)
      retire = 24; // one EXP and two single-cycle ALUs
    if (p.length == 4) {
      ++g;
      pair(west, 4 * g, 15 - g);
      pair(east, 4 * g + 2, 15 - (7 - g));
      retire = 19;
    }
    const H out =
        ((p.length == 1 ? h & 1 : h >= 8) ^ p.swap_output) ? east : west;
    pair(out, 2 * g,
         retire + (out == west ? g : 7 - g) +
             (p.reduction() ? (c.rows - 1) * c.ii : 0),
         false);
  }
  return ports;
}

float sample(const Case &c, H side, unsigned stream, unsigned row, unsigned sl,
             unsigned l) {
  const unsigned id = 2 * (stream / 4) + (side == east);
  const unsigned seed = 23 * id + 7 * sl + 11 * l;
  if (c.p.wave) return side==west ? 0.0f :
      float(1+(seed+row)%13)+0.501953125f;
  if (c.p.length == 4) {
    if (stream / 4 % 2 == 0)
      return side == west ? 2048.f : 1.f;
    return side == west ? 2048.f : float(3 + (seed + row) % 29);
  }
  if (c.p.length == 2)
    return 0;
  if (c.p.reduction()) {
    if (c.p.q[0].op == O::Max)
      return -float(1 + seed % 29 + (row * 17 + seed) % 47);
    // A half accumulator starting at 2048 loses successive unit increments.
    return row == 0 ? 2048.f + float(2 * seed)
                    : float(1 + ((row * 13 + seed) % 31 == 0 ? 2 : 0));
  }
  return float(1 +
               (seed + row * (stream & 2 ? 7 : 13) + (stream & 2) * 5) % 31);
}
std::uint16_t reference(const Case &c, H dest, unsigned stream, unsigned row,
                        unsigned sl, unsigned l, const rtl::VxmTile &tile) {
  const auto &p = c.p;
  const unsigned g = stream / 2;
  if (p.wave) {
    if (dest==east)
      return std::uint16_t(rtl::vxmath::narrow(bits(-sample(c,east,4*g,row,sl,l)),F::Bf16));
    bool fault=false;
    auto y=rtl::VxmArithmetic::exp(F::Fp32,bits(0.f),tile.lane_luts(l)[0],fault);
    check(!fault,"wave EXP reference");
    return std::uint16_t(rtl::vxmath::narrow(y,F::Bf16));
  }
  if (p.length == 4)
    return half(sample(c, east, 4 * g + 2, row, sl, l) - 1.f);
  if (p.length == 2) {
    bool fault = false;
    const auto exp = [&](float x) {
      auto y = rtl::VxmArithmetic::exp(F::Fp32, bits(x), tile.lane_luts(l)[0],
                                       fault);
      check(!fault, "EXP reference");
      return std::bit_cast<float>(y);
    };
    switch (p.sf[0].position) {
    case P::Before:
      return half(-(exp(0) + 1));
    case P::Between:
      return half(-exp(1));
    case P::After:
      return half(exp(-1));
    default:
      throw std::logic_error("SFU fixture");
    }
  }
  const auto other = [](H s) { return s == east ? west : east; };
  H a = p.swap_output ? other(dest) : dest;
  H b = p.route == GroupRoute::CrossWest ? other(a) : a;
  auto x = sample(c, a, 4 * g, row, sl, l);
  if (p.reduction()) {
    for (unsigned r = 1; r < c.rows; ++r) {
      const auto y = sample(c, a, 4 * g, r, sl, l);
      x = p.q[0].op == O::Max ? std::max(x, y) : x + y;
    }
    return half(x);
  }
  const auto y = sample(c, b, 4 * g + 2, row, sl, l);
  return half(p.q[0].op == O::Multiply ? x * y : x + y);
}

struct Edge {
  unsigned read{}, write{}, east_in{}, west_in{}, east_out{}, west_out{},
      basic{}, sfu{}, fb{}, fwd{};
  bool operator==(const Edge &) const = default;
};
using Trace = std::vector<std::array<Edge, sls>>;
enum class Fault { None, Missing, Collision };
Trace run(const Case &c, bool fast = false, Fault fault = Fault::None) {
  auto chip = std::make_unique<TspSliceSystem>();
  if (fast)
    chip->enable_fast_timing();
  auto &icu = chip->icu();
  auto &v = chip->vxm_unit();
  const auto prefix = c.name + (fast                        ? "-fast"
                                : fault == Fault::Missing   ? "-missing"
                                : fault == Fault::Collision ? "-collision"
                                                            : "");
  std::ofstream image(prefix + "-icu.csv");
  image << "storage,queue,word,le32_0,le32_1,le32_2\n";
  auto load = [&](ProgramImage im, const std::vector<std::uint32_t> &data) {
    im.byte_count = data.size() * 4;
    icu.validate_program_image(im);
    std::vector<std::uint8_t> bytes;
    for (auto word : data)
      for (unsigned n = 0; n < 4; ++n)
        bytes.push_back(std::uint8_t(word >> (n * 8)));
    for (unsigned i = 0; i < im.word_count(); ++i)
      icu.write_program_word(im, i, bytes.data() + i * im.word_bytes());
    icu.seal_program_image(im);
    const auto committed = icu.read_program_image(im);
    check(committed == bytes, "ICU image readback");
    for (unsigned i = 0; i < im.word_count(); ++i) {
      image << (im.storage == ProgramStorage::Imem ? "MEM" : "NVX3") << ','
            << im.queue_index << ',' << i;
      for (unsigned j = 0; j < im.word_bytes(); j += 4)
        image << ',' << data[(i * im.word_bytes() + j) / 4];
      image << '\n';
    }
  };
  VxmCommand cmd;
  cmd.groups = c.p;
  cmd.resident.count = c.rows;
  cmd.resident.interval = c.ii;
  if (c.p.length == 2 || c.p.wave)
    v.configure_native_lut(0, 0, 1u << 25);
  const auto program = encode_vxm_program_image({{{start, cmd, false}}});
  check(decode_vxm_program_image(program).first.runs.at(0).command.groups ==
            cmd.groups,
        "group config round trip");
  auto ports = calendar(c);
  if (fault == Fault::Collision) {
    // An unused east stream would cross to the west on the same edge
    // as the final G1 SUM. A dropped bypass must fail the program.
    ports.push_back({east, 2, start + 14 + c.rows - 1, 1, 1, true});
  }
  unsigned end = 0;
  for (const auto &port : ports) {
    const auto [side, s, edge, rows, ii, read] = port;
    if (fault == Fault::Missing && side == east && read && s == 31)
      continue;
    const auto slice = port.slice();
    auto &mem = chip->mem_array(side);
    if (read && !fast)
      for (unsigned r = 0; r < rows; ++r)
        for (unsigned t = 0; t < sls; ++t)
          for (unsigned l = 0; l < lanes; ++l)
            mem.set_sram_lane_byte(
                slice, 0, t, r, l,
                c.p.wave ? std::uint8_t(bits(sample(c,side,s & ~3u,r,t,l))>>(8*(s&3))) :
                std::uint8_t(half(sample(c, side, s & ~1u, r, t, l)) >>
                             (8 * (s & 1))));
    const std::array<MemMacro, 1> ops{
        {{{port.dispatch(), rows, ii, 1, 1, 1, 0,
           IcuInductionTarget::MemAddress},
          read ? MemInstruction::Read(0, StreamId::West(s))
               : MemInstruction::Write(0, StreamId::East(s))}}};
    std::vector<std::uint32_t> words;
    for (const auto &w : encode_mem_macro_image(ops))
      words.insert(words.end(), w.lanes.begin(), w.lanes.end());
    const auto q =
        InstructionControlUnit::mem_queue(side, slice, read ? 0 : out_bank);
    load({0, IcuMacroQueueKind::Mem, q, 0, IcuQueueMode::Macro}, words);
    end = std::max(end, port.dispatch() + (rows - 1) * ii + sls);
  }
  load({0, IcuMacroQueueKind::Vxm, 0, 0, IcuQueueMode::Native,
        ProgramStorage::NativeVxm},
       program);
  const auto prefetch = icu.prime_raw_macro_frontends();
  chip->start_unit_activity();
  TspSliceSystem::LogSinks sinks{};
  sinks.capture_mem_trace = true;
  Trace trace(end);
  std::ofstream csv(prefix + "-pipeline.csv");
  csv << "cycle,sl,mem_reads,mem_writes,e_in_mask,w_in_mask,e_out_mask,w_out_"
         "mask,alu_mask,sfu_mask,feedback_mask,fp32_link_mask\n";
  unsigned full = 0, overlap = 0, read_count = 0, write_count = 0,
           first_read = end, last_write = 0;
  unsigned issue_count = 0, fb_count = 0, first_issue = end, last_issue = 0,
           first_duplex = end, last_duplex = 0;
  unsigned mem_duplex = 0;
  for (unsigned cycle = 0; cycle < end; ++cycle) {
    try {
      chip->tick(sinks);
    } catch (const std::exception &e) {
      throw std::runtime_error(prefix + " cycle=" + std::to_string(cycle) +
                               " " + e.what());
    }
    auto &line = trace[cycle];
    for (H side : {east, west})
      for (auto &m : chip->mem_array(side).executed_transfers()) {
        const bool read = m.kind == decltype(m.kind)::LoadSramToStream;
        auto &edge = line[m.tile];
        ++(read ? edge.read : edge.write);
        if (read) {
          ++read_count;
          first_read = std::min(first_read, cycle);
        } else {
          ++write_count;
          last_write = cycle;
        }
        const unsigned s = unsigned(m.mem_slice) - (read ? 0 : out_base);
        auto it =
            std::find_if(ports.begin(), ports.end(), [&](const Port &port) {
              return port.read == read && port.side == side && port.stream == s;
            });
        check(it != ports.end() && m.bank == (read ? 0 : out_bank) &&
                  m.address < it->rows &&
                  cycle == it->dispatch() + m.tile + m.address * it->ii,
              "MEM physical issue/address");
      }
    for (unsigned t = 0; t < sls; ++t) {
      auto &a = line[t];
      a.east_in = v.group_inputs(t, east);
      a.west_in = v.group_inputs(t, west);
      a.basic = v.arithmetic_stages(t);
      a.sfu = v.sfu_stages(t);
      a.fb = v.feedback_stages(t);
      a.fwd = v.forwarded_groups(t);
      for (auto &o : v.outputs_at(t)) {
        auto &mask =
            v.output_stream_destination(o) == east ? a.east_out : a.west_out;
        check(o.byte_count == 2 && o.stream < 16 && !(mask & (3u << o.stream)),
              "output pair");
        mask |= 3u << o.stream;
      }
      csv << cycle << ',' << t << ',' << a.read << ',' << a.write << ','
          << a.east_in << ',' << a.west_in << ',' << a.east_out << ','
          << a.west_out << ',' << a.basic << ',' << a.sfu << ',' << a.fb << ','
          << a.fwd << '\n';
      const auto in = [&](unsigned first) {
        first += start + t;
        return cycle >= first && cycle < first + c.rows * c.ii &&
               (cycle - first) % c.ii == 0;
      };
      if (c.p.length == 1) {
        if (!t) {
          if (a.read == 64 && a.write == 32)
            ++mem_duplex;
          if (a.basic == 65535) {
            ++issue_count;
            first_issue = std::min(first_issue, cycle);
            last_issue = cycle;
          }
          if (a.fb == 65535)
            ++fb_count;
        }
        if (c.p.wave) check(a.sfu==(in(14)?255u:0u),"wave SFU gap");
        check(a.basic == (in(12) ? 0xffffu : 0), "16-chain issue gap");
        check(a.fb == ((in(12) && cycle > start + t + 12 && c.p.reduction())
                           ? 0xffffu
                           : 0),
              "16-chain feedback gap");
        if (a.east_in == UINT32_MAX && a.west_in == UINT32_MAX) {
          ++full;
          if (a.east_out == 65535 && a.west_out == 65535) {
            ++overlap;
            if (!t) {
              first_duplex = std::min(first_duplex, cycle);
              last_duplex = cycle;
            }
          }
        }
      } else if (c.p.length == 2) {
        const unsigned offset = 12 + 2 * (unsigned(c.p.sf[0].position) - 1);
        check(a.sfu == (in(offset) ? 255u : 0), "SFU issue gap");
      } else
        check(a.fwd == (in(16) ? 0x55u : 0), "FP32 link gap");
      Edge expected;
      for (const auto &port : ports) {
        if (fault == Fault::Collision && port.read && port.stream == 2)
          continue;
        if (cycle < port.edge + t || (cycle - port.edge - t) % port.ii ||
            (cycle - port.edge - t) / port.ii >= port.rows)
          continue;
        auto &mask =
            port.read
                ? (port.side == east ? expected.east_in : expected.west_in)
                : (port.side == east ? expected.east_out : expected.west_out);
        mask |= 1u << port.stream;
      }
      check(a.east_in == expected.east_in && a.west_in == expected.west_in &&
                a.east_out == expected.east_out &&
                a.west_out == expected.west_out,
            "SR port calendar cycle " + std::to_string(cycle));
    }
  }
  chip->mark_output_ready();
  check(chip->can_load_program(), "undrained chip");
  auto &busy = chip->ready_activity();
  for (auto &u : busy.arithmetic)
    check(u.cycles == c.rows, "SL0 basic occupancy");
  for (auto &u : busy.sfu)
    check(u.cycles == (c.p.length == 2 || c.p.wave ? c.rows : 0), "SL0 SFU occupancy");
  if (c.p.length == 1 && !c.p.reduction() && c.ii == 1)
    check(full == (c.rows - 7) * sls && overlap > 0 && mem_duplex > 0,
          "no bidirectional steady state");
  unsigned checked = 0, nr = 0, nw = 0;
  for (const auto &port : ports) {
    (port.read ? nr : nw) += port.rows * sls;
    if (port.read || fast || (port.stream & 1))
      continue;
    auto &mem = chip->mem_array(port.side);
    for (unsigned r = 0; r < port.rows; ++r)
      for (unsigned t = 0; t < sls; ++t)
        for (unsigned l = 0; l < lanes; ++l) {
          const auto expected =
              reference(c, port.side, port.stream, r, t, l, v.native_tile(t));
          const auto got =
              unsigned(mem.sram_lane_byte(port.slice(), out_bank, t, r, l)) |
              unsigned(mem.sram_lane_byte(port.slice() + 1, out_bank, t, r, l))
                  << 8;
          check(got == expected, "SRAM mismatch " + std::to_string(got) +
                                     " vs " + std::to_string(expected));
          ++checked;
        }
  }
  check(read_count == nr && write_count == nw, "MEM transfer count");
  std::cout << prefix << " rows=" << c.rows << " period=" << c.ii;
  if (c.p.length == 1) {
    check(issue_count == c.rows &&
              fb_count == (c.p.reduction() ? c.rows - 1 : 0),
          "SL0 issue count");
    std::cout << " issue_SL0=" << first_issue << ".." << last_issue
              << " measured_II="
              << (last_issue - first_issue) / (issue_count - 1)
              << " feedback_SL0=" << fb_count
              << " MEM64R32W_SL0=" << mem_duplex;
    if (overlap)
      std::cout << " VXM64R32W_SL0=" << first_duplex << ".." << last_duplex;
  }
  std::cout << " SL=" << sls << " lanes=" << lanes
            << " first_read=" << first_read << " last_write=" << last_write
            << " prefetch=" << prefetch << " R=" << nr << " W=" << nw
            << " full64_per_SL=" << full / sls
            << " overlap64_32_per_SL=" << overlap / sls
            << " checked=" << checked << std::endl;
  return trace;
}

// Exercise consecutive configurations on odd ALU 15. Each starting edge
// is the first legal one after the preceding final beat and SL drain.
void reconfigure() {
  auto chip = std::make_unique<TspSliceSystem>();
  auto &icu = chip->icu();
  auto &mem = chip->mem_array(east);
  auto &v = chip->vxm_unit();
  v.configure_native_lut(1, 0, 1u << 15);
  v.configure_native_lut(2, 0, 1u << 15);
  VxmProgram program;
  unsigned at = start;
  const unsigned addresses[] = {0, 2, 3};
  for (unsigned i = 0; i < 3; ++i) {
    VxmCommand cmd;
    auto &p = cmd.groups.emplace();
    p.heads = 0x8000;
    p.lhs = F::Bf16;
    p.output = i == 1 ? F::Bf16 : F::Fp32;
    p.sf[0] = {P::After, GroupFunction(i + 1)};
    const unsigned n = i == 0 ? 4 : 1;
    cmd.resident.count = n;
    if (!i)
      p.q[0] = {O::Add, S::Accumulator};
    program.runs.push_back({at, cmd});
    const unsigned beats = i == 1 ? 1 : 2;
    const unsigned input = i == 1 ? 0x4080 : 0x3f80;
    for (unsigned b = 0; b < 2; ++b) {
      for (unsigned t = 0; t < sls; ++t)
        for (unsigned l = 0; l < lanes; ++l) {
          for (unsigned r = 0; r < n; ++r)
            mem.set_sram_lane_byte(b, 0, t, 4 * i + r, l,
                                   std::uint8_t(input >> (8 * b)));
          for (unsigned r = 0; r < beats; ++r)
            mem.set_sram_lane_byte(2 + b, 0, t, addresses[i] + r, l, 0xa5);
        }
      icu.enqueue_mem_macro(
          InstructionControlUnit::mem_queue(east, b, 0),
          {at + 10, n, 1, 1, 1, 1, 0, IcuInductionTarget::MemAddress},
          MemInstruction::Read(4 * i, StreamId::West(28 + b)));
      icu.enqueue_mem_macro(
          InstructionControlUnit::mem_queue(east, 2 + b, 0),
          {at + 22 + n, beats, 1, 1, 1, 1, 0, IcuInductionTarget::MemAddress},
          MemInstruction::Write(addresses[i], StreamId::East(14 + b)));
    }
    at += 22 + (n - 1) + (beats - 1) + sls + 1;
  }
  icu.native_vxm_iq().install_image(encode_vxm_program_image(program));
  icu.launch_vxm_program();
  icu.prime_raw_macro_frontends();
  for (unsigned i = 0; i < at + 2; ++i)
    chip->tick({});
  check(chip->can_load_program(), "command switch drain");
  // 1 / sum(1,1,1,1) in FP32, rsqrt(4) in BF16, log(1) in FP32.
  constexpr unsigned expected[] = {0, 0x3e80, 0x3f00, 0, 0};
  for (unsigned r = 0; r < 5; ++r)
    for (unsigned t = 0; t < sls; ++t)
      for (unsigned l = 0; l < lanes; ++l) {
        const auto got = unsigned(mem.sram_lane_byte(2, 0, t, r, l)) |
                         unsigned(mem.sram_lane_byte(3, 0, t, r, l)) << 8;
        check(got == expected[r],
              "SFU switch output beat " + std::to_string(r));
      }
}
void validation() {
  VxmCommand cmd;
  auto &p = cmd.groups.emplace();
  p.q[0] = {O::Add, S::Auxiliary};
  auto wire = encode_vxm_program_image({{{0, cmd}}});
  for (unsigned i = 0; i < wire.size(); ++i)
    rejects(
        [&] { decode_vxm_program_image({wire.begin(), wire.begin() + i}); });
  for (unsigned i : {4, 5, 6, 7}) {
    auto copy = wire;
    copy[i] |= 0x80000000;
    rejects([&] { decode_vxm_program_image(copy); });
  }
  wire[4] |= 3;
  rejects([&] { decode_vxm_program_image(wire); });
  auto invalid = [&] { rejects([&] { validate_vxm_command(cmd); }); };
  cmd.resident.count = 1024;
  invalid();
  cmd.resident.count = 8;
  cmd.resident.output_each = true;
  invalid();
  cmd.resident.output_each = false;
  p.output = F::Fp32;
  invalid();
  p.output = F::Fp16;
  p.sf[0] = {P::Before};
  invalid();
  p.sf[0] = {};
  p.length = 2;
  invalid();
  p.heads = 0x5555;
  p.q[0] = {O::Multiply, S::Accumulator};
  invalid();
  p.q[0] = {O::Max, S::Accumulator};
  p.q[1] = {O::Add, S::Accumulator};
  invalid();
  p.q[1] = {O::Add, S::LocalA};
  invalid();
  p.q[1] = {};
  p.q[0] = {O::Add, S::Immediate, bits(1.f)};
  auto next = VxmGroupTiming::last(p, 8, 1) + sls + 1;
  VxmProgram image{{{0, cmd}, {next, cmd}}};
  VxmProgram oversized;
  for (unsigned i = 0; i < kVxmProgramMaxRuns; ++i)
    oversized.runs.push_back({i * next, cmd});
  rejects([&] { validate_vxm_program(oversized); });
  auto raw = encode_vxm_program_image(image);
  check(decode_vxm_program_image(raw).first.runs.back().command.groups == p,
        "immediate");
  image.runs[1].start--;
  rejects([&] { validate_vxm_program(image); });
  image.runs[1].command.groups.reset();
  rejects([&] { validate_vxm_program(image); });
  rejects([&] { validate_vxm_program({{{0, cmd, true}}}, 33); });
  cmd.resident.count = 33;
  rejects([&] { validate_vxm_program({{{0, cmd, true}}}, 32); });
}

void compare(const Case &c) {
  const auto full = run(c);
  check(full == run(c, true), "Full/Fast divergence " + c.name);
}
} // namespace
int main() {
  try {
    validation();
    reconfigure();
    Case wave{"wave",{},96};
    auto &w=wave.p.wave.emplace();
    using A=WaveSource;
    for (unsigned g=0;g<8;++g) {
      w.slots[2*g]={true,1,12,{A::Fp32,16+2*g},{A::Literal,0,bits(0.f)},true};
      w.slots[2*g+1]={true,4,12,{A::Fp32,2*g},{},true,true,g};
      w.slots[16+g]={true,6,14,{A::Result,2*g},{},true,true,8+g};
    }
    compare(wave);
    VxmCommand cmd;
    cmd.groups=wave.p;
    cmd.resident.count=wave.rows;
    auto image=encode_vxm_program_image({{{0,cmd,false},{512,cmd,false}}});
    check(image.back()==0x80000000u && decode_vxm_program_image(image).first.runs.size()==2,
          "wave template reuse");
    image.back()++;
    rejects([&]{decode_vxm_program_image(image);});
    rejects([&]{auto bad=w; bad.slots[16].issue++; bad.validate(96,1);});
    rejects([&]{auto bad=w; bad.slots[3].lhs.index=0; bad.validate(96,1);});
    rejects([&]{auto bad=w; bad.slots[16].opcode=3; bad.validate(96,1);});
    rejects([&]{auto bad=w; bad.slots[1].destination=1; bad.validate(96,1);});
    Case add{"add", {}, 96};
    add.p.q[0] = {O::Add, S::Auxiliary};
    compare(add);
    Case mul{"mul", {}, 96};
    mul.p.q[0] = {O::Multiply, S::Auxiliary};
    mul.p.route = GroupRoute::CrossWest;
    mul.p.swap_output = true;
    compare(mul);
    Case sum{"sum", {}, 832};
    sum.p.q[0] = {O::Add, S::Accumulator};
    compare(sum);
    Case max{"max", {}, 96};
    max.p.q[0] = {O::Max, S::Accumulator};
    compare(max);
    for (auto pos : {P::Before, P::Between, P::After}) {
      Case sf{"exp" + std::to_string(unsigned(pos)), {}, 24};
      sf.p.length = 2;
      sf.p.heads = 0x5555;
      sf.p.q[0] = {O::Add, S::Immediate, bits(1.f)};
      sf.p.q[1] = {O::Negate};
      sf.p.sf[0] = {pos, GroupFunction::Exp};
      compare(sf);
    }
    Case l4{"forward", {}, 32};
    l4.p.length = 4;
    l4.p.heads = 0x1111;
    l4.p.route = GroupRoute::CrossWest;
    l4.p.q = {{{O::Add, S::Auxiliary},
               {O::Negate},
               {O::Add, S::LocalA},
               {O::Add, S::LocalB}}};
    compare(l4);
    Case spaced{"interval3", add.p, 8, 3};
    compare(spaced);
    for (auto fault : {Fault::Missing, Fault::Collision}) {
      const auto message = fault == Fault::Missing
                               ? "missing scheduled input"
                               : "conflicts with passive bridge";
      try {
        run(fault == Fault::Missing ? add : max, false, fault);
        throw std::runtime_error("invalid SR accepted");
      } catch (const std::runtime_error &e) {
        check(std::string(e.what()).find(message) != std::string::npos,
              e.what());
      }
    }
  } catch (const std::exception &e) {
    std::cerr << e.what() << std::endl;
    return 1;
  }
}
