#include "ftlpu/system/c2c_dma_system.hpp"
#include <cmath>
#include <iostream>
#include <memory>
using namespace ftlpu;
void check(bool ok, const char *message) {
  if (!ok)
    throw std::runtime_error(message);
}
template <class F> void rejects(F f) {
  try {
    f();
  } catch (const std::logic_error &) {
    return;
  }
  throw std::runtime_error("invalid VXM command accepted");
}
// Host-generated fixture coefficients; execution never calls libm.
void luts(VxmSlice &v) {
  for (unsigned i = 0; i < 64; ++i) {
    const double x = -0.5 + double(i) / 64, m = 1. + double(i) / 64;
    v.configure_native_lut(0, i, std::llround(std::exp(x) * (1ull << 25)),
                           0xb800, 0x2400);
    v.configure_native_lut(
        1, i,
        (std::uint64_t(std::llround(32768 / (m * m))) << 16) |
            std::uint64_t(std::llround(32768 / m)));
    const double n = 1. + double(i % 32) / 32, odd = i / 32 ? 2. : 1.;
    v.configure_native_lut(
        2, i,
        (std::uint64_t(
             std::llround(32768 / (2 * std::sqrt(odd) * n * std::sqrt(n))))
         << 16) |
            std::uint64_t(std::llround(32768 / std::sqrt(odd * n))));
    v.configure_native_lut(
        3, i,
        (std::uint64_t(std::llround(std::log(m) * (1ull << 28))) << 22) |
            std::uint64_t(std::llround((1ull << 21) / m)));
  }
}
VxmCommand command(unsigned function, rtl::Format format = rtl::Format::Fp32) {
  VxmCommand c;
  auto &g = c.resident.config.global;
  g.chain = function == 0 ? 0 : 1;
  g.compute = g.lhs = g.rhs = format;
  g.lhs_bits = g.rhs_bits = format == rtl::Format::Fp32;
  for (unsigned q = 0; q < (2u << g.chain); ++q)
    c.resident.config.active[q] = true;
  c.resident.config.words[0] = 1u << 5;
  c.immediate[0] = 0;
  c.resident.config.words[function == 0 ? 1 : 3] = function == 3   ? 0x26
                                                   : function == 2 ? 7
                                                                   : 6;
  return c;
}
void run_special(unsigned function, rtl::Format format, bool stagger = false) {
  auto sys = std::make_unique<TspSliceSystem>();
  auto &v = sys->vxm_unit();
  luts(v);
  auto c = command(function, format);
  VxmProgram p{{{0, c, false}}};
  sys->icu().install_vxm_program(p);
  sys->icu().launch_vxm_program();
  auto &mem = sys->mem_array(Hemisphere::East);
  const unsigned beats = format == rtl::Format::Fp32 ? 2 : 1;
  for (unsigned slice = 0; slice < 4; ++slice) {
    const unsigned stream = slice < 2 ? slice : 16 + slice - 2;
    for (unsigned beat = 0; beat < beats; ++beat)
      for (unsigned t = 0; t < hw::kTileRows; ++t)
        for (unsigned l = 0; l < hw::kLanesPerTile; ++l) {
          const float x = function == 0 ? float(l % 8) / 8 : 1.f + float(l % 8) / 8;
          const auto bits =
              rtl::vxmath::narrow(std::bit_cast<std::uint32_t>(x), format);
          mem.set_sram_lane_byte(slice, t, beat, l,
                                 bits >> (16 * beat + 8 * (stream % 2)));
        }
    const unsigned distance =
        mem.ports().output_column(slice, StreamDirection::West) -
        sys->stream_layout().vxm_input.column;
    const auto q =
        InstructionControlUnit::mem_queue(Hemisphere::East, slice, 0);
    sys->icu().enqueue_mem_nop(q, 30 - distance - 1 + (stagger && slice >= 2));
    sys->icu().enqueue_mem(q, MemInstruction::Read(0, StreamId::West(stream)));
    if (beats == 2)
      sys->icu().enqueue_mem_repeat(q, 1, 1, 1);
  }
  std::array<unsigned, 2 * hw::kTileRows> seen{}, first{};
  std::array<std::array<std::uint32_t, hw::kLanesPerTile>, 2 * hw::kTileRows> results{};
  const unsigned output = c.resident.config.global.chain ? 2 : 0;
  for (unsigned cycle = 0; cycle < 150; ++cycle) {
    sys->tick({});
    for (unsigned tile = 0; tile < hw::kTileRows; ++tile)
      for (const auto &o : v.outputs_at(tile)) {
        check(o.stream == output || o.stream == output + 8, "unexpected VXM tail");
        const auto t = tile + (o.stream == output ? 0 : hw::kTileRows);
        check(o.byte_count == 2 && seen[t] < beats, "unexpected VXM beat");
        if (seen[t])
          check(cycle == first[t] + 1, "FP32 high beat must follow low beat");
        if (!seen[t])
          first[t] = cycle;
        for (unsigned l = 0; l < hw::kLanesPerTile; ++l)
          results[t][l] |= (unsigned(o.byte_values[l][0]) |
                            (unsigned(o.byte_values[l][1]) << 8))
                           << (16 * seen[t]);
        ++seen[t];
      }
  }
  check(v.idle() && sys->icu().program_queues_done(),
        "native VXM did not drain");
  for (unsigned t = 0; t < seen.size(); ++t) {
    check(seen[t] == beats, "native pair beat count");
    check(first[t] == first[0] + t % hw::kTileRows + (stagger && t >= hw::kTileRows),
          "VXM SL command wave or mirrored lookup timing");
    for (unsigned l = 0; l < hw::kLanesPerTile; ++l) {
      const float x = function == 0 ? float(l % 8) / 8 : 1.f + float(l % 8) / 8;
      const float expected = function == 0   ? std::exp(x)
                             : function == 1 ? 1.f / x
                             : function == 2 ? 1.f / std::sqrt(x)
                                             : std::log(x);
      const float actual =
          std::bit_cast<float>(rtl::vxmath::widen(results[t][l], format));
      check(std::abs(actual - expected) <
                (format == rtl::Format::Fp32 ? 0.00001 : 0.015),
            "native special function numerical error");
    }
  }
}
// Four concurrently active copies of the same LUT, at every SL. Feed
// distinct rows on consecutive clocks through the resident controller.
void burst(unsigned function) {
  using namespace rtl;
  VxmSlice v;
  luts(v);
  constexpr unsigned n = 24;
  auto c = command(function);
  auto &r = c.resident;
  auto &cfg = r.config;
  r.count = n;
  r.interval = 1;
  r.output_each = true;
  cfg.global.lhs = cfg.global.rhs = Format::Bf16;
  cfg.global.lhs_bits = cfg.global.rhs_bits = 0;
  cfg.global.bf16_output = true;
  cfg.global.chain = 1;
  cfg.active.fill(true);
  // EXP(x) * original + auxiliary exercises both sideband vectors.
  cfg.words[0] = 0;
  if (function == 0) {
    cfg.words[2] = 3;
    cfg.words[3] = 9;
  }
  std::copy_n(cfg.words.begin(), 4, cfg.words.begin()+4);
  auto image = encode_vxm_program_image({{{0,c,false}}});
  check(image.at(5) & 0x8000u, "NVX1 missing BF16 output");
  auto decoded = decode_vxm_program_image(image).first.runs.front().command;
  v.issue_native(decoded);
  rejects([&] { v.issue_native(c); });
  rejects([&] { v.configure_native_lut(0, 0, 0); });
  auto x = [=](unsigned i, unsigned g, unsigned sl, unsigned l) {
    return (function ? 0x3f80u : 0x3e80u) + (i+7*g+l+sl)%64;
  };
  auto y = [](unsigned i, unsigned g) { return 0x3e00u + 2*i+g; };
  std::array<unsigned, hw::kTileRows> issued{}, seen{};
  unsigned first = 0;
  for (unsigned t = 0; t < 120 && !v.idle(); ++t) {
    for (unsigned sl = 0; sl < hw::kTileRows; ++sl) {
      if (t < 4+sl || t >= 4+sl+n)
        continue;
      const auto row = t-4-sl;
      check(v.expects_input(sl), "bubble in VXM head");
      VxmSlice::StreamMatrix m{};
      for (unsigned l = 0; l < VxmSlice::kLanes; ++l)
        for (unsigned g = 0; g < 4; ++g) {
          const auto a = x(row,g,sl,l), b = y(row,g);
          m[l][8*g] = a; m[l][8*g+1] = a >> 8;
          m[l][8*g+2] = b; m[l][8*g+3] = b >> 8;
        }
      v.set_stream_inputs(sl,m);
    }
    v.tick();
    for (unsigned sl = 0; sl < hw::kTileRows; ++sl) {
      const unsigned mask = function ? 0x8888 : 0x2222;
      if (v.issued_stages(sl) & mask) {
        check((v.issued_stages(sl) & mask) == mask, "missing simultaneous LUT issue");
        check(t == 5 + (function ? 6 : 2) + issued[sl] + sl, "special II != 1");
        ++issued[sl];
      }
      const auto &outputs = v.outputs_at(sl);
      if (outputs.empty()) continue;
      check(outputs.size() == 4 && seen[sl] < n, "wrong BF16 beat count");
      if (!sl && !seen[sl]) first = t;
      check(t == first+sl+seen[sl], "bubble or SL skew at output");
      for (unsigned g = 0; g < 4; ++g) {
        const auto &o = outputs[g];
        check(o.stream == 4*g+2 && o.byte_count == 2, "fixed output pair");
        for (unsigned l = 0; l < VxmSlice::kLanes; ++l) {
          const auto a = x(seen[sl],g,sl,l)<<16, b = y(seen[sl],g)<<16;
          const auto &bank = v.native_tile(sl).lane_luts(l)[function];
          bool fault = false;
          constexpr auto f = Format::Fp32;
          auto expected = function == 0 ? VxmArithmetic::exp(f,a,bank,fault) :
              function == 3 ? VxmArithmetic::log(f,a,bank,fault) :
              VxmArithmetic::reciprocal_or_rsqrt(function == 2,f,a,bank,fault);
          if (!function)
            expected = vxmath::basic(VxmOperation::Add,f,
                vxmath::basic(VxmOperation::Multiply,f,expected,a),b);
          const auto actual = o.byte_values[l][0] | (unsigned(o.byte_values[l][1])<<8);
          check(!fault && actual == fp::bf16(expected,true), "lost row, sideband or BF16 RNE");
        }
      }
      ++seen[sl];
    }
  }
  for (unsigned sl = 0; sl < hw::kTileRows; ++sl)
    check(issued[sl] == n && seen[sl] == n, "burst missing rows");
  check(v.command_ready(), "configuration still blocked after drain");
}

void routing_weights() {
  VxmSlice v;
  luts(v);
  check(v.acquire_control(7), "weights ownership");
  auto &w = v.route_weights(7);
  w.begin_softmax(std::bit_cast<std::uint32_t>(2.f));
  for (unsigned slot = 0; slot < 2; ++slot) {
    w.selected_exp(std::bit_cast<std::uint32_t>(float(slot + 1)), slot);
    for (unsigned t = 0; t < 8; ++t) {
      v.tick();
      check(w.take_ready() == (t == 7),
            "routing Exp must retire on eighth edge");
    }
  }
  w.selected_reciprocal();
  for (unsigned t = 0; t < 8; ++t) {
    v.tick();
    check(w.take_ready() == (t == 7), "routing reciprocal latency");
  }
  check(std::abs(std::bit_cast<float>(w.selected_weight(0)) - 0.2689414f) <
            0.002,
        "native softmax weight");
  check(std::abs(std::bit_cast<float>(w.selected_weight(1)) - 0.7310586f) <
            0.004,
        "native softmax weight");
  v.release_control(7);
}
// Exercise the decoded NVX1 command, both mirrored chains and the complete
// SL wave. Distinct lane data catches accidental replication of lanes 0..7.
void repeated_rows(rtl::Format fmt, bool reduce, bool pipeline = false) {
  auto sys = std::make_unique<TspSliceSystem>();
  auto &icu = sys->icu();
  auto &mem = sys->mem_array(Hemisphere::East);
  auto &v = sys->vxm_unit();
  const unsigned count = pipeline ? 16 : 3, interval = pipeline ? 1 : 16;
  const unsigned output = pipeline ? 2 : 0;
  // Exercise both simultaneous reads and one cycle of mirror skew.
  const bool stagger = !pipeline || reduce;
  auto c = command(0, fmt);
  auto &r = c.resident;
  r.config.words[0] = 0x21; // input + immediate zero
  if (pipeline) {
    luts(v);
    r.config.global.chain = 1;
    r.config.global.compute = rtl::Format::Fp32;
    r.config.global.bf16_output = true;
    r.config.active[2] = r.config.active[3] = true;
    r.config.words[1] = 6; // FP32 EXP
  }
  r.config.words[output+1] = reduce ? 0x19 : 0; // add ACC or bypass
  r.accumulate = reduce;
  r.output_each = !reduce;
  r.interval = interval;
  r.count = count;
  auto words = encode_vxm_program_image({{{0,c,false}}});
  auto [decoded, rows] = decode_vxm_program_image(words);
  check(decoded.runs.front().command.resident.output_each == !reduce,
        "lost NVX1 output mode");
  icu.install_vxm_program(decoded, rows);
  icu.launch_vxm_program();
  const unsigned beats = fmt == rtl::Format::Fp32 ? 2 : 1;
  const auto sample = [=](unsigned row, unsigned tile, unsigned lane) {
    if (pipeline)
      return float(lane + 1 + row + tile % 5) / 64.f;
    // Exact BF16 sums. FP32 also exercises the low beat.
    return float(lane + 1 + row + tile % 5) + (beats == 2 ? 0.0009765625f : 0.f);
  };
  auto bits = [=](float x) {
    return rtl::vxmath::narrow(std::bit_cast<uint32_t>(x), fmt);
  };
  for (unsigned slice = 0; slice < 4; ++slice) {
    const unsigned stream = slice < 2 ? slice : 16 + slice - 2;
    for (unsigned row = 0; row < count; ++row)
      for (unsigned sl = 0; sl < hw::kTileRows; ++sl)
        for (unsigned l = 0; l < hw::kLanesPerTile; ++l)
          for (unsigned b = 0; b < beats; ++b)
            mem.set_sram_lane_byte(slice, sl, row * beats + b, l,
                bits(sample(row,sl,l)) >> (16*b + 8*(slice%2)));
    const auto distance = mem.ports().output_column(slice, StreamDirection::West)
                          - sys->stream_layout().vxm_input.column;
    const auto q = InstructionControlUnit::mem_queue(Hemisphere::East, slice, 0);
    icu.enqueue_mem_macro(q, {30-distance-1+(stagger && slice>=2), beats,1,1,count,
                          interval,beats,IcuInductionTarget::MemAddress},
                          MemInstruction::Read(0, StreamId::West(stream)));
  }
  icu.prime_raw_macro_frontends();
  std::array<unsigned, 2*hw::kTileRows> seen{}, first{};
  std::array<unsigned, hw::kTileRows> arithmetic{};
  const auto reference = [&](unsigned row, unsigned sl, unsigned l) {
    const auto x = sample(row, sl, l);
    if (!pipeline) return x;
    bool fault = false;
    const auto result = rtl::VxmArithmetic::exp(rtl::Format::Fp32,
        std::bit_cast<std::uint32_t>(x), v.native_tile(sl).lane_luts(l)[0], fault);
    check(!fault, "reference EXP fault");
    return std::bit_cast<float>(result);
  };
  for (unsigned t = 0; t < 100 + hw::kTileRows; ++t) {
    sys->tick({});
    for (unsigned sl = 0; sl < hw::kTileRows; ++sl) {
      arithmetic[sl] += std::popcount(v.arithmetic_stages(sl));
      for (const auto &o : v.outputs_at(sl)) {
        check(o.stream==output || o.stream==output+8, "unexpected repeat stream");
        const unsigned index = sl + (o.stream == output ? 0 : hw::kTileRows);
        const unsigned row = seen[index]/beats, beat = seen[index]%beats;
        check(row < (reduce ? 1u : count), "duplicate repeat result");
        if (!seen[index]) first[index] = t;
        check(t == first[index]+row*interval+beat, "repeat or FP32 beat timing");
        for (unsigned l = 0; l < hw::kLanesPerTile; ++l) {
          float expected = 0;
          if (reduce) {
            for (unsigned k = 0; k < count; ++k) expected += reference(k,sl,l);
          } else expected = reference(row,sl,l);
          const auto half = o.byte_values[l][0] | (unsigned(o.byte_values[l][1])<<8);
          check(half == ((bits(expected)>>(16*beat)) & 65535), "repeat data");
        }
        ++seen[index];
      }
    }
  }
  for (unsigned i = 0; i < seen.size(); ++i) {
    check(seen[i] == (reduce ? 1 : count)*beats, "repeat count");
    check(first[i] == first[0]+i%hw::kTileRows+(stagger && i>=hw::kTileRows), "repeat SL skew");
  }
  for (const auto n : arithmetic)
    check(n == count*2*(1 + reduce + pipeline), "VXM arithmetic issue count");
  check(v.idle() && icu.program_queues_done(), "repeat did not drain");
}
void codec_and_rejection() {
  VxmProgram p{{{3, command(3), false}}};
  auto words = encode_vxm_program_image(p);
  auto [decoded, rows] = decode_vxm_program_image(words);
  check(rows == 1 && encode_vxm_program_image(decoded) == words,
        "VXM image roundtrip");
  check(words.at(9)==2, "NVX1 default flags changed");
  for (auto flags : {4u,7u,8u}) {
    auto invalid = words;
    invalid[9] = flags;
    rejects([&] { decode_vxm_program_image(invalid); });
  }
  auto bad_bf16 = command(0,rtl::Format::Bf16);
  bad_bf16.resident.config.global.bf16_output = true;
  rejects([&] { validate_vxm_command(bad_bf16); });
  auto override = command(0);
  override.phase.emplace();
  override.resident.output_each = true;
  rejects([&] { validate_vxm_command(override); });
  override.resident.output_each = false;
  override.phase->output_each = true;
  rejects([&] { validate_vxm_command(override); });
  words.pop_back();
  rejects([&] { decode_vxm_program_image(words); });
  auto c = command(0);
  c.resident.config.words[0] = 0x80;
  rejects([&] { validate_vxm_command(c); });
  const VxmTopKInstruction topk{8, 16, 2, 0x8081, true};
  auto packet = isa::encode_vxm_icu_instruction(topk);
  check(isa::decode_vxm_icu_instruction(packet) == topk, "Top-K roundtrip");
  packet.lanes[2] = 1;
  rejects([&] { isa::decode_vxm_icu_instruction(packet); });
  // Arithmetic must be sent through NVX1. Reject the old ALU opcode here.
  rejects([&] { isa::decode_vxm_icu_instruction({{1u << 2, 0, 0}}); });
  auto icu = std::make_unique<InstructionControlUnit>();
  VxmSlice v;
  icu->enqueue_vxm_topk(topk);
  for (unsigned n = 0; n < 16 && !v.topk().active(); ++n)
    icu->dispatch_vxm(v);
  check(v.topk().active(), "ICU did not dispatch Top-K");
  RoutingDescriptor d;
  d.opcode = RoutingOpcode::ExpertTemplate;
  d.expert_template.vxm_program = p;
  auto encoded = encode_routing_descriptors({d});
  check(encoded[0] == 0x35554352, "RCU5 version");
  std::vector<std::uint32_t> view;
  routing_pack_view(view, d.expert_template.output);
  const auto fixed_output = 3 + view.size(); // magic, count, opcode, output view
  for (auto offset : {fixed_output, fixed_output + 1}) {
    auto invalid = encoded;
    invalid.at(offset) = 1;
    rejects([&] { decode_routing_descriptors(invalid); });
  }
  auto r = decode_routing_descriptors(encoded);
  check(encode_vxm_program_image(*r[0].expert_template.vxm_program) ==
            encode_vxm_program_image(p),
        "expert VXM image roundtrip");
}
int main() {
  try {
    for (auto f : {rtl::Format::Fp16, rtl::Format::Bf16, rtl::Format::Fp32})
      for (unsigned op = 0; op < 4; ++op)
        run_special(op, f);
    run_special(0, rtl::Format::Fp32, true);
    for (auto fmt : {rtl::Format::Bf16,rtl::Format::Fp32})
      for (bool reduce : {false,true}) repeated_rows(fmt,reduce);
    for (bool reduce : {false,true}) repeated_rows(rtl::Format::Bf16,reduce,true);
    for (unsigned op = 0; op < 4; ++op) burst(op);
    routing_weights();
    codec_and_rejection();
    std::cout << "NATIVE_VXM_SYSTEM PASS specials=12 FP32_two_beat "
                 "routing_weights codec\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
