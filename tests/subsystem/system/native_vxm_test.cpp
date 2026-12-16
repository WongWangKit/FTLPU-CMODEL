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
void run_special(unsigned function, rtl::Format format, bool stagger = true) {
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
          const float x = function == 0 ? float(l) / hw::kLanesPerTile : 1.f + float(l) / hw::kLanesPerTile;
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
    check(first[t] == first[0] + t % hw::kTileRows + (t >= hw::kTileRows),
          "VXM SL command wave or mirrored lookup timing");
    for (unsigned l = 0; l < hw::kLanesPerTile; ++l) {
      const float x = function == 0 ? float(l) / hw::kLanesPerTile : 1.f + float(l) / hw::kLanesPerTile;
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
void codec_and_rejection() {
  VxmProgram p{{{3, command(3), false}}};
  auto words = encode_vxm_program_image(p);
  auto [decoded, rows] = decode_vxm_program_image(words);
  check(rows == 1 && encode_vxm_program_image(decoded) == words,
        "VXM image roundtrip");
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
    rejects([] { run_special(0, rtl::Format::Fp32, false); });
    routing_weights();
    codec_and_rejection();
    std::cout << "NATIVE_VXM_SYSTEM PASS specials=12 FP32_two_beat "
                 "routing_weights codec\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
