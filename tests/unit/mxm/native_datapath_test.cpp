#include "ftlpu/mxm/native_core.hpp"
#include <bit>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <vector>

using namespace ftlpu::rtl;

static void check(bool ok, const char *message) {
  if (!ok) throw std::runtime_error(message);
}

static void ingress(WeightFormat format, std::uint8_t one, unsigned write_edge) {
  Config cfg;
  WeightDequantizer dq(cfg);
  Supercell cell(cfg);
  WeightDequantizer::Streams streams;
  if (format == WeightFormat::Bf16Direct) {
    streams[Config::raw_weight_lo].assign(cfg.terms, 0x80);
    streams[Config::raw_weight_hi].assign(cfg.terms, 0x3f);
  } else {
    // Load a BF16 scale of one before issuing the first quantized beat.
    streams[cfg.weight_parameter_streams[0]].assign(cfg.terms, 0x80);
    streams[cfg.weight_parameter_streams[1]].assign(cfg.terms, 0x3f);
    WeightDequantizer::Input setup;
    setup.load = ParamLoadInstruction{};
    check(dq.tick(setup, streams).parameter_accepted, "parameter load failed");
    const auto bytes = format == WeightFormat::Fp4E2M1 ? (cfg.terms + 1) / 2 : cfg.terms;
    streams[cfg.weight_q_stream].assign(bytes, one);
  }
  for (unsigned edge = 1; edge <= 6; ++edge) {
    WeightDequantizer::Input input;
    if (edge == 1) input.dequant = DequantInstruction{format, false};
    Supercell::Input link;
    link.weight = dq.output().weight; // Sample the previous edge, as in MxmCore.
    const auto &out = dq.tick(input, streams);
    const auto &captured = cell.tick(link);
    check(!out.fault && !captured.fault && out.accepted == (edge == 1), "ingress acceptance");
    check(captured.weight_accepted == (edge == write_edge), "first Supercell write edge");
    if (captured.weight_accepted) {
      check(link.weight->values.size() == cfg.terms, "weight width");
      for (auto value : link.weight->values) check(value == 0x3f80, "expected BF16 one");
    }
  }
}

static void parameter_buffers() {
  const Config cfg;
  const auto &ids = cfg.weight_parameter_streams;
  WeightDequantizer dq(cfg);
  WeightDequantizer::Streams sr;
  sr[cfg.weight_q_stream].assign(cfg.terms, 3);
  sr[ids[0]].assign(cfg.terms, 0x80);
  sr[ids[1]].assign(cfg.terms, 0x3f);
  sr[ids[2]].assign(cfg.terms, 1);
  const ParamLoadInstruction explicit_zero{WeightScaleMode::Bf16, WeightZeroMode::Int8, false};
  const auto &first = dq.tick({explicit_zero}, sr);
  check(first.parameter_accepted == cfg.weight_zero_point_enable &&
        first.fault == !cfg.weight_zero_point_enable, "zero-point hardware option");
  if (!cfg.weight_zero_point_enable) {
    check(!dq.parameter_ready(false) && !first.consume[ids[2]], "disabled zero-point load");
    dq.reset();
    check(dq.tick({ParamLoadInstruction{}}, sr).parameter_accepted, "implicit zero");
  }
  // Snapshot buffer 0 while loading a UE8M0 scale of 2 into buffer 1.
  sr[ids[0]].assign(cfg.terms, 128);
  const ParamLoadInstruction second{WeightScaleMode::Ue8m0, WeightZeroMode::Implicit, true};
  const auto &both = dq.tick({second, DequantInstruction{}}, sr);
  check(both.accepted && both.parameter_accepted && !both.fault &&
        both.consume[cfg.weight_q_stream] && both.consume[ids[0]] && !both.consume[ids[1]],
        "concurrent parameter load and weight read");
  const DequantInstruction read_one{WeightFormat::Int8, true};
  check(dq.tick({{}, read_one}, sr).accepted, "parameter buffer 1 not ready");
  dq.tick({});
  const auto a = dq.tick({}).weight;
  const auto b = dq.tick({}).weight;
  check(a && a->values.front() == (cfg.weight_zero_point_enable ? 0x4000 : 0x4040),
        "wrong scale or zero in buffer 0");
  check(b && b->values.front() == 0x40c0, "wrong scale in buffer 1");
  const auto &conflict = dq.tick({second, read_one}, sr);
  check(conflict.fault && !conflict.accepted && !conflict.parameter_accepted &&
        !conflict.consume[ids[0]] && !conflict.consume[cfg.weight_q_stream],
        "read and write to the same parameter buffer");
}

static void in_place() {
  Config cfg;
  MxmCore core(cfg);
  auto &acc = core.accumulator(0);
  constexpr unsigned count = 8;
  for (unsigned a = 0; a < count; ++a)
    acc.initialize(a, std::vector(cfg.outputs, std::bit_cast<std::uint32_t>(float(a + 1))));
  for (unsigned t = 0; t < count + 6; ++t) {
    std::optional<Accumulator::Request> request;
    if (t < count) {
      const auto a = static_cast<std::uint16_t>(t);
      request = Accumulator::Request{{BackendOperation::AccStore, a, false}, a};
    }
    std::optional<std::vector<Value>> partial;
    if (t >= 3 && t < count + 3)
      partial.emplace(cfg.outputs, Value{0x40000000u, static_cast<std::uint16_t>(t - 3)});
    const auto out = acc.tick(request, partial);
    check(!out.fault && !out.values, "AccStore fault or unexpected output");
    for (unsigned bank = 0; bank < 2; ++bank) {
      const auto event = out.bank[bank];
      const bool read = t >= 1 && t < count + 1 && (t - 1) % 2 == bank;
      const bool write = t >= 6 && (t - 6) % 2 == bank;
      check(event.valid == (read || write), "wrong SRAM access cycle or bank");
      if (event.valid)
        check(event.write == write && event.row == (t - (write ? 6 : 1)) / 2,
              "AccStore must write back to the original bank and row");
    }
  }
  check(acc.idle(), "backend did not drain");
  for (unsigned a = 0; a < count; ++a)
    for (auto value : acc.memory(a))
      check(value == std::bit_cast<std::uint32_t>(float(a + 3)), "in-place FP32 sum");
}

static void bank_conflict() {
  Config cfg;
  Accumulator acc(cfg);
  const std::vector<std::uint32_t> ones(cfg.outputs, 0x3f800000u);
  acc.initialize(0, ones);
  acc.initialize(2, ones);
  acc.tick(Accumulator::Request{{BackendOperation::Store, 0, false}, 0});
  acc.tick();
  acc.tick();
  acc.tick({}, std::vector(cfg.outputs, Value{0x40000000u, 0}));
  acc.tick();
  // The new L+1 read and the previous L+6 write both need bank 0.
  const auto before = acc.tick(Accumulator::Request{{BackendOperation::AccStore, 2, false}, 1});
  const auto clash = acc.tick();
  check(!before.fault && clash.fault && !clash.bank[0].valid, "single-port conflict");
  check(acc.memory(0) == ones && acc.memory(2) == ones, "conflicting write was committed");
}

static void timing_masks() {
  Config cfg;
  const auto all = static_cast<std::uint32_t>((std::uint64_t{1} << cfg.terms) - 1);
  const auto packed = static_cast<std::uint32_t>((std::uint64_t{1} << ((cfg.terms + 1) / 2)) - 1);
  WeightDequantizer dq(cfg);
  WeightDequantizer::Consume valid{};
  const auto &ids = cfg.weight_parameter_streams;
  valid[ids[0]] = all;
  valid[ids[1]] = all - 1;
  check(dq.tick({ParamLoadInstruction{}}, {}, true, &valid).fault, "partial scale accepted");
  dq.reset();
  valid[ids[1]] = all;
  check(dq.tick({ParamLoadInstruction{}}, {}, true, &valid).parameter_accepted, "masked scale");
  valid[cfg.weight_q_stream] = packed;
  const auto &o = dq.tick({{}, DequantInstruction{WeightFormat::Fp4E2M1, false}}, {}, true, &valid);
  check(!o.fault && o.accepted && o.consume[cfg.weight_q_stream] == packed, "packed mask");
  check(dq.tick({{}, DequantInstruction{}}, {}, true, &valid).fault, "partial INT8 accepted");
  dq.reset();
  valid[Config::raw_weight_lo] = valid[Config::raw_weight_hi] = all;
  const DequantInstruction raw{WeightFormat::Bf16Direct, false};
  check(dq.tick({{}, raw}, {}, true, &valid).accepted, "direct BF16 mask");
  valid[Config::raw_weight_hi] &= ~1u;
  check(dq.tick({{}, raw}, {}, true, &valid).fault, "partial high byte accepted");
  bool rejected = false;
  try { dq.tick({}, {}, false, &valid); } catch (const std::logic_error &) { rejected = true; }
  check(rejected, "numeric mode accepted masks");
}

static void command_wave_wrap() {
  CommandWave<unsigned> wave(3, 2);
  for (unsigned t = 0; t < 30; ++t) {
    wave.tick(t < 24 && t % 3 ? std::optional<unsigned>{t} : std::nullopt);
    for (unsigned r = 0; r < 3; ++r) {
      const unsigned source = t - 2 * r;
      check(wave.row(r) == (source < 24 && source % 3 ?
            std::optional<unsigned>{source} : std::nullopt), "command wave slip");
    }
    check(wave.idle() == (t == 0 || t >= 28), "command wave drain");
  }
  wave.tick(7);
  wave.reset();
  check(wave.idle() && !wave.row(0), "command wave reset");
}

int main() try {
  command_wave_wrap();
  timing_masks();
  ingress(WeightFormat::Int8, 1, 5);
  ingress(WeightFormat::Fp4E2M1, 0x22, 5);
  ingress(WeightFormat::Fp8E4M3Fn, 0x38, 5);
  ingress(WeightFormat::Bf16Direct, 0, 3);
  parameter_buffers();
  in_place();
  bank_conflict();
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
