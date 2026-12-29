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

static void accumulator_reuse() {
  using Op = BackendOperation;
  constexpr auto latency = Config::backend_latency;
  Config cfg;
  Accumulator acc(cfg);
  const std::vector<std::uint32_t> ones(cfg.outputs, 0x3f800000u);
  const auto active = [](unsigned t) { return t < 300 && t%11 != 2 && t%5 != 0; };
  for (unsigned a=0; a<32; ++a) acc.initialize(a, ones);
  for (unsigned t=0; t<300+latency; ++t) {
    std::optional<Accumulator::Request> cmd;
    std::optional<std::vector<Value>> partial;
    if (active(t))
      cmd = Accumulator::Request{{t%2 ? Op::AccOut : Op::DirectOut,
        std::uint16_t(t%32), bool(t%3)}, t%7 ? std::optional(std::uint16_t(t)) : std::nullopt};
    if (t>=3 && active(t-3))
      partial.emplace(cfg.outputs,Value{0x40000000u,std::uint16_t(t-3)});
    const auto o = acc.tick(cmd,partial);
    check(!o.fault && bool(o.values)==(t>=latency && active(t-latency)), "sparse retirement");
    if (o.values) {
      const auto source=t-latency;
      auto expected=std::uint32_t(source%2 ? 0x40400000 : 0x40000000);
      if (source%3) expected=fp::mxm_bf16(expected);
      check(o.tag==source && o.address==source%32 && o.bf16==bool(source%3), "retirement flags");
      for (auto lane:*o.values) check(lane==expected, "stale accumulator value");
    }
  }
  check(acc.idle(), "sparse retirement drain");
  for (unsigned phase=0; phase<latency; ++phase) {
    acc.tick(Accumulator::Request{{Op::AccStore,0,false}, 0});
    for (unsigned j=0; j<phase; ++j) acc.tick();
    acc.flush();
    for (unsigned j=0; j<=latency; ++j) {
      const auto o = acc.tick();
      check(!o.fault && !o.values && acc.idle() && acc.memory(0)==ones, "flush retained stale request");
    }
  }
  // Same-address reservation expires only after the writeback edge.
  acc.tick(Accumulator::Request{{Op::Store,0,false},0});
  const auto early=acc.tick(Accumulator::Request{{Op::Store,0,false},1});
  check(!early.fault && acc.tick().fault, "in-flight store reservation lost");
  acc.reset();
  acc.tick(Accumulator::Request{{Op::AccOut,0,false},0});
  check(acc.tick().fault,"reset retained accumulator initialization");
}

int main() try {
  accumulator_reuse();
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
