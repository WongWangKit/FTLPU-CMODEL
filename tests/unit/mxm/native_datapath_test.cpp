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

static void repeated_dequant() {
  Config cfg;
  WeightDequantizer dq(cfg);
  using W = WeightDequantizer;
  W::Streams sr;
  const auto& ids = cfg.weight_parameter_streams;
  std::array<std::uint16_t,2> scale{};
  for (unsigned f=0; f<2; ++f) {
    scale[f] = 0x3f80u + f*128u;
    sr[ids[0]].assign(cfg.terms, std::uint8_t(scale[f]));
    sr[ids[1]].assign(cfg.terms, scale[f]>>8);
    W::Input setup;
    setup.load = ParamLoadInstruction{WeightScaleMode::Bf16, WeightZeroMode::Implicit, bool(f)};
    check(dq.tick(setup, sr).parameter_accepted, "parameter initialization");
  }
  // Snapshot the scale at issue, including parameter reloads during flight.
  constexpr auto delay = Config::dequant_stages - 2;
  constexpr auto count = 777u;
  std::array<std::optional<Weight>,count+delay> expected{};
  for (unsigned i=0; i<count+delay; ++i) {
    W::Input in;
    const unsigned buffer = i%2;
    if (i < count && i%41 != 0) {
      in.weight_buffer = bool((i/13)%2);
      in.dequant = DequantInstruction{WeightFormat::Int8,bool(buffer)};
      auto& batch = expected[i+delay].emplace();
      batch.buffer = in.weight_buffer;
      sr[cfg.weight_q_stream].resize(cfg.terms);
      for (unsigned j=0; j<cfg.terms; ++j) {
        const auto code = std::uint8_t(i*13u+j*7u);
        sr[cfg.weight_q_stream][j]=code;
        batch.values.push_back(fp::dequant(code,0,scale[buffer]));
      }
      if (i%29 == 0) {
        const auto other=1-buffer;
        scale[other]=std::uint16_t((i*973u)^(i<<8));
        sr[ids[0]].assign(cfg.terms, std::uint8_t(scale[other]));
        sr[ids[1]].assign(cfg.terms, scale[other]>>8);
        in.load = ParamLoadInstruction{WeightScaleMode::Bf16, WeightZeroMode::Implicit, bool(other)};
      }
    }
    const auto& out=dq.tick(in,sr);
    check(!out.fault && bool(out.weight)==bool(expected[i]), "weight retirement timing");
    if (out.weight) check(out.weight->buffer==expected[i]->buffer &&
                          out.weight->values==expected[i]->values, "cached weight mismatch");
  }
  // A failed parameter load must not invalidate or partially change the
  // previous mapping. Also cover the mixed-scale path after a cached batch.
  dq.flush();
  sr[ids[0]].assign(cfg.terms,0);
  sr[ids[1]].assign(cfg.terms,0x3f);
  sr[ids[0]].back() = 0x80;
  W::Input set;
  set.load = ParamLoadInstruction{WeightScaleMode::Bf16, WeightZeroMode::Implicit, false};
  check(dq.tick(set,sr).parameter_accepted, "nonuniform parameter load");
  sr[ids[0]].assign(cfg.terms,0x81);
  sr[ids[1]].back().reset();
  check(!dq.tick(set,sr).parameter_accepted && dq.output().fault, "partial parameter load");
  dq.flush();
  sr[cfg.weight_q_stream].assign(cfg.terms,0xf9);
  for (unsigned t=0;t<=delay;++t) {
    W::Input in;
    if (t==0) in.dequant = DequantInstruction{WeightFormat::Int8,false};
    const auto& out=dq.tick(in,sr);
    check(!out.fault && bool(out.weight)==(t==delay), "nonuniform retirement");
    if (out.weight)
      for (unsigned i=0;i<cfg.terms;++i)
        check(out.weight->values[i] == fp::dequant(0xf9,0,i+1==cfg.terms?0x3f80:0x3f00),
              "partial load corrupted nonuniform scales");
  }
  // A direct word arriving on the same edge as a quantized one is lost
  // together with its peer. Check that the next flush restores both slots.
  dq.flush();
  sr[Config::raw_weight_lo].assign(cfg.terms,0);
  sr[Config::raw_weight_hi].assign(cfg.terms,0x40);
  for (unsigned t=0;t<=delay;++t) {
    W::Input in;
    if (t==0) in.dequant = DequantInstruction{WeightFormat::Int8,false};
    if (t==Config::dequant_stages-Config::bf16_direct_stages)
      in.dequant = DequantInstruction{WeightFormat::Bf16Direct,false};
    const auto& out=dq.tick(in,sr);
    check(out.fault==(t==delay) && !out.weight, "direct and dequant collision");
  }
  dq.flush();
  check(dq.idle() && dq.parameter_ready(true) && !dq.output().fault, "dequant flush");
  for (unsigned t=0; t<53; ++t) {
    W::Input in;
    in.dequant = DequantInstruction{WeightFormat::Bf16Direct,false};
    const auto& out = dq.tick(in,sr);
    check(!out.fault && bool(out.weight)==(t>=Config::bf16_direct_stages-2), "direct wrap");
    if (out.weight) for (auto v : out.weight->values) check(v==0x4000, "direct slot recycling");
  }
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

static void ring_timing() {
  for (unsigned n : {1, 2, 3, 4, 17, 20}) {
    for (unsigned gap : {1, 2, 3}) {
      const auto length = 1 + gap * (n - 1);
      using Word = std::optional<std::size_t>;
      std::vector<Word> expected(length);
      Pipeline<std::size_t> pipe(length);
      CommandWave<std::size_t> wave(n, gap);
      const auto& port = pipe.output();
      const auto& bottom = wave.row(n - 1);
      for (unsigned t = 0; t < 350; ++t) {
        if (t == 145) {
          pipe.reset();
          wave.reset();
          for (auto& x : expected) x.reset();
          check(!port && !bottom && !pipe.busy() && wave.idle(), "reset wave");
        }
        Word input;
        if (t < 270 && (t % 7 == 0 || t % 3)) input = t;
        for (auto i = length - 1; i; --i) expected[i] = expected[i - 1];
        expected[0] = input;
        const auto& result = pipe.tick(input);
        wave.tick(input);
        const bool busy = std::any_of(expected.begin(), expected.end(),
                                      [](Word x) { return bool(x); });
        check(result == expected.back() && port == result && bottom == result,
              "rotated wave changed return timing");
        check(pipe.busy() == busy && wave.idle() != busy, "wave busy");
        for (unsigned r = 0; r < n; ++r)
          check(wave.sample(r) == expected[r * gap] &&
                wave.row(r) == wave.sample(r), "command wave row");
      }
    }
  }
}

static void accumulation_bits() {
  Config cfg;
  cfg.terms = cfg.outputs = 16;
  Accumulator acc(cfg);
  std::uint32_t seed = 5232;
  const auto draw = [&] { seed = seed * 1664525u + 1013904223u; return seed; };
  using Op = BackendOperation;
  constexpr auto latency = Config::backend_latency;
  std::vector<std::uint32_t> value(16);
  for (auto& x : value) x = draw();
  acc.initialize(0, value);
  // Alternate stores and outputs, including NaNs, -0, and subnormals.
  for (std::uint16_t trial = 0; trial < 1000; ++trial) {
    const bool store = (trial % 2 == 0);
    const bool narrow = !store && (trial % 4 == 1);
    const auto cmd = store ? Op::AccStore : Op::AccOut;
    std::vector<Value> a(16);
    for (auto& x : a) x = {draw(), trial};
    a[trial % 16].bits = trial % 3 == 0 ? 0x80000000u : trial % 3 == 1 ? 0x7f800001u : 1;
    check(!acc.tick(Accumulator::Request{{cmd, 0, narrow}, trial}).fault, "launch");
    for (std::size_t t = 1; t <= latency; ++t) {
      const auto o = t == 3 ? acc.tick({}, a) : acc.tick();
      check(!o.fault && bool(o.values) == (t == latency && !store), "accumulate");
      if (t != latency) continue;
      for (std::size_t n = 0; n < 16; ++n) {
        const auto x = fp::add(a[n].bits, value[n]);
        if (store) value[n] = x;
        else check(o.values->at(n) == (narrow ? fp::mxm_bf16(x) : x), "output bits");
      }
      check(acc.memory(0) == value, "stored bits");
    }
  }
}

static void command_fifo() {
  for (unsigned depth : {1u, 3u, 8u}) {
    Config cfg;
    cfg.queue_depth = depth;
    MxmCore core(cfg);
    MxmCore::Input in;
    in.run = false;
    auto op = [](unsigned i) {
      return ComputeInstruction{static_cast<std::uint8_t>(i % 64), bool(i % 3)};
    };
    for (unsigned i = 0; i < depth; ++i) {
      in.compute_enqueue = op(i);
      const auto& out = core.tick(in);
      check(!out.fault && !out.launched[0] &&
            out.enqueue_ready[0] == (i + 1 < depth), "queue fill");
    }
    // A full edge with no pop must not change any resident word.
    in.compute_enqueue = op(55);
    check(!core.tick(in).enqueue_ready[0], "queue backpressure");
    in.run = true;
    in.compute_launch = true;
    for (unsigned i = 0; i < 257 + depth; ++i) {
      if (i < 257) in.compute_enqueue = op(i + depth);
      else in.compute_enqueue.reset();
      const auto& out = core.tick(in);
      check(!out.fault && out.launched[0] && out.compute.at(0) &&
            out.compute[0]->encode() == op(i).encode() &&
            out.enqueue_ready[0] == (i >= 257), "queue wrap or launch order");
      core.flush(); // clear the data path before it samples an activation
    }
    in.compute_enqueue = op(8);
    const auto& missing = core.tick(in);
    check(missing.fault && !missing.launched[0], "empty launch bypass");
    core.reset();
    check(core.idle(), "reset kept an instruction");
  }
}

int main() try {
  command_wave_wrap();
  timing_masks();
  command_fifo();
  ring_timing();
  accumulation_bits();
  accumulator_reuse();
  repeated_dequant();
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
