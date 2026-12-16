#include "ftlpu/cmodel.hpp"
#include "ftlpu/mem/bank_column.hpp"
#include "ftlpu/mxm/native_datapath.hpp"
#include "ftlpu/mxm/native_core.hpp"
#include "ftlpu/vxm/native_datapath.hpp"
#include "ftlpu/vxm/native_tile.hpp"
#include "ftlpu/vxm/program.hpp"
#include <bit>
#include <cassert>
#include <cfenv>
#include <iostream>
#include <random>
using namespace ftlpu::rtl;

static void test_vxm_fp32_gradual_underflow() {
  using Op = VxmOperation;
  constexpr auto f = Format::Fp32;
  constexpr std::uint32_t sign = 0x80000000u, min_normal = 0x00800000u;
  constexpr std::uint32_t half = 0x3f000000u;
  const auto run = [](Op op, std::uint32_t a, std::uint32_t b) {
    return vxmath::basic(op, Format::Fp32, a, b);
  };
  for (auto s : {0u, sign}) {
    assert(run(Op::Add, s | 1, s | 1) == (s | 2));
    assert(run(Op::Add, s | (min_normal - 1), s | 1) == (s | min_normal));
    assert(run(Op::Subtract, s | min_normal, s | 1) == (s | (min_normal - 1)));
    assert(run(Op::Subtract, s | (min_normal + 1), s | min_normal) == (s | 1));
    assert(run(Op::Multiply, s | 1, 0x7e800000) == (s | 0x34000000));
    // Halfway cases round to the even significand, including signed zero
    // and the transition from the largest subnormal to the smallest normal.
    assert(run(Op::Multiply, s | 1, half) == s);
    assert(run(Op::Multiply, s | 3, half) == (s | 2));
    assert(run(Op::Multiply, s | 5, half) == (s | 2));
    assert(run(Op::Multiply, s | min_normal, 0x3f7fffff) == (s | min_normal));
  }
  assert(run(Op::Max, 0, 1) == 1);
  assert(run(Op::Max, sign | 1, sign | 2) == (sign | 1));
  assert(run(Op::Max, sign | 1, 0) == 0);
  assert(run(Op::Add, sign | 1, 1) == 0);
  // TopK's strict comparison distinguishes zero from -2^-149.
  auto difference = run(Op::Subtract, 0, sign | 1);
  assert(run(Op::Max, difference, 0) == 1);
  for (auto fmt : {Format::Fp16, Format::Bf16})
    assert(vxmath::basic(Op::Add, fmt, 1, 1) == 0);

  // Exact LUT anchors for powers of two: m = 1, residual = 0.
  LutBank bank;
  bank.configured = true;
  bool fault = false;
  assert(VxmArithmetic::log(f, 1, bank, fault) == 0xc2ce8ed0); // -149 ln 2
  bank.row[0] = 1u << 15;
  const auto reciprocal = [&](std::uint32_t a) {
    return VxmArithmetic::reciprocal_or_rsqrt(false, f, a, bank, fault);
  };
  assert(reciprocal(0x00400000) == 0x7f000000);
  assert(reciprocal(0xff000000) == 0x80400000);
  assert(reciprocal(1) == 0x7f800000);
  assert(VxmArithmetic::reciprocal_or_rsqrt(true, f, 2, bank, fault) ==
         0x64800000); // rsqrt(2^-148) = 2^74
  bank.row[0] = 1u << 25;
  assert(VxmArithmetic::exp(f, 0xc2ce8ed0, bank, fault) == 1);
  assert(VxmArithmetic::exp(f, 0xc2d15498, bank, fault) == 0);
  assert(!fault);
}

int main() {
  std::fesetround(FE_TONEAREST);
  test_vxm_fp32_gradual_underflow();
  ftlpu::CModel native_model(Config::profile(32));
  assert(native_model.config().mem_depth == 2048 &&
         native_model.config().accumulator_depth == 1024);
  Macro<BackendInstruction> macro{
      3, 32, 1, {BackendOperation::Store, 0, false}, 1};
  assert(!macro.at(2));
  assert(macro.at(34)->address == 31);
  assert(!macro.at(35));
  assert((BackendInstruction{BackendOperation::AccOut, 1023, true}.encode(
              Config::profile(32)) == 0x1fff));
  assert(fp::mxm_bf16(0xff812345) == 0xffc1);
  assert(fp::mxm_bf16(0x7f800001) == 0x7fc0);
  assert(vxmath::convert(true, Format::Fp16, Format::Fp32, 0xffff).bits ==
         0xffc00000);
  assert(vxmath::convert(true, Format::Bf16, Format::Fp32, 0x8001).bits ==
         0x80000000);
  std::mt19937 rng(0x4c505531);
  for (unsigned i = 0; i < 50000; ++i) {
    const auto a = std::uint32_t(rng()), b = std::uint32_t(rng());
    if (fp::nan(a) || fp::nan(b) || fp::inf(a) || fp::inf(b))
      continue;
    const volatile float x = std::bit_cast<float>(a),
                         y = std::bit_cast<float>(b);
    const float sum = x + y, product = x * y;
    assert(fp::add(a, b) == std::bit_cast<std::uint32_t>(sum));
    assert(fp::multiply(a, b) == std::bit_cast<std::uint32_t>(product));
    if ((b & 0x7fffffff) != 0) {
      const float quotient = x / y;
      assert(fp::divide(a, b) == std::bit_cast<std::uint32_t>(quotient));
    }
  }
  const std::vector<std::uint16_t> a{0x4b80, 0x3f80, 0xcb80, 0, 0, 0, 0, 0},
      b(8, 0x3f80);
  assert(fp::dot(a, b).bits == 0x3f800000); // retain cancellation residual
  assert(fp::dequant(0x7f, 0x80, 0x3f80) ==
         0x437f); // 255, no integer->BF16 pre-round
  for (unsigned rows : {2, 4, 8}) {
    auto cfg = Config::profile(rows * 8);
    MemBankColumn m(cfg);
    for (unsigned r = 0; r < rows; ++r)
      m.initialize(r, 0, r + 17);
    MemInstruction instruction;
    instruction.delay3 = true;
    for (unsigned t = 0; t < 3 * (rows - 1) + 5; ++t) {
      const auto o =
          m.tick(t == 0 ? std::optional(instruction.encode(cfg.mem_depth))
                        : std::nullopt);
      for (unsigned r = 0; r < rows; ++r) {
        assert(o.read[r].valid == (t == 3 * r));
        if (o.read[r].valid)
          assert(o.read[r].data == r + 17);
      }
    }
    m.reset();
    const unsigned next = 1 + 2 * (rows - 1);
    for (unsigned t = 0; t < next + rows + 3; ++t) {
      instruction.delay3 = t == 0;
      const auto o =
          m.tick((t == 0 || t == next)
                     ? std::optional(instruction.encode(cfg.mem_depth))
                     : std::nullopt);
      for (unsigned r = 0; r < rows; ++r)
        assert(o.executed[r].valid == (t == 3 * r || t == next + r));
    }
    m.reset();
    assert(m.memory(0, 0) == 17);
    instruction.delay3 = true;
    m.tick(instruction.encode(cfg.mem_depth));
    instruction.delay3 = false;
    bool rejected = false;
    try {
      m.tick(instruction.encode(cfg.mem_depth));
    } catch (const std::logic_error &) {
      rejected = true;
    }
    assert(rejected);
  }
  Config cfg = Config::profile(32);
  // These port-level vectors exercise a 4 x 8 reference array. profile()
  // selects the row count but inherits the build's lane geometry (16 on MAX).
  // The subsystem tests exercise the configured full-width MXM separately.
  cfg.terms = cfg.outputs = b.size();
  Supercell cell(cfg);
  for (unsigned i = 0; i < 8; ++i)
    assert(cell.tick({{}, Weight{b, false}, {}}).weight_accepted);
  assert(cell.output().ready[0]);
  for (unsigned t = 0; t < 15; ++t) {
    Supercell::Input in;
    if (t == 0)
      in.activation = Activation{a, false, 91};
    const auto &o = cell.tick(in);
    for (unsigned n = 0; n < 8; ++n) {
      assert(bool(o.dot[n]) == (t == 8));
      assert(bool(o.partial[n]) == (t == 11));
      if (o.partial[n])
        assert(o.partial[n]->bits == 0x3f800000 && o.partial[n]->tag == 91);
    }
    assert(!o.fault);
  }
  for (unsigned word = 0; word < (1u << ParamLoadInstruction::bits); ++word)
    assert(ParamLoadInstruction::decode(word).encode() == word);
  for (unsigned word = 0; word < 7; ++word)
    assert(DequantInstruction::decode(word).encode() == word);
  try { DequantInstruction::decode(7); assert(false); }
  catch (const std::invalid_argument &) {}
  {
    WeightDequantizer raw(cfg);
    WeightDequantizer::Streams pair;
    const std::vector<std::uint16_t> bits{0,0x8000,1,0xbf81,0x7f80,0xff80,0x7fc5,0x3f80};
    for (auto b : bits) {
      pair[Config::raw_weight_lo].push_back(b & 255);
      pair[Config::raw_weight_hi].push_back(b >> 8);
    }
    const auto direct = DequantInstruction::decode(6);
    const auto &d1 = raw.tick({{},direct,true},pair);
    assert(d1.accepted && !d1.fault && !d1.weight && d1.consume[Config::raw_weight_lo]==255 && d1.consume[Config::raw_weight_hi]==255);
    const auto &d2 = raw.tick({}); // Presented to the D3 write edge.
    assert(d2.weight && d2.weight->buffer && d2.weight->values==bits);
    assert(!raw.tick({}).weight && !raw.parameter_ready(false));
    auto load_other = ParamLoadInstruction{};
    load_other.parameter_buffer = true;
    auto conflict = cfg;
    conflict.weight_parameter_streams[0] = Config::raw_weight_hi;
    WeightDequantizer colliding(conflict);
    const auto &collision = colliding.tick({load_other,direct},pair);
    assert(collision.fault && !collision.accepted && !collision.parameter_accepted);
    raw.reset();
    pair[Config::raw_weight_hi].back().reset();
    const auto &missing = raw.tick({{},direct},pair);
    assert(missing.fault && !missing.accepted && !missing.consume[Config::raw_weight_lo] && !missing.consume[Config::raw_weight_hi]);
    raw.reset();
    // A direct beat and a disjoint parameter load can issue together.
    pair[Config::raw_weight_hi].back() = bits.back() >> 8;
    pair[1].assign(8,128);
    const ParamLoadInstruction scale{WeightScaleMode::Ue8m0,WeightZeroMode::Implicit,false};
    const DequantInstruction fp8{WeightFormat::Fp8E4M3Fn,false};
    const auto &both = raw.tick({scale,direct},pair);
    assert(both.accepted && both.parameter_accepted && !both.fault);
    assert(raw.tick({}).weight->values == bits);
    pair[0].assign(8,0x38);
    assert(raw.tick({{},fp8},pair).accepted);
    assert(!raw.tick({}).weight);
    assert(!raw.tick({}).weight);
    const auto &beat = raw.tick({});
    assert(!beat.fault && beat.weight && beat.weight->values.at(0)==0x4000);
  }

  WeightDequantizer dq(cfg);
  WeightDequantizer::Streams streams;
  streams[0].assign(8, 3);
  streams[1].assign(8, 0x80);
  streams[2].assign(8, 0x3f);
  streams[3].assign(8, 1);
  const auto explicit_zero = ParamLoadInstruction::decode(0b01000);
  const auto &prepared = dq.tick({explicit_zero}, streams);
  assert(prepared.parameter_accepted && prepared.consume[3] == 255);
  assert(dq.tick({{}, DequantInstruction{}}, streams).accepted);
  streams[3].assign(8, 2);
  const auto &updated = dq.tick({explicit_zero}, streams);
  assert(updated.parameter_accepted && !updated.weight);
  assert(!dq.tick({}).weight);
  const auto &out = dq.tick({});
  assert(out.weight && out.weight->values[0] == 0x4000); // D1 used the old zero.
  assert(!dq.tick({}).weight);

  auto odd_config = cfg;
  odd_config.terms = 3;
  odd_config.weight_zero_point_enable = false;
  odd_config.weight_parameter_streams = {5, 4, 3, 2, 1};
  WeightDequantizer odd(odd_config);
  streams[0] = {0x21, 0xf3}; // FP4 0.5, 1, 1.5. The last high nibble is unused.
  streams[5].assign(3, 127);
  const ParamLoadInstruction ue8m0{WeightScaleMode::Ue8m0,
                                   WeightZeroMode::Implicit, false};
  const auto &loaded = odd.tick({ue8m0}, streams);
  assert(loaded.parameter_accepted && loaded.consume[5] == 7 &&
         loaded.consume[4] == 0);
  const DequantInstruction fp4{WeightFormat::Fp4E2M1, false};
  const auto &packed = odd.tick({{}, fp4, true}, streams);
  assert(packed.accepted && packed.consume[0] == 3);
  auto disabled_zero = ue8m0;
  disabled_zero.zero_mode = WeightZeroMode::Int8;
  const auto &rejected = odd.tick({disabled_zero}, streams);
  assert(rejected.fault && !rejected.parameter_accepted &&
         rejected.consume[4] == 0 && odd.parameter_ready(false));
  assert(!odd.tick({}).weight);
  const auto &fp4_out = odd.tick({});
  assert(fp4_out.weight && fp4_out.weight->buffer);
  assert(fp4_out.weight->values ==
         std::vector<std::uint16_t>({0x3f00, 0x3f80, 0x3fc0}));
  Accumulator acc(cfg);
  std::vector<std::uint32_t> initial(8, 0x3f800000);
  acc.initialize(0, initial);
  acc.initialize(1, initial);
  for (unsigned t = 0; t < 8; ++t) {
    std::optional<Accumulator::Request> launch;
    if (t < 2)
      launch = Accumulator::Request{
          {BackendOperation::AccStore, std::uint16_t(t), false}, 7};
    std::optional<std::vector<Value>> v;
    if (t == 3 || t == 4)
      v = std::vector<Value>(8, Value{0x40000000, 7});
    const auto o = acc.tick(launch, v);
    assert(!o.fault);
    if (t == 6 || t == 7)
      assert(o.bank[(t - 6) % 2].valid && o.bank[(t - 6) % 2].write);
  }
  assert(acc.memory(0)[0] == 0x40400000 && acc.memory(1)[0] == 0x40400000);
  {
    MxmCore paused(cfg);
    MxmCore::Input i;
    i.run = false;
    i.compute_enqueue = ComputeInstruction{};
    assert(!paused.tick(i).launch_ready[0]);
    i = {};
    i.compute_launch = true;
    const auto &o = paused.tick(i);
    assert(!o.fault && o.compute[0]);
  }
  MxmCore core(cfg);
  std::array<unsigned, 4> result_count{};
  for (unsigned t = 0; t < 110; ++t) {
    MxmCore::Input ci;
    ci.activation.assign(4, std::vector<std::uint16_t>(8, 0x3f80));
    ci.weight.resize(4);
    for (auto &s : ci.weight) {
      s[0].assign(8, 1);
      s[1].assign(8, 0x80);
      s[2].assign(8, 0x3f);
    }
    if (t == 0)
      ci.parameter_enqueue = ParamLoadInstruction{};
    if (t == 1)
      ci.parameter_launch = true;
    if (t == 2)
      ci.load_enqueue = LoadInstruction{false, false};
    if (t == 3)
      ci.load_launch = true;
    if (t >= 2 && t < 34)
      ci.dequant_enqueue = DequantInstruction{};
    if (t >= 3 && t < 35)
      ci.dequant_launch = true;
    if (t >= 39 && t < 71)
      ci.compute_enqueue = ComputeInstruction{};
    if (t >= 40 && t < 72)
      ci.compute_launch = true;
    if (t >= 62 && t < 94)
      ci.backend_enqueue = BackendInstruction{};
    if (t >= 63 && t < 95)
      ci.backend_launch = true;
    const auto &co = core.tick(ci);
    if (co.fault) {
      std::cerr << "Core fault E" << t << '\n';
      return 1;
    }
    for (unsigned c = 0; c < 4; ++c) {
      assert(bool(co.result[c].values) == (t >= 69 + c && t < 101 + c));
      if (co.result[c].values) {
        ++result_count[c];
        for (auto v : *co.result[c].values)
          assert(v == 0x42000000);
      }
    }
  }
  for (auto n : result_count)
    assert(n == 32);
  assert(VxmLocal::decode(3, 0, 0x26).operation == VxmOperation::Log);
  bool invalid = false;
  try {
    VxmLocal::decode(3, 0, 0x27);
  } catch (const std::invalid_argument &) {
    invalid = true;
  }
  assert(invalid);
  VxmInput vi;
  assert(vi.tick(0x1234, 1));
  assert(!vi.ready());
  assert(vi.tick(0x3f80, 1));
  assert(vi.value() == 0x3f801234);
  vi.consume();
  assert(!vi.ready());
  assert(vxmath::basic(VxmOperation::Bypass, Format::Fp32, 0x7fa12345, 0) ==
         0x7fa12345);
  assert(vxmath::basic(VxmOperation::Negate, Format::Bf16, 0x7f81, 0) ==
         0xff81);
  assert(vxmath::basic(VxmOperation::Max, Format::Fp32, 0x80000000, 0) == 0);
  LaneLuts luts;
  VxmAlu alu(3);
  assert(!alu.tick(
      VxmAlu::Request{VxmOperation::Log, Format::Fp32, 0x3f800000, 0, 11},
      luts));
  for (unsigned t = 1; t < 8; ++t) {
    const auto result = alu.tick({}, luts);
    assert(bool(result) == (t == 7));
    if (result)
      assert(result->bits == 0 && result->tag == 11 && !result->fault);
  }
  for (unsigned chain = 0; chain < 3; ++chain)
    for (unsigned fmt = 0; fmt < 3; ++fmt) {
      VxmTile tile;
      VxmTile::Configuration conf;
      conf.global.chain = chain;
      conf.global.compute = conf.global.lhs = conf.global.rhs = Format(fmt);
      conf.global.lhs_bits = conf.global.rhs_bits = fmt == 2 ? 1 : 0;
      const unsigned length = 2u << chain;
      for (unsigned q = 0; q < length; ++q)
        conf.active[q] = true;
      unsigned done = 0, output_beats = 0;
      for (unsigned t = 0; t < 50; ++t) {
        VxmTile::Input vi;
        if (t == 0)
          vi.configure = conf;
        if (t == 1)
          vi.execute = true;
        for (unsigned stream = 0; stream < 32; ++stream)
          for (unsigned l = 0; l < VxmTile::kLanes; ++l) {
            const std::uint32_t value = fmt == 0   ? 0x3c00 + l
                                        : fmt == 1 ? 0x3f80 + l
                                                   : 0x3f801234 + l;
            const auto half = fmt == 2 && t == 3 ? value >> 16 : value & 65535;
            vi.stream[stream][l] = std::uint8_t(half >> ((stream % 2) * 8));
          }
        const auto &vo = tile.tick(vi);
        assert(!vo.fault);
        done += vo.done;
        for (unsigned stream = 0; stream < 16; stream += 2)
          if (vo.valid[stream]) {
            ++output_beats;
            for (unsigned l = 0; l < VxmTile::kLanes; ++l) {
              const auto half = unsigned(vo.bytes[stream][l]) |
                                (unsigned(vo.bytes[stream + 1][l]) << 8);
              const auto value = fmt == 0   ? 0x3c00 + l
                                 : fmt == 1 ? 0x3f80 + l
                                            : 0x3f801234 + l;
              assert(half == (fmt == 2 && t == 2 * length + 4 ? value >> 16
                                                              : value & 65535));
            }
          }
      }
      assert(done == 1);
      assert(output_beats == (fmt == 2 ? 4 : 2));
      assert(tile.idle());
    }
  // Stream independent operands through a resident chain. A two-beat
  // FP32 result must not retire a configuration until the last iteration.
  for (auto fmt : {Format::Bf16, Format::Fp32}) {
    ftlpu::VxmCommand c;
    auto &r = c.resident;
    r.config.global.compute = r.config.global.lhs = fmt;
    r.config.global.lhs_bits = fmt == Format::Fp32;
    r.config.active[0] = r.config.active[1] = true;
    r.config.words[0] = 32;
    c.immediate[0] = 0;
    r.count = 3;
    r.interval = 9;
    r.output_each = true;
    auto image = ftlpu::encode_vxm_program_image({{{0,c,false}}});
    const auto decoded = ftlpu::decode_vxm_program_image(image).first;
    assert(decoded.runs[0].command.resident.output_each);
    VxmController ctl;
    VxmController::Output ctrl;
    VxmTile tile;
    unsigned done=0, beats=0, launches=0, input_edge=0;
    for (unsigned t=0;t<55;++t) {
      VxmTile::Input in;
      auto pre = tile.output();
      in.configure = ctrl.load;
      in.execute = ctrl.execute && pre.execute_ready;
      in.phase = ctrl.phase;
      in.immediate = c.immediate;
      if (in.execute) { input_edge=t+1; ++launches; }
      if (launches && (t==input_edge || (fmt==Format::Fp32 && t==input_edge+1))) {
        const unsigned v = fmt==Format::Fp32 ? 0x3f801230+launches : 0x3f80+launches;
        for (auto s : {0,1,16,17})
          for (unsigned l=0;l<VxmTile::kLanes;++l)
            in.stream[s][l] = std::uint8_t(v >> (16*(t-input_edge)+8*(s%2)));
      }
      ctrl = ctl.tick(t==0 ? std::optional(r) : std::nullopt, tile.idle(), pre.execute_ready, pre.done);
      const auto &o = tile.tick(in);
      assert(!ctrl.fault && !o.fault);
      if (o.done) { assert(launches==3); ++done; }
      if (o.valid[0]) {
        const auto half = unsigned(o.bytes[0][0]) | (unsigned(o.bytes[1][0])<<8);
        assert(half==(fmt==Format::Fp32 ? (beats%2 ? 0x3f80 : 0x1231+beats/2) : 0x3f81+beats));
        ++beats;
      }
    }
    assert(done==1 && launches==3 && beats==(fmt==Format::Fp32 ? 6 : 3));
    r.accumulate=true;
    bool rejected=false;
    try { ftlpu::validate_vxm_command(c); }
    catch (const std::invalid_argument&) { rejected=true; }
    assert(rejected);
  }
  std::cout << "RTL_NATIVE_UNIT PASS float_pairs=50000 profiles=3\n";
}
