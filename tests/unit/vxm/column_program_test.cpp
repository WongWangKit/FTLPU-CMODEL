#include "ftlpu/vxm/program.hpp"
#include "ftlpu/vxm/column_engine.hpp"
#include <iostream>
#include <random>
using namespace ftlpu;
static int rejected;
template <class F> static void rejects(F fn) {
  try { fn(); } catch (const std::invalid_argument &) { ++rejected; return; }
  throw std::logic_error("invalid VXM image or program was accepted");
}
static void check(bool ok) {
  if (!ok) throw std::logic_error("VXM column test failed");
}
#ifdef FTLPU_EXPERIMENTAL_VXM_COLUMNS
static void column_lut_ports() {
  using S = VxmColumnSource;
  using O = rtl::VxmOperation;
  using F = rtl::Format;
  auto pair = [](O op, unsigned a, unsigned b, bool allowed) {
    VxmColumnProgram p{};
    p.columns[a] = {true, op, {S::Stream, 0}, {}, F::Bf16, true, 37, 0};
    p.columns[b] = {true, op, {S::Stream, 8}, {}, F::Bf16, true, 37, 4};
    auto validate = [&] { validate_vxm_columns(p, 320, 1); };
    if (allowed)
      validate();
    else
      rejects(validate);
    p.columns[b].issue += 319;
    if (allowed)
      validate();
    else
      rejects(validate);
    ++p.columns[b].issue;
    validate();
  };
#if defined(FTLPU_EXPERIMENTAL_VXM_DUAL_LUT) || defined(FTLPU_EXPERIMENTAL_VXM_ALL_SPECIAL)
  constexpr bool dual = true;
#else
  constexpr bool dual = false;
#endif
  pair(O::Special0, 1, 9, dual);
  pair(O::Special0, 3, 11, dual);
  pair(O::Special0, 1, 5, kVxmAllColumnSpecial);
  pair(O::Special0, 11, 15, kVxmAllColumnSpecial);
  pair(O::Special1, 3, 11, kVxmAllColumnSpecial);
  pair(O::Log, 3, 11, kVxmAllColumnSpecial);
}

// Pure codec/placement checks. No clock or data-path simulation is required.
static void column_function_codec() {
  using S = VxmColumnSource;
  using O = rtl::VxmOperation;
  using F = rtl::Format;
  for (unsigned f=0; f<4; ++f) {
    VxmCommand cmd;
    cmd.resident.count=320;
    cmd.resident.interval=1;
    cmd.resident.output_each=true;
    auto &p=cmd.columns.emplace();
    unsigned ports=0;
    for (unsigned j=0; j<16; ++j) {
      // Eight independent pairs. All sixteen columns issue together on
      // rows in the steady-state range, only the second in each pair emits.
      const bool odd=j%2;
      auto &c=p.columns[j];
      c={true,O::Special0,odd?VxmColumnInput{S::Column,j-1}:
                             VxmColumnInput{S::Stream,j,F::Bf16},
          {},odd?F::Bf16:F::Fp32,odd,odd?45u:37u,odd?j/2:0u};
      c.special_function=f;
      if (kVxmAllColumnSpecial) {
        check(vxm_column_lut_port(j,f)==4*j+f);
        ++ports;
      }
    }
    if (!kVxmAllColumnSpecial) {
      rejects([&] { validate_vxm_command(cmd); });
      continue;
    }
    check(ports==16 && vxm_column_last_result(p,320,1)==371);
    VxmProgram full{{{0,cmd,false}}};
    auto image=encode_vxm_program_image(full);
    check(image.size()==41 && image[0]==0x3258564e);
    auto decoded=decode_vxm_program_image(image);
    check(encode_vxm_program_image(decoded.first)==image);
    for (unsigned j=0; j<16; ++j) {
      check((image[9+2*j]&15)==9+f);
      check(decoded.first.runs[0].command.columns->columns[j].special_function==f);
    }
    for(unsigned op:{6u,13u,14u,15u}) {
      auto bad=image;
      bad[9]=(bad[9]&~15u)|op;
      rejects([&] { decode_vxm_program_image(bad); });
    }
    auto bad=cmd;
    bad.columns->columns[1].output_pair=1;
    rejects([&] { validate_vxm_command(bad); });
    bad=cmd;
    bad.columns->columns[0].special_function=5;
    rejects([&] { validate_vxm_command(bad); });
    bad=cmd;
    bad.columns->columns[0].op=O::Log;
    rejects([&] { validate_vxm_command(bad); });
    bad=cmd;
    ++bad.columns->columns[1].issue;
    rejects([&] { validate_vxm_command(bad); });
  }
}

static void fixed_hops(unsigned ii) {
  using namespace ftlpu::rtl;
  using S = VxmColumnSource;
  using O = VxmOperation;
  VxmCommand cmd;
  cmd.resident.count = 12;
  cmd.resident.interval = ii;
  cmd.resident.output_each = true;
  auto &p = cmd.columns.emplace();
  p.first_column = 1;
  auto &c = p.columns;
  // C1 feeds three taps. At C8 the original value and its absolute
  // value must arrive together, even when consecutive rows are in flight.
  c[1] = {true,O::Bypass,{S::Stream,0},{},Format::Fp32,false,3};
  c[2] = {true,O::Negate,{S::Column,1},{},Format::Fp32,false,4};
  c[3] = {true,O::Max,{S::Column,1},{S::Column,2},Format::Fp32,false,5};
  c[8] = {true,O::Multiply,{S::Column,1},{S::Column,3},Format::Fp32,true,10};
  VxmColumnEngine engine;
  VxmTile tile;
  auto value = [](unsigned r) { return (r % 2 ? -1.f : 1.f) * float(r + 1); };
  const auto last = vxm_column_last_result(p,cmd.resident.count,ii);
  for (unsigned t = 0; t <= last; ++t) {
    const bool sample = t >= 2 && (t-2)%ii == 0 && (t-2)/ii < cmd.resident.count;
    VxmTile::Input in{};
    if (sample) {
      auto bits = std::bit_cast<unsigned>(value((t-2)/ii));
      for (unsigned b = 0; b < 4; ++b)
        in.stream[b].fill(std::uint8_t(bits >> (8*b)));
    }
    const auto &out = engine.tick(t,p,cmd.resident,t==0,sample,in,tile);
    const bool emit = t >= 11 && (t-11)%ii == 0;
    check(out.done == (t == last));
    for (unsigned b = 0; b < 4; ++b) {
      check(out.consume[b] == sample && out.valid[b] == emit);
      if (emit) {
        const auto row = (t-11)/ii;
        auto bits = std::bit_cast<unsigned>(value(row)*float(row+1));
        check(out.bytes[b][0] == std::uint8_t(bits >> (8*b)));
      }
    }
  }
  check(engine.idle());
  // Even a caller bypassing image decoding cannot hold a tap one edge.
  ++c[8].issue;
  rejects([&] { engine.tick(0,p,cmd.resident,true,false,VxmTile::Input{},tile); });
}

static void column_vector_math() {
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
          check(out[i] == vxmath::basic(op, F::Fp32, a[i], b[i]));
      }
      out = a;
      vxmath::convert_lanes(out, F::Fp32, F::Bf16);
      for (unsigned i=0; i<a.size(); ++i) {
        check(out[i] == vxmath::convert(true, F::Fp32, F::Bf16, a[i]).bits);
        a[i] = 0xa5000000u | std::uint32_t(t*a.size()+i);
      }
      out = a;
      vxmath::convert_lanes(out, F::Bf16, F::Fp32);
      for (unsigned i=0; i<a.size(); ++i)
        check(out[i] == vxmath::convert(true, F::Bf16, F::Fp32, a[i]).bits);
    }
  };
  run(8192);
#ifdef FTLPU_X86_DOT
  const auto before = _mm_getcsr();
  for (const unsigned control : {0u, 0x2000u, 0x4000u, 0x6000u, 0x8000u, 0x0040u, 0x8040u}) {
    _mm_setcsr((before & ~0xe040u) | control);
    run(512);
    check(_mm_getcsr() == ((before & ~0xe040u) | control));
  }
  _mm_setcsr(before);
#endif
}

static void pipeline_arithmetic() {
  using namespace ftlpu::rtl;
  using O = VxmOperation;
  LaneLuts tables{};
  for (auto &t : tables)
    t.configured = true;
  tables[0].row.fill(1u << 25);
  tables[1].row.fill(0x8000);
  tables[2].row.fill(0x8000);
  tables[3].row.fill(1u << 21);
  constexpr unsigned rows = 35;
  const auto run = [&](unsigned col, O op, unsigned mask, unsigned latency) {
    check(vxm_column_initiation_interval(op) == 1 && vxm_operation_cycles(op) == latency);
    VxmColumnAlu pipeline(col);
    std::array<VxmAlu::Result, rows> expected;
    constexpr unsigned data[]{0x3f800000,0x3fc00000,0x3f000000,0xc0000000,
                              0x7fc00001,0x7f800000,0xff800000,0x80000000};
    for (unsigned cycle = 0; cycle < rows + latency - 1; ++cycle) {
      std::optional<VxmAlu::Request> r;
      if (cycle < rows) {
        r = VxmAlu::Request{op, Format::Fp32, data[cycle % 8], 0x3fc00000, std::uint16_t(cycle)};
        VxmAlu legacy(col);
        auto y = legacy.tick(r, tables);
        for (unsigned k = 1; k < latency; ++k) {
          check(!y);
          y = legacy.tick({}, tables);
        }
        expected[cycle] = y.value();
      }
      const auto y = pipeline.tick(r, tables);
      unsigned active = 0;
      for (unsigned k = 0; k < latency; ++k)
        if (cycle - k < rows)
          active |= mask & (1u << k);
      check(active == pipeline.multiplier_stages());
      check(bool(y) == (cycle + 1 >= latency));
      if (y) {
        const auto &z = expected[cycle + 1 - latency];
        check(y->tag == z.tag && y->bits == z.bits && y->fault == z.fault);
      }
    }
    check(pipeline.idle() && !pipeline.tick({}, tables));
  };
  run(0,O::Add,0,1);
  run(1,O::Multiply,0x01,2);
  run(1,O::Special0,0xfb,8);
  run(3,O::Special0,0x26,8);
  run(3,O::Special1,0x56,8);
  run(3,O::Log,0x7e,8);
  VxmColumnAlu collision(1);
  const VxmAlu::Request exp{O::Special0,Format::Fp32,0x3f800000,0,42};
  VxmAlu legacy(1);
  check(!legacy.tick(exp,tables) && !legacy.ready());
  check(!collision.tick(exp,tables));
  for (unsigned i=1;i<6;++i) check(!collision.tick({},tables));
  bool caught = false;
  try {
    // Both would retire on edge 7.
    collision.tick(VxmAlu::Request{O::Multiply,Format::Fp32},tables);
  } catch (const std::logic_error &) { caught = true; }
  check(caught && !collision.tick({},tables) && collision.tick({},tables)->tag == 42);
  VxmColumnAlu fault(1);
  tables[0].configured = false;
  check(!fault.tick(exp,tables));
  tables[0].configured = true;
  for (unsigned i=1;i<7;++i) check(!fault.tick({},tables));
  check(fault.tick({},tables).value().fault);
}
#endif
int main() {
  VxmCommand old;
  old.resident.config.active[0] = old.resident.config.active[1] = true;
  VxmProgram legacy{{{3, old, false}}};
  auto encoded = encode_vxm_program_image(legacy);
  std::vector<std::uint32_t> expected{0x3158564e,1,1,3,0,0,3,1,1,2};
  expected.resize(28);
  check(encoded == expected);
  encoded[0] = 0x3258564e;
  rejects([&] { decode_vxm_program_image(encoded); });
#ifdef FTLPU_EXPERIMENTAL_VXM_COLUMNS
  column_lut_ports();
  column_function_codec();
  pipeline_arithmetic();
  column_vector_math();
  fixed_hops(1);
  fixed_hops(3);
  {
    using namespace ftlpu::rtl;
    using S=VxmColumnSource;
    VxmCommand r;
    r.resident.count=4;
    r.resident.interval=1;
    r.resident.output_each=true;
    auto &p=r.columns.emplace();
    p.columns[0]={true,VxmOperation::Add,{S::Stream,0},{S::Column,0},Format::Fp32,true,3,0};
    p.columns[1]={true,VxmOperation::Max,{S::Stream,0},{S::Column,1},Format::Fp32,true,3,4};
    validate_vxm_command(r);
    auto image=encode_vxm_program_image(VxmProgram{{{0,r,false}}});
    check(encode_vxm_program_image(decode_vxm_program_image(image).first)==image);
    VxmColumnEngine engine;
    VxmTile tile;
    // Reuse the same controller and registers with a negative second row set.
    for(float sign : {1.f,-1.f}) {
      for(unsigned t=0;t<=6;++t) {
        VxmTile::Input in;
        if(t>=2 && t<6) {
          auto bits=std::bit_cast<unsigned>(sign*float(t-1));
          for(unsigned b=0;b<4;++b) in.stream[b].fill(std::uint8_t(bits>>(8*b)));
          auto mask=engine.required_streams(t);
          for(unsigned i=0;i<32;++i) check(mask[i]==(i<4));
        }
        const auto &out=engine.tick(t,p,r.resident,t==0,t>=2 && t<6,in,tile);
        for(unsigned b=0;b<16;++b)
          check(out.valid[b]==(t==6 && b%8<4));
        if(t==6) for(unsigned b=0;b<4;++b) {
          check(out.bytes[b][0]==std::uint8_t(std::bit_cast<unsigned>(10.f*sign)>>(8*b)));
          check(out.bytes[8+b][0]==std::uint8_t(std::bit_cast<unsigned>(sign>0?4.f:-1.f)>>(8*b)));
        }
      }
      check(engine.idle());
    }
    auto invalid=[&](auto change) {
      auto bad=r;
      change(bad.columns->columns);
      rejects([&]{validate_vxm_command(bad);});
    };
    invalid([](auto &x){x[0].rhs.index=1;});
    invalid([](auto &x){x[1].lhs.index=1;});
    invalid([](auto &x){x[1].lhs={S::Stream,1,Format::Bf16};});
    invalid([](auto &x){x[1].output_pair=0;});
    invalid([](auto &x){x[1].op=VxmOperation::Multiply;});
    invalid([](auto &x){x[1].lhs={S::Column,0};});
  }
  using S = VxmColumnSource;
  using O = rtl::VxmOperation;
  using F = rtl::Format;
  VxmCommand c;
  c.resident.count = 3;
  c.resident.interval = 8;
  c.resident.output_each = true;
  auto &p = c.columns.emplace();
  p.first_column = 14;
  auto &x = p.columns;
  const VxmColumnInput a{S::Stream, 6, F::Bf16};
  x[14] = {true, O::Multiply, a, a, F::Fp32, false, 3};
  x[15] = {true, O::Add, {S::Column,14}, {S::Stream,7,F::Bf16}, F::Bf16, false, 5};
  x[0] = {true, O::Multiply, {S::Column,15,F::Bf16}, {S::Immediate,0,F::Fp32,0x3f800000},
          F::Bf16, true, 20, 7};
  check(vxm_column_distance(15,0)==15 && vxm_column_result(x[0])==21);
  VxmProgram mixed{{{0,old,false},{60,c,true},{1024,old,false}}};
  auto image = encode_vxm_program_image(mixed,2);
  check(image.size()==66 && image[0]==0x3258564e);
  auto [back,rows] = decode_vxm_program_image(image);
  check(rows==2 && encode_vxm_program_image(back,rows)==image);
  // The mixed image starts its column record at word 28. The first two
  // payloads are C0 (+6..8) and C14 (+9..10). Neither operand may delay.
  for (unsigned bit : {7u, 13u, 21u, 27u}) {
    auto changed = image;
    changed.at(28 + 10) |= 1u << bit;
    rejects([&] { decode_vxm_program_image(changed); });
  }
  auto late = image;
  late.at(28 + 6) += 1u << 9; // C0 one edge after C15's return arrives.
  rejects([&] { decode_vxm_program_image(late); });
  VxmProgramQueue q;
  q.install(back,rows);
  q.launch();
  for (unsigned i=0;i<=1024;++i) {
    const auto v=q.tick(true);
    check(v.has_value()==(i==0 || i==60 || i==1024));
    if (i==60) check(v->columns && v->resident.count==6);
  }
  check(q.done());
  for (unsigned i=0;i<image.size();++i)
    rejects([&] { decode_vxm_program_image({image.begin(),image.begin()+i}); });
  for (unsigned i : {28u+1,28u+4,28u+5,28u+6,28u+7}) {
    auto changed=image;
    changed[i]|=1u<<31;
    rejects([&] { decode_vxm_program_image(changed); });
  }
  auto bad=[&](auto mutate) {
    auto d=c;
    mutate(d.columns->columns);
    rejects([&] { validate_vxm_command(d); });
  };
  bad([](auto &z){ z[0].issue--; });
  bad([](auto &z){ z[0].issue++; });
  bad([](auto &z){ z[0].rhs={S::Stream,8,F::Bf16,0,16}; });
  bad([](auto &z){ z[15].issue++; z[0].issue++; });
  bad([](auto &z){ z[0].lhs.format=F::Fp32; });
  bad([](auto &z){ z[0].lhs.index=0; });
  bad([](auto &z){ z[14].lhs={S::Column,0,F::Bf16}; });
  bad([](auto &z){ z[14].lhs.index=16; });
  bad([](auto &z){ z[14].lhs.source=S::None; });
  bad([](auto &z){ z[15].rhs.delay=1; });
  bad([](auto &z){ z[15].rhs.delay=127; });
  bad([](auto &z){ z[15].rhs.index=6; });
  bad([](auto &z){ z[15].rhs={S::Stream,6,F::Bf16,0,2}; });
  bad([](auto &z){ z[15].rhs.delay=128; });
  bad([](auto &z){ z[15].rhs.bits=1; });
  bad([](auto &z){ z[14].op=O::Special0;z[14].rhs={}; });
  bad([](auto &z){ z[14].op=O::Negate; });
  bad([](auto &z){ z[0].issue+=128; });
  bad([](auto &z){ z[0].output_pair=8; });
  bad([](auto &z){ z[0].emit=false;z[0].output_pair=0; });
  bad([](auto &z){ z[0].output=F::Fp32; });
  bad([](auto &z){ z[1].issue=1; });
  bad([](auto &z){ z[1]=z[0];z[1].issue+=8; });
  bad([](auto &z){ z[14].op=O(255); });
  bad([](auto &z){ z[0].rhs.index=1; });
  auto overlap=mixed;
  overlap.runs[2].start=60+vxm_column_last_result(p,6,8)+hw::kTileRows;
  rejects([&] { validate_vxm_program(overlap,2); });
  overlap.runs[2].start++;
  validate_vxm_program(overlap,2);
  auto d=c;
  auto &y=d.columns->columns;
  // Use independent, just-in-time streams to isolate LUT conflicts.
  y[1]={true,O::Special0,{S::Stream,8,F::Bf16},{},F::Bf16,true,25,1};
  y[5]={true,O::Special0,{S::Stream,9,F::Bf16},{},F::Bf16,true,32,2};
  validate_vxm_command(d); // adjacent SLs have independent LUT reads
  y[5].issue=33;
  auto check_same_function=[&] {
    if (kVxmAllColumnSpecial) validate_vxm_command(d);
    else rejects([&] { validate_vxm_command(d); });
  };
  check_same_function();
  y[5].issue=35;
  validate_vxm_command(d);
  d.resident.interval=7;
  validate_vxm_command(d);
  y[5].issue=32;
  check_same_function();
  d.resident.interval=1;
  y[5].issue=28;
  validate_vxm_command(d);
  y[5].issue=27;
  check_same_function();
  y[5].issue=28;
  d.resident.interval=0;
  rejects([&] { validate_vxm_command(d); });
  d=c;
  d.immediate[1]=0;
  rejects([&] { validate_vxm_command(d); });
  d=c;
  d.phase.emplace();
  rejects([&] { validate_vxm_command(d); });
  d=c;
  d.resident.config.active[0]=true;
  rejects([&] { validate_vxm_command(d); });
  auto large=c;
  for (unsigned j=0;j<16;++j)
    large.columns->columns[j]={true,O::Bypass,{S::Immediate}, {},F::Bf16,true,3+j,j/2};
  VxmProgram full;
  for (unsigned i=0;i<4096;++i)
    full.runs.push_back({128*i,old,false});
  // Check physical capacity before dictionary compression. The public
  // encoder represents these identical NVX1 commands as one repeated call.
  check(encode_plain_vxm_image(full).size()==3+4096*25);
  const auto repeated = encode_vxm_program_image(full);
  check(repeated.size() == 4+24+3 && repeated[2] == (kVxmDictionary | 4096));
  q.install_image(repeated);
  q.launch();
  for (unsigned i=0; i<4096; ++i) {
    const auto gap = q.quiet_edges(128);
    check(gap == (i ? 127u : 0u));
    q.advance_quiet(gap);
    check(q.quiet_edges(1) == 0 && q.tick(true).has_value());
  }
  check(q.done());
  full.runs.back().command=large;
  rejects([&] { validate_vxm_program(full); });
  full.runs.pop_back();
  full.runs.back().command=large;
  rejects([&] { validate_vxm_program(full); });
  full.runs.pop_back();
  full.runs.back().command=large;
  validate_vxm_program(full);
#endif
  std::cout<<"VXM codec OK ("<<rejected<<" rejected)\n";
  return 0;
}
