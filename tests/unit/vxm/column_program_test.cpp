#include "ftlpu/vxm/program.hpp"
#include "ftlpu/vxm/column_engine.hpp"
#include <iostream>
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
  pipeline_arithmetic();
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
  x[15] = {true, O::Add, {S::Column,14}, {S::Stream,6,F::Bf16,0,2}, F::Bf16, false, 5};
  x[0] = {true, O::Multiply, {S::Column,15,F::Bf16}, {S::Immediate,0,F::Fp32,0x3f800000},
          F::Bf16, true, 20, 7};
  check(vxm_column_distance(15,0)==15 && vxm_column_result(x[0])==21);
  VxmProgram mixed{{{0,old,false},{60,c,true},{1024,old,false}}};
  auto image = encode_vxm_program_image(mixed,2);
  check(image.size()==66 && image[0]==0x3258564e);
  auto [back,rows] = decode_vxm_program_image(image);
  check(rows==2 && encode_vxm_program_image(back,rows)==image);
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
  bad([](auto &z){ z[0].lhs.format=F::Fp32; });
  bad([](auto &z){ z[0].lhs.index=0; });
  bad([](auto &z){ z[14].lhs={S::Column,0,F::Bf16}; });
  bad([](auto &z){ z[14].lhs.index=16; });
  bad([](auto &z){ z[14].lhs.source=S::None; });
  bad([](auto &z){ z[15].rhs.delay--; });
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
  y[1]={true,O::Special0,{S::Column,0,F::Bf16},{},F::Bf16,true,25,1};
  y[5]={true,O::Special0,{S::Column,0,F::Bf16},{},F::Bf16,true,32,2};
  validate_vxm_command(d); // adjacent SLs have independent LUT reads
  y[5].issue=33;
  rejects([&] { validate_vxm_command(d); });
  y[5].issue=35;
  validate_vxm_command(d);
  d.resident.interval=7;
  validate_vxm_command(d);
  y[5].issue=32;
  rejects([&] { validate_vxm_command(d); });
  d.resident.interval=1;
  y[5].issue=28;
  validate_vxm_command(d);
  y[5].issue=27;
  rejects([&] { validate_vxm_command(d); });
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
  check(encode_vxm_program_image(full).size()==3+4096*25);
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
}
