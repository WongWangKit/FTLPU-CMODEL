#include "ftlpu/vxm/program.hpp"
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
  rejects([&] { validate_vxm_command(d); });
  y[5].issue=35;
  validate_vxm_command(d);
  d.resident.interval=7;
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
