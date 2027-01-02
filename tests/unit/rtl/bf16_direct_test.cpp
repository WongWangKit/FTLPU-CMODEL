#include "ftlpu/mxm/native_core.hpp"
#include <iomanip>
#include <iostream>

using namespace ftlpu::rtl;
constexpr auto lo = Config::raw_weight_lo, hi = Config::raw_weight_hi;
static constexpr auto terms = ftlpu::hw::kLanesPerTile;
static void check(bool ok, const char *message) {
  if (!ok) throw std::logic_error(message);
}

// Observe the link actually sampled by the first Supercell. MxmCore uses
// the same previous-output / next-input clock-edge convention.
static void run(bool column, bool buffer) {
  WeightDequantizer ingress;
  Supercell cell;
  const int beats = column ? 1 : 32;
  for (int t=0; t<beats+3; ++t) {
    WeightDequantizer::Streams sr;
    WeightDequantizer::Input in;
    if (t<beats) {
      in.dequant = DequantInstruction::decode(6);
      in.weight_buffer = buffer;
      for (unsigned l=0;l<terms;++l) {
        const auto v=std::uint16_t(0x8000+t*259+l*43);
        sr[lo].push_back(v & 255);
        sr[hi].push_back(v >> 8);
      }
    }
    Supercell::Input link;
    link.weight=ingress.output().weight;
    const auto &out=ingress.tick(in,sr);
    const auto &captured=cell.tick(link);
    check(!out.fault && !captured.fault && out.accepted==(t<beats),"accept/fault");
    for (unsigned s=0;s<out.consume.size();++s)
      check(out.consume[s]==((t<beats && (s==lo || s==hi)) ? (0xffffffffu >> (32-terms)) : 0u),"non-atomic consume");
    check(captured.weight_accepted==(t>=2 && t<beats+2),"wrong first-cell edge");
    if (captured.weight_accepted) {
      check(link.weight->buffer==buffer,"wrong buffer");
      for (unsigned l=0;l<terms;++l) {
        const auto v=link.weight->values.at(l);
        check(v==std::uint16_t(0x8000+(t-2)*259+l*43),"wrong BF16 bits");
        std::cout<<"DIRECT "<<column<<" "<<buffer<<" "<<t-2<<" "<<t<<" "<<l<<" "
                 <<std::hex<<std::setw(4)<<std::setfill('0')<<v<<std::dec<<"\n";
      }
    }
  }
}
int main() try {
  for (bool column:{false,true}) for (bool b:{false,true}) run(column,b);
  for (unsigned missing : {lo,hi}) {
    WeightDequantizer dq;
    WeightDequantizer::Streams sr;
    sr[lo].assign(terms,0xff); sr[hi].assign(terms,0x7f); sr[missing][3].reset();
    WeightDequantizer::Input in;
    in.dequant=DequantInstruction::decode(6);
    const auto &o=dq.tick(in,sr);
    check(o.fault && !o.accepted && !o.consume[lo] && !o.consume[hi] && dq.idle(),"partial lane accepted");
  }
  // The quantized path has two more pipeline stages. Directed overlap
  // must fault and suppress both writes to the single destination port.
  WeightDequantizer ingress;
  WeightDequantizer::Streams streams;
  for (auto &sr : streams) sr.assign(terms,0x3f);
  WeightDequantizer::Input in;
  in.load=ParamLoadInstruction{};
  check(ingress.tick(in,streams).parameter_accepted,"missing parameters");
  in.load.reset(); in.dequant=DequantInstruction{};
  check(ingress.tick(in,streams).accepted,"quantized beat rejected");
  ingress.tick({});
  in.dequant=DequantInstruction::decode(6);
  check(ingress.tick(in,streams).accepted,"direct beat rejected");
  const auto &conflict=ingress.tick({});
  check(conflict.fault && !conflict.weight,"mixed-format write collision not suppressed");
  try { DequantInstruction::decode(7); }
  catch (const std::invalid_argument &) { return 0; }
  throw std::logic_error("reserved word accepted");
} catch (const std::exception &ex) {
  std::cerr<<ex.what()<<"\n"; return 1;
}
