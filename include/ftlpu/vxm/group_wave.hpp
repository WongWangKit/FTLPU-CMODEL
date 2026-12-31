#pragma once
#include "ftlpu/core/hemisphere.hpp"
#include "ftlpu/vxm/resident_controller.hpp"
#include <bit>
#include <map>

namespace ftlpu {
// NVX3 independent issue. Slots 0..15 are basic ALUs, 16..23 are SFUs.
// A pair address is side*16 + local pair. Slots have no programmable delay.
enum class WaveSource : unsigned { None, Bf16, Fp32, Result, Literal, Original };
struct WaveInput {
  WaveSource kind{};
  unsigned index{}, bits{};
  bool stream() const { return kind == WaveSource::Bf16 || kind == WaveSource::Fp32; }
  bool link() const { return kind == WaveSource::Result || kind == WaveSource::Original; }
  bool operator==(const WaveInput &) const = default;
};
struct WaveSlot {
  bool active{};
  unsigned opcode{}, issue{}; // 0..5 basic, 6..9 EXP/RCP/RSQRT/LOG
  WaveInput lhs{}, rhs{};
  bool bf16{}, emit{};
  unsigned destination{}; // side*8 + local output pair
  bool feedback(unsigned s) const {
    return rhs.kind == WaveSource::Result && rhs.index == s;
  }
  unsigned latency() const {
    return rtl::vxm_operation_cycles(rtl::VxmOperation(std::min(6u, opcode)));
  }
  unsigned retire() const { return issue + latency(); }
  bool operator==(const WaveSlot &) const = default;
};

struct VxmWave {
  std::array<WaveSlot,24> slots{};
  bool operator==(const VxmWave &) const = default;
  static unsigned group(unsigned s) { return s < 16 ? s / 2 : s - 16; }
  static unsigned hops(unsigned s, unsigned t) {
    const auto a=group(s), b=group(t);
    return std::max(1u, a>b ? a-b : b-a);
  }
  static unsigned distance(unsigned side, unsigned s) {
    return side ? group(s) : 7-group(s);
  }
  unsigned sample(unsigned s, const WaveInput &a) const {
    return slots[s].issue - 1 - distance(a.index/16,s);
  }
  unsigned output(unsigned s) const {
    return slots[s].retire() + distance(slots[s].destination/8,s);
  }
  unsigned last(unsigned n, unsigned ii) const {
    unsigned edge=0;
    for (unsigned i=0;i<24;++i)
      if (slots[i].emit) edge=std::max(edge,output(i));
    return edge+(n-1)*ii;
  }
  void validate(unsigned n, unsigned ii) const {
    using S=WaveSource;
    if (!n || n>kVxmResidentMaxCount || !ii || ii>255)
      throw std::invalid_argument("NVX3 wave repeat");
    unsigned inputs=0, outputs=0, used=0;
    unsigned tracks[2][7]{}, taps[8]{}, writes[8]{};
    // A direction is named by its source. External and result traffic
    // share the same 16 tracks on every traversed boundary.
    auto route=[&](unsigned side,unsigned g,unsigned pairs,bool result=false) {
      for (unsigned i=0;i<7;++i)
        if ((i<g)==bool(side) && (tracks[side^unsigned(result)][i]+=pairs)>16)
          throw std::invalid_argument("NVX3 internal SR capacity");
    };
    for (unsigned i=0;i<24;++i) {
      const auto &c=slots[i];
      if (!c.active) {
        if (c!=WaveSlot{}) throw std::invalid_argument("NVX3 inactive slot");
        continue;
      }
      if (c.issue<4 || c.issue>1023 || c.opcode>9 || (i>=16)!=(c.opcode>=6))
        throw std::invalid_argument("NVX3 slot timing or opcode");
      bool binary=c.opcode==1 || c.opcode==2 || c.opcode==3 || c.opcode==5;
      if (!binary && c.rhs!=WaveInput{}) throw std::invalid_argument("NVX3 unary RHS");
      for (auto a:{&c.lhs,&c.rhs}) {
        if (a==&c.rhs && (!binary || c.lhs==c.rhs)) continue;
        if (a->kind==S::Literal && !a->index) continue;
        if (a->bits) throw std::invalid_argument("NVX3 unexpected literal");
        unsigned j=a->index;
        if (a->stream()) {
          unsigned w=a->kind==S::Fp32 ? 2:1;
          if (j>=32 || j%w || c.issue<5+distance(j/16,i) ||
              (inputs & (((1u<<w)-1)<<j)) || (taps[group(i)]+=w)>4)
            throw std::invalid_argument("NVX3 input timing, tap width or alias");
          inputs|=((1u<<w)-1)<<j;
          route(j/16,group(i),w);
        } else if (a->link() && j<24 && slots[j].active) {
          if (j==i && a==&c.rhs && c.feedback(i) && c.emit && !c.bf16 &&
              (c.opcode==1 || c.opcode==5)) continue;
          auto arrival=slots[j].retire()+hops(j,i);
          // A scalar has a single producer value in the physical latch.
          // A row train must consume the register on the arrival edge.
          if (slots[j].feedback(j) || c.issue<arrival || (n>1 && c.issue!=arrival))
            throw std::invalid_argument("NVX3 FP32 link arrival");
          used|=1u<<j;
        } else throw std::invalid_argument("NVX3 operand");
      }
      unsigned j=c.destination, w=c.bf16 ? 1:2;
      if (c.emit) {
        if (j>=16 || j%w || (outputs & (((1u<<w)-1)<<j)) || (writes[group(i)]+=w)>2)
          throw std::invalid_argument("NVX3 output tap width or alias");
        outputs|=((1u<<w)-1)<<j;
        route(j/8,group(i),w,true);
      } else if (j) throw std::invalid_argument("NVX3 disabled output");
    }
    if (!outputs) throw std::invalid_argument("NVX3 missing wave output");
    for (unsigned i=0;i<24;++i)
      if (slots[i].active && !slots[i].emit && !(used>>i&1))
        throw std::invalid_argument("NVX3 unused result");
  }
};

using WaveWords=std::vector<std::uint32_t>;
using WaveTable=std::map<WaveWords,unsigned>;
inline WaveWords wave_words(const VxmWave &p) {
  WaveWords w{0};
  for (unsigned i=0;i<24;++i) {
    const auto &c=p.slots[i];
    if (!c.active) continue;
    w[0]|=1u<<i;
    w.push_back(c.opcode | (c.issue<<4) | (c.bf16<<14) | (c.emit<<15) | (c.destination<<16));
    auto wire=[](WaveInput a){return unsigned(a.kind)|(a.index<<3);};
    w.push_back(wire(c.lhs)|(wire(c.rhs)<<8));
    for (auto &a:{c.lhs,c.rhs}) if (a.kind==WaveSource::Literal) w.push_back(a.bits);
  }
  return w;
}
inline constexpr unsigned kWaveTag=0x10000003;
inline void encode_wave(WaveWords &w, WaveTable &table, const VxmWave &p,
                        unsigned n,unsigned ii,bool per_token) {
  auto key=wave_words(p);
  auto [it,added]=table.emplace(key,unsigned(table.size()));
  w.push_back(kWaveTag | n<<2 | ii<<12 | unsigned(per_token)<<27);
  if (added) w.insert(w.end(),key.begin(),key.end());
  else w.push_back(0x80000000u|it->second);
}
template<class Get>
VxmWave decode_wave(Get &get,std::vector<VxmWave> &table) {
  auto mask=get();
  if (mask>>31) {
    if ((mask&0x7fffffffu)>=table.size()) throw std::invalid_argument("NVX3 undefined template");
    return table[mask&0x7fffffffu];
  }
  if (mask>>24) throw std::invalid_argument("NVX3 slot mask");
  auto &p=table.emplace_back();
  for (unsigned i=0;i<24;++i) if (mask>>i&1) {
    auto &c=p.slots[i];
    auto t=get(0xfffff), data=get(0xffff);
    c.active=true; c.opcode=t&15; c.issue=(t>>4)&1023;
    c.bf16=t>>14&1; c.emit=t>>15&1; c.destination=t>>16;
    for (auto a:{&c.lhs,&c.rhs}) {
      a->kind=WaveSource(data&7); a->index=(data>>3)&31;
      if (a->kind==WaveSource::Literal) a->bits=get();
      data>>=8;
    }
  }
  return p;
}
} // namespace ftlpu
