#pragma once
#include "ftlpu/vxm/group_wave.hpp"
#include "ftlpu/vxm/column_vector.hpp"
#include <utility>

namespace ftlpu::rtl {
// Fixed-length pipelines. Clock each edge, including bubbles. Row tags
// check synchronization and are never used to select stored data.
class VxmWaveEngine {
  using Vector=VxmTile::Vector;
  static constexpr unsigned lanes=VxmTile::kLanes;
  struct Token { Vector data{}, original{}; unsigned row{}; };
  struct Link {
    std::vector<std::optional<Token>> reg;
    std::optional<Token> latch;
    void advance(unsigned edge, bool scalar) {
      if (reg.empty()) return;
      auto &head=reg[edge%reg.size()];
      if (!scalar || head) latch=std::exchange(head,std::nullopt);
    }
    void put(unsigned edge,const Token &v) {
      auto &head=reg.at(edge%reg.size());
      if (head) throw std::logic_error("NVX3 link occupied");
      head=v;
    }
    const Token &read(unsigned row) const {
      if (!latch || latch->row!=row) throw std::logic_error("NVX3 missing row on link");
      return *latch;
    }
  };
  struct Unit {
    unsigned id;
    Link lhs,rhs,alu,egress;
    Vector acc{};
    unsigned reduced{};
    std::vector<Link*> targets;
  };
  std::vector<Unit> units_;
  unsigned count_,ii_,launched_{},pending_{},remaining_{};
  bool due(unsigned edge,unsigned t) const {
    return edge>=t && (edge-t)%ii_==0 && (edge-t)/ii_<count_;
  }
  static Vector read(const WaveInput &a,const Link &link,unsigned row) {
    Vector x{};
    if (a.kind==WaveSource::Literal) x.fill(a.bits);
    else if (a.kind==WaveSource::Original) x=link.read(row).original;
    else if (a.kind!=WaveSource::None) x=link.read(row).data;
    return x;
  }
  template<class Emit>
  void write(const WaveSlot &c,const Token &t, Emit &emit) {
    for (unsigned q=0;q<(c.bf16?1u:2u);++q) {
      std::array<std::uint16_t,lanes> pair;
      for (unsigned l=0;l<lanes;++l)
        pair[l]=std::uint16_t(vxmath::narrow(t.data[l],c.bf16?Format::Bf16:Format::Fp32)>>(16*q));
      emit(Hemisphere(c.destination/8),2*(c.destination%8+q),pair);
    }
    --remaining_;
  }
public:
  template<class Captures>
  VxmWaveEngine(const VxmWave &p,unsigned n,unsigned ii,Captures &samples):count_(n),ii_(ii) {
    std::array<unsigned,24> index{};
    units_.reserve(24);
    for (unsigned i=0;i<24;++i) if (p.slots[i].active) {
      index[i]=unsigned(units_.size());
      auto &u=units_.emplace_back();
      u.id=i;
      const auto &c=p.slots[i];
      u.alu.reg.resize(c.latency());
      if (c.emit) {
        u.egress.reg.resize(p.distance(c.destination/8,i));
        remaining_+=c.feedback(i) ? 1:n;
      }
    }
    for (auto &u:units_) {
      const auto &c=p.slots[u.id];
      auto bind=[&](const WaveInput &a,Link &path) {
        if (a.stream()) {
          unsigned d=a.index/16, pair=a.index%16;
          path.reg.resize(1+p.distance(d,u.id));
          for (unsigned k=0;k<(a.kind==WaveSource::Fp32?2u:1u);++k)
            samples[d][pair+k]=p.sample(u.id,a);
        } else if (a.link() && a.index!=u.id) {
          path.reg.resize(p.hops(a.index,u.id));
          units_[index[a.index]].targets.push_back(&path);
        }
      };
      bind(c.lhs,u.lhs);
      if (c.rhs!=c.lhs) bind(c.rhs,u.rhs);
    }
  }
  VxmWaveEngine(const VxmWaveEngine&)=delete;
  VxmWaveEngine(VxmWaveEngine&&)=default;

  template<class Take,class Emit>
  void tick(const VxmWave &p,unsigned edge,bool execute,const VxmTile &tile,bool timing,
            VxmTile::Output &out,std::uint8_t &sf,std::uint16_t &feedback,
            std::uint8_t &forwarded,Take take,Emit emit) {
    if (execute!=due(edge,3)) throw std::logic_error("NVX3 wave launch");
    launched_+=execute;
    for (auto &u:units_) {
      u.lhs.advance(edge,count_==1);
      u.rhs.advance(edge,count_==1);
      u.alu.advance(edge,false);
      u.egress.advance(edge,false);
    }
    for (auto &u:units_) {
      unsigned i=u.id;
      auto &c=p.slots[i];
      const bool reduce=c.feedback(i);
      if (u.egress.latch) write(c,*u.egress.latch,emit);
      if (u.alu.latch) {
        const auto &t=*u.alu.latch;
        --pending_;
        if (reduce) { u.acc=t.data; ++u.reduced; }
        for (auto path:u.targets) path->put(edge,t);
        if (c.emit && (!reduce || t.row+1==count_)) {
          if (u.egress.reg.empty()) write(c,t,emit);
          else u.egress.put(edge,t);
        }
      }
      auto sample=[&](const WaveInput &a,Link &path) {
        if (!a.stream() || !due(edge,p.sample(i,a))) return;
        unsigned d=a.index/16, q=a.index%16;
        Token t;
        t.row=(edge-p.sample(i,a))/ii_;
        auto lo=take(d,q);
        if (a.kind==WaveSource::Fp32) {
          auto hi=take(d,q+1);
          for (unsigned l=0;l<lanes;++l) t.data[l]=lo[l]|(std::uint32_t(hi[l])<<16);
        } else for (unsigned l=0;l<lanes;++l) t.data[l]=vxmath::widen(lo[l],Format::Bf16);
        t.original=t.data;
        path.put(edge,t);
      };
      sample(c.lhs,u.lhs);
      if (c.rhs!=c.lhs) sample(c.rhs,u.rhs);
      if (!due(edge,c.issue)) continue;
      Token t;
      t.row=(edge-c.issue)/ii_;
      if (t.row>=launched_) throw std::logic_error("NVX3 wave missing launch");
      auto x=read(c.lhs,u.lhs,t.row);
      t.original=c.lhs.link() ? u.lhs.read(t.row).original : x;
      Vector y{};
      if (reduce) {
        if (u.reduced!=t.row) throw std::logic_error("NVX3 accumulator edge");
        if (t.row) { feedback|=1u<<i; y=u.acc; }
        else if (c.opcode==5) y.fill(0xff800000u);
      } else y=c.rhs==c.lhs ? x:read(c.rhs,u.rhs,t.row);
      for (const auto &a:{c.lhs,c.rhs}) if (a.link())
        for (auto g=std::min(p.group(i),p.group(a.index));g<std::max(p.group(i),p.group(a.index));++g)
          forwarded|=1u<<g;
      if (i<16) {
        out.issued_stages|=1u<<i;
        if (c.opcode) out.arithmetic_stages|=1u<<i;
      } else sf|=1u<<(i-16);
      if (!timing) {
        // Vectorize only the lanes of this single issued ALU operation.
        // Group latency, link occupancy, SFU ports and row tags stay scalar.
        if (i<16) vxmath::basic_lanes(t.data,VxmOperation(c.opcode),x,y);
        else for (unsigned l=0;l<lanes;++l) {
          auto &v=t.data[l];
          unsigned f=c.opcode-6;
          const auto &bank=tile.group_luts(i-16,l)[f];
          bool fault=false;
          if (!f) v=VxmArithmetic::exp(Format::Fp32,x[l],bank,fault);
          else if (f<3) v=VxmArithmetic::reciprocal_or_rsqrt(f==2,Format::Fp32,x[l],bank,fault);
          else v=VxmArithmetic::log(Format::Fp32,x[l],bank,fault);
          if (fault) throw std::logic_error("NVX3 wave SFU arithmetic fault");
        }
        // The group port uses narrow/widen, including its NaN sign rule.
        if (c.bf16) for (auto &v:t.data)
          v=vxmath::widen(std::uint16_t(vxmath::narrow(v,Format::Bf16)),Format::Bf16);
      }
      u.alu.put(edge,t);
      ++pending_;
    }
    if (edge==p.last(count_,ii_)) {
      if (launched_!=count_ || pending_ || remaining_) throw std::logic_error("NVX3 wave drain");
      out.done=true;
    }
  }
};
} // namespace ftlpu
