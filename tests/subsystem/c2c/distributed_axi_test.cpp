#include "ftlpu/system/dual_chip_c2c_system.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <iostream>
#include <memory>
using namespace ftlpu;
namespace {
static_assert(AxiProfile::distributed && hw::kTileRows == 4 && hw::kLanesPerTile == 8);
static_assert(hw::kMemSliceColumns == 52 && hw::kMemBanksPerSlice == 2);
static_assert(hw::kSramDepthRows == 2048 || hw::kSramDepthRows == 8192);
static_assert(hw::config::kDmaFifoDepthVectors == 16 && AxiProfile::data_rx_beats == 128 &&
              pins::i_rx_beats == 16 && pins::d_tx_beats == 16);
void check(bool b,const char* s) {if(!b) throw std::runtime_error(s);}
template<class F> void rejects(F f) {
    try { f(); } catch(const std::exception&) {return;}
    throw std::runtime_error("invalid request accepted");
}
C2cVector pattern(unsigned n) {
    C2cVector v;
    for(unsigned t=0;t<4;++t) for(unsigned l=0;l<8;++l)
        v.payload[t][l]=1+(13*n+8*t+l)%253;
    return v;
}
void service() {
    Ddr4Config cfg;
    check(cfg.lpu_clock_hz == 500000000 && cfg.request_queue_depth == 256 &&
          cfg.peak_bandwidth_bytes_per_second == 51200000000ULL, "main DDR profile changed");
    check(cfg.bank_timing && cfg.transfer_channels==16, "real BANKED target not selected");
    cfg.read_latency_cycles=cfg.write_latency_cycles=0;
    cfg.read_latency_jitter_cycles=cfg.write_latency_jitter_cycles=0;
    cfg.locality=true;
    Ddr4Model d(cfg);
    for(auto a:{0u,32u,256u,262144u}) d.request_read(a);
    for(unsigned i=0;i<20;++i) d.tick();
    auto& h=d.histogram();
    check(h.at({false,0,1,0,4})==1 && h.at({false,0,0,0,0})==1 &&
          h.at({false,0,1,2,7})==1 && h.at({false,0,2,0,10})==1,"conditional latency");
    cfg.locality=false;cfg.peak_bandwidth_bytes_per_second=51200000000ULL;
    Ddr4Model fixture(cfg);
    for(unsigned p=0;p<32;++p) fixture.request_read(p*256);
    for(unsigned i=0;i<5;++i) {
        fixture.tick();
        for(unsigned c=0;c<2;++c) {
            unsigned n=0;
            for(auto g:fixture.grants()) n+=g.channel==c;
            auto phase=(i+2*c)%5;
            check(n==1+(phase==1 || phase==3 || phase==4),"fixture service phase");
        }
    }
}
void read_order() {
    struct Result {std::size_t hol,cycles; std::vector<unsigned> ids;};
    auto run=[](bool ordered,unsigned stride) {
        Ddr4Config cfg;
        cfg.locality=false;
        cfg.oldest_ready=ordered;
        Ddr4Model d(cfg);
        C2cDmaEngine m(d);
        AxiLimits a;
        a.read_ids=24;
        a.rid_base=128;
        a.registered_credit=true;
        m.configure(a);
        constexpr unsigned n=512;
        for(unsigned j=0;j<n;++j)d.initialize_vector(j*stride,pattern(j));
        m.issue(C2cDmaInstruction::Load(0,n,stride));
        Result result{};
        unsigned got=0;
        std::array<unsigned,24> beats{};
        for(unsigned t=0;t<3000 && got<n;++t) {
            d.ready(0).ar=t!=3 && t!=4;
            d.ready(0).r=t%31!=0;
            m.tick();
            if(m.receive_ready() && t%19!=0) {
                auto v=m.pop_received();
                check(v.payload==pattern(got).payload && v.vector_tag==got,"RX reordered");
                ++got;
            }
            d.tick();
            for(auto g:d.grants()) {
                check(g.id>=128 && g.id<152,"RID namespace");
                auto& count=beats[g.id-128];
                check(g.burst_last==(++count==(stride==32?32:1)),"RLAST");
                if(g.burst_last) count=0;
                result.ids.push_back(g.id);
            }
        }
        check(got==n && d.drained() && m.drained() && m.counters().peak_rx<=128,"RX drain");
        result.hol=m.counters().hol_wait;
        result.cycles=d.cycle();
        return result;
    };
    auto rr=run(false,32),age=run(true,32);
    check(age.hol<rr.hol && age.cycles<rr.cycles,"burst head starvation");
    auto single=run(false,64),other=run(true,64);
    check(single.ids==other.ids && single.cycles==other.cycles,"single-beat arbitration changed");
    std::cout<<"R order: cycles "<<rr.cycles<<" -> "<<age.cycles<<" HOL "<<rr.hol<<" -> "<<age.hol<<'\n';
}
void bank_commands() {
    Ddr4Config cfg;
    check(cfg.refresh_interval==3900 && cfg.refresh_cycles==175 && cfg.command_age_limit==64,
          "bank and refresh defaults");
    cfg.read_latency_cycles=1;
    cfg.read_latency_jitter_cycles=0;
    auto read=[](Ddr4Model& d, unsigned port, unsigned addr, unsigned id) {
        return d.request_read_burst(addr,2*port,{id,1});
    };
    Ddr4Model d(cfg);
    read(d,0,0,0);
    d.tick();
    const auto miss=read(d,0,1u<<18,1);
    unsigned hit=0, conflict=0;
    for (unsigned t=1;t<90;++t) {
        if (t<68) read(d,1,32,t);
        d.tick();
        for (const auto& g:d.grants()) {
            if (g.hit==0) ++hit;
            if (g.request==miss) {
                check(g.hit==2 && g.service==1+64+10,"aged row miss starved or issued too early");
                ++conflict;
            }
        }
    }
    check(hit && conflict==1,"no row-hit competition");
    // Edge numbers here are the registered R consumer edges (cycle + 1).
    Ddr4Model phy(cfg);
    while (phy.cycle()<1949) phy.tick();
    auto stalled=read(phy,8,256,0);
    auto independent=read(phy,0,0,0);
    while (phy.cycle()<2125) phy.tick();
    check(phy.read_completion_ready(independent) && !phy.read_completion_ready(stalled),
          "refresh blocked the wrong channel");
    while (phy.cycle()<2129) phy.tick();
    check(phy.read_completion_ready(stalled) && phy.grants().at(0).hit==1,
          "refresh did not close rows or wake at the expected edge");
    while (phy.cycle()<3900) phy.tick();
    check(phy.refresh_counts()==std::array<std::size_t,2>{1,1},"staggered refresh");
    // 224 -> 256 crosses bit 8: one command in each channel, not two ARs.
    cfg.ideal=true;
    Ddr4Model ideal(cfg);
    ideal.initialize_vector(224,pattern(9));
    ideal.initialize_vector(256,pattern(10));
    auto a=ideal.request_read_burst(224,0,{2,2});
    auto b=a+1;
    ideal.ready(0).r=false;
    ideal.tick();
    check(!ideal.read_completion_ready(a),"ideal ignored R backpressure");
    ideal.ready(0).r=true;
    ideal.tick();
    check(ideal.pop_read_completion(a).vector.payload==pattern(9).payload &&
          !ideal.read_completion_ready(b),"ideal collapsed two beats");
    ideal.tick();
    check(ideal.pop_read_completion(b).vector.payload==pattern(10).payload && ideal.drained(),
          "ideal lost second stripe");
    std::cout<<"DDR bank: aged conflict=75 refresh edges=1950/3900 ideal backpressure PASS\n";
}
void nominal_timing() {
    Ddr4Config cfg;
    cfg.read_latency_jitter_cycles=cfg.write_latency_jitter_cycles=0;
    cfg.locality=false;
    for(bool write:{false,true}) {
        Ddr4Model d(cfg);
        C2cDmaEngine m(d);
        if(write) {
            m.issue(C2cDmaInstruction::Store(0));
            m.send(pattern(37));
        } else m.issue(C2cDmaInstruction::Load(0));
        unsigned issue=0,service=0,completed=0;
        for(unsigned t=0;t<100 && !m.idle();++t) {
            m.tick();
            if(m.idle()) completed=t;
            d.tick();
            if(!d.grants().empty()) {
                issue=d.grants()[0].issue;
                service=t;
            }
        }
        check(m.idle() && completed-issue==(write?25:35) && service-issue==(write?0:34),
              "registered response timing");
        std::cout<<(write?"WLAST-to-B=":"AR-to-R=")<<completed-issue<<'\n';
    }
    cfg.read_latency_cycles=cfg.write_latency_cycles=0;
    cfg.read_latency_jitter_cycles=cfg.write_latency_jitter_cycles=0;
    cfg.locality=true;
    cfg.row_penalty={};cfg.route_penalty={};
    Ddr4Model d(cfg);
    d.request_read(0);d.request_write(32,pattern(0));
    d.tick();
    check(d.grants().size()==1 && !d.grants()[0].write,"read/write turnaround");
    d.tick();check(d.grants().empty(),"missing direction wait");
    d.tick();check(d.grants().size()==1 && d.grants()[0].write,"stuck direction switch");
}
void data() {
    Ddr4Model d;
    C2cDmaEngine m(d);
    m.enable_cycle_trace();
    rejects([&]{m.issue(C2cDmaInstruction::Store(31,1));});
    rejects([&]{m.issue(C2cDmaInstruction::Load(32,2,16));});
    for(unsigned i=0;i<256;++i) d.initialize_vector(i*64,pattern(i));
    m.issue(C2cDmaInstruction::Load(0,64,64,1));
    m.issue(C2cDmaInstruction::Load(4096,192,64,65));
    unsigned n=0,streak=0,best=0;
    for(unsigned t=0;t<2000 && n<256;++t) {
        m.tick();
        if(m.last_read_request()) best=std::max(best,++streak);else streak=0;
        d.tick();
        if(t>500 && m.receive_ready()) {
            auto v=m.pop_received();
            check(v.payload==pattern(n).payload && v.vector_tag==n+1,"reorder or data loss");++n;
        }
    }
    const auto receive_limit = m.fifo_depth_vectors();
    const auto outstanding = std::min<std::size_t>(receive_limit, pins::d_read_outstanding);
    check(n==256 && m.drained() && best==outstanding && m.counters().peak_reads==outstanding &&
          m.counters().peak_rx==receive_limit && m.counters().rx_wait,"read credits");
    std::cout<<"stride AR streak="<<best<<" O="<<m.counters().peak_reads
             <<" RX="<<m.counters().peak_rx<<" HOL="<<m.counters().hol_wait<<'\n';
    for(auto count:{1u,31u,32u,33u,128u}) {
        m.reset(); d.reset_execution_state();
        const unsigned a=4096-32;
        d.initialize_vector(a-32,pattern(221));
        d.initialize_vector(a+count*32,pattern(222));
        m.issue(C2cDmaInstruction::Store(a,count));
        unsigned sent=0;
        for(unsigned t=0;t<2000 && !m.drained();++t) {
            if(sent<count && m.can_send()) {m.send(pattern(sent));++sent;}
            m.tick();d.tick();
        }
        // The first beat ends a 4 KiB page. Count the remaining full and
        // partial bursts independently of the implementation's split helper.
        const auto bursts = 1+(count-1+pins::d_tx_beats-1)/pins::d_tx_beats;
        check(m.drained() && m.counters().aw==bursts && m.counters().b==bursts,
              "AW carry or missing B");
        for(unsigned i=0;i<count;++i)
            check(d.read_vector(a+i*32).payload==pattern(i).payload,"store data");
        check(d.read_vector(a-32).payload==pattern(221).payload &&
              d.read_vector(a+count*32).payload==pattern(222).payload,"store escaped extent");
        m.issue(C2cDmaInstruction::Load(a,count));
        n=0;
        for(unsigned t=0;t<2000 && !m.drained();++t) {
            m.tick();d.tick();
            if(m.receive_ready()) check(m.pop_received().payload==pattern(n++).payload,"read burst");
        }
        const auto read_bursts = 1+(count-1+31)/32;
        check(n==count && m.counters().ar==read_bursts,"4KiB read split");
    }
    m.reset();d.reset_execution_state();
    C2cVector index{};index.payload[0][4]=3;
    d.initialize_vector(0,index);d.initialize_vector(1024+3*512,pattern(19));
    auto indexed=C2cDmaInstruction::Load(1024);
    indexed.indexed=true;indexed.index_address=4;indexed.index_limit=4;
    rejects([&]{ (void)C2cDmaIcuInstruction::FromDma(Hemisphere::East,indexed); });
    auto placed=C2cDmaInstruction::Load(0);
    placed.station=1;
    rejects([&]{ (void)C2cDmaIcuInstruction::FromDma(Hemisphere::East,placed); });
    auto misaligned=indexed;
    misaligned.index_address=2;
    rejects([&]{m.issue(misaligned);});
    d.ready(0).ar=false;
    m.issue(indexed);
    for (int t=0;t<20;++t) {m.tick();d.tick();}
    check(!m.receive_ready() && !d.read_bytes_transferred() && d.drained(),"blocked metadata AR");
    d.ready(0).ar=true;
    d.ready(0).r=false;
    for (int t=0;t<80;++t) {m.tick();d.tick();}
    check(!m.receive_ready() && !d.read_bytes_transferred() && !d.drained(),"blocked metadata R");
    d.ready(0).r=true;
    for(int t=0;t<200 && !m.receive_ready();++t){m.tick();d.tick();}
    check(m.pop_received().payload==pattern(19).payload && d.read_bytes_transferred()==64,"metadata");
    indexed.index_limit=3;
    rejects([&]{m.issue(indexed);for(int t=0;t<200;++t){m.tick();d.tick();}});
    m.reset();d.reset_execution_state();
    indexed.index_limit=4;
    indexed.ddr4_address=UINT64_MAX-31;
    rejects([&]{m.issue(indexed);for(int t=0;t<200;++t){m.tick();d.tick();}});
    check(!m.receive_ready() && d.read_bytes_transferred()==32,"indexed overflow read data");
}
void stalls() {
    Ddr4Model d;
    C2cDmaEngine m(d);
    auto& ready=d.ready(0);
    ready.ar=false;ready.aw=false;ready.r=false;ready.b=false;
    m.issue(C2cDmaInstruction::Store(0,1));
    m.issue(C2cDmaInstruction::Load(0,1));
    m.send(pattern(37));
    for(int i=0;i<20;++i){m.tick();d.tick();}
    check(m.counters().w_before_aw==1 && !m.counters().aw && !d.bytes_transferred(),"write skid");
    ready.w=false;ready.aw=true;
    for(int i=0;i<100;++i){m.tick();d.tick();}
    check(d.write_bytes_transferred()==32 && !m.counters().b && !m.counters().ar,"B or alias violation");
    ready.b=true;
    for(int i=0;i<10;++i){m.tick();d.tick();}
    check(m.counters().b==1 && m.counters().addr_wait && !m.counters().ar,"held AR changed state");
    ready.ar=true;
    for(int i=0;i<100;++i){m.tick();d.tick();}
    check(!d.read_bytes_transferred() && !m.receive_ready(),"R stalled");
    ready.r=true;
    for(int i=0;i<5;++i){m.tick();d.tick();}
    check(m.pop_received().payload==pattern(37).payload && m.drained(),"post-stall data");
    ready.w=true;
    m.reset();d.reset_execution_state();
    const auto half=m.fifo_depth_vectors()/2;
    m.issue(C2cDmaInstruction::Load(0,half));
    m.issue(C2cDmaInstruction::Load(4096,half));
    for(int i=0;i<10;++i){m.tick();d.tick();}
    check(m.counters().ar==4 && m.counters().r==0,"second load serialized");
    for(int i=0;i<500 && !m.idle();++i){m.tick();d.tick();}
    check(m.receive_queue_size()==2*half && m.completions().size()==2,"context credit leak");
}
// Fill the descriptor FIFO from the real DMA IQ. A blocked AR must leave the
// next command queued; the matching RX and MEM queues can keep waiting.
void descriptor_backpressure() {
    constexpr auto h = Hemisphere::East;
    constexpr auto slice = 20u;
    constexpr auto sr = AxiProfile::data_sr(0);
    constexpr auto count = (AxiProfile::data_ports + 2) * pins::desc_fifo + 4;
    constexpr auto distance = hw::kMemEastBoundaryStreamRegisterColumn
        - (slice / hw::kMemSlicesPerGroup + 1);
    auto s = std::make_unique<C2cDmaSystem>();
    auto& icu = s->chip().icu();
    auto& dma = s->dma(h);
    auto& ddr = s->ddr4();
    for (std::size_t i = 0; i < count; ++i) {
        ddr.initialize_vector(i * 32, pattern(i));
        icu.enqueue_c2c_dma(h, C2cDmaInstruction::Load(i * 32));
    }
    icu.enqueue_c2c_receive(h, 0, h, slice, 0, true, 0, count, 1, sr);
    const auto q = InstructionControlUnit::mem_queue(h, slice);
    icu.enqueue_mem_synchronized_write(q, MemInstruction::Write(0, StreamId::West(sr)),
                                       count, distance, 1);
    ddr.ready(0).ar = false;
    for (std::size_t i = 0; i < count * 8 && dma.can_issue(); ++i) s->tick();
    const auto offered = dma.counters().offered;
    check(!dma.can_issue() && !icu.c2c_dma_iq(h).done() && offered < count,
          "DMA IQ did not encounter descriptor backpressure");
    for (unsigned i = 0; i < 8; ++i) s->tick();
    check(dma.counters().offered == offered && !ddr.bytes_transferred(),
          "blocked DMA IQ consumed a descriptor");
    ddr.ready(0).ar = true;
    for (unsigned i = 0; i < 6000 && !s->can_load_program(); ++i) s->tick();
    check(s->can_load_program() && dma.counters().offered == count &&
          dma.counters().published == count && ddr.read_bytes_transferred() == count * 32,
          "lost or duplicated DMA descriptor after backpressure");
    for (std::size_t i = 0; i < count; ++i) {
        const auto expected = pattern(i);
        for (unsigned t = 0; t < 4; ++t) for (unsigned l = 0; l < 8; ++l)
            check(s->chip().read_mem_sram_lane_byte(h, slice, t, i, l) == expected.payload[t][l],
                  "DMA descriptor or RX payload reordered");
    }
}
void store(bool locality) {
    constexpr auto h=Hemisphere::West;
    constexpr unsigned port=7,slice=20,tag=0x8f01,count=128;
    NativeWindow w{1,0,1,port,slice,0,100,132,14};
    check(w.distance()==7 && w.capacity(true)==14,"store first-launch interval");
    Ddr4Config cfg;
    cfg.locality=locality;
    auto sys=std::make_unique<C2cDmaSystem>(cfg);
    auto& icu=sys->chip().icu();
    auto& ddr=sys->ddr4();
    const auto queue=InstructionControlUnit::mem_queue(h,slice);
    for(unsigned i=0;i<count;++i) for(unsigned t=0;t<4;++t) for(unsigned l=0;l<8;++l)
        sys->chip().initialize_mem_sram_lane_byte(h,slice,t,i,l,pattern(i).payload[t][l]);
    icu.enqueue_mem_synchronized_read(queue,MemInstruction::Read(0,StreamId::East(19)),
                                     count,tag,0,1,count);
    icu.enqueue_c2c_tx_raw(h,C2cIcuPacketCodec::encode(C2cTxIcuInstruction::Send(
        h,port,19,count,tag,C2cMemNotifyRoute::Mem(h,slice,0))));
    icu.enqueue_c2c_dma(h,C2cDmaInstruction::Store(0,count,32,port));
    icu.enqueue_control(IcuLocation::C2cDma(h),IcuControlInstruction::Sync());
    auto& ready=ddr.ready(8+port);
    ready.aw=false;
    constexpr auto bursts=(count+pins::d_tx_beats-1)/pins::d_tx_beats;
    unsigned consecutive=0,best=0;
    for(unsigned t=0;t<1000;++t) {
        if(t==150) {
            check(icu.mem_iq(queue).synchronized_issued_count()==pins::d_tx_beats &&
                  !ddr.write_bytes_transferred(),"TX capacity exceeded or stalled too early");
            ready.aw=true;
        }
        sys->tick();
        if(!ddr.grants().empty()) best=std::max(best,++consecutive);
        else consecutive=0;
        if(icu.c2c_dma_iq(h).done() && sys->dma(h).counters().b==bursts) break;
    }
    std::cout<<"D7 store locality="<<locality<<" TX="<<pins::d_tx_beats<<" W_streak="<<best
             <<" B="<<sys->dma(h).counters().b<<" cycles="<<sys->cycle()
             <<" bytes="<<ddr.write_bytes_transferred()<<" drain="<<sys->dma(h).drained()<<'\n';
    check((locality || best>=pins::d_tx_beats) && sys->dma(h).drained() && ddr.write_bytes_transferred()==4096 &&
          sys->dma(h).counters().b==bursts,"TX credit loss or write bubble");
    for(unsigned i=0;i<count;++i) check(ddr.read_vector(i*32).payload==pattern(i).payload,
                                      "MEM to TX transfer lost data");

}
void rates() {
    for(unsigned den:{4u,2u,1u}) for(unsigned bytes:{256u,512u,1024u}) {
        Ddr4Model d; C2cDmaEngine m(d,AxiProfile::data_rx_beats,8);
        AxiLimits limits;limits.denominator=den;
        if(den==1) {rejects([&]{m.configure(limits);});limits.input_bits=512;}
        m.configure(limits);
        for(unsigned i=0;i<1024;++i)d.initialize_vector(32*i,pattern(i));
        unsigned offered=0,done=0,t=0;
        std::array<unsigned,8> pos{};
        for(;t<5000 && done<1024;++t) {
            if(offered<32768/bytes && m.can_issue()) {
                m.issue(C2cDmaInstruction::Load(offered*bytes,bytes/32,32,offered*bytes/32,offered%8));
                ++offered;
            }
            m.tick();d.tick();
            for(unsigned p=0;p<8;++p) if(m.receive_ready(p)) {
                auto v=m.pop_received(p); auto j=pos[p]++, len=bytes/32;
                auto ix=(p+8*(j/len))*len+j%len;
                check(v.vector_tag==ix && v.payload==pattern(ix).payload,"rate sweep data");
                ++done;
            }
        }
        check(done==1024 && m.drained(),"descriptor stalled");
        std::cout<<"rate,1/"<<den<<','<<bytes<<','<<t<<','<<m.counters().desc_wait<<'\n';
    }
}
void peer() {
    Ddr4Config cfg;
    cfg.oldest_ready=false;
    cfg.peak_bandwidth_bytes_per_second=51200000000ULL;
    auto dual=std::make_unique<DualChipC2cSystem>(C2cLinkConfig{},cfg);
    for(unsigned chip=0;chip<2;++chip) {
        const auto& actual=dual->system(chip).ddr4().config();
        check(!actual.oldest_ready && actual.peak_bandwidth_bytes_per_second==
              cfg.peak_bandwidth_bytes_per_second,"dual DDR configuration");
    }
    auto h=Hemisphere::East,w=Hemisphere::West;
    auto& a=dual->chip(0);auto& b=dual->chip(1);
    auto& other=dual->system(1);
    auto src=pattern(82);
    for(unsigned t=0;t<4;++t)for(unsigned l=0;l<8;++l)
        a.initialize_mem_sram_lane_byte(h,48,t,19,l,src.payload[t][l]);
    a.icu().enqueue_mem(InstructionControlUnit::mem_queue(h,48),
                        MemInstruction::Read(19,StreamId::East(31)));
    a.icu().enqueue_c2c_send(h,1,1,31);
    rejects([&]{dual->enqueue_relay(1,{5,3,19,w,16,0,42});});
    dual->enqueue_relay(1,{5,1,19,w,16,0,42});
    for(unsigned i=0;i<32;++i) other.ddr4().initialize_vector(32*i,pattern(i));
    other.submit_load(w,{1,0,1,6,18,1,0,500,32},0,0);
    unsigned seen=0,stage=0,first=0;
    for(unsigned t=0;t<300;++t) {
        dual->tick();
        if(!stage && b.read_mem_sram_lane_byte(w,16,3,42,7)) stage=t;
        for(unsigned k=0;k<4;++k) {
            auto& f=b.stream_fabric(w);
            check(!f.segment_valid(4,k,StreamId::West(5)),"Peer clobbered W5");
            if(!f.segment_valid(4,k,StreamId::West(19)))continue;
            if(!seen) first=t;
            check(k==seen,"Peer tile order");
            for(unsigned l=0;l<8;++l)
                check(f.cell(4,k,l,StreamId::West(19)).data==src.payload[k][l],"relay payload");
            ++seen;
        }
    }
    check(stage && first>stage && seen==4,"relay did not consume committed MEM");
    check(other.ddr4().bytes_transferred()==1024 && !dual->system(0).ddr4().bytes_transferred()
        && b.loads(w).receipts().size()==1,"Peer stole DDR or D lost progress");
    std::cout<<"relay lane5 E31-P1-W31-MEM-W19 last_tile="<<stage<<" W19_first="<<first<<'\n';
}
void images(bool overlap) {
    auto dual=std::make_unique<DualChipC2cSystem>();
    auto* s=&dual->system(1);
    auto& loader=s->program_loader();
    auto native=std::make_unique<InstructionControlUnit>();
    for(int i=0;i<64;++i) native->mem_iq(0).append_control(IcuControlInstruction::Nop(4));
    ProgramImage a{0x1000,IcuMacroQueueKind::Mem,0,768,IcuQueueMode::Native};
    a.transport_abi=AxiProfile::abi();
    const auto bytes=native->read_program_image(a);
    std::vector<ProgramImage> images;
    for(unsigned i:{0u,1u,104u,105u,2u}) {
        auto im=a;
        im.queue_index=i;im.source_address=4096*(images.size()+1);
        for(unsigned j=0;j<768;j+=32) {
            C2cVector v;
            for(unsigned k=0;k<32;++k)v.payload[k/8][k%8]=bytes[j+k];
            s->ddr4().initialize_vector(im.source_address+j,v);
        }
        images.push_back(im);
    }
    const auto h=Hemisphere::East,w=Hemisphere::West;
    if(overlap) {
        // Encode all receiver queues before launch; runtime iMEM is immutable.
        auto q=InstructionControlUnit::mem_queue(w,18,1);
        const auto distance=hw::kMemEastBoundaryStreamRegisterColumn-(18/hw::kMemSlicesPerGroup+1);
        native->enqueue_mem_synchronized_write(q,MemInstruction::Write(100,StreamId::West(18)),64,distance,1);
        native->enqueue_c2c_receive(w,6,w,18,1,true,100,64,1,18);
        native->enqueue_c2c_receive(w,1,w,16,0,true,42,1,1,31);
        native->enqueue_c2c_dma(w,C2cDmaInstruction::Load(65536,64,32,0,6));
        auto relay=InstructionControlUnit::mem_queue(w,16,0);
        native->enqueue_control(IcuLocation::Mem(w,16,0),IcuControlInstruction::Sync());
        native->enqueue_mem_nop(relay,7);
        native->enqueue_mem(relay,MemInstruction::Write(42,StreamId::West(31)));
        native->enqueue_mem_nop(relay,4);
        native->enqueue_mem(relay,MemInstruction::Read(42,StreamId::West(19)));
        auto stage=[&](IcuMacroQueueKind kind,std::size_t index) {
            auto im=a;im.kind=kind;im.queue_index=index;
            im.source_address=4096*(images.size()+1);
            native->visit_program_queue(kind,index,false,[&](auto& queue) {
                im.byte_count=queue.imem_occupancy()*im.word_bytes();
            });
            auto raw=native->read_program_image(im);
            for(unsigned j=0;j<raw.size();j+=32) {
                C2cVector v{};
                for(unsigned k=0;k<32 && j+k<raw.size();++k)v.payload[k/8][k%8]=raw[j+k];
                s->ddr4().initialize_vector(im.source_address+j,v);
            }
            images.push_back(im);
        };
        stage(IcuMacroQueueKind::Mem,q);
        stage(IcuMacroQueueKind::Mem,relay);
        stage(IcuMacroQueueKind::C2cRx,1);
        stage(IcuMacroQueueKind::C2cDma,1);
    }
    auto invalid=a;invalid.transport_abi^=1;
    rejects([&]{loader.submit({invalid},0);});
    loader.submit(images,0);
    loader.set_dependencies_ready(true);loader.start();
    while(!loader.started()) {s->tick();check(s->cycle()<800,"I timeout");}
    auto& records=loader.statistics().images;
    for(unsigned i=0;i<5;++i) {
        check(records[i].chain==i%4 && records[i].written_words==64,"chain or count");
        check(*records[i].first_ddr_request<*records[0].image_committed,"serialized I");
        check(s->chip().icu().read_program_image(images[i])==bytes,"I data");
    }
    if(!overlap) {
        rejects([&]{s->submit_load(h,{7,0,1,6,0,0,200,1000,1},65536,0);});
        // No stray commit owner may be installed by this rejected append.
        rejects([&]{(void)s->chip().mem_array(h).transport_committed_segments(7,1,0,0);});
    }
    // One long image fills the I FIFO before completion. In the mixed
    // workload all four I chains stage independent programs alongside D/P.
    std::vector<ProgramImage> next(images.begin(),images.begin()+(overlap ? 4 : 1));
    if(overlap) for(auto& image:next) image.byte_count=480;
    loader.prefetch(next,s->cycle());
    rejects([&]{loader.activate_prefetched();});
    if(overlap) {
        auto& a_chip=dual->chip(0);
        for(unsigned t=0;t<4;++t) for(unsigned l=0;l<8;++l)
            a_chip.initialize_mem_sram_lane_byte(h,48,t,11,l,pattern(90).payload[t][l]);
        auto send=InstructionControlUnit::mem_queue(h,48);
        a_chip.icu().enqueue_mem_nop(send,50);
        a_chip.icu().enqueue_mem(send,MemInstruction::Read(11,StreamId::East(31)));
        a_chip.icu().enqueue_c2c_send(h,1,1,31);
        for(unsigned i=0;i<64;++i) s->ddr4().initialize_vector(65536+i*32,pattern(i));
    }
    unsigned joint=0,peer=0,last=0;
    while(!loader.kernel_done()) {
        dual->tick();
        check(s->cycle()<2000,"drain timeout");
        if(!overlap) continue;
        bool data=false,code=false;
        for(auto& g:s->ddr4().grants()) (g.port>=16?code:data)=true;
        joint+=code && data;
        if(s->chip().read_mem_sram_lane_byte(w,18,1,3,163,7) && !last) last=s->cycle()-1;
        auto& f=s->chip().stream_fabric(w);
        if(f.segment_valid(4,0,StreamId::West(19))) peer=s->cycle()-1;
    }
    if(overlap) {
        check(joint,"I and D did not receive simultaneous DDR service");
        check(peer,"Peer staging did not reach W19");
        check(last,"last D tile was not committed before kernel completion");
        for(unsigned t=0;t<4;++t) for(unsigned l=0;l<8;++l) {
            check(s->chip().read_mem_sram_lane_byte(w,16,0,t,42,l)==pattern(90).payload[t][l],"staging");
            for(unsigned i=0;i<64;++i)
                check(s->chip().read_mem_sram_lane_byte(w,18,1,t,100+i,l)==pattern(i).payload[t][l],"D/I data");
        }
        std::cout<<"joint I+D service="<<joint<<" Peer_W19="<<peer<<" D_last="
                 <<last<<'\n';
    }
    auto before=loader.prefetched_statistics();
    check(!before.written_words && before.images.size()==next.size(),"live slot overwritten");
    for(std::size_t i=0;i<next.size();++i) {
        const auto beats=next[i].byte_count/32;
        check(before.images[i].source_done.has_value()==(beats<=pins::i_rx_beats) &&
              before.images[i].returned==std::min<std::size_t>(pins::i_rx_beats,beats),
              "I prefetch did not use bounded receive credits");
    }
    auto end=s->cycle();loader.activate_prefetched();
    while(!loader.ready_to_start()) {dual->tick();check(s->cycle()<3000,"staged timeout");}
    for(std::size_t i=0;i<next.size();++i) {
        const auto actual=s->chip().icu().read_program_image(next[i]);
        check(loader.statistics().images[i].source_done && actual.size()==next[i].byte_count &&
              std::equal(actual.begin(),actual.end(),bytes.begin()),"prefetched image payload");
    }
    check(*loader.statistics().first_ddr_request<end && *loader.statistics().images[0].first_write_committed>=end,
          "prefetch missed active interval");
    std::cout<<"I A_end="<<end<<" B_AR="<<*loader.statistics().first_ddr_request
             <<" B_commit="<<*loader.statistics().all_images_committed<<'\n';
}
void page_in_with_compute_stopped() {
    auto system=std::make_unique<C2cDmaSystem>();
    auto& chip=system->chip();
    auto& icu=chip.icu();
    constexpr auto side=Hemisphere::East;
    icu.set_transport_overlap_enabled(true);
    icu.configure_common_barriers(40,{{0,1}},{{1,{90}}});
#ifdef FTLPU_EXPERIMENTAL_VXM_COLUMNS
    // Both programs are installed, but neither can issue before the page is visible.
    MxmProgram mxm;
    mxm.unit=0;
    mxm.weight_q_stream=24;
    mxm.parameter_streams={28,29,16,17,18};
    mxm.result_stream=44;
    mxm.runs={{MxmStream::Parameter,10,1,1,rtl::ParamLoadInstruction{}.encode()}};
    icu.install_mxm_program(mxm);
    icu.launch_mxm_program(0);
    VxmCommand c;
    c.resident.count=c.resident.interval=1;
    c.resident.output_each=true;
    c.columns.emplace().columns[2]={true,rtl::VxmOperation::Subtract,
        {VxmColumnSource::Stream,4,rtl::Format::Bf16},
        {VxmColumnSource::Stream,6,rtl::Format::Bf16},rtl::Format::Bf16,true,37,0};
    auto [program,count]=decode_vxm_program_image(encode_vxm_program_image({{{50,c,false}}}));
    icu.install_vxm_program(program,count);
    icu.launch_vxm_program();
    chip.set_compute_hold_enabled(true);
#endif
    system->ddr4().initialize_vector(0,pattern(17));
    icu.notify_common_mem_commit(39,90); // A receipt from the previous task cannot release this one.
    rejects([&]{icu.notify_common_mem_commit(41,90);});
    system->submit_load(side,{40,0,90,6,7,1,0,256,1},0,30);
    while (chip.loads(side).receipts().empty() && system->cycle()<256) {
        system->tick();
        check(icu.logical_cycle()==0,"page barrier advanced compute before commit");
#ifdef FTLPU_EXPERIMENTAL_VXM_COLUMNS
        check(chip.compute_frozen() && chip.vxm_unit().cycle()==0,"HOLD advanced VXM");
#endif
    }
    check(chip.loads(side).receipts().size()==1 && chip.loads(side).receipts().front().committed==4,
          "D6 could not fill a page during HOLD");
    for (unsigned k=0;k<4;++k) for (unsigned l=0;l<8;++l)
        check(chip.read_mem_sram_lane_byte(side,7,1,k,30,l)==pattern(17).payload[k][l],
              "page-in payload before resume");
    const auto& receipt=chip.loads(side).receipts().front();
    check(receipt.window.generation==40 && receipt.window.sequence==90 &&
          receipt.last_tile && receipt.retired,"unexpected page-in receipt");
    icu.notify_common_mem_commit(receipt.window.generation,receipt.window.sequence);
    icu.notify_common_mem_commit(receipt.window.generation,receipt.window.sequence);
    system->tick();
    check(icu.logical_cycle()==1 && !chip.compute_frozen(),"no resume after page-in");
    std::cout<<"D6 -> W18 HOLD page commit and resume: "<<system->cycle()<<" physical cycles\n";
}
void native(const char* path) {
    auto machine=std::make_unique<C2cDmaSystem>();
    auto& s=*machine;
    s.ddr4().dump(std::cout);std::cout<<'\n';
    auto& chip=s.chip();
    auto side=Hemisphere::East;
    constexpr auto last_row = hw::kSramDepthRows - 1;
    check(chip.hardware_configuration().sram_depth_rows == hw::kSramDepthRows &&
          s.dma(side).fifo_depth_vectors()==AxiProfile::data_rx_beats &&
          s.dma(Hemisphere::West).fifo_depth_vectors()==AxiProfile::data_rx_beats &&
          s.program_loader().dma().fifo_depth_vectors()==pins::i_rx_beats, "chip profile");
    chip.initialize_mem_sram_lane_byte(side,0,0,last_row,0,123);
    rejects([&]{chip.initialize_mem_sram_lane_byte(side,0,0,last_row+1,0,1);});
    check(chip.read_mem_sram_lane_byte(side,0,0,last_row,0)==123,"highest legal row");
    NativeWindow invalid{1,0,1,7,16,0,100,101,1};
    rejects([&]{s.submit_load(side,invalid,0,0);});
    rejects([&]{s.submit_load(side,{1,0,1,7,16,0,1,200,2},0,last_row);});
    rejects([&]{s.submit_load(side,{1,0,1,7,16,0,1,200,2},1,0);});
    rejects([&]{s.submit_load(side,{1,0,1,7,16,0,1,200,2},0,0,16);});
    check(s.dma(side).idle() && chip.loads(side).pending().empty(),"rejection side effects");
    constexpr unsigned n=128;
    for(unsigned h=0;h<2;++h) for(unsigned p=0;p<8;++p) {
        auto base=(8*h+p)*8192;
        for(unsigned i=0;i<n;++i) s.ddr4().initialize_vector(base+i*32,pattern((8*h+p)*n+i));
        s.submit_load(Hemisphere(h),{1,0,p+1,p,20+p,1,90,2000,n},base,0);
    }
    rejects([&]{s.submit_load(side,{1,0,9,0,20,1,100,300,1},0,0);});
    rejects([&]{s.submit_load(side,{1,0,8,0,20,1,2000,2300,1},0,0);});
    rejects([&]{s.clear_completed_program();});
    check(!chip.common_transport_resources_drained(),"pending D window hidden at drain");
    std::ofstream log,sr,grants;
    if(path) {
        log.open(path);
        sr.open(std::string(path)+".sr.csv");
        grants.open(std::string(path)+".ddr.csv");
        check(log && sr && grants,"cannot open trace");
        log<<"cycle,east_r,west_r,ch0,ch1,commit_e,commit_w\n";
        sr<<"cycle,hemisphere,direction,native_mask,transport_mask\n";
        grants<<"request,address,issue,due,service,port,channel,bank,row_state,distance,id,access,write,"
                "command,bytes,vector_tail,beat,burst_last,has_transport_lane\n";
    }
    unsigned t=0;
    for(;t<2000;++t) {
        s.tick();
        unsigned ch[2]{};
        for(auto g:s.ddr4().grants()) {
            ++ch[g.channel];
            if(path) grants<<g.request<<','<<g.address<<','<<g.issue<<','<<g.ready<<','<<g.service<<','
                <<g.port<<','<<g.channel<<','<<g.bank<<','<<g.hit<<','<<g.distance<<','<<g.id<<','
                <<g.access<<','<<g.write<<','<<g.command<<','<<g.bytes<<','<<g.tail<<','
                <<g.index<<','<<g.burst_last<<','<<g.has_transport_lane<<'\n';
        }
        // OR all valid lanes, tiles and columns after the fabric commit edge.
        if(path) for(unsigned h=0;h<2;++h) for(unsigned dir=0;dir<2;++dir) {
            auto& f=chip.stream_fabric(Hemisphere(h));
            std::uint32_t busy[2]{};
            for(unsigned k=0;k<32;++k) {
                auto id=dir?StreamId::West(k):StreamId::East(k);
                for(unsigned c=0;c<f.column_count();++c) for(unsigned row=0;row<hw::kTileRows;++row)
                    for(unsigned l=0;l<hw::kLanesPerTile;++l) {
                        const auto& x=f.cell(c,row,l,id);
                        if(x.valid) busy[x.transport?1:0]|=std::uint32_t{1}<<k;
                    }
            }
            sr<<t<<','<<h<<','<<dir<<','<<busy[0]<<','<<busy[1]<<'\n';
        }
        if(path) log<<t<<','<<s.dma(side).counters().r<<','<<s.dma(Hemisphere::West).counters().r
            <<','<<ch[0]<<','<<ch[1]<<','<<chip.mem_array(side).last_transport_commit_segments()
            <<','<<chip.mem_array(Hemisphere::West).last_transport_commit_segments()<<'\n';
        if(chip.loads(side).receipts().size()==8 && chip.loads(Hemisphere::West).receipts().size()==8) break;
    }
    check(t<2000 && s.ddr4().bytes_transferred()==65536,"missing tile receipt or wrong byte count");
    check(!path || (log && sr && grants),"trace write failed");
    for(unsigned h=0;h<2;++h) for(unsigned p=0;p<8;++p) {
        auto& r=chip.loads(Hemisphere(h)).receipts()[p];
        check(r.window.sequence==p+1 && *r.first_native>=90 && *r.last_tile>*r.last_native &&
              r.committed==n*4,"native ownership");
        std::cout<<"receipt,"<<h<<','<<p<<','<<*r.first_native<<','<<*r.last_native<<','<<*r.last_tile<<','<<*r.retired<<'\n';
        for(unsigned i=0;i<n;++i) for(unsigned k=0;k<4;++k) for(unsigned l=0;l<8;++l)
            check(chip.read_mem_sram_lane_byte(Hemisphere(h),20+p,1,k,i,l)==pattern((8*h+p)*n+i).payload[k][l],"native load data");
    }
    for (unsigned i=0;i<256 && !s.can_load_program();++i) s.tick();
    const auto before=s.cycle();
    chip.loads(side).set_phase(3);
    s.clear_completed_program();
    check(s.cycle()==before && chip.loads(side).receipts().size()==8 &&
          chip.read_mem_sram_lane_byte(side,0,0,last_row,0)==123,"switch lost time, receipt or SRAM");
    // Reuse the exact same generation, sequence and bank after a full switch.
    s.submit_load(side,{1,0,1,0,20,1,before,before+400,1},32,0);
    for (unsigned i=0;i<400 && chip.loads(side).receipts().size()==8;++i) s.tick();
    check(chip.loads(side).receipts().size()==9 && chip.loads(side).receipts().back().committed==4 &&
          chip.read_mem_sram_lane_byte(side,20,1,0,0,0)==pattern(1).payload[0][0],
          "reused launch inherited phase, commits or data");
}
}
int main(int argc,char** argv) try {
    service();read_order();bank_commands();nominal_timing();data();stalls();
    descriptor_backpressure();store(false);store(true);rates();peer();images(false);images(true);
    if constexpr (hw::kCommonBarrierCapacity && hw::kCommonTransportOverlapVersion)
        page_in_with_compute_stopped();
    native(argc>1?argv[1]:nullptr);
    std::cout<<"distributed AXI PASS\n";
} catch(const std::exception& e) {std::cerr<<"FAIL "<<e.what()<<'\n';return 1;}
