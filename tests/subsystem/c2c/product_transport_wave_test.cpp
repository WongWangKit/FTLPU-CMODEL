#include "ftlpu/system/product_transport_wave.hpp"
#include <iostream>
#include <memory>

using namespace ftlpu;
using M=ProductTransportWave;
static void ck(bool b,const char* why){if(!b)throw std::runtime_error(why);}
static C2cVector pattern(unsigned seed){C2cVector v{};unsigned n=0;
    for(auto& tile:v.payload)for(auto& b:tile)b=std::uint8_t(seed+11*n++);return v;}
static void pair_test(bool same,bool reverse,bool exclusive){
    Ddr4Config cfg;cfg.read_latency_cycles=90;cfg.write_latency_cycles=50;
    auto m=std::make_unique<M>(cfg,!exclusive);M::Inputs in{};
    unsigned dh=reverse?1:0,ph=same?dh:1-dh;
    auto B=hw::kPhysicalVectorBytes;auto dp=pattern(11),pp=pattern(93);
    for(unsigned j=0;j<4;++j)m->ddr().initialize_vector(4096+j*B,dp);
    M::Command dma{false,dh,2,10,5,29,4,4096,B},peer{false,ph,2,20,5,19};
    int cycle=0;
    for(int pass=0;pass<2;++pass){
        in={};in.offer={dma,peer};in.rx_data=pp;
        int dg=-1,pg=-1,dr=-1,pr=-1,tx=-1,credit=-1,ret=-1;unsigned waves[2]{},returns[2]{},commits=0,gathers=0;
        for(int j=0;j<1200;++j,++cycle){
            in.rx_valid=pass==0 && credit<0;in.tx_ready=j>=200;
            in.ack={true,pass!=0||j>120};
            auto e=m->tick(in);
            if(e.grant[0]){dg=j;in.offer[0].reset();}
            if(e.grant[1]){pg=j;in.offer[1].reset();}
            if(e.start>=0)++waves[e.start];if(e.retire>=0){++returns[e.retire];if(e.retire==1)ret=j;}
            if(e.credit){ck(credit<0,"duplicate credit");credit=j;}
            if(e.tx_valid){ck(e.tx_data.payload==pp.payload,"TX data/hold");if(tx<0)tx=j;}
            commits+=e.tile_commits;gathers+=e.tile_gathers;
            if(e.result[0]&&dr<0){ck(!e.error[0],"DMA error");dr=j;}
            if(e.result[1]&&pr<0){ck(!e.error[1],"Peer error");pr=j;}
            if(e.start>=0||e.retire>=0||e.credit||e.ddr_response)
              std::cout<<"CM edge="<<cycle<<" start="<<e.start<<" ret="<<e.retire<<" half="<<e.wave_half<<" credit="<<e.credit<<" ddr="<<e.ddr_response<<"\n";
            if(dr>=0 && pr>=0 && m->drained())break;
        }
        ck(dr>=0 && pr>=0 && m->drained(),"result/drain timeout");
        ck(waves[0]==dma.count&&waves[1]==1&&returns[0]==waves[0]&&returns[1]==1,"wave conservation");
        if(!pass){ck(credit>=0&&ret>credit&&pr>ret-1,"credit/commit order");ck(commits==5*hw::kTileRows,"real tile commits");}
        else {ck(tx>ret && pr>tx && gathers==5*hw::kTileRows,"holding/gather");}
        if(same||exclusive)ck(pg>dr,"bank/descriptor reservation");
        else {ck(pg==dg,"independent same-edge admission");if(!pass)ck(ret<dr,"no overlap during delayed DDR");}
        std::cout<<"PASS width="<<B<<" pass="<<pass<<" exclusive="<<exclusive<<" same="<<same<<" dma="<<dg<<"/"<<dr<<" peer="<<pg<<"/"<<pr<<"\n";
        dma.from_mem=true;dma.address=8192;peer.from_mem=true;peer.sr=31;
    }
    for(unsigned j=0;j<4;++j)ck(m->ddr().read_vector(8192+j*B).payload==dp.payload,"STORE data/B");
}
static void fault_test(bool cancel) {
    auto m=std::make_unique<M>();auto B=hw::kPhysicalVectorBytes;M::Inputs in{};
    M::Command load{false,0,3,25,5,29,1,4096,B},rx{false,0,2,6,5,19};
    if(!cancel)m->ddr().set_response_fault([](auto,bool){return std::uint8_t(2);});
    m->ddr().initialize_vector(4096,pattern(4));
    in.offer={load,rx};int pgrant=-1,ret=-1,credit=0;
    bool pd=false,dd=false,blocked=false;
    for(int j=0;j<500;++j){
        in.rx_valid=cancel || j>75;in.rx_data=pattern(9);
        in.ack={true,true};in.cancel_peer=cancel && j==pgrant+1 && pgrant>=0;
        auto e=m->tick(in);if(e.grant[0])in.offer[0].reset();if(e.grant[1])in.offer[1].reset();
        if(j==5)blocked=!m->set_boundary_enabled(false,true);
        if(e.start==1)pgrant=j;if(e.retire==1)ret=j;credit+=e.credit;
        if(e.result[1]){ck(e.error[1],"canceled RX successful");pd=true;}
        if(e.result[0]){ck(e.error[0]!=cancel,"DDR error status");dd=true;}
        if(dd && pd && m->drained())break;
    }
    ck(dd && pd && blocked && credit==1 && m->drained(),"cancel/drain/credit");
    ck(cancel ? ret>pgrant && pgrant>=0 : ret<0,"cancel revoked live wave or issued failed wave");
    ck(m->faulted()!=cancel,"sticky DDR fault");
    bool refused=false;try{m->reset_drained(false);}catch(const std::logic_error&){refused=true;}
    ck(refused,"stale link accepted");m->reset_drained(true);
    ck(m->set_boundary_enabled(false,true),"mode handoff");in={};in.offer[0]=load;
    ck(!m->tick(in).grant[0],"static mode accepted DMA");
    std::cout<<"PASS fault/cancel="<<cancel<<" wave="<<pgrant<<"/"<<ret<<" credit="<<credit<<" mode gated\n";
}
static void bank_limit_test(){
    auto m=std::make_unique<M>();M::Inputs in{};
    const unsigned bank=2*hw::kMemSliceColumns-1,row=hw::kSramDepthRows-1;
    in.offer[1]=M::Command{false,1,bank,row,7,31};in.rx_valid=true;in.rx_data=pattern(0x8f);in.ack[1]=true;
    unsigned commits=0;bool done=false;
    for(int j=0;j<100;++j){auto e=m->tick(in);if(e.grant[1])in.offer[1].reset();commits+=e.tile_commits;
        if(e.result[1]){ck(!e.error[1],"legal last row");done=true;break;}}
    ck(done && m->drained() && commits==hw::kTileRows,"last bank did not drain");
    for(unsigned t=0;t<hw::kTileRows;++t)for(unsigned b=0;b<8;++b)
        ck(m->mem(1).sram_lane_byte(bank/2,bank%2,t,row,b)==in.rx_data.payload[t][b],"last bank byte");
    in={};in.offer[1]=M::Command{false,1,bank+1,row,7,31};in.ack[1]=true;ck(m->tick(in).grant[1],"invalid command must return error");
    in.offer[1].reset();auto e=m->tick(in);ck(e.result[1] && e.error[1] && e.start<0 && m->drained(),"invalid bank wave");
    std::cout<<"PASS last physical bank="<<bank<<" row="<<row<<" and invalid adjacent bank\n";
}
int main()try{
    pair_test(false,false,false);pair_test(true,true,false);pair_test(false,true,true);
    fault_test(true);fault_test(false);bank_limit_test();
    return 0;
}catch(const std::exception& e){std::cerr<<"FAIL "<<e.what()<<"\n";return 1;}
