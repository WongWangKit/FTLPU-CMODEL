#pragma once
#include "ftlpu/c2c/ddr4.hpp"
#include "ftlpu/mem/mem_array.hpp"
#include <bitset>

namespace ftlpu {
// Dedicated boundary-only profile. No generic ICU/weight issuer shares these
// banks. Sample both command pins in tick(); never arbitrate by API call order.
class ProductTransportWave {
public:
    struct Command {
        bool from_mem{}; // DMA STORE / Peer TX; otherwise DMA LOAD / Peer RX
        unsigned half{}, bank{}, row{}, lane{}, sr{}, count{1};
        std::uint64_t address{}, stride{hw::kPhysicalVectorBytes};
    };
    struct Inputs {
        std::array<std::optional<Command>,2> offer{}; // DMA,Peer
        std::array<bool,2> ack{};
        bool rx_valid{}, tx_ready{}, cancel_peer{}, stop_admission{};
        C2cVector rx_data{};
    };
    struct Edge {
        std::array<bool,2> grant{}, result{}, error{};
        int start{-1},retire{-1},wave_half{-1};
        unsigned tile_commits{},tile_gathers{};
        bool rx_ready{},credit{},tx_valid{},ddr_response{};
        C2cVector tx_data{};
    };
    explicit ProductTransportWave(Ddr4Config cfg={},bool independent=true)
        : ddr_(cfg), independent_(independent) {
        if ((hw::kTileRows!=2 && hw::kTileRows!=4) || hw::kMemBoundaryStreamRegisterColumns>edge_col+1)
            throw std::invalid_argument("product transport requires a mixed16/32 native geometry");
    }
    Ddr4Model& ddr(){return ddr_;}
    const MemArrayModel& mem(unsigned half) const{return mem_.at(half);}
    // Combinational pins available to the driver before it chooses VALID/ACK.
    bool result_valid(unsigned client) const {const auto& c=c_.at(client);return c && c->done;}
    bool rx_ready() const {return c_[1] && !c_[1]->done && !c_[1]->cmd.from_mem && !c_[1]->posted;}
    bool tx_valid() const {return c_[1] && !c_[1]->done && c_[1]->cmd.from_mem && !c_[1]->fifo.empty();}
    bool drained() const {
        return !c_[0] && !c_[1] && !wave_ && ddr_.drained() &&
            mem_[0].idle() && mem_[1].idle() && fabric_[0].empty() && fabric_[1].empty();
    }
    bool faulted() const{return sticky_;}
    // Exclusive epoch handoff. External coordinator also checks link quiet
    // and that the previous static task has drained; no implicit takeover.
    bool set_boundary_enabled(bool enable,bool external_quiet){
        if(!external_quiet || !drained() || sticky_)return false;
        enabled_=enable;return true;
    }
    void reset_drained(bool link_quiet) {
        if(!link_quiet || !drained())throw std::logic_error("transport reset before drain");
        sticky_=false; turn_=wave_turn_=0; ddr_.reset_execution_state();
    }
    Edge tick(const Inputs& in) {
        Edge e{};
        auto next=c_; auto nw=wave_;
        auto active=[&](int i){return c_[i] && !c_[i]->done;};
        bool dma_fault_visible=c_[0] && c_[0]->done && c_[0]->failed;
        bool peer_abort=in.cancel_peer||sticky_||dma_fault_visible;
        bool ddr_error=false;
        // All arbitration reads current, not another producer's Next buffer.
        for(int i=0;i<2;++i) if(c_[i]){
            const auto& c=*c_[i];auto& n=*next[i];
            e.result[i]=c.done;e.error[i]=c.failed;
            if(c.done){if(in.ack[i])next[i].reset();continue;}
            if(i==1 && peer_abort)n.failed=true;
            if(i==0){
                if(!c.tickets.empty()){
                    auto t=c.tickets.front();
                    if(c.cmd.from_mem?ddr_.write_completion_ready(t):ddr_.read_completion_ready(t)){
                        if(c.cmd.from_mem){auto r=ddr_.pop_write_completion(t);ddr_error=r.error||r.aborted;}
                        else {auto r=ddr_.pop_read_completion(t);ddr_error=r.error||r.aborted;
                            if(!ddr_error&&!c.failed)n.fifo.push_back(r.vector);}
                        n.tickets.pop_front();e.ddr_response=true;n.failed|=ddr_error;
                    }
                }
                auto addr=c.cmd.address+c.issued*c.cmd.stride;
                if(!n.failed && c.issued<c.cmd.count && c.tickets.size()<depth &&
                   ddr_.can_accept_request(addr)){
                    if(c.cmd.from_mem && !c.fifo.empty()){
                        n.tickets.push_back(ddr_.request_write(addr,c.fifo.front()));n.fifo.pop_front();++n.issued;
                    }else if(!c.cmd.from_mem && c.tickets.size()+c.fifo.size()<depth){
                        n.tickets.push_back(ddr_.request_read(addr));++n.issued;
                    }
                }
                if(c.failed && !(wave_ && wave_->owner==0))n.fifo.clear();
                if((c.failed || (c.issued==c.cmd.count && c.finished==c.cmd.count)) &&
                   c.tickets.empty() && c.fifo.empty() && !(wave_ && wave_->owner==0))n.done=true;
            }else if(c.cmd.from_mem){
                e.tx_valid=!c.fifo.empty();if(e.tx_valid){e.tx_data=c.fifo.front();
                    if(in.tx_ready){n.fifo.pop_front();n.done=true;}}
                else if(n.failed && !(wave_ && wave_->owner==1))n.done=true;
            }else {
                e.rx_ready=!c.posted;
                if(e.rx_ready && in.rx_valid){n.fifo.push_back(in.rx_data);n.posted=true;}
                if(n.failed && !c.fifo.empty()){n.fifo.clear();e.credit=true;n.done=true;}
            }
        }
        bool want[2]{};
        for(int i=0;i<2;++i) if(active(i)){
            const auto& c=*c_[i];want[i]=!c.failed && c.finished<c.cmd.count &&
                !(i==0?ddr_error:peer_abort) && (c.cmd.from_mem?c.fifo.size()<depth:!c.fifo.empty());
        }
        if(!wave_ && (want[0]||want[1])){
            int i=want[0]&&want[1]?wave_turn_:int(want[1]);const auto& c=*c_[i];
            Wave w{};w.owner=i;w.cmd=c.cmd;w.cmd.row+=c.finished;
            if(!w.cmd.from_mem){w.data=c.fifo.front();next[i]->fifo.pop_front();e.credit=i==1;}
            nw=w;e.start=i;wave_turn_=1-i;
        }
        bool take[2]{};
        for(unsigned i=0;i<2;++i)if(in.offer[i]&&!c_[i]&&enabled_&&!in.stop_admission&&!sticky_ && !dma_fault_visible && !in.cancel_peer)
            take[i]=!c_[1-i] || (independent_ && !same(*in.offer[i],c_[1-i]->cmd));
        if(take[0]&&take[1]&&(!independent_||same(*in.offer[0],*in.offer[1])))
            take[independent_?1-turn_:1]=false;
        for(unsigned i=0;i<2;++i)if(take[i]){
            const auto cmd=*in.offer[i];Context n{};n.cmd=cmd;
            if(!legal(cmd,i)){n.failed=n.done=true;}
            next[i]=n;e.grant[i]=true;turn_=1-i;
        }
        for(auto& f:fabric_)f.low();
        bool finish=false;
        if(wave_){
            const auto& w=*wave_;auto& z=*nw;const auto cmd=w.cmd;
            auto& m=mem_[cmd.half];auto& f=fabric_[cmd.half];const unsigned slice=cmd.bank/2;
            e.wave_half=cmd.half;
            const auto id=cmd.from_mem?StreamId::East(stream(w)):StreamId::West(stream(w));
            if(cmd.from_mem){
                if(w.age==0)m.enqueue_instruction(slice,cmd.bank%2,MemInstruction::Read(cmd.row,id));
                for(unsigned t=0;t<hw::kTileRows;++t)if(f.cell(edge_col,t,0,id).valid){
                    if(z.hit.test(t))throw std::logic_error("repeated gather tile");
                    for(unsigned j=0;j<hw::kLanesPerTile;++j){auto cell=f.cell(edge_col,t,j,id);
                        if(!cell.valid)throw std::logic_error("partial gather");
                        z.data.payload[t][j]=cell.data;f.consume(edge_col,t,j,id);}
                    z.hit.set(t);++e.tile_gathers;
                }
            }else {
                if(w.age<hw::kTileRows)f.stage_payload_segment(edge_col,w.age,id,w.data.payload[w.age],0,"transport");
                const auto distance=edge_col-m.ports().input_column(slice,StreamDirection::West);
                if(w.age==distance+1)m.enqueue_instruction(slice,cmd.bank%2,MemInstruction::Write(cmd.row,id));
            }
            // Writes enter a registered leaf-commit pin before the registered
            // native return; reads already sample the registered East cells.
            ++z.age;z.committed=w.hit.all();finish=cmd.from_mem?w.hit.all():w.committed;
        }
        for(unsigned h=0;h<2;++h){
            mem_[h].evaluate(fabric_[h],true);fabric_[h].stage_linear_links();
            for(const auto& a:mem_[h].executed_transfers())
                if(a.kind==MemArrayModel::MemTransfer::Kind::StoreStreamToSram){
                    if(!wave_ || h!=wave_->cmd.half || a.mem_slice*2+a.bank!=wave_->cmd.bank ||
                       a.address!=wave_->cmd.row || nw->hit.test(a.tile))throw std::logic_error("unowned MEM commit");
                    nw->hit.set(a.tile);++e.tile_commits;
                }
        }
        ddr_.low();ddr_.validate_posedge();
        for(unsigned h=0;h<2;++h){mem_[h].validate_posedge();fabric_[h].validate_posedge();}
        for(unsigned h=0;h<2;++h){mem_[h].posedge();fabric_[h].posedge();}
        ddr_.posedge();ddr_.high();
        if(finish){
            int i=wave_->owner;e.retire=i;auto& n=*next[i];++n.finished;
            if(n.cmd.from_mem && !n.failed)n.fifo.push_back(nw->data);
            if(i==1 && (!n.cmd.from_mem || n.failed))n.done=true;
            nw.reset();
        }
        if(c_[0] && c_[0]->done && c_[0]->failed)sticky_=true;
        c_=std::move(next);wave_=std::move(nw);
        return e;
    }
private:
    static constexpr unsigned depth=hw::config::kC2cDmaSizing.rt;
    static constexpr unsigned edge_col=15;
    struct Context {
        Command cmd; unsigned issued{},finished{};bool done{},failed{},posted{};
        std::deque<Ddr4Model::RequestId> tickets;std::deque<C2cVector> fifo;
    };
    struct Wave {int owner{};Command cmd;unsigned age{};std::bitset<hw::kTileRows> hit;C2cVector data;bool committed{};};
    static bool same(const Command& a,const Command& b){return a.half==b.half && a.bank==b.bank;}
    static unsigned stream(const Wave& w){return w.owner?w.cmd.sr:(w.cmd.from_mem?w.cmd.lane:24+w.cmd.lane);}
    static bool legal(const Command& c,unsigned i){
        constexpr auto B=hw::kPhysicalVectorBytes;
        return c.half<2 && c.bank<2*hw::kMemSliceColumns && c.lane<8 && (!i || c.sr<32) &&
          c.count && c.row<hw::kSramDepthRows && c.count<=hw::kSramDepthRows-c.row &&
          (i?c.count==1:(c.stride<=UINT32_MAX && c.address%B==0 && (c.count==1 || (c.stride && c.stride%B==0 &&
           c.stride<=(UINT64_MAX-(B-1)-c.address)/(c.count-1)))));
    }
    std::array<MemArrayModel,2> mem_{MemArrayModel(MemStreamPortMap::BetweenBoundaries(),MemArrayModel::MissingStreamPolicy::Error,MemArrayModel::ReadTiming::RegisteredR1),
        MemArrayModel(MemStreamPortMap::BetweenBoundaries(),MemArrayModel::MissingStreamPolicy::Error,MemArrayModel::ReadTiming::RegisteredR1)};
    std::array<StreamRegisterFabric,2> fabric_{StreamRegisterFabric(edge_col+1),StreamRegisterFabric(edge_col+1)};
    Ddr4Model ddr_;bool independent_,sticky_{},enabled_{true};int turn_{},wave_turn_{};
    std::array<std::optional<Context>,2> c_{};std::optional<Wave> wave_;
};
} // namespace ftlpu
