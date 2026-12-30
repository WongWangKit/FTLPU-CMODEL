#pragma once

#include "ftlpu/c2c/ddr4.hpp"
#include "ftlpu/c2c/dma_instruction.hpp"

#include <algorithm>
#include <cstddef>
#include <array>
#include <deque>
#include <functional>
#include <optional>
#include <utility>
#include <vector>

namespace ftlpu {

class C2cDmaEngine {
public:
    struct CycleTrace {
        const char *stage{};
        C2cDmaInstruction instruction;
        std::uint64_t address{}, tag{};
        std::size_t vector_index{}, next_vector{}, completed{}, outstanding{}, fifo{};
    };
    void enable_cycle_trace(bool enabled=true){cycle_trace_enabled_=enabled;}
    const std::vector<CycleTrace>& last_cycle_trace() const {return cycle_trace_;}
    struct BeatTrace {
        C2cDmaDirection direction{C2cDmaDirection::Ddr4ToC2c};
        std::uint64_t ddr4_address{0};
        std::size_t vector_index{0};
        std::uint64_t vector_tag{0};
    };

    struct Completion {
        C2cDmaDirection direction{C2cDmaDirection::Ddr4ToC2c};
        std::uint64_t ddr4_address{0};
        std::size_t vector_count{0};
        std::uint32_t sync_tag{0};
    };

    explicit C2cDmaEngine(
        Ddr4Model& ddr4,
        std::size_t fifo_depth_vectors = AxiProfile::data_rx_beats,
        std::size_t stream_count = 1,
        std::size_t transport_lane_base = 0,
        bool instruction_port = false)
        : ddr4_(ddr4)
        , fifo_depth_vectors_(fifo_depth_vectors)
        , stream_count_(stream_count)
        , transport_lane_base_(transport_lane_base), instruction_port_(instruction_port)
    {
        limits_.validate();
        if (fifo_depth_vectors_ == 0) {
            throw std::invalid_argument(
                "C2C DMA FIFO depth must be non-zero");
        }
        if (stream_count_ == 0
            || stream_count_ > hw::kC2cStreamsPerDirection
            || (instruction_port_ ? (transport_lane_base_ != AxiProfile::instruction_base ||
                                     stream_count_ > AxiProfile::chains)
                                  : transport_lane_base_ > AxiProfile::instruction_base - stream_count_)) {
            throw std::invalid_argument(
                "C2C DMA stream count exceeds the physical fabric");
        }
    }

    void reset()
    {
        dormant_ = false;
        quiet_cycles_ = 0;
        cycle_trace_.clear(); events_.clear();
        for (auto& queue : queues_) queue.clear();
        for (auto& p:ports_) p={};
        input_.clear(); phase_=0; serial_=0; stats_={}; ar_cursor_=0;
        for (auto& fifo : outbound_) fifo.clear();
        for (auto& fifo : inbound_) fifo.clear();

        last_beat_.reset();
        completions_.clear();
        pending_completion_notifications_ = 0;
        pending_completion_sync_tags_.clear();
        last_read_request_.reset();
        load_credit_wait_ = false;
        cycle_ = 0;
    }

    struct Event {
        std::uint64_t sequence{}, address{};
        std::size_t stream{}, count{};
        bool returned{};
        unsigned id{};
    };
    const auto& events() const {return events_;}
    struct Counters {
        std::size_t offered{},published{},desc_wait{},queue_wait{},ar{},aw{},read_id_wait{},
                    write_id_wait{},rx_wait{},tx_wait{},hol_wait{},r{},b{},peak_rx{},peak_reads{},
                    addr_wait{},w_before_aw{},alias_wait{};
    };
    const Counters& counters() const {return stats_;}
    void configure(AxiLimits limits) {
        if(!drained()) throw std::logic_error("cannot change live AXI limits");
        limits.validate(); limits_=limits;
    }
    std::size_t stream_count() const {return stream_count_;}
    bool can_issue() const {return input_.size()<pins::desc_fifo*stream_count_;}
    void issue(C2cDmaInstruction instruction)
    {
        validate_issue(instruction, false);
        enqueue_validated(instruction);
    }

    bool idle() const noexcept
    {
        if (dormant_) return true;
        if(!input_.empty()) return false;
        for (std::size_t stream = 0; stream < stream_count_; ++stream) {
            if (!queues_[stream].empty() || !ports_[stream].contexts.empty())
                return false;
        }
        return true;
    }

    bool drained() const noexcept {
        if (dormant_) return true;
        if (!idle()) return false;
        for (std::size_t stream=0;stream<stream_count_;++stream)
            if (!inbound_[stream].empty() || !outbound_[stream].empty()) return false;
        return true;
    }

    std::size_t queued_instruction_count() const noexcept
    {
        std::size_t count = input_.size();
        for (std::size_t stream = 0; stream < stream_count_; ++stream)
            count += queues_[stream].size()
                + ports_[stream].contexts.size();
        return count;
    }

    std::size_t cycle() const noexcept { return cycle_; }
    const std::optional<std::uint64_t>& last_read_request() const noexcept
    { return last_read_request_; }
    bool load_credit_wait() const noexcept { return load_credit_wait_; }
    std::size_t fifo_depth_vectors() const noexcept { return fifo_depth_vectors_; }
    std::size_t outstanding_reads(std::size_t stream = 0) const noexcept
    { return stream < stream_count_ ? ports_[stream].reads.size() : 0; }
    // Includes an AR held under backpressure, even before a DDR request exists.
    std::size_t reserved_rx_beats(std::size_t stream = 0) const noexcept {
        if (stream >= stream_count_) return 0;
        const auto& p = ports_[stream];
        return p.reads.size() + inbound_[stream].size() + (p.ar ? p.ar->beats : 0);
    }
    const std::optional<BeatTrace>& last_beat() const noexcept
    {
        return last_beat_;
    }
    const std::vector<Completion>& completions() const noexcept
    {
        return completions_;
    }

    bool take_completion_notification() noexcept
    {
        if (pending_completion_notifications_ == 0) {
            return false;
        }
        --pending_completion_notifications_;
        return true;
    }

    std::optional<std::uint32_t> take_completion_sync_tag() noexcept
    {
        if (pending_completion_sync_tags_.empty()) return std::nullopt;
        const auto tag = pending_completion_sync_tags_.front();
        pending_completion_sync_tags_.pop_front();
        return tag;
    }
    // Optional diagnostic history, independent of hardware notification tokens.
    void clear_completion_history() noexcept { completions_.clear(); }

    // C2C TX-facing FIFO.
    std::size_t tx_free(std::size_t stream) const noexcept {
        return stream < stream_count_
            ? limits_.tx - outbound_[stream].size() - ports_[stream].sending : 0;
    }
    bool can_send(std::size_t stream = 0) const noexcept { return tx_free(stream)!=0; }

    void send(C2cVector vector, std::size_t stream = 0)
    {
        require_stream(stream);
        if (!can_send(stream)) {
            throw std::logic_error("C2C DMA TX FIFO is full");
        }
        dormant_ = false;
        outbound_[stream].push_back(std::move(vector));
    }

    // C2C RX-facing FIFO.
    bool receive_ready(std::size_t stream = 0) const noexcept
    {
        return stream < stream_count_ && !inbound_[stream].empty()
            && (!registered_ar() || ports_[stream].readable != 0);
    }

    std::size_t receive_queue_size(std::size_t stream = 0) const noexcept
    {
        return stream < stream_count_ ? inbound_[stream].size() : 0;
    }

    C2cVector pop_received(std::size_t stream = 0)
    {
        require_stream(stream);
        if (window_owns_port_ && window_owns_port_(stream))
            throw std::logic_error("native window owns this RX port");
        return pop_received_from_rx(stream);
    }

    const C2cVector& front_received(std::size_t stream = 0) const
    {
        require_stream(stream);
        if (!receive_ready(stream))
            throw std::logic_error("C2C DMA RX data not ready");
        return inbound_[stream].front();
    }

    std::size_t outbound_queue_size(std::size_t stream = 0) const noexcept
    {
        return stream < stream_count_ ? outbound_[stream].size() : 0;
    }

    // Wake on descriptor admission, AR/AW, a FIFO transition or an
    // actual DDR response. Never skip a held AXI request or a head-of-line
    // wait with a buffered out-of-order response.
    bool awaiting_response() const {
        if (cycle_trace_enabled_ || !input_.empty() || ddr4_.response_pending() ||
            pending_completion_notifications_ || !pending_completion_sync_tags_.empty()) return false;
        if (dormant_) return true;
        for (std::size_t s=0; s<stream_count_; ++s) {
            const auto& p = ports_[s];
            if (!queues_[s].empty() || p.ar || p.held_read || p.held_write ||
                !p.writes.empty() || p.sending || !inbound_[s].empty() || !outbound_[s].empty())
                return false;
            for (const auto& c : p.contexts)
                if (c.store() || c.next != c.inst.vector_count || c.done == c.inst.vector_count)
                    return false;
            for (const auto& r : p.reads) if (r.value) return false;
        }
        return true;
    }
    void advance_wait(std::size_t n) {
        cycle_ += n;
        quiet_cycles_ += n;
        if (dormant_) return;
        cycle_trace_.clear(); events_.clear();
        last_beat_.reset();
        last_read_request_.reset();
        load_credit_wait_ = false;
        for (std::size_t s=0; s<stream_count_; ++s) {
            auto& p = ports_[s];
            p.readable = 0;
            p.rx_reserved = p.reads.size();
            p.ar_busy = p.rid;
        }
    }
    std::uint64_t quiet_cycles() const noexcept { return quiet_cycles_; }
    void tick_events() {
        if (!awaiting_response()) return tick();
        advance_wait(1);
        // After an empty edge there is no port-local deadline. The next
        // descriptor, TX vector, DDR response or trace request wakes us.
        if (!dormant_) {
            for (std::size_t s = 0; s < stream_count_; ++s)
                if (!ports_[s].contexts.empty() || !ports_[s].reads.empty()) return;
            dormant_ = true;
        }
    }
    void tick()
    {
        dormant_ = false;
        cycle_trace_.clear(); events_.clear();
        last_beat_.reset();
        last_read_request_.reset();
        load_credit_wait_ = false;
        // No idle token accumulation. The head owns both descriptor halves.
        if(!input_.empty()) {
            auto& q=queues_[input_.front().stream_index];
            const auto cost=instruction_port_?1:limits_.denominator;
            if(q.size()>=pins::desc_fifo) ++stats_.queue_wait;
            else if((phase_+=instruction_port_?1:limits_.numerator)>=cost) {
                phase_-=cost;
                q.push_back(input_.front()); input_.pop_front(); ++stats_.published;
            } else ++stats_.desc_wait;
        }
        const auto deferred = arbitrate_read_credits();
        for(std::size_t s=0;s<stream_count_;++s) {
            auto& p=ports_[s];
            auto& q=queues_[s];
            // Synchronous D RAM: fetch from the pre-edge filled bitmap.
            // An R beat sampled by collect below cannot bypass the read port.
            if(registered_ar()) p.readable=inbound_[s].size();
            if(!q.empty()) {
                const bool store=q.front().direction==C2cDmaDirection::C2cToDdr4;
                auto n=std::count_if(p.contexts.begin(),p.contexts.end(),[&](auto& c){return c.store()==store;});
                if(n<(store?1:2)) {
                    p.contexts.push_back({q.front(),++serial_});q.pop_front();
                    trace("activate",s,p.contexts.back(),0);
                }
            }
            if(p.contexts.empty()) {
                p.rx_reserved=inbound_[s].size();
                continue;
            }
            if(registered_ar() || limits_.registered_credit) {
                p.ar_busy=p.rid;
                if(p.ar) p.ar_busy[p.ar->id]=true;
            }
            collect(s,p);
            // The distributed D port can replace a firing AR on the same
            // edge. Its owner, cursor, ID and reservation are stable until fire.
            if(p.ar && !deferred[s]) {
                const auto request=*p.ar;
                if(post_read(s,p,owner(p,request.owner),request)) p.ar.reset();
            }
            bool ar=p.ar.has_value(),aw=false;
            for(auto& c:p.contexts) {
                if(c.next==c.inst.vector_count) continue;
                bool hazard=false;
                for(auto& prev:p.contexts) {
                    if(&prev==&c) break;
                    if(prev.done==prev.inst.vector_count || (!prev.store() && !c.store())) continue;
                    const auto last=[](const auto& d){return d.vector_address(d.vector_count-1)+hw::kPhysicalVectorBytes-1;};
                    if(prev.inst.indexed || c.inst.indexed ||
                        (prev.inst.ddr4_address<=last(c.inst) && c.inst.ddr4_address<=last(prev.inst))) hazard=true;
                }
                if(hazard) {
                    ++stats_.alias_wait;
                    (c.store()?aw:ar)=true;
                    continue;
                }
                trace("active",s,c,c.next);
                if(c.store()) {
                    if(!aw) write(s,p,c);
                    aw=true;
                } else {
                    if(!ar) read(s,p,c);
                    ar=true;
                }
            }
            // The next prepare sees the pre-edge count, before Native pops.
            p.rx_reserved=reserved_rx_beats(s);
            while(!p.contexts.empty()) {
                auto& c=p.contexts.front();
                if(c.done!=c.inst.vector_count) break;
                const auto& i=c.inst;
                completions_.push_back({i.direction,i.ddr4_address,i.vector_count,i.sync_tag});
                ++pending_completion_notifications_;
                pending_completion_sync_tags_.push_back(i.sync_tag);
                trace("complete",s,c,c.done);
                p.contexts.pop_front();
            }
        }
        ++cycle_;
    }

private:
    friend class C2cDmaSystem;
    friend class C2cRxSlice;
    C2cVector pop_received_from_rx(std::size_t stream) {
        require_stream(stream);
        if (!receive_ready(stream)) {
            throw std::logic_error("C2C DMA RX data not ready");
        }
        if(registered_ar()) --ports_[stream].readable;
        auto vector = std::move(inbound_[stream].front());
        inbound_[stream].pop_front();
        return vector;
    }
    // Only the system can submit a load paired with an RX and a MEM owner.
    // This checks a scheduling constraint, not a tag encoded on the wire.
    std::function<bool(std::size_t)> window_owns_port_;

    void validate_issue(const C2cDmaInstruction& instruction, bool windowed) const {
        instruction.validate();
        const auto stream = instruction.stream_index;
        require_stream(stream);
        if(AxiProfile::distributed && (instruction.ddr4_address%AxiProfile::beat ||
            !instruction.address_stride_bytes || instruction.address_stride_bytes%AxiProfile::beat))
            throw std::invalid_argument("AXI v1 requires full aligned beats");
        if(!can_issue()) throw std::overflow_error("descriptor input full");
        if(instruction_port_ && instruction.direction!=C2cDmaDirection::Ddr4ToC2c)
            throw std::invalid_argument("read-only instruction chain");
        if (instruction.direction != C2cDmaDirection::Ddr4ToC2c) return;

        const bool owned = window_owns_port_ && window_owns_port_(stream);
        if (!windowed && owned)
            throw std::logic_error("D load conflicts with a pending native window on this port");
        if (windowed && !owned && has_unconsumed_load(stream))
            throw std::logic_error("native window conflicts with an unconsumed D load on this port");
    }

    bool has_unconsumed_load(std::size_t stream) const {
        const auto load = [stream](const C2cDmaInstruction& op) {
            return op.stream_index == stream && op.direction == C2cDmaDirection::Ddr4ToC2c;
        };
        const auto& q = queues_[stream];
        const auto& active = ports_[stream].contexts;
        // A completed load can still own RX data even when idle() is true.
        return !inbound_[stream].empty()
            || std::any_of(input_.begin(), input_.end(), load)
            || std::any_of(q.begin(), q.end(), load)
            || std::any_of(active.begin(), active.end(), [](const auto& c) {
                return !c.store() && c.done != c.inst.vector_count;
            });
    }

    void enqueue_validated(const C2cDmaInstruction& instruction) {
        dormant_ = false;
        input_.push_back(instruction);
        ++stats_.offered;
    }

    struct Context {
        C2cDmaInstruction inst;
        std::uint64_t serial;
        std::size_t next{},done{};
        std::optional<Ddr4Model::RequestId> metadata;
        unsigned meta_id{};
        bool store() const {return inst.direction==C2cDmaDirection::C2cToDdr4;}
    };
    struct Pending {
        Ddr4Model::RequestId key;
        std::uint64_t owner;
        std::size_t index;
        unsigned id;
        bool last;
        std::optional<C2cVector> value;
    };
    struct ReadAddress {
        std::uint64_t owner;
        unsigned id;
        std::size_t beats; // Zero for an index fetch, which bypasses the D RAM.
    };
    bool registered_ar() const { return AxiProfile::distributed && !instruction_port_; }
    struct Port {
        std::deque<Context> contexts;
        std::deque<Pending> reads,writes;
        std::array<bool,48> rid{},ar_busy{};
        std::array<bool,32> wid{};
        std::size_t sending{},rx_reserved{},readable{};
        std::optional<ReadAddress> ar;
        std::optional<unsigned> held_read,held_write;
        bool skid{};
    };
    // The finite DDR queue is shared. When several held ARs compete for
    // its last credits, reserve full bursts in rotating order. Keep the
    // actual port tick order (including completions and AWs) unchanged.
    std::array<bool,hw::kC2cStreamsPerDirection> arbitrate_read_credits() {
        std::array<bool,hw::kC2cStreamsPerDirection> deferred{};
        auto free = ddr4_.available();
        if (!registered_ar() || free >= stream_count_ * AxiProfile::burst) return deferred;
        const auto start = ar_cursor_;
        for (std::size_t i = 0; i < stream_count_; ++i) {
            const auto s = (start + i) % stream_count_;
            const auto& ar = ports_[s].ar;
            if (!ar || !ddr4_.ready(transport_lane_base_ + s).ar) continue;
            const auto cost = ar->beats ? ar->beats : 1;
            if (free < cost) {
                deferred[s] = true;
                // Do not let a stream of short tails starve a full AR.
                free = 0;
            } else {
                free -= cost;
                ar_cursor_ = (s + 1) % stream_count_;
            }
        }
        return deferred;
    }

    void trace(const char* stage,std::size_t s,const Context& c,std::size_t index) {
        if(!cycle_trace_enabled_) return;
        auto address=c.inst.vector_address(std::min(index,c.inst.vector_count-1));
        cycle_trace_.push_back({stage,c.inst,address,c.inst.vector_tag_base+index,index,
            c.next,c.done,ports_[s].reads.size(),inbound_[s].size()});
    }
    static Context& owner(Port& p,std::uint64_t seq) {
        for(auto& c:p.contexts) if(c.serial==seq) return c;
        throw std::logic_error("orphan AXI response");
    }
    void collect(std::size_t s,Port& p) {
        for(auto& r:p.reads) {
            if(r.value || !ddr4_.read_completion_ready(r.key)) continue;
            auto& c=owner(p,r.owner);
            auto got=ddr4_.pop_read_completion(r.key);
            if(got.address!=c.inst.vector_address(r.index) || !p.rid.at(r.id))
                throw std::logic_error("unexpected R response");
            r.value=std::move(got.vector);
            r.value->vector_tag=c.inst.vector_tag_base+r.index;
            if(r.last) p.rid[r.id]=false;
            if(instruction_port_) events_.push_back({c.inst.vector_tag_base,got.address,s,1,true});
            ++stats_.r;
        }
        if(!p.reads.empty() && !p.reads.front().value && std::any_of(p.reads.begin(),p.reads.end(),
              [](auto& r){return bool(r.value);})) ++stats_.hol_wait;
        while(!p.reads.empty() && p.reads.front().value) {
            auto& r=p.reads.front(); auto& c=owner(p,r.owner);
            last_beat_={c.inst.direction,c.inst.vector_address(r.index),r.index,r.value->vector_tag};
            inbound_[s].push_back(std::move(*r.value));
            ++c.done; trace("data_return",s,c,r.index);
            p.reads.pop_front();
        }
        // W releases one TX credit. Only WLAST has a matching B, and a
        // store cannot complete while even one of those responses is missing.
        for (const auto& g : ddr4_.grants()) {
            if (!g.write || !g.tail || g.port != transport_lane_base_ + s) continue;
            auto w = std::find_if(p.writes.begin(), p.writes.end(),
                                  [&](const Pending& w) { return w.key == g.request; });
            if (w == p.writes.end()) continue;
            if (!p.sending || w->last != g.burst_last || w->id != g.id)
                throw std::logic_error("unexpected W grant");
            --p.sending;
            if (!w->last) {
                ++owner(p, w->owner).done;
                p.writes.erase(w);
            }
        }
        std::erase_if(p.writes,[&](auto& w){
            if(!ddr4_.write_completion_ready(w.key)) return false;
            auto got=ddr4_.pop_write_completion(w.key);
            auto& c=owner(p,w.owner);
            if(got.address!=c.inst.vector_address(w.index) || !p.wid.at(w.id))
                throw std::logic_error("unexpected B response");
            if(w.last) {p.wid[w.id]=false;++stats_.b;}
            ++c.done;
            last_beat_={c.inst.direction,got.address,w.index,w.value->vector_tag};
            trace("write_complete",s,c,w.index);
            return true;
        });
    }
    void read(std::size_t s,Port& p,Context& c) {
        auto& i=c.inst;
        auto count=instruction_port_?pins::i_outstanding:limits_.read_ids;
        const auto& busy=(registered_ar() || limits_.registered_credit)?p.ar_busy:p.rid;
        auto id=unsigned(std::find(busy.begin(),busy.begin()+count,false)-busy.begin());
        if(i.indexed && c.metadata) {
            if(!ddr4_.read_completion_ready(*c.metadata)) return;
            auto m=ddr4_.pop_read_completion(*c.metadata);
            unsigned idx=0;
            for(unsigned j=0;j<4;++j) {
                auto off=(i.index_address%32)+j;
                idx|=unsigned(m.vector.payload[off/hw::kLanesPerTile][off%hw::kLanesPerTile])<<(8*j);
            }
            if(idx>=i.index_limit || i.vector_address(i.vector_count-1)>UINT64_MAX-31-512ull*idx)
                throw std::out_of_range("invalid INDEXED_LOAD index");
            i.ddr4_address+=512ull*idx; i.indexed=false;
            p.rid[c.meta_id]=false; return;
        }
        if(p.held_read) id=*p.held_read;
        if(id==count){++stats_.read_id_wait;return;}
        const auto n=i.indexed ? 0 : AxiProfile::length(i.vector_address(c.next),
            i.vector_count-c.next,i.address_stride_bytes,
            std::min(fifo_depth_vectors_,ddr4_.config().request_queue_depth));
        const auto reserved=p.reads.size()+inbound_[s].size();
        if(reserved+n>fifo_depth_vectors_ ||
           ((registered_ar() || limits_.registered_credit) && p.rx_reserved+n>fifo_depth_vectors_)) {
            ++stats_.rx_wait;load_credit_wait_=true;trace("credit_wait",s,c,c.next);return;
        }
        ReadAddress request{c.serial,id,n};
        if(registered_ar()) {
            p.ar=request;
            stats_.peak_rx=std::max(stats_.peak_rx,reserved+n);
            trace("ar_prepare",s,c,c.next);
        } else {
            post_read(s,p,c,request);
        }
    }
    bool post_read(std::size_t s,Port& p,Context& c,ReadAddress request) {
        auto& i=c.inst;
        const auto port=transport_lane_base_+s;
        const auto id=request.id, physical=limits_.rid_base+id;
        const auto n=request.beats;
        if(ddr4_.available()<(n?n:1)) return false;
        if(!ddr4_.can_accept_request(2*port)) {
            // I only holds an ID on AR backpressure, not on queue exhaustion.
            if(!registered_ar()) p.held_read=id;
            ++stats_.addr_wait;return false;
        }
        p.held_read.reset();
        if(!n) {
            c.metadata=ddr4_.request_read_burst(i.index_address&~31ull,2*port,
                                               {physical,1,i.station,2});
            c.meta_id=id;p.rid[id]=true;return true;
        }
        const auto a=i.vector_address(c.next);
        const auto first = ddr4_.request_read_burst(a, 2*port,
            {physical, n, i.station, unsigned(i.address_stride_bytes != AxiProfile::beat)});
        if(instruction_port_ || cycle_trace_enabled_)
            events_.push_back({c.inst.vector_tag_base,a,s,n,false,physical});
        last_read_request_=a;p.rid[id]=true;++stats_.ar;
        trace("ddr_read_request",s,c,c.next);
        for(unsigned b=0;b<n;++b) {
            const bool last=b+1==n;
            auto key=first+b;
            p.reads.push_back({key,c.serial,c.next++,id,last,{}});
        }
        stats_.peak_rx=std::max(stats_.peak_rx,p.reads.size()+inbound_[s].size());
        stats_.peak_reads=std::max(stats_.peak_reads,std::size_t(std::count(p.rid.begin(),p.rid.end(),true)));
        return true;
    }
    void write(std::size_t s,Port& p,Context& c) {
        auto& i=c.inst;
        auto a=i.vector_address(c.next);
        auto n=AxiProfile::length(a,i.vector_count-c.next,i.address_stride_bytes,
            std::min(limits_.tx,ddr4_.config().request_queue_depth));
        auto id=unsigned(std::find(p.wid.begin(),p.wid.begin()+limits_.write_ids,false)-p.wid.begin());
        if(p.held_write) id=*p.held_write;
        if(id==limits_.write_ids){++stats_.write_id_wait;return;}
        if(n>outbound_[s].size() || n>ddr4_.available()){++stats_.tx_wait;return;}
        auto& ready=ddr4_.ready(transport_lane_base_+s);
        if(p.sending) {++stats_.tx_wait;return;}
        if(!ddr4_.can_accept_request(2*(transport_lane_base_+s)+1)) {
            p.held_write=id;
            if(ready.w && !p.skid) {p.skid=true; ++stats_.w_before_aw;}
            ++stats_.addr_wait;
            return;
        }
        // Hold TX data and credits until the whole AW is accepted.
        std::vector<C2cVector> data(outbound_[s].begin(), outbound_[s].begin()+n);
        const auto first = ddr4_.request_write_burst(a, 2*(transport_lane_base_+s)+1,
            {id, n, i.station, unsigned(i.address_stride_bytes != AxiProfile::beat), p.skid},
            std::move(data));
        p.held_write.reset();
        ++stats_.aw; p.wid[id]=true; p.sending+=n;
        trace("ddr_write_request",s,c,c.next);
        for(unsigned b=0;b<n;++b) {
            const bool last=b+1==n;
            auto v=std::move(outbound_[s].front());outbound_[s].pop_front();
            auto key=first+b;
            p.writes.push_back({key,c.serial,c.next++,id,last,std::move(v)});
        }
        p.skid=false;
    }

    void require_stream(std::size_t stream) const
    {
        if (stream >= stream_count_)
            throw std::out_of_range(
                "C2C DMA stream is disabled by hardware configuration");
    }

    Ddr4Model& ddr4_;
    bool cycle_trace_enabled_{};
    std::vector<CycleTrace> cycle_trace_; // One tick only; bounded by streams and finite outstanding credits.
    std::size_t fifo_depth_vectors_;
    std::size_t stream_count_{1};
    std::size_t transport_lane_base_{0};
    std::array<std::deque<C2cVector>, hw::kC2cStreamsPerDirection> outbound_{};
    std::array<std::deque<C2cVector>, hw::kC2cStreamsPerDirection> inbound_{};
    std::array<std::deque<C2cDmaInstruction>, hw::kC2cStreamsPerDirection> queues_{};
    std::array<Port,hw::kC2cStreamsPerDirection> ports_{};
    std::vector<Event> events_;
    std::deque<C2cDmaInstruction> input_;
    AxiLimits limits_{};
    Counters stats_{};
    bool instruction_port_{};
    std::size_t phase_{}, ar_cursor_{};
    std::uint64_t serial_{};
    std::optional<BeatTrace> last_beat_{};
    std::vector<Completion> completions_{};
    std::size_t pending_completion_notifications_{0};
    std::deque<std::uint32_t> pending_completion_sync_tags_{};
    std::size_t cycle_{0};
    bool dormant_{};
    std::uint64_t quiet_cycles_{};
    std::optional<std::uint64_t> last_read_request_{};
    bool load_credit_wait_{false};
};

} // namespace ftlpu
