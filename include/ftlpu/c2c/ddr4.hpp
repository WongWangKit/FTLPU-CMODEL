#pragma once

#include "ftlpu/c2c/types.hpp"
#include "ftlpu/c2c/axi_profile.hpp"
#include <map>
#include <tuple>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <limits>
#include <optional>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ftlpu {

struct Ddr4Config {
    std::size_t beat_bytes{hw::kC2cBytesPerStreamPerCycle};
    std::size_t read_latency_cycles{pins::ddr_read_latency_cycles};
    std::size_t write_latency_cycles{pins::ddr_write_latency_cycles};
    std::size_t request_queue_depth{pins::ddr_request_queue_depth};
    std::size_t transfer_channels{AxiProfile::distributed ? 44u : AxiProfile::instruction_base};
    std::uint64_t lpu_clock_hz{pins::lpu_clock_mhz * 1000000ULL};
    std::uint64_t peak_bandwidth_bytes_per_second{pins::ddr_peak_bandwidth_mbytes_per_second * 1000000ULL};
    std::size_t read_latency_jitter_cycles{pins::ddr_read_latency_jitter_cycles};
    std::size_t write_latency_jitter_cycles{pins::ddr_write_latency_jitter_cycles};
    std::uint64_t latency_random_seed{pins::ddr_latency_random_seed};
    std::array<unsigned,3> row_penalty{0,pins::closed_cycles,pins::conflict_cycles};
    std::array<unsigned,3> route_penalty{0,pins::far_cycles,pins::cross_cycles};
    bool locality{AxiProfile::distributed};
    // Service policy only: never changes address, ID allocation or due time.
    bool oldest_ready{pins::oldest_ready};
    unsigned turn_cycles{pins::turn_cycles};
    std::size_t ports{AxiProfile::instruction_base + AxiProfile::chains};
    unsigned command_age_limit{pins::command_age_limit};
    unsigned refresh_interval{pins::refresh_interval};
    unsigned refresh_cycles{pins::refresh_cycles};
    bool ideal{false}; // No DRAM wait; AXI beats, IDs, credits and response edges remain.

    void validate() const
    {
        if (beat_bytes == 0 || beat_bytes > hw::kPhysicalVectorBytes) {
            throw std::invalid_argument(
                "DDR4 beat_bytes must fit within one C2C vector");
        }
        if (read_latency_jitter_cycles == SIZE_MAX || write_latency_jitter_cycles == SIZE_MAX)
            throw std::invalid_argument("invalid DDR latency range");
        if (request_queue_depth == 0) {
            throw std::invalid_argument(
                "DDR4 request queue depth must be non-zero");
        }
        if (!transfer_channels || !ports || ports>64 || transfer_channels>128)
            throw std::invalid_argument("invalid memory service width");
        if (!command_age_limit || refresh_interval < 2 || refresh_cycles >= refresh_interval ||
            (refresh_cycles && *std::max_element(row_penalty.begin(), row_penalty.end())
                >= refresh_interval - refresh_cycles))
            throw std::invalid_argument("invalid bank arbitration or refresh timing");
        if ((AxiProfile::distributed && lpu_clock_hz!=500000000) || lpu_clock_hz == 0
            || peak_bandwidth_bytes_per_second == 0) {
            throw std::invalid_argument(
                "DDR4 clock and peak bandwidth must be non-zero");
        }
    }
};

class Ddr4Model {
public:
    using RequestId = std::uint64_t;

    struct ReadCompletion {
        RequestId id{0};
        std::uint64_t address{0};
        C2cVector vector{};
    };

    struct WriteCompletion {
        RequestId id{0};
        std::uint64_t address{0};
    };

    struct BeatTrace {
        RequestId id{0};
        bool write{false};
        std::uint64_t address{0};
        std::size_t byte_count{0};
    };

    struct Burst {
        unsigned id{}, index{}, station{}, access{}; // access: contiguous, strided, index
        std::uint64_t base{};
        bool last{true},skid{};
    };
    struct Ready {bool ar=true, r=true, aw=true, w=true, b=true;};
    // Backpressure pins for deterministic replay. One registered W skid per port.
    Ready& ready(std::size_t port) {return ready_.at(port);}
    struct Grant {
        RequestId request;
        std::uint64_t address;
        std::size_t issue, ready, service, port;
        unsigned channel, bank, hit, distance, id, access;
        bool write, tail, burst_last; // final fragment of beat / final beat of burst
    };
    const auto& grants() const noexcept { return grants_; }
    const auto& histogram() const noexcept { return histogram_; }
    const auto& refresh_counts() const noexcept { return refresh_counts_; }
    static constexpr unsigned channel(std::uint64_t a) { return (a>>8)&1; }
    std::size_t available() const {
        return config_.request_queue_depth - (active_.size()+requests_.size()+responses_.size());
    }
    void dump(std::ostream& o) const {
        o<<"profile="<<pins::profile_hash<<" abi="<<AxiProfile::abi()<<" axi="<<pins::version
         <<" rows="<<hw::kSramDepthRows<<" Hz="<<config_.lpu_clock_hz<<" B/s="<<config_.peak_bandwidth_bytes_per_second
         <<" read_order="<<(config_.oldest_ready?"oldest-ready":"id-rr")
         <<" transfers="<<config_.transfer_channels<<" turn="<<config_.turn_cycles
         <<" ports="<<config_.ports<<" depth="<<config_.request_queue_depth<<" locality="<<config_.locality
         <<" ideal="<<config_.ideal<<" age="<<config_.command_age_limit
         <<" refresh="<<config_.refresh_interval<<"/"<<config_.refresh_cycles
         <<" seed="<<config_.latency_random_seed<<" read="<<config_.read_latency_cycles
         <<" write="<<config_.write_latency_cycles<<" I_O="<<pins::i_outstanding
         <<" D_O="<<pins::d_read_outstanding<<" RX="<<hw::config::kDmaFifoDepthVectors
         <<" TX="<<pins::d_tx_beats<<" S="<<pins::d_waves<<" desc="<<pins::desc_rate_num<<"/"<<pins::desc_rate_den;
    }

    explicit Ddr4Model(Ddr4Config config = {})
        : config_(config)
    {
        config_.validate();
    }

    void configure(Ddr4Config config)
    {
        if (!drained())
            throw std::logic_error(
                "cannot reconfigure DDR4 while requests are active");
        config.validate();
        config_ = config;
        last_write_={}; ready_={};
        clear_schedule();
    }

    void reset_execution_state()
    {
        requests_.clear(); live_.clear(); last_write_={}; ready_={};
        active_.clear();
        read_completions_.clear();
        write_completions_.clear();
        cycle_ = 0;
        next_request_id_ = 1;
        last_beat_.reset();
        clear_schedule();
    }

private:
    void clear_schedule() {
        open_.clear(); rr_={}; histogram_.clear(); grants_.clear(); responses_.clear();
        refresh_counts_={};
        legacy_bytes_=legacy_remainder_=legacy_next_=0;
        read_bytes_transferred_ = 0;
        write_bytes_transferred_ = 0;
    }

public:
    const Ddr4Config& config() const noexcept { return config_; }
    std::size_t read_vector_service_cycles() const noexcept
    {
        const auto transferCycles = static_cast<std::size_t>(
            (static_cast<std::uint64_t>(hw::kPhysicalVectorBytes)
                    * config_.lpu_clock_hz
                + config_.peak_bandwidth_bytes_per_second - 1)
            / config_.peak_bandwidth_bytes_per_second);
        const auto beatCycles = (hw::kPhysicalVectorBytes + config_.beat_bytes - 1)
            / config_.beat_bytes;
        return config_.read_latency_cycles
            + config_.read_latency_jitter_cycles + std::max(transferCycles, beatCycles) + 1;
    }
    std::size_t cycle() const noexcept { return cycle_; }
    bool idle() const noexcept
    {
        return requests_.empty() && active_.empty() && responses_.empty();
    }
    bool drained() const noexcept {
        return idle() && read_completions_.empty() && write_completions_.empty();
    }
    const std::optional<BeatTrace>& last_beat() const noexcept
    {
        return last_beat_;
    }
    std::uint64_t read_bytes_transferred() const noexcept
    {
        return read_bytes_transferred_;
    }
    std::uint64_t write_bytes_transferred() const noexcept
    {
        return write_bytes_transferred_;
    }
    std::uint64_t bytes_transferred() const noexcept
    {
        return read_bytes_transferred_ + write_bytes_transferred_;
    }
    bool can_accept_request() const noexcept
    {
        return available()!=0;
    }
    RequestId request_read(std::uint64_t address,
        std::optional<std::size_t> lane = std::nullopt, std::optional<Burst> burst = {}) {
        return enqueue(address,{},false,lane,burst);
    }
    RequestId request_write(std::uint64_t address,C2cVector v,
        std::optional<std::size_t> lane = std::nullopt, std::optional<Burst> burst = {}) {
        return enqueue(address,std::move(v),true,lane,burst);
    }

    bool read_completion_ready(RequestId id) const noexcept
    {
        return std::any_of(read_completions_.begin(), read_completions_.end(),
            [id](const ReadCompletion& completion) {
                return completion.id == id;
            });
    }

    ReadCompletion pop_read_completion(RequestId id)
    {
        if (!read_completion_ready(id)) {
            throw std::logic_error(
                "DDR4 read completion is not ready or is out of order");
        }
        const auto it = std::find_if(
            read_completions_.begin(), read_completions_.end(),
            [id](const ReadCompletion& completion) {
                return completion.id == id;
            });
        auto completion = std::move(*it);
        read_completions_.erase(it);
        return completion;
    }

    bool write_completion_ready(RequestId id) const noexcept
    {
        return std::any_of(write_completions_.begin(), write_completions_.end(),
            [id](const WriteCompletion& completion) {
                return completion.id == id;
            });
    }

    WriteCompletion pop_write_completion(RequestId id)
    {
        if (!write_completion_ready(id)) {
            throw std::logic_error(
                "DDR4 write completion is not ready or is out of order");
        }
        const auto it = std::find_if(
            write_completions_.begin(), write_completions_.end(),
            [id](const WriteCompletion& completion) {
                return completion.id == id;
            });
        const auto completion = *it;
        write_completions_.erase(it);
        return completion;
    }

    void initialize_vector(std::uint64_t address, const C2cVector& vector)
    {
        validate_vector_range(address);
        write_payload(address, vector);
    }

    C2cVector read_vector(std::uint64_t address) const
    {
        validate_vector_range(address);
        auto vector = C2cVector {};
        for (std::size_t tile = 0; tile < hw::kTileRows; ++tile) {
            for (std::size_t lane = 0; lane < hw::kLanesPerTile; ++lane) {
                const auto offset = tile * hw::kLanesPerTile + lane;
                const std::uint64_t byte_address = address + offset;
                const auto page = pages_.find(
                    byte_address / kStoragePageBytes);
                vector.payload[tile][lane] = page == pages_.end()
                    ? 0
                    : page->second[static_cast<std::size_t>(
                          byte_address % kStoragePageBytes)];
            }
        }
        return vector;
    }

    void tick() {
        last_beat_.reset();
        grants_.clear();
        std::stable_sort(requests_.begin(),requests_.end(),[&](const auto& a,const auto& b){
            return priority(a)<priority(b);
        });
        for (auto& r:requests_) {
            if (config_.ideal) {
                r.due=cycle_;
            } else if (bank_timing() && r.axi) {
                // The DMA already reserves all beats of an AR/AW. Only the
                // leading beat of each 256 B stripe competes for a command.
                r.scheduled=false;
                r.arrival=cycle_;
            } else {
                classify(r);
            }
            active_.push_back({std::move(r),0});
        }
        requests_.clear();
        std::array<std::size_t,2> capacity{budget(0),budget(1)};
        std::size_t left=config_.transfer_channels;
        if (config_.ideal) {
            left=active_.size();
            capacity.fill(left);
        } else if constexpr (!AxiProfile::distributed) {
            // Legacy profiles share a byte budget. In particular, a MAX
            // vector can span several cycles and is not a 32-byte AXI beat.
            legacy_remainder_+=config_.peak_bandwidth_bytes_per_second;
            legacy_bytes_=legacy_remainder_/config_.lpu_clock_hz;
            legacy_remainder_%=config_.lpu_clock_hz;
            capacity.fill(legacy_bytes_ ? left : 0);
        } else if (bank_timing()) {
            schedule_commands(capacity);
        }
        // A virtual generator with no lane constraint is distinct from wired ports.
        std::array<std::vector<ActiveRequest*>,128> eligible;
        for (auto& a:active_) {
            auto& r=a.request;
            if (!r.scheduled || cycle_<r.due) continue;
            if (r.transport_lane) eligible[*r.transport_lane].push_back(&a);
        }
        const auto first=AxiProfile::distributed ? cycle_ : legacy_next_;
        for (std::size_t k=0;k<config_.ports && left;++k) {
            auto port=(first+k)%config_.ports;
            for (int pass=0;pass<2 && left;++pass) {
                auto lane=2*port+1-((pass+cycle_)&1);
                if(!(lane%2) && !ready_[port].r) continue;
                ActiveRequest* chosen=nullptr;
                ActiveRequest* oldest=nullptr;
                bool multi=false;
                unsigned best=256;
                for (auto* a:eligible[lane]) {
                    auto& r=a->request;
                    auto rank=(r.burst.id-rr_[lane])&255;
                    if ((lane%2) && !ready_[port].w && !r.burst.skid) continue;
                    if (!capacity[channel(r.address+a->bytes_transferred)]) continue;
                    if (r.previous && live_.contains(r.previous)) continue;
                    // Native consumes in issue order. A younger ID may fill a
                    // hole only if the older transfer is not serviceable now.
                    // Active requests retain a monotonic admission serial even
                    // when a low AXI ID is recycled after an early RLAST.
                    if (config_.oldest_ready && !(lane%2)) {
                        multi |= r.burst.index!=0 || !r.burst.last;
                        if (!oldest || r.id<oldest->request.id) oldest=a;
                    }
                    if (rank<best) {
                        best=rank; chosen=a;
                    }
                }
                // A pure single-beat stream has no burst to finish. Preserve
                // the original RID rotation (including its ID reuse cadence).
                if (multi) chosen=oldest;
                if (chosen) {
                    serve(*chosen,capacity); --left;
                    if constexpr (!AxiProfile::distributed) legacy_next_=(port+1)%config_.ports;
                    rr_[lane]=(chosen->request.burst.id+1)&255;
                }
            }
        }
        for(auto& a:active_) if (left && a.request.scheduled && !a.request.transport_lane && cycle_>=a.request.due &&
              capacity[channel(a.request.address+a.bytes_transferred)]) {
            serve(a,capacity); --left;
        }
        std::erase_if(active_,[&](ActiveRequest& a){
            if(a.bytes_transferred!=hw::kPhysicalVectorBytes) return false;
            auto& r=a.request;
            live_.erase(r.id);
            if(r.operation==Operation::Read) read_completions_.push_back({r.id,r.address,std::move(r.vector)});
            else responses_.push_back({cycle_+r.b_delay,{r.id,r.address},r.transport_lane.value_or(0)/2,
                r.axi && r.burst.last});
            return true;
        });
        std::array<bool,64> ack{};
        std::erase_if(responses_,[&](const auto& b){
            if(b.due>cycle_ || (b.last && (!ready_[b.port].b || ack[b.port]))) return false;
            if(b.last) ack[b.port]=true;
            write_completions_.push_back(b.reply); return true;
        });
        ++cycle_;
    }

private:
    enum class Operation {Read,Write};
    struct Request {
        RequestId id;
        Operation operation;
        std::uint64_t address;
        C2cVector vector;
        std::optional<std::size_t> transport_lane;
        Burst burst;
        std::size_t issue{},due{},b_delay{};
        RequestId previous{};
        unsigned bank{}, hit{}, distance{};
        bool axi{};
        bool scheduled{true};
        std::size_t arrival{};
    };
    struct ActiveRequest { Request request; std::size_t bytes_transferred; };
    std::vector<Grant> grants_;
    std::map<std::tuple<bool,unsigned,unsigned,unsigned,std::size_t>,std::uint64_t> histogram_;
    struct BankState {std::uint64_t row; std::size_t ready; bool write; std::size_t last_command{};};
    std::array<std::size_t,2> refresh_counts_{};
    std::uint64_t legacy_bytes_{}, legacy_remainder_{};
    std::size_t legacy_next_{};
    std::unordered_map<std::uint64_t,BankState> open_;
    std::unordered_map<RequestId,bool> live_;
    std::array<RequestId,64> last_write_{};
    std::array<unsigned,128> rr_{};
    struct Response {
        std::size_t due;
        WriteCompletion reply;
        std::size_t port;
        bool last;
    };
    std::deque<Response> responses_;
    std::array<Ready,64> ready_{};
    std::size_t priority(const Request& r) const {
        if (!r.transport_lane) return 128;
        auto l=*r.transport_lane;
        return 2*((l/2+config_.ports-cycle_%config_.ports)%config_.ports)+((l+1+cycle_)&1);
    }
    std::size_t budget(unsigned ch) const {
        const auto den=2*config_.lpu_clock_hz*config_.beat_bytes;
        const auto rate=config_.peak_bandwidth_bytes_per_second;
        const auto phase=((cycle_+2*ch)*(rate%den))%den;
        return rate/den+(phase+rate%den>=den);
    }
    RequestId enqueue(std::uint64_t address,C2cVector v,bool write,
                      std::optional<std::size_t> lane,std::optional<Burst> burst) {
        if (burst && (burst->id>255 || burst->station>6 || burst->index>=32 ||
            burst->access>2 || address!=burst->base+hw::kPhysicalVectorBytes*burst->index ||
            (address>>12)!=(burst->base>>12)))
            throw std::invalid_argument("malformed AXI beat");
        if(lane && *lane>=2*config_.ports) throw std::out_of_range("DDR physical port");
        require_request_credit(); validate_vector_range(address);
        const auto id=allocate_request_id();
        Request r{id,write?Operation::Write:Operation::Read,address,std::move(v),lane,
            burst.value_or(Burst{unsigned(id&255),0,0,0,address}),cycle_};
        r.axi=burst.has_value();
        if (r.burst.index) r.previous=id-1;
        if (write && lane) {
            r.previous=last_write_[*lane/2];
            last_write_[*lane/2]=id;
        }
        requests_.push_back(std::move(r)); live_[id]=true;
        return id;
    }
    bool bank_timing() const noexcept {
        return AxiProfile::distributed && config_.locality && !config_.ideal;
    }
    std::size_t registered_delay(const Request& r) const {
        const bool write=r.operation==Operation::Write;
        const auto port=r.transport_lane.value_or(0)/2;
        const auto jitter=write?config_.write_latency_jitter_cycles:config_.read_latency_jitter_cycles;
        const auto delay=(write?config_.write_latency_cycles:config_.read_latency_cycles)
            + (((write?0:(r.burst.base>>5)&255)+r.burst.id+port)%(jitter+1));
        // R/B are consumed by the DMA on the following edge.
        return r.axi && delay ? delay-1 : delay;
    }
    static std::uint64_t page_of(std::uint64_t address) {
        return (((address>>9)<<8)|(address&255))/pins::row_bytes;
    }
    // Schedule bank commands separately from the data-return selector. A
    // blocked RID cannot monopolise a bank or force other ports to wait.
    void schedule_commands(std::array<std::size_t,2>& capacity) {
        const auto edge=cycle_+1;
        const auto interval=config_.refresh_interval;
        std::array<unsigned,2> until_refresh{};
        std::array<bool,2> refreshing{};
        for (unsigned ch=0; ch<2; ++ch) {
            const auto start=ch ? interval/2 : interval;
            const unsigned phase=(edge+interval-start)%interval;
            until_refresh[ch]=interval-phase;
            refreshing[ch]=edge>=start && phase<config_.refresh_cycles;
            if (!refreshing[ch]) continue;
            capacity[ch]=0;
            if (!phase) {
                ++refresh_counts_[ch];
                for (unsigned b=0;b<pins::ddr_banks;++b) open_.erase(2*b+ch);
            }
        }
        struct Choice { Request* request{}; std::size_t score{}, rank{}; };
        std::array<Choice,2*pins::ddr_banks> winners{};
        for (auto& a:active_) {
            auto& r=a.request;
            if (r.scheduled || (r.burst.index && (r.address&255))) continue;
            if (r.previous && live_.contains(r.previous)) {
                // A burst exposes its next stripe only after the preceding beat.
                r.arrival=edge;
                continue;
            }
            const auto ch=channel(r.address);
            if (refreshing[ch]) continue;
            const auto page=page_of(r.address);
            r.bank=page%pins::ddr_banks;
            const auto key=2*r.bank+ch;
            const auto bank=open_.find(key);
            if (bank!=open_.end()) {
                const auto& b=bank->second;
                if (edge<b.ready || (b.write!=(r.operation==Operation::Write)
                    && edge-b.last_command<config_.turn_cycles)) continue;
            }
            r.hit=bank==open_.end()?1:(bank->second.row==page/pins::ddr_banks?0:2);
            const auto age=cycle_-r.arrival;
            const std::size_t limit=config_.command_age_limit;
            const auto score=age+(age>=limit ? 2*limit : (r.hit==0 ? limit : 0));
            const auto port=r.transport_lane.value_or(0)/2;
            const auto rank=2*((port+config_.ports-cycle_%config_.ports)%config_.ports)
                +(r.operation==Operation::Write);
            auto& w=winners[key];
            if (!w.request || score>w.score || (score==w.score && rank<w.rank))
                w={&r,score,rank};
        }
        for (unsigned key=0; key<winners.size(); ++key) {
            if (!winners[key].request) continue;
            auto& r=*winners[key].request;
            const auto ch=key%2;
            const auto cost=config_.row_penalty[r.hit];
            if (config_.refresh_cycles && cost>=until_refresh[ch]) continue;
            const bool write=r.operation==Operation::Write;
            open_[key]={page_of(r.address)/pins::ddr_banks,edge+cost,write,edge};
            const auto port=r.transport_lane.value_or(0)/2;
            const auto side=port<16 ? port/8 : (port-16)/2;
            r.distance=ch!=side ? 2 : (port<16 && port%8>=4 ? 1 : 0);
            const auto delay=registered_delay(r);
            r.due=cycle_+cost+config_.route_penalty[r.distance]+(write || r.burst.index ? 0 : delay);
            r.scheduled=true;
            ++histogram_[{write,r.burst.access,r.hit,r.distance,r.due-cycle_+(write?delay:0)}];
        }
        // All beats are queued together in burst order, including those
        // crossing a stripe. Followers share the command, not its bandwidth.
        Request* head=nullptr;
        for (auto& a:active_) {
            auto& r=a.request;
            if (!r.axi) continue;
            if (!r.burst.index || !(r.address&255)) head=&r;
            if (!r.scheduled && head && head->scheduled && r.issue==head->issue &&
                r.transport_lane==head->transport_lane && r.burst.id==head->burst.id) {
                r.scheduled=true;
                r.bank=head->bank; r.hit=head->hit; r.distance=head->distance;
                r.due=head->due;
            }
            if (r.operation==Operation::Write && r.burst.last && r.scheduled)
                r.b_delay=registered_delay(r);
        }
    }
    void classify(Request& r) {
        auto ch=channel(r.address);
        const auto page=page_of(r.address);
        r.bank=page%pins::ddr_banks;
        auto key=2*r.bank+ch;
        auto row=page/pins::ddr_banks;
        auto port=r.transport_lane.value_or(0)/2;
        const bool write=r.operation==Operation::Write;
        auto bank=open_.find(key);
        r.hit=bank==open_.end()?1:(bank->second.row==row?0:2);
        auto side=port<16 ? port/8 : (port-16)/2;
        r.distance=ch!=side?2:(r.burst.station>=4?1:0);
        auto extra=config_.locality ? config_.row_penalty[r.hit]+config_.route_penalty[r.distance]:0;
        const bool continuation=r.burst.index && channel(r.address-32)==ch;
        if(continuation) extra=0;
        const auto registered=registered_delay(r);
        r.b_delay=write && r.axi && r.burst.last ? registered : 0;
        r.due=cycle_+extra+(write && r.axi ? 0 : registered);
        if(!continuation) {
            // Commands are admitted in deterministic port/ID order. A segment
            // pays one open-row cost, independently of the R/W service queue.
            auto command=cycle_;
            if(config_.locality && bank!=open_.end()) {
                const auto turn=write!=bank->second.write?config_.turn_cycles:0;
                command=std::max(command,bank->second.ready+turn);
            }
            open_[key]={row,command,write};
            ++histogram_[{write,r.burst.access,r.hit,r.distance,
                          r.due-cycle_+(write && r.axi?registered:0)}];
            r.due+=command-cycle_;
        }
    }
    void serve(ActiveRequest& a,std::array<std::size_t,2>& cap) {
        auto& r=a.request;
        auto addr=r.address+a.bytes_transferred;
        auto ch=channel(addr);
        --cap[ch];
        auto bytes=std::min(config_.beat_bytes,hw::kPhysicalVectorBytes-a.bytes_transferred);
        if constexpr (!AxiProfile::distributed) {
            if (!config_.ideal) {
                bytes=std::min<std::uint64_t>(bytes,legacy_bytes_);
                legacy_bytes_-=bytes;
                if (!legacy_bytes_) cap.fill(0);
            }
        }
        grants_.push_back({r.id,addr,r.issue,r.due,cycle_,r.transport_lane.value_or(0)/2,ch,
            r.bank,r.hit,r.distance,r.burst.id,r.burst.access,r.operation==Operation::Write,
            a.bytes_transferred+bytes>=hw::kPhysicalVectorBytes, r.burst.last});
        transfer_active_beat(a,bytes);
    }

    void write_payload(std::uint64_t address, const C2cVector& vector)
    {
        for (std::size_t tile = 0; tile < hw::kTileRows; ++tile) {
            for (std::size_t lane = 0; lane < hw::kLanesPerTile; ++lane) {
                const auto offset = tile * hw::kLanesPerTile + lane;
                const std::uint64_t byte_address = address + offset;
                pages_[byte_address / kStoragePageBytes]
                    [static_cast<std::size_t>(
                        byte_address % kStoragePageBytes)] =
                    vector.payload[tile][lane];
            }
        }
    }

    void require_request_credit() const
    {
        if (!can_accept_request()) {
            throw std::logic_error("DDR4 request queue is full");
        }
    }

    RequestId allocate_request_id()
    {
        if (next_request_id_ == 0) {
            throw std::overflow_error("DDR4 request ID space is exhausted");
        }
        return next_request_id_++;
    }
    static void validate_vector_range(std::uint64_t address)
    {
        if (address > std::numeric_limits<std::uint64_t>::max()
                - (hw::kPhysicalVectorBytes - 1)) {
            throw std::out_of_range("DDR4 vector crosses the address space");
        }
    }

    Ddr4Config config_{};
    static constexpr std::uint64_t kStoragePageBytes = 4096;
    using StoragePage = std::array<std::uint8_t, kStoragePageBytes>;
    std::unordered_map<std::uint64_t, StoragePage> pages_{};
    std::deque<Request> requests_{};
    void transfer_active_beat(
        ActiveRequest& active, std::size_t byte_count)
    {
        const auto offset = active.bytes_transferred;
        for (std::size_t byte = 0; byte < byte_count; ++byte) {
            const auto vector_offset = offset + byte;
            const auto tile = vector_offset / hw::kLanesPerTile;
            const auto lane = vector_offset % hw::kLanesPerTile;
            const auto address = active.request.address + vector_offset;
            if (active.request.operation == Operation::Read) {
                const auto page = pages_.find(
                    address / kStoragePageBytes);
                active.request.vector.payload[tile][lane] =
                    page == pages_.end() ? 0
                    : page->second[static_cast<std::size_t>(
                          address % kStoragePageBytes)];
            } else {
                pages_[address / kStoragePageBytes]
                    [static_cast<std::size_t>(
                        address % kStoragePageBytes)] =
                    active.request.vector.payload[tile][lane];
            }
        }
        active.bytes_transferred += byte_count;
        if (active.request.operation == Operation::Read)
            read_bytes_transferred_ += byte_count;
        else
            write_bytes_transferred_ += byte_count;
        last_beat_ = BeatTrace {
            active.request.id,
            active.request.operation == Operation::Write,
            active.request.address + offset,
            byte_count,
        };
    }

    std::vector<ActiveRequest> active_{};
    std::deque<ReadCompletion> read_completions_{};
    std::deque<WriteCompletion> write_completions_{};
    std::optional<BeatTrace> last_beat_{};
    RequestId next_request_id_{1};
    std::size_t cycle_{0};

    std::uint64_t read_bytes_transferred_{0};
    std::uint64_t write_bytes_transferred_{0};
};

} // namespace ftlpu
