#pragma once

#include "ftlpu/c2c/dma.hpp"
#include "ftlpu/system/icu.hpp"

#include <limits>
#include <functional>
#include <ostream>

namespace ftlpu {

struct ProgramLoadConfig {
    std::size_t bus_bytes_per_cycle{hw::config::kProgramLoadBusBytesPerCycle};
    std::size_t route_latency_cycles{hw::config::kProgramLoadRouteLatencyCycles};
    std::size_t imem_write_ii_cycles{hw::config::kProgramLoadImemWriteIiCycles};
    std::size_t imem_write_commit_latency_cycles{
        hw::config::kProgramLoadImemWriteCommitLatencyCycles};

    void validate() const
    {
        for (auto value : {bus_bytes_per_cycle, route_latency_cycles,
                 imem_write_ii_cycles, imem_write_commit_latency_cycles})
            if (value == 0 || value > 2147483647)
                throw std::invalid_argument(
                    "program_load parameters must be positive integers <= 2147483647");
    }
};

struct ProgramImageStatistics {
    ProgramImage image{};
    std::optional<std::size_t> first_ddr_request{}, first_data_return{};
    std::optional<std::size_t> source_done{}, image_committed{};
    std::optional<std::size_t> first_write_accepted{}, first_write_committed{}, last_write_accepted{};
    std::size_t effective_bytes{0}, dma_bytes{0}, written_words{0}, chain{}, returned{};
};

struct ProgramStorageStatistics {
    std::size_t effective_bytes{0},dma_bytes{0},written_words{0};
    std::optional<std::size_t> last_commit{};
};
struct ProgramLoadStatistics {
    std::optional<std::size_t> request_accepted{}, first_ddr_request{}, first_data_return{};
    std::optional<std::size_t> all_images_committed{}, frontend_ready{}, program_start{}, kernel_done_cycle{};
    std::size_t effective_bytes{0}, dma_bytes{0}, written_words{0};
    std::size_t dma_credit_wait_cycles{0}, bus_wait_cycles{0}, target_wait_cycles{0};
    std::size_t peak_reassembly_bytes{0}, peak_dma_vectors{0};
    std::vector<ProgramImageStatistics> images{};
    std::array<ProgramStorageStatistics,9> stores{};

    void print(std::ostream& os) const
    {
        const auto stamp = [&](const char* name, auto value) {
            os << name << '=';
            if (value) os << *value; else os << "pending";
            os << '\n';
        };
        stamp("request_accepted", request_accepted);
        stamp("first_ddr_request", first_ddr_request);
        stamp("first_data_return", first_data_return);
        stamp("all_images_committed", all_images_committed);
        stamp("frontend_ready", frontend_ready);
        stamp("program_start", program_start);
        stamp("kernel_done", kernel_done_cycle);
        if (request_accepted && all_images_committed)
            os << "load_cycles=" << *all_images_committed - *request_accepted << '\n';
        if (all_images_committed && frontend_ready)
            os << "prefetch_cycles=" << *frontend_ready - *all_images_committed << '\n';
        for (std::size_t i = 0; i < images.size(); ++i) {
            os << "image[" << i << "] ";
            stamp("source_done", images[i].source_done);
            os << "image[" << i << "] ";
            stamp("image_committed", images[i].image_committed);
        }
        for(std::size_t i=0;i<stores.size();++i) {
            os << "storage[" << i << "] effective_bytes=" << stores[i].effective_bytes
               << " dma_bytes=" << stores[i].dma_bytes << " written_words=" << stores[i].written_words << ' ';
            stamp("last_commit",stores[i].last_commit);
        }
        os << "effective_bytes=" << effective_bytes << " dma_bytes=" << dma_bytes
           << " written_words=" << written_words
           << " dma_credit_wait_cycles=" << dma_credit_wait_cycles
           << " bus_wait_cycles=" << bus_wait_cycles
           << " target_wait_cycles=" << target_wait_cycles << '\n';
    }
};

// Four read-only chains share the same DDR service as D. DDR is ticked by the enclosing
// system, exactly once per physical cycle. This engine shares that DDR with
// weight/data DMA and reuses C2cDmaEngine's actual FIFO and outstanding credits.
class ProgramLoader {
public:
    enum class State { Idle, LoadQueue, WaitCommit, AllCommitted, Prime, Ready, Started, Draining, Completed };
    static constexpr std::size_t kReassemblyBytes = 64;

    ProgramLoader(Ddr4Model& ddr, InstructionControlUnit& icu,
        std::size_t fifo_depth = hw::config::kDmaFifoDepthVectors,
        ProgramLoadConfig config = {})
        : dma_(ddr, fifo_depth==hw::config::kDmaFifoDepthVectors && AxiProfile::distributed
                       ? pins::i_rx_beats : fifo_depth, AxiProfile::chains,
               AxiProfile::instruction_base, true), ddr_(ddr), icu_(icu), config_(config)
    { config_.validate(); }

    void configure(ProgramLoadConfig config)
    {
        if (busy() || prefetching_) throw std::logic_error("program loader is busy");
        config.validate();
        config_ = config;
    }
    const ProgramLoadConfig& config() const noexcept { return config_; }
    C2cDmaEngine& dma_trace_source() noexcept {return dma_;}
    const C2cDmaEngine& dma_trace_source() const noexcept {return dma_;}
    void set_program_reset(std::function<void()> reset) {program_reset_=std::move(reset);}
    State state() const noexcept { return state_; }
    bool busy() const noexcept
    { return state_ == State::LoadQueue || state_ == State::WaitCommit
        || state_ == State::AllCommitted || state_ == State::Prime || state_ == State::Ready; }
    bool all_images_committed() const noexcept
    { return stats_.all_images_committed.has_value(); }
    bool ready_to_start() const noexcept { return state_ == State::Ready; }
    bool started() const noexcept { return stats_.program_start.has_value(); }
    bool kernel_done() const noexcept {return stats_.kernel_done_cycle.has_value();}
    void set_drain_checker(std::function<bool()> checker) {drain_checker_=std::move(checker);}
    bool can_load_program() const {
        return !prefetching_ && !busy() && (!started() || kernel_done()) && dma_.drained()
            && icu_.program_queues_done() && ddr_.drained() && (!drain_checker_ || drain_checker_());
    }
    void observe_completion(std::size_t edge) {
        if(!started() || kernel_done()) return;
        if(icu_.program_queues_done()) state_=State::Draining;
        if(state_==State::Draining && (prefetching_ || (dma_.drained() && ddr_.drained()))
            && (!drain_checker_ || drain_checker_())) {
            stats_.kernel_done_cycle=edge;state_=State::Completed;
        }
    }
    std::uint64_t last_generation() const noexcept {return std::max(last_generation_,icu_.program_generation());}
    void begin_direct_program(std::size_t cycle,std::uint64_t generation=0) {
        if(prefetching_) throw std::logic_error("prefetched image owns the loader");
        last_generation_=std::max(last_generation_,generation);
        stats_={};stats_.program_start=cycle;state_=State::Started;
        images_.clear(); chain_={};
        icu_.set_program_loading(false);icu_.set_program_issue_enabled(true);
    }
    const ProgramLoadStatistics& statistics() const noexcept { return stats_; }
    const ProgramLoadStatistics& prefetched_statistics() const {
        if(!prefetching_) throw std::logic_error("no prefetched image");
        return staged_;
    }
    // Stage in ordinary RX credits. No writes to the active iMEM slot.
    void prefetch(std::vector<ProgramImage> images,std::size_t cycle) {
        if(!started() || kernel_done() || prefetching_ || !dma_.drained() || images.empty())
            throw std::logic_error("cannot prefetch without a live kernel");
        auto generation=validate_manifest(images);
        std::array<unsigned,4> count{};
        for(const auto& i:images)
            if(++count.at(owner(i))>2 || i.wait_for_previous ||
               (i.storage!=ProgramStorage::Imem && i.storage!=ProgramStorage::NativeMxm &&
                i.storage!=ProgramStorage::NativeVxm))
                throw std::invalid_argument("target cannot be staged independently");
        pending_generation_=generation;
        prepare(std::move(images),cycle,staged_);
        prefetching_=true;
    }
    void activate_prefetched() {
        if(!prefetching_ || !kernel_done() || (drain_checker_ && !drain_checker_()))
            throw std::logic_error("active iMEM slot is not free");
        install(pending_generation_);
        stats_=std::move(staged_);
        prefetching_=false;state_=State::LoadQueue;
    }
    const C2cDmaEngine& dma() const noexcept { return dma_; }

    void reset()
    {
        dma_.reset();
        state_ = State::Idle;
        stats_ = {};
        last_generation_=0; prefetching_=false; staged_={};
        images_.clear(); chain_={};
        start_requested_ = dependencies_ready_ = false;
    }

    // Validation precedes any mutation, including clearing the old program.
    void submit(std::vector<ProgramImage> images, std::size_t physical_cycle)
    {
        if (!can_load_program()) throw std::logic_error("previous program has not completed and drained");
        auto generation=validate_manifest(images);
        install(generation);
        prepare(std::move(images),physical_cycle,stats_);
        state_=images_.empty()?State::AllCommitted:State::LoadQueue;
    }

private:
    std::uint64_t validate_manifest(const std::vector<ProgramImage>& images) {
        const auto group=[](ProgramStorage store) {
            return store==ProgramStorage::Imem?0:(store==ProgramStorage::TransportImem || store==ProgramStorage::RoutingDescriptors)?1:
                (store==ProgramStorage::Qctl || store==ProgramStorage::Barr)?2:3;
        };
        bool qctl=false,barr=false;
        for (std::size_t i = 0; i < images.size(); ++i) {
            qctl|=images[i].storage==ProgramStorage::Qctl || images[i].storage==ProgramStorage::QueueEvents;
            barr|=images[i].storage==ProgramStorage::Barr || images[i].storage==ProgramStorage::BarrierEvents;
            if((i && group(images[i].storage)<group(images[i-1].storage)) || (qctl && barr))
                throw std::invalid_argument("invalid program storage order or mixed control protocols");
            validate_image(images[i]);
            if(owner(images[i])>=4) throw std::invalid_argument("invalid I chain");
            if(images[i].transport_abi!=AxiProfile::abi())
                throw std::invalid_argument("program transport ABI mismatch");
            for (std::size_t j = 0; j < i; ++j)
                if (images[i].key() == images[j].key())
                    throw std::invalid_argument("duplicate program queue destination");
        }
        bool queueEvents=false,barrierEvents=false,barrierRam=false;
        std::optional<std::uint64_t> generation;
        for(const auto& image:images) {
            if(!image.generation) continue;
            if(generation && *generation!=image.generation) throw std::invalid_argument("mixed task generations");
            generation=image.generation;
            queueEvents|=image.storage==ProgramStorage::QueueEvents;
            barrierEvents|=image.storage==ProgramStorage::BarrierEvents;
            barrierRam|=image.storage==ProgramStorage::Barr;
            if(image.storage==ProgramStorage::Qctl && !std::any_of(images.begin(),images.end(),[&](const auto& imem) {
                return imem.storage==ProgramStorage::Imem && imem.mode==IcuQueueMode::Macro
                    && imem.kind==image.kind && imem.queue_index==image.queue_index;
            })) throw std::invalid_argument("QCTL partition has no matching Macro i-MEM");
        }
        // Native-only callers may omit the task generation; allocate a fresh
        // watermark so retired control notifications also stay harmless here.
        if(!generation) {
            if(last_generation()==UINT64_MAX) throw std::overflow_error("program generation exhausted");
            generation=last_generation()+1;
        }
        if(generation && *generation<=last_generation())
            throw std::invalid_argument("program generation must increase across task switches");
        if((qctl && !queueEvents) || (barr && (!barrierEvents || !barrierRam)))
            throw std::invalid_argument("missing committed event or barrier configuration");
        std::size_t total_bytes = 0;
        for (const auto& image : images) {
            if (total_bytes > std::numeric_limits<std::size_t>::max() - image.byte_count)
                throw std::overflow_error("aggregate program image size overflow");
            total_bytes += image.byte_count;
        }
        return *generation;
    }
    void install(std::uint64_t generation) {
        while (dma_.take_completion_notification()) {}
        while (dma_.take_completion_sync_tag()) {}
        dma_.clear_completion_history();
        if(program_reset_) program_reset_(); else icu_.reset_program();
        last_generation_=generation;
        icu_.set_program_generation(generation);
    }
    void prepare(std::vector<ProgramImage> images,std::size_t physical_cycle,ProgramLoadStatistics& stats_) {
        images_ = std::move(images);
        stats_ = {};
        stats_.request_accepted = physical_cycle;
        for (auto image : images_) {
            stats_.images.push_back(ProgramImageStatistics{image});
            stats_.images.back().effective_bytes = image.byte_count;
            stats_.effective_bytes += image.byte_count;
            stats_.stores[static_cast<std::size_t>(image.storage)].effective_bytes+=image.byte_count;
        }
        chain_={}; retired_=next_=0;
        start_requested_ = false;
        dependencies_ready_ = false;
        if (images_.empty()) {
            stats_.all_images_committed = physical_cycle;
        }
    }

public:
    // An early request remains pending. The external dependency gate must also
    // be true on the physical cycle in which execution actually starts.
    void start() noexcept { start_requested_ = true; }
    void set_dependencies_ready(bool ready) noexcept { dependencies_ready_ = ready; }

    // During LoadQueue the next transition can come from a descriptor,
    // the four elastic chains, a pending word commit, or DDR. The caller
    // separately bounds the interval by the shared DDR horizon.
    std::size_t quiet_edges(std::size_t cycle, std::size_t limit) const {
        if (state_ != State::LoadQueue || prefetching_ || !dma_.awaiting_response()) return 0;
        if (next_ < images_.size()) {
            const auto& image = images_[next_];
            if (chain_[owner(image)].images.size() < 2 &&
                (!barrier(image) || retired_ == next_)) return 0;
        }
        for (const auto& pipe : chain_) {
            if (pipe.images.empty()) continue;
            const auto i = pipe.images.front();
            if (stats_.images[i].written_words == images_[i].word_count() ||
                pipe.bytes.size() >= images_[i].word_bytes()) return 0;
            // With no new DMA input, the leading packet bounds the shift.
            // Stop before the edge that moves it into reassembly.
            for (std::size_t s = pipe.route.size(); s-- > 0;) {
                if (!pipe.route[s]) continue;
                limit = std::min(limit, pipe.route.size() - s - 1);
                break;
            }
            if (!pipe.commits.empty()) {
                if (pipe.commits.front().due <= cycle) return 0;
                limit = std::min(limit, pipe.commits.front().due - cycle);
            }
        }
        return limit;
    }
    void advance_wait(std::size_t n) {
        for (auto& pipe : chain_) {
            if (pipe.images.empty() || n >= pipe.route.size()) continue;
            for (auto s = pipe.route.size() - n; s-- > 0;) {
                if (!pipe.route[s]) continue;
                pipe.route[s+n] = std::move(pipe.route[s]);
                pipe.route[s].reset();
            }
        }
        dma_.advance_wait(n);
    }
    bool execution_active() const noexcept { return state_ == State::Started && !prefetching_ && dma_.drained(); }

    void tick(std::size_t cycle)
    {
        if(prefetching_) {
            advance_source(cycle,0,staged_);
            return;
        }
        if (!busy()) return;
        icu_.set_program_issue_enabled(false);
        if (state_ == State::Ready) {
            if (start_requested_ && dependencies_ready_) {
                stats_.program_start = cycle;
                state_ = State::Started;
                icu_.set_program_loading(false);
                icu_.set_program_issue_enabled(true);
            }
            return;
        }
        if (state_ == State::AllCommitted) { state_ = State::Prime; }
        if (state_ == State::Prime) {
            icu_.tick_program_frontends();
            if (icu_.program_frontends_ready()) {
                stats_.frontend_ready = cycle;
                state_ = State::Ready;
            }
            return;
        }

        const auto committed_before=retired_;
        for(std::size_t c=0;c<chain_.size();++c) {
            auto& pipe=chain_[c];
            if(pipe.images.empty()) continue;
            auto index=pipe.images.front();
            transfer(c,index,pipe,cycle);
            if(stats_.images[index].image_committed) {
                pipe.images.pop_front();
                pipe.accepted=pipe.routed=pipe.offset=0;
            }
        }
        advance_source(cycle,committed_before,stats_);
        if(retired_==images_.size()) {
            stats_.all_images_committed=cycle; state_=State::AllCommitted;
        }
    }
private:
    // Legacy images describe an exact byte range, not an aligned AXI range.
    // Fetch the covering beats and discard the prefix in the reassembler.
    static std::size_t prefix(const ProgramImage& image) {
        return AxiProfile::distributed ? image.source_address % AxiProfile::beat : 0;
    }
    static std::size_t beats(const ProgramImage& image) {
        if(!image.byte_count) return 0;
        constexpr auto n=hw::kPhysicalVectorBytes;
        return image.byte_count/n + (prefix(image)+image.byte_count%n+n-1)/n;
    }
    static C2cDmaInstruction source_request(const ProgramImage& image,
                                             std::size_t ordinal,std::size_t chain) {
        return C2cDmaInstruction::Load(image.source_address-prefix(image),beats(image),
                                       hw::kPhysicalVectorBytes,ordinal,chain);
    }
    static bool barrier(const ProgramImage& image) {
        return image.wait_for_previous || (image.storage != ProgramStorage::Imem &&
            image.storage != ProgramStorage::NativeVxm && image.storage != ProgramStorage::NativeMxm);
    }
    void advance_source(std::size_t cycle,std::size_t committed_before,ProgramLoadStatistics& stats_) {
        if(next_<images_.size()) {
            const auto& image=images_[next_];
            const auto c=owner(image);
            auto& pipe=chain_[c];
            // Control directories and configuration depend on earlier stores.
            if(pipe.images.size()<2 && (!barrier(image) || committed_before==next_) && dma_.can_issue()) {
                if(pipe.route.empty()) pipe.route.resize(config_.route_latency_cycles);
                pipe.images.push_back(next_);
                stats_.images[next_].chain=c;
                if(image.byte_count) {
                    auto d=source_request(image,next_,c);
                    d.station=image.kind==IcuMacroQueueKind::Mem?
                        (image.queue_index%InstructionControlUnit::kMemQueuesPerHemisphere)*7/
                          InstructionControlUnit::kMemQueuesPerHemisphere:6;
                    dma_.issue(d);
                } else stats_.images[next_].source_done=cycle;
                ++next_;
            }
        }
        dma_.tick();
        for(const auto& e:dma_.events()) {
            auto& record=stats_.images.at(e.sequence);
            if(!e.returned) {
                if(!stats_.first_ddr_request) stats_.first_ddr_request=cycle;
                if(!record.first_ddr_request) record.first_ddr_request=cycle;
                auto bytes=e.count*hw::kPhysicalVectorBytes;
                record.dma_bytes+=bytes; stats_.dma_bytes+=bytes;
                stats_.stores[static_cast<std::size_t>(record.image.storage)].dma_bytes+=bytes;
            } else {
                if(!stats_.first_data_return) stats_.first_data_return=cycle;
                if(!record.first_data_return) record.first_data_return=cycle;
                if(++record.returned==beats(record.image)) record.source_done=cycle;
            }
        }
        if(dma_.load_credit_wait()) ++stats_.dma_credit_wait_cycles;
        while(dma_.take_completion_notification()) {}
        while(dma_.take_completion_sync_tag()) {}
        dma_.clear_completion_history();
        for(std::size_t c=0;c<chain_.size();++c) {
            stats_.peak_reassembly_bytes=std::max(stats_.peak_reassembly_bytes,chain_[c].bytes.size());
            stats_.peak_dma_vectors=std::max(stats_.peak_dma_vectors,
                dma_.outstanding_reads(c)+dma_.receive_queue_size(c));
        }
    }
public:
    static std::size_t owner(const ProgramImage& image) {
        auto q=image.queue_index;
        switch(image.kind) {
        case IcuMacroQueueKind::Mem:return 2*(q/InstructionControlUnit::kMemQueuesPerHemisphere)+(q&1);
        case IcuMacroQueueKind::Mxm:return 2*(q/InstructionControlUnit::kMxmQueuesPerHemisphere)
                                             +(q%InstructionControlUnit::kMxmQueuesPerHemisphere)%2;
        case IcuMacroQueueKind::SxmTranspose:return 2*q;
        case IcuMacroQueueKind::SxmPermute:return 2*q+1;
        case IcuMacroQueueKind::Vxm:return q&1;
        case IcuMacroQueueKind::C2cTx:
        case IcuMacroQueueKind::C2cRx:
        case IcuMacroQueueKind::C2cDma:return q*2;
        default:return 0;
        }
    }
private:
    struct Packet { std::array<std::uint8_t, hw::kPhysicalVectorBytes> bytes{}; std::size_t size{0}; };
    struct PendingWrite { std::array<std::uint8_t, kReassemblyBytes> bytes{}; std::size_t address{0}, due{0}; };

    void validate_image(const ProgramImage& image) {
        icu_.validate_program_image(image);
        if(AxiProfile::distributed && image.storage==ProgramStorage::Imem) {
            if((image.kind==IcuMacroQueueKind::Mem && image.word_count()>pins::mem_records) ||
               ((image.kind==IcuMacroQueueKind::SxmTranspose || image.kind==IcuMacroQueueKind::SxmPermute)
                  && image.word_count()>pins::sxm_records))
                throw std::invalid_argument("physical MEM/SXM iMEM capacity exceeded");
        }
        if(image.byte_count) (void)source_request(image,0,owner(image));
    }

    struct Chain {
        std::deque<std::size_t> images;
        std::vector<std::optional<Packet>> route;
        std::deque<std::uint8_t> bytes;
        std::deque<PendingWrite> commits;
        std::size_t accepted{},routed{},offset{},next_write{};
    };
    void transfer(std::size_t chain,std::size_t current_,Chain& state,std::size_t cycle) {
        auto& route_=state.route;
        auto& reassembly_=state.bytes;
        auto& commits_=state.commits;
        auto& accepted_words_=state.accepted;
        auto& next_write_cycle_=state.next_write;
        auto& vector_offset_=state.offset;
        auto& routed_bytes_=state.routed;
        auto& record = stats_.images[current_];
        const auto& image = images_[current_];
        // Commit is independent of accepting the next word: latency is a
        // pipeline, never a per-word round trip.
        while (!commits_.empty() && commits_.front().due <= cycle) {
            if (!record.first_write_committed) record.first_write_committed = cycle;
            commit_word(image, commits_.front());
            commits_.pop_front();
            ++record.written_words;
            ++stats_.written_words;
            ++stats_.stores[static_cast<std::size_t>(image.storage)].written_words;
            stats_.stores[static_cast<std::size_t>(image.storage)].last_commit=cycle;
        }
        if (record.written_words == image.word_count()) {
            configure_target(image);
            record.image_committed = cycle;
            if(!record.source_done) record.source_done=cycle;
            ++retired_;
            return;
        }

        if (reassembly_.size() >= image.word_bytes()) {
            if (cycle >= next_write_cycle_
                && commits_.size() <= config_.imem_write_commit_latency_cycles) {
                PendingWrite write{};
                write.address = accepted_words_++;
                write.due = cycle + config_.imem_write_commit_latency_cycles;
                for (std::size_t b = 0; b < image.word_bytes(); ++b) {
                    write.bytes[b] = reassembly_.front();
                    reassembly_.pop_front();
                }
                commits_.push_back(write);
                if (!record.first_write_accepted) record.first_write_accepted = cycle;
                record.last_write_accepted = cycle;
                next_write_cycle_ = cycle + config_.imem_write_ii_cycles;
            } else ++stats_.target_wait_cycles;
        }

        // Elastic route stages. A blocked endpoint holds every upstream stage.
        if (route_.back() && reassembly_.size() + route_.back()->size <= kReassemblyBytes) {
            const auto& packet = *route_.back();
            for (std::size_t b = 0; b < packet.size; ++b)
                reassembly_.push_back(packet.bytes[b]);
            route_.back().reset();
        }
        for (std::size_t s = route_.size() - 1; s > 0; --s)
            if (!route_[s] && route_[s - 1]) {
                route_[s] = std::move(route_[s - 1]);
                route_[s - 1].reset();
            }
        if (dma_.receive_ready(chain) && routed_bytes_ < image.byte_count) {
            if (!route_.front()) {
                if(!routed_bytes_) vector_offset_=prefix(image);
                Packet packet{};
                packet.size = std::min({config_.bus_bytes_per_cycle,
                    hw::kPhysicalVectorBytes - vector_offset_,
                    image.byte_count - routed_bytes_});
                const auto& vector = dma_.front_received(chain);
                for (std::size_t b = 0; b < packet.size; ++b) {
                    const auto offset = vector_offset_ + b;
                    packet.bytes[b] = vector.payload[offset / hw::kLanesPerTile]
                        [offset % hw::kLanesPerTile];
                }
                vector_offset_ += packet.size;
                routed_bytes_ += packet.size;
                if (vector_offset_ == hw::kPhysicalVectorBytes || routed_bytes_ == image.byte_count) {
                    dma_.pop_received(chain);
                    vector_offset_ = 0;
                }
                route_.front() = packet;
                if (routed_bytes_ < image.byte_count && vector_offset_ != 0)
                    ++stats_.bus_wait_cycles;
            }
        }


    }

    void commit_word(const ProgramImage& image,const PendingWrite& write) {
        icu_.write_program_word(image,write.address,write.bytes.data());
    }
    void configure_target(const ProgramImage& image) {icu_.seal_program_image(image);}

    C2cDmaEngine dma_;
    Ddr4Model& ddr_;
    std::function<bool()> drain_checker_{};
    std::function<void()> program_reset_{};
    InstructionControlUnit& icu_;
    ProgramLoadConfig config_;
    State state_{State::Idle};
    ProgramLoadStatistics stats_{},staged_{};
    std::uint64_t pending_generation_{};
    bool prefetching_{};
    std::vector<ProgramImage> images_{};
    std::array<Chain,4> chain_{};
    std::size_t next_{},retired_{};
    std::uint64_t last_generation_{0};
    bool start_requested_{false}, dependencies_ready_{false};
};

} // namespace ftlpu
