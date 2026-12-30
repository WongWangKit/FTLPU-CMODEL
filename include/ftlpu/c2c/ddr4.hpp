#pragma once

#include "ftlpu/c2c/types.hpp"
#include "ftlpu/c2c/ddr_bank_timing.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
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
    // Keep the historical standalone defaults on the flat path. ModelSession
    // applies the runtime target parameters to either implementation.
    std::size_t read_latency_cycles{hw::config::kDdrBankTiming ? hw::config::kDdrReadLatency : 35};
    std::size_t write_latency_cycles{hw::config::kDdrBankTiming ? hw::config::kDdrWriteLatency : 25};
    std::size_t request_queue_depth{hw::config::kDdrBankTiming ? hw::config::kDdrQueueDepth : 256};
    // Maximum requests serviced in one cycle. Aggregate byte bandwidth is
    // independently limited by peak_bandwidth_bytes_per_second.
    std::size_t transfer_channels{
        hw::kHemispheres * hw::kC2cStreamsPerDirection};
    std::uint64_t lpu_clock_hz{hw::config::kDdrBankTiming ? hw::config::kDdrClockHz : 500'000'000};
    std::uint64_t peak_bandwidth_bytes_per_second{hw::config::kDdrBankTiming ? hw::config::kDdrBytesPerSecond : 51'200'000'000};
    std::size_t read_latency_jitter_cycles{hw::config::kDdrBankTiming ? hw::config::kDdrReadJitter : 15};
    std::size_t write_latency_jitter_cycles{hw::config::kDdrBankTiming ? hw::config::kDdrWriteJitter : 10};
    std::uint64_t latency_random_seed{hw::config::kDdrBankTiming ? hw::config::kDdrSeed : 0x46544c5055444452ULL};
    // Appended to preserve positional initializers used by existing clients.
    bool bank_timing{hw::config::kDdrBankTiming};
    std::array<unsigned, 3> row_penalty{0, 4, 10};
    std::array<unsigned, 3> route_penalty{0, 1, 3};
    unsigned turn_cycles{2}, command_age_limit{64};
    unsigned refresh_interval{3900}, refresh_cycles{175};

    void validate() const
    {
        if (!command_age_limit || refresh_interval < 2 ||
            refresh_cycles >= refresh_interval || (refresh_cycles &&
            *std::max_element(row_penalty.begin(), row_penalty.end()) >=
                refresh_interval - refresh_cycles) ||
            read_latency_jitter_cycles == SIZE_MAX || write_latency_jitter_cycles == SIZE_MAX)
            throw std::invalid_argument("invalid DDR bank arbitration or refresh timing");
        if (beat_bytes == 0 || beat_bytes > hw::kPhysicalVectorBytes) {
            throw std::invalid_argument(
                "DDR4 beat_bytes must fit within one C2C vector");
        }
        if (request_queue_depth == 0) {
            throw std::invalid_argument(
                "DDR4 request queue depth must be non-zero");
        }
        if (transfer_channels == 0
            || transfer_channels
                > hw::kHemispheres * hw::kC2cStreamsPerDirection) {
            throw std::invalid_argument(
                "DDR4 transfer channel count exceeds the aggregate C2C fabric");
        }
        if (lpu_clock_hz == 0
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

    // One entry per real data fragment on the most recent edge.
    struct Grant {
        RequestId request;
        std::uint64_t address;
        std::size_t issue, command, ready, service, port, channel, bank, bytes;
        unsigned hit, distance;
        bool write, tail;
    };
    struct Ready { bool ar{true}, r{true}, aw{true}, w{true}, b{true}; };
    Ready& ready(std::size_t port) { return ready_.at(port); }
    const auto& grants() const noexcept { return grants_; }
    const auto& refresh_counts() const noexcept { return banks_.refresh_counts; }
    static constexpr auto channel(std::uint64_t addr) {
        return DdrBankTiming::decode(addr).channel;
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
        clear_timing();
    }

private:
    void clear_timing()
    {
        banks_ = {};
        ready_.fill({});
        accepted_.fill(false);
        responses_.clear();
        next_ack_ = never;
        grants_.clear();
        last_beat_.reset();
        bandwidth_remainder_ = 0;
        round_robin_cursor_ = 0;
        read_bytes_transferred_ = 0;
        write_bytes_transferred_ = 0;
    }

public:
    void reset_execution_state()
    {
        requests_.clear();
        active_.clear();
        bank_order_.clear();
        bank_slots_.clear();
        for (auto& bucket : wake_) bucket.clear();
        sleeping_ = 0;
        payloads_.clear();
        available_.clear();
        read_completions_.clear();
        write_completions_.clear();
        cycle_ = 0;
        next_request_id_ = 1;
        clear_timing();
    }

    const Ddr4Config& config() const noexcept { return config_; }
    // Nominal flat estimate only. Bank arbitration, refresh and downstream
    // stalls require observing actual completion through tick().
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
        return requests_.empty() && active_.empty() && bank_order_.empty() && !sleeping_ &&
            responses_.empty();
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
        return requests_.size() + active_.size() + bank_order_.size() + sleeping_ + responses_.size()
            < config_.request_queue_depth;
    }
    bool can_accept_request(std::size_t lane) const {
        validate_transport_lane(lane);
        return can_accept_request() && (!config_.bank_timing ||
            (!accepted_[lane] && (lane % 2 ? ready_[lane / 2].aw : ready_[lane / 2].ar)));
    }

    RequestId request_read(std::uint64_t address,
        std::optional<std::size_t> transport_lane = std::nullopt)
    {
        validate_vector_range(address);
        accept_address(transport_lane, false);
        const auto id = allocate_request_id();
        requests_.push_back(Request {
            id, Operation::Read, address, acquire_payload(),
            config_.read_latency_cycles
                + latency_jitter(id, address, Operation::Read),transport_lane});
        return id;
    }

    RequestId request_write(std::uint64_t address, C2cVector vector,
        std::optional<std::size_t> transport_lane = std::nullopt)
    {
        validate_vector_range(address);
        accept_address(transport_lane, true);
        const auto id = allocate_request_id();
        requests_.push_back(Request {
            id,
            Operation::Write,
            address,
            acquire_payload(&vector),
            config_.write_latency_cycles
                + latency_jitter(id, address, Operation::Write),
            transport_lane,
        });
        return id;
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
        const auto it = std::find_if(
            read_completions_.begin(), read_completions_.end(),
            [id](const ReadCompletion& completion) {
                return completion.id == id;
            });
        if (it == read_completions_.end()) {
            throw std::logic_error(
                "DDR4 read completion is not ready or is out of order");
        }
        auto completion = std::move(*it);
        if (it != read_completions_.end() - 1) *it = std::move(read_completions_.back());
        read_completions_.pop_back();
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
        const auto it = std::find_if(
            write_completions_.begin(), write_completions_.end(),
            [id](const WriteCompletion& completion) {
                return completion.id == id;
            });
        if (it == write_completions_.end()) {
            throw std::logic_error(
                "DDR4 write completion is not ready or is out of order");
        }
        const auto completion = *it;
        if (it != write_completions_.end() - 1) *it = std::move(write_completions_.back());
        write_completions_.pop_back();
        return completion;
    }

    void initialize_vector(std::uint64_t address, const C2cVector& vector)
    {
        validate_vector_range(address);
        write_payload(address, std::as_bytes(std::span(vector.payload)));
    }

    C2cVector read_vector(std::uint64_t address) const
    {
        validate_vector_range(address);
        C2cVector vector{};
        read_payload(address, std::as_writable_bytes(std::span(vector.payload)));
        return vector;
    }

    void tick()
    {
        last_beat_.reset();
        grants_.clear();
        if (config_.bank_timing) {
            if (bank_slots_.size() < payloads_.size())
                bank_slots_.resize(payloads_.size());
            for (auto& request : requests_) {
                const auto slot = request.payload;
                bank_slots_[slot] = ActiveRequest{std::move(request), 0, cycle_, cycle_};
                bank_order_.push_back(slot);
            }
            requests_.clear();
            tick_banked();
            accepted_.fill(false);
            ++cycle_;
            return;
        }

        for (auto& request : requests_)
            active_.push_back(ActiveRequest{std::move(request), 0, cycle_, cycle_});
        requests_.clear();
        bandwidth_remainder_ += config_.peak_bandwidth_bytes_per_second;
        std::uint64_t byteBudget =
            bandwidth_remainder_ / config_.lpu_clock_hz;
        bandwidth_remainder_ %= config_.lpu_clock_hz;

        std::size_t channelsUsed = 0;
        std::array<bool,kTransportLaneCount> laneUsed{};
        const std::size_t activeCount = active_.size();
        const std::size_t start = activeCount == 0
            ? 0 : round_robin_cursor_ % activeCount;
        for (std::size_t visited = 0;
             visited < activeCount && byteBudget != 0
                && channelsUsed < config_.transfer_channels;
             ++visited) {
            auto& active = active_[(start + visited) % activeCount];
            if (active.request.remaining_latency != 0) continue;
            if (active.request.transport_lane && laneUsed[*active.request.transport_lane])
                continue;
            const auto remaining =
                hw::kPhysicalVectorBytes - active.bytes_transferred;
            const auto byteCount = static_cast<std::size_t>(
                std::min<std::uint64_t>(
                    {config_.beat_bytes, remaining, byteBudget}));
            transfer_active_beat(active, byteCount);
            if (active.request.transport_lane) laneUsed[*active.request.transport_lane] = true;
            byteBudget -= byteCount;
            ++channelsUsed;
        }
        if (activeCount != 0)
            round_robin_cursor_ = (start + 1) % activeCount;
        for (auto& active : active_) {
            if (active.request.remaining_latency != 0)
                --active.request.remaining_latency;
        }
        for (std::size_t index = active_.size(); index-- > 0;) {
            if (active_[index].bytes_transferred
                == hw::kPhysicalVectorBytes)
                complete_active_request(index);
        }
        ++cycle_;
    }

private:
    enum class Operation { Read, Write };
    static constexpr std::size_t kTransportLaneCount =
        2 * hw::kHemispheres * hw::kC2cStreamsPerDirection;
    static void validate_transport_lane(std::optional<std::size_t> lane)
    {
        if (lane && *lane >= kTransportLaneCount)
            throw std::out_of_range("DDR request transport lane is outside the C2C fabric");
    }

    struct Request {
        RequestId id{0};
        Operation operation{Operation::Read};
        std::uint64_t address{0};
        std::size_t payload{};
        std::size_t remaining_latency{0};
        // DMA requests identify a physical direction/lane; aggregate DDR
        // concurrency must not service that lane more than once per cycle.
        std::optional<std::size_t> transport_lane{};
    };

    struct ActiveRequest {
        Request request{};
        std::size_t bytes_transferred{0};
        std::size_t issue{}, arrival{}, command{}, due{};
        unsigned hit{}, distance{};
        bool scheduled{};
        std::uint64_t address() const { return request.address + bytes_transferred; }
        bool write() const { return request.operation == Operation::Write; }
        std::size_t port() const {
            return request.transport_lane ? *request.transport_lane / 2 : DdrBankTiming::no_port;
        }
    };
    // Slot and payload have the same lifetime. Keep admission order
    // separately so removing a retired request only moves small handles.
    // Unscheduled commands and all writes are examined every edge. A
    // scheduled read cannot arbitrate, transfer, or retire before "due".
    std::vector<std::size_t> bank_order_;
    std::vector<ActiveRequest> bank_slots_;
    // An implementation detail, independent of the simulated queue depth
    // and latency. A delay covering several revolutions is checked against
    // its absolute due edge. It never releases its physical queue credit.
    static constexpr std::size_t wheel_size = 256;
    std::array<std::vector<std::size_t>, wheel_size> wake_;
    std::size_t sleeping_{};

    void wake_reads() {
        auto& bucket = wake_[cycle_ % wheel_size];
        // Preserve the original request order for every arbitration tie,
        // per-lane selection and completion, even across different stripes.
        std::erase_if(bucket, [&](std::size_t slot) {
            const auto& a = bank_slots_[slot];
            if (a.due > cycle_) return false;
            const auto where = std::lower_bound(bank_order_.begin(), bank_order_.end(),
                a.request.id, [&](std::size_t active, RequestId id) {
                    return bank_slots_[active].request.id < id;
                });
            bank_order_.insert(where, slot);
            --sleeping_;
            return true;
        });
    }

    struct Response {
        std::size_t due, port;
        WriteCompletion reply;
    };
    DdrBankTiming banks_{};
    std::array<Ready, DdrBankTiming::ports> ready_{};
    // Program loading and data DMA can address the same physical port.
    std::array<bool, kTransportLaneCount> accepted_{};
    std::deque<Response> responses_;
    static constexpr auto never = std::numeric_limits<std::size_t>::max();
    std::size_t next_ack_{never};
    std::vector<Grant> grants_;

    // Nominal R and B latency includes the next DMA sampling edge.
    static std::size_t registered_delay(const Request& r) {
        return r.remaining_latency ? r.remaining_latency - 1 : 0;
    }

    // A lane can transfer at most one stripe. Only the oldest eligible
    // request per (lane, channel) can win. Collect these during command
    // arbitration, then include newly scheduled zero-latency winners by
    // request ID. Bank winners are iterated in bank order, not ID order.
    struct Candidates {
        std::array<std::array<ActiveRequest*, DdrBankTiming::channels>,
            kTransportLaneCount> lanes{};
        bool unbound{};

        void include(ActiveRequest& a, std::size_t ch) {
            if (!a.request.transport_lane) {
                unbound = true;
                return;
            }
            auto& slot = lanes[*a.request.transport_lane][ch];
            if (!slot || a.request.id < slot->request.id) slot = &a;
        }
    };

    bool schedule_commands(Candidates& data) {
        using Timing = DdrBankTiming;
        const auto edge = cycle_ + 1;
        banks_.begin(edge, config_);
        std::array<bool, Timing::ports> writing{};
        if (sleeping_) wake_reads();
        bool delay = false;
        for (std::size_t i = 0; i < bank_order_.size(); ++i) {
            auto& a = bank_slots_[bank_order_[i]];
            if (a.scheduled && a.due <= cycle_)
                data.include(a, channel(a.address()));
            // W data stays ordered even when an older vector spans stripes.
            if (a.write() && a.port() != Timing::no_port) {
                if (writing[a.port()]) {
                    a.arrival = edge;
                    continue;
                }
                writing[a.port()] = true;
            }
            if (!a.scheduled)
                banks_.consider(config_, i, Timing::decode(a.address()), a.write(),
                    a.port(), a.arrival, cycle_);
        }
        for (const auto& w : banks_.winners) {
            if (!w.valid) continue;
            auto& a = bank_slots_[bank_order_[w.index]];
            const auto addr = Timing::decode(a.address());
            const auto cost = config_.row_penalty[w.hit];
            if (config_.refresh_cycles && cost >= banks_.until_refresh[addr.channel])
                continue;
            banks_.state[addr.key()] = {true, a.write(), addr.row, edge + cost, edge};
            a.command = cycle_;
            a.hit = w.hit;
            a.distance = Timing::distance(a.port(), addr.channel);
            a.due = cycle_ + cost + config_.route_penalty[a.distance];
            if (!a.write() && !a.bytes_transferred) a.due += registered_delay(a.request);
            a.scheduled = true;
            if (a.due <= cycle_) data.include(a, addr.channel);
            else if (!a.write()) delay = true;
        }
        return delay;
    }

    void serve_stripe(ActiveRequest& a) {
        const auto address = a.address();
        const auto addr = DdrBankTiming::decode(address);
        auto& budget = banks_.capacity[addr.channel];
        const auto bytes = static_cast<std::size_t>(std::min<std::uint64_t>(
            {budget, config_.beat_bytes, addr.remaining,
                hw::kPhysicalVectorBytes - a.bytes_transferred}));
        budget -= bytes;
        transfer_active_beat(a, bytes);
        grants_.push_back({a.request.id, address, a.issue, a.command, a.due,
            cycle_, a.port(), addr.channel, addr.bank, bytes, a.hit, a.distance,
            a.write(), a.bytes_transferred == hw::kPhysicalVectorBytes});
        // Budget exhaustion inside a stripe never creates another command.
        if (bytes == addr.remaining) {
            a.scheduled = false;
            a.arrival = cycle_ + 1;
        }
    }

    void tick_banked() {
        Candidates data;
        const bool delayed_reads = schedule_commands(data);
        // Capacity can only decrease within this edge. Re-check it at
        // each grant, in the original rotating port and direction order.
        auto left = config_.transfer_channels;
        for (std::size_t k = 0; k < DdrBankTiming::ports && left; ++k) {
            const auto p = (cycle_ + k) % DdrBankTiming::ports;
            for (unsigned pass = 0; pass < 2 && left; ++pass) {
                const auto lane = 2 * p + 1 - ((pass + cycle_) & 1);
                ActiveRequest* a = nullptr;
                for (unsigned ch = 0; ch < DdrBankTiming::channels; ++ch) {
                    auto* candidate = data.lanes[lane][ch];
                    if (candidate && banks_.capacity[ch] &&
                        (!a || candidate->request.id < a->request.id))
                        a = candidate;
                }
                if (!a || !(a->write() ? ready_[p].w : ready_[p].r)) continue;
                serve_stripe(*a);
                --left;
            }
        }
        if (data.unbound) grant_unbound(left);
        if (delayed_reads || std::any_of(grants_.begin(), grants_.end(),
                                         [](const Grant& g) { return g.tail; }))
            retire_or_park();
        if (next_ack_ <= cycle_) acknowledge_writes();
    }

    void grant_unbound(std::size_t left) {
        for (const auto slot : bank_order_) {
            if (!left) break;
            auto& a = bank_slots_[slot];
            if (a.request.transport_lane || !a.scheduled || a.due > cycle_ ||
                !banks_.capacity[channel(a.address())]) continue;
            serve_stripe(a);
            --left;
        }
    }

    void retire_or_park() {
        std::erase_if(bank_order_, [&](std::size_t slot) {
            auto& a = bank_slots_[slot];
            if (!a.write() && a.scheduled && a.due > cycle_) {
                wake_[a.due % wheel_size].push_back(slot);
                ++sleeping_;
                return true;
            }
            if (a.bytes_transferred != hw::kPhysicalVectorBytes) return false;
            auto& r = a.request;
            if (a.write()) {
                responses_.push_back({cycle_ + registered_delay(r), a.port(), {r.id, r.address}});
                next_ack_ = std::min(next_ack_, responses_.back().due);
            } else
                read_completions_.push_back({r.id, r.address, std::move(payloads_[r.payload])});
            available_.push_back(r.payload);
            return true;
        });
    }

    void acknowledge_writes() {
        // Due dates need not be monotonic. Preserve insertion order and
        // keep blocked responses live for the very next edge.
        next_ack_ = never;
        std::array<bool, DdrBankTiming::ports> acknowledged{};
        std::erase_if(responses_, [&](const Response& b) {
            if (b.due > cycle_ || (b.port != DdrBankTiming::no_port &&
                                     (!ready_[b.port].b || acknowledged[b.port]))) {
                next_ack_ = std::min(next_ack_, b.due);
                return false;
            }
            if (b.port != DdrBankTiming::no_port) {
                acknowledged[b.port] = true;
            }
            write_completions_.push_back(b.reply);
            return true;
        });
    }


    void complete_active_request(std::size_t index)
    {
        auto request = std::move(active_[index].request);
        active_.erase(active_.begin() + index);
        available_.push_back(request.payload);
        if (request.operation == Operation::Read) {
            read_completions_.push_back(ReadCompletion {
                request.id, request.address, std::move(payloads_[request.payload])});
            return;
        }
        write_completions_.push_back(
            WriteCompletion {request.id, request.address});
    }

    // Active requests are traversed several times per edge in issue order.
    // Moving the scheduling records must not also copy hundreds of payload
    // bytes for every younger request. Each request owns a unique backing
    // slot until completion. Credits continue to be counted by the queues.
    std::size_t acquire_payload(const C2cVector* data = nullptr)
    {
        const auto slot = available_.empty() ? payloads_.size() : available_.back();
        if (available_.empty()) payloads_.emplace_back();
        else available_.pop_back();
        if (data) payloads_[slot] = *data;
        else payloads_[slot].vector_tag = 0; // all bytes are set by individual grants
        return slot;
    }

    // A beat can cross storage pages, even within a single logical lane
    // group. Only look up pages touched by the current grant. Never sample
    // a future read beat or publish a write before its own service edge.
    static_assert(sizeof(StreamPayloadSliceVector) == hw::kPhysicalVectorBytes);
    void read_payload(std::uint64_t address, std::span<std::byte> dst) const
    {
        while (!dst.empty()) {
            const std::size_t offset = address % kStoragePageBytes;
            const auto n = std::min<std::size_t>(dst.size(), kStoragePageBytes-offset);
            const auto page = pages_.find(address / kStoragePageBytes);
            if (page == pages_.end())
                std::memset(dst.data(), 0, n);
            else
                std::memcpy(dst.data(), page->second.data() + offset, n);
            dst = dst.subspan(n);
            address += n;
        }
    }

    void write_payload(std::uint64_t address, std::span<const std::byte> src)
    {
        while (!src.empty()) {
            const std::size_t offset = address % kStoragePageBytes;
            const auto n = std::min<std::size_t>(src.size(), kStoragePageBytes-offset);
            auto& page = pages_[address / kStoragePageBytes];
            std::memcpy(page.data() + offset, src.data(), n);
            src = src.subspan(n);
            address += n;
        }
    }

    void accept_address(std::optional<std::size_t> lane, bool write)
    {
        validate_transport_lane(lane);
        if (config_.bank_timing && lane) {
            if (bool(*lane % 2) != write)
                throw std::invalid_argument("DDR lane direction mismatch");
            if (!can_accept_request(*lane))
                throw std::logic_error("DDR address port unavailable");
            accepted_[*lane] = true;
            return;
        }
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
    std::size_t latency_jitter(
        RequestId id, std::uint64_t address, Operation operation) const
    {
        const std::size_t maximum = operation == Operation::Read
            ? config_.read_latency_jitter_cycles
            : config_.write_latency_jitter_cycles;
        if (maximum == 0) return 0;
        std::uint64_t value = config_.latency_random_seed
            ^ (id * 0x9e3779b97f4a7c15ULL)
            ^ (address + (operation == Operation::Write
                    ? 0xd1b54a32d192ed03ULL : 0));
        value ^= value >> 30;
        value *= 0xbf58476d1ce4e5b9ULL;
        value ^= value >> 27;
        value *= 0x94d049bb133111ebULL;
        value ^= value >> 31;
        return static_cast<std::size_t>(
            value % (static_cast<std::uint64_t>(maximum) + 1));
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
    std::vector<Request> requests_{};
    std::vector<C2cVector> payloads_{};
    std::vector<std::size_t> available_{};
    void transfer_active_beat(
        ActiveRequest& active, std::size_t byte_count)
    {
        const auto offset = active.bytes_transferred;
        auto& vector = payloads_[active.request.payload];
        auto data = std::as_writable_bytes(std::span(vector.payload)).subspan(offset, byte_count);
        const auto address = active.request.address + offset;
        if (active.request.operation == Operation::Read) read_payload(address, data);
        else write_payload(address, data);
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
    // Retired replies are private sets queried exclusively by unique ID.
    // No consumer observes their host storage order. Keep high-water capacity
    // and erase by moving only the last slot. Pending and in-flight requests,
    // arbitration, command order and response credits are independent of this.
    std::vector<ReadCompletion> read_completions_{};
    std::vector<WriteCompletion> write_completions_{};
    std::optional<BeatTrace> last_beat_{};
    RequestId next_request_id_{1};
    std::size_t cycle_{0};
    std::uint64_t bandwidth_remainder_{0};
    std::size_t round_robin_cursor_{0};
    std::uint64_t read_bytes_transferred_{0};
    std::uint64_t write_bytes_transferred_{0};
};

} // namespace ftlpu
