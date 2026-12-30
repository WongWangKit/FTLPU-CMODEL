#pragma once

#include "ftlpu/c2c/types.hpp"
#include "ftlpu/c2c/ddr_bank_timing.hpp"

#if FTLPU_DETAILED_DMA
#include <bitset>
#include <map>
#include <ostream>
#include <tuple>
#endif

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
#if FTLPU_DETAILED_DMA
    std::array<unsigned, 3> row_penalty{0, pins::closed_cycles, pins::conflict_cycles};
    std::array<unsigned, 3> route_penalty{0, pins::far_cycles, pins::cross_cycles};
    unsigned turn_cycles{pins::turn_cycles}, command_age_limit{pins::command_age_limit};
    unsigned refresh_interval{pins::refresh_interval}, refresh_cycles{pins::refresh_cycles};
    bool oldest_ready{pins::oldest_ready};
    // Explicit endpoint test controls. The chip defaults to the bank scheduler.
    bool locality{true}, ideal{false};
#else
    std::array<unsigned, 3> row_penalty{0, 4, 10};
    std::array<unsigned, 3> route_penalty{0, 1, 3};
    unsigned turn_cycles{2}, command_age_limit{64};
    unsigned refresh_interval{3900}, refresh_cycles{175};
#endif

    void validate() const
    {
#if FTLPU_DETAILED_DMA
        if (!bank_timing || beat_bytes != AxiProfile::beat || lpu_clock_hz != 500000000)
            throw std::invalid_argument("distributed AXI requires BANKED DDR, 32-byte beats and 500 MHz");
#endif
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
#if FTLPU_DETAILED_DMA
        unsigned id{}, access{};
        std::size_t index{};
        bool burst_last{true}, has_transport_lane{};
#endif
    };
    struct Ready { bool ar{true}, r{true}, aw{true}, w{true}, b{true}; };
    Ready& ready(std::size_t port) { return ready_.at(port); }
    const auto& grants() const noexcept { return grants_; }
    const auto& refresh_counts() const noexcept { return banks_.refresh_counts; }
    static constexpr auto channel(std::uint64_t addr) {
        return DdrBankTiming::decode(addr).channel;
    }

#if FTLPU_DETAILED_DMA
    struct Burst {
        unsigned id;
        std::size_t count;
        unsigned station{}, access{}; // contiguous, strided, metadata
        bool skid{}; // W accepted one beat before AW
    };
    const auto& histogram() const noexcept { return histogram_; }
    void dump(std::ostream& o) const {
        o << "profile=" << pins::profile_hash << " abi=" << AxiProfile::abi()
          << " axi=" << pins::version << " rows=" << hw::kSramDepthRows
          << " Hz=" << config_.lpu_clock_hz << " B/s=" << config_.peak_bandwidth_bytes_per_second
          << " read_order=" << (config_.oldest_ready ? "oldest-ready" : "id-rr")
          << " transfers=" << config_.transfer_channels << " turn=" << config_.turn_cycles
          << " ports=" << DdrBankTiming::ports << " depth=" << config_.request_queue_depth
          << " locality=" << config_.locality << " ideal=" << config_.ideal
          << " age=" << config_.command_age_limit << " refresh=" << config_.refresh_interval
          << "/" << config_.refresh_cycles << " seed=" << config_.latency_random_seed
          << " read=" << config_.read_latency_cycles << " write=" << config_.write_latency_cycles
          << " RX=" << AxiProfile::data_rx_beats << " TX=" << pins::d_tx_beats;
    }

    // One AR/AW handshake reserves a contiguous range of request numbers and
    // all its beat credits. R replies use first+i; the sole B uses first+n-1.
    RequestId request_read_burst(std::uint64_t address, std::size_t lane, Burst burst) {
        return admit_burst(address, lane, burst, Operation::Read, {});
    }
    RequestId request_write_burst(std::uint64_t address, std::size_t lane, Burst burst,
                                  std::vector<C2cVector> data) {
        return admit_burst(address, lane, burst, Operation::Write, std::move(data));
    }
    std::size_t available() const noexcept {
        return config_.request_queue_depth -
            (requests_.size() + active_.size() + responses_.size() + reserved_followers_);
    }
#endif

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
#if FTLPU_DETAILED_DMA
        reserved_followers_ = 0;
        outstanding_ = {};
        read_cursor_ = {};
        histogram_.clear();
#endif
        ready_.fill({});
        accepted_.fill(false);
        responses_.clear();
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
        quiet_cycles_ = 0;
        requests_.clear();
        active_.clear();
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
        return requests_.empty() && active_.empty() && responses_.empty();
    }
    bool drained() const noexcept {
        return idle() && read_completions_.empty() && write_completions_.empty();
    }
    // No DDR command or data arbitration is observable before the
    // earliest registered response. Unscheduled commands and writes
    // always use the full bank/port arbitration path.
    std::size_t quiet_edges(std::size_t limit) const noexcept {
        if (!config_.bank_timing || !requests_.empty()) return 0;
        if (limit > 1 && config_.refresh_cycles) {
            const std::size_t interval = config_.refresh_interval;
            for (auto offset : {interval, interval / 2})
                limit = std::min(limit, interval - (cycle_ % interval + interval - offset) % interval);
        }
        for (const auto& a : active_) {
            if (!a.scheduled || a.write() || a.due <= cycle_) return 0;
            limit = std::min(limit, a.due - cycle_);
        }
        for (const auto& b : responses_) {
            if (b.due <= cycle_) return 0;
            limit = std::min(limit, b.due - cycle_);
        }
        return limit;
    }
    bool response_pending() const noexcept {
        return !read_completions_.empty() || !write_completions_.empty() || !grants_.empty();
    }
    void advance_quiet(std::size_t n) {
        if (!n || quiet_edges(n) != n) throw std::logic_error("skipped DDR arbitration");
        last_beat_.reset();
        grants_.clear();
        accepted_.fill(false);
        // Age the bandwidth phase and perform refresh, even if every
        // port is asleep. Unused channel credits may never accumulate.
        banks_.advance_quiet(cycle_ + 1, cycle_ + n, config_);
        cycle_ += n;
        quiet_cycles_ += n;
    }
    std::uint64_t quiet_cycles() const noexcept { return quiet_cycles_; }
    void tick_events() {
        if (quiet_edges(1)) advance_quiet(1);
        else tick();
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
#if FTLPU_DETAILED_DMA
        return available() != 0;
#else
        return requests_.size() + active_.size() + responses_.size()
            < config_.request_queue_depth;
#endif
    }
    bool can_accept_request(std::size_t lane) const {
        validate_transport_lane(lane);
#if FTLPU_DETAILED_DMA
        if (lane % 2 && lane / 2 >= DdrBankTiming::data_ports) return false;
#endif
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
            id, Operation::Read, address, {},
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
            std::move(vector),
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

    void tick()
    {
        last_beat_.reset();
        grants_.clear();
        while (!requests_.empty()) {
            active_.push_back(
                ActiveRequest {std::move(requests_.front()), 0, cycle_, cycle_});
            requests_.pop_front();
        }

        if (config_.bank_timing) {
            tick_banked();
            accepted_.fill(false);
            ++cycle_;
            return;
        }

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
        2 * DdrBankTiming::ports;
    static void validate_transport_lane(std::optional<std::size_t> lane)
    {
        if (lane && *lane >= kTransportLaneCount)
            throw std::out_of_range("DDR request transport lane is outside the C2C fabric");
    }

    struct Request {
        RequestId id{0};
        Operation operation{Operation::Read};
        std::uint64_t address{0};
        C2cVector vector{};
        std::size_t remaining_latency{0};
        // DMA requests identify a physical direction/lane; aggregate DDR
        // concurrency must not service that lane more than once per cycle.
        std::optional<std::size_t> transport_lane{};
#if FTLPU_DETAILED_DMA
        Burst burst{}; // count == 0 denotes the original single-vector API
        std::size_t index{};
        std::vector<C2cVector> write_data{};
#endif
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
    struct Response {
        std::size_t due, port;
        WriteCompletion reply;
#if FTLPU_DETAILED_DMA
        std::optional<unsigned> bid{};
#endif
    };
    DdrBankTiming banks_{};
    std::array<Ready, DdrBankTiming::ports> ready_{};
    // Program loading and data DMA can address the same physical port.
    std::array<bool, kTransportLaneCount> accepted_{};
    std::deque<Response> responses_;
    std::vector<Grant> grants_;

#if FTLPU_DETAILED_DMA
    std::size_t reserved_followers_{};
    std::array<std::bitset<256>, kTransportLaneCount> outstanding_{};
    std::array<unsigned, DdrBankTiming::ports> read_cursor_{};
    std::map<std::tuple<bool, unsigned, unsigned, unsigned, std::size_t>, std::uint64_t> histogram_;

    RequestId admit_burst(std::uint64_t address, std::size_t lane, Burst b,
                          Operation op, std::vector<C2cVector> data) {
        const bool write = op == Operation::Write;
        validate_transport_lane(lane);
        if (bool(lane % 2) != write || (write && lane / 2 >= DdrBankTiming::data_ports))
            throw std::invalid_argument("AXI direction mismatch or read-only instruction port");
        if (!b.count || b.count > AxiProfile::burst || b.id > 255 || b.station > 6 ||
            b.access > 2 || (b.access && b.count != 1) || (!write && b.skid) ||
            (write && (b.access == 2 || data.size() != b.count)) ||
            address % AxiProfile::beat || (address & 4095) + b.count * AxiProfile::beat > 4096)
            throw std::invalid_argument("invalid AXI burst, alignment or 4 KiB boundary");
        if (available() < b.count || !can_accept_request(lane) || outstanding_[lane].test(b.id))
            throw std::logic_error("AXI queue, address port or transaction ID unavailable");
        if (!next_request_id_ || b.count - 1 > UINT64_MAX - next_request_id_)
            throw std::overflow_error("DDR request ID space exhausted");

        // Use the source controller's address/ID phase for the reference
        // seed. A seed override perturbs both R and B reproducibly.
        const auto jitter = write ? config_.write_latency_jitter_cycles : config_.read_latency_jitter_cycles;
        const auto phase = (write ? 0 : (address >> 5) & 255) + b.id + lane / 2
            + (config_.latency_random_seed ^ 1179929680ULL);
        const auto delay = (write ? config_.write_latency_cycles : config_.read_latency_cycles)
            + phase % (jitter + 1);
        Request r{next_request_id_, op, address, {}, config_.ideal ? 0 : delay, lane, b};
        if (write) {
            r.vector = std::move(data.front());
            r.write_data = std::move(data);
        }
        requests_.push_back(std::move(r));
        accepted_[lane] = true;
        outstanding_[lane].set(b.id);
        reserved_followers_ += b.count - 1;
        next_request_id_ += b.count;
        return requests_.back().id;
    }
#endif

    // Nominal R and B latency includes the next DMA sampling edge.
    static std::size_t registered_delay(const Request& r) {
        return r.remaining_latency ? r.remaining_latency - 1 : 0;
    }

    void schedule_commands() {
        using Timing = DdrBankTiming;
        const auto edge = cycle_ + 1;
        banks_.begin(edge, config_);
        std::array<bool, Timing::ports> writing{};
        for (std::size_t i = 0; i < active_.size(); ++i) {
            auto& a = active_[i];
            // W data stays ordered even when an older vector spans stripes.
            if (a.write() && a.port() != Timing::no_port) {
                if (writing[a.port()]) {
                    a.arrival = edge;
                    continue;
                }
                writing[a.port()] = true;
            }
#if FTLPU_DETAILED_DMA
            if (!a.scheduled && (config_.ideal || !config_.locality)) {
                a.command = a.due = cycle_;
                if (!config_.ideal && !a.write() && !a.request.index)
                    a.due += registered_delay(a.request);
                a.scheduled = true;
            }
#endif
            if (!a.scheduled)
                banks_.consider(config_, i, Timing::decode(a.address()), a.write(),
                    a.port(), a.arrival, cycle_);
        }
        for (const auto& w : banks_.winners) {
            if (!w.valid) continue;
            auto& a = active_[w.index];
            const auto addr = Timing::decode(a.address());
            const auto cost = config_.row_penalty[w.hit];
            if (config_.refresh_cycles && cost >= banks_.until_refresh[addr.channel])
                continue;
            banks_.state[addr.key()] = {true, a.write(), addr.row, edge + cost, edge};
            a.command = cycle_;
            a.hit = w.hit;
            a.distance = Timing::distance(a.port(), addr.channel);
            a.due = cycle_ + cost + config_.route_penalty[a.distance];
#if FTLPU_DETAILED_DMA
            // Only the first stripe incurs the registered read latency.
            if (!a.write() && !a.bytes_transferred && !a.request.index)
                a.due += registered_delay(a.request);
            ++histogram_[{a.write(), a.request.burst.access, a.hit, a.distance,
                          a.due - cycle_ + (a.write() ? registered_delay(a.request) : 0)}];
#else
            if (!a.write() && !a.bytes_transferred) a.due += registered_delay(a.request);
#endif
            a.scheduled = true;
        }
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
#if FTLPU_DETAILED_DMA
        auto& g = grants_.back();
        const auto& r = a.request;
        g.id = r.burst.id;
        g.access = r.burst.access;
        g.index = r.index;
        g.burst_last = !r.burst.count || r.index + 1 == r.burst.count;
        g.has_transport_lane = r.transport_lane.has_value();
        if (!g.write && r.burst.count) read_cursor_[g.port] = (g.id + 1) & 255;
#endif
        // Budget exhaustion inside a stripe never creates another command.
        if (bytes == addr.remaining) {
            a.scheduled = false;
            a.arrival = cycle_ + 1;
        }
    }

    void tick_banked() {
        schedule_commands();
#if FTLPU_DETAILED_DMA
        // Preserve both candidates until arbitration: an earlier port can
        // exhaust one channel, leaving only a single-beat stream on the other.
        struct ReadChoice { ActiveRequest* rr{}; unsigned rank{256}; bool multi{}; };
        std::array<std::array<ReadChoice, DdrBankTiming::channels>, DdrBankTiming::ports> reads{};
#endif
        // Each active vector owns exactly one request credit. Re-evaluate
        // eligibility after every grant since unrelated ports share each bus.
        std::array<std::array<ActiveRequest*, DdrBankTiming::channels>,
            kTransportLaneCount> choices{};
        for (auto& a : active_) {
            if (!a.scheduled || a.due > cycle_ || !a.request.transport_lane ||
                !banks_.capacity[channel(a.address())]) continue;
            const auto lane = *a.request.transport_lane;
            auto& candidate = choices[lane][channel(a.address())];
            if (!candidate) candidate = &a;
#if FTLPU_DETAILED_DMA
            if (!a.write() && a.request.burst.count) {
                auto& choice = reads[a.port()][channel(a.address())];
                const auto rank = (a.request.burst.id - read_cursor_[a.port()]) & 255u;
                choice.multi |= a.request.burst.count > 1;
                if (rank < choice.rank) { choice.rank = rank; choice.rr = &a; }
            }
#endif
        }
        auto left = config_.transfer_channels;
        for (std::size_t k = 0; k < DdrBankTiming::ports && left; ++k) {
            const auto p = (cycle_ + k) % DdrBankTiming::ports;
            for (unsigned pass = 0; pass < 2 && left; ++pass) {
                const auto lane = 2 * p + 1 - ((pass + cycle_) & 1);
                ActiveRequest* a = nullptr;
                for (unsigned ch = 0; ch < DdrBankTiming::channels; ++ch) {
                    auto* candidate = choices[lane][ch];
                    if (candidate && banks_.capacity[ch] &&
                        (!a || candidate->request.id < a->request.id))
                        a = candidate;
                }
#if FTLPU_DETAILED_DMA
                if (!a) continue;
                if (!a->write() && a->request.burst.count) {
                    ReadChoice best;
                    bool multi = false;
                    for (unsigned ch = 0; ch < DdrBankTiming::channels; ++ch) {
                        if (!banks_.capacity[ch]) continue;
                        const auto& candidate = reads[p][ch];
                        multi |= candidate.multi;
                        if (candidate.rank < best.rank) best = candidate;
                    }
                    // The lowest request number wins only for a serviceable
                    // multi-beat read stream. Single-beat streams rotate RID.
                    if (!(config_.oldest_ready && multi) && best.rr) a = best.rr;
                }
                const bool skid = a->request.burst.skid && !a->request.index;
                if (a->write() ? (!ready_[p].w && !skid) : !ready_[p].r) continue;
#else
                if (!a || !(a->write() ? ready_[p].w : ready_[p].r)) continue;
#endif
                serve_stripe(*a);
                --left;
            }
        }
        for (auto& a : active_) {
            if (!left) break;
            if (a.request.transport_lane || !a.scheduled || a.due > cycle_ ||
                !banks_.capacity[channel(a.address())]) continue;
            serve_stripe(a);
            --left;
        }
        // Advance burst heads before compaction. A removal predicate must
        // not mutate retained requests or move data out of their payloads.
        for (auto& a : active_) {
            if (a.bytes_transferred != hw::kPhysicalVectorBytes) continue;
            auto& r = a.request;
#if FTLPU_DETAILED_DMA
            // One active object owns the entire burst. Advance only after
            // the prior beat transferred; same-stripe beats share its command.
            if (!a.write()) read_completions_.push_back({r.id, r.address, std::move(r.vector)});
            if (r.index + 1 < r.burst.count) {
                --reserved_followers_;
                ++r.index;
                ++r.id;
                r.address += AxiProfile::beat;
                a.bytes_transferred = 0;
                if (a.write()) r.vector = std::move(r.write_data[r.index]);
                continue;
            }
            if (a.write()) {
                const auto due = cycle_ + (config_.ideal ? 0 : registered_delay(r));
                responses_.push_back({due, a.port(), {r.id, r.address},
                    r.burst.count ? std::optional<unsigned>(r.burst.id) : std::nullopt});
            } else if (r.burst.count) {
                outstanding_[*r.transport_lane].reset(r.burst.id);
            }
#else
            if (a.write())
                responses_.push_back({cycle_ + registered_delay(r), a.port(), {r.id, r.address}});
            else
                read_completions_.push_back({r.id, r.address, std::move(r.vector)});
#endif
        }
        std::erase_if(active_, [](const ActiveRequest& a) {
            return a.bytes_transferred == hw::kPhysicalVectorBytes;
        });
        std::array<bool, DdrBankTiming::ports> acknowledged{};
        std::erase_if(responses_, [&](const Response& b) {
            if (b.due > cycle_) return false;
            if (b.port != DdrBankTiming::no_port) {
                if (!ready_[b.port].b || acknowledged[b.port]) return false;
                acknowledged[b.port] = true;
#if FTLPU_DETAILED_DMA
                if (b.bid) outstanding_[2*b.port + 1].reset(*b.bid);
#endif
            }
            write_completions_.push_back(b.reply);
            return true;
        });
    }


    void complete_active_request(std::size_t index)
    {
        auto request = std::move(active_[index].request);
        active_.erase(active_.begin() + index);
        if (request.operation == Operation::Read) {
            read_completions_.push_back(ReadCompletion {
                request.id, request.address, std::move(request.vector)});
            return;
        }
        write_completions_.push_back(
            WriteCompletion {request.id, request.address});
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
    std::uint64_t quiet_cycles_{};
    std::uint64_t bandwidth_remainder_{0};
    std::size_t round_robin_cursor_{0};
    std::uint64_t read_bytes_transferred_{0};
    std::uint64_t write_bytes_transferred_{0};
};

} // namespace ftlpu
