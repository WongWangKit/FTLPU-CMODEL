#include "ftlpu/c2c/dma.hpp"

#include <array>
#include <cstdint>
#include <iostream>
#include <stdexcept>

namespace {
using namespace ftlpu;
constexpr auto width = hw::kPhysicalVectorBytes;
constexpr auto west = hw::kC2cStreamsPerDirection;

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

C2cVector pattern(unsigned seed) {
    C2cVector v{};
    for (auto& tile : v.payload)
        for (auto& b : tile) {
            b = static_cast<std::uint8_t>(seed + 17 * (seed >> 8));
            ++seed;
        }
    return v;
}

Ddr4Config fixture() {
    Ddr4Config c;
    c.bank_timing = true;
    c.read_latency_cycles = c.write_latency_cycles = 1;
    c.read_latency_jitter_cycles = c.write_latency_jitter_cycles = 0;
    c.peak_bandwidth_bytes_per_second = 1200 * c.lpu_clock_hz;
    return c;
}

void boundaries() {
    for (std::uint64_t start : {0U, 255U, 256U, 4095U, 262143U}) {
        Ddr4Model d(fixture());
        d.initialize_vector(start, pattern(7));
        auto id = d.request_read(start, 0);
        auto next = start;
        std::size_t commands = 0;
        std::size_t previous = SIZE_MAX;
        for (int t = 0; t < 100 && !d.read_completion_ready(id); ++t) {
            d.tick();
            check(d.grants().size() <= 1, "two fragments on one lane");
            for (const auto& g : d.grants()) {
                check(g.request == id && g.address == next && g.bytes && g.bytes <= d.config().beat_bytes &&
                    (g.address >> 8) == ((g.address + g.bytes - 1) >> 8),
                    "fragment straddled stripe or changed owner");
                check(g.channel == ((next >> 8) & 1) && g.bank == ((next >> 14) & 15),
                    "wrong DDR channel/bank");
                check(g.distance == (g.channel ? 2 : 0), "wrong route penalty");
                next += g.bytes;
                check(g.tail == (next == start + width), "early R completion");
                if (g.command != previous) ++commands;
                previous = g.command;
            }
        }
        check(next == start + width && d.read_bytes_transferred() == width &&
            commands == (start % 256 + width + 255) / 256, "missing stripe");
        check(d.pop_read_completion(id).vector.payload == pattern(7).payload && d.drained(),
            "stripe reassembly");
    }
}

// Read data is sampled on each data grant, not when the request enters
// the queue. Writes also become visible at beat granularity. Cross a page
// boundary, stall partway through a new stripe, reuse credits, then reset.
void sampled_payloads() {
    for (bool banked : {false, true}) {
        auto cfg = fixture();
        cfg.bank_timing = banked;
        cfg.beat_bytes = 7;
        cfg.request_queue_depth = 8;
        Ddr4Model d(cfg);
        constexpr std::uint64_t start = 4093;
        for (unsigned pass = 0; pass < 3; ++pass) {
            const auto old = pattern(11+pass);
            auto replacement = pattern(83+pass);
            replacement.vector_tag = 789;
            d.initialize_vector(start, old);
            const auto id = d.request_read(start, 0);
            for (int n=0; n<200 && !d.last_beat(); ++n) d.tick();
            check(d.last_beat().has_value(), "missing initial grant");
            const auto split = d.last_beat()->byte_count;
            check(split != 0 && split < width, "invalid first grant length");
            d.initialize_vector(start, replacement);
            for (int n=0; n<1000 && !d.read_completion_ready(id); ++n) d.tick();
            const auto result = d.pop_read_completion(id).vector;
            check(!result.vector_tag, "old write tag leaked to a read");
            auto expected = replacement;
            for (std::size_t i=0; i<split; ++i)
                expected.payload[i / hw::kLanesPerTile][i % hw::kLanesPerTile] =
                    old.payload[i / hw::kLanesPerTile][i % hw::kLanesPerTile];
            check(result.payload == expected.payload, "read sampled on wrong edge");

            auto write = d.request_write(start, old, 1);
            for (int n=0; n<1000 && !d.write_completion_ready(write); ++n) {
                d.tick();
                if (auto grant = d.last_beat()) {
                    for (std::size_t j=0; j<grant->byte_count; ++j) {
                        auto i = grant->address - start + j;
                        replacement.payload[i / hw::kLanesPerTile][i % hw::kLanesPerTile] =
                            old.payload[i / hw::kLanesPerTile][i % hw::kLanesPerTile];
                    }
                    check(d.read_vector(start).payload == replacement.payload,
                          "write modified data outside the granted bytes");
                }
            }
            (void)d.pop_write_completion(write);
            check(d.read_vector(start).payload == old.payload && d.drained(), "missing write");
            (void)d.request_read(start, 0);
            d.tick();
            d.reset_execution_state();
            check(d.drained() && d.read_vector(start).payload == old.payload,
                  "reset dropped storage or left transfers live");
        }
    }
}

void commands() {
    auto c = fixture();
    Ddr4Model d(c);
    auto access = [&](std::size_t port, std::uint64_t addr, unsigned hit, unsigned distance) {
        const auto ticket = d.request_read(addr, 2 * port);
        const auto start = d.cycle();
        do {
            check(d.cycle() - start < 100, "request did not drain");
            d.tick();
            for (const auto& g : d.grants()) if (g.address == addr) {
                check(g.hit == hit && g.distance == distance &&
                    g.ready - g.command == c.row_penalty[hit] + c.route_penalty[distance],
                    "row/route delay");
            }
        } while (!d.read_completion_ready(ticket));
        d.pop_read_completion(ticket);
    };
    access(0, 0, 1, 0);
    access(4, 0, 0, 1);
    access(west, 0, 0, 2);
    access(0, 1 << 18, 2, 0);
    d.configure(c);
    access(west, 256, 1, 0);
    d.reset_execution_state();
    access(0, 0, 1, 0);
    c.route_penalty = {};
    c.row_penalty = {};
    Ddr4Model turn(c);
    turn.request_read(0, 0);
    auto write = turn.request_write(32, pattern(3), 1);
    bool seen = false;
    for (unsigned t = 0; t < 6; ++t) {
        turn.tick();
        for (auto g : turn.grants()) if (g.request == write && g.address == 32) {
            check(g.command == 2 && g.service == 2, "read/write turn");
            seen = true;
        }
    }
    check(seen, "lost W after turn");
}

void locality_fixture() {
    if constexpr (width != 32) return;
    // Four isolated segment classes from dma_hz, V03. The host generator
    // uses the East D0 origin even when no lane has been bound.
    Ddr4Model d(fixture());
    for (auto address : {0U, 32U, 256U, 262144U}) d.request_read(address);
    std::array<std::size_t, 4> delay{};
    unsigned seen = 0;
    for (unsigned t = 0; t < 30 && !d.idle(); ++t) {
        d.tick();
        for (const auto& g : d.grants()) {
            delay.at(g.request - 1) = g.ready - g.command;
            ++seen;
        }
    }
    check(seen == 4 && delay == std::array<std::size_t, 4>{4, 0, 7, 10},
          "DDR cold/hit/cross/conflict latency");

    auto cfg = fixture();
    cfg.row_penalty = {};
    cfg.route_penalty = {};
    cfg.peak_bandwidth_bytes_per_second = 51'200'000'000ULL;
    cfg.lpu_clock_hz = 500'000'000;
    Ddr4Model fractional(cfg);
    for (unsigned ch = 0; ch < 2; ++ch)
        for (unsigned b = 0; b < 8; ++b)
            fractional.request_read(ch * 256 + b * 16384);
    constexpr unsigned expected[2][5]{{1, 2, 1, 2, 2}, {1, 2, 2, 1, 2}};
    for (unsigned t = 0; t < 5; ++t) {
        fractional.tick();
        unsigned n[2]{};
        for (const auto& g : fractional.grants()) {
            check(g.bytes == 32, "split a single-beat request");
            ++n[g.channel];
        }
        check(n[0] == expected[0][t] && n[1] == expected[1][t],
              "fractional DDR channel phase");
    }
    check(fractional.idle(), "single-beat calendar lost bandwidth");
}

void age_and_refresh() {
    Ddr4Model d(fixture());
    d.request_read(0, 0);
    d.tick();
    const auto miss = d.request_read(1U << 18, 0);
    bool served = false;
    for (unsigned t = 1; t < 90; ++t) {
        if (t < 68) d.request_read(32, 2);
        d.tick();
        for (const auto& g : d.grants()) if (g.request == miss && g.address == (1U << 18)) {
            check(g.hit == 2 && g.command == 65 && g.service == 75, "aged conflict");
            served = true;
        }
    }
    check(served, "starved conflict");
    Ddr4Model r(fixture());
    while (r.cycle() < 1949) r.tick();
    auto far = r.request_read(256, 2 * west);
    auto near = r.request_read(0, 0);
    bool independent = false, cold = false;
    while (r.cycle() < 3900) {
        r.tick();
        for (auto g : r.grants()) {
            if (g.request == near && g.address == 0) independent = g.service == 1953;
            if (g.request == far && g.address == 256)
                cold = g.command == 2124 && g.hit == 1 && g.service == 2128;
            check(g.channel != 1 || g.service >= 2124, "data during refresh");
        }
    }
    check(cold && independent && r.refresh_counts() == std::array<std::size_t, 2>{1, 1},
        "staggered bank refresh");
}

void dma_response() {
    auto c = fixture();
    c.request_queue_depth = 1;
    c.write_latency_cycles = 100;
    Ddr4Model d(c);
    C2cDmaEngine dma(d, 1);
    dma.issue(C2cDmaInstruction::Store(4095));
    dma.send(pattern(55));
    d.ready(0).aw = false;
    dma.tick(); d.tick();
    check(d.drained(), "AW backpressure ignored");
    d.ready(0).aw = true;
    d.ready(0).b = false;
    d.ready(0).w = false;
    for (unsigned n = 0; n < 10; ++n) { dma.tick(); d.tick(); }
    check(!d.bytes_transferred(), "W backpressure ignored");
    d.ready(0).w = true;
    for (unsigned n = 0; n < 160; ++n) { dma.tick(); d.tick(); }
    check(!d.idle() && !dma.idle() && !d.can_accept_request() &&
        d.write_bytes_transferred() == width && d.read_vector(4095).payload == pattern(55).payload,
        "pending B lost request credit or data");
    d.ready(0).b = true;
    d.tick();
    check(d.idle() && !d.drained(), "unconsumed response");
    dma.tick();
    check(dma.drained() && d.drained(), "B drain");
    dma.issue(C2cDmaInstruction::Load(4095, 1, width, 87));
    d.ready(0).ar = false;
    dma.tick(); d.tick();
    check(d.drained(), "AR backpressure ignored");
    d.ready(0).ar = true;
    d.ready(0).r = false;
    for (unsigned n = 0; n < 20; ++n) { dma.tick(); d.tick(); }
    check(!d.read_bytes_transferred(), "R backpressure ignored");
    d.ready(0).r = true;
    for (unsigned n = 0; n < 100 && !dma.idle(); ++n) { dma.tick(); d.tick(); }
    const auto v = dma.pop_received();
    check(dma.drained() && d.drained() && v.payload == pattern(55).payload &&
        v.vector_tag == 87, "DMA readback or tag");
}

void wrapped_credits() {
    Ddr4Model d(fixture());
    C2cDmaEngine dma(d, 3);
    constexpr unsigned n = 17;
    for (unsigned i = 0; i < 3; ++i) dma.send(pattern(i));
    bool full = false;
    try { dma.send(pattern(99)); } catch (const std::logic_error&) { full = true; }
    check(full && !dma.can_send() && !dma.drained(), "TX credit overflow accepted");
    dma.reset();
    check(dma.drained() && dma.can_send(), "DMA reset retained buffered vectors");

    dma.issue(C2cDmaInstruction::Store(0, n, width));
    unsigned sent = 0;
    for (unsigned t = 0; t < 10000 && !dma.drained(); ++t) {
        if (sent < n && dma.can_send()) dma.send(pattern(53 + sent++));
        dma.tick();
        d.tick();
    }
    check(sent == n && dma.drained() && d.drained(), "wrapped writes stuck");
    for (unsigned i = 0; i < n; ++i)
        check(d.read_vector(i * width).payload == pattern(53 + i).payload, "TX order");

    dma.issue(C2cDmaInstruction::Load(0, n, width, 87));
    unsigned received = 0;
    bool waited = false;
    const C2cVector* held = nullptr;
    for (unsigned t = 0; t < 10000 && received < n; ++t) {
        dma.tick();
        d.tick();
        check(dma.receive_queue_size() + dma.outstanding_reads() <= 3, "RX overcommit");
        if (!dma.receive_ready()) continue;
        if (!held) held = &dma.front_received();
        check(held == &dma.front_received() && held->vector_tag == 87 + received,
              "RX front changed under backpressure");
        waited |= dma.receive_queue_size() == 3;
        if (!waited || t % 3) continue;
        const auto v = dma.pop_received();
        check(v.vector_tag == 87 + received && v.payload == pattern(53 + received).payload,
              "wrapped RX vector or tag mismatch");
        held = nullptr;
        ++received;
    }
    check(waited && received == n && dma.drained() && d.drained(), "RX drain");
}

void shuffled_completions() {
    Ddr4Model d(fixture());
    constexpr unsigned n = 17;
    std::array<Ddr4Model::RequestId, n> reads{}, writes{};
    for (unsigned i = 0; i < n; ++i) {
        const auto addr = width * i;
        writes[i] = d.request_write(addr, pattern(71 + i), 1);
        for (unsigned t = 0; t < 500 && !d.idle(); ++t) d.tick();
        check(d.idle() && !d.drained(), "write completion retention");
        reads[i] = d.request_read(addr, 0);
        for (unsigned t = 0; t < 500 && !d.idle(); ++t) d.tick();
        check(d.idle() && !d.drained(), "read completion retention");
    }
    for (unsigned k = 0; k < n; ++k) {
        const auto r = (7 * k) % n, w = (11 * k) % n;
        check(d.read_completion_ready(reads[r]) && d.write_completion_ready(writes[w]),
              "completion vanished before collection");
        const auto data = d.pop_read_completion(reads[r]);
        const auto ack = d.pop_write_completion(writes[w]);
        check(data.address == width * r && ack.address == width * w &&
              data.vector.payload == pattern(71 + r).payload, "mistaken completion identity");
        bool stale_read = false, stale_write = false;
        try { d.pop_read_completion(reads[r]); }
        catch (const std::logic_error&) { stale_read = true; }
        try { d.pop_write_completion(writes[w]); }
        catch (const std::logic_error&) { stale_write = true; }
        check(stale_read && stale_write, "duplicate completion accepted");
    }
    check(d.drained(), "completion leak");
}

void shared_ports() {
    auto c = fixture();
    c.write_latency_cycles = 100;
    Ddr4Model d(c);
    C2cDmaEngine first(d), second(d);
    first.issue(C2cDmaInstruction::Load(0, 1, width, 9));
    second.issue(C2cDmaInstruction::Load(16384, 1, width, 10));
    d.initialize_vector(0, pattern(19));
    d.initialize_vector(16384, pattern(20));
    first.tick();
    second.tick();
    check(!d.can_accept_request(0) && d.can_accept_request(1) &&
          first.outstanding_reads() == 1 && second.outstanding_reads() == 0,
          "two clients issued on the same AR edge");
    const auto w = d.request_write(32768, pattern(21), 1);
    check(!d.can_accept_request(1), "second AW granted on the same port");
    bool wrong_direction = false;
    try { d.request_read(0, 1); }
    catch (const std::invalid_argument&) { wrong_direction = true; }
    check(wrong_direction, "AR accepted on AW lane");
    std::size_t last_write = SIZE_MAX;
    for (unsigned t = 0; t < 200; ++t) {
        d.tick();
        for (const auto& g : d.grants())
            if (g.request == w && g.tail) last_write = g.service;
        if (d.write_completion_ready(w)) break;
        first.tick();
        second.tick();
    }
    check(last_write != SIZE_MAX && d.write_completion_ready(w) &&
          d.cycle() == last_write + c.write_latency_cycles,
          "B latency must start at final W beat");
    d.pop_write_completion(w);
    check(first.pop_received().payload == pattern(19).payload &&
          second.pop_received().payload == pattern(20).payload && d.drained(),
          "shared DDR port lost a read");
}

void mixed_budget() {
    if constexpr (width != 320) return;
    auto c = fixture();
    c.row_penalty = {};
    c.route_penalty = {};
    Ddr4Model d(c);
    d.ready(4).r = false;
    const auto blocked = d.request_read(49152, 8);
    d.tick();
    d.ready(4).r = true;
    d.request_read(0, 2);
    d.request_write(16384, pattern(17), 5);
    d.request_read(32768, 6);
    const auto alternate = d.request_read(65536 + 256, 8);
    d.tick();
    std::size_t read = 0, write = 0, other = 0;
    for (const auto& g : d.grants()) {
        check(g.request != blocked, "spent unavailable channel budget");
        if (g.channel == 0) (g.write ? write : read) += g.bytes;
        else if (g.request == alternate) other += g.bytes;
    }
    check(read == 344 && write == 256 && other == 256,
          "R/W must share a channel budget and try another eligible stripe");
}

// The self-contained banked fixture must also work when the build's
// default path is the original flat model.
Ddr4Config banked_target() {
    Ddr4Config cfg;
    cfg.bank_timing = true;
    cfg.lpu_clock_hz = hw::config::kDdrClockHz;
    cfg.peak_bandwidth_bytes_per_second = hw::config::kDdrBytesPerSecond;
    cfg.request_queue_depth = hw::config::kDdrQueueDepth;
    cfg.read_latency_cycles = hw::config::kDdrReadLatency;
    cfg.write_latency_cycles = hw::config::kDdrWriteLatency;
    cfg.read_latency_jitter_cycles = hw::config::kDdrReadJitter;
    cfg.write_latency_jitter_cycles = hw::config::kDdrWriteJitter;
    return cfg;
}

void max_budget() {
    if constexpr (width != 320) return;
    auto cfg = banked_target();
    check(cfg.lpu_clock_hz == 1000000000 && cfg.peak_bandwidth_bytes_per_second == 1200000000000 &&
        cfg.request_queue_depth == 512 && cfg.beat_bytes == 320 && west == 16 &&
        cfg.read_latency_cycles == 100 && cfg.write_latency_cycles == 100 &&
        !cfg.read_latency_jitter_cycles && !cfg.write_latency_jitter_cycles &&
        (hw::config::kDmaFifoDepthVectors == 16 || hw::config::kDmaFifoDepthVectors == 32),
        "MAX profile mismatch");
    Ddr4Model d(cfg);
    // This test fills the shared request queue across all physical ports.
    // The page test below uses the subset addressable by DMA ICU packets.
    constexpr unsigned per_port = 16;
    const auto depth = cfg.request_queue_depth;
    for (unsigned i = 0; i < depth; ++i) {
        const auto port = i % (2 * west);
        const auto addr = (port % 16) * 16384 + (i / (2 * west)) * 512 +
            (port / 16) * 256;
        d.request_read(addr, 2 * port);
        if (port + 1 == 2 * west) d.tick();
    }
    check(depth == per_port * 2 * west && !d.can_accept_request(), "request capacity");
    std::size_t peak = 0;
    for (unsigned n = 0; !d.idle() && n < 4000; ++n) {
        d.tick();
        std::array<unsigned, 2> bytes{};
        std::array<bool, 2 * west> lanes{};
        for (auto g : d.grants()) {
            bytes[g.channel] += g.bytes;
            check(!lanes.at(g.port), "duplicate port");
            lanes[g.port] = true;
            if (g.address % 512 == (g.port / 16) * 256)
                check(g.ready - g.command >= 99, "short first R latency");
        }
        check(bytes[0] <= 600 && bytes[1] <= 600, "MAX channel budget exceeded");
        peak = std::max<std::size_t>(peak, bytes[0] + bytes[1]);
    }
    check(peak == 1200 && d.idle() && d.read_bytes_transferred() == depth * width,
        "MAX aggregate peak unreachable or wrong byte count");
    std::cout << "MAX 1 GHz, " << depth << " vectors, peak " << peak << " B/cycle\n";
}

void max_dma_page() {
    if constexpr (width != 320) return;
    constexpr std::size_t lanes = 8; // Physical stream index field in DMA ICU.
    constexpr std::size_t rows = 480;
    constexpr auto fifo = hw::config::kDmaFifoDepthVectors;
    auto cfg = banked_target();
    const auto expected_credits = fifo == 16 ? 256u : 512u;
    check(2 * lanes * fifo == expected_credits && expected_credits <= cfg.request_queue_depth,
          "MAX DMA credit limit");
    Ddr4Model d(cfg);
    C2cDmaEngine east(d, fifo, lanes), west_dma(d, fifo, lanes, west);
    const std::array<C2cDmaEngine*, 2> dma{&east, &west_dma};
    std::array<std::size_t, 2 * lanes> received{};
    for (unsigned i = 0; i < received.size(); ++i) {
        const auto first = i * rows;
        for (std::size_t j = first; j < first + rows; ++j)
            d.initialize_vector(j * width, pattern(static_cast<unsigned>(j)));
        dma[i / lanes]->issue(C2cDmaInstruction::Load(
            first * width, rows, width, first, i % lanes));
    }
    std::size_t bytes = 0, full = 0;
    for (unsigned t = 0; t < 20000 && (!east.drained() || !west_dma.drained()); ++t) {
        east.tick();
        west_dma.tick();
        d.tick();
        std::array<unsigned, 2> used{};
        std::array<bool, 2 * west> granted{};
        for (auto g : d.grants()) {
            const auto owner = g.address / (width * rows);
            const auto port = (owner / lanes) * west + owner % lanes;
            check(g.port == port && !granted.at(port) && !g.write,
                  "data arrived on a different stream");
            granted[port] = true;
            used[g.channel] += g.bytes;
            bytes += g.bytes;
        }
        check(used[0] <= 600 && used[1] <= 600, "page exceeded one DDR bus");
        for (unsigned i = 0; i < received.size(); ++i) {
            auto& engine = *dma[i / lanes];
            auto lane = i % lanes;
            auto credits = engine.receive_queue_size(lane) + engine.outstanding_reads(lane);
            check(credits <= fifo, "DMA FIFO credit overflow");
            if (credits == fifo) ++full;
            // Exercise a slow downstream consumer while the other lanes run.
            if (!engine.receive_queue_size(lane) || (i == 0 && t < 512)) continue;
            const auto v = engine.pop_received(lane);
            const auto tag = i * rows + received[i]++;
            check(v.vector_tag == tag && v.payload == pattern(static_cast<unsigned>(tag)).payload,
                  "page data or issue order changed under backpressure");
        }
    }
    check(d.drained() && east.drained() && west_dma.drained() && full &&
          bytes == received.size() * rows * width && d.bytes_transferred() == bytes,
          "missing data or DMA did not drain");
    for (auto count : received) check(count == rows, "partial DMA lane");
    std::cout << "MAX 2x8 DMA fifo=" << fifo << " " << bytes << " bytes in "
              << d.cycle() << " cycles\n";
}
}

int main() try {
    boundaries();
    sampled_payloads();
    commands();
    locality_fixture();
    age_and_refresh();
    dma_response();
    wrapped_credits();
    shuffled_completions();
    shared_ports();
    mixed_budget();
    max_budget();
    max_dma_page();
    std::cout << "DDR bank scheduler PASS width=" << width << '\n';
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
