#include "ftlpu/c2c/dma.hpp"
#include <array>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace ftlpu;

namespace {
static_assert(AxiProfile::distributed && DdrBankTiming::ports == 20);
static_assert(DdrBankTiming::no_port >= DdrBankTiming::ports);

void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

template<class Fn> void reject(Fn f) {
    try { f(); } catch (const std::logic_error&) { return; }
    throw std::runtime_error("invalid transaction was accepted");
}

C2cVector pattern(unsigned n) {
    C2cVector result{};
    for (auto& row : result.payload)
        for (auto& byte : row) byte = static_cast<std::uint8_t>(++n);
    return result;
}

Ddr4Config deterministic() {
    Ddr4Config cfg;
    cfg.read_latency_cycles = cfg.write_latency_cycles = 5;
    cfg.read_latency_jitter_cycles = cfg.write_latency_jitter_cycles = 0;
    return cfg;
}

void admission() {
    auto cfg = deterministic();
    check(cfg.transfer_channels == 16 && cfg.bank_timing && cfg.beat_bytes == 32,
          "wrong default DDR service limit");
    auto bad = cfg;
    bad.bank_timing = false;
    reject([&] { Ddr4Model d(bad); });
    bad = cfg;
    bad.beat_bytes = 16;
    reject([&] { Ddr4Model d(bad); });

    cfg.request_queue_depth = 4;
    Ddr4Model d(cfg);
    reject([&] { d.request_read_burst(4064, 0, {1, 2}); });
    reject([&] { d.request_read_burst(1, 0, {1, 1}); });
    reject([&] { d.request_read_burst(0, 0, {1, 0}); });
    reject([&] { d.request_read_burst(0, 0, {1, 33}); });
    reject([&] { d.request_read_burst(0, 0, {256, 1}); });
    reject([&] { d.request_read_burst(0, 0, {1, 1, 7}); });
    reject([&] { d.request_read_burst(0, 0, {1, 1, 0, 3}); });
    reject([&] { d.request_read_burst(0, 1, {1, 1}); });
    reject([&] { d.request_read_burst(0, 40, {1, 1}); });
    reject([&] { d.request_write_burst(0, 33, {1, 1}, {pattern(0)}); });
    reject([&] { d.request_write_burst(0, 1, {1, 2}, {pattern(0)}); });
    d.ready(0).ar = false;
    reject([&] { d.request_read_burst(0, 0, {9, 2}); });
    d.ready(0).ar = true;
    check(d.available() == 4 && d.drained(), "rejection leaked state");
    const auto first = d.request_read_burst(0, 0, {9, 3});
    check(first == 1 && d.available() == 1 && !d.can_accept_request(0),
          "burst did not reserve one address and three beat credits");
    reject([&] { d.request_read_burst(96, 0, {10, 1}); });
    reject([&] { d.request_read_burst(96, 2, {10, 2}); });
    check(d.available() == 1 && d.can_accept_request(2), "partial admission on capacity failure");
    d.ready(0).r = false;
    d.tick();
    reject([&] { d.request_read_burst(96, 0, {9, 1}); });
    check(d.request_read_burst(256, 36, {9, 1}) == 4, "ID not scoped by lane");
    for (unsigned t = 0; t < 40; ++t) {
        d.tick();
        for (auto g : d.grants())
            check(g.port == 18 && g.distance == 0 && g.id == 9, "wrong I2 route or blocked D0 served");
    }
    check(d.available() == 1 && d.read_completion_ready(4), "credit or instruction starvation");
    (void)d.pop_read_completion(4);
    d.reset_execution_state();
    check(d.available() == 4 && d.drained() && d.request_read_burst(0, 0, {9, 4}) == 1,
          "reset leaked burst reservations");
}

void stripes_and_data() {
    Ddr4Model d(deterministic());
    constexpr unsigned count = 32;
    for (unsigned i = 0; i < count; ++i) d.initialize_vector(224 + 32*i, pattern(i));
    const auto first = d.request_read_burst(224, 0, {7, count});
    unsigned returned = 0;
    std::size_t prev_command{};
    for (unsigned t = 0; t < 256 && !d.drained(); ++t) {
        d.ready(0).r = t % 7 != 2;
        d.tick();
        check(d.grants().size() <= 1, "more than one R beat on a port");
        for (auto g : d.grants()) {
            check(t % 7 != 2 && g.id == 7 && g.index == returned &&
                  g.request == first + returned && g.address == 224 + 32*returned &&
                  g.burst_last == (returned+1 == count) && g.bytes == 32, "bad burst order");
            if (!returned) check(g.ready == 8, "missing cold row or registered latency");
            else if (g.address % 256 == 0) {
                check(g.command > prev_command && g.ready == g.command +
                      d.config().row_penalty[g.hit] + d.config().route_penalty[g.distance],
                      "new stripe bypassed arbitration or repeated AR latency");
            } else check(g.command == prev_command, "duplicate stripe command");
            prev_command = g.command;
            check(d.pop_read_completion(g.request).vector.payload == pattern(returned).payload,
                  "read data changed under backpressure");
            ++returned;
        }
    }
    check(returned == count && d.drained() && d.available() == d.config().request_queue_depth,
          "missing RLAST or leaked credits");
}

void write_response() {
    auto cfg = deterministic();
    cfg.request_queue_depth = 3;
    Ddr4Model d(cfg);
    d.ready(0).b = false;
    const auto first = d.request_write_burst(224, 1, {5, 3},
        {pattern(1), pattern(2), pattern(3)});
    for (unsigned t = 0; t < 64; ++t) d.tick();
    check(d.write_bytes_transferred() == 96 && !d.idle() && d.available() == 2,
          "WLAST released pending B credit");
    for (unsigned i = 0; i < 3; ++i)
        check(!d.write_completion_ready(first+i) && d.read_vector(224+32*i).payload == pattern(1+i).payload,
              "missing W or B before ready");
    reject([&] { d.request_write_burst(0, 1, {5, 1}, {pattern(8)}); });
    d.ready(0).b = true;
    d.tick();
    check(d.pop_write_completion(first+2).address == 288 && d.drained() && d.available() == 3,
          "expected exactly one B on the tail");
}

void shared_calendar() {
    // Drive all wired D and I readers through the actual 51.2 GB/s bank
    // scheduler. Each burst crosses stripes; channel 1 refreshes mid-flight.
    const auto cfg = deterministic();
    Ddr4Model d(cfg);
    constexpr std::size_t ports = DdrBankTiming::ports;
    constexpr unsigned beats = 12;
    std::array<Ddr4Model::RequestId, ports> first{};
    std::array<unsigned, ports> returned{};
    const auto refresh = cfg.refresh_interval / 2;
    while (d.cycle() < refresh - 20) d.tick();
    for (unsigned p = 0; p < ports; ++p) {
        const auto address = p * 16384u;
        for (unsigned i = 0; i < beats; ++i)
            d.initialize_vector(address + 32*i, pattern(p*beats+i));
        first[p] = d.request_read_burst(address, 2*p, {3, beats});
    }
    check(d.available() == cfg.request_queue_depth - ports*beats, "wrong shared I/D capacity");
    bool d_served = false, i_served = false, progress_during_refresh = false;
    for (unsigned elapsed = 0; elapsed < 1000 && !d.drained(); ++elapsed) {
        const auto cycle = d.cycle();
        const bool refreshing = cycle + 1 >= refresh && cycle + 1 < refresh + cfg.refresh_cycles;
        d.ready(0).r = elapsed >= 35;
        d.tick();
        std::array<unsigned, 2> used{};
        std::array<bool, ports> served{};
        for (const auto& g : d.grants()) {
            const auto p = g.port;
            check(p < ports && !served[p] && (p || elapsed >= 35),
                  "R port served twice, blocked or unbound");
            served[p] = true;
            d_served |= p < 16;
            i_served |= p >= 16;
            progress_during_refresh |= refreshing && g.channel == 0;
            const auto i = returned[p]++;
            check(g.request == first[p]+i && g.index == i && g.bytes == 32 &&
                  g.burst_last == (i+1 == beats) && g.id == 3,
                  "I/D sequence or tag mismatch");
            check(d.pop_read_completion(g.request).vector.payload == pattern(p*beats+i).payload,
                  "I/D payload mismatch");
            ++used[g.channel];
        }
        // 8 whole beats per channel per 5 cycles, with channel 1 shifted by 2.
        constexpr unsigned grants[2][5]{{1,2,1,2,2}, {1,2,2,1,2}};
        check(used[0] <= grants[0][cycle%5] &&
              used[1] <= (refreshing ? 0 : grants[1][cycle%5]),
              "shared channel budget or refresh violated");
    }
    for (auto n : returned) check(n == beats, "starved D or I port");
    check(d_served && i_served && progress_during_refresh && d.refresh_counts()[1] == 1 &&
          d.drained() && d.read_bytes_transferred() == ports*beats*32,
          "refresh stalled the other channel or leaked credit");
}

void dma_split() {
    Ddr4Model d(deterministic());
    C2cDmaEngine dma(d);
    constexpr unsigned n = 33;
    check(dma.fifo_depth_vectors() == 16 && dma.tx_free(0) == 16, "unexpected target FIFO");
    dma.issue(C2cDmaInstruction::Store(4064, n));
    unsigned sent = 0;
    for (unsigned t = 0; t < 512 && !dma.drained(); ++t) {
        if (sent < n && dma.can_send()) dma.send(pattern(sent++));
        dma.tick();
        d.tick();
    }
    check(sent == n && dma.counters().aw == 3 && dma.counters().b == 3 && dma.drained(),
          "expected 1+16+16 AW split and three responses");
    dma.issue(C2cDmaInstruction::Load(4064, n));
    unsigned received = 0;
    for (unsigned t = 0; t < 512 && !dma.drained(); ++t) {
        dma.tick();
        d.tick();
        if (dma.receive_ready()) check(dma.pop_received().payload == pattern(received++).payload,
                                       "bad DMA split data");
    }
    check(received == n && dma.counters().ar == 3 && dma.counters().peak_rx <= 16 &&
          dma.drained() && d.drained(), "bad AR split or credits");
}
}

int main() try {
    admission();
    stripes_and_data();
    write_response();
    shared_calendar();
    dma_split();
    std::cout << "AXI burst admission, stripes, R/B and DMA split PASS\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
