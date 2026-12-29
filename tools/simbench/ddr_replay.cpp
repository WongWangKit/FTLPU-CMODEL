// Compile the same translation unit against the original and candidate
// headers. Compare stdout byte-for-byte. See README.md for build flags.
#include "ftlpu/c2c/ddr4.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <optional>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
using namespace ftlpu;

template<class... T>
void log(T... values) {
    ((std::cout << values << ' '), ...);
    std::cout << '\n';
}

void vector_bytes(const C2cVector& value) {
    constexpr char digits[] = "0123456789abcdef";
    std::cout << value.vector_tag << ' ';
    for (const auto& tile : value.payload)
        for (const auto b : tile)
            std::cout << digits[b >> 4] << digits[b & 15];
    std::cout << '\n';
}

struct Outstanding {
    Ddr4Model::RequestId id;
    bool write;
};

// Concentrate requests at boundaries and on overlapping partial words. A
// read racing a write must see the bytes present on each service edge.
constexpr std::array<std::uint64_t, 16> origins{
    0, 1, 248, 255, 256, 504, 4091, 4095, 4096, 8190, 16379, 16384,
    262143, 262144, 524288, 0x100000000ULL - 128};

void run(Ddr4Model& m, unsigned trial) {
    std::mt19937 random(0x5e811e4u + trial);
    auto bit = [&] { return random() % 4 != 0; };
    auto vector = [&] {
        C2cVector v{};
        v.vector_tag = random();
        for (auto& tile : v.payload)
            for (auto& b : tile) b = static_cast<std::uint8_t>(random());
        return v;
    };
    Ddr4Config c{};
    c.bank_timing = trial % 3 != 0;
    c.request_queue_depth = std::array<unsigned, 4>{1, 7, 51, 257}[trial % 4];
    c.beat_bytes = std::min<std::size_t>(hw::kPhysicalVectorBytes,
        std::array<unsigned, 5>{1, 7, 32, 101, 320}[trial % 5]);
    c.transfer_channels = 1 + random() % DdrBankTiming::ports;
    c.peak_bandwidth_bytes_per_second = c.lpu_clock_hz * (65 + random() % 1024) + 300000001;
    c.refresh_interval = 23 + random() % 100;
    c.refresh_cycles = trial % 11;
    c.turn_cycles = trial % 4;
    c.command_age_limit = 1 + trial;
    c.read_latency_cycles = (trial % 2) ? 100 : 0;
    c.write_latency_cycles = trial * 3;
    c.latency_random_seed = random();
    c.read_latency_jitter_cycles = c.write_latency_jitter_cycles = trial % 2 ? 11 : 0;
    if (trial >= 24) {
        // Reads on the wheel boundary and over multiple rotations. Keep
        // jitter, simultaneous write traffic and resets in the replay.
        c.bank_timing = true;
        c.read_latency_cycles = std::array<unsigned,4>{255,256,257,1030}[trial%4];
        c.request_queue_depth = 256;
    }
    m.configure(c);
    log('T', trial, m.cycle(), hw::kPhysicalVectorBytes, c.bank_timing, c.request_queue_depth);
    for (const auto addr : origins) m.initialize_vector(addr, vector());
    std::vector<Outstanding> pending;
    for (int tick = 0; tick < 120000; ++tick) {
        if (tick == 350 && trial % 4 == 2) {
            m.reset_execution_state();
            pending.clear();
            log('X', tick);
        }
        const bool feeding = tick < 1200;
        for (unsigned p = 0; p < DdrBankTiming::ports; ++p)
            m.ready(p) = feeding ? Ddr4Model::Ready{bit(),bit(),bit(),bit(),bit()} : Ddr4Model::Ready{};
        if (feeding) {
            if (tick % 39 == 0) m.initialize_vector(origins[random() % origins.size()], vector());
            for (int i = 0; i < 7; ++i) {
                const bool write = random() % 5 < 2;
                std::optional<std::size_t> lane;
                if (bit()) lane = 2 * (random() % DdrBankTiming::ports) + write;
                if (!(lane ? m.can_accept_request(*lane) : m.can_accept_request())) continue;
                const auto addr = origins[random() % origins.size()] + random() % 7;
                const auto id = write ? m.request_write(addr, vector(), lane) : m.request_read(addr, lane);
                pending.push_back({id, write});
                log('A', m.cycle(), id, write, addr, lane.value_or(SIZE_MAX));
            }
        }
        m.tick();
        log('E', m.cycle(), m.idle(), m.drained(), m.can_accept_request(),
            m.read_bytes_transferred(), m.write_bytes_transferred(),
            m.refresh_counts()[0], m.refresh_counts()[1]);
        if (const auto& last = m.last_beat())
            log('L', last->id, last->write, last->address, last->byte_count);
        for (const auto& g : m.grants())
            log('G', g.request, g.address, g.issue, g.command, g.ready,
                g.service, g.port, g.channel, g.bank, g.bytes, g.hit, g.distance, g.write, g.tail);
        std::erase_if(pending, [&](Outstanding o) {
            if (!(o.write ? m.write_completion_ready(o.id) : m.read_completion_ready(o.id)))
                return false;
            log('C', o.id);
            if (feeding && !bit()) return false;
            if (o.write) {
                const auto v = m.pop_write_completion(o.id);
                log('W', v.id, v.address);
            } else {
                const auto v = m.pop_read_completion(o.id);
                log('R', v.id, v.address);
                vector_bytes(v.vector);
            }
            return true;
        });
        if (!feeding && pending.empty() && m.drained()) {
            for (const auto addr : origins) vector_bytes(m.read_vector(addr));
            return;
        }
    }
    throw std::runtime_error("DDR replay failed to drain");
}
} // namespace

int main() {
    std::ios_base::sync_with_stdio(false);
    Ddr4Model d;
    for (unsigned i=0; i<32; ++i) run(d, i);
    return 0;
}
