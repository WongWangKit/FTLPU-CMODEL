#include "ftlpu/c2c/axi_profile.hpp"
#include "ftlpu/c2c/dma.hpp"
#include "ftlpu/c2c/slice.hpp"

#include <array>
#include <cstdint>
#include <iostream>
#include <stdexcept>

namespace {
using namespace ftlpu;

void check(bool ok, const char* message)
{
    if (!ok) throw std::runtime_error(message);
}

// Fixed comparison fixture, independent of the target's default DDR budget.
// One D port, FIFO 16, zero-based DMA edge then DDR edge, one RX pop per tick.
Ddr4Config comparison_config()
{
    Ddr4Config cfg;
    cfg.lpu_clock_hz = 500'000'000;
    cfg.peak_bandwidth_bytes_per_second = 51'200'000'000;
    cfg.request_queue_depth = 256;
    cfg.read_latency_cycles = 35;
    cfg.write_latency_cycles = 25;
    cfg.read_latency_jitter_cycles = cfg.write_latency_jitter_cycles = 0;
    return cfg;
}

C2cVector pattern(std::size_t i)
{
    C2cVector v{};
    for (auto& tile : v.payload)
        for (auto& byte : tile) byte = static_cast<std::uint8_t>(++i);
    return v;
}

#if FTLPU_DETAILED_DMA
void dormant_dma() {
    Ddr4Model ddr(comparison_config());
    C2cDmaEngine dma(ddr, 16, 1, 0);
    for (unsigned i = 0; i < 100; ++i) {
        dma.tick_events();
        ddr.tick_events();
        check(dma.drained() && dma.cycle() == i + 1, "dormant DMA clock");
    }
    check(dma.quiet_cycles() == 100, "dormant edge count");
    dma.send(pattern(8));
    check(!dma.drained() && !dma.awaiting_response(), "TX did not wake dormant DMA");
    dma.reset();
    dma.tick_events();
    dma.issue(C2cDmaInstruction::Load(4096, 1));
    check(!dma.idle() && !dma.awaiting_response(), "descriptor did not wake dormant DMA");
    dma.reset();
    dma.tick_events();
    dma.enable_cycle_trace(true);
    check(!dma.awaiting_response(), "trace request did not wake dormant DMA");
}
#endif

void shared_replay() {
    struct Source {
        unsigned index{};
        bool receive_ready(std::size_t) const { return index < 23; }
        C2cVector pop_received(std::size_t) {
            auto v = pattern(index);
            v.vector_tag = ++index;
            return v;
        }
    } source;
    C2cRxSlice rx({0, StreamDirection::West}, "ring", true);
    rx.issue(C2cInstruction::Receive(0, Hemisphere::East, 0, 0, false, 0, 23));
    StreamRegisterFabric fabric(1, true);
    const auto stream = StreamId::West(0);
    std::vector<unsigned> accepted;
    for (unsigned t = 0; t < 40 + hw::kTileRows; ++t) {
        fabric.begin_cycle();
        rx.evaluate_shared(fabric, source, 1, [t](const auto&) { return t % 5 != 2; },
            [&](const auto& n) {
                accepted.push_back(t);
                check(n.vector_tag == accepted.size(), "RX tag order");
            });
        fabric.commit_cycle();
        for (unsigned tile = 0; tile < hw::kTileRows; ++tile) {
            unsigned tag = 0;
            for (unsigned i = 0; i < accepted.size(); ++i)
                if (t == accepted[i] + 1 + tile) tag = i + 1;
            check(fabric.segment_valid(0, tile, stream) == bool(tag), "RX bubble or tile slip");
            if (!tag) continue;
            const auto expected = pattern(tag - 1);
            for (unsigned l = 0; l < hw::kLanesPerTile; ++l) {
                const auto& cell = fabric.cell(0, tile, l, stream);
                check(cell.transport && cell.vector_tag == tag && cell.data == expected.payload[tile][l],
                      "RX tile payload or ownership");
            }
        }
    }
    check(rx.idle() && accepted.size() == 23 && rx.completed_instruction_count(0) == 1, "RX drain");
}

void contiguous_load(std::size_t count)
{
    const auto cfg = comparison_config();
    Ddr4Model ddr(cfg);
    C2cDmaEngine dma(ddr, 16, 1, 0);
    for (std::size_t i = 0; i < count; ++i)
        ddr.initialize_vector(4096 + i * hw::kPhysicalVectorBytes, pattern(i));
    dma.issue(C2cDmaInstruction::Load(4096, count));
    std::size_t received = 0, first = 0, last = 0;
    for (std::size_t tick = 0; tick < 5000 && received < count; ++tick) {
        dma.tick();
        ddr.tick();
        if (!dma.receive_ready()) continue;
        if (!received) first = tick;
        last = tick;
        const auto v = dma.pop_received();
        check(v.payload == pattern(received).payload && v.vector_tag == received,
            "DMA dropped, reordered or corrupted a vector");
        ++received;
    }
    std::cout << "mode=" << (AxiProfile::distributed ? "detailed" : "baseline")
              << " bytes=" << hw::kPhysicalVectorBytes << " count=" << count
              << " first_tick_index=" << first << " last_tick_index=" << last
              << " received=" << received << '\n';
    check(received == count && dma.drained() && ddr.drained() &&
          ddr.read_bytes_transferred() == count * hw::kPhysicalVectorBytes,
          "contiguous DMA did not drain exactly once");
    check(first >= cfg.read_latency_cycles && last >= first + count - 1,
          "read latency or single-port RX limit violated");
    // Archived main@005569e measurements apply only to these two baseline
    // geometries. AXI burst service, row timing and credits can move the edges.
    if constexpr (!hw::config::kDdrBankTiming && !AxiProfile::distributed && hw::kPhysicalVectorBytes == 32 &&
                  hw::kC2cBytesPerStreamPerCycle == 32)
        check(first == 36 && last == (count == 1 ? 36 : 162), "LPU32 baseline timing changed");
    if constexpr (!hw::config::kDdrBankTiming && !AxiProfile::distributed && hw::kPhysicalVectorBytes == 320 &&
                  hw::kC2cBytesPerStreamPerCycle == 320)
        check(first == 39 && last == (count == 1 ? 39 : 314), "MAX baseline timing changed");
}

// Issue isolated, single-vector transactions. Observe RX availability and
// store completion separately so a changed R delay cannot mask an ignored B seed.
std::array<std::size_t, 16> response_ticks(Ddr4Config cfg, bool write)
{
    Ddr4Model ddr(cfg);
    C2cDmaEngine dma(ddr, 16, 1, 0);
    std::array<std::size_t, 16> ticks{};
    for (std::size_t i = 0; i < ticks.size(); ++i) {
        const auto address = 4096 + i * hw::kPhysicalVectorBytes;
        const auto expected = pattern(i);
        if (write) {
            dma.issue(C2cDmaInstruction::Store(address));
            dma.send(expected);
        } else {
            ddr.initialize_vector(address, expected);
            dma.issue(C2cDmaInstruction::Load(address));
        }
        do {
            check(++ticks[i] < 5000, "single DMA request timed out");
            dma.tick();
            ddr.tick();
        } while (write ? !dma.idle() : !dma.receive_ready());
        const auto actual = write ? ddr.read_vector(address) : dma.pop_received();
        check(actual.payload == expected.payload && dma.drained() && ddr.drained(),
            "completion preceded the actual data transfer");
    }
    return ticks;
}

void seed_replay(bool write)
{
    auto original = comparison_config();
    auto changed = original;
    changed.latency_random_seed ^= 1;
    check(response_ticks(original, write) == response_ticks(changed, write),
          "seed affected a zero-jitter transfer");
    original.read_latency_jitter_cycles = changed.read_latency_jitter_cycles = 15;
    original.write_latency_jitter_cycles = changed.write_latency_jitter_cycles = 10;
    const auto trace = response_ticks(original, write);
    check(trace == response_ticks(original, write), "same seed did not replay the DMA trace");
    check(trace != response_ticks(changed, write),
          write ? "write response ignored seed" : "read response ignored seed");
}
} // namespace

int main() try {
#if FTLPU_DETAILED_DMA
    dormant_dma();
#endif
    shared_replay();
    contiguous_load(1);
    contiguous_load(64);
    seed_replay(false);
    seed_replay(true);
    std::cout << "DMA read and write seed replay passed\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << "dma_timing_test failed: " << error.what() << '\n';
    return 1;
}
