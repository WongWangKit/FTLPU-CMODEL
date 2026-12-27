#include "ftlpu/system/c2c_dma_system.hpp"

#include <algorithm>
#include <iostream>
#include <memory>
#include <stdexcept>

using namespace ftlpu;

namespace {
constexpr unsigned vectors = 65;
constexpr auto side = Hemisphere::East;
constexpr auto page_pitch = 256 * hw::kPhysicalVectorBytes;

void require(bool valid, const char* message) {
    if (!valid) throw std::runtime_error(message);
}

template <class F>
void reject(F&& f, const char* message) {
    try { f(); } catch (const std::logic_error&) { return; }
    throw std::runtime_error(message);
}

C2cVector payload(unsigned expert, unsigned i) {
    C2cVector v{};
    for (unsigned t = 0; t < hw::kTileRows; ++t)
        for (unsigned l = 0; l < hw::kLanesPerTile; ++l)
            v.payload[t][l] = 1 + (expert*107 + i*13 + t*hw::kLanesPerTile + l) % 253;
    return v;
}

void check_binding() {
    const auto stream = ExpertWeightSegment{}.fabric_stream;
    require(stream == (AxiProfile::distributed ? 24 : 30) && expert_weight_port(stream) == 0,
            "wrong default expert load binding");
    auto table = make_expert_weight_table(1, {{0, 1}}, {{0, 1, 0, 16, 0, 10, 30}});
    if constexpr (AxiProfile::distributed) {
        require(expert_weight_port(18) == 6 && expert_weight_port(19) == 7,
                "non-contiguous D port binding lost");
        try {
            validate_expert_weight_table(table);
        } catch (const std::invalid_argument&) {
            return;
        }
        throw std::runtime_error("expert load accepted Peer-only SR30");
    } else {
        validate_expert_weight_table(table);
    }
}
} // namespace

int main() try {
    check_binding();
    SystemHardwareConfiguration cfg;
    cfg.routing.enabled = true;
    auto system = std::make_unique<C2cDmaSystem>(
        Ddr4Config{}, hw::config::kDmaFifoDepthVectors, cfg);
    auto& weights = system->chip().expert_weights();
    auto& ddr = system->ddr4();
    auto table = make_expert_weight_table(1, {{0, 1}, {1, 1}},
        {{0, vectors, 0, 16, 0, 10}, {page_pitch, vectors, 0, 16, 0, 10}});
    validate_expert_weight_table(table);
    for (unsigned e = 0; e < 2; ++e)
        for (unsigned i = 0; i < vectors; ++i)
            ddr.initialize_vector(e*page_pitch + i*hw::kPhysicalVectorBytes, payload(e, i));
    weights.set_double_buffered(true);
    weights.configure(&table);
    std::size_t peak = 0;
    auto step = [&] {
        require(system->cycle() < 20000, "expert weight transfer timed out");
        system->tick();
        peak = std::max(peak, weights.pending_vectors());
        require(peak <= ExpertWeightBufferLoader::wave_limit, "RX credits exceeded");
    };
    auto verify = [&](unsigned expert) {
        for (unsigned i = 0; i < vectors; ++i) {
            const auto expected = payload(expert, i);
            for (unsigned t = 0; t < hw::kTileRows; ++t)
                for (unsigned l = 0; l < hw::kLanesPerTile; ++l)
                    require(system->chip().read_mem_sram_lane_byte(side, 16, expert, t, 10+i, l)
                        == expected.payload[t][l], "wrong bank, stale data or early release");
        }
    };

    ExpertTaskContext a{}, b{};
    a.identity = {1, 1, 1};
    a.more = true; // A second block for the same expert uses the retained page.
    b.identity = {1, 1, 3};
    b.expert_id = 1;
    weights.start(a);
    reject([&] { weights.release_task(a.identity); }, "released an incomplete page");
    while (!weights.transfer_started(a.identity)) step();
    if constexpr (AxiProfile::distributed) {
        auto rx = C2cInstruction::Receive(0, side, 16, 0, true, 10, vectors, 1, kExpertWeightStream);
        reject([&] { weights.validate_receiver(rx, 1); }, "accepted another RX sync tag");
        rx.sync_tag = ExpertWeightLoader::sync_tag;
        reject([&] { weights.validate_receiver(rx, 2); }, "accepted a later vector out of order");
        weights.validate_receiver(rx, 1);
    }
    while (!weights.ready(a.identity)) step();
    require(weights.statistics().committed_vectors == vectors, "A visible before tile commit");
    verify(0);
    const auto t_a = system->cycle();
    auto stale = b;
    ++stale.identity.generation;
    reject([&] { weights.prefetch(stale); }, "cross-generation expert prefetch");
    reject([&] { weights.start(b); }, "overwrote a live expert lease");
    reject([&] { weights.release_task(b.identity); }, "wrong reader released expert weights");
    require(weights.ready(a.identity), "conflicting request lost the current page");
    weights.prefetch(b);
    weights.release_task(a.identity);
    ++a.identity.task_id;
    a.more = false;
    weights.start(a);
    require(weights.ready(a.identity) && weights.statistics().residency_hits == 1,
            "lost A residency");
    while (weights.statistics().committed_vectors < 2*vectors) step();
    verify(0);
    weights.release_task(a.identity);
    weights.start(b);
    while (!weights.ready(b.identity)) step();
    require(weights.buffer_for(b.identity) == 1 && weights.statistics().prefetch_hits == 1,
            "B prefetch did not switch slots");
    verify(1);
    weights.release_task(b.identity);
    while (!weights.idle()) step();
    require(ddr.read_bytes_transferred() == 2*vectors*hw::kPhysicalVectorBytes &&
            weights.statistics().dma_segments == 2, "unexpected refetch");
    require(AxiProfile::distributed && pins::d_waves > 1 ? peak > 1 : peak == 1,
            "expert load wave policy mismatch");
    std::cout << "expert SR=" << kExpertWeightStream << " peak_waves=" << peak
              << " A_ready=" << t_a << " released=" << system->cycle()
              << " committed=" << weights.statistics().committed_vectors
              << " read_bytes=" << ddr.read_bytes_transferred() << '\n';
    return 0;
} catch (const std::exception& error) {
    std::cerr << "expert prefetch failed: " << error.what() << '\n';
    return 1;
}
