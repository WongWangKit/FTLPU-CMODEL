#include "ftlpu/c2c/axi_profile.hpp"
#include "ftlpu/c2c/slice.hpp"
#include "ftlpu/icu/instruction.hpp"
#include "ftlpu/icu/location.hpp"
#include "ftlpu/system/dual_chip_c2c_system.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace ftlpu;

void require(bool condition, const char* message)
{
    if (!condition) {
        throw std::runtime_error(message);
    }
}

C2cVector make_vector(std::uint8_t base, std::uint64_t tag)
{
    auto vector = C2cVector {};
    vector.vector_tag = tag;
    for (std::size_t tile = 0; tile < hw::kTileRows; ++tile) {
        for (std::size_t lane = 0; lane < hw::kLanesPerTile; ++lane) {
            vector.payload[tile][lane] = static_cast<std::uint8_t>(
                base + tile * hw::kLanesPerTile + lane);
        }
    }
    return vector;
}

class VectorTransport {
public:
    bool can_send() const noexcept { return true; }
    void send(C2cVector vector) { sent.push_back(std::move(vector)); }
    bool receive_ready() const noexcept { return !received.empty(); }
    C2cVector pop_received()
    {
        auto vector = std::move(received.front());
        received.pop_front();
        return vector;
    }

    std::deque<C2cVector> received{};
    std::vector<C2cVector> sent{};
};

void test_indexed_round_trip()
{
    struct Loopback : VectorTransport {
        bool accept{true};
        bool can_send() const noexcept { return accept; }
        bool receive_ready(std::size_t stream) const {
            return stream == 0 && !received.empty();
        }
        C2cVector pop_received(std::size_t) {
            return VectorTransport::pop_received();
        }
    } wire;
    auto fabric = StreamRegisterFabric(1);
    auto rx = C2cRxSlice({0, StreamDirection::West}, "loop RX", true);
    auto tx = C2cTxSlice({0, StreamDirection::West}, "loop TX", true);
    constexpr std::size_t count = 2 * hw::kTileRows + 3;
    for (int trial = 0; trial < 2; ++trial) {
        fabric.reset();
        rx.reset();
        tx.reset();
        wire.sent.clear();
        wire.received.clear();
        std::vector<std::size_t> received_at;
        for (std::size_t v = 0; v < count; ++v)
            wire.received.push_back(make_vector(static_cast<std::uint8_t>(v), 200+v));
        rx.issue(C2cInstruction::Receive(0, Hemisphere::East, 1, 0, true, 3, count, 2, 3));
        tx.issue(C2cInstruction::Send(0, count, 3));

        const auto latency = hw::kTileRows + 1;
        std::size_t last = 0;
        for (std::size_t cycle = 0; cycle < 5 * count + latency; ++cycle) {
            fabric.begin_cycle();
            rx.evaluate_shared(fabric, wire, 1,
                [&](const auto&) { return !trial || cycle % 3 != 1; },
                [&](const C2cReceiveNotification& event) {
                    require(event.consumer.base_row == 3 + 2*received_at.size()
                         && event.vector_tag == 200 + received_at.size(),
                        "indexed RX lost vector identity");
                    received_at.push_back(cycle);
                    last = cycle + latency;
                });
            wire.accept = received_at.size() != count || cycle < last || cycle >= last+2;
            tx.evaluate(fabric, wire);
            fabric.commit_cycle();
            const auto ready = static_cast<std::size_t>(std::count_if(
                received_at.begin(), received_at.end(),
                [&](auto start) { return cycle >= start + latency; }));
            require(wire.sent.size() == ready - static_cast<std::size_t>(!wire.accept),
                "indexed TX emitted on wrong cycle");
            if (received_at.size() == count) {
                require(rx.idle() == (cycle >= last), "RX lost final tile");
                require(tx.idle() == (cycle >= last+2), "TX backpressure not retained");
                if (cycle >= last+2) break;
            }
        }
        require(wire.sent.size() == count && rx.completed_instruction_count(0) == 1,
            "indexed round trip did not drain");
        for (std::size_t i = 0; i < count; ++i)
            require(wire.sent[i].payload == make_vector(static_cast<std::uint8_t>(i), 0).payload
                    && wire.sent[i].vector_tag == 200+i, "indexed vector changed");
    }
}

void test_rx_diagonal_pipeline_accepts_one_vector_per_cycle()
{
    constexpr auto kColumn = 0U;
    constexpr auto kStream = 5U;
    constexpr auto kVectorCount = std::size_t {4};
    auto fabric = StreamRegisterFabric(1);
    auto rx = C2cRxSlice(
        C2cStreamPortMap::OutputEndpoint {
            kColumn, StreamDirection::West});
    auto transport = VectorTransport {};

    for (std::size_t vector = 0; vector < kVectorCount; ++vector) {
        transport.received.push_back(make_vector(
            static_cast<std::uint8_t>(vector * 0x20), vector));
        rx.issue(C2cInstruction::Receive(
            kStream, Hemisphere::East, 0));
    }

    for (std::size_t cycle = 0; cycle < kVectorCount; ++cycle) {
        fabric.begin_cycle();
        rx.evaluate(fabric, transport);
        fabric.commit_cycle();

        require(
            transport.received.size() == kVectorCount - cycle - 1,
            "C2C RX did not accept one complete 32-byte vector per cycle");
        for (std::size_t tile = 0; tile < hw::kTileRows; ++tile) {
            const auto valid = tile <= cycle;
            require(
                fabric.segment_valid(
                    kColumn, tile, StreamId::West(kStream)) == valid,
                "C2C RX diagonal pipeline produced an invalid tile pattern");
            if (!valid) continue;

            const auto source_vector = cycle - tile;
            const auto segment = fabric.segment(
                kColumn, tile, StreamId::West(kStream));
            for (std::size_t lane = 0; lane < hw::kLanesPerTile; ++lane) {
                const auto expected = static_cast<std::uint8_t>(
                    source_vector * 0x20
                    + tile * hw::kLanesPerTile + lane);
                require(
                    segment[lane].data == expected
                        && segment[lane].vector_tag == source_vector,
                    "C2C RX diagonal pipeline selected the wrong vector");
            }
        }
    }
}

void test_tx_diagonal_pipeline_emits_one_vector_per_cycle()
{
    constexpr auto kColumn = 0U;
    constexpr auto kStream = 7U;
    constexpr auto kVectorCount = std::size_t {4};
    auto fabric = StreamRegisterFabric(1);
    auto tx = C2cTxSlice(
        C2cStreamPortMap::InputEndpoint {
            kColumn, StreamDirection::East});
    auto transport = VectorTransport {};

    for (std::size_t vector = 0; vector < kVectorCount; ++vector) {
        tx.issue(C2cInstruction::Send(kStream));
    }

    for (std::size_t cycle = 0;
         cycle < kVectorCount + hw::kTileRows - 1;
         ++cycle) {
        for (std::size_t tile = 0; tile < hw::kTileRows; ++tile) {
            if (cycle < tile || cycle - tile >= kVectorCount) continue;
            const auto source_vector = cycle - tile;
            for (std::size_t lane = 0; lane < hw::kLanesPerTile; ++lane) {
                fabric.initialize_cell(
                    kColumn,
                    tile,
                    lane,
                    StreamId::East(kStream),
                    StreamCell::Valid(
                        static_cast<std::uint8_t>(
                            source_vector * 0x20
                            + tile * hw::kLanesPerTile + lane),
                        lane + 1 == hw::kLanesPerTile,
                        source_vector));
            }
        }

        fabric.begin_cycle();
        tx.evaluate(fabric, transport);
        fabric.commit_cycle();

        const auto expected_completed = cycle + 1 < hw::kTileRows
            ? 0
            : std::min(
                kVectorCount,
                cycle - hw::kTileRows + 2);
        require(
            transport.sent.size() == expected_completed,
            "C2C TX did not emit one complete 32-byte vector per cycle");
    }

    require(tx.idle(), "C2C TX diagonal pipeline did not drain");
    for (std::size_t vector = 0; vector < kVectorCount; ++vector) {
        const auto expected = make_vector(
            static_cast<std::uint8_t>(vector * 0x20), vector);
        require(
            transport.sent[vector].payload == expected.payload
                && transport.sent[vector].vector_tag == vector,
            "C2C TX diagonal pipeline assembled the wrong vector");
    }
}

void test_link_credit_and_serialization()
{
    auto link = C2cLink(C2cLinkConfig {8, 2, 1, 0});
    auto vector = C2cVector {};
    for (std::size_t tile = 0; tile < hw::kTileRows; ++tile) {
        for (std::size_t lane = 0; lane < hw::kLanesPerTile; ++lane) {
            vector.payload[tile][lane] = static_cast<std::uint8_t>(
                tile * hw::kLanesPerTile + lane);
        }
    }

    link.send(vector);
    require(!link.can_send(), "C2C accepted a second vector without credit");
    for (std::size_t cycle = 0; cycle + 1 < (hw::kPhysicalVectorBytes + 7)/8 + 2; ++cycle) {
        link.tick();
        require(!link.receive_ready(), "C2C vector arrived before serialization and flight completed");
    }
    link.tick();
    require(link.receive_ready(), "C2C vector did not reach the RX FIFO");
    const auto received = link.pop_received();
    require(received.payload == vector.payload, "C2C link changed vector payload bytes");
    require(link.can_send(), "C2C RX pop did not return link credit");
}

#if FTLPU_DETAILED_DMA
void test_peer_drain_includes_both_links_and_credits()
{
    auto dual = std::make_unique<DualChipC2cSystem>(
        C2cLinkConfig{hw::kPhysicalVectorBytes, 2, 1, 1});
    auto& out = dual->link_0_to_1(Hemisphere::East, 1);
    auto& back = dual->link_1_to_0(Hemisphere::West, 1);
    auto check_drain = [&](bool expected) {
        for (unsigned side = 0; side < 2; ++side) {
            auto& system = dual->system(side);
            require(system.can_load_program() == expected &&
                    system.chip().common_transport_resources_drained() == expected,
                    "Peer flight, unread data or credit crossed a program boundary");
            require(!system.ddr4().bytes_transferred(), "Peer used local DDR bandwidth");
        }
    };
    check_drain(true);
    out.send(make_vector(7, 4));
    back.send(make_vector(97, 5));
    for (int t = 0; t < 3; ++t) {
        check_drain(false);
        require(!out.can_send() && !back.can_send() && !out.receive_ready() &&
                !back.receive_ready(), "Peer credit or data became visible too soon");
        dual->tick();
    }
    require(out.receive_ready() && back.receive_ready(), "bidirectional Peer did not deliver");
    check_drain(false);
    require(out.pop_received().payload == make_vector(7, 4).payload, "P1 return mismatch");
    dual->tick();
    require(out.can_send() && !back.can_send(), "opposite Peer credits were coupled");
    check_drain(false);
    require(back.pop_received().payload == make_vector(97, 5).payload, "P1 reverse mismatch");
    check_drain(false);
    dual->tick();
    check_drain(true);
}

void test_peer_dispatch_rejects_bad_routes()
{
    constexpr auto east = Hemisphere::East;
    for (unsigned lane : {6u, 7u}) {
        auto dual = std::make_unique<DualChipC2cSystem>();
        auto& icu = dual->chip(0).icu();
        bool rejected = false;
        try {
            icu.enqueue_c2c_receive(east, lane, east, 0, 0, false, 0, 1, 1, 24 + lane);
            dual->tick();
        } catch (const std::invalid_argument& e) {
            rejected = std::string(e.what()).find("native Peer") != std::string::npos;
        }
        require(rejected, "legacy D6/D7 route was mapped onto Peer");
    }
    auto dual = std::make_unique<DualChipC2cSystem>();
    auto& icu = dual->chip(0).icu();
    const auto packet = C2cIcuPacketCodec::encode(C2cTxIcuInstruction::Send(
        east, 0, AxiProfile::peer_sr(0), 1, 42, C2cMemNotifyRoute::Mem(east, 16, 0)));
    bool rejected = false;
    try {
        icu.enqueue_c2c_tx_raw(east, packet);
    } catch (const std::invalid_argument& e) {
        rejected = std::string(e.what()).find("Peer TX") != std::string::npos;
    }
    require(rejected && !icu.c2c_tx_iq(east).imem_occupancy(),
            "unsupported synchronized Peer TX entered the queue");
}
#endif

void test_dual_chip_rx_notifies_mem_and_writes_sram()
{
    constexpr auto kStream = AxiProfile::distributed ? 1U : 5U;
    constexpr auto kFabric = AxiProfile::distributed ? AxiProfile::peer_sr(kStream) : kStream;
    constexpr auto kSourceSlice = hw::kMemSliceColumns - hw::kMemSlicesPerGroup;
    constexpr auto kTargetSlice = 16U;
    constexpr auto kSourceRow = 23U;
    constexpr auto kTargetRow = 41U;
    constexpr auto kTargetGroup =
        kTargetSlice / hw::kMemSlicesPerGroup;
    constexpr auto kRxToTargetNops =
        hw::kMemEastBoundaryStreamRegisterColumn
        - (kTargetGroup + 1) - 1;
    static_assert(kTargetGroup == 4);

    auto system = std::make_unique<DualChipC2cSystem>(C2cLinkConfig {
        hw::kPhysicalVectorBytes,
        0,
        2,
    });
    auto& source = system->chip(0);
    auto& destination = system->chip(1);

    for (std::size_t tile = 0; tile < hw::kTileRows; ++tile) {
        for (std::size_t lane = 0; lane < hw::kLanesPerTile; ++lane) {
            source.initialize_mem_sram_lane_byte(
                Hemisphere::East,
                kSourceSlice,
                tile,
                kSourceRow,
                lane,
                static_cast<std::uint8_t>(0x40 + tile * hw::kLanesPerTile + lane));
        }
    }

    const auto source_queue = InstructionControlUnit::mem_queue(
        Hemisphere::East, kSourceSlice);
    const auto target_queue = InstructionControlUnit::mem_queue(
        Hemisphere::West, kTargetSlice);

    source.icu().enqueue_mem(
        source_queue,
        MemInstruction::Read(kSourceRow, StreamId::East(kFabric)));
    source.icu().enqueue_c2c_send(Hemisphere::East, kStream, 1, kFabric);

    destination.icu().enqueue_c2c_receive(
        Hemisphere::West,
        kStream, Hemisphere::West, kTargetSlice, 0, true, 0, 1, 1, kFabric);
    destination.icu().enqueue_control(
        IcuLocation::Mem(Hemisphere::West, kTargetSlice),
        IcuControlInstruction::Sync());
    destination.icu().enqueue_mem_nop(
        target_queue,
        kRxToTargetNops);
    destination.icu().enqueue_mem(
        target_queue,
        MemInstruction::Write(kTargetRow, StreamId::West(kFabric)));

    bool observed_sync_wait = false;
    bool observed_sync_release = false;
    for (std::size_t cycle = 0; cycle < 16 + 2*hw::kTileRows; ++cycle) {
        system->tick();
        const auto action = destination.icu().mem_iq(target_queue).last_trace().action;
        observed_sync_wait = observed_sync_wait
            || action == IcuQueueAction::SyncWait;
        observed_sync_release = observed_sync_release
            || action == IcuQueueAction::SyncRelease;
    }

    require(observed_sync_wait, "destination MEM did not wait on C2C receive");
    require(observed_sync_release, "C2C receive did not notify destination MEM ICU");
#if FTLPU_DETAILED_DMA
    auto& sender = source.peer_endpoint(Hemisphere::East, kStream);
    auto& receiver = destination.peer_endpoint(Hemisphere::West, kStream);
#else
    auto& sender = source.c2c_endpoint(Hemisphere::East);
    auto& receiver = destination.c2c_endpoint(Hemisphere::West);
#endif
    require(sender.tx().idle(),
        "C2C TX did not finish all-tile gather");
    require(receiver.rx().idle(),
        "C2C RX did not finish all-tile replay");

    for (std::size_t tile = 0; tile < hw::kTileRows; ++tile) {
        for (std::size_t lane = 0; lane < hw::kLanesPerTile; ++lane) {
            const auto expected = static_cast<std::uint8_t>(
                0x40 + tile * hw::kLanesPerTile + lane);
            const auto actual = destination.read_mem_sram_lane_byte(
                Hemisphere::West,
                kTargetSlice,
                tile,
                kTargetRow,
                lane);
            if (actual != expected) {
                throw std::runtime_error(
                    "C2C RX -> SR -> MEM wrote an incorrect byte at tile "
                    + std::to_string(tile) + ", lane "
                    + std::to_string(lane));
            }
        }
    }
}

void test_dual_hemisphere_endpoints_transfer_in_parallel()
{
    constexpr auto kStream = AxiProfile::distributed ? 0U : 7U;
    constexpr auto kFabric = AxiProfile::distributed ? AxiProfile::peer_sr(kStream) : kStream;
    constexpr auto kSourceSlice = hw::kMemSliceColumns - hw::kMemSlicesPerGroup;
    constexpr auto kTargetSlice = 16U;
    constexpr auto kTargetGroup =
        kTargetSlice / hw::kMemSlicesPerGroup;
    constexpr auto kRxToTargetNops =
        hw::kMemEastBoundaryStreamRegisterColumn
        - (kTargetGroup + 1) - 1;
    constexpr std::array kSourceRows {51U, 52U};
    constexpr std::array kTargetRows {61U, 62U};

    auto system = std::make_unique<DualChipC2cSystem>(C2cLinkConfig {
        hw::kPhysicalVectorBytes,
        0,
        2,
    });
    auto& source = system->chip(0);
    auto& destination = system->chip(1);

    for (std::size_t source_index = 0; source_index < hw::kHemispheres;
         ++source_index) {
        const auto source_hemisphere =
            static_cast<Hemisphere>(source_index);
        const auto destination_hemisphere = source_hemisphere == Hemisphere::East
            ? Hemisphere::West
            : Hemisphere::East;

        for (std::size_t tile = 0; tile < hw::kTileRows; ++tile) {
            for (std::size_t lane = 0; lane < hw::kLanesPerTile; ++lane) {
                source.initialize_mem_sram_lane_byte(
                    source_hemisphere,
                    kSourceSlice,
                    tile,
                    kSourceRows[source_index],
                    lane,
                    static_cast<std::uint8_t>(
                        0x20 + source_index * 0x40 + tile * hw::kLanesPerTile + lane));
            }
        }

        const auto source_queue = InstructionControlUnit::mem_queue(
            source_hemisphere, kSourceSlice);
        const auto target_queue = InstructionControlUnit::mem_queue(
            destination_hemisphere, kTargetSlice);
        source.icu().enqueue_mem(
            source_queue,
            MemInstruction::Read(
                kSourceRows[source_index], StreamId::East(kFabric)));
        source.icu().enqueue_c2c_send(source_hemisphere, kStream, 1, kFabric);
        destination.icu().enqueue_c2c_receive(
            destination_hemisphere,
            kStream,
            destination_hemisphere,
            kTargetSlice, 0, true, 0, 1, 1, kFabric);
        destination.icu().enqueue_control(
            IcuLocation::Mem(destination_hemisphere, kTargetSlice),
            IcuControlInstruction::Sync());
        destination.icu().enqueue_mem_nop(target_queue, kRxToTargetNops);
        destination.icu().enqueue_mem(
            target_queue,
            MemInstruction::Write(
                kTargetRows[source_index], StreamId::West(kFabric)));
    }

    for (std::size_t cycle = 0; cycle < 16 + 2*hw::kTileRows; ++cycle) system->tick();

    for (std::size_t source_index = 0; source_index < hw::kHemispheres;
         ++source_index) {
        const auto destination_hemisphere = source_index == 0
            ? Hemisphere::West
            : Hemisphere::East;
        for (std::size_t tile = 0; tile < hw::kTileRows; ++tile) {
            for (std::size_t lane = 0; lane < hw::kLanesPerTile; ++lane) {
                const auto expected = static_cast<std::uint8_t>(
                    0x20 + source_index * 0x40 + tile * hw::kLanesPerTile + lane);
                require(
                    destination.read_mem_sram_lane_byte(
                        destination_hemisphere,
                        kTargetSlice,
                        tile,
                        kTargetRows[source_index],
                        lane) == expected,
                    "parallel C2C hemisphere transfer wrote an incorrect byte");
            }
        }
    }
}

} // namespace

int main()
try {
    test_indexed_round_trip();
    test_rx_diagonal_pipeline_accepts_one_vector_per_cycle();
    test_tx_diagonal_pipeline_emits_one_vector_per_cycle();
    test_link_credit_and_serialization();
#if FTLPU_DETAILED_DMA
    test_peer_drain_includes_both_links_and_credits();
    test_peer_dispatch_rejects_bad_routes();
#endif
    test_dual_chip_rx_notifies_mem_and_writes_sram();
    test_dual_hemisphere_endpoints_transfer_in_parallel();
    return 0;
} catch (const std::exception& error) {
    std::cerr << "c2c_test failed: " << error.what() << '\n';
    return 1;
}
