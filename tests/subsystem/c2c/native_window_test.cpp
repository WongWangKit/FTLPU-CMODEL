#include "ftlpu/system/c2c_dma_system.hpp"

#include <iostream>
#include <memory>
#include <stdexcept>
#include <string_view>

namespace {
using namespace ftlpu;
static_assert(AxiProfile::distributed);
constexpr auto east = Hemisphere::East;
constexpr std::size_t raw = 0x1000, page = 0x2000, second = 0x3000, store = 0x4000;

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template<class F>
void reject(F&& attempt, std::string_view reason) {
    try {
        attempt();
    } catch (const std::logic_error& e) {
        if (std::string_view(e.what()).find(reason) != std::string_view::npos) return;
        throw;
    }
    throw std::runtime_error("conflicting load accepted");
}

C2cVector pattern(unsigned seed) {
    C2cVector v{};
    for (auto& tile : v.payload)
        for (auto& lane : tile) lane = static_cast<std::uint8_t>(seed++);
    return v;
}

template<class F>
void run_until(C2cDmaSystem& system, F&& done) {
    while (!done()) {
        check(system.cycle() < 4000, "DMA failed to make progress");
        system.tick();
    }
}

void unpaired_first() {
    auto s = std::make_unique<C2cDmaSystem>();
    auto& dma = s->dma(east);
    auto& icu = s->chip().icu();
    const NativeWindow w{1, 0, 1, 0, 20, 1, 90, 2000, 1};
    const auto q = InstructionControlUnit::mem_queue(east, w.slice, w.bank);
    s->ddr4().initialize_vector(raw, pattern(9));
    s->ddr4().initialize_vector(page, pattern(71));
    // A diagnostic tag equal to the window's tag must not grant ownership.
    dma.issue(C2cDmaInstruction::Load(raw, 1, 32, std::uint64_t(w.sequence) << 32));
    auto reject_window = [&] {
        const auto queued = dma.queued_instruction_count();
        reject([&] { s->submit_load(east, w, page, 0); }, "unconsumed D load");
        check(dma.counters().offered == 1 && dma.queued_instruction_count() == queued &&
              !icu.mem_iq(q).imem_occupancy() && !icu.c2c_rx_iq(east).imem_occupancy() &&
              s->chip().loads(east).pending().empty() && s->chip().loads(east).receipts().empty(),
              "rejection changed a descriptor, queue or window");
        reject([&] {
            (void)s->chip().mem_array(east).transport_committed_segments(
                w.generation, w.sequence, w.slice, w.bank);
        }, "unregistered");
    };
    reject_window(); // Descriptor input.
    run_until(*s, [&] { return dma.outstanding_reads() != 0; });
    reject_window(); // AR in flight.
    run_until(*s, [&] { return dma.idle(); });
    reject_window(); // Completed, but unread in RX.
    check(!dma.receive_ready() && dma.reserved_rx_beats()==1,
          "source completion bypassed the synchronous RX RAM");
    s->tick();
    check(dma.receive_ready(), "last D beat did not reach the read port");
    reject_window(); // Prefetch does not release the slot either.
    check(dma.pop_received().payload == pattern(9).payload && dma.drained(),
          "original RX payload changed");
}

void unrelated_write_cannot_return_tx_credit() {
    Ddr4Config cfg;
    cfg.bank_timing = true;
    cfg.write_latency_cycles = 2;
    cfg.write_latency_jitter_cycles = 0;
    Ddr4Model ddr(cfg);
    C2cDmaEngine dma(ddr);
    const auto capacity = dma.tx_free(0);
    ddr.ready(0).w = false;
    dma.issue(C2cDmaInstruction::Store(store));
    dma.send(pattern(6));
    for (int i = 0; i < 64 && !dma.counters().aw; ++i) {
        dma.tick();
        ddr.tick();
    }
    check(dma.counters().aw == 1 && dma.tx_free(0) == capacity - 1,
          "W did not stall after address acceptance");
    const auto other = ddr.request_write(raw, pattern(37));
    for (unsigned i = 0; i < 256 && !ddr.write_completion_ready(other); ++i) {
        dma.tick();
        ddr.tick();
    }
    check(ddr.write_completion_ready(other), "unbound write not serviced");
    (void)ddr.pop_write_completion(other);
    dma.tick();
    check(dma.tx_free(0) == capacity - 1, "unrelated DDR grant returned D0 TX credit");
    ddr.ready(0).w = true;
    for (unsigned i = 0; i < 256 && !dma.drained(); ++i) {
        ddr.tick();
        dma.tick();
    }
    check(dma.tx_free(0) == capacity && dma.drained() && ddr.drained() &&
          ddr.read_vector(store).payload == pattern(6).payload,
          "own W grant did not release exactly one credit");
}

C2cInstruction unpaired_rx() {
    return C2cInstruction::Receive(0, east, 20, 1, false, 0, 1, 1, AxiProfile::data_sr(0));
}

void unpaired_rx_first(bool direct) {
    auto s = std::make_unique<C2cDmaSystem>();
    auto& icu = s->chip().icu();
    auto& endpoint = s->chip().c2c_endpoint(east).rx();
    const NativeWindow w{1, 0, 1, 0, 20, 1, 90, 2000, 1};
    if (direct) endpoint.issue(unpaired_rx());
    else icu.enqueue_c2c(east, unpaired_rx());
    reject([&] { s->submit_load(east, w, page, 0); },
           direct ? "existing direct RX" : "existing raw RX");
    const auto q = InstructionControlUnit::mem_queue(east, w.slice, w.bank);
    check(!s->dma(east).counters().offered && !icu.mem_iq(q).imem_occupancy() &&
          icu.c2c_rx_iq(east).imem_occupancy() == (direct ? 0u : 1u) &&
          endpoint.queued_instruction_count() == (direct ? 1u : 0u) &&
          s->chip().loads(east).pending().empty(),
          "RX conflict changed existing queues or installed a window");
    reject([&] {
        (void)s->chip().mem_array(east).transport_committed_segments(
            w.generation, w.sequence, w.slice, w.bank);
    }, "unregistered");
    // The same sequence on a different D port remains available.
    auto independent = w;
    independent.port = 1;
    s->submit_load(east, independent, page, 0);
}

void reject_before_reserving_queues() {
    const NativeWindow w{7, 0, 3, 0, 20, 1, 90, 2000, 1};
    const auto q = InstructionControlUnit::mem_queue(east, w.slice, w.bank);
    for (int scenario = 0; scenario < 6; ++scenario) {
        auto s = std::make_unique<C2cDmaSystem>();
        auto& icu = s->chip().icu();
        std::string_view reason;
        switch (scenario) {
        case 0:
            icu.enqueue_c2c_dma(east, C2cDmaInstruction::Load(raw));
            reason = "existing raw DMA load";
            break;
        case 1:
            icu.append_c2c_dma_raw_word(east, C2cIcuPacketCodec::encode(
                C2cDmaIcuInstruction::Load(east, w.port, raw)).words[0]);
            reason = "existing raw DMA load";
            break;
        case 2:
            icu.configure_mem_transport_owner(q, 0, 7, 2, false);
            reason = "duplicate MEM transport";
            break;
        case 3:
            icu.mem_iq(q).launch(); // A sealed queue can still be at cycle zero.
            reason = "idle, writable MEM";
            break;
        case 4:
            icu.set_program_generation(8);
            reason = "active program generation";
            break;
        case 5:
            icu.mem_iq(q).write_imem(1, MemInstruction::Write(1, StreamId::West(24)));
            reason = "uninitialized i-MEM word";
            break;
        }
        const auto words = icu.c2c_dma_iq(east).imem_occupancy();
        const auto mem_words = icu.mem_iq(q).imem_occupancy();
        reject([&] { s->submit_load(east, w, page, 0); }, reason);
        check(icu.c2c_dma_iq(east).imem_occupancy() == words &&
              icu.mem_iq(q).imem_occupancy() == mem_words && !icu.c2c_rx_iq(east).imem_occupancy() &&
              !s->dma(east).counters().offered && !s->chip().loads(east).owns_port(w.port),
              "failed admission installed a partial window");
        reject([&] {
            (void)s->chip().mem_array(east).transport_committed_segments(
                w.generation, w.sequence, w.slice, w.bank);
        }, "unregistered");
    }
}

void stalled_window_expires() {
    auto s = std::make_unique<C2cDmaSystem>();
    const NativeWindow w{1, 0, 1, 0, 20, 1, 0, 180, 1};
    s->ddr4().initialize_vector(page, pattern(41));
    s->ddr4().ready(0).r = false;
    s->submit_load(east, w, page, 0);
    const auto deadline = w.limit - AxiProfile::last_use(false, w.distance());
    run_until(*s, [&] { return s->cycle() == deadline; });
    reject([&] { s->tick(); }, "native window expired on D0 generation=1 sequence=1");
    check(s->chip().loads(east).receipts().empty() &&
          s->chip().loads(east).pending().front().launched == 0 &&
          s->chip().mem_array(east).transport_committed_segments(1, 1, 20, 1) == 0,
          "stalled load timed out after corrupting SRAM or reporting success");
}

void committed_before_ordered_retirement() {
    auto s = std::make_unique<C2cDmaSystem>();
    auto& windows = s->chip().loads(east);
    s->ddr4().initialize_vector(page, pattern(41));
    s->ddr4().initialize_vector(second, pattern(71));
    s->submit_load(east, {1, 0, 1, 0, 20, 1, 500, 1000, 1}, page, 0);
    s->submit_load(east, {1, 0, 2, 1, 21, 1, 0, 300, 1}, second, 0);
    run_until(*s, [&] { return s->cycle() == 400; });
    check(windows.pending().size() == 2 && !windows.pending()[0].last_tile &&
          windows.pending()[1].last_tile && *windows.pending()[1].last_tile < 300 &&
          windows.receipts().empty(), "a younger window retired ahead of its predecessor");
    run_until(*s, [&] { return windows.receipts().size() == 2; });
    const auto& first = windows.receipts()[0];
    const auto& next = windows.receipts()[1];
    check(first.window.sequence == 1 && next.window.sequence == 2 &&
          first.retired == next.retired && *first.retired > *next.last_tile,
          "a completed window expired or lost its ordered retirement");
}

void paired_first() {
    auto s = std::make_unique<C2cDmaSystem>();
    auto& dma = s->dma(east);
    auto& table = s->chip().loads(east);
    constexpr unsigned n = 33;
    s->ddr4().initialize_vector(raw, pattern(9));
    s->ddr4().initialize_vector(second, pattern(151));
    for (unsigned i = 0; i < n; ++i)
        s->ddr4().initialize_vector(page + 32*i, pattern(71 + i));
    s->submit_load(east, {1, 0, 1, 0, 20, 1, 90, 2000, n}, page, 0);
    auto& icu = s->chip().icu();
    auto& rx = s->chip().c2c_endpoint(east).rx();
    const auto packet = C2cIcuPacketCodec::encode(
        C2cRxIcuInstruction::FromEndpoint(east, unpaired_rx()));
    reject([&] { icu.enqueue_c2c_rx_raw(east, packet); }, "pending native window");
    reject([&] { rx.issue(unpaired_rx()); }, "pending native window");
    const auto descriptor = C2cIcuPacketCodec::encode(C2cDmaIcuInstruction::Load(east, 0, raw));
    reject([&] { icu.enqueue_c2c_dma(east, C2cDmaInstruction::Load(raw)); }, "pending native window");
    reject([&] { icu.append_c2c_dma_raw_word(east, descriptor.words[0]); }, "pending native window");
    check(!icu.c2c_dma_raw_word_pending(east) && !icu.c2c_dma_iq(east).imem_occupancy(),
          "rejected DMA left a partial header");
    check(icu.c2c_rx_iq(east).imem_occupancy() == 1 && !rx.queued_instruction_count(),
          "conflicting RX entered the endpoint or iMEM");
    auto reject_raw = [&] {
        const auto offered = dma.counters().offered;
        const auto queued = dma.queued_instruction_count();
        reject([&] { dma.issue(C2cDmaInstruction::Load(raw)); }, "pending native window");
        check(dma.counters().offered == offered && dma.queued_instruction_count() == queued,
              "rejected direct load consumed descriptor credit");
    };
    reject_raw();
    // Neither another RX port nor the independent TX direction is reserved.
    dma.issue(C2cDmaInstruction::Load(raw, 1, 32, 0, 1));
    dma.issue(C2cDmaInstruction::Store(store, n));
    s->submit_load(east, {1, 0, 2, 0, 21, 0, 300, 2500, 1}, second, 0);
    check(table.pending().size() == 2, "second paired window not admitted");
    run_until(*s, [&] { return dma.receive_ready(); });
    const auto occupancy = dma.receive_queue_size();
    reject([&] { (void)dma.pop_received(); }, "native window owns");
    check(dma.receive_queue_size() == occupancy && dma.front_received().payload == pattern(71).payload,
          "an external consumer stole a protected beat");
    unsigned sent = 0;
    run_until(*s, [&] {
        if (sent < n && dma.can_send()) dma.send(pattern(191 + sent++));
        return !table.pending().empty() && table.pending().back().last_native.has_value();
    });
    reject_raw(); // Last native launch precedes the final tile commit.
    run_until(*s, [&] {
        if (sent < n && dma.can_send()) dma.send(pattern(191 + sent++));
        return table.receipts().size() == 2 && dma.idle();
    });
    check(table.pending().empty() && table.receipts()[0].window.sequence == 1 &&
          table.receipts()[1].window.sequence == 2 &&
          table.receipts()[0].committed == n*hw::kTileRows &&
          table.receipts()[1].committed == hw::kTileRows,
          "paired windows did not retire in order");
    check(dma.pop_received(1).payload == pattern(9).payload && dma.drained(),
          "independent port corrupted");
    for (unsigned i = 0; i < n; ++i)
        check(s->ddr4().read_vector(store + 32*i).payload == pattern(191 + i).payload,
              "same-port TX corrupted");
    for (const auto& r : table.receipts()) {
        const auto& w = r.window;
        for (unsigned i = 0; i < w.quota; ++i) {
            const auto expected = pattern(w.sequence == 1 ? 71 + i : 151);
            for (unsigned t = 0; t < hw::kTileRows; ++t)
                for (unsigned l = 0; l < hw::kLanesPerTile; ++l)
                    check(s->chip().read_mem_sram_lane_byte(east, w.slice, w.bank, t, i, l)
                              == expected.payload[t][l], "window committed wrong payload");
        }
    }
    // Unread receipts no longer own the D port.
    dma.issue(C2cDmaInstruction::Load(raw));
    run_until(*s, [&] { return dma.receive_ready(); });
    check(dma.pop_received().payload == pattern(9).payload && dma.drained(),
          "retired window retained RX ownership");
}
} // namespace

int main() try {
    unrelated_write_cannot_return_tx_credit();
    unpaired_first();
    unpaired_rx_first(false);
    unpaired_rx_first(true);
    reject_before_reserving_queues();
    stalled_window_expires();
    committed_before_ordered_retirement();
    paired_first();
    std::cout << "native load window ownership PASS\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
