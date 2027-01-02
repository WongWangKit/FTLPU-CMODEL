#include "ftlpu/icu/common_barrier.hpp"
#include "ftlpu/system/icu.hpp"
#include "ftlpu/system/tsp_slice_system.hpp"
#include <bit>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <tuple>

namespace {
using namespace ftlpu;
void require(bool value, const char* message)
{
    if (!value) throw std::runtime_error(message);
}
template <typename Function> void rejects(Function function)
{
    bool rejected = false;
    try { function(); } catch (const StaticScheduleError&) { rejected = true; }
    require(rejected, "invalid common barrier program was accepted");
}

// Keep the compact descriptors so the two contexts can be admitted
// together. Only the initial absolute address depends on the SRAM profile.
std::vector<IcuRawImemWord96> make_read_image(bool repeated)
{
    std::vector<IcuRawImemWord96> result(repeated ? 2 : 3);
    result[0].lanes[0] = repeated ? 0x17 : 0x27;
    unsigned offset = 0;
    const auto put = [&](std::uint32_t value, unsigned width) {
        for (unsigned bit = 0; bit < width; ++bit, ++offset)
            if ((value >> bit) & 1u)
                result.at(1 + offset / 96).lanes[(offset % 96) / 32] |= 1u << (offset % 32);
    };
    constexpr auto row_bits = std::bit_width(hw::kSramDepthRows - 1);
    if (!repeated) {
        put(1, 3); put(4, 22); put(1, 14); // dictionary: +4 cycles, +1 row
        put(3, 32); put(100, row_bits);
        put(1, 1); put(1, 16); // two records
        put(0, 1); put(0, 1); put(0, 2); put(0, 1); put(1, 6); put(0, 1);
        put(0, 5); // dictionary entry zero
        return result;
    }
    put(0, 3); // no delta dictionary
    put(20, 32); put(100, row_bits);
    put(0, 1); // one-record run
    put(0, 1); put(1, 2); put(0, 1); put(2, 6); put(0, 1);
    put(6, 11); put(2, 8); put(1, 10); // seven reads, interval=3, row stride=1
    return result;
}

const auto image = make_read_image(false);

void controller_events()
{
    IcuCommonBarrierController control;
    control.configure(12, {{2, 100}, {3, 101}, {4, 102}},
        {{100, {7, 8}}, {101, {9}}, {102, {10}}});
    control.notify_mem_commit(12, 7); // Early, one member is insufficient.
    control.notify_mem_commit(12, 7);
    control.notify_mem_commit(11, 8); // Old generation cannot satisfy it.
    for (unsigned c = 0; c < 2; ++c) {
        require(control.begin_cycle(true), "early event incorrectly stopped computation");
        control.end_cycle();
    }
    for (unsigned p = 0; p < 4; ++p) {
        require(!control.begin_cycle(true), "incomplete aggregate released barrier");
        control.end_cycle();
    }
    require(control.logical_cycle() == 2 && control.physical_cycle() == 6,
        "waiting consumed logical computation budget");
    control.notify_mem_commit(12, 8);
    control.notify_mem_commit(12, 9); // Next barrier already ready.
    require(control.begin_cycle(true), "late aggregate did not resume at C");
    control.end_cycle();
    require(control.begin_cycle(true), "early-ready consecutive barrier added a wait cycle");
    control.end_cycle();
    require(!control.begin_cycle(true), "old aggregate was reused by repeated page load");
    control.end_cycle();
    control.notify_mem_commit(12, 10);
    require(control.begin_cycle(true), "repeated page instance did not release");
    control.end_cycle();
    require(control.done() && control.wait_cycles() == 5,
        "common barrier completion accounting is incorrect");
    rejects([&] { control.notify_mem_commit(12, 999); });
    rejects([&] { control.notify_mem_commit(13, 7); });

    IcuCommonBarrierController empty;
    empty.configure(1, {}, {});
    require(empty.done() && empty.begin_cycle(true), "empty preloaded table did not run");
    empty.end_cycle();
    rejects([] { IcuCommonBarrierController c; c.configure(1, {{2, 1}, {2, 2}}, {{1, {1}}, {2, {2}}}); });
    rejects([] { IcuCommonBarrierController c; c.configure(1, {{2, 1}}, {}); });
    rejects([] { IcuCommonBarrierController c; c.configure(1, {}, {{1, {1}}}); });
    rejects([] { IcuCommonBarrierController c; c.configure(1, {{2, 1}}, {{1, {1, 1}}}); });
    rejects([] { IcuCommonBarrierController c; c.configure(0, {}, {}); });
    rejects([] {
        IcuCommonBarrierController c;
        std::vector<IcuCommonBarrierEntry> table(hw::kCommonBarrierCapacity + 1);
        c.configure(1, table, {});
    });
    rejects([] {
        IcuCommonBarrierController c;
        std::vector<std::uint32_t> instances(
            IcuCommonBarrierController::kMaxCompletionInstances + 1);
        c.configure(1, {{1, 1}}, {{1, std::move(instances)}});
    });
}

using Decoded = std::tuple<std::size_t, std::size_t, std::size_t>;
std::vector<Decoded> decode_with_pause(unsigned pause_at)
{
    IcuMacroV1Decoder<MemInstruction, 96, 3> decoder(IcuMacroQueueKind::Mem, image);
    std::vector<Decoded> result;
    for (unsigned step = 0; !decoder.done() && step < 80; ++step) {
        if (step == pause_at) {
            const auto before = decoder.statistics().decoded_contexts;
            for (unsigned p = 0; p < 7; ++p) decoder.hold_cycle();
            require(decoder.statistics().decoded_contexts == before,
                "HOLD advanced parser, delta expansion or admission");
        }
        if (const auto context = decoder.tick(true))
            result.emplace_back(context->schedule.start_cycle,
                context->instruction.address, context->instruction.stream);
    }
    require(decoder.done(), "paused finite decoder did not complete");
    require(decoder.statistics().fetched_words == image.size(),
        "paused in-flight i-MEM response was lost or consumed twice");
    return result;
}

void physical_response_and_context_hold()
{
    const auto reference = decode_with_pause(999);
    for (unsigned stage = 0; stage < 32; ++stage)
        require(decode_with_pause(stage) == reference,
            "decoder HOLD changed the reconstructed instruction sequence");

    using Queue = DistributedIcuQueue<MemInstruction, 96, 32, 4, 2, 4>;
    Queue raw;
    raw.load_raw_macro(IcuMacroQueueKind::Mem, make_read_image(true));
    while (!raw.raw_macro_ready()) raw.prefetch_raw_macro();
    Queue sleeping, physical;
    for (auto* q : {&sleeping, &physical}) {
        q->push_nop(50);
        q->push_instruction(MemInstruction::Read(23, 0));
    }
    std::size_t slept = 0;
    for (unsigned logical = 0; logical < 51; ++logical) {
        if (logical == 9) {
            physical.hold_compute_cycle();
            sleeping.hold_compute_cycle();
        }
        const auto expected = physical.tick();
        if (sleeping.cycle() <= logical) {
            const auto gap = sleeping.quiet_edges(logical < 9 ? 9 - logical : 100);
            if (gap) {
                sleeping.advance_quiet(gap);
                slept += gap;
            } else {
                const auto actual = sleeping.tick();
                require(bool(actual) == bool(expected) && (!actual || actual->address == expected->address),
                        "NOP wake issued at a different edge");
            }
        } else require(!expected, "jumped over native issue");
    }
    require(slept && sleeping.cycle() == physical.cycle() && sleeping.done() && physical.done(),
            "NOP sleep changed drain");

    Queue native;
    native.push_nop(50);
    std::vector<std::pair<std::size_t, std::size_t>> issued;
    for (unsigned logical = 0; logical < 40; ++logical) {
        if (logical == 21 || logical == 25) {
            const auto active = raw.active_macro_count();
            require(active != 0, "test did not retain a live Macro across HOLD");
            for (unsigned wait = 0; wait < 9; ++wait) {
                raw.hold_compute_cycle();
                native.hold_compute_cycle();
            }
            require(raw.cycle() == logical && native.cycle() == logical
                && raw.active_macro_count() == active,
                "HOLD advanced a Macro context or Native loop/NOP state");
        }
        if (const auto instruction = raw.tick()) issued.emplace_back(logical, instruction->address);
        native.tick();
    }
    require(issued.size() == 7, "HOLD changed Macro issue count");
    for (std::size_t i = 0; i < issued.size(); ++i)
        require(issued[i].first == 20 + 3 * i && issued[i].second == 100 + i,
            "single Macro crossing barriers changed logical issue sequence");

    Queue overlapping;
    overlapping.load_raw_macro(IcuMacroQueueKind::Mem, image);
    while (!overlapping.raw_macro_ready()) overlapping.prefetch_raw_macro();
    for (unsigned logical = 0; logical < 3; ++logical) overlapping.tick();
    require(overlapping.active_macro_count() == 2,
        "test did not reach multiple simultaneously active contexts");
    for (unsigned p = 0; p < 11; ++p) overlapping.hold_compute_cycle();
    require(overlapping.active_macro_count() == 2 && overlapping.cycle() == 3,
        "HOLD changed one of several active contexts");
    require(overlapping.tick()->address == 100,
        "first predecoded context failed to resume at exact cycle C");
    for (unsigned logical = 4; logical < 7; ++logical) overlapping.tick();
    require(overlapping.tick()->address == 101 && overlapping.done(),
        "second predecoded context was lost or issued twice");

    Queue nativeFetch;
    for (unsigned n = 0; n < 20; ++n) nativeFetch.push_nop(1);
    nativeFetch.configure_all();
    nativeFetch.prefetch_only();
    require(nativeFetch.pending_fetch_count() != 0, "test had no outstanding Native i-MEM read");
    const auto pc = nativeFetch.fetch_pc();
    const auto cycle = nativeFetch.cycle();
    for (unsigned p = 0; p < 5; ++p) nativeFetch.hold_compute_cycle();
    require(nativeFetch.fetch_pc() == pc && nativeFetch.cycle() == cycle
        && nativeFetch.pending_fetch_count() == 0,
        "Native HOLD failed to capture a reserved response without advancing PC");
}

struct DispatchFixture {
    InstructionControlUnit icu{};
    std::array<MemArrayModel, hw::kHemispheres> mem{MemArrayModel{}, MemArrayModel{}};
    VxmSlice vxm{};
    std::array<SxmSlice, hw::kHemispheres> sxm{
        SxmSlice(SxmStreamPortMap::SameDirection(0, 0)),
        SxmSlice(SxmStreamPortMap::SameDirection(0, 0))};
    std::array<Mxm, hw::kMxmCount> mxm{};
    void tick() { icu.dispatch(mem, vxm, sxm, mxm); }
};

void simultaneous_deadlines()
{
    // Same wheel slot on three queues. Two of the first issues coincide,
    // the third lies a full revolution later. Each has six more repeats.
    auto run = [](bool fast, bool overlap) {
        auto f = std::make_unique<DispatchFixture>();
        auto& icu = f->icu;
        constexpr std::array<std::size_t, 3> ids{0, 1, InstructionControlUnit::kMemQueues - 1};
        for (auto id : ids) {
            auto words = make_read_image(true);
            // Three dictionary-count bits precede the first absolute cycle.
            words[1].lanes[0] ^= (20u ^ (id == 1 ? 145u : 81u)) << 3;
            icu.mem_iq(id).load_raw_macro(IcuMacroQueueKind::Mem, words);
        }
        icu.prime_raw_macro_frontends();
        if (overlap) {
            icu.set_transport_overlap_enabled(true);
            // A fourth physical bank owns a separate transport queue. It
            // must continue fetching while the three raw queues sleep.
            icu.mem_transport_iq(2).push_nop(100);
        }
        if (fast) {
            icu.enable_event_dispatch();
            icu.begin_dispatch_window();
        }
        const auto& view = std::as_const(icu);
        std::vector<std::pair<unsigned, std::size_t>> result;
        for (unsigned c = 0; c < 172; ++c) {
            // Re-arm a queue before its deadline. The original entry must
            // not cause an extra dispatch on the next wheel revolution.
            if (c == 26) require(icu.mem_iq(0).cycle() == c, "wrong deferred clock");
            f->tick();
            icu.advance_barrier_events();
            for (auto id : ids)
                if (view.mem_iq(id).last_trace().issue_pc) result.emplace_back(c, id);
        }
        if (fast) {
            icu.end_dispatch_window();
            require(icu.scheduled_wakes() >= 3, "no simultaneous deadline coverage");
        }
        if (overlap)
            require(icu.mem_transport_iq(2).done() && icu.mem_transport_iq(2).cycle() == 172,
                    "transport sharing another bank stopped");
        for (auto id : ids)
            require(icu.mem_iq(id).cycle() == 172 && icu.mem_iq(id).issued_count() == 7,
                    "deferred clock or issue count mismatch");
        return result;
    };
    for (bool overlap : {false, true}) {
        const auto reference = run(false, overlap);
        require(reference.size() == 21 && run(true, overlap) == reference, "wrong concurrent MEM issues");
    }
}

void independent_transport_and_shared_clock()
{
    auto f = std::make_unique<DispatchFixture>();
    f->icu.mem_iq(0).load_raw_macro(IcuMacroQueueKind::Mem, image);
    f->icu.prime_raw_macro_frontends();
    f->icu.enqueue_mem_nop(1, 40);
    f->icu.enqueue_vxm_nop(0, 40);
    f->icu.configure_common_barriers(5, {{0, 1}}, {{1, {0}}});
    f->icu.push_mem_transport_synchronized_raw(0,
        InstructionControlUnit::encode_mem_synchronized_packet(1, 77, 0, 1,
            MemInstruction::Write(30, 0)));
    f->tick();
    require(!f->icu.compute_enabled() && f->icu.mem_iq(0).cycle() == 0,
        "raw Macro escaped cycle-zero common barrier");
    const auto location = IcuLocation::Mem(Hemisphere::East, 0, 0);
    require(f->icu.mem_accepts_synchronized_notification(location, 77),
        "separate MEM transport did not accept RX while raw Macro was paused");
    f->icu.notify_mem_synchronized(location, 77);
    f->tick();
    require(f->icu.mem_transport_iq(0).synchronized_issued_count() == 0,
        "transport notification bypassed the physical D+1 arrival boundary");
    f->tick();
    require(f->icu.mem_transport_iq(0).synchronized_issued_count() == 1,
        "transport MEM write was blocked by raw Macro HOLD");
    require(f->icu.mem_iq(0).cycle() == 0 && f->icu.mem_iq(1).cycle() == 0
        && f->icu.vxm_iq(0).cycle() == 0,
        "Native and raw Macro did not hold the same logical boundary");
    f->icu.notify_common_mem_commit(5, 0);
    f->tick();
    require(f->icu.logical_cycle() == 1 && f->icu.physical_cycle() == 4,
        "common resume edge or logical/physical time is incorrect");
    require(f->icu.mem_iq(0).cycle() == 1 && f->icu.mem_iq(1).cycle() == 1
        && f->icu.vxm_iq(0).cycle() == 1,
        "Native/Macro phase changed across resume");

    auto conflict = std::make_unique<DispatchFixture>();
    conflict->icu.mem_iq(0).load_raw_macro(IcuMacroQueueKind::Mem, image);
    conflict->icu.prime_raw_macro_frontends();
    conflict->icu.configure_common_barriers(8, {}, {});
    conflict->icu.push_mem_transport_synchronized_raw(0,
        InstructionControlUnit::encode_mem_synchronized_packet(1, 88, 0, 1,
            MemInstruction::Write(30, 0)));
    for (unsigned c = 0; c < 2; ++c) conflict->tick();
    conflict->icu.notify_mem_synchronized(location, 88);
    conflict->tick(); // physical notification alignment cycle
    rejects([&] { conflict->tick(); });
}

void unsafe_boundary_is_rejected()
{
    {
        auto incompatible = std::make_unique<TspSliceSystem>();
        incompatible->icu().configure_common_barriers(1, {{0,1}}, {{1,{1}}});
        incompatible->icu().set_transport_overlap_enabled(true);
        incompatible->set_compute_hold_enabled(true);
        rejects([&] { incompatible->tick(TspSliceSystem::LogSinks{}); });
    }
    auto system = std::make_unique<TspSliceSystem>();
    system->icu().configure_common_barriers(1, {{0, 1}}, {{1, {1}}});
    system->icu().notify_common_mem_commit(1, 1); // Even ready events require safety.
    system->stream_fabric(Hemisphere::East).initialize_cell(0, 0, 0,
        StreamId::East(0), StreamCell::Valid(1));
    rejects([&] { system->tick(TspSliceSystem::LogSinks{}); });

    auto internal = std::make_unique<TspSliceSystem>();
    internal->icu().configure_common_barriers(1, {{0, 1}}, {{1, {1}}});
    internal->icu().notify_common_mem_commit(1, 1);
    internal->vxm_unit().configure_input_buffer(0, 1);
    VxmSlice::InputBuffer::GroupVector bundle{};
    internal->vxm_unit().capture_stream_group(0, 0, bundle);
    require(!internal->common_barrier_resources_drained(),
        "resource safety missed a captured VXM input bundle");
    rejects([&] { internal->tick(TspSliceSystem::LogSinks{}); });

    auto resume = std::make_unique<TspSliceSystem>();
    resume->icu().configure_common_barriers(1, {{0, 1}}, {{1, {1}}});
    resume->tick(TspSliceSystem::LogSinks{});
    resume->stream_fabric(Hemisphere::East).initialize_cell(0, 0, 0,
        StreamId::East(0), StreamCell::Valid(1));
    resume->icu().notify_common_mem_commit(1, 1);
    rejects([&] { resume->tick(TspSliceSystem::LogSinks{}); });
}

void transport_commits_visible_sram_before_resume()
{
    auto system = std::make_unique<TspSliceSystem>();
    auto& icu = system->icu();
    icu.mem_iq(0).load_raw_macro(IcuMacroQueueKind::Mem, image);
    icu.prime_raw_macro_frontends();
    icu.configure_common_barriers(40, {{0, 1}}, {{1, {400}}});
    icu.push_mem_transport_synchronized_raw(0,
        InstructionControlUnit::encode_mem_synchronized_packet(1, 90, 0, 1,
            MemInstruction::Write(30, StreamId::East(0))));
    system->tick(TspSliceSystem::LogSinks{}); // Enter HOLD, arm transport.
    icu.notify_mem_synchronized(IcuLocation::Mem(0), 90);
    system->tick(TspSliceSystem::LogSinks{}); // D+1 alignment, no SRAM write.
    const auto input_column = system->mem_array(Hemisphere::East).ports()
        .input_column(0, StreamDirection::East);
    for (std::size_t tile = 0; tile < hw::kTileRows; ++tile) {
        for (std::size_t lane = 0; lane < hw::kLanesPerTile; ++lane)
            system->stream_fabric(Hemisphere::East).initialize_cell(
                input_column, tile, lane, StreamId::East(0),
                StreamCell::Valid(static_cast<std::uint8_t>(42 + tile),
                    lane + 1 == hw::kLanesPerTile, 400));
        system->tick(TspSliceSystem::LogSinks{});
        require(icu.logical_cycle() == 0,
            "page-ready was incorrectly inferred before complete SRAM visibility");
        for (std::size_t lane = 0; lane < hw::kLanesPerTile; ++lane)
            require(system->mem_array(Hemisphere::East).sram_lane_byte(
                        0, 0, tile, 30, lane) == 42 + tile,
                "HOLD blocked actual transport SR-to-SRAM commit");
    }
    require(system->common_barrier_resources_drained(),
        "last tile MEM commit did not drain the point-to-point transport path");
    icu.notify_common_mem_commit(40, 400);
    system->tick(TspSliceSystem::LogSinks{});
    require(icu.logical_cycle() == 1 && icu.common_barriers_done(),
        "visible page commit did not resume raw Macro at C");
}
void commits_are_independent_of_compute_and_trace()
{
    auto mem = std::make_unique<MemArrayModel>();
    StreamRegisterFabric fabric(hw::kMemBoundaryStreamRegisterColumns);
    mem->configure_transport_commit(9, 33, 0, 1, 1);
    auto write = MemInstruction::Write(30, StreamId::East(0));
    write.transport_generation = 9;
    write.transport_launch = 33;
    mem->enqueue_instruction(0, 1, write);
    for (std::size_t tile = 0; tile < hw::kTileRows; ++tile) {
        if (tile == 1) mem->enqueue_instruction(0, 0,
            MemInstruction::Read(0, StreamId::East(1)));
        for (std::size_t lane = 0; lane < hw::kLanesPerTile; ++lane) {
            auto cell = StreamCell::Valid(static_cast<std::uint8_t>(tile + 1));
            cell.transport = true;
            fabric.initialize_cell(0, tile, lane, StreamId::East(0), cell);
        }
        fabric.begin_cycle();
        mem->evaluate(fabric, false);
        fabric.commit_cycle();
        require(mem->transport_committed_segments(9, 33, 0, 1) == tile + 1,
            "MEM commit scoreboard is not tied to actual tile writes");
        require(mem->executed_transfers().empty(),
            "commit scoreboard unexpectedly required debug trace capture");
    }
    require(!mem->compute_idle(), "test failed to keep unrelated compute in flight");
    require(mem->transport_committed_segments(9, 33, 0, 1) == hw::kTileRows,
        "unrelated computation prevented page completion");
    StreamRegisterFabric provenance(2);
    auto transport = StreamCell::Valid(7);
    transport.transport = true;
    provenance.initialize_cell(0, 0, 0, StreamId::West(31), transport);
    require(!provenance.empty() && provenance.compute_empty(),
        "transport provenance blocked a safe computation boundary");
    provenance.initialize_cell(1, 0, 0, StreamId::East(0), StreamCell::Valid(8));
    require(!provenance.compute_empty(), "computation SR data escaped the safety check");

    StreamRegisterFabric explicitSource(2);
    explicitSource.begin_cycle();
    StreamOutputPort rx(explicitSource, 0, StreamDirection::West, "arbitrary debug name", true);
    rx.write_cell(0, 0, 31, StreamCell::Valid(1));
    StreamOutputPort compute(explicitSource, 1, StreamDirection::East, "C2C-looking debug name");
    compute.write_cell(0, 0, 0, StreamCell::Valid(2));
    explicitSource.commit_cycle();
    require(explicitSource.cell(0, 0, 0, StreamId::West(31)).transport
        && !explicitSource.cell(1, 0, 0, StreamId::East(0)).transport
        && explicitSource.last_cycle_activity().c2c_staged_writes == 1,
        "debug naming changed physical transport provenance or RX activity");
}
void rotating_mem_bank()
{
    constexpr auto tiles = hw::kTileRows;
    MemArrayModel::Bank full, fast;
    full.enable_events(false);
    fast.enable_events();
    const auto issue = [&](unsigned ch, MemInstruction op) {
        require(full.issue(ch, op) && fast.issue(ch, op), "unexpected MEM stall");
        require(!full.issue(ch, op) && !fast.issue(ch, op), "double issue accepted");
    };
    const auto step = [&] {
        require(full.busy() == fast.busy(), "MEM idle mismatch");
        for (unsigned ch = 0; ch < 2; ++ch)
            for (unsigned t = 0; t < tiles; ++t) {
                const auto& a = full.instruction(ch,t);
                const auto& b = fast.instruction(ch,t);
                require(bool(a) == bool(b) && (!a || (a->address == b->address &&
                    a->opcode == b->opcode && a->diagonal_phase == b->diagonal_phase)),
                    "MEM relay slot mismatch");
            }
        const auto execute = [](auto& bank) {
            std::vector<std::size_t> trace;
            bank.execute([&](auto t, const auto& op) {
                trace.push_back(t);
                trace.push_back(op.address);
            }, [&](auto, const auto&, const auto& bytes) {
                for (auto b : bytes) trace.push_back(b);
            }, [](auto t, const auto& op, auto commit) {
                StreamPayloadTileSegment bytes{};
                bytes.fill(static_cast<std::uint8_t>(17*t + op.address + 1));
                commit(bytes);
            });
            return trace;
        };
        require(execute(full) == execute(fast), "MEM execution order or read mismatch");
        full.advance();
        fast.advance();
    };
    for (unsigned pass = 0; pass < 3; ++pass) {
        for (unsigned n = 0; n <= 2*tiles; ++n) {
            issue(0, MemInstruction::Read(n % tiles, StreamId::East(0)));
            if (n % 3) issue(1, MemInstruction::Write(n % tiles, StreamId::West(0)));
            step();
        }
        if (pass == 0) issue(0, MemInstruction::DiagonalRead(tiles-1, StreamId::East(0)));
        if (pass == 1) issue(0, MemInstruction::Read(0, StreamId::East(0)).with_delay3());
        for (unsigned n = 0; n < 3*tiles + 1; ++n) step();
        require(!fast.busy() && !full.busy(), "MEM failed to drain");
        for (unsigned t = 0; t < tiles; ++t)
            for (unsigned row = 0; row < tiles; ++row)
                require(full.sram.read_segment(t,row) == fast.sram.read_segment(t,row),
                        "MEM rotated write mismatch");
    }
}

void held_mem_relays_and_registered_reads()
{
    auto mem = std::make_unique<MemArrayModel>(MemStreamPortMap::BetweenBoundaries(),
        MemArrayModel::MissingStreamPolicy::Error, MemArrayModel::ReadTiming::RegisteredR1);
    StreamRegisterFabric fabric(hw::kMemBoundaryStreamRegisterColumns);
    mem->set_sram_lane_byte(0, 0, 0, 3, 0, 0xa5);
    mem->enqueue_instruction(0, 0, MemInstruction::Read(3, StreamId::East(0)).with_delay3());
    fabric.begin_cycle();
    mem->evaluate(fabric);
    fabric.commit_cycle();
    require(mem->read_responses().size() == 1, "missing R1 response before HOLD");
    mem->set_sram_lane_byte(0, 0, 0, 3, 0, 0x22);

    const auto held = StreamId::East(2);
    const auto rx = StreamId::West(3);
    fabric.initialize_cell(0, 0, 0, held, StreamCell::Valid(51,false,7));
    auto packet = StreamCell::Valid(12);
    packet.transport = true;
    fabric.initialize_cell(1, 0, 0, rx, packet);
    for (unsigned i = 0; i < 7; ++i) {
        fabric.begin_cycle();
        fabric.hold_compute_cells();
        mem->evaluate_transport_only(fabric);
        fabric.stage_linear_links();
        fabric.commit_cycle();
        require(mem->read_responses().size() == 1 && mem->staged_read_responses().empty()
                    && mem->executed_instructions().empty(), "HOLD advanced MEM state");
        require(fabric.cell(0,0,0,held).vector_tag == 7 && !fabric.cell(1,0,0,held).valid,
            "HOLD moved a compute SR");
        require(fabric.last_cycle_activity().staged_writes == (i == 0 ? 1 : 0)
                && fabric.cell(0,0,0,rx).transport == (i == 0), "SR clock domain mismatch");
    }
    for (unsigned edge = 1; edge <= 3; ++edge) {
        fabric.begin_cycle();
        mem->evaluate(fabric);
        fabric.stage_linear_links();
        fabric.commit_cycle();
        if (edge == 1) {
            const auto col = mem->ports().output_column(0,StreamDirection::East);
            require(fabric.cell(col,0,0,StreamId::East(0)).data == 0xa5
                    && fabric.cell(1,0,0,held).data == 51, "R1 or SR failed to resume");
        }
        if constexpr (hw::kTileRows > 1)
            require(mem->read_responses().size() == (edge == 3 ? 1 : 0),
                "delay3 did not resume on the original logical edge");
    }
}

void reject_hold_conflicts()
{
    auto mem = std::make_unique<MemArrayModel>();
    StreamRegisterFabric fabric(hw::kMemBoundaryStreamRegisterColumns);
    mem->enqueue_instruction(0,0,MemInstruction::Read(1,StreamId::East(0)));
    auto store = MemInstruction::Write(3,StreamId::West(0));
    store.transport_generation = 8;
    store.transport_launch = 9;
    mem->configure_transport_commit(8,9,0,0,1);
    mem->enqueue_instruction(0,0,store);
    fabric.initialize_cell(0,0,0,StreamId::East(0),StreamCell::Valid(77));
    fabric.begin_cycle();
    fabric.hold_compute_cells();
    rejects([&] { mem->evaluate_transport_only(fabric); });
    require(mem->transport_committed_segments(8,9,0,0) == 0, "bank conflict committed");
    bool rejected = false;
    try {
        fabric.stage_write(0,0,0,StreamId::East(0),StreamCell::Valid(15),"RX",true);
    } catch (const std::logic_error&) { rejected = true; }
    require(rejected, "RX overwrote a held computation SR");
    fabric.commit_cycle();
    require(fabric.cell(0,0,0,StreamId::East(0)).data == 77, "frozen SR changed");
}
} // namespace

int main()
try {
    simultaneous_deadlines();
    rotating_mem_bank();
    held_mem_relays_and_registered_reads();
    reject_hold_conflicts();
    if constexpr(hw::kCommonBarrierCapacity==0) {
        IcuCommonBarrierController controller;
        rejects([&]{controller.configure(1,{{0,1}},{{1,{1}}});});
        commits_are_independent_of_compute_and_trace();
        std::cout<<"disabled common barrier rejected; transport commit accounting passed\n";
        return 0;
    }
    controller_events();
    physical_response_and_context_hold();
    independent_transport_and_shared_clock();
    unsafe_boundary_is_rejected();
    transport_commits_visible_sram_before_resume();
    commits_are_independent_of_compute_and_trace();
    std::cout << "common barriers: event generations, finite frontends, mixed hold/resume, transport and unsafe boundary passed\n";
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
