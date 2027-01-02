#include "ftlpu/icu/distributed_queue.hpp"
#include "ftlpu/system/icu.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

void require(bool condition, const char* message)
{
    if (!condition) throw std::runtime_error(message);
}

template <typename Queue>
std::size_t prime(Queue& queue)
{
    std::size_t cycles = 0;
    while (!queue.raw_macro_ready()) {
        queue.prefetch_raw_macro();
        if (++cycles > 64)
            throw std::runtime_error("raw Macro frontend did not become ready");
    }
    return cycles;
}

// Independent Macro v1 bit fixtures. The initial MEM operand occupies the
// configured row width, including when its value fits a narrower field.
constexpr auto row_bits = std::bit_width(ftlpu::hw::kSramDepthRows - 1);
constexpr auto extended_row = std::min<std::size_t>(4095, ftlpu::hw::kSramDepthRows - 1);
constexpr auto ddb_bits = 32 + 192 + 32 + row_bits + 6 + 448;

enum class Fixture { Dictionary, Extended, CompactEscape, WideEscape };
std::vector<ftlpu::IcuRawImemWord96> mem_fixture(Fixture shape) {
    using namespace ftlpu;
    const bool dict = shape == Fixture::Dictionary;
    const bool extended = shape == Fixture::Extended;
    std::vector<IcuRawImemWord96> words(1);
    words.front().lanes[0] = extended ? 0x17 : 0x27;
    std::size_t pos = 96;
    auto put = [&](std::uint64_t value, unsigned width) {
        for (unsigned bit = 0; bit < width; ++bit, ++pos) {
            if (pos / 96 == words.size()) words.emplace_back();
            words[pos / 96].lanes[pos % 96 / 32] |=
                static_cast<std::uint32_t>((value >> bit) & 1) << (pos % 32);
        }
    };
    put(dict, 3);
    if (dict) put(0x400004, 36); // +4 cycles, +1 row
    put(dict ? 3 : extended ? 20 : 1, 32);
    put(dict ? 100 : extended ? extended_row : 10, row_bits);
    if (extended) {
        put(2, 2);
        put((extended_row << 15) | (3u << 3), 32);
        put(4097, 32); put(3, 32); put(-2, 32);
        put(2, 32); put(20000, 32); put(64, 32);
        put(1, 2);
    } else if (dict) {
        put(0x400003, 23); // two runs sharing a dictionary entry
    } else {
        put(0x1f0200003, 33); // two runs, escaped delta
        const bool wide = shape == Fixture::WideEscape;
        put(wide, 1);
        put(wide ? 4999999 : 4, wide ? 32 : 22);
        put(1, wide ? 32 : 14);
    }
    return words;
}

const auto kMemImage = mem_fixture(Fixture::Dictionary);
const auto kMemExtendedImage = mem_fixture(Fixture::Extended);
const auto kMemCompactEscapeImage = mem_fixture(Fixture::CompactEscape);
const auto kMemWideEscapeImage = mem_fixture(Fixture::WideEscape);

template <std::size_t Depth>
void compare_waits()
{
    using namespace ftlpu;
    using Decoder = IcuMacroV1Decoder<MemInstruction, 96, 2, 3, 64, Depth, 8, 1>;
    for (auto shape : {Fixture::Dictionary, Fixture::CompactEscape, Fixture::WideEscape}) {
        auto image = mem_fixture(shape);
        // Put the first run well beyond the finite decode-ahead boundary.
        if (shape == Fixture::Dictionary) image[1].lanes[1] += 160u << 7;
        else image[1].lanes[0] += 160u << 3;
        Decoder reference(IcuMacroQueueKind::Mem, image);
        Decoder replay(IcuMacroQueueKind::Mem, image);
        std::size_t hits = 0;
        for (std::size_t t = 0; t < 400; ++t) {
            if (t % 13 == 2) {
                reference.hold_cycle();
                replay.hold_cycle();
            }
            const auto cycle = t + (shape == Fixture::WideEscape && t > 200 ? 4999910 : 0);
            const auto occupancy = t % 4;
            auto a = reference.tick(cycle, occupancy, 3);
            const bool idle = replay.try_tick_stalled(cycle, occupancy, 3);
            auto b = idle ? std::nullopt : replay.tick(cycle, occupancy, 3);
            hits += idle;
            require(a.has_value() == b.has_value() && (!a ||
                (a->instruction.address == b->instruction.address &&
                 a->record_index == b->record_index && a->admission_cycle == b->admission_cycle)),
                "cached decoder changed an admission");
            require(reference.statistics() == replay.statistics() &&
                reference.done() == replay.done() && reference.primed() == replay.primed() &&
                reference.ddb_occupancy() == replay.ddb_occupancy() &&
                reference.reservoir_occupancy_bits() == replay.reservoir_occupancy_bits(),
                "cached decoder changed a counter or HOLD response");
        }
        require(hits > 150 && replay.done(), "raw decoder did not exercise a long static wait");
    }
}

std::vector<ftlpu::DecodedIcuMacroContext<ftlpu::MemInstruction>>
decode_mem_image(const std::vector<ftlpu::IcuRawImemWord96>& image)
{
    ftlpu::IcuMacroV1Decoder<ftlpu::MemInstruction, 96> decoder(
        ftlpu::IcuMacroQueueKind::Mem, image);
    std::vector<ftlpu::DecodedIcuMacroContext<ftlpu::MemInstruction>> result;
    for (std::size_t cycle = 0; !decoder.done(); ++cycle) {
        if (cycle > 64)
            throw std::runtime_error("raw MEM image did not finish decoding");
        if (auto context = decoder.tick(true))
            result.push_back(std::move(*context));
    }
    return result;
}

template <typename Instruction, std::size_t WordBits>
ftlpu::IcuMacroDecoderStatistics decode_statistics(
    ftlpu::IcuMacroQueueKind kind,
    const std::vector<ftlpu::IcuRawImemWord<WordBits>>& image)
{
    ftlpu::IcuMacroV1Decoder<Instruction, WordBits> decoder(kind, image);
    for (std::size_t cycle = 0; !decoder.done(); ++cycle) {
        if (cycle > 128)
            throw std::runtime_error(
                "raw Macro image did not finish timing decode");
        static_cast<void>(decoder.tick(true));
    }
    return decoder.statistics();
}

template<class Word>
void packed_fields()
{
    constexpr auto bits = std::numeric_limits<Word>::digits;
    std::array<Word, 256 / bits> lanes{};
    for (std::size_t w = 0; w < lanes.size(); ++w)
        lanes[w] = static_cast<Word>(0x54327610fedcba98ULL * (1 + 2*w));
    auto reference = lanes;
    for (std::size_t start = 0; start <= 256; ++start)
        for (std::size_t n = 0; n <= 64 && n + start <= 256; ++n) {
            const auto value = 0x6364136223846793ULL * (n + start * 71);
            std::uint64_t expected = 0;
            for (std::size_t i = 0; i < n; ++i) {
                auto& lane = reference[(start + i) / bits];
                const Word flag = Word{1} << ((start + i) % bits);
                if (lane & flag) expected |= std::uint64_t{1} << i;
                if ((value >> i) & 1) lane |= flag;
                else lane &= ~flag;
            }
            require(ftlpu::icu_packed::read(lanes, start, n) == expected,
                "packed field read differs from scalar bits");
            ftlpu::icu_packed::write(lanes, start, n, value);
            require(reference == lanes, "packed write damaged adjacent bits");
        }
}

// Pin the left decoder's counter reference before dispatch. The right
// one may batch accounting, but its public trace must still update even
// across HOLD, idle tail, asynchronous notices and frontend resets.
void compare_idle_spans()
{
    using namespace ftlpu;
    using Queue = DistributedIcuQueue<MemInstruction, 96, 16, 4, 1, 2>;
    Queue left, right;
    for (unsigned probe : {10, 123, 330, 720}) {
        left.reset();
        right.reset();
        auto image = kMemImage;
        image[1].lanes[1] += 251u << 7;
        for (auto* queue : {&left, &right}) {
            queue->load_raw_macro(IcuMacroQueueKind::Mem, image);
            prime(*queue);
        }
        const auto& reference = left.macro_decoder_statistics();
        const auto& trace = right.last_trace();
        const IcuMacroDecoderStatistics* retained = nullptr;
        for (unsigned edge = 0; edge < 700; ++edge) {
            if (edge == 435) {
                left.notify(4);
                right.notify(4);
            }
            if (edge % 17 == 1 || edge % 19 == 0) {
                left.hold_compute_cycle();
                right.hold_compute_cycle();
            } else {
                const auto a = left.dispatch_next();
                const auto b = right.dispatch_next();
                require(bool(a) == bool(b) && (!a || (a->address == b->address &&
                        a->stream == b->stream)), "stalled queue changed issue");
            }
            if (edge == probe) retained = &right.macro_decoder_statistics();
            if (retained) require(reference == *retained, "pinned counters stale");
            const auto& expected = left.last_trace();
            require(trace.cycle == expected.cycle && trace.action == expected.action &&
                    trace.issue_pc == expected.issue_pc &&
                    trace.iq_before == expected.iq_before && trace.iq_after == expected.iq_after &&
                    trace.fetch_started_pc == expected.fetch_started_pc &&
                    trace.fetch_completed_pc == expected.fetch_completed_pc &&
                    left.queue_control_physical_cycles() == right.queue_control_physical_cycles() &&
                    left.cycle() == right.cycle() && left.done() == right.done(),
                    "stalled queue trace drift");
        }
        require(right.done() && right.issued_count() == 2 &&
                reference == right.macro_decoder_statistics(), "stalled queue end counters");
    }
}

} // namespace

int main()
try {
    compare_idle_spans();
    compare_waits<1>();
    compare_waits<8>();
    packed_fields<std::uint32_t>();
    packed_fields<std::uint64_t>();
    using namespace ftlpu;
    // One compressed run, two task snapshots. Binding must not feed back into
    // the original operand delta chain, and every binding scan costs cycles.
    const auto original=decode_mem_image(kMemImage);
    for(const auto rows:{32u,5u}) {
        IcuMacroV1Decoder<MemInstruction,96> bound(IcuMacroQueueKind::Mem,kMemImage);
        MacroTaskParameters p;p.values[0]=rows;p.values[1]=rows==32?100:200;
        bound.configure_task_bindings(p,{
          {0,MacroBindingTarget::InnerCount,MacroTaskParameter::Rows,1,0,false},
          {0,MacroBindingTarget::OuterCount,MacroTaskParameter::Zero,0,1,false},
          {0,MacroBindingTarget::Operand,MacroTaskParameter::InputBase,1,0,true},
          {1,MacroBindingTarget::Operand,MacroTaskParameter::InputBase,1,0,true}});
        std::vector<DecodedIcuMacroContext<MemInstruction>> result;
        for(std::size_t n=0;!bound.done();++n) {
          require(n<256,"bound decoder stalled");
          if(auto context=bound.tick(true))result.push_back(*context);
        }
        require(result.size()==original.size() && result[0].schedule.inner_count==rows &&
          result[0].instruction.address==original[0].instruction.address+p.values[1] &&
          result[1].instruction.address==original[1].instruction.address+p.values[1] &&
          result[1].schedule.start_cycle==original[1].schedule.start_cycle && bound.binding_cycles()==10,
          "pre-DDB binding changed deltas, timing, or reused an old snapshot");
    }
    {
      auto device=std::make_unique<InstructionControlUnit>();
      VxmCommand command;
      command.resident.config.active = {true, true};
      VxmProgram program{{{0,command,true}}};
      for (const auto rows : {5u, 32u}) {
        device->install_vxm_program(program, rows);
        device->launch_vxm_program();
        auto& q = device->native_vxm_iq();
        const auto issued = q.tick(true);
        require(issued && issued->resident.count == rows && q.done(),
                "VXM per-token run did not use current task rows");
      }
    }
    // Shift the golden stream's initial absolute start from 3 to 0. Priming
    // must install its first context before the global issue clock starts.
    auto zeroStartImage = kMemImage;
    for (std::size_t bit = 0; bit < 32; ++bit) {
        const auto offset = 96 + 3 + 36 + bit;
        zeroStartImage[offset / 96].lanes[(offset % 96) / 32]
            &= ~(std::uint32_t{1} << (offset % 32));
    }
    DistributedIcuQueue<MemInstruction, 96, 16, 4> zeroStart;
    zeroStart.load_raw_macro(IcuMacroQueueKind::Mem, zeroStartImage);
    prime(zeroStart);
    require(zeroStart.tick().has_value(),
        "cold-start priming did not make cycle-zero Macro issue visible");

    const auto memDdbLayout =
        IcuMacroV1Decoder<MemInstruction, 96>(
            IcuMacroQueueKind::Mem, kMemImage).ddb_layout();
    require(memDdbLayout.instruction_bits == 32
            && memDdbLayout.schedule_bits == 192
            && memDdbLayout.next_start_cycle_bits == 32
            && memDdbLayout.next_operand_bits == row_bits
            && memDdbLayout.expansion_state_bits == 6
            && memDdbLayout.delta_bits == 448
            && memDdbLayout.entry_bits == ddb_bits,
        "MEM DDB physical layout has the wrong bit width");

    using PipelinedFetchDecoder = IcuMacroV1Decoder<
        MemInstruction, 96, 2, 3, 64, 8, 8, 8, 1>;
    using NonPipelinedFetchDecoder = IcuMacroV1Decoder<
        MemInstruction, 96, 2, 3, 64, 8, 8, 8, 2>;
    static_assert(PipelinedFetchDecoder::imem_read_latency == 2);
    static_assert(
        PipelinedFetchDecoder::imem_request_initiation_interval == 1);
    PipelinedFetchDecoder pipelinedFetch(
        IcuMacroQueueKind::Mem, kMemImage);
    NonPipelinedFetchDecoder nonPipelinedFetch(
        IcuMacroQueueKind::Mem, kMemImage);
    std::size_t pipelinedContexts = 0;
    std::size_t nonPipelinedContexts = 0;
    for (std::size_t cycle = 0; cycle < 6; ++cycle) {
        if (pipelinedFetch.tick(true).has_value()) ++pipelinedContexts;
        if (nonPipelinedFetch.tick(true).has_value())
            ++nonPipelinedContexts;
    }
    require(pipelinedFetch.statistics().fetched_words == 3
            && nonPipelinedFetch.statistics().fetched_words == 2,
        "Macro i-MEM read latency is still coupled to request II");
    for (std::size_t cycle = 6;
         (!pipelinedFetch.done() || !nonPipelinedFetch.done()); ++cycle) {
        if (cycle > 128)
            throw std::runtime_error(
                "parameterized Macro fetch pipelines did not drain");
        if (!pipelinedFetch.done()
            && pipelinedFetch.tick(true).has_value())
            ++pipelinedContexts;
        if (!nonPipelinedFetch.done()
            && nonPipelinedFetch.tick(true).has_value())
            ++nonPipelinedContexts;
    }
    require(pipelinedContexts == 2 && nonPipelinedContexts == 2,
        "Macro fetch II changed decoded context semantics");

    const auto extended = decode_mem_image(kMemExtendedImage);
    require(extended.size() == 1,
        "extended MEM image produced the wrong context count");
    require(extended[0].instruction.opcode == MemOpcode::Read
            && extended[0].instruction.address == extended_row
            && extended[0].instruction.stream == 3,
        "extended MEM template reconstructed the wrong instruction");
    require(extended[0].schedule.start_cycle == 20
            && extended[0].schedule.inner_count == 4097
            && extended[0].schedule.inner_interval == 3
            && extended[0].schedule.inner_stride == -2
            && extended[0].schedule.outer_count == 2
            && extended[0].schedule.outer_interval == 20000
            && extended[0].schedule.outer_stride == 64,
        "extended MEM template reconstructed the wrong schedule");
    const auto extendedTiming = decode_statistics<MemInstruction, 96>(
        IcuMacroQueueKind::Mem, kMemExtendedImage);
    require(extendedTiming.decoder_active_cycles
                - extendedTiming.decoder_starvation_cycles
            == 10,
        "extended MEM template did not use prefix/payload/decode stages");

    using DirectDdbCommitDecoder = IcuMacroV1Decoder<
        MemInstruction, 96, 1, 3, 64, 1, 8, 1>;
    DirectDdbCommitDecoder directCommit(
        IcuMacroQueueKind::Mem, kMemImage);
    std::size_t directCommitContexts = 0;
    for (std::size_t cycle = 0; !directCommit.done(); ++cycle) {
        if (cycle > 64)
            throw std::runtime_error(
                "direct-commit Macro decoder did not finish");
        if (directCommit.tick(true).has_value()) ++directCommitContexts;
    }
    require(directCommitContexts == 2
            && directCommit.statistics().ddb_entries_committed == 2
            && directCommit.statistics().decoder_ddb_stall_cycles == 0,
        "direct DDB commit did not sustain same-cycle pop/push progress");

    DirectDdbCommitDecoder fullDdb(
        IcuMacroQueueKind::Mem, kMemImage);
    for (std::size_t cycle = 0; cycle < 32; ++cycle)
        static_cast<void>(fullDdb.tick(false));
    require(fullDdb.ddb_occupancy() == 1
            && fullDdb.pending_decoded_contexts() == 1
            && fullDdb.decoded_count() == 1
            && fullDdb.statistics().ddb_entries_committed == 1
            && fullDdb.statistics().decoder_ddb_stall_cycles != 0,
        "full DDB retained a hidden completed descriptor outside its depth");

    using TwoWordReservoirDecoder = IcuMacroV1Decoder<
        MemInstruction, 96, 1, 2, 64, 8, 8, 8>;
    static_assert(TwoWordReservoirDecoder::reservoir_words == 2);
    TwoWordReservoirDecoder twoWordReservoir(
        IcuMacroQueueKind::Mem, kMemImage);
    std::size_t twoWordContexts = 0;
    for (std::size_t cycle = 0; !twoWordReservoir.done(); ++cycle) {
        if (cycle > 64)
            throw std::runtime_error(
                "two-word-reservoir Macro decoder did not finish");
        if (twoWordReservoir.tick(true).has_value()) ++twoWordContexts;
    }
    require(twoWordContexts == 2
            && twoWordReservoir.statistics().peak_reservoir_bits <= 2 * 96,
        "two-word Macro reservoir changed decode semantics or overflowed");

    bool rejectedInfeasibleCapacity = false;
    try {
        IcuMacroV1Decoder<MemInstruction, 96> infeasible(
            IcuMacroQueueKind::Mem, kMemExtendedImage);
        for (std::size_t cycle = 0; cycle < 64 && !infeasible.done();
             ++cycle) {
            static_cast<void>(infeasible.tick(
                cycle, 1, 1, std::optional<std::size_t>{20}));
        }
    } catch (const StaticScheduleError&) {
        rejectedInfeasibleCapacity = true;
    }
    require(rejectedInfeasibleCapacity,
        "release-aware admission accepted an infeasible context lifetime");

    const auto compactEscape = decode_mem_image(kMemCompactEscapeImage);
    require(compactEscape.size() == 2
            && compactEscape[0].schedule.start_cycle == 1
            && compactEscape[1].schedule.start_cycle == 5
            && compactEscape[0].instruction.address == 10
            && compactEscape[1].instruction.address == 11,
        "compact delta escape decoded incorrectly");
    const auto compactEscapeTiming = decode_statistics<MemInstruction, 96>(
        IcuMacroQueueKind::Mem, kMemCompactEscapeImage);

    const auto wideEscape = decode_mem_image(kMemWideEscapeImage);
    require(wideEscape.size() == 2
            && wideEscape[0].schedule.start_cycle == 1
            && wideEscape[1].schedule.start_cycle == 5000000
            && wideEscape[0].instruction.address == 10
            && wideEscape[1].instruction.address == 11,
        "wide delta escape decoded incorrectly");
    const auto wideEscapeTiming = decode_statistics<MemInstruction, 96>(
        IcuMacroQueueKind::Mem, kMemWideEscapeImage);
    const auto compactEscapeService =
        compactEscapeTiming.decoder_active_cycles
        - compactEscapeTiming.decoder_starvation_cycles;
    const auto wideEscapeService = wideEscapeTiming.decoder_active_cycles
        - wideEscapeTiming.decoder_starvation_cycles;
    require(wideEscapeService == compactEscapeService + 1,
        "wide Delta payload did not use one extra stream-decode cycle");

    require(kMemImage[0].bit(0) && kMemImage[0].bit(1)
            && kMemImage[0].bit(2) && !kMemImage[0].bit(3)
            && !kMemImage[0].bit(4) && kMemImage[0].bit(5),
        "raw word does not map lane-0 bit 0 to the first stream bit");
    auto invalidControlImage = kMemImage;
    invalidControlImage[0].lanes[0] |= 0x10000000u;
    bool rejectedReservedControl = false;
    try {
        IcuMacroV1Decoder<MemInstruction, 96> invalid(
            IcuMacroQueueKind::Mem, invalidControlImage);
        for (std::size_t cycle = 0; cycle < 3; ++cycle)
            static_cast<void>(invalid.tick(true));
    } catch (const StaticScheduleError&) {
        rejectedReservedControl = true;
    }
    require(rejectedReservedControl,
        "raw Macro decoder accepted reserved control-word bits");

    // The MEM image is a hard-coded physical golden vector. It contains two
    // singleton reads with one dictionary transition and crosses a 96-bit
    // payload-word boundary:
    //   cycle 3: Read(address=100, stream=2)
    //   cycle 7: Read(address=101, stream=2)
    using ConstrainedMemQueue =
        DistributedIcuQueue<MemInstruction, 96, 16, 4, 1, 1>;
    ConstrainedMemQueue constrained;
    constrained.load_raw_macro(IcuMacroQueueKind::Mem, kMemImage);
    const auto constrainedPrimeCycles = prime(constrained);
    require(constrainedPrimeCycles >= kMemImage.size(),
        "raw MEM decoder fetched with infinite bandwidth");

    std::vector<std::pair<std::size_t, std::size_t>> memIssues;
    for (std::size_t cycle = 0; cycle <= 7; ++cycle) {
        if (const auto instruction = constrained.tick())
            memIssues.emplace_back(cycle, instruction->address);
    }
    require(memIssues
            == std::vector<std::pair<std::size_t, std::size_t>>{
                {3, 100}, {7, 101}},
        "raw MEM Macro image decoded or issued incorrectly");
    require(constrained.done(), "raw MEM Macro queue did not complete");
    require(constrained.queued_count() == 0,
        "completed raw MEM Macro queue retained duplicate work accounting");
    require(constrained.macro_decoder_statistics().fetched_words == 3,
        "raw MEM decoder fetched the wrong number of physical words");
    require(constrained.macro_decoder_statistics().decoded_contexts == 2,
        "raw MEM decoder produced the wrong number of contexts");
    require(constrained.macro_decoder_statistics().context_stall_cycles >= 2,
        "raw MEM admission did not model context-full backpressure");
    require(constrained.macro_decoder_statistics()
                .capacity_feasible_wait_cycles
            >= 2,
        "raw MEM admission did not identify a safe release-aware wait");
    require(constrained.macro_decoder_statistics().ddb_entries_committed != 0
            && constrained.macro_decoder_statistics().descriptor_count != 0,
        "raw MEM frontend bypassed the decoded descriptor buffer");
    require(constrained.macro_decoder_statistics().payload_bits_consumed != 0
            && constrained.macro_decoder_statistics().decoder_active_cycles
                != 0,
        "raw MEM frontend did not expose cycle-accurate parser work");
    require(constrained.peak_active_macros() == 1,
        "raw MEM decoder exceeded the finite context RAM");

    InstructionControlUnit icu;
    for (std::size_t address = 0; address < kMemImage.size(); ++address)
        icu.write_mem_raw_macro_imem(0, address, kMemImage[address]);
    icu.configure_mem_raw_macro_imem(0, kMemImage.size());

    const auto primeCycles = icu.prime_raw_macro_frontends();
    require(primeCycles >= 3,
        "system raw Macro frontend did not model fixed-width fetch cycles");

    std::vector<std::pair<std::size_t, std::size_t>> systemMemIssues;
    for (std::size_t cycle = 0; cycle <= 7; ++cycle) {
        if (const auto instruction = icu.mem_iq(0).tick())
            systemMemIssues.emplace_back(cycle, instruction->address);
    }

    require(systemMemIssues
            == std::vector<std::pair<std::size_t, std::size_t>>{
                {3, 100}, {7, 101}},
        "system raw MEM write API changed the decoded schedule");
    const auto statistics = icu.frontend_statistics();
    require(statistics.imem_entries == kMemImage.size(),
        "raw Macro statistics did not count physical i-MEM words");
    require(statistics.fetched_entries == kMemImage.size(),
        "raw Macro statistics reported the wrong fetch count");
    require(statistics.decoded_macro_contexts == 2,
        "raw Macro statistics reported the wrong decoded-context count");
    require(statistics.peak_macro_reservoir_bits != 0,
        "raw Macro statistics did not expose reservoir occupancy");
    require(statistics.macro_fetched_words == kMemImage.size()
            && statistics.macro_decoder_active_cycles != 0,
        "raw Macro aggregate statistics omitted fetch or decoder activity");

    const auto queueStatistics = icu.macro_queue_frontend_statistics();
    require(queueStatistics.size() == 1,
        "raw Macro statistics did not report every configured queue");
    const auto findQueue = [&](IcuMacroQueueKind kind) {
        return std::find_if(queueStatistics.begin(), queueStatistics.end(),
            [&](const IcuMacroQueueFrontendStatistics& queue) {
                return queue.kind == kind && queue.queue_index == 0;
            });
    };
    const auto memQueue = findQueue(IcuMacroQueueKind::Mem);
    require(memQueue != queueStatistics.end(),
        "raw Macro per-queue statistics lost a queue identity");
    require(memQueue->decoder.decoded_contexts == 2,
        "raw Macro per-queue statistics reported wrong context counts");
    require(memQueue->active_context_bits == 256,
        "raw Macro per-queue statistics reported the wrong context width");
    require(memQueue->ddb_entry_bits == ddb_bits,
        "raw Macro per-queue statistics reported wrong DDB layouts");

    std::cout << "icu_raw_macro_decoder_test passed: prime_cycles="
              << primeCycles
              << " mem_context_stalls="
              << constrained.macro_decoder_statistics().context_stall_cycles
              << '\n';
    return 0;
} catch (const std::exception& error) {
    std::cerr << "icu_raw_macro_decoder_test failed: "
              << error.what() << '\n';
    return 1;
}
