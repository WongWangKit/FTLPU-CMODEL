#include "ftlpu/icu/distributed_queue.hpp"
#include "ftlpu/system/icu.hpp"

#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

void require(bool condition, const char* message)
{
    if (!condition) throw std::runtime_error(message);
}

void packed_fields()
{
    using Context = ftlpu::IcuPackedActiveMacroContext256;
    for (std::size_t width = 0; width <= 64; ++width) {
        const auto mask = width == 64 ? UINT64_MAX : (std::uint64_t{1} << width) - 1;
        for (std::size_t offset = 0; offset + width <= Context::bit_count; ++offset) {
            Context context;
            context.words.fill(0xa35bc912u);
            auto expected = context.words;
            const auto value = std::uint64_t{0xa4ed2fc7185b60d3ULL} & mask;
            for (std::size_t i = 0; i < width; ++i) {
                const auto bit = offset + i;
                auto& word = expected[bit / 32];
                word &= ~(std::uint32_t{1} << (bit % 32));
                word |= static_cast<std::uint32_t>((value >> i) & 1u) << (bit % 32);
            }
            context.write(offset, width, value);
            require(context.words == expected && context.read(offset, width) == value,
                    "packed macro field changed adjacent bits or bit order");
        }
    }
    Context context;
    bool rejected = false;
    try { context.write(255, 2, 1); } catch (const std::logic_error&) { rejected = true; }
    require(rejected, "out-of-range packed macro field was accepted");
}

} // namespace

int main()
try {
    using namespace ftlpu;
    packed_fields();
    using Queue = DistributedIcuQueue<MemInstruction, 96, 32, 8>;
    auto prime = [](auto& q) {
        for (unsigned n = 0; !q.raw_macro_ready(); ++n) {
            require(n < 1024, "MEM macro priming stalled");
            q.prefetch_raw_macro();
        }
    };
    // Empty native queues still expose every RUN edge and retain their
    // exact current cycle on any number of intervening HOLD edges.
    Queue empty;
    for (unsigned i = 0; i < 64; ++i) {
        require(!empty.dispatch_next() && empty.last_trace().cycle == i &&
                empty.last_trace().action == IcuQueueAction::Idle,
                "empty native clock diverged");
        empty.hold_compute_cycle();
        empty.hold_compute_cycle();
        require(empty.last_trace().cycle == i + 1 && empty.cycle() == i + 1 &&
                empty.last_trace().action == IcuQueueAction::ProgramPaused &&
                !empty.last_trace().issue_pc && !empty.last_trace().fetch_completed_pc,
                "empty native queue failed to hold");
    }
    empty.reset();
    empty.append_program(MemInstruction::Read(33, 0));
    auto firstAfterReset = empty.dispatch_next();
    require(firstAfterReset && firstAfterReset->address == 33 && !empty.dispatch_next() &&
            !empty.last_trace().issue_pc && empty.cycle() == 2,
            "empty cache survived replacement or retained issue");
    empty.dispatch_into(firstAfterReset);
    require(!firstAfterReset && empty.last_trace().cycle == 2 && empty.cycle() == 3,
            "quiet native dispatch published a previous instruction");
    Queue queue;
    queue.push_macro(IcuMacroSchedule {
        3, 3, 2, 1, 2, 8, 16,
        IcuInductionTarget::MemAddress,
    }, MemInstruction::Read(100, 0));

    prime(queue);
    std::vector<std::pair<std::size_t, std::size_t>> issues;
    for (std::size_t cycle = 0; cycle < 16; ++cycle) {
        std::optional<MemInstruction> instruction;
        queue.dispatch_into(instruction);
        if (instruction) issues.emplace_back(cycle, instruction->address);
    }
    require(issues == std::vector<std::pair<std::size_t, std::size_t>> {
        {3, 100}, {5, 101}, {7, 102},
        {11, 116}, {13, 117}, {15, 118}},
        "ICU macro emitted incorrect cycles or addresses");
    require(queue.done(), "ICU macro queue did not complete");

    // Alternating stream identifiers force separate descriptors. The
    // admission window remains closed for many wheel revolutions.
    // Use the target's physical queue for this longer image. The compact
    // 32-word fixture above is only for the two short sequences.
    InstructionControlUnit::MemIcu scalar, events;
    constexpr std::size_t records = 11;
    for (std::size_t i = 0; i < records; ++i) {
        const IcuMacroSchedule schedule{1000 + 100 * i, 2, 2, 1, 1, 1, 0,
                                         IcuInductionTarget::MemAddress};
        for (auto* q : {&scalar, &events})
            q->push_macro(schedule, MemInstruction::Read(100 + i, i % 2));
    }
    prime(scalar);
    prime(events);
    std::size_t batches = 0, skipped = 0;
    while (events.cycle() < 3000) {
        const auto gap = events.quiet_edges(3000 - events.cycle());
        if (gap) {
            for (std::size_t n = 0; n < gap; ++n)
                require(!scalar.tick(), "skipped a MEM issue");
            events.advance_quiet(gap);
            skipped += gap;
        } else {
            auto a = scalar.tick(), b = events.tick(&batches);
            require(bool(a) == bool(b) && (!a || a->address == b->address),
                    "different raw macro issue");
        }
    }
    const auto& a = scalar.macro_decoder_statistics();
    const auto& b = events.macro_decoder_statistics();
    require(skipped > 0 && a.decoder_ddb_stall_cycles > 0 && batches == records && events.done() && scalar.done() &&
            a.cycles == b.cycles && a.ddb_occupancy_samples == b.ddb_occupancy_samples &&
            a.decoder_ddb_stall_cycles == b.decoder_ddb_stall_cycles &&
            a.reservoir_occupancy_bit_samples == b.reservoir_occupancy_bit_samples &&
            a.timing_window_block_cycles == b.timing_window_block_cycles &&
            a.active_occupancy_samples == b.active_occupancy_samples,
            "Fast changed decoder timing or accounting");

    Queue interleaved;
    interleaved.push_macro(IcuMacroSchedule {
        3, 3, 4, 1, 1, 1, 0,
        IcuInductionTarget::MemAddress,
    }, MemInstruction::Read(100, 0));
    interleaved.push_macro(IcuMacroSchedule {
        4, 3, 4, 1, 1, 1, 0,
        IcuInductionTarget::MemAddress,
    }, MemInstruction::Read(200, 1));
    prime(interleaved);
    issues.clear();
    for (std::size_t cycle = 0; cycle < 13; ++cycle) {
        if (const auto instruction = interleaved.tick())
            issues.emplace_back(cycle, instruction->address);
    }
    require(issues == std::vector<std::pair<std::size_t, std::size_t>> {
        {3, 100}, {4, 200}, {7, 101},
        {8, 201}, {11, 102}, {12, 202}},
        "ICU did not interleave independent macro descriptors");
    require(interleaved.done(), "interleaved macro queue did not complete");
    require(interleaved.peak_active_macros() == 2,
        "interleaved macro peak-context count is incorrect");

    static_assert(hw::kIcuMemMacroContextBits == 256);

    using MemContextCodec = IcuActiveMacroContextCodec256<MemInstruction>;
    const IcuMacroSchedule wideCountSchedule {
        20, 4097, 3, 0, 2, 20000, 1,
        IcuInductionTarget::MemAddress,
    };
    const auto packedContext = MemContextCodec::pack_initial(
        wideCountSchedule, MemInstruction::Read(100, 3));
    require(MemContextCodec::valid(packedContext),
        "packed Active Context did not set its physical valid bit");
    require(packedContext.words[6] == 20
            && packedContext.words[7] == 32308,
        "packed Active Context did not expose next/final cycles in words 6/7");
    auto unpackedContext = MemContextCodec::unpack(packedContext);
    require(unpackedContext.instruction.address == 100
            && unpackedContext.instruction.stream == 3
            && unpackedContext.inner_count == 4097
            && unpackedContext.inner_remaining == 4097
            && unpackedContext.outer_remaining == 2
            && unpackedContext.inner_interval == 3
            && unpackedContext.outer_residual == 7712
            && unpackedContext.inner_operand_step == 0
            && unpackedContext.row_transition_step == 1
            && unpackedContext.next_issue_cycle == 20
            && unpackedContext.final_issue_cycle == 32308,
        "256-bit Active Context round-trip changed its physical state");
    require(MemContextCodec::pack(unpackedContext).words
            == packedContext.words,
        "Active Context pack(unpack(bits)) is not bit-exact");
    require(!MemContextCodec::advance_after_issue(unpackedContext)
            && unpackedContext.inner_remaining == 4096
            && unpackedContext.next_issue_cycle == 23,
        "packed Active Context did not advance its inner state");
    // Compare the complete RAM image on every edge, including row changes,
    // signed affine updates, non-power-of-two periods and maximum counts.
    auto compare_cursor = [](const IcuMacroSchedule& schedule) {
        const auto image = MemContextCodec::pack_initial(schedule, MemInstruction::Read(100,3));
        MemContextCodec::IssueCursor cursor(image);
        auto reference = MemContextCodec::unpack(image);
        for (;;) {
            require(cursor.image().words == MemContextCodec::pack(reference).words &&
                    cursor.instruction().address == reference.instruction.address,
                    "incremental issue changed physical context");
            const bool done = MemContextCodec::advance_after_issue(reference);
            require(cursor.advance() == done, "incremental issue changed release");
            if (done) break;
        }
    };
    compare_cursor(wideCountSchedule);
    compare_cursor({0, 65536, 1, 0, 1, 65536, 0, IcuInductionTarget::None});
    for (int stride=-2; stride<=2; ++stride)
        for (int delta=-3; delta<=3; ++delta)
            compare_cursor({3, 23, 5, stride, 7, 123, delta, IcuInductionTarget::MemAddress});

    const auto maximumCountContext = MemContextCodec::unpack(
        MemContextCodec::pack_initial(
            IcuMacroSchedule {0, 65536, 1, 0, 1, 1, 0,
                IcuInductionTarget::MemAddress},
            MemInstruction::Read(0, 0)));
    require(maximumCountContext.inner_count == 65536,
        "Active Context did not preserve the maximum 16-bit count");

    bool countWidthEnforced = false;
    try {
        static_cast<void>(MemContextCodec::pack_initial(
            IcuMacroSchedule {0, 65537, 1, 0, 1, 1, 0,
                IcuInductionTarget::MemAddress},
            MemInstruction::Read(0, 0)));
    } catch (const StaticScheduleError&) {
        countWidthEnforced = true;
    }
    require(countWidthEnforced,
        "Active Context accepted a count outside its 16-bit field");

    bool operandRangeEnforced = false;
    try {
        static_cast<void>(MemContextCodec::pack_initial(
            IcuMacroSchedule {0, 2, 1, -1, 1, 1, 0,
                IcuInductionTarget::MemAddress},
            MemInstruction::Read(0, 0)));
    } catch (const StaticScheduleError&) {
        operandRangeEnforced = true;
    }
    require(operandRangeEnforced,
        "Active Context accepted an out-of-range affine operand");

    Queue cycleWidth;
    bool cycleWidthEnforced = false;
    try {
        cycleWidth.push_macro(IcuMacroSchedule {
            static_cast<std::size_t>(
                std::numeric_limits<std::uint32_t>::max()) + 1,
            1, 1, 0, 1, 1, 0,
            IcuInductionTarget::MemAddress,
        }, MemInstruction::Read(0, 0));
    } catch (const StaticScheduleError&) {
        cycleWidthEnforced = true;
    }
    require(cycleWidthEnforced,
        "Macro scheduler accepted a cycle outside its 32-bit compare key");

    using Flat40Queue =
        DistributedIcuQueue<MemInstruction, 96, 256, 64, 1, 40>;
    Flat40Queue flat40;
    // Leave time for each extended descriptor to cross the bitstream
    // decoder while all forty contexts still hold their second issue.
    constexpr std::size_t first = 32, spacing = 16;
    for (std::size_t context = 0; context < 41; ++context) {
        flat40.push_macro(IcuMacroSchedule {
            first + context * spacing, 2, 1000, 1, 1, 1, 0,
            IcuInductionTarget::MemAddress,
        }, MemInstruction::Read(500 + context, 0));
    }
    prime(flat40);
    for (std::size_t cycle = 0; cycle <= first + 39 * spacing; ++cycle)
        static_cast<void>(flat40.tick());
    require(flat40.peak_active_macros() == 40,
        "flat Macro scheduler did not populate all 40 physical entries");
    bool flat40Overflow = false;
    try {
        while (flat40.cycle() <= first + 40 * spacing)
            static_cast<void>(flat40.tick());
    } catch (const StaticScheduleError&) {
        flat40Overflow = true;
    }
    require(flat40Overflow,
        "flat Macro scheduler accepted a 41st live context");

    Queue collision;
    collision.push_macro(IcuMacroSchedule {
        3, 1, 1, 0, 1, 1, 0,
        IcuInductionTarget::MemAddress,
    }, MemInstruction::Read(300, 0));
    collision.push_macro(IcuMacroSchedule {
        3, 1, 1, 0, 1, 1, 0,
        IcuInductionTarget::MemAddress,
    }, MemInstruction::Read(400, 0));
    bool collisionDetected = false;
    try {
        prime(collision);
        for (std::size_t cycle = 0; cycle <= 3; ++cycle)
            static_cast<void>(collision.tick());
    } catch (const StaticScheduleError&) {
        collisionDetected = true;
    }
    require(collisionDetected,
        "flat Macro scheduler did not reject a multi-match cycle");
    bool lateDetected = false;
    try {
        static_cast<void>(collision.tick());
    } catch (const StaticScheduleError&) {
        lateDetected = true;
    }
    require(lateDetected,
        "flat Macro scheduler dynamically delayed a missed issue cycle");

    using OneContextQueue =
        DistributedIcuQueue<MemInstruction, 96, 32, 8, 1, 1>;
    OneContextQueue constrained;
    constrained.push_macro(IcuMacroSchedule {
        3, 3, 4, 1, 1, 1, 0,
        IcuInductionTarget::MemAddress,
    }, MemInstruction::Read(100, 0));
    constrained.push_macro(IcuMacroSchedule {
        4, 3, 4, 1, 1, 1, 0,
        IcuInductionTarget::MemAddress,
    }, MemInstruction::Read(200, 1));
    bool contextOverflow = false;
    try {
        prime(constrained);
        for (std::size_t cycle = 0; cycle < 6; ++cycle)
            (void)constrained.tick();
    } catch (const StaticScheduleError&) {
        contextOverflow = true;
    }
    require(contextOverflow,
        "finite ICU Macro context capacity was not enforced");

    std::cout << "icu_macro_schedule_test passed\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << "icu_macro_schedule_test failed: " << error.what() << '\n';
    return 1;
}
