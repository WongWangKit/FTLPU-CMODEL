#include "ftlpu/sxm/slice.hpp"
#include "ftlpu/system/icu.hpp"
#include "ftlpu/system/tsp_slice_system.hpp"
#include <iostream>
#include <memory>
#include <source_location>
#include <stdexcept>
using namespace ftlpu;
void check(bool v, std::source_location loc = std::source_location::current()) {
    if (!v)
        throw std::runtime_error("FIFO transpose regression failed at line " + std::to_string(loc.line()));
}
void run(bool reverse, std::size_t gap) {
    constexpr auto N = sxm_fifo::width;
    auto slice =
        SxmSlice(SxmStreamPortMap::BetweenColumns(0, 1, 1, 0), SxmTransposeArchitecture::Fifo);
    StreamRegisterFabric fabric(2);
    const auto direction = reverse ? StreamDirection::West : StreamDirection::East;
    const std::size_t offset = reverse ? hw::kStreamsPerDirection : 0, in = reverse ? 1 : 0,
                      out = reverse ? 0 : 1;
    const auto original =
        SxmInstruction::FifoTranspose({offset}, {offset + 2});
    // Several pool wraps, with adjacent waves or a gap between commands.
    constexpr std::size_t repeats = 7;
    std::array<std::size_t, repeats> starts{};
    for (std::size_t i=0; i<repeats; ++i) starts[i] = i*(N+gap);
    const auto at_start = [&](std::size_t t) {
        return t % (N+gap) == 0 && t<=starts.back();
    };
    std::vector<IcuRawImemWord96> image(2);
    image[0].lanes[0] = 0x17; // Enabled Macro v1 with one descriptor.
    std::size_t bit_offset = 96;
    auto write = [&](std::uint64_t value, unsigned width) {
        for (unsigned bit = 0; bit < width; ++bit, ++bit_offset) {
            if (bit_offset / 96 == image.size())
                image.emplace_back();
            image[bit_offset / 96].lanes[(bit_offset % 96) / 32] |=
                static_cast<std::uint32_t>((value >> bit) & 1u) << (bit_offset % 32);
        }
    };
    write(0, 3);
    write(0, 32); // Empty dictionary, first issue at cycle 0.
    write(0, 1);
    const auto interval = N + gap;
    const bool extended = interval > 256;
    write(extended, 1);
    write(isa::encode_sxm_stream_operand(original), isa::kSxmStreamOperandBits);
    if (extended) {
        write(repeats, 32); write(interval, 32); write(0, 32);
        write(1, 32); write(1, 32); write(0, 32);
        write(0, 2); // No induction.
    } else {
        write(1, 2); write(0, 2); // Inner loop, no induction.
        write(repeats-1, 11); write(interval - 1, 8); write(0, 10);
    }
    auto icu = std::make_unique<InstructionControlUnit>();
    auto& queue = icu->sxm_transpose_iq(Hemisphere::East);
    using Decoder = IcuMacroV1Decoder<SxmInstruction, 96>;
    auto rejects_macro = [&](IcuMacroQueueKind kind) {
        try { Decoder decoder(kind, image); }
        catch (const std::invalid_argument&) { return true; }
        return false;
    };
    check(rejects_macro(IcuMacroQueueKind::SxmPermute));
    check(rejects_macro(IcuMacroQueueKind::SxmTranspose) == !hw::config::kSxmUseFifo);
    if constexpr (hw::config::kSxmUseFifo) {
        if (reverse) {
            queue.load_raw_macro(IcuMacroQueueKind::SxmTranspose, image);
            check(!icu->raw_macro_frontends_ready());
            check(icu->prime_raw_macro_frontends() > 0 && queue.raw_macro_ready());
        } else {
            queue.push_instruction(original);
            queue.push_repeat({repeats-1, interval, 0});
        }
    } else {
        bool refused = false;
        try { queue.push_instruction(original); } catch (const std::invalid_argument&) { refused = true; }
        check(refused);
    }
    const auto stats = icu->macro_queue_frontend_statistics();
    if (reverse && hw::config::kSxmUseFifo) {
        check(stats.size() == 1 && stats[0].kind == IcuMacroQueueKind::SxmTranspose);
        check(stats[0].queue_index == hemisphere_index(Hemisphere::East));
    } else {
        check(stats.empty());
    }
    auto value = [](std::size_t tile, std::size_t r, std::size_t c) {
        return static_cast<unsigned>((tile * 1723 + r * 43 + c * 7) & 65535);
    };
    auto inject = [&](std::size_t t) {
        for (std::size_t k = 0; k < repeats; k++)
            for (std::size_t sl = 0; sl < hw::kTileRows; sl++) {
                if (t < starts[k] + sl || t >= starts[k] + sl + N)
                    continue;
                auto row = t - starts[k] - sl;
                for (std::size_t p = 0; p < 2; p++) {
                    StreamTileSegment seg{};
                    for (std::size_t l = 0; l < hw::kLanesPerTile; l++) {
                        auto col = sl * hw::kLanesPerTile + l;
                        seg[l] = StreamCell::Valid(
                            static_cast<std::uint8_t>(value(k, row, col) >> (8 * p)), col == N - 1,
                            1000 * k + row);
                    }
                    StreamOutputPort(fabric, in, direction, "test source")
                        .write_segment(sl, p, seg);
                }
            }
    };
    fabric.begin_cycle();
    inject(0);
    fabric.commit_cycle();
    std::size_t checked = 0;
    for (std::size_t t = 0; t <= starts.back() + sxm_fifo::execution_cycles; t++) {
        fabric.begin_cycle();
        std::optional<SxmInstruction> issued;
        if constexpr (hw::config::kSxmUseFifo)
            issued = queue.tick();
        else if (at_start(t))
            issued = isa::decode_sxm_packet(isa::encode_sxm_packet(original));
        if (issued) {
            check(at_start(t));
            check(slice.can_issue(*issued));
            slice.issue(*issued);
            check(!slice.can_issue(*issued));
            check(!slice.can_issue(SxmInstruction::LocalTranspose({0}, {4})));
        }
        slice.evaluate(fabric);
        inject(t + 1);
        fabric.commit_cycle();
        for (std::size_t sl = 0; sl < hw::kTileRows; sl++) {
            std::optional<std::pair<std::size_t, std::size_t>> expected;
            for (std::size_t k = 0; k < repeats; k++) {
                auto first = starts[k] + sxm_fifo::output_offset + sl;
                if (t >= first && t < first + N)
                    expected = {{k, t - first}};
            }
            for (std::size_t p = 0; p < 2; p++)
                for (std::size_t l = 0; l < hw::kLanesPerTile; l++) {
                    auto cell = fabric.cell(out, sl, l, StreamId::from_packed(offset + 2 + p));
                    check(cell.valid == expected.has_value());
                    if (expected) {
                        auto [k, col] = *expected;
                        auto row = sl * hw::kLanesPerTile + l;
                        check(cell.data ==
                              static_cast<std::uint8_t>(value(k, row, col) >> (8 * p)));
                        check(cell.last == (col == N - 1));
                        check(cell.vector_tag == 1000 * k + row);
                        checked++;
                    }
                }
        }
    }
    check(checked == repeats * N * N * 2);
    check(slice.idle());
    slice.reset();
    check(slice.cycle() == 0 && slice.idle());
}
// Verify the routing rule independently of the target selected by CMake.
// Each occupied wire must write a different register at most one SL away.
void check_interval_routes() {
    for (int count = 1; count <= 32; ++count) {
        for (int sum = 0; sum <= 2 * (count - 1); ++sum) {
            std::vector<int> wires(count, -1);
            for (int sl = 0; sl < count; ++sl)
                if (sum - sl >= 0 && sum - sl < count)
                    wires[sl] = sl;
            for (int stage = 0; stage < count; ++stage) {
                std::vector<int> next(count, -1);
                for (int sl = 0; sl < count; ++sl) {
                    if (wires[sl] < 0)
                        continue;
                    const int dst = sxm_fifo::interval_exchange_port(stage, sl, sum, count);
                    check(dst >= 0 && dst < count && dst >= sl - 1 && dst <= sl + 1);
                    check(next[dst] == -1);
                    next[dst] = wires[sl];
                }
                wires.swap(next);
            }
            for (int sl = 0; sl < count; ++sl) {
                const int source = sum - sl;
                check(wires[sl] == (source >= 0 && source < count ? source : -1));
            }
        }
    }
}
int main() try {
    static_assert(sxm_fifo::input_delay(0) == 0);
    static_assert(sxm_fifo::output_delay(sxm_fifo::superlanes - 1) == 0);
    static_assert(sxm_fifo::output_offset == sxm_fifo::width + (sxm_fifo::binary_exchange ? 0 : 1));
    check_interval_routes();
    {
        auto system = std::make_unique<TspSliceSystem>();
        for (auto half : {Hemisphere::East, Hemisphere::West})
            check(system->sxm_unit(half).transpose_architecture() == kDefaultSxmArchitecture);
    }

    for (bool reverse : {false, true})
        for (std::size_t gap : {0u, 1u, 7u, 13u})
            run(reverse, gap);
    SxmSlice slice(SxmStreamPortMap::SameDirection(0, 1), SxmTransposeArchitecture::Fifo);
    auto command = SxmInstruction::FifoTranspose({0}, {2});
    SxmSlice configured(SxmStreamPortMap::SameDirection(0, 1));
    check(configured.transpose_architecture() == kDefaultSxmArchitecture);
    check(configured.can_issue(command) == hw::config::kSxmUseFifo);
    SxmSlice mem(SxmStreamPortMap::SameDirection(0, 1), SxmTransposeArchitecture::MemBuffered);
    check(!mem.can_issue(command));
    bool rejected = false;
    try { mem.issue(command); } catch (const std::invalid_argument&) { rejected = true; }
    check(rejected && mem.idle());
    auto malformed = command;
    malformed.src_streams[1].stream = 7;
    rejected = false;
    try { slice.issue(malformed); } catch (const std::invalid_argument&) { rejected = true; }
    check(rejected && slice.idle());
    for (int sl = 0; sl < sxm_fifo::superlanes; ++sl) {
        check(sxm_fifo::input_delay(sl) == sl * (sxm_fifo::lanes - 1));
        check(sxm_fifo::output_delay(sl) == sxm_fifo::input_delay(sxm_fifo::superlanes - 1 - sl));
    }
    slice.issue(SxmInstruction::LocalTranspose({0}, {4}));
    check(!slice.can_issue(command));
    bool conflict = false;
    try {
        slice.issue(command);
    } catch (const std::logic_error &) {
        conflict = true;
    }
    check(conflict);
    slice.reset();
    check(slice.can_issue(command));
    slice.issue(command);
    StreamRegisterFabric missing(2);
    missing.begin_cycle();
    bool threw = false;
    try {
        slice.evaluate(missing);
    } catch (const std::logic_error &) {
        threw = true;
    }
    check(threw);
    check(slice.cycle() == 0);
    slice.reset();
    check(slice.idle());
    std::cout << "FIFO transpose checked data, tags, SL skew, consecutive tiles, gaps, both "
                 "directions, reset and missing input\n";
} catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
}
