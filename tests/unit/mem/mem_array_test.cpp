#include "ftlpu/mem/mem_array.hpp"

#include <cassert>
#include <cstdint>
#include <memory>

namespace {
#ifdef FTLPU_TEST_MEM_R1
constexpr auto kReadTiming = ftlpu::MemArrayModel::ReadTiming::RegisteredR1;
constexpr std::size_t kReadLatency = 1;
#else
constexpr auto kReadTiming = ftlpu::MemArrayModel::ReadTiming::Main;
constexpr std::size_t kReadLatency = 0;
#endif
}

int main()
{
    constexpr std::size_t kMemSlice = 8; // group 2: east input SR2, east output SR3
    constexpr std::size_t kAddress = 64;
    const auto stream = ftlpu::StreamId::East(5);
    // The 20-Superlane model exceeds a small host stack across these fixtures.
    auto storage = std::make_unique<ftlpu::MemArrayModel>(ftlpu::MemStreamPortMap::BetweenBoundaries(),
        ftlpu::MemArrayModel::MissingStreamPolicy::Error, kReadTiming);
    auto& mem = *storage;

    // Read the last complete group, alternating diagonal and ordinary reads.
    // A phase wrap must stay in this group in both Main and RegisteredR1.
    {
        constexpr auto layers = ftlpu::hw::kTileRows;
        constexpr auto base = (ftlpu::hw::kSramDepthRows / layers - 1) * layers;
        constexpr auto bank = ftlpu::hw::kMemBanksPerSlice - 1;
        ftlpu::StreamRegisterFabric fabric(ftlpu::hw::kMemBoundaryStreamRegisterColumns);
        for (std::size_t sl=0; sl<layers; ++sl)
            for (std::size_t phase=0; phase<layers; ++phase)
                mem.set_sram_lane_byte(kMemSlice,bank,sl,base+phase,0,
                    static_cast<std::uint8_t>(sl*layers+phase));
        const auto col = mem.ports().output_column(kMemSlice,stream.direction());
        for (std::size_t t=0; t<3*layers+kReadLatency; ++t) {
            if (t<2*layers) {
                const auto row = base + t/2;
                mem.enqueue_instruction(kMemSlice,bank,t%2
                    ? ftlpu::MemInstruction::Read(row,stream)
                    : ftlpu::MemInstruction::DiagonalRead(row,stream));
            }
            fabric.begin_cycle();
            mem.evaluate(fabric);
            fabric.stage_linear_links();
            fabric.commit_cycle();
            for (std::size_t sl=0; sl<layers; ++sl) {
                const auto cell = fabric.cell(col,sl,0,stream);
                if (t<sl+kReadLatency || t>=sl+kReadLatency+2*layers) {
                    assert(!cell.valid);
                    continue;
                }
                const auto issue = t-sl-kReadLatency;
                const auto phase = (issue/2 + (issue%2 ? 0 : sl))%layers;
                assert(cell.valid && cell.data == static_cast<std::uint8_t>(sl*layers+phase));
            }
        }
    }

    {
        ftlpu::StreamRegisterFabric fabric(ftlpu::hw::kMemBoundaryStreamRegisterColumns);
        mem.reset();
        constexpr std::size_t kTile = ftlpu::hw::kTileRows - 1;

        for (std::size_t lane = 0; lane < ftlpu::hw::kLanesPerTile; ++lane) {
            mem.set_sram_lane_byte(
                kMemSlice,
                kTile,
                kAddress,
                lane,
                static_cast<std::uint8_t>(100 + lane));
        }

        // Main commits at the sampling edge; explicit R1 adds one response edge.
        mem.enqueue_instruction(kMemSlice, ftlpu::MemInstruction::Read(kAddress, stream));
        for (std::size_t cycle = 0; cycle <= kTile + kReadLatency; ++cycle) {
            fabric.begin_cycle();
            mem.evaluate(fabric);
            if (kReadLatency != 0 && cycle == kTile) {
                assert(mem.read_responses().back().tile == kTile);
                assert(!fabric.staged_segment_valid(3, kTile, stream));
            }
            fabric.stage_linear_links();
            fabric.commit_cycle();
        }

        const auto source_column = mem.ports().output_column(kMemSlice, stream.direction());
        assert(mem.ports().input_column(kMemSlice, stream.direction()) == 2);
        assert(source_column == 3);
        for (std::size_t lane = 0; lane < ftlpu::hw::kLanesPerTile; ++lane) {
            const auto& cell = fabric.cell(source_column, kTile, lane, stream);
            assert(cell.valid);
            assert(cell.data == static_cast<std::uint8_t>(100 + lane));
        }
    }

    {
        ftlpu::StreamRegisterFabric fabric(ftlpu::hw::kMemBoundaryStreamRegisterColumns);
        mem.reset();
        constexpr std::size_t kWriteAddress = 128;
        constexpr std::size_t kWriteIssueCycle = 3; // source SR boundary is column 2

        // Inject tile t at cycle t. It reaches SR2 at cycle t+3, exactly when
        // the Write issued at cycle 3 reaches tile t.
        for (std::size_t cycle = 0;
             cycle < kWriteIssueCycle + ftlpu::hw::kTileRows;
             ++cycle) {
            if (cycle == kWriteIssueCycle) {
                mem.enqueue_instruction(
                    kMemSlice,
                    ftlpu::MemInstruction::Write(kWriteAddress, stream));
            }

            fabric.begin_cycle();
            mem.evaluate(fabric);
            fabric.stage_linear_links();

            if (cycle < ftlpu::hw::kTileRows) {
                ftlpu::StreamPayloadTileSegment bytes{};
                for (std::size_t lane = 0; lane < ftlpu::hw::kLanesPerTile; ++lane) {
                    bytes[lane] = static_cast<std::uint8_t>(cycle * 16 + lane);
                }
                fabric.stage_payload_segment(
                    0,
                    cycle,
                    stream,
                    bytes,
                    cycle,
                    "test source");
            }
            fabric.commit_cycle();
        }

        for (std::size_t tile = 0; tile < ftlpu::hw::kTileRows; ++tile) {
            for (std::size_t lane = 0; lane < ftlpu::hw::kLanesPerTile; ++lane) {
                assert(mem.sram_lane_byte(kMemSlice, tile, kWriteAddress, lane)
                    == static_cast<std::uint8_t>(tile * 16 + lane));
            }
        }
    }

    {
        ftlpu::StreamRegisterFabric fabric(ftlpu::hw::kMemBoundaryStreamRegisterColumns);
        mem.reset();
        constexpr std::size_t kWriteAddress = 160;
        constexpr std::size_t kWriteIssueCycle = 3;
        constexpr std::size_t kLastTile = ftlpu::hw::kTileRows - 1;

        for (std::size_t cycle = 0;
             cycle < kWriteIssueCycle + ftlpu::hw::kTileRows;
             ++cycle) {
            if (cycle == kWriteIssueCycle) {
                mem.enqueue_instruction(
                    kMemSlice,
                    ftlpu::MemInstruction::WriteTap(kWriteAddress, stream));
            }

            fabric.begin_cycle();
            mem.evaluate(fabric);
            fabric.stage_linear_links();
            if (cycle < ftlpu::hw::kTileRows) {
                ftlpu::StreamPayloadTileSegment bytes{};
                for (std::size_t lane = 0; lane < ftlpu::hw::kLanesPerTile; ++lane) {
                    bytes[lane] = static_cast<std::uint8_t>(0x60 + cycle * 8 + lane);
                }
                fabric.stage_payload_segment(
                    0, cycle, stream, bytes, cycle, "tap source");
            }
            fabric.commit_cycle();
        }

        for (std::size_t tile = 0; tile < ftlpu::hw::kTileRows; ++tile) {
            for (std::size_t lane = 0; lane < ftlpu::hw::kLanesPerTile; ++lane) {
                assert(mem.sram_lane_byte(kMemSlice, tile, kWriteAddress, lane)
                    == static_cast<std::uint8_t>(0x60 + tile * 8 + lane));
            }
        }

        const auto inputColumn =
            mem.ports().input_column(kMemSlice, stream.direction());
        const auto& forwarded =
            fabric.cell(inputColumn + 1, kLastTile, 0, stream);
        assert(forwarded.valid);
        assert(forwarded.data
            == static_cast<std::uint8_t>(0x60 + kLastTile * 8));
    }

    {
        ftlpu::StreamRegisterFabric fabric(ftlpu::hw::kMemBoundaryStreamRegisterColumns);
        mem.reset();
        constexpr std::size_t kReadAddress = 192;
        constexpr std::size_t kWriteAddress = 193;
        constexpr std::size_t kIssueCycle = 3;
        constexpr std::size_t kLastTile = ftlpu::hw::kTileRows - 1;
        const auto read_stream = ftlpu::StreamId::East(9);
        const auto write_stream = ftlpu::StreamId::East(10);

        for (std::size_t tile = 0; tile < ftlpu::hw::kTileRows; ++tile) {
            for (std::size_t lane = 0; lane < ftlpu::hw::kLanesPerTile; ++lane) {
                mem.set_sram_lane_byte(
                    kMemSlice, 0, tile, kReadAddress, lane,
                    static_cast<std::uint8_t>(0xa0 + tile * 8 + lane));
            }
        }

        for (std::size_t cycle = 0;
             cycle < kIssueCycle + ftlpu::hw::kTileRows;
             ++cycle) {
            if (cycle == kIssueCycle) {
                mem.enqueue_instruction(kMemSlice, 0,
                    ftlpu::MemInstruction::Read(
                        kReadAddress, read_stream));
                mem.enqueue_instruction(kMemSlice, 1,
                    ftlpu::MemInstruction::Write(
                        kWriteAddress, write_stream));
            }

            fabric.begin_cycle();
            mem.evaluate(fabric);
            fabric.stage_linear_links();
            if (cycle < ftlpu::hw::kTileRows) {
                ftlpu::StreamPayloadTileSegment bytes{};
                for (std::size_t lane = 0; lane < ftlpu::hw::kLanesPerTile; ++lane) {
                    bytes[lane] = static_cast<std::uint8_t>(0x40 + cycle * 8 + lane);
                }
                fabric.stage_payload_segment(0, cycle, write_stream, bytes, cycle, "bank1 source");
            }
            fabric.commit_cycle();
        }

        const auto output_column = mem.ports().output_column(kMemSlice, read_stream.direction());
        if (kReadLatency != 0) {
            // No issue or Write schedule changes: drain the already sampled last
            // Read response through the existing SR commit boundary once.
            assert(mem.read_responses().back().tile == kLastTile);
            assert(!fabric.cell(output_column, kLastTile, 0, read_stream).valid);
            fabric.begin_cycle();
            mem.evaluate(fabric);
            fabric.stage_linear_links();
            fabric.commit_cycle();
        }
        for (std::size_t lane = 0; lane < ftlpu::hw::kLanesPerTile; ++lane) {
            const auto& read_cell = fabric.cell(output_column, kLastTile, lane, read_stream);
            assert(read_cell.valid);
            assert(read_cell.data == static_cast<std::uint8_t>(0xa0 + kLastTile * 8 + lane));
        }
        for (std::size_t tile = 0; tile < ftlpu::hw::kTileRows; ++tile) {
            for (std::size_t lane = 0; lane < ftlpu::hw::kLanesPerTile; ++lane) {
                assert(mem.sram_lane_byte(kMemSlice, 1, tile, kWriteAddress, lane)
                    == static_cast<std::uint8_t>(0x40 + tile * 8 + lane));
            }
        }
    }

    {
        ftlpu::StreamRegisterFabric fabric(ftlpu::hw::kMemBoundaryStreamRegisterColumns);
        mem.reset();
        constexpr std::size_t kReadAddress = 224;
        constexpr std::size_t kWriteAddress = 225;
        constexpr std::size_t kIssueCycle = 3;
        constexpr std::size_t kLastTile = ftlpu::hw::kTileRows - 1;
        const auto read_stream = ftlpu::StreamId::East(12);
        const auto write_stream = ftlpu::StreamId::East(13);

        for (std::size_t tile = 0; tile < ftlpu::hw::kTileRows; ++tile) {
            for (std::size_t lane = 0; lane < ftlpu::hw::kLanesPerTile; ++lane) {
                mem.set_sram_lane_byte(kMemSlice, 0, tile, kReadAddress, lane,
                    static_cast<std::uint8_t>(0xc0 + tile * 8 + lane));
            }
        }

        for (std::size_t cycle = 0;
             cycle < kIssueCycle + ftlpu::hw::kTileRows;
             ++cycle) {
            if (cycle == kIssueCycle) {
                mem.enqueue_instruction(kMemSlice, 0,
                    ftlpu::MemInstruction::Read(
                        kReadAddress, read_stream));
                mem.enqueue_instruction(kMemSlice, 1,
                    ftlpu::MemInstruction::WriteTap(
                        kWriteAddress, write_stream));
            }
            fabric.begin_cycle();
            mem.evaluate(fabric);
            fabric.stage_linear_links();
            if (cycle < ftlpu::hw::kTileRows) {
                ftlpu::StreamPayloadTileSegment bytes{};
                for (std::size_t lane = 0; lane < ftlpu::hw::kLanesPerTile; ++lane) {
                    bytes[lane] = static_cast<std::uint8_t>(
                        0x80 + cycle * 8 + lane);
                }
                fabric.stage_payload_segment(0, cycle, write_stream,
                    bytes, cycle, "bank1 tap source");
            }
            fabric.commit_cycle();
        }

        for (std::size_t tile = 0; tile < ftlpu::hw::kTileRows; ++tile) {
            for (std::size_t lane = 0; lane < ftlpu::hw::kLanesPerTile; ++lane) {
                assert(mem.sram_lane_byte(kMemSlice, 1, tile, kWriteAddress, lane)
                    == static_cast<std::uint8_t>(0x80 + tile * 8 + lane));
            }
        }
        const auto inputColumn =
            mem.ports().input_column(kMemSlice, write_stream.direction());
        const auto& forwarded =
            fabric.cell(inputColumn + 1, kLastTile, 0, write_stream);
        assert(forwarded.valid);
        assert(forwarded.data
            == static_cast<std::uint8_t>(0x80 + kLastTile * 8));
    }

    {
        ftlpu::StreamRegisterFabric fabric(
            ftlpu::hw::kMemBoundaryStreamRegisterColumns);
        auto zero_fill = std::make_unique<ftlpu::MemArrayModel>(
            ftlpu::MemStreamPortMap::BetweenBoundaries(),
            ftlpu::MemArrayModel::MissingStreamPolicy::ZeroFill, kReadTiming);
        auto& mem = *zero_fill;
        constexpr std::size_t kAddress = 226;
        const auto stream = ftlpu::StreamId::West(3);
        for (std::size_t tile = 0; tile < ftlpu::hw::kTileRows; ++tile)
            for (std::size_t lane = 0; lane < ftlpu::hw::kLanesPerTile; ++lane)
                mem.set_sram_lane_byte(kMemSlice, 0, tile, kAddress, lane, 0x5a);

        mem.enqueue_instruction(kMemSlice, 0,
            ftlpu::MemInstruction::WriteTap(kAddress, stream));
        for (std::size_t cycle = 0; cycle < ftlpu::hw::kTileRows; ++cycle) {
            fabric.begin_cycle();
            mem.evaluate(fabric);
            fabric.stage_linear_links();
            fabric.commit_cycle();
        }
        for (std::size_t tile = 0; tile < ftlpu::hw::kTileRows; ++tile)
            for (std::size_t lane = 0; lane < ftlpu::hw::kLanesPerTile; ++lane)
                assert(mem.sram_lane_byte(kMemSlice, 0, tile, kAddress, lane)
                    == 0x5a);
    }

    // A run of consecutive reads must reach every tile once, even when
    // SRAM is idle but the final registered response is still pending.
    for (bool registered : {false, true}) {
        using Array = ftlpu::MemArrayModel;
        auto batch = std::make_unique<Array>(ftlpu::MemStreamPortMap::BetweenBoundaries(),
            Array::MissingStreamPolicy::Error,
            registered ? Array::ReadTiming::RegisteredR1 : Array::ReadTiming::Main);
        batch->enable_bank_events();
        ftlpu::StreamRegisterFabric fabric(ftlpu::hw::kMemBoundaryStreamRegisterColumns, true);
        const auto column = batch->ports().output_column(kMemSlice, stream.direction());
        constexpr auto tiles = ftlpu::hw::kTileRows;
        constexpr auto count = 2 * tiles + 5;
        for (std::size_t t = 0; t < count + tiles + 1; ++t) {
            if (t < count) {
                for (std::size_t tile = 0; tile < tiles; ++tile)
                    batch->set_sram_lane_byte(kMemSlice, 0, tile, t, 0,
                        static_cast<std::uint8_t>(t + tile * 11));
                batch->enqueue_instruction(kMemSlice, 0, ftlpu::MemInstruction::Read(t, stream));
            }
            fabric.begin_cycle();
            batch->evaluate(fabric, false);
            fabric.commit_cycle();
            std::size_t segments = 0;
            for (std::size_t tile = 0; tile < tiles; ++tile) {
                const auto issue = t - tile - registered;
                assert(fabric.segment_valid(column, tile, stream) == (issue < count));
                if (issue >= count) continue;
                ++segments;
                const auto& cell = fabric.cell(column, tile, 0, stream);
                assert(cell.data == static_cast<std::uint8_t>(issue + tile * 11));
                assert(cell.vector_tag == (t - registered) * tiles + tile);
            }
            assert(fabric.last_cycle_activity().east_staged_writes == segments * ftlpu::hw::kLanesPerTile);
        }
        assert(batch->idle() && fabric.empty());
    }

    return 0;
}
