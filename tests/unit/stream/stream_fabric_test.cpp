#include "ftlpu/core/stream_fabric.hpp"

#include <cassert>
#include <cstdint>
#include <stdexcept>

int main()
{
    ftlpu::StreamRegisterFabric fabric(3);
    const auto stream = ftlpu::StreamId::East(7);

    // One StreamId denotes the same logical stream across all physical lanes.
    fabric.begin_cycle();
    for (std::size_t tile = 0; tile < ftlpu::hw::kTileRows; ++tile) {
        ftlpu::StreamPayloadTileSegment segment{};
        for (std::size_t lane = 0; lane < ftlpu::hw::kLanesPerTile; ++lane) {
            segment[lane] = static_cast<std::uint8_t>(tile * 16 + lane);
        }
        fabric.stage_payload_segment(0, tile, stream, segment, 123, "test producer");
    }
    fabric.commit_cycle();

    const auto vector = fabric.vector(0, stream);
    for (std::size_t tile = 0; tile < ftlpu::hw::kTileRows; ++tile) {
        for (std::size_t lane = 0; lane < ftlpu::hw::kLanesPerTile; ++lane) {
            assert(vector[tile][lane].valid);
            assert(vector[tile][lane].data == static_cast<std::uint8_t>(tile * 16 + lane));
            assert(vector[tile][lane].vector_tag == 123);
        }
    }

    // Passive eastward propagation is one SR column per cycle.
    fabric.begin_cycle();
    fabric.stage_linear_links();
    fabric.commit_cycle();
    assert(!fabric.cell(0, 0, 0, stream).valid);
    assert(fabric.cell(1, 0, 0, stream).valid);
    assert(fabric.cell(1, 0, 0, stream).data == 0);

    // A consumer suppresses forwarding of the consumed physical segment.
    fabric.begin_cycle();
    fabric.consume_segment(1, 0, stream, "test consumer");
    fabric.stage_linear_links();
    fabric.commit_cycle();
    assert(!fabric.cell(2, 0, 0, stream).valid);
    // Other tile rows still propagate.
    assert(fabric.cell(2, 1, 0, stream).valid);

    // Valid zero and invalid are distinct states.
    assert(fabric.cell(2, 1, 0, stream).valid);
    assert(fabric.cell(2, 1, 0, stream).data == 16);
    assert(!fabric.cell(2, 0, 0, stream).valid);

    // Two producers cannot write the same physical SR cell in one cycle.
    bool collision = false;
    fabric.begin_cycle();
    fabric.stage_write(0, 0, 0, stream, ftlpu::StreamCell::Valid(1), "producer A");
    try {
        fabric.stage_write(0, 0, 0, stream, ftlpu::StreamCell::Valid(2), "producer B");
    } catch (const std::logic_error&) {
        collision = true;
    }
    assert(collision);

    {
        ftlpu::StreamRegisterFabric sparse(2, true);
        sparse.begin_cycle();
        sparse.stage_payload_segment(0, 0, stream, {}, 456, "test");
        sparse.stage_write(0, 1, 0, stream, ftlpu::StreamCell::Valid(7), "test");
        sparse.commit_cycle();
        sparse.begin_cycle();
        assert(sparse.event_valid_lanes(0, 1, stream) == 1);
        assert(!sparse.read_event_segment(0, 1, stream, true));
        const auto* view = sparse.read_event_segment(0, 0, stream, false);
        assert(view && view->front().vector_tag == 456);
        assert(sparse.read_event_segment(0, 0, stream, true) == view);
        assert(sparse.read_event_segment(0, 0, stream, true) == view);
        sparse.stage_payload_segment(0, 0, stream, {}, 789, "test");
        sparse.stage_linear_links();
        assert(view->front().vector_tag == 456);
        sparse.commit_cycle();
        assert(sparse.event_valid_lanes(1, 0, stream) == 0);
        assert(sparse.event_valid_lanes(1, 1, stream) == 1);
        assert(sparse.cell(0, 0, 0, stream).vector_tag == 789);
        sparse.begin_cycle();
        ftlpu::StreamPayloadTileSegment payload{};
        payload[0] = 93;
        sparse.stage_payload_segment(0, 0, stream, payload, 42, "test", true);
        sparse.commit_cycle();
        sparse.begin_cycle();
        ftlpu::StreamPayloadTileSegment bytes{};
        std::uint64_t tag{};
        bool transport{};
        assert(sparse.read_event_payload(0, 0, stream, false, bytes, tag, transport));
        assert(bytes == payload && tag == 42 && transport);
        sparse.consume(0, 0, 0, stream, "partial");
        sparse.stage_linear_links();
        sparse.commit_cycle();
        sparse.begin_cycle();
        assert(!sparse.read_event_payload(1, 0, stream, true, bytes, tag, transport));
        assert(!sparse.cell(1, 0, 0, stream).valid);
        assert(sparse.cell(1, 0, 1, stream).transport);
        assert(sparse.cell(1, 0, 1, stream).vector_tag == 42);
        for (std::size_t l = 0; l < ftlpu::hw::kLanesPerTile; ++l)
            sparse.stage_write(0, 0, l, stream, ftlpu::StreamCell::Valid(9, false, 7), "lanes");
        sparse.commit_cycle();
        sparse.begin_cycle();
        assert(sparse.read_event_payload(0, 0, stream, true, bytes, tag, transport));
        assert(bytes[0] == 9 && tag == 7 && !transport);
        sparse.commit_cycle();

    }

    // Broadcast a packed word, detach a single lane on one branch, and
    // partially consume the other. Per-lane tags, last and provenance must
    // survive both paths even if the old full segment is still shared.
    fabric.reset();
    ftlpu::StreamPayloadTileSegment word{};
    for (std::size_t i=0; i<word.size(); ++i) word[i] = std::uint8_t(10 + i);
    fabric.begin_cycle();
    fabric.stage_payload_segment(0, 0, stream, word, 99, "C2C", true, true);
    fabric.commit_cycle();
    fabric.begin_cycle();
    fabric.stage_link({0,1,ftlpu::StreamDirection::East});
    fabric.stage_link({0,2,ftlpu::StreamDirection::East});
    fabric.commit_cycle();
    fabric.initialize_cell(1, 0, 1, stream, ftlpu::StreamCell::Valid(77, false, 55));
    assert(!fabric.packed_view(1, 0, stream));
    const auto* original = fabric.packed_view(2, 0, stream);
    assert(original && original->transport && original->last_all && original->tag == 99);
    assert(original->bytes == word);
    assert(fabric.cell(1, 0, 1, stream).data == 77);
    assert(fabric.cell(1, 0, 1, stream).vector_tag == 55);
    assert(!fabric.cell(1, 0, 1, stream).transport);
    assert(!fabric.cell(1, 0, 1, stream).last);
    assert(fabric.cell(1, 0, 0, stream).last);
    fabric.begin_cycle();
    fabric.consume(2, 0, 0, stream);
    fabric.stage_link({2,0,ftlpu::StreamDirection::East});
    fabric.commit_cycle();
    assert(!fabric.cell(0, 0, 0, stream).valid);
    for (std::size_t i=1; i<word.size(); ++i) {
        auto value = fabric.cell(0, 0, i, stream);
        assert(value.valid && value.last && value.transport);
        assert(value.vector_tag == 99 && value.data == word[i]);
    }
    // Partial segments never cross the boundary. A full segment remains
    // visible to observing ports even when one lane suppresses forwarding.
    unsigned observed = 0;
    fabric.for_each_valid_segment(0, ftlpu::StreamDirection::East,
        [&](auto, auto, auto) { ++observed; });
    assert(observed == 0);
    fabric.begin_cycle();
    const auto west = ftlpu::StreamId::West(ftlpu::hw::kStreamsPerDirection - 1);
    fabric.stage_payload_segment(0, 0, west, word, 25, "MEM Read");
    fabric.stage_payload_segment(0, 1, west, word, 26, "MEM Read");
    fabric.commit_cycle();
    fabric.begin_cycle();
    fabric.consume(0, 1, 0, west);
    fabric.for_each_valid_segment(0, ftlpu::StreamDirection::West,
        [&](auto tile, auto index, bool consumed) {
            assert(index == ftlpu::hw::kStreamsPerDirection - 1);
            assert(consumed == (tile == 1));
            assert(fabric.segment_available_for_forwarding(0, tile, west) == !consumed);
            observed |= 1u << tile;
        });
    assert(observed == 3);
    fabric.commit_cycle();
    // No stale cache may leak into a reused slot, including a compute
    // hold while a transport beat passes through an independent port.
    for (int i=0; i<100; ++i) {
        fabric.begin_cycle();
        fabric.stage_payload_segment(0, 0, stream, word, i, "MEM Read");
        fabric.commit_cycle();
        fabric.begin_cycle();
        fabric.hold_compute_cells();
        fabric.stage_payload_segment(1, 0, stream, word, 456, "C2C", true);
        fabric.commit_cycle();
        const auto held = fabric.cell(0, 0, 0, stream);
        assert(!held.last && !held.transport && held.vector_tag == std::uint64_t(i));
        assert(fabric.cell(1, 0, word.size()-1, stream).last);
        assert(fabric.cell(1, 0, 0, stream).transport);
        fabric.initialize_cell(0, 0, 1, stream, ftlpu::StreamCell::Invalid());
        assert(!fabric.packed_view(0, 0, stream));
        assert(!fabric.segment_valid(0, 0, stream));
    }

    using Source = ftlpu::StreamRegisterFabric::PayloadSource;
    ftlpu::StreamPayloadTileSegment bytes{};
    std::uint64_t tag = 0;
    fabric.begin_cycle();
    const auto missing = fabric.sample_payload(0, 0, stream, false, bytes, tag);
    assert(missing == Source::Missing && !tag);
    const auto seen = fabric.sample_payload(1, 0, stream, true, bytes, tag);
    assert(seen == Source::Transport && tag == 456 && bytes == word);
    assert(fabric.segment_available_for_forwarding(1, 0, stream));
    fabric.stage_linear_links();
    fabric.commit_cycle();
    assert(fabric.cell(1, 0, 0, stream).valid);
    assert(!fabric.cell(1, 0, 1, stream).valid);
    assert(fabric.cell(2, 0, 1, stream).valid);
    fabric.initialize_cell(2, 0, 1, stream, ftlpu::StreamCell::Valid(98, false, 123));
    fabric.begin_cycle();
    const auto mixed = fabric.sample_payload(2, 0, stream, false, bytes, tag);
    assert(mixed == Source::ComputeOrMixed && tag == 456 && bytes[1] == 98);
    assert(!fabric.segment_available_for_forwarding(2, 0, stream));
    const auto seen_again = fabric.sample_payload(2, 0, stream, true, bytes, tag);
    assert(seen_again == mixed);
    fabric.commit_cycle();
    return 0;
}
