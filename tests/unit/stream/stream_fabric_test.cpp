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

    return 0;
}
