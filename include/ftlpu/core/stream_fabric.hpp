#pragma once

#include "ftlpu/core/hardware_params.hpp"
#include "ftlpu/core/stream.hpp"
#include "ftlpu/core/stream_events.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <limits>
#include <type_traits>
#include <utility>
#include <vector>

namespace ftlpu {

struct StreamLaneRegisterFile {
    std::array<StreamCell, hw::kEastStreams> east{};
    std::array<StreamCell, hw::kWestStreams> west{};
};

struct StreamRegisterColumn {
    std::array<std::array<StreamLaneRegisterFile, hw::kLanesPerTile>, hw::kTileRows> lanes{};
};

class StreamRegisterFabric {
public:
    struct CycleActivity {
        std::size_t staged_writes{0};
        std::size_t east_staged_writes{0};
        std::size_t west_staged_writes{0};
        std::size_t c2c_staged_writes{0};
    };

    struct Link {
        std::size_t source_column{0};
        std::size_t destination_column{0};
        StreamDirection direction{StreamDirection::East};
        bool enabled{true};
    };

    explicit StreamRegisterFabric(std::size_t columns, bool sparse = false)
        : columns_(columns), current_(sparse ? 0 : columns), next_(sparse ? 0 : columns),
          producers_(sparse ? 0 : slots(columns)),
          last_(slots(columns)), payload_(sparse ? 1 : 2 * slots(columns) + 1),
          references_(payload_.size()), packed_(payload_.size()), full_time_(slots(columns), never)
    {
        if (!columns)
            throw std::invalid_argument("stream-register fabric must contain at least one column");
        free_.reserve(payload_.size());
        reset();
        if (sparse) enable_segment_events();
    }

    bool segment_events_enabled() const noexcept { return events_.enabled(); }
    void enable_segment_events() {
        if (!empty() || cycle_open_) throw std::logic_error("enable SR events before issue");
        events_.enable(column_count());
    }

    void advance_empty(std::size_t n) {
        if (cycle_open_ || !empty()) throw std::logic_error("skip live SR");
        last_activity_ = {};
        cycle_ += n;
    }


    void reset()
    {
        clear(current_);
        events_.clear();
        clear(next_);
        std::fill(full_time_.begin(), full_time_.end(), never);
        free_.clear();
        for (std::size_t i = payload_.size(); --i;) free_.push_back(static_cast<Slot>(i));
        std::fill(references_.begin(), references_.end(), 0);
        cycle_ = 0;
        cycle_open_ = false;
        current_activity_ = {};
        last_activity_ = {};
    }

    std::size_t column_count() const noexcept { return columns_; }
    std::size_t cycle() const noexcept { return cycle_; }
    bool cycle_open() const noexcept { return cycle_open_; }
    bool empty() const noexcept { return events_.enabled() ? events_.empty() : compute_empty() && transport_empty(); }
    bool may_forward_from(std::size_t column) const {
        return !events_.enabled() || events_.has_column(column);
    }
    std::uint64_t live_streams(std::size_t col, std::size_t tile, StreamDirection dir) const {
        return events_.live_streams(col, tile, dir);
    }
    bool compute_empty() const noexcept {
        return events_.enabled() ? events_.empty_kind(false) : !current_.compute && !next_.compute;
    }
    bool transport_empty() const noexcept {
        return events_.enabled() ? events_.empty_kind(true) : !current_.transport && !next_.transport;
    }

    const CycleActivity& last_cycle_activity() const noexcept { return last_activity_; }

    void begin_cycle()
    {
        if (cycle_open_)
            throw std::logic_error("stream-register cycle is already open");
        current_activity_ = {};
        cycle_open_ = true;
    }

    void hold_compute_cells()
    {
        require_open_cycle();
        if (events_.enabled()) return events_.hold();
        if (!empty_staging() || any_consumed_)
            throw std::logic_error("SR HOLD must precede producers and consumers");
        for (const auto& group : current_.groups) {
            for (const auto k : group) {
                auto& src = current_.entries[k];
                const Mask kept = src.valid & ~src.transport;
                if (!kept) continue;
                auto& dst = next_.entries[k];
                if (kept == full) {
                    share(k, src, next_.groups[group_for(k)], ProducerKind::None);
                } else {
                    allocate(next_, k);
                    auto& bytes = payload_[dst.data];
                    bytes = {};
                    for_each_lane(kept, [&](auto l) { bytes[l] = lanes(src.data)[l]; });
                    dst.valid = kept;
                    ++next_.compute;
                }
                producers_[k].fill(ProducerKind::None);
                src.consumed = kept;
                any_consumed_ = true;
            }
        }
    }

    const StreamCell& cell(std::size_t column, std::size_t tile, std::size_t lane,
                           StreamId stream) const
    {
        check_location(column, tile, lane, stream);
        if (events_.enabled()) return events_.cell(column,tile,lane,stream);
        return lanes(current_.entries[key(column, tile, stream)].data)[lane];
    }

    StreamTileSegment segment(std::size_t column, std::size_t tile, StreamId stream) const
    {
        return segment_view(column, tile, stream);
    }

    // View of the pre-edge value. Valid only until commit_cycle().
    const StreamTileSegment& segment_view(std::size_t column, std::size_t tile,
                                          StreamId stream) const
    {
        check_column(column);
        check_tile(tile);
        if (events_.enabled()) return events_.segment(column, tile, stream);
        return lanes(current_.entries[key(column, tile, stream)].data);
    }

    // A full-width write from one port has one tag and one provenance.
    // Scalar reads see the same per-lane cells, materialized on demand.
    // The returned pointer has the same lifetime as segment_view().
    struct PackedSegment {
        StreamPayloadTileSegment bytes;
        std::uint64_t tag;
        bool transport, last_all;
    };
    const PackedSegment* packed_view(std::size_t column, std::size_t tile,
                                     StreamId stream) const
    {
        check_column(column);
        check_tile(tile);
        if (events_.enabled()) return nullptr;
        const auto& p = packed_[current_.entries[key(column, tile, stream)].data];
        return p.present ? &p.value : nullptr;
    }

    // Byte-wide consumers need no expanded StreamCells. A missing word
    // consumes no lanes. Multiple observers may see the same pre-edge word.
    enum class PayloadSource { Missing, ComputeOrMixed, Transport };
    PayloadSource sample_payload(std::size_t column, std::size_t tile, StreamId stream,
                                 bool preserve, StreamPayloadTileSegment& bytes,
                                 std::uint64_t& tag)
    {
        require_open_cycle();
        check_column(column);
        check_tile(tile);
        if (events_.enabled()) {
            bool ingress{};
            if (!events_.read_payload(column, tile, stream, !preserve, bytes, tag, ingress))
                return PayloadSource::Missing;
            return ingress ? PayloadSource::Transport : PayloadSource::ComputeOrMixed;
        }
        auto& src = current_.entries[key(column, tile, stream)];
        if (src.valid != full) return PayloadSource::Missing;
        if (!preserve) {
            src.consumed = full;
            any_consumed_ = true;
        }
        if (const auto& packed = packed_[src.data]; packed.present) {
            bytes = packed.value.bytes;
            tag = packed.value.tag;
        } else {
            const auto& values = payload_[src.data];
            tag = values.front().vector_tag;
            for (std::size_t lane = 0; lane < bytes.size(); ++lane)
                bytes[lane] = values[lane].data;
        }
        return src.transport == full ? PayloadSource::Transport : PayloadSource::ComputeOrMixed;
    }

    bool staged_any(std::size_t column, std::size_t tile, StreamId stream) const
    {
        check_column(column);
        check_tile(tile);
        if (events_.enabled()) return events_.staged_any(column, tile, stream);
        return next_.entries[key(column, tile, stream)].valid != 0;
    }

    StreamSliceVector vector(std::size_t column, StreamId stream) const
    {
        check_column(column);
        StreamSliceVector result{};
        for (std::size_t tile = 0; tile < hw::kTileRows; ++tile)
            result[tile] = segment_view(column, tile, stream);
        return result;
    }

    bool segment_valid(std::size_t column, std::size_t tile, StreamId stream) const
    {
        check_column(column);
        check_tile(tile);
        if (events_.enabled()) return events_.valid(column, tile, stream, false);
        return current_.entries[key(column, tile, stream)].valid == full;
    }

    bool segment_available_for_forwarding(
        std::size_t column, std::size_t tile, StreamId stream) const
    {
        check_column(column);
        check_tile(tile);
        const auto k = key(column, tile, stream);
        if (events_.enabled()) return events_.valid(column, tile, stream, true);
        return current_.entries[k].valid == full && !current_.entries[k].consumed;
    }

    bool staged_segment_valid(std::size_t column, std::size_t tile, StreamId stream) const
    {
        check_column(column);
        check_tile(tile);
        if (events_.enabled()) return events_.valid(column, tile, stream, false, true);
        return next_.entries[key(column, tile, stream)].valid == full;
    }

    std::uint64_t event_valid_lanes(std::size_t column, std::size_t tile, StreamId stream) const {
        check_location(column, tile, 0, stream);
        if (!events_.enabled()) throw std::logic_error("SR segment events not enabled");
        return events_.valid_lanes(column, tile, stream);
    }

    bool read_event_payload(std::size_t column, std::size_t tile, StreamId stream, bool consume,
                            StreamPayloadTileSegment& bytes, std::uint64_t& tag, bool& transport) {
        require_open_cycle();
        check_location(column, tile, 0, stream);
        if (!events_.enabled()) throw std::logic_error("SR segment events not enabled");
        return events_.read_payload(column, tile, stream, consume, bytes, tag, transport);
    }

    // A borrowed view is valid until fabric commit. Timing clients that
    // only need validity, tags or payload bytes need not copy lane records.
    const StreamTileSegment* read_event_segment(std::size_t column, std::size_t tile,
                                                StreamId stream, bool consume) {
        require_open_cycle();
        check_location(column, tile, 0, stream);
        if (!events_.enabled()) throw std::logic_error("SR segment events not enabled");
        return events_.read_complete(column, tile, stream, consume);
    }

    std::string last_segment_cycles(
        std::size_t column, std::size_t tile, StreamId stream) const
    {
        check_column(column);
        check_tile(tile);
        const auto k = key(column, tile, stream);
        std::string result;
        for (std::size_t lane = 0; lane < hw::kLanesPerTile; ++lane) {
            if (!result.empty()) result += ",";
            const auto value = full_time_[k] == partial ? last_[k][lane] : full_time_[k];
            result += value == std::numeric_limits<std::size_t>::max()
                ? "none" : std::to_string(value);
        }
        return result;
    }

    void stage_write(std::size_t column, std::size_t tile, std::size_t lane,
                     StreamId stream, StreamCell value,
                     const char* producer = "functional slice", bool transport_ingress = false)
    {
        require_open_cycle();
        check_location(column, tile, lane, stream);
        if (!value.valid) return;
        const auto k = key(column, tile, stream);
        if (events_.enabled()) {
            value.transport |= transport_ingress;
            events_.write(column, tile, lane, stream, value);
            record_lane(k, lane);
            account(stream.direction(), 1, transport_ingress);
            return;
        }
        auto& dst = next_.entries[k];
        const Mask bit = Mask{1} << lane;
        if (dst.valid & bit) collision(k, lane, producer);
        if (!dst.data) {
            allocate(next_, k);
            payload_[dst.data] = {};
        }
        value.transport |= transport_ingress;
        if (value.transport) {
            if (!dst.transport) ++next_.transport;
            dst.transport |= bit;
        } else if (dst.valid == dst.transport) {
            ++next_.compute;
        }
        dst.valid |= bit;
        payload_[dst.data][lane] = value;
        producers_[k][lane] = classify_producer(producer);
        record_lane(k, lane);
        account(stream.direction(), 1, transport_ingress);
    }

    void stage_segment(std::size_t column, std::size_t tile, StreamId stream,
                       const StreamTileSegment& values,
                       const char* producer = "functional slice", bool transport_ingress = false)
    {
        require_open_cycle();
        check_column(column);
        check_tile(tile);
        const auto k = key(column, tile, stream);
        if (events_.enabled()) {
            for (std::size_t i = 0; i < hw::kLanesPerTile; ++i)
                stage_write(column, tile, i, stream, values[i], producer, transport_ingress);
            return;
        }
        Mask transport = 0;
        for (std::size_t l = 0; l < hw::kLanesPerTile; ++l) {
            if (!values[l].valid || next_.entries[k].valid) {
                for (std::size_t i = 0; i < hw::kLanesPerTile; ++i)
                    stage_write(column, tile, i, stream, values[i], producer, transport_ingress);
                return;
            }
            transport |= Mask(values[l].transport) << l;
        }
        auto& bytes = begin_segment(k, stream, transport_ingress ? full : transport,
                                    producer, transport_ingress);
        bytes = values;
        if (transport_ingress)
            for (auto& v : bytes) v.transport = true;
    }

    // Group same-edge registered MEM returns. Never move a sample across
    // a cycle boundary. Each tile still owns its own collision check and tag.
    template<class Range>
    void stage_read_batch(const Range& responses) {
        require_open_cycle();
        if (!events_.enabled()) throw std::logic_error("SR segment events not enabled");
        std::size_t east = 0;
        for (const auto& r : responses) {
            check_location(r.sr_column, r.tile, 0, r.stream);
            events_.write_payload(r.sr_column, r.tile, r.stream, r.bytes, r.vector_tag, false);
            east += r.stream.direction() == StreamDirection::East;
            full_time_[key(r.sr_column, r.tile, r.stream)] = cycle_ + 1;
        }
        current_activity_.staged_writes += responses.size() * hw::kLanesPerTile;
        current_activity_.east_staged_writes += east * hw::kLanesPerTile;
        current_activity_.west_staged_writes += (responses.size() - east) * hw::kLanesPerTile;
    }

    void stage_payload_segment(std::size_t column, std::size_t tile, StreamId stream,
                               const StreamPayloadTileSegment& values,
                               std::uint64_t vector_tag = 0,
                               const char* producer = "functional slice",
                               bool transport_ingress = false,
                               bool last_all = false)
    {
        require_open_cycle();
        check_column(column);
        check_tile(tile);
        const auto k = key(column, tile, stream);
        if (events_.enabled()) {
            if (last_all) {
                for (std::size_t i = 0; i < hw::kLanesPerTile; ++i)
                    stage_write(column, tile, i, stream, StreamCell::Valid(values[i], true, vector_tag),
                                producer, transport_ingress);
            } else {
                events_.write_payload(column, tile, stream, values, vector_tag, transport_ingress);
                mark_full(k, stream.direction(), transport_ingress);
            }
            return;
        }
        if (next_.entries[k].valid) {
            for (std::size_t l = 0; l < hw::kLanesPerTile; ++l)
                stage_write(column, tile, l, stream, StreamCell::Valid(
                    values[l], last_all || l+1 == hw::kLanesPerTile, vector_tag), producer, transport_ingress);
            return;
        }
        begin_segment(k, stream, transport_ingress ? full : 0, producer, transport_ingress);
        auto& p = packed_[next_.entries[k].data];
        p.value = {values, vector_tag, transport_ingress, last_all};
        p.present = true;
        p.expanded = false;
    }

    void consume(std::size_t column, std::size_t tile, std::size_t lane,
                 StreamId stream, const char* consumer = "functional slice")
    {
        require_open_cycle();
        check_location(column, tile, lane, stream);
        const auto k = key(column, tile, stream);
        const Mask bit = Mask{1} << lane;
        if (events_.enabled() ? !(events_.valid_lanes(column, tile, stream) & bit)
                              : !(current_.entries[k].valid & bit))
            throw std::logic_error(
                std::string("read of invalid stream cell by ") + consumer
                + " at column " + std::to_string(column) + ", tile "
                + std::to_string(tile) + ", lane " + std::to_string(lane));
        // A segment can have multiple observing consumers. Only passive
        // forwarding is suppressed, and only for the selected lanes.
        if (events_.enabled()) return events_.consume(column,tile,lane,stream);
        current_.entries[k].consumed |= bit;
        any_consumed_ = true;
    }

    void consume_segment(std::size_t column, std::size_t tile, StreamId stream,
                         const char* consumer = "functional slice")
    {
        require_open_cycle();
        if (events_.enabled()) {
            check_location(column, tile, 0, stream);
            return events_.consume_all(column, tile, stream);
        }
        if (segment_valid(column, tile, stream)) {
            current_.entries[key(column, tile, stream)].consumed = full;
            any_consumed_ = true;
        } else {
            for (std::size_t lane = 0; lane < hw::kLanesPerTile; ++lane)
                consume(column, tile, lane, stream, consumer);
        }
    }

    // Enumerate only complete pre-edge segments. A tap can still observe a
    // consumed value, but the passive bridge must suppress that segment.
    // Visitors must not modify this fabric. Order is not arbitration order.
    template<class Visitor>
    void for_each_valid_segment(std::size_t column, StreamDirection direction,
                                Visitor visit) const
    {
        check_column(column);
        const bool west = direction == StreamDirection::West;
        if (events_.enabled()) {
            for (std::size_t t = 0; t < hw::kTileRows; ++t)
                for (std::size_t id = 0; id < hw::kStreamsPerDirection; ++id) {
                    const auto sr = StreamId::from_packed((west ? hw::kEastStreams : 0) + id);
                    if (events_.valid(column, t, sr, false))
                        visit(t, id, !events_.valid(column, t, sr, true));
                }
            return;
        }
        for (const auto k : current_.groups[2 * column + west]) {
            const auto& src = current_.entries[k];
            if (src.valid != full) continue;
            const auto stream = (k % per_column) / hw::kTileRows;
            visit(k % hw::kTileRows, stream - (west ? hw::kEastStreams : 0),
                  src.consumed != 0);
        }
    }

    bool has_live_port(std::size_t column, StreamDirection direction) const {
        check_column(column);
        if (events_.enabled()) return events_.has_column(column);
        return !current_.groups[2 * column + (direction == StreamDirection::West)].empty();
    }

    // One physical hop per call. The read set never includes next_.
    void stage_link(const Link& link)
    {
        require_open_cycle();
        if (!link.enabled) return;
        check_column(link.source_column);
        check_column(link.destination_column);
        if (events_.enabled()) {
            Destinations links(column_count());
            links[link.source_column][link.direction == StreamDirection::West].push_back(link.destination_column);
            return stage_live_links(links);
        }
        const auto group = link.source_column * 2 + (link.direction == StreamDirection::West);
        auto& dest = next_.groups[link.destination_column * 2 +
                                  (link.direction == StreamDirection::West)];
        if (current_.groups[group].empty()) return;
        // Charge identical full-width forwards once per link. Destruction
        // also accounts for a successfully staged prefix on a later fault.
        struct FullWrites {
            StreamRegisterFabric& fabric;
            StreamDirection direction;
            std::size_t words{};
            ~FullWrites() { fabric.account(direction, words * hw::kLanesPerTile, false); }
        } forwarded_words{*this, link.direction};
        const auto src_base = link.source_column * per_column;
        const auto dst = link.destination_column * per_column;
        for (const auto k : current_.groups[group]) {
            auto& src = current_.entries[k];
            const Mask forwarded = src.valid & ~src.consumed;
            if (!forwarded) continue;
            const auto to = dst + (k - src_base);
            if (forwarded == full && !next_.entries[to].valid) {
                share(to, src, dest, ProducerKind::Other);
                full_time_[to] = cycle_ + 1;
                ++forwarded_words.words;
            } else {
                const auto stream = StreamId::from_packed((k % per_column) / hw::kTileRows);
                const auto tile = k % hw::kTileRows;
                for_each_lane(forwarded, [&](auto lane) {
                    stage_write(link.destination_column, tile, lane, stream,
                                lanes(src.data)[lane], "passive SR link");
                });
            }
        }
    }

    void stage_links(const std::vector<Link>& links)
    {
        for (const auto& link : links) stage_link(link);
    }

    // Fast mode visits only sources carrying an event. The same
    // stage_write still arbitrates every live cell, including fan-out.
    using Destinations = std::vector<std::array<std::vector<std::size_t>, 2>>;
    void stage_live_links(const Destinations& destinations)
    {
        require_open_cycle();
        if (events_.enabled()) return events_.route(destinations, current_activity_);
        for (std::size_t col = 0; col < columns_; ++col)
            for (auto dir : {StreamDirection::East, StreamDirection::West})
                for (auto dst : destinations.at(col)[dir == StreamDirection::West])
                    stage_link({col, dst, dir});
    }

    void stage_linear_links()
    {
        require_open_cycle();
        if (events_.enabled()) {
            Destinations links(column_count());
            for (std::size_t col = 1; col < column_count(); ++col) {
                links[col - 1][0].push_back(col);
                links[col][1].push_back(col - 1);
            }
            return stage_live_links(links);
        }
        for (std::size_t col = 1; col < columns_; ++col) {
            stage_link({col-1, col, StreamDirection::East});
            stage_link({col, col-1, StreamDirection::West});
        }
    }

    void commit_cycle()
    {
        require_open_cycle();
        if (events_.enabled()) {
            events_.commit();
            last_activity_ = current_activity_;
            cycle_open_ = false;
            ++cycle_;
            return;
        }
        clear(current_);
        std::swap(current_, next_);
        last_activity_ = current_activity_;
        any_consumed_ = false;
        cycle_open_ = false;
        ++cycle_;
    }

    void initialize_cell(std::size_t column, std::size_t tile, std::size_t lane,
                         StreamId stream, StreamCell value)
    {
        if (events_.enabled()) throw std::logic_error("Fast SR requires hardware ingress");
        if (cycle_open_)
            throw std::logic_error("cannot initialize stream fabric during an open cycle");
        check_location(column, tile, lane, stream);
        const auto k = key(column, tile, stream);
        auto& dst = current_.entries[k];
        if (!dst.data) {
            allocate(current_, k);
            payload_[dst.data] = {};
        } else if (references_[dst.data] != 1) {
            // A multicast can share an immutable payload. Host writes to a
            // single physical register must detach it from the other links.
            --references_[dst.data];
            const auto old = dst.data;
            dst.data = acquire();
            payload_[dst.data] = lanes(old);
        } else if (packed_[dst.data].present) {
            (void)lanes(dst.data);
            packed_[dst.data].present = false;
        }
        if (dst.transport) --current_.transport;
        if (dst.valid != dst.transport) --current_.compute;
        payload_[dst.data][lane] = value;
        const Mask bit = Mask{1} << lane;
        dst.valid = (dst.valid & ~bit) | (value.valid ? bit : 0);
        dst.transport = (dst.transport & ~bit) | (value.valid && value.transport ? bit : 0);
        if (dst.transport) ++current_.transport;
        if (dst.valid != dst.transport) ++current_.compute;
    }

private:
    // Only immutable, full-width payloads can be shared by passive links.
    // Per-slot validity, transport, consumers, producers and timestamps stay
    // independent. Each column/direction walks its own sparse active list.
    using Mask = std::conditional_t<(hw::kLanesPerTile <= 16), std::uint16_t, std::uint32_t>;
    static_assert(hw::kLanesPerTile <= 32);
    static constexpr Mask full = Mask((std::uint64_t{1} << hw::kLanesPerTile) - 1);
    static constexpr std::size_t per_column = hw::kTileRows * hw::kStreams;
    // A slot names a row in one of the two edge stores, never a host
    // address. Check the doubled pool (including the invalid row) before
    // narrowing so no payload reference or fan-out count can wrap.
    using Slot = std::uint32_t;
    static constexpr std::size_t slots(std::size_t n) {
        if (n > (std::numeric_limits<Slot>::max() - 1) / 2 / per_column)
            throw std::length_error("stream-register pool exceeds host index range");
        return n * per_column;
    }

    enum class ProducerKind : std::uint8_t {
        None,
        MemRead,
        Sxm,
        External,
        C2c,
        Other,
    };
    struct Entry {
        Slot data{};
        Mask valid{}, transport{}, consumed{};
        ProducerKind producer{};
        bool transferred{};
    };
    // An active list contains a slot once, on its first valid lane.
    // The maximum length is a physical direction's register count.
    struct Group {
        static constexpr auto capacity =
            std::max(hw::kEastStreams, hw::kWestStreams) * hw::kTileRows;
        std::size_t count{};
        std::array<Slot, capacity> keys{};
        const Slot* begin() const { return keys.data(); }
        const Slot* end() const { return begin() + count; }
        bool empty() const { return !count; }
        void clear() { count = 0; }
        void push_back(Slot k) {
            if (count == capacity) throw std::logic_error("SR active list overflow");
            keys[count++] = k;
        }
    };
    struct State {
        explicit State(std::size_t n) : entries(slots(n)), groups(n * 2) {}
        std::vector<Entry> entries;
        std::vector<Group> groups;
        std::size_t compute{}, transport{};
    };
    using History = std::array<std::size_t, hw::kLanesPerTile>;
    static constexpr std::size_t never = std::numeric_limits<std::size_t>::max();
    static constexpr std::size_t partial = never - 1;
    struct PackedSlot {
        PackedSegment value{};
        bool present{};
        mutable bool expanded{};
    };
    const StreamTileSegment& lanes(std::size_t index) const {
        const auto& p = packed_[index];
        if (p.present && !p.expanded) {
            auto& result = payload_[index];
            for (std::size_t l = 0; l < hw::kLanesPerTile; ++l)
                result[l] = {p.value.bytes[l], true, p.value.last_all || l+1 == hw::kLanesPerTile,
                             p.value.tag, p.value.transport};
            p.expanded = true;
        }
        return payload_[index];
    }
    static std::size_t key(std::size_t col, std::size_t tile, StreamId stream) {
        // One SR wave touches consecutive tiles of a single stream.
        return col * per_column + stream.packed() * hw::kTileRows + tile;
    }
    template<class F>
    static void for_each_lane(Mask mask, F fn) {
        while (mask) {
            fn(std::countr_zero(mask));
            mask &= mask - 1;
        }
    }
    bool empty_staging() const noexcept { return !next_.compute && !next_.transport; }

    void clear(State& state) {
        for (auto& group : state.groups) {
            for (const auto k : group) {
                auto& e = state.entries[k];
                if (!e.transferred && !--references_[e.data]) free_.push_back(e.data);
                e = {};
            }
            group.clear();
        }
        state.compute = state.transport = 0;
        any_consumed_ = false;
    }

    // At most one live buffer per physical slot in either register bank.
    // Index zero is the permanent all-invalid segment.
    Slot acquire() {
        const auto id = free_.back();
        free_.pop_back();
        references_[id] = 1;
        packed_[id].present = false;
        return id;
    }
    static std::size_t group_for(std::size_t k) {
        return (k / per_column) * 2 + ((k % per_column) / hw::kTileRows >= hw::kEastStreams);
    }
    void allocate(State& state, std::size_t k) {
        state.groups[group_for(k)].push_back(static_cast<Slot>(k));
        state.entries[k].data = acquire();
    }
    void share(std::size_t k, Entry& src, Group& group,
               ProducerKind producer) {
        // The current reference retires at commit. Move it to the first
        // full-width successor. Further destinations are real fan-out, so
        // each needs an extra reference until the corresponding edge.
        group.push_back(static_cast<Slot>(k));
        next_.entries[k] = {src.data, src.valid, src.transport, 0, producer, false};
        if (src.transferred) ++references_[src.data];
        src.transferred = true;
        next_.transport += src.transport != 0;
        next_.compute += src.valid != src.transport;
    }
    void account(StreamDirection dir, std::size_t n, bool ingress) {
        current_activity_.staged_writes += n;
        if (ingress) current_activity_.c2c_staged_writes += n;
        if (dir == StreamDirection::East) current_activity_.east_staged_writes += n;
        else current_activity_.west_staged_writes += n;
    }
    void record_lane(std::size_t k, std::size_t lane) {
        if (full_time_[k] != partial) {
            last_[k].fill(full_time_[k]);
            full_time_[k] = partial;
        }
        last_[k][lane] = cycle_ + 1;
    }
    void mark_full(std::size_t k, StreamDirection dir, bool ingress) {
        full_time_[k] = cycle_ + 1;
        account(dir, hw::kLanesPerTile, ingress);
    }
    StreamTileSegment& begin_segment(std::size_t k, StreamId stream, Mask transport,
                                     const char* producer, bool ingress) {
        allocate(next_, k);
        auto& dst = next_.entries[k];
        dst.valid = full;
        dst.transport = transport;
        if (transport) ++next_.transport;
        if (transport != full) ++next_.compute;
        dst.producer = classify_producer(producer);
        mark_full(k, stream.direction(), ingress);
        return payload_[dst.data];
    }
    [[noreturn]] void collision(std::size_t k, std::size_t lane, const char* producer) const {
        const auto stream = StreamId::from_packed((k % per_column) / hw::kTileRows);
        throw std::logic_error(
            std::string("stream-register write collision at column ")
            + std::to_string(k / per_column) + ", tile "
            + std::to_string(k % hw::kTileRows)
            + ", lane " + std::to_string(lane) + ", stream "
            + direction_name(stream.direction()) + std::to_string(stream.index())
            + " while staging " + producer + "; existing producer="
            + producer_name(full_time_[k] == partial ? producers_[k][lane]
                                                     : next_.entries[k].producer));
    }

    static ProducerKind classify_producer(const char* producer)
    {
        const std::string_view name = producer != nullptr
            ? std::string_view(producer) : std::string_view {};
        if (name == "MEM Read") return ProducerKind::MemRead;
        if (name == "SXM" || name == "SXM stream result") return ProducerKind::Sxm;
        if (name == "external stream input") return ProducerKind::External;
        if (name.find("c2c") != std::string_view::npos
            || name.find("C2C") != std::string_view::npos)
            return ProducerKind::C2c;
        return name.empty() ? ProducerKind::None : ProducerKind::Other;
    }

    static const char* producer_name(ProducerKind producer)
    {
        switch (producer) {
        case ProducerKind::None: return "none";
        case ProducerKind::MemRead: return "MEM Read";
        case ProducerKind::Sxm: return "SXM";
        case ProducerKind::External: return "external stream input";
        case ProducerKind::C2c: return "C2C";
        case ProducerKind::Other: return "other functional producer";
        }
        return "unknown";
    }

    void require_open_cycle() const
    {
        if (!cycle_open_) {
            throw std::logic_error("stream-register operation requires begin_cycle()");
        }
    }

    void check_location(
        std::size_t column,
        std::size_t tile,
        std::size_t lane,
        StreamId stream) const
    {
        check_column(column);
        check_tile(tile);
        check_lane(lane);
        if (stream.index() >= hw::kStreamsPerDirection) {
            throw std::out_of_range("stream index is outside one directional register file");
        }
    }

    void check_column(std::size_t column) const
    {
        if (column >= column_count()) {
            throw std::out_of_range("stream-register column is outside the fabric");
        }
    }

    static void check_tile(std::size_t tile)
    {
        if (tile >= hw::kTileRows) {
            throw std::out_of_range("tile is outside the configured slice");
        }
    }

    static void check_lane(std::size_t lane)
    {
        if (lane >= hw::kLanesPerTile) {
            throw std::out_of_range("lane is outside the configured tile");
        }
    }

    static const char* direction_name(StreamDirection direction) noexcept
    {
        return direction == StreamDirection::East ? "E" : "W";
    }

    std::size_t columns_;
    StreamEvents events_;
    State current_, next_;
    std::vector<std::array<ProducerKind, hw::kLanesPerTile>> producers_;
    std::vector<History> last_;
    mutable std::vector<StreamTileSegment> payload_;
    std::vector<Slot> references_, free_;
    std::vector<PackedSlot> packed_;
    std::vector<std::size_t> full_time_;
    bool any_consumed_{false};
    std::size_t cycle_{0};
    bool cycle_open_{false};
    CycleActivity current_activity_{};
    CycleActivity last_activity_{};
};

} // namespace ftlpu
