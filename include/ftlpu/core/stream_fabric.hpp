#pragma once

#include "ftlpu/core/hardware_params.hpp"
#include "ftlpu/core/stream.hpp"
#include "ftlpu/core/stream_events.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <limits>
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

    explicit StreamRegisterFabric(std::size_t column_count, bool sparse = false)
        : columns_(column_count)
        , current_(sparse ? 0 : column_count)
        , next_(sparse ? 0 : column_count)
        , next_producers_(sparse ? 0 : column_count)
        , consumed_(sparse ? 0 : column_count)
        , last_staged_cycle_(column_count * hw::kTileRows
              * hw::kLanesPerTile * hw::kStreams,
              std::numeric_limits<std::size_t>::max())
    {
        if (column_count == 0) {
            throw std::invalid_argument("stream-register fabric must contain at least one column");
        }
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
        events_.clear();
        clear_columns(current_);
        clear_columns(next_);
        clear_producers();
        clear_consumed();
        current_cells_.clear();
        next_cells_.clear();
        consumed_cells_.clear();
        std::fill(last_staged_cycle_.begin(), last_staged_cycle_.end(),
            std::numeric_limits<std::size_t>::max());
        cycle_ = 0;
        cycle_open_ = false;
        current_activity_ = {};
        last_activity_ = {};
    }

    std::size_t column_count() const noexcept
    {
        return columns_;
    }

    std::size_t cycle() const noexcept
    {
        return cycle_;
    }

    bool cycle_open() const noexcept
    {
        return cycle_open_;
    }

    bool empty() const noexcept
    {
        return events_.enabled() ? events_.empty() : current_cells_.empty() && next_cells_.empty();
    }

    bool may_forward_from(std::size_t column) const {
        return !events_.enabled() || events_.has_column(column);
    }
    std::uint64_t live_streams(std::size_t col, std::size_t tile, StreamDirection dir) const {
        return events_.live_streams(col, tile, dir);
    }
    bool compute_empty() const noexcept
    {
        if (events_.enabled()) return events_.empty_kind(false);
        for (const auto encoded : current_cells_) {
            const auto p = decode_cell(encoded);
            if (!select(current_[p.column].lanes[p.tile][p.lane], p.stream).transport)
                return false;
        }
        for (const auto encoded : next_cells_) {
            const auto p = decode_cell(encoded);
            if (!select(next_[p.column].lanes[p.tile][p.lane], p.stream).transport)
                return false;
        }
        return true;
    }

    bool transport_empty() const noexcept
    {
        if (events_.enabled()) return events_.empty_kind(true);
        for (const auto encoded : current_cells_) {
            const auto p = decode_cell(encoded);
            if (select(current_[p.column].lanes[p.tile][p.lane], p.stream).transport)
                return false;
        }
        for (const auto encoded : next_cells_) {
            const auto p = decode_cell(encoded);
            if (select(next_[p.column].lanes[p.tile][p.lane], p.stream).transport)
                return false;
        }
        return true;
    }

    const CycleActivity& last_cycle_activity() const noexcept
    {
        return last_activity_;
    }

    void begin_cycle()
    {
        if (cycle_open_) {
            throw std::logic_error("stream-register cycle is already open");
        }
        // commit_cycle() leaves the staging state clean. Do not rescan the
        // complete fabric a second time at the start of every cycle.
        current_activity_ = {};
        cycle_open_ = true;
    }

    // HOLD is a register enable, not a new SR producer. Preserve each
    // computation cell in its own slot across the double-buffer swap. Reuse
    // the passive-link mask so only the transport wavefront is forwarded.
    // Reserve these slots before RX, MEM or links can drive the next state.
    void hold_compute_cells()
    {
        require_open_cycle();
        if (events_.enabled()) return events_.hold();
        if (!next_cells_.empty() || !consumed_cells_.empty())
            throw std::logic_error("SR HOLD must precede producers and consumers");
        for (const auto encoded : current_cells_) {
            const auto p = decode_cell(encoded);
            const auto& src = select(current_[p.column].lanes[p.tile][p.lane], p.stream);
            if (src.transport) continue;
            select(next_[p.column].lanes[p.tile][p.lane], p.stream) = src;
            next_cells_.push_back(encoded);
            select(consumed_[p.column].lanes[p.tile][p.lane], p.stream) = true;
            consumed_cells_.push_back(encoded);
        }
    }

    const StreamCell& cell(
        std::size_t column,
        std::size_t tile,
        std::size_t lane,
        StreamId stream) const
    {
        check_location(column, tile, lane, stream);
        if (events_.enabled()) return events_.cell(column,tile,lane,stream);
        return select(current_[column].lanes[tile][lane], stream);
    }

    StreamTileSegment segment(std::size_t column, std::size_t tile, StreamId stream) const
    {
        check_column(column);
        check_tile(tile);
        if (events_.enabled()) return events_.segment(column,tile,stream);
        StreamTileSegment result{};
        for (std::size_t lane = 0; lane < hw::kLanesPerTile; ++lane) {
            result[lane] = cell(column, tile, lane, stream);
        }
        return result;
    }

    StreamSliceVector vector(std::size_t column, StreamId stream) const
    {
        check_column(column);
        StreamSliceVector result{};
        for (std::size_t tile = 0; tile < hw::kTileRows; ++tile) {
            result[tile] = segment(column, tile, stream);
        }
        return result;
    }

    bool segment_valid(std::size_t column, std::size_t tile, StreamId stream) const
    {
        if (events_.enabled()) {
            check_column(column);
            check_tile(tile);
            return events_.valid(column,tile,stream,false,false);
        }
        for (std::size_t lane = 0; lane < hw::kLanesPerTile; ++lane) {
            if (!cell(column, tile, lane, stream).valid) {
                return false;
            }
        }
        return true;
    }

    bool segment_available_for_forwarding(
        std::size_t column, std::size_t tile, StreamId stream) const
    {
        if (events_.enabled()) {
            check_column(column);
            check_tile(tile);
            return events_.valid(column,tile,stream,true,false);
        }
        for (std::size_t lane = 0; lane < hw::kLanesPerTile; ++lane)
            if (!cell(column, tile, lane, stream).valid ||
                is_consumed(column, tile, lane, stream))
                return false;
        return true;
    }

    bool staged_segment_valid(
        std::size_t column, std::size_t tile, StreamId stream) const
    {
        if (events_.enabled()) {
            check_column(column);
            check_tile(tile);
            return events_.valid(column,tile,stream,false,true);
        }
        check_column(column);
        check_tile(tile);
        for (std::size_t lane = 0; lane < hw::kLanesPerTile; ++lane) {
            if (!select(next_[column].lanes[tile][lane], stream).valid)
                return false;
        }
        return true;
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
        std::string result;
        for (std::size_t lane = 0; lane < hw::kLanesPerTile; ++lane) {
            if (!result.empty()) result += ",";
            const auto value = last_staged_cycle_[event_segment_base(column, tile, stream) + lane];
            result += value == std::numeric_limits<std::size_t>::max()
                ? "none" : std::to_string(value);
        }
        return result;
    }

    void stage_write(
        std::size_t column,
        std::size_t tile,
        std::size_t lane,
        StreamId stream,
        StreamCell value,
        const char* producer = "functional slice",
        bool transport_ingress = false)
    {
        require_open_cycle();
        check_location(column, tile, lane, stream);
        if (!value.valid) {
            return;
        }

        if (events_.enabled()) {
            if (transport_ingress) {
                value.transport = true;
                ++current_activity_.c2c_staged_writes;
            }
            events_.write(column,tile,lane,stream,value);
            ++current_activity_.staged_writes;
            (stream.direction() == StreamDirection::East
                ? current_activity_.east_staged_writes : current_activity_.west_staged_writes)++;
            last_staged_cycle_[event_segment_base(column, tile, stream) + lane] = cycle_ + 1;
            return;
        }
        auto& destination = select(next_[column].lanes[tile][lane], stream);
        if (destination.valid) {
            const auto existing = select(
                next_producers_[column].lanes[tile][lane], stream);
            throw std::logic_error(
                std::string("stream-register write collision at column ")
                + std::to_string(column) + ", tile " + std::to_string(tile)
                + ", lane " + std::to_string(lane) + ", stream "
                + direction_name(stream.direction()) + std::to_string(stream.index())
                + " while staging " + producer + "; existing producer="
                + producer_name(existing));
        }
        if (transport_ingress) {
            value.transport = true;
            ++current_activity_.c2c_staged_writes;
        }
        destination = value;
        select(next_producers_[column].lanes[tile][lane], stream) =
            classify_producer(producer);
        next_cells_.push_back(encode_cell(column, tile, lane, stream));
        last_staged_cycle_[event_segment_base(column, tile, stream) + lane] = cycle_ + 1;
        ++current_activity_.staged_writes;
        if (stream.direction() == StreamDirection::East)
            ++current_activity_.east_staged_writes;
        else
            ++current_activity_.west_staged_writes;
    }

    void stage_segment(
        std::size_t column,
        std::size_t tile,
        StreamId stream,
        const StreamTileSegment& values,
        const char* producer = "functional slice",
        bool transport_ingress = false)
    {
        for (std::size_t lane = 0; lane < hw::kLanesPerTile; ++lane) {
            stage_write(column, tile, lane, stream, values[lane], producer, transport_ingress);
        }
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
            std::fill_n(last_staged_cycle_.data() + event_segment_base(r.sr_column, r.tile, r.stream),
                        hw::kLanesPerTile, cycle_ + 1);
        }
        current_activity_.staged_writes += responses.size() * hw::kLanesPerTile;
        current_activity_.east_staged_writes += east * hw::kLanesPerTile;
        current_activity_.west_staged_writes += (responses.size() - east) * hw::kLanesPerTile;
    }

    void stage_payload_segment(
        std::size_t column,
        std::size_t tile,
        StreamId stream,
        const StreamPayloadTileSegment& values,
        std::uint64_t vector_tag = 0,
        const char* producer = "functional slice",
        bool transport_ingress = false)
    {
        if (events_.enabled()) {
            require_open_cycle();
            check_location(column, tile, 0, stream);
            events_.write_payload(column, tile, stream, values, vector_tag, transport_ingress);
            current_activity_.staged_writes += hw::kLanesPerTile;
            if (transport_ingress) current_activity_.c2c_staged_writes += hw::kLanesPerTile;
            (stream.direction() == StreamDirection::East ? current_activity_.east_staged_writes
                : current_activity_.west_staged_writes) += hw::kLanesPerTile;
            std::fill_n(last_staged_cycle_.data() + event_segment_base(column, tile, stream),
                        hw::kLanesPerTile, cycle_ + 1);
            return;
        }
        for (std::size_t lane = 0; lane < hw::kLanesPerTile; ++lane) {
            stage_write(
                column,
                tile,
                lane,
                stream,
                StreamCell::Valid(values[lane], lane + 1 == hw::kLanesPerTile, vector_tag),
                producer, transport_ingress);
        }
    }

    void consume(
        std::size_t column,
        std::size_t tile,
        std::size_t lane,
        StreamId stream,
        const char* consumer = "functional slice")
    {
        require_open_cycle();
        check_location(column, tile, lane, stream);
        const auto& source = cell(column, tile, lane, stream);
        if (!source.valid) {
            throw std::logic_error(
                std::string("read of invalid stream cell by ") + consumer
                + " at column " + std::to_string(column) + ", tile "
                + std::to_string(tile) + ", lane " + std::to_string(lane));
        }

        // Consumption is a broadcast read. Multiple functional units may
        // observe the same current-cycle cell; the shared flag only suppresses
        // passive forwarding after at least one consumer has read it.
        if (events_.enabled()) return events_.consume(column,tile,lane,stream);
        auto& consumed = select(consumed_[column].lanes[tile][lane], stream);
        if (!consumed)
            consumed_cells_.push_back(
                encode_cell(column, tile, lane, stream));
        consumed = true;
    }

    void consume_segment(
        std::size_t column,
        std::size_t tile,
        StreamId stream,
        const char* consumer = "functional slice")
    {
        if (events_.enabled()) {
            require_open_cycle();
            check_location(column, tile, 0, stream);
            return events_.consume_all(column, tile, stream);
        }
        for (std::size_t lane = 0; lane < hw::kLanesPerTile; ++lane) {
            consume(column, tile, lane, stream, consumer);
        }
    }

    // Passive SR-to-SR transfer.  Functional slices should first mark any
    // consumed cells and stage their outputs; then the system stages enabled
    // links. Multiple consumers may read a cell, but a value consumed by any
    // functional unit does not continue downstream.
    void stage_link(const Link& link)
    {
        require_open_cycle();
        if (!link.enabled) {
            return;
        }
        check_column(link.source_column);
        check_column(link.destination_column);
        if (events_.enabled()) {
            Destinations links(column_count());
            links[link.source_column][link.direction == StreamDirection::West].push_back(link.destination_column);
            return stage_live_links(links);
        }

        for (const std::size_t encoded : current_cells_) {
            const auto location = decode_cell(encoded);
            if (location.column != link.source_column
                || location.stream.direction() != link.direction
                || is_consumed(location.column, location.tile,
                    location.lane, location.stream))
                continue;
            stage_write(link.destination_column, location.tile,
                location.lane, location.stream,
                cell(location.column, location.tile,
                    location.lane, location.stream),
                "passive SR link");
        }
    }

    void stage_links(const std::vector<Link>& links)
    {
        for (const auto& link : links) {
            stage_link(link);
        }
    }

    // Fast mode visits only sources carrying an event. The same
    // stage_write still arbitrates every live cell, including fan-out.
    using Destinations = std::vector<std::array<std::vector<std::size_t>, 2>>;
    void stage_live_links(const Destinations& destinations)
    {
        require_open_cycle();
        if (events_.enabled()) return events_.route(destinations, current_activity_);
        for (const auto encoded : current_cells_) {
            const auto p = decode_cell(encoded);
            if (is_consumed(p.column, p.tile, p.lane, p.stream)) continue;
            const auto& targets = destinations.at(p.column)[p.stream.direction() == StreamDirection::West];
            for (const auto dst : targets)
                stage_write(dst, p.tile, p.lane, p.stream,
                    cell(p.column, p.tile, p.lane, p.stream), "passive SR link");
        }
    }

    // Stage the default adjacent-column links across the complete fabric.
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
        for (const std::size_t encoded : current_cells_) {
            const auto location = decode_cell(encoded);
            if (is_consumed(location.column, location.tile,
                    location.lane, location.stream))
                continue;
            const bool east = location.stream.direction()
                == StreamDirection::East;
            if ((east && location.column + 1 >= column_count())
                || (!east && location.column == 0))
                continue;
            const std::size_t destination = east
                ? location.column + 1 : location.column - 1;
            stage_write(destination, location.tile, location.lane,
                location.stream,
                cell(location.column, location.tile,
                    location.lane, location.stream),
                "passive SR link");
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
        current_.swap(next_);
        last_activity_ = current_activity_;
        for (const std::size_t encoded : current_cells_) {
            const auto location = decode_cell(encoded);
            select(next_[location.column].lanes[location.tile][location.lane],
                location.stream) = StreamCell::Invalid();
        }
        current_cells_.swap(next_cells_);
        next_cells_.clear();
        for (const std::size_t encoded : current_cells_) {
            const auto location = decode_cell(encoded);
            select(next_producers_[location.column]
                       .lanes[location.tile][location.lane],
                location.stream) = ProducerKind::None;
        }
        for (const std::size_t encoded : consumed_cells_) {
            const auto location = decode_cell(encoded);
            select(consumed_[location.column]
                       .lanes[location.tile][location.lane],
                location.stream) = false;
        }
        consumed_cells_.clear();
        cycle_open_ = false;
        ++cycle_;
    }

    // Initialization hook for tests/host staging before cycle 0.  Runtime
    // producers should use begin_cycle + stage_write + commit_cycle instead.
    void initialize_cell(
        std::size_t column,
        std::size_t tile,
        std::size_t lane,
        StreamId stream,
        StreamCell value)
    {
        if (events_.enabled()) throw std::logic_error("Fast SR requires hardware ingress");
        if (cycle_open_) {
            throw std::logic_error("cannot initialize stream fabric during an open cycle");
        }
        check_location(column, tile, lane, stream);
        auto& destination = select(
            current_[column].lanes[tile][lane], stream);
        if (!destination.valid && value.valid)
            current_cells_.push_back(
                encode_cell(column, tile, lane, stream));
        else if (destination.valid && !value.valid) {
            const std::size_t encoded =
                encode_cell(column, tile, lane, stream);
            std::erase(current_cells_, encoded);
        }
        destination = value;
    }

private:
    struct CellLocation {
        std::size_t column{0};
        std::size_t tile{0};
        std::size_t lane{0};
        StreamId stream{StreamId::East(0)};
    };

    struct LaneConsumeMask {
        std::array<bool, hw::kEastStreams> east{};
        std::array<bool, hw::kWestStreams> west{};
    };

    struct ColumnConsumeMask {
        std::array<std::array<LaneConsumeMask, hw::kLanesPerTile>, hw::kTileRows> lanes{};
    };

    enum class ProducerKind : std::uint8_t {
        None,
        MemRead,
        Sxm,
        External,
        C2c,
        Other,
    };

    struct LaneProducerMap {
        std::array<ProducerKind, hw::kEastStreams> east{};
        std::array<ProducerKind, hw::kWestStreams> west{};
    };

    struct ColumnProducerMap {
        std::array<std::array<LaneProducerMap, hw::kLanesPerTile>, hw::kTileRows>
            lanes{};
    };

    static StreamCell& select(StreamLaneRegisterFile& lane, StreamId stream)
    {
        return stream.direction() == StreamDirection::East
            ? lane.east[stream.index()]
            : lane.west[stream.index()];
    }

    static const StreamCell& select(const StreamLaneRegisterFile& lane, StreamId stream)
    {
        return stream.direction() == StreamDirection::East
            ? lane.east[stream.index()]
            : lane.west[stream.index()];
    }

    static bool& select(LaneConsumeMask& lane, StreamId stream)
    {
        return stream.direction() == StreamDirection::East
            ? lane.east[stream.index()]
            : lane.west[stream.index()];
    }

    static const bool& select(const LaneConsumeMask& lane, StreamId stream)
    {
        return stream.direction() == StreamDirection::East
            ? lane.east[stream.index()]
            : lane.west[stream.index()];
    }

    static ProducerKind& select(LaneProducerMap& lane, StreamId stream)
    {
        return stream.direction() == StreamDirection::East
            ? lane.east[stream.index()]
            : lane.west[stream.index()];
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

    // Sparse events stage complete segments on the common path. Keep their
    // diagnostic timestamps adjacent, independently of dense cell layout.
    static std::size_t event_segment_base(std::size_t column, std::size_t tile, StreamId stream) {
        return ((column * hw::kTileRows + tile) * hw::kStreams + stream.packed()) * hw::kLanesPerTile;
    }

    static std::size_t encode_cell(
        std::size_t column,
        std::size_t tile,
        std::size_t lane,
        StreamId stream)
    {
        return (((column * hw::kTileRows + tile)
                    * hw::kLanesPerTile + lane)
                   * hw::kStreams)
            + stream.packed();
    }

    static CellLocation decode_cell(std::size_t encoded)
    {
        const auto stream = StreamId::from_packed(encoded % hw::kStreams);
        encoded /= hw::kStreams;
        const std::size_t lane = encoded % hw::kLanesPerTile;
        encoded /= hw::kLanesPerTile;
        const std::size_t tile = encoded % hw::kTileRows;
        return CellLocation {
            encoded / hw::kTileRows, tile, lane, stream};
    }

    static void clear_columns(std::vector<StreamRegisterColumn>& columns)
    {
        std::fill(columns.begin(), columns.end(), StreamRegisterColumn {});
    }

    void clear_consumed()
    {
        std::fill(consumed_.begin(), consumed_.end(), ColumnConsumeMask {});
    }

    void clear_producers()
    {
        std::fill(next_producers_.begin(), next_producers_.end(),
            ColumnProducerMap {});
    }

    bool is_consumed(
        std::size_t column,
        std::size_t tile,
        std::size_t lane,
        StreamId stream) const
    {
        return select(consumed_[column].lanes[tile][lane], stream);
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
    std::vector<StreamRegisterColumn> current_{};
    std::vector<StreamRegisterColumn> next_{};
    std::vector<ColumnProducerMap> next_producers_{};
    std::vector<ColumnConsumeMask> consumed_{};
    std::vector<std::size_t> current_cells_{};
    std::vector<std::size_t> next_cells_{};
    std::vector<std::size_t> consumed_cells_{};
    std::vector<std::size_t> last_staged_cycle_{};
    std::size_t cycle_{0};
    bool cycle_open_{false};
    CycleActivity current_activity_{};
    CycleActivity last_activity_{};
};

} // namespace ftlpu
