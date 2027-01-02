#pragma once
#include "ftlpu/core/stream.hpp"
#include <bit>
#include <deque>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace ftlpu {
// Double-buffered sparse SR events. Validity and broadcast consumption
// are lane masks. Bytes, last, tag and transport provenance travel together.
class StreamEvents {
    using Mask = std::uint64_t;
    static_assert(hw::kLanesPerTile < 64);
    static constexpr Mask all = (Mask{1} << hw::kLanesPerTile) - 1;
    // A fully valid segment is immutable until its final consumer. A link
    // can forward its slot (including to several destinations) without
    // copying all lane records at every hop. Partial merges own fresh slots.
    struct Payload {
        StreamPayloadTileSegment bytes{};
        std::uint64_t tag{};
        unsigned references{};
        bool packed{}, transport{};
        mutable bool expanded{};
        mutable StreamTileSegment cells{};

        // A MEM/C2C vector segment is one event. Expand only for a consumer
        // which actually needs the per-lane representation.
        const StreamTileSegment& view() const {
            if (packed && !expanded) {
                for (std::size_t i = 0; i < bytes.size(); ++i) {
                    cells[i] = StreamCell::Valid(bytes[i], i + 1 == bytes.size(), tag);
                    cells[i].transport = transport;
                }
                expanded = true;
            }
            return cells;
        }
    };
    std::deque<Payload> payloads_{1}; // slot zero is the all-invalid sentinel
    std::vector<unsigned> free_;
    struct Segment {
        std::size_t key{};
        unsigned slot{};
        Mask valid{}, consumed{}, transport{};
    };
    struct Frame {
        std::vector<Segment> live;
        std::vector<unsigned> index;
        // Index streams by column and SL. Valid/consumed masks remain the
        // authority for incomplete segments and multiple consumers.
        std::vector<std::uint64_t> streams;
        void clear() {
            for (const auto& s : live) {
                index[s.key] = 0;
                streams[s.key / hw::kStreams] = 0;
            }
            live.clear();
        }
        void record(std::size_t key) {
            index[key] = static_cast<unsigned>(live.size());
            streams[key / hw::kStreams] |= Mask{1} << (key % hw::kStreams);
        }
        Segment& get(std::size_t key) {
            auto& id = index[key];
            if (!id) {
                live.emplace_back();
                live.back().key = key;
                record(key);
            }
            return live[id-1];
        }
        const Segment& lookup(std::size_t key) const {
            static const Segment empty{};
            const auto i = index[key];
            return i ? live[i-1] : empty;
        }
    };
    Frame current_, next_;
    Payload& allocate(Segment& s, bool complete) {
        if (!s.slot) {
            if (free_.empty()) {
                s.slot = static_cast<unsigned>(payloads_.size());
                payloads_.emplace_back();
            } else {
                s.slot = free_.back();
                free_.pop_back();
                if (!complete) payloads_[s.slot].cells = {};
            }
            auto& p = payloads_[s.slot];
            p.references = 1;
            p.packed = p.expanded = false;
        }
        return payloads_[s.slot];
    }
    void release(Frame& frame) {
        for (const auto& s : frame.live)
            if (s.slot && !--payloads_[s.slot].references) free_.push_back(s.slot);
        frame.clear();
    }
    static std::size_t key(std::size_t column, std::size_t tile, StreamId stream) {
        return (column * hw::kTileRows + tile) * hw::kStreams + stream.packed();
    }
    void forward(const Segment& s, std::size_t dest, Mask mask) {
        if (mask == all && !next_.index[dest]) {
            next_.live.emplace_back(s);
            ++payloads_[s.slot].references;
            next_.live.back().key = dest;
            next_.record(dest);
            return;
        }
        auto& d = next_.get(dest);
        if (d.valid & mask) throw std::logic_error("Fast SR forwarding collision");
        d.valid |= mask;
        d.transport |= mask & s.transport;
        auto& dst = allocate(d, mask == all).cells;
        const auto& src = payloads_[s.slot].view();
        for (; mask; mask &= mask-1) {
            const auto lane = std::countr_zero(mask);
            dst[lane] = src[lane];
        }
    }
public:
    void enable(std::size_t columns) {
        current_.index.resize(columns * hw::kTileRows * hw::kStreams);
        next_.index.resize(current_.index.size());
        current_.streams.resize(columns * hw::kTileRows);
        next_.streams.resize(current_.streams.size());
    }
    bool enabled() const noexcept { return !current_.index.empty(); }
    void clear() {
        current_.clear();
        next_.clear();
        free_.clear();
        for (std::size_t i = 1; i < payloads_.size(); ++i) {
            payloads_[i] = {};
            free_.push_back(static_cast<unsigned>(i));
        }
    }
    bool empty() const { return current_.live.empty() && next_.live.empty(); }
    bool has_column(std::size_t col) const {
        for (std::size_t t = 0; t < hw::kTileRows; ++t)
            if (current_.streams.at(col * hw::kTileRows + t)) return true;
        return false;
    }
    std::uint64_t live_streams(std::size_t col, std::size_t tile, StreamDirection dir) const {
        const auto base = (col * hw::kTileRows + tile) * hw::kStreams
            + (dir == StreamDirection::West ? hw::kEastStreams : 0);
        const auto shift = dir == StreamDirection::West ? hw::kEastStreams : 0;
        auto streams = (current_.streams.at(col * hw::kTileRows + tile) >> shift)
                       & ((Mask{1} << hw::kStreamsPerDirection) - 1);
        for (auto bits = streams; bits; bits &= bits - 1) {
            const auto i = std::countr_zero(bits);
            const auto& s = current_.lookup(base + i);
            if (s.valid != all || s.consumed) streams &= ~(Mask{1} << i);
        }
        return streams;
    }
    bool empty_kind(bool transport) const {
        for (auto* frame : {&current_, &next_})
            for (const auto& s : frame->live)
                if (transport ? s.transport : s.valid & ~s.transport) return false;
        return true;
    }
    const StreamCell& cell(std::size_t col, std::size_t tile, std::size_t lane, StreamId stream) const {
        return segment(col,tile,stream)[lane];
    }
    const StreamTileSegment& segment(std::size_t col, std::size_t tile, StreamId stream) const {
        return payloads_[current_.lookup(key(col,tile,stream)).slot].view();
    }
    Mask valid_lanes(std::size_t col, std::size_t tile, StreamId stream) const {
        return current_.lookup(key(col, tile, stream)).valid;
    }
    bool staged_any(std::size_t col, std::size_t tile, StreamId stream) const {
        return next_.lookup(key(col, tile, stream)).valid != 0;
    }
    bool valid(std::size_t col, std::size_t tile, StreamId stream, bool unconsumed, bool staged=false) const {
        const auto& s = (staged ? next_ : current_).lookup(key(col,tile,stream));
        return s.valid == all && (!unconsumed || !s.consumed);
    }
    void write(std::size_t col, std::size_t tile, std::size_t lane, StreamId stream, StreamCell value) {
        auto& s = next_.get(key(col,tile,stream));
        const auto bit = Mask{1} << lane;
        if (s.valid & bit) throw std::logic_error("Fast SR overlapping lane writes");
        s.valid |= bit;
        if (value.transport) s.transport |= bit;
        allocate(s, false).cells[lane] = value;
    }
    void write_payload(std::size_t col, std::size_t tile, StreamId stream,
                       const StreamPayloadTileSegment& values, std::uint64_t tag, bool transport) {
        auto& s = next_.get(key(col, tile, stream));
        if (s.valid) throw std::logic_error("Fast SR overlapping segment write");
        s.valid = all;
        s.transport = transport ? all : 0;
        auto& p = allocate(s, true);
        p.packed = true;
        p.bytes = values;
        p.tag = tag;
        p.transport = transport;
    }
    bool read_payload(std::size_t col, std::size_t tile, StreamId stream, bool consume,
                      StreamPayloadTileSegment& bytes, std::uint64_t& tag, bool& transport) {
        const auto id = current_.index[key(col, tile, stream)];
        if (!id) return false;
        auto& s = current_.live[id - 1];
        if (s.valid != all) return false;
        if (consume) s.consumed = all;
        const auto& p = payloads_[s.slot];
        transport = s.transport == all;
        if (p.packed) {
            bytes = p.bytes;
            tag = p.tag;
        } else {
            tag = p.cells.front().vector_tag;
            for (std::size_t i = 0; i < bytes.size(); ++i) bytes[i] = p.cells[i].data;
        }
        return true;
    }
    // Read the current frame only. A consumer may broadcast the same segment
    // more than once. A partial segment is neither consumed nor returned.
    const StreamTileSegment* read_complete(std::size_t col, std::size_t tile,
                                           StreamId stream, bool consume) {
        const auto id = current_.index[key(col, tile, stream)];
        if (!id) return nullptr;
        auto& s = current_.live[id - 1];
        if (s.valid != all) return nullptr;
        if (consume) s.consumed = all;
        return &payloads_[s.slot].view();
    }
    void consume_all(std::size_t col, std::size_t tile, StreamId stream) {
        const auto i = current_.index[key(col, tile, stream)];
        if (!i || current_.live[i-1].valid != all)
            throw std::logic_error("Fast read of incomplete SR segment");
        current_.live[i-1].consumed = all;
    }
    void consume(std::size_t col, std::size_t tile, std::size_t lane, StreamId stream) {
        auto& s = current_.get(key(col,tile,stream));
        s.consumed |= Mask{1} << lane;
    }
    void hold() {
        if (!next_.live.empty()) throw std::logic_error("SR HOLD must precede producers");
        for (const auto& s : current_.live)
            if (s.consumed) throw std::logic_error("SR HOLD must precede consumers");
        for (auto& s : current_.live) {
            const auto mask = s.valid & ~s.transport;
            if (mask) forward(s, s.key, mask);
            s.consumed |= mask;
        }
    }
    template<class Routes, class Activity>
    void route(const Routes& routes, Activity& activity) {
        for (const auto& s : current_.live) {
            const auto mask = s.valid & ~s.consumed;
            if (!mask) continue;
            constexpr auto stride = hw::kTileRows * hw::kStreams;
            const bool west = s.key % hw::kStreams >= hw::kEastStreams;
            for (const auto dst : routes.at(s.key / stride)[west]) {
                if (dst >= next_.index.size() / stride) throw std::out_of_range("SR link destination");
                forward(s, dst * stride + s.key % stride, mask);
                const auto n = mask == all ? hw::kLanesPerTile : std::popcount(mask);
                activity.staged_writes += n;
                (west ? activity.west_staged_writes : activity.east_staged_writes) += n;
            }
        }
    }
    void commit() {
        release(current_);
        std::swap(current_, next_);
    }
};
} // namespace ftlpu
