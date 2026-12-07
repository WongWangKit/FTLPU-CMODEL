#pragma once
#include "ftlpu/sxm/config.hpp"
#include "ftlpu/sxm/instruction.hpp"
#include "ftlpu/sxm/stream_port_map.hpp"
#include <array>
#include <deque>
#include <optional>
#include <vector>

namespace ftlpu {
// Cycle-accurate register structures for LocalTranspose and VectorRotate.
// Matrix-scale waiting belongs in MEM, under compiler scheduling.
class SxmMemBuffered {
    static constexpr auto S = sxm_config::superlanes;
    static constexpr auto K = sxm_config::lanes;
    using Planes = std::array<StreamTileSegment, sxm_config::byte_planes>;
    using Matrix = std::array<std::array<std::array<StreamCell, sxm_config::byte_planes>, K>, K>;
    struct Control {
        std::size_t start;
        StreamId src, dst;
        std::size_t planes, shift;
        bool columns;
    };
    struct Packet {
        Planes data;
        Control control;
    };
    using Beat = std::optional<Packet>;
    struct Delay {
        std::vector<Beat> slots;
        std::size_t head{};
        Beat clock(Beat input) {
            if (slots.empty()) return input;
            std::swap(input, slots[head]);
            head = (head + 1) % slots.size();
            return input;
        }
    };
    SxmStreamPortMap ports_;
    std::size_t cycle_{};
    std::array<Matrix, S> data_{};
    std::deque<Control> transpose_controls_;
    bool next_columns_{};
    std::optional<std::size_t> last_transpose_, last_rotate_;
    std::array<std::optional<Control>, S> rotate_controls_{};
    std::array<Delay, S> ingress_, egress_;
    std::array<Beat, S> exchange_{};

    void require_input(const StreamRegisterFabric& fabric, const Control& ctl, std::size_t sl) const {
        for (std::size_t p = 0; p < ctl.planes; ++p) {
            const auto id = StreamId::from_packed(ctl.src.packed() + p);
            if (!fabric.segment_valid(ports_.input_column(id.direction()), sl, id))
                throw std::logic_error("SXM missing scheduled input at SL" + std::to_string(sl)
                    + " on SR " + std::to_string(id.packed()) + " cycle " + std::to_string(cycle_));
        }
    }
    Planes capture(StreamRegisterFabric& fabric, const Control& ctl, std::size_t sl) const {
        Planes result{};
        for (std::size_t p = 0; p < ctl.planes; ++p) {
            const auto id = StreamId::from_packed(ctl.src.packed() + p);
            const auto column = ports_.input_column(id.direction());
            result[p] = fabric.segment(column, sl, id);
            fabric.consume_segment(column, sl, id, "SXM stream capture");
        }
        return result;
    }
    void emit(StreamRegisterFabric& fabric, const Control& ctl, std::size_t sl, const Planes& data) const {
        for (std::size_t p = 0; p < ctl.planes; ++p) {
            const auto id = StreamId::from_packed(ctl.dst.packed() + p);
            fabric.stage_segment(ports_.output_column(id.direction()), sl, id, data[p], "SXM stream result");
        }
    }
    void check_inputs(const StreamRegisterFabric& fabric) const {
        for (const auto& ctl : transpose_controls_)
            for (std::size_t sl = 0; sl < S; ++sl)
                if (cycle_ >= ctl.start + sl && cycle_ < ctl.start + sl + K)
                    require_input(fabric, ctl, sl);
        for (std::size_t sl = 0; sl < S; ++sl)
            if (rotate_controls_[sl]) require_input(fabric, *rotate_controls_[sl], sl);
    }
    void transpose(StreamRegisterFabric& fabric) {
        // All old values are read BEFORE any same-edge writes from the next
        // block. Only one selected row/column (K elements) is overwritten.
        for (const auto& ctl : transpose_controls_) {
            for (std::size_t sl = 0; sl < S; ++sl) {
                if (cycle_ < ctl.start + sl + K || cycle_ >= ctl.start + sl + 2*K) continue;
                const auto col = cycle_ - ctl.start - sl - K;
                Planes result{};
                for (std::size_t p = 0; p < ctl.planes; ++p)
                    for (std::size_t lane = 0; lane < K; ++lane)
                        result[p][lane] = ctl.columns ? data_[sl][col][lane][p] : data_[sl][lane][col][p];
                emit(fabric, ctl, sl, result);
            }
        }
        for (const auto& ctl : transpose_controls_) {
            for (std::size_t sl = 0; sl < S; ++sl) {
                if (cycle_ < ctl.start + sl || cycle_ >= ctl.start + sl + K) continue;
                const auto row = cycle_ - ctl.start - sl;
                const auto input = capture(fabric, ctl, sl);
                for (std::size_t p = 0; p < ctl.planes; ++p)
                    for (std::size_t lane = 0; lane < K; ++lane) {
                        auto& cell = ctl.columns ? data_[sl][lane][row][p] : data_[sl][row][lane][p];
                        cell = input[p][lane];
                    }
            }
        }
        if (!transpose_controls_.empty() && cycle_ == transpose_controls_.front().start + S + 2*K - 2)
            transpose_controls_.pop_front();
    }
    void rotate(StreamRegisterFabric& fabric) {
        // Old switch registers feed fixed destination delays. Even bubbles
        // advance; there is no elastic queue, matrix FIFO or backpressure.
        for (std::size_t sl = 0; sl < S; ++sl) {
            auto output = egress_[sl].clock(std::move(exchange_[sl]));
            exchange_[sl].reset();
            if (output) emit(fabric, output->control, sl, output->data);
        }
        std::array<Beat, S> aligned{};
        for (std::size_t sl = 0; sl < S; ++sl) {
            Beat input;
            if (rotate_controls_[sl]) input = Packet{capture(fabric, *rotate_controls_[sl], sl), *rotate_controls_[sl]};
            aligned[sl] = ingress_[sl].clock(std::move(input));
        }
        for (std::size_t sl = 0; sl < S; ++sl) {
            if (aligned[sl].has_value() != aligned[0].has_value()
                || (aligned[sl] && aligned[sl]->control.start != aligned[0]->control.start))
                throw std::logic_error("SXM rotate vector alignment mismatch");
        }
        // One registered cyclic switch. The per-instruction shift travels with
        // the data, allowing a different shift/SR/width on every cycle.
        for (std::size_t sl = 0; sl < S; ++sl) {
            if (!aligned[sl]) continue;
            const auto dest = (sl + aligned[sl]->control.shift) % S;
            if (exchange_[dest]) throw std::logic_error("SXM rotate output collision");
            exchange_[dest] = std::move(aligned[sl]);
        }
        for (std::size_t sl = S - 1; sl > 0; --sl) rotate_controls_[sl] = rotate_controls_[sl - 1];
        rotate_controls_[0].reset();
    }
public:
    explicit SxmMemBuffered(SxmStreamPortMap ports) : ports_(std::move(ports)) {
        for (std::size_t sl = 0; sl < S; ++sl) {
            ingress_[sl].slots.resize(sxm_config::rotate_input_delay(sl));
            egress_[sl].slots.resize(sxm_config::rotate_output_delay(sl));
        }
    }
    std::size_t cycle() const noexcept { return cycle_; }
    bool idle() const noexcept {
        return transpose_controls_.empty() && (!last_rotate_ || cycle_ > *last_rotate_ + 2*S - 1);
    }
    bool can_issue(const SxmInstruction& op) const {
        if (!op.is_stream_operation()) return false;
        op.validate_stream_operation();
        if (op.opcode == SxmOpcode::VectorRotate) return !rotate_controls_[0];
        return (!last_transpose_ || cycle_ - *last_transpose_ >= K)
            && transpose_controls_.size() < sxm_config::transpose_control_slots;
    }
    void issue(const SxmInstruction& op) {
        if (!op.is_stream_operation())
            throw std::invalid_argument("MEM-buffered SXM requires LocalTranspose or VectorRotate; use MEM diagonal read/write for block exchange");
        op.validate_stream_operation();
        if (!can_issue(op)) throw std::logic_error("SXM instruction issue interval conflict");
        Control ctl{cycle_, StreamId::from_packed(op.src_streams[0].stream),
            StreamId::from_packed(op.dst_streams[0].stream), op.src_streams.size(), op.shift_distance, next_columns_};
        if (op.opcode == SxmOpcode::VectorRotate) {
            rotate_controls_[0] = ctl;
            last_rotate_ = cycle_;
        } else {
            transpose_controls_.push_back(ctl);
            last_transpose_ = cycle_;
            next_columns_ = !next_columns_;
        }
    }
    void evaluate(StreamRegisterFabric& fabric) {
        ports_.validate_for(fabric);
        if (!fabric.cycle_open()) throw std::logic_error("SXM requires an open SR cycle");
        check_inputs(fabric);
        transpose(fabric);
        rotate(fabric);
        ++cycle_;
    }
};
} // namespace ftlpu
