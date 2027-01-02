#pragma once
#include "ftlpu/sxm/config.hpp"
#include "ftlpu/sxm/instruction.hpp"
#include "ftlpu/sxm/stream_port_map.hpp"
#include "ftlpu/sxm/transpose_shift_array.hpp"
#include <algorithm>
#include <array>
#include <deque>
#include <optional>
#include <ostream>
#include <vector>

namespace ftlpu {
// Cycle-accurate register structures for LocalTranspose and VectorRotate.
// Matrix-scale waiting belongs in MEM, under compiler scheduling.
class SxmMemBuffered {
    // SxmSlice arbitrates access to the same physical shift arrays and SR clock.
    friend class SxmSlice;
    static constexpr auto S = sxm_config::superlanes;
    static constexpr auto K = sxm_config::lanes;
    using Planes = SxmTransposeShiftArray::Planes;
    using Direction = SxmTransposeShiftArray::Direction;
    struct Control {
        std::size_t start;
        StreamId src, dst;
        std::size_t planes, shift;
        Direction fill_direction;
    };
    struct Packet {
        Planes data;
        Control control;
    };
    using Beat = std::optional<Packet>;
    using Segments = std::array<Beat, S>;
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
    std::array<SxmTransposeShiftArray, S> transpose_arrays_{};
    std::deque<Control> transpose_controls_;
    Direction next_fill_{Direction::Up};
    std::optional<std::size_t> last_transpose_, last_rotate_;
    std::array<std::optional<Control>, S> rotate_controls_{};
    std::array<Delay, S> ingress_, egress_;
    std::array<Segments, sxm_config::rotate_switch_latency> rotate_pipe_{};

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
        if (transpose_controls_.empty()) return;
        for (std::size_t sl = 0; sl < S; ++sl) {
            const Control *fill = nullptr, *drain = nullptr;
            for (const auto& ctl : transpose_controls_) {
                if (cycle_ < ctl.start + sl) break;
                const auto age = cycle_ - ctl.start - sl;
                if (age < K) fill = &ctl;
                else if (age < 2*K) drain = &ctl;
            }
            if (!fill && !drain) continue;
            // One physical shift drains the previous block and admits the next.
            // Missing input during a drain shifts in bubbles, without stalling.
            const auto direction = drain ? SxmTransposeShiftArray::perpendicular(drain->fill_direction)
                                         : fill->fill_direction;
            if (fill && fill->fill_direction != direction)
                throw std::logic_error("SXM transpose shift direction conflict");
            const auto input = fill ? capture(fabric, *fill, sl) : Planes{};
            const auto output = transpose_arrays_[sl].clock(direction, input);
            if (drain) emit(fabric, *drain, sl, output);
        }
        if (cycle_ == transpose_controls_.front().start + S + 2*K - 2)
            transpose_controls_.pop_front();
    }
    // Each shift bit controls one level of S parallel 2:1 muxes. Trace each
    // output back to its input through the levels between two registers.
    static void mux_stage(std::size_t stage, Segments& input, Segments& output) {
        if (!input[0]) {
            output.fill(std::nullopt);
            return;
        }
        constexpr auto levels = sxm_config::rotate_mux_levels_per_cycle;
        const auto first = stage * levels;
        const auto end = std::min(first + levels, sxm_config::rotate_mux_levels);
        const auto shift = input[0]->control.shift;
        for (std::size_t dst = 0; dst < S; ++dst) {
            auto src = dst;
            for (auto bit = end; bit > first; --bit) {
                const auto distance = std::size_t{1} << (bit - 1);
                src = (shift & distance) ? (src + S - distance) % S : src;
            }
            output[dst] = std::move(input[src]);
        }
    }
    void rotate(StreamRegisterFabric& fabric) {
        // Read the last register before advancing the pipeline, including bubbles.
        for (std::size_t sl = 0; sl < S; ++sl) {
            auto output = egress_[sl].clock(std::move(rotate_pipe_.back()[sl]));
            if (output) emit(fabric, output->control, sl, output->data);
        }
        Segments aligned{};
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
        // Downstream first so each stage samples the previous edge's data and control.
        for (auto stage = rotate_pipe_.size() - 1; stage > 0; --stage)
            mux_stage(stage, rotate_pipe_[stage - 1], rotate_pipe_[stage]);
        mux_stage(0, aligned, rotate_pipe_.front());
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
    static constexpr auto kTransposeBytePlanes = sxm_config::byte_planes;
    const SxmStreamPortMap& ports() const noexcept { return ports_; }
    void reset() { *this = SxmMemBuffered(ports_); }
    void log_cycle(std::ostream& os) const {
        os << "sxm MEM-buffered single-array cycle " << cycle() << (idle() ? " idle" : " active") << '\n';
    }
    std::size_t cycle() const noexcept { return cycle_; }
    bool idle() const noexcept {
        return transpose_controls_.empty()
            && (!last_rotate_ || cycle_ > *last_rotate_ + sxm_config::rotate_latency + S - 1);
    }
    bool can_issue(const SxmInstruction& op) const {
        if (op.opcode != SxmOpcode::LocalTransposeToStream && op.opcode != SxmOpcode::VectorRotate) return false;
        op.validate_stream_operation();
        if (op.opcode == SxmOpcode::VectorRotate) return !rotate_controls_[0];
        return (!last_transpose_ || cycle_ - *last_transpose_ >= K)
            && transpose_controls_.size() < sxm_config::transpose_control_slots;
    }
    void issue(const SxmInstruction& op) {
        if (op.opcode != SxmOpcode::LocalTransposeToStream && op.opcode != SxmOpcode::VectorRotate)
            throw std::invalid_argument("SXM requires LocalTranspose or VectorRotate");
        op.validate_stream_operation();
        if (!can_issue(op)) throw std::logic_error("SXM instruction issue interval conflict");
        Control ctl{cycle_, StreamId::from_packed(op.src_streams[0].stream),
            StreamId::from_packed(op.dst_streams[0].stream), op.src_streams.size(), op.shift_distance, next_fill_};
        if (op.opcode == SxmOpcode::VectorRotate) {
            rotate_controls_[0] = ctl;
            last_rotate_ = cycle_;
        } else {
            transpose_controls_.push_back(ctl);
            last_transpose_ = cycle_;
            next_fill_ = SxmTransposeShiftArray::perpendicular(next_fill_);
        }
    }
    void evaluate(StreamRegisterFabric& fabric) {
        ports_.validate_for(fabric);
        if (!fabric.cycle_open()) throw std::logic_error("SXM requires an open SR cycle");
        if (!idle()) {
            check_inputs(fabric);
            transpose(fabric);
            if (last_rotate_ && cycle_ <= *last_rotate_ + sxm_config::rotate_latency + S - 1)
                rotate(fabric);
        }
        ++cycle_;
    }
};
} // namespace ftlpu
