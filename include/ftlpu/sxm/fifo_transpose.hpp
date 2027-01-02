#pragma once
#include "ftlpu/core/stream_port.hpp"
#include "ftlpu/sxm/transpose_shift_array.hpp"
#include "ftlpu/sxm/stream_port_map.hpp"
#include "ftlpu/sxm/instruction.hpp"
#include <array>
#include <deque>
#include <cstdint>
#include <utility>
#include <vector>

namespace ftlpu {
// A packet carries the two parallel byte planes of one superlane segment.
class SxmFifoTranspose {
    static constexpr int S = sxm_fifo::superlanes, K = sxm_fifo::lanes;
    static_assert(S > 0 && K > 0);
    using Pair = SxmTransposeShiftArray::Planes;
    using Direction = SxmTransposeShiftArray::Direction;
    struct Packet {
        Pair data;
        StreamId dest;
    };
    // Only descriptors traverse the exchange. Payloads occupy a fixed pool
    // with one position per physical delay slot plus one incoming wave.
    // Keep all the per-hop registers and the original checks at each switch.
    struct Beat {
        std::size_t id{}; // zero is a bubble
        int target{}, position{};
        explicit operator bool() const { return id != 0; }
    };
    std::vector<Packet> packets_;
    std::vector<std::size_t> free_;

    Beat inject(Pair&& data, int target, int sl, StreamId dest) {
        if (free_.empty()) throw std::logic_error("SXM FIFO payload pool exhausted");
        const auto id = free_.back();
        free_.pop_back();
        packets_[id - 1] = {std::move(data), dest};
        return {id, target, sl};
    }
    using Wave = std::array<Beat, S>;
    // Depth is fixed at construction. One push/pop per clock, including bubbles.
    struct Delay {
        std::vector<Beat> slots;
        std::size_t head{};
        Beat clock(Beat in) {
            if (slots.empty()) return in;
            std::swap(in, slots[head]);
            head = (head+1) % slots.size();
            return in;
        }
    };
    struct Command {
        std::size_t start;
        StreamId src, dst;
        int first_direction;
    };
    std::array<Delay, S> before_, after_;
    std::array<Wave, sxm_fifo::exchange_stages> stages_{};
    std::deque<Command> commands_;
    int next_direction_{};

    // For an ingress wave emitted at t, source s and target d obey
    // t = issue + K + K*(s+d) + local_column. Two overlapping
    // matrices have sums differing by at least S because issue II >= S*K.
    // Their active intervals are disjoint, even with arbitrary issue gaps.
    Wave interval_exchange(Wave input) {
        Wave output{};
        output.swap(stages_.back());
        for (int stage = sxm_fifo::exchange_stages - 1; stage >= 0; --stage) {
            auto& prev = stage == 0 ? input : stages_[stage - 1];
            auto& next = stages_[stage];
            for (int port = 0; port < S; ++port) {
                if (!prev[port]) continue;
                const auto& packet = prev[port];
                // position holds the ingress SL on this topology. The stage
                // array index is the physical SL occupied in the current tick.
                const int dest = sxm_fifo::interval_exchange_port(
                    stage, port, packet.position + packet.target, S);
                if (next[dest]) throw std::logic_error("SXM interval exchange collision");
                if (stage + 1 == sxm_fifo::exchange_stages && dest != packet.target)
                    throw std::logic_error("SXM interval exchange target mismatch");
                next[dest] = std::exchange(prev[port], Beat{});
            }
        }
        return output;
    }

    // Set the target bits from high to low. A distance-2 switch consists of
    // two adjacent registered hops. During a multi-hop switch, each original
    // port has its own wire/register, including both central crossing paths.
    Wave exchange(Wave input) {
        if constexpr (!sxm_fifo::binary_exchange) return interval_exchange(std::move(input));
        int stage = int(stages_.size())-1;
        Wave output{};
        if constexpr (S == 1) return input;
        output.swap(stages_.back());
        for (int distance=1; distance<S; distance*=2) {
            for (int hop=distance-1; hop>=0; --hop, --stage) {
                auto& prev = stage ? stages_[stage-1] : input;
                auto& next = stages_[stage];
                for (int origin=0; origin<S; ++origin) {
                    if (!prev[origin]) continue;
                    auto packet = std::exchange(prev[origin], Beat{});
                    if ((origin ^ packet.target) & distance)
                        packet.position += (origin & distance) ? -1 : 1;
                    const auto port = hop+1==distance ? packet.position : origin;
                    if (next[port]) throw std::logic_error("SXM FIFO exchange register collision");
                    next[port] = packet;
                }
            }
        }
        return output;
    }
public:
    SxmFifoTranspose() {
        std::size_t capacity = S * (sxm_fifo::exchange_stages + 1);
        for (int sl=0; sl<S; ++sl) {
            before_[sl].slots.resize(sxm_fifo::input_delay(sl));
            after_[sl].slots.resize(sxm_fifo::output_delay(sl));
            capacity += before_[sl].slots.size() + after_[sl].slots.size();
        }
        packets_.resize(capacity);
        free_.reserve(capacity);
        for (std::size_t i=capacity; i; --i) free_.push_back(i);
    }
    static bool accepts(const SxmInstruction& op) {
        if (op.opcode != SxmOpcode::FifoTranspose) return false;
        op.validate_stream_operation();
        return true;
    }
    bool idle() const { return commands_.empty(); }
    bool can_issue(const SxmInstruction& op, std::size_t t) const {
        return accepts(op) && (idle() || t >= commands_.back().start + sxm_fifo::width);
    }
    void issue(const SxmInstruction& op, std::size_t t) {
        if (!accepts(op)) throw std::invalid_argument("SXM supports only a complete FIFO transpose on two byte streams");
        if (!can_issue(op,t)) throw std::logic_error("SXM FIFO transpose input busy");
        commands_.push_back({t,StreamId::from_packed(op.src_streams[0].stream),
                               StreamId::from_packed(op.dst_streams[0].stream), next_direction_});
        next_direction_ = (next_direction_ + S) % 2;
    }
    // The local block array is shared with LocalTranspose. Every K rows
    // change shift direction, draining the previous block into the FIFOs.
    void clock(StreamRegisterFabric& fabric, const SxmStreamPortMap& ports, std::size_t t,
               std::array<SxmTransposeShiftArray, S>& arrays) {
        if (idle()) return;
        std::array<const Command*, S> fills{}, drains{};
        for (const auto& cmd : commands_) {
            for (int sl = 0; sl < S; ++sl) {
                if (t < cmd.start + sl) continue;
                const auto row = t - cmd.start - sl;
                if (row < sxm_fifo::width) {
                    fills[sl] = &cmd;
                    // Validate the entire wave before consuming any SR cells.
                    StreamInputPort port(fabric,ports.input_column(cmd.src.direction()),
                                         cmd.src.direction(),"FIFO transpose");
                    for (int p = 0; p < 2; ++p)
                        if (!port.segment_valid(sl, cmd.src.index() + p))
                            throw std::logic_error("SXM FIFO transpose scheduled input missing");
                }
                if (row >= K && row < sxm_fifo::width + K) drains[sl] = &cmd;
            }
        }
        Wave input{};
        for (int sl = 0; sl < S; ++sl) {
            const auto* fill = fills[sl];
            const auto* drain = drains[sl];
            if (!fill && !drain) continue;
            const auto* cmd = fill ? fill : drain;
            const auto group = (t - cmd->start - sl) / K;
            const auto direction = (cmd->first_direction + group) % 2
                ? Direction::Left : Direction::Up;
            Pair data{};
            if (fill) {
                StreamInputPort port(fabric, ports.input_column(fill->src.direction()),
                                     fill->src.direction(), "FIFO transpose");
                for (int p = 0; p < 2; ++p)
                    data[p] = port.consume_segment(sl, fill->src.index() + p);
            }
            auto shifted = arrays[sl].clock(direction, data);
            if (drain) {
                const int target = static_cast<int>((t - drain->start - sl - K) / K);
                input[sl] = inject(std::move(shifted), target, sl, drain->dst);
            }
        }
        for (int sl=0;sl<S;++sl) input[sl]=before_[sl].clock(std::move(input[sl]));
        auto routed=exchange(std::move(input));
        for (int sl=0;sl<S;++sl) {
            auto out=after_[sl].clock(std::move(routed[sl]));
            if (!out) continue;
            const auto& packet = packets_[out.id-1];
            StreamOutputPort port(fabric, ports.output_column(packet.dest.direction()),
                                  packet.dest.direction(), "FIFO transpose");
            for (int p=0;p<2;++p) port.write_segment(sl,packet.dest.index()+p,packet.data[p]);
            free_.push_back(out.id);
        }
        if (t + 1 == commands_.front().start + sxm_fifo::execution_cycles)
            commands_.pop_front();
    }
};
} // namespace ftlpu
