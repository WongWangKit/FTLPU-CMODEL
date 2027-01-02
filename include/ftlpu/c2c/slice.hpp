#pragma once

#include "ftlpu/c2c/instruction.hpp"
#include "ftlpu/c2c/types.hpp"
#include "ftlpu/core/stream_port.hpp"
#if FTLPU_DETAILED_DMA
#include "ftlpu/c2c/native_window.hpp"
#endif

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace ftlpu {

struct C2cStreamPortMap {
    struct InputEndpoint {
        std::size_t column{0};
        StreamDirection direction{StreamDirection::East};
    };

    struct OutputEndpoint {
        std::size_t column{0};
        StreamDirection direction{StreamDirection::West};
    };

    InputEndpoint tx_input{};
    OutputEndpoint rx_output{};

    static C2cStreamPortMap EastEdge(std::size_t column)
    {
        return C2cStreamPortMap {
            InputEndpoint {column, StreamDirection::East},
            OutputEndpoint {column, StreamDirection::West},
        };
    }

    static C2cStreamPortMap WestEdge(std::size_t column)
    {
        return C2cStreamPortMap {
            InputEndpoint {column, StreamDirection::West},
            OutputEndpoint {column, StreamDirection::East},
        };
    }
};

struct C2cReceiveNotification {
    C2cConsumer consumer{};
    std::size_t stream_index{0};
    std::uint32_t sync_tag{0};
    std::uint64_t vector_tag{0};
    C2cVector vector{};
};

struct C2cTransmitReadRequest {
    C2cConsumer consumer{};
    std::size_t stream_index{0};
    std::uint32_t sync_tag{0};
};

class C2cTxSlice {
public:
    explicit C2cTxSlice(
        C2cStreamPortMap::InputEndpoint endpoint,
        std::string name = "C2C TX",
        bool indexed_transport = false)
        : endpoint_(endpoint)
        , name_(std::move(name))
        , indexed_transport_(indexed_transport)
    {
    }

    void reset()
    {
        queue_.clear();
        pipeline_ = {};
        completed_.clear();
        for (auto& queue : stream_queues_) queue.clear();
        for (auto& pipeline : stream_pipelines_) pipeline = {};
        stream_in_flight_.fill(0);
        for (auto& completed : stream_completed_) completed.clear();
        read_requests_.clear();
        reserved_ = {};
    }

    void issue(C2cInstruction instruction)
    {
        if (instruction.opcode != C2cOpcode::Send) {
            throw std::invalid_argument("C2C TX accepts only Send instructions");
        }
#if FTLPU_DETAILED_DMA
        if (!indexed_transport_ && instruction.consumer.notify_mem)
            throw std::invalid_argument("Peer TX has no synchronized MEM read port");
#endif
        const auto vector_count = instruction.vector_count;
        instruction.vector_count = 1;
        auto& queue = indexed_transport_
            ? stream_queues_[instruction.stream_index]
            : queue_;
        for (std::size_t vector = 0; vector < vector_count; ++vector)
            queue.push_back(instruction);
    }

    bool idle() const noexcept
    {
        const bool indexed_idle = std::all_of(
            stream_queues_.begin(), stream_queues_.end(),
            [](const auto& queue) { return queue.empty(); })
            && std::all_of(stream_completed_.begin(), stream_completed_.end(),
                [](const auto& completed) { return completed.empty(); })
            && std::all_of(stream_pipelines_.begin(), stream_pipelines_.end(),
                [](const auto& pipeline) {
                    return std::none_of(
                        pipeline.begin(), pipeline.end(),
                        [](const auto& stage) { return stage.has_value(); });
                });
        return queue_.empty() && completed_.empty() && read_requests_.empty()
            && indexed_idle
            && std::none_of(
                pipeline_.begin(), pipeline_.end(),
                [](const auto& stage) { return stage.has_value(); });
    }
    std::size_t queued_instruction_count() const noexcept { return queue_.size(); }
    std::size_t gathered_tile_count() const noexcept
    {
        return static_cast<std::size_t>(std::count_if(
            pipeline_.begin(), pipeline_.end(),
            [](const auto& stage) { return stage.has_value(); }));
    }

    std::optional<C2cTransmitReadRequest> take_mem_read_request()
    {
        if (read_requests_.empty()) return std::nullopt;
        auto request = std::move(read_requests_.front());
        read_requests_.pop_front();
        return request;
    }

    template <typename Transport>
    void evaluate(
        StreamRegisterFabric& fabric,
        Transport& external)
    {
        if (indexed_transport_) {
            evaluate_indexed(fabric, external);
            return;
        }
        if (!completed_.empty() && external.can_send()) {
            external.send(std::move(completed_.front()));
            completed_.pop_front();
        }

        if (!queue_.empty() && !pipeline_[0].has_value()) {
            pipeline_[0] = ActiveSend {std::move(queue_.front()), {}};
            queue_.pop_front();
            publish_mem_read_request(pipeline_[0]->instruction);
        }

        auto input = StreamInputPort(
            fabric, endpoint_.column, endpoint_.direction, name_);
        auto advance = std::array<bool, hw::kTileRows> {};
        for (std::size_t tile = hw::kTileRows; tile-- > 0;) {
            auto& stage = pipeline_[tile];
            if (!stage.has_value()) {
                continue;
            }
            const auto downstream_ready = tile + 1 == hw::kTileRows
                ? completed_.empty()
                : !pipeline_[tile + 1].has_value()
                    || advance[tile + 1];
            advance[tile] = downstream_ready
                && input.segment_valid(
                    tile, stage->instruction.fabric_stream_index);
        }

        auto next_pipeline =
            std::array<std::optional<ActiveSend>, hw::kTileRows> {};
        for (std::size_t tile = 0; tile < hw::kTileRows; ++tile) {
            auto& stage = pipeline_[tile];
            if (!stage.has_value()) {
                continue;
            }
            if (!advance[tile]) {
                next_pipeline[tile] = std::move(stage);
                continue;
            }
            const auto segment = input.consume_segment(
                tile, stage->instruction.fabric_stream_index);
            if (tile == 0) {
                stage->vector.vector_tag = segment.front().vector_tag;
            }
            for (std::size_t lane = 0; lane < hw::kLanesPerTile; ++lane) {
                stage->vector.payload[tile][lane] = segment[lane].data;
            }
            if (tile + 1 == hw::kTileRows) {
                completed_.push_back(std::move(stage->vector));
            } else {
                next_pipeline[tile + 1] = std::move(stage);
            }
        }
        pipeline_ = std::move(next_pipeline);

        if (!completed_.empty() && external.can_send()) {
            external.send(std::move(completed_.front()));
            completed_.pop_front();
        }
    }

private:
    struct ActiveSend {
        C2cInstruction instruction{};
        C2cVector vector{};
    };

    template <typename Transport>
    void evaluate_indexed(
        StreamRegisterFabric& fabric,
        Transport& external)
    {
        auto input = StreamInputPort(
            fabric, endpoint_.column, endpoint_.direction, name_);
        for (std::size_t stream = 0;
             stream < hw::kC2cStreamsPerDirection; ++stream) {
            auto& completed = stream_completed_[stream];
            if (!completed.empty()
                && transport_can_send(external, stream)) {
                transport_send(
                    external, std::move(completed.front()), stream);
                completed.pop_front();
            }

            auto& queue = stream_queues_[stream];
            auto& pipeline = stream_pipelines_[stream];
            auto& in_flight = stream_in_flight_[stream];
            if (!in_flight && queue.empty() && completed.empty()) continue;
            // MEM_READ_SYNC: reserve TX space before asking for a read. Waiting
            // for tile 0 to arrive before launching the next request would
            // serialize a whole round trip per vector. Keep Bank changes fenced
            // until every previous return has been sampled, independently of B.
            auto& reserved = reserved_[stream];
            if constexpr (requires { external.tx_free(stream); }) {
                if (reserved < queue.size() && queue[reserved].consumer.notify_mem) {
                    const auto& op = queue[reserved];
                    const auto& bank = op.consumer;
                    auto same = [&](const C2cInstruction& other) {
                        return other.consumer.notify_mem &&
                               other.consumer.hemisphere == bank.hemisphere &&
                               other.consumer.mem_slice == bank.mem_slice &&
                               other.consumer.mem_bank == bank.mem_bank &&
                               other.sync_tag == op.sync_tag;
                    };
                    auto used = reserved + completed.size();
                    bool compatible = !reserved || same(queue.front());
                    for (const auto& stage : pipeline) if (stage) {
                        ++used;
                        compatible &= same(stage->instruction);
                    }
                    if (compatible && used < external.tx_free(stream)) {
                        publish_mem_read_request(op);
                        ++reserved;
                    }
                }
            }
            const bool promote = !queue.empty() && !pipeline[0] &&
                (reserved || !queue.front().consumer.notify_mem ||
                 !requires { external.tx_free(stream); });
            if (promote) {
                pipeline[0] = ActiveSend {std::move(queue.front()), {}};
                queue.pop_front();
                ++in_flight;
                if (reserved) --reserved;
                else publish_mem_read_request(pipeline[0]->instruction);
            }

            auto advance = std::array<bool, hw::kTileRows> {};
            for (std::size_t tile = hw::kTileRows; tile-- > 0;) {
                auto& stage = pipeline[tile];
                if (!stage.has_value()) continue;
                const bool downstream_ready = tile + 1 == hw::kTileRows
                    ? completed.empty()
                    : !pipeline[tile + 1].has_value()
                        || advance[tile + 1];
                advance[tile] = downstream_ready
                    && input.segment_valid(
                        tile, stage->instruction.fabric_stream_index);
            }

            // Resolve all backpressure against the pre-edge stages, then
            // sample the SR in the original order. Only the ready suffixes
            // move, so retiring high tiles first cannot overwrite a source.
            for (std::size_t tile = 0; tile < hw::kTileRows; ++tile) {
                if (!advance[tile]) continue;
                auto& stage = *pipeline[tile];
                const auto segment = input.consume_segment(
                    tile, stage.instruction.fabric_stream_index);
                if (tile == 0) stage.vector.vector_tag = segment.front().vector_tag;
                for (std::size_t lane = 0; lane < hw::kLanesPerTile; ++lane)
                    stage.vector.payload[tile][lane] = segment[lane].data;
            }
            for (std::size_t tile = hw::kTileRows; tile-- > 0;) {
                if (!advance[tile]) continue;
                if (tile + 1 == hw::kTileRows) {
                    completed.push_back(std::move(pipeline[tile]->vector));
                    --in_flight;
                } else {
                    pipeline[tile + 1] = std::move(pipeline[tile]);
                }
                pipeline[tile].reset();
            }

            if (!completed.empty()
                && transport_can_send(external, stream)) {
                transport_send(
                    external, std::move(completed.front()), stream);
                completed.pop_front();
            }
        }
    }

    template <typename Transport>
    static bool transport_can_send(
        const Transport& external, std::size_t stream)
    {
        if constexpr (requires { external.can_send(stream); })
            return external.can_send(stream);
        else
            return stream == 0 && external.can_send();
    }

    template <typename Transport>
    static void transport_send(
        Transport& external, C2cVector vector, std::size_t stream)
    {
        if constexpr (requires {
                          external.send(std::move(vector), stream);
                      })
            external.send(std::move(vector), stream);
        else
            external.send(std::move(vector));
    }

    void publish_mem_read_request(const C2cInstruction& instruction)
    {
        if (!instruction.consumer.notify_mem) return;
        read_requests_.push_back(C2cTransmitReadRequest {
            instruction.consumer, instruction.stream_index,
            instruction.sync_tag});
    }

    C2cStreamPortMap::InputEndpoint endpoint_{};
    std::string name_{};
    bool indexed_transport_{false};
    std::deque<C2cInstruction> queue_{};
    std::array<std::optional<ActiveSend>, hw::kTileRows> pipeline_{};
    std::deque<C2cVector> completed_{};
    std::array<std::deque<C2cInstruction>, hw::kC2cStreamsPerDirection>
        stream_queues_{};
    std::array<std::size_t, hw::kC2cStreamsPerDirection> stream_in_flight_{};
    std::array<std::array<std::optional<ActiveSend>, hw::kTileRows>,
        hw::kC2cStreamsPerDirection> stream_pipelines_{};
    std::array<std::deque<C2cVector>, hw::kC2cStreamsPerDirection>
        stream_completed_{};
    std::array<std::size_t, hw::kC2cStreamsPerDirection> reserved_{};
    std::deque<C2cTransmitReadRequest> read_requests_{};
};

class C2cRxSlice {
public:
    explicit C2cRxSlice(
        C2cStreamPortMap::OutputEndpoint endpoint,
        std::string name = "C2C RX",
        bool indexed_transport = false)
        : endpoint_(endpoint)
        , name_(std::move(name))
        , indexed_transport_(indexed_transport)
    {
    }

    void reset()
    {
        queue_.clear();
        pipeline_ = {};
        for (auto& queue : stream_queues_) queue.clear();
        for (auto& active : stream_active_) active.reset();
        for (auto& ingress : shared_ingress_) ingress.reset();
        for (auto& pipeline : shared_pipelines_) pipeline = {};
        pending_ = {};
        shared_head_.fill(0);
        shared_in_flight_.fill(0);
        completed_instructions_ = {};
    }

    void issue(C2cInstruction instruction)
    {
#if FTLPU_DETAILED_DMA
        if (windows_ && windows_->owns_port(instruction.stream_index))
            throw std::logic_error("direct RX conflicts with a pending native window");
#endif
        issue_from_icu(std::move(instruction));
    }

private:
    friend class InstructionControlUnit;
    friend class C2cDmaSystem;
#if FTLPU_DETAILED_DMA
    const NativeLoads* windows_{};
    bool pending_on_port(std::size_t port) const {
        return !stream_queues_.at(port).empty() || stream_active_.at(port).has_value();
    }
#endif
    void issue_from_icu(C2cInstruction instruction)
    {
        if (instruction.opcode != C2cOpcode::Receive) {
            throw std::invalid_argument("C2C RX accepts only Receive instructions");
        }
        if (indexed_transport_) {
            pending_.at(instruction.stream_index) = true;
            stream_queues_[instruction.stream_index].push_back(
                std::move(instruction));
        } else {
            queue_.push_back(std::move(instruction));
        }
    }

public:
    bool idle() const noexcept
    {
        if (indexed_transport_)
            return std::none_of(pending_.begin(), pending_.end(), [](bool b) { return b; });
        const auto stream_queues_idle = std::all_of(
            stream_queues_.begin(), stream_queues_.end(),
            [](const auto& queue) { return queue.empty(); })
            && std::none_of(
                stream_active_.begin(), stream_active_.end(),
                [](const auto& active) { return active.has_value(); });
        const auto shared_pipeline_idle = std::none_of(
            shared_ingress_.begin(), shared_ingress_.end(),
            [](const auto& ingress) { return ingress.has_value(); })
            && std::all_of(shared_pipelines_.begin(),
                shared_pipelines_.end(), [](const auto& pipeline) {
                    return std::none_of(pipeline.begin(), pipeline.end(),
                        [](const auto& stage) { return stage.has_value(); });
                });
        return queue_.empty() && stream_queues_idle && shared_pipeline_idle
            && std::none_of(
                pipeline_.begin(), pipeline_.end(),
                [](const auto& stage) { return stage.has_value(); });
    }

    template <typename Transport, typename Ready, typename Consumer>
    void evaluate_shared(
        StreamRegisterFabric& fabric,
        Transport& external,
        std::size_t stream_count,
        Ready&& ready,
        Consumer&& notify)
    {
        if (!indexed_transport_)
            throw std::logic_error(
                "C2C RX is not configured for the shared SR fabric");
        if (stream_count == 0
            || stream_count > hw::kC2cStreamsPerDirection)
            throw std::out_of_range("invalid shared C2C stream count");

        auto output = StreamOutputPort(
            fabric, endpoint_.column, endpoint_.direction, name_, true);
        for (std::size_t stream = 0; stream < stream_count; ++stream) {
            if (!pending_[stream]) continue;
            auto& active = stream_active_[stream];
            auto& in_flight = shared_in_flight_[stream];
            auto& ingress = shared_ingress_[stream];
            // The ingress is a separate register. It enters tile zero on
            // the following edge. A vector stays live through its final
            // tile, including the observation of idle() between two ticks.
            auto& pipeline = shared_pipelines_[stream];
            auto& head = shared_head_[stream];
            head = head ? head - 1 : hw::kTileRows - 1;
            if (pipeline[head]) --in_flight;
            if (ingress) ++in_flight;
            pipeline[head] = std::move(ingress);
            ingress.reset();

            if (!active.has_value() && !stream_queues_[stream].empty()) {
                active = ActiveIndexedReceive {
                    std::move(stream_queues_[stream].front()), 0};
                stream_queues_[stream].pop_front();
            }
            if (active.has_value() && external.receive_ready(stream)
                && ready(active->instruction)) {
                auto vector = [&] {
                    if constexpr (requires { external.pop_received_from_rx(stream); })
                        return external.pop_received_from_rx(stream);
                    else
                        return external.pop_received(stream);
                }();
                auto consumer = active->instruction.consumer;
                consumer.base_row +=
                    active->vector_index * consumer.row_stride;
                consumer.vector_count = 1;
                notify(C2cReceiveNotification {
                    consumer,
                    active->instruction.fabric_stream_index,
                    active->instruction.sync_tag,
                    vector.vector_tag,
                    {}});
                shared_ingress_[stream] = ActiveReceive {
                    active->instruction, std::move(vector)};
                ++active->vector_index;
                if (active->vector_index
                    == active->instruction.consumer.vector_count) {
                    ++completed_instructions_[stream];
                    active.reset();
                }
            }

            bool live = active || shared_ingress_[stream] || !stream_queues_[stream].empty();
            auto index = head;
            for (std::size_t tile = 0; tile < hw::kTileRows; ++tile) {
                const auto& stage = pipeline[index];
                if (++index == hw::kTileRows) index = 0;
                if (!stage.has_value()) continue;
                live = true;
                output.write_payload_segment(tile,
                    stage->instruction.fabric_stream_index,
                    stage->vector.payload[tile],
                    stage->vector.vector_tag);
            }
            pending_[stream] = live;
        }
    }

    std::size_t queued_instruction_count() const noexcept
    {
        std::size_t count = queue_.size();
        for (const auto& queue : stream_queues_) count += queue.size();
        return count;
    }
    std::size_t completed_instruction_count(
        std::size_t stream) const
    {
        if (stream >= completed_instructions_.size())
            throw std::out_of_range("C2C RX completion stream is invalid");
        return completed_instructions_[stream];
    }
    std::size_t replayed_tile_count() const noexcept
    {
        return static_cast<std::size_t>(std::count_if(
            pipeline_.begin(), pipeline_.end(),
            [](const auto& stage) { return stage.has_value(); }))
            + static_cast<std::size_t>(std::count_if(
                shared_ingress_.begin(), shared_ingress_.end(),
                [](const auto& stage) { return stage.has_value(); }));
    }

    template <typename Transport>
    std::optional<C2cReceiveNotification> evaluate(
        StreamRegisterFabric& fabric,
        Transport& external)
    {
        for (std::size_t tile = hw::kTileRows - 1; tile > 0; --tile) {
            pipeline_[tile] = std::move(pipeline_[tile - 1]);
        }
        pipeline_[0].reset();

        std::optional<C2cReceiveNotification> notification;
        if (!queue_.empty() && external.receive_ready()) {
            auto vector = external.pop_received();
            notification = C2cReceiveNotification {
                queue_.front().consumer,
                queue_.front().fabric_stream_index,
                queue_.front().sync_tag,
                vector.vector_tag,
            };
            pipeline_[0] = ActiveReceive {queue_.front(), std::move(vector)};
            if(!--queue_.front().consumer.vector_count) queue_.pop_front();
        }

        auto output = StreamOutputPort(
            fabric, endpoint_.column, endpoint_.direction, name_, true);
        for (std::size_t tile = 0; tile < hw::kTileRows; ++tile) {
            const auto& stage = pipeline_[tile];
            if (!stage.has_value()) {
                continue;
            }
            output.write_payload_segment(
                tile,
                stage->instruction.fabric_stream_index,
                stage->vector.payload[tile],
                stage->vector.vector_tag);
        }
        pipeline_.back().reset();
        return notification;
    }

private:
    struct ActiveReceive {
        C2cInstruction instruction{};
        C2cVector vector{};
    };

    struct ActiveIndexedReceive {
        C2cInstruction instruction{};
        std::size_t vector_index{0};
    };

    C2cStreamPortMap::OutputEndpoint endpoint_{};
    std::string name_{};
    std::deque<C2cInstruction> queue_{};
    std::array<std::optional<ActiveReceive>, hw::kTileRows> pipeline_{};
    bool indexed_transport_{false};
    std::array<std::deque<C2cInstruction>, hw::kC2cStreamsPerDirection>
        stream_queues_{};
    std::array<std::optional<ActiveIndexedReceive>,
        hw::kC2cStreamsPerDirection> stream_active_{};
    std::array<std::optional<ActiveReceive>, hw::kC2cStreamsPerDirection>
        shared_ingress_{};
    std::array<std::size_t, hw::kC2cStreamsPerDirection> shared_head_{};
    std::array<std::size_t, hw::kC2cStreamsPerDirection> shared_in_flight_{};
    std::array<std::array<std::optional<ActiveReceive>, hw::kTileRows>,
        hw::kC2cStreamsPerDirection> shared_pipelines_{};
    std::array<bool, hw::kC2cStreamsPerDirection> pending_{};
    std::array<std::size_t, hw::kC2cStreamsPerDirection>
        completed_instructions_{};
};

class C2cEndpoint {
public:
    explicit C2cEndpoint(
        C2cStreamPortMap ports,
        std::string name = "C2C",
        bool indexed_rx = false)
        : tx_(ports.tx_input, name + " TX", indexed_rx)
        , rx_(ports.rx_output, name + " RX", indexed_rx)
    {
    }

    void reset()
    {
        tx_.reset();
        rx_.reset();
    }

    void issue(C2cInstruction instruction)
    {
        if (instruction.opcode == C2cOpcode::Send) {
            tx_.issue(std::move(instruction));
        } else {
            rx_.issue(std::move(instruction));
        }
    }

    C2cTxSlice& tx() noexcept { return tx_; }
    const C2cTxSlice& tx() const noexcept { return tx_; }
    C2cRxSlice& rx() noexcept { return rx_; }
    const C2cRxSlice& rx() const noexcept { return rx_; }

    template <typename TxTransport, typename RxTransport>
    std::optional<C2cReceiveNotification> evaluate(
        StreamRegisterFabric& fabric,
        TxTransport& tx_external,
        RxTransport& rx_external)
    {
        tx_.evaluate(fabric, tx_external);
        return rx_.evaluate(fabric, rx_external);
    }

private:
    C2cTxSlice tx_;
    C2cRxSlice rx_;
};

} // namespace ftlpu
