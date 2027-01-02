#pragma once
#include "ftlpu/routing/control_unit.hpp"
#include "ftlpu/routing/expert_task_controller.hpp"
#include "ftlpu/routing/expert_weight_loader.hpp"
#include "ftlpu/routing/expert_macro_executor.hpp"
#include "ftlpu/routing/combine_controller.hpp"

#include "ftlpu/c2c/dma.hpp"
#include "ftlpu/c2c/native_window.hpp"
#include "ftlpu/c2c/link.hpp"
#include "ftlpu/c2c/slice.hpp"
#include "ftlpu/core/hardware_params.hpp"
#include "ftlpu/core/hemisphere.hpp"
#include "ftlpu/core/stream_port.hpp"
#include "ftlpu/mem/mem_array.hpp"
#include "ftlpu/mxm/mxm.hpp"
#include "ftlpu/system/mxm_dispatch.hpp"
#include "ftlpu/sxm/slice.hpp"
#include "ftlpu/system/hardware_configuration.hpp"
#include "ftlpu/system/icu.hpp"
#include "ftlpu/system/stream_topology_builder.hpp"
#include "ftlpu/system/unit_activity.hpp"
#include "ftlpu/vxm/slice.hpp"
#include <algorithm>

#include <array>
#include <chrono>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <optional>
#include <ostream>
#include <stdexcept>
#include <streambuf>
#include <string>
#include <vector>

namespace ftlpu {

class TspSliceSystem {
public:
    static constexpr std::size_t kMxmCountPerHemisphere =
        hw::kMxmsPerHemisphere;
    static constexpr std::size_t kMxmCount = hw::kMxmCount;

    struct LogSinks {
        std::ostream* icu{nullptr};
        std::ostream* mem{nullptr};
        std::ostream* mxm{nullptr};
        std::ostream* vxm{nullptr};
        std::ostream* system{nullptr};
        std::optional<std::size_t> mem_log_tile{};
        std::optional<std::size_t> mxm_log_tile{};
        std::optional<std::size_t> vxm_log_tile{};
        std::ostream* sxm{nullptr};
        // Preserve the per-cycle MEM pipeline/transfer records without
        // requiring the verbose human-readable MEM log stream.
        bool capture_mem_trace{false};
    };

    // Only the fixed, compiled wiring is shared. Route selections belong to
    // the individual chip. A slot is checked out by move (never by alias).
    using Fabrics = std::array<StreamRegisterFabric, hw::kHemispheres>;
    class StreamWorkspace {
        friend class TspSliceSystem;
        std::optional<Fabrics> slots_[2];
        std::size_t hits_[2]{};
    public:
        std::size_t hits(bool fast) const noexcept { return hits_[fast]; }
    };

    explicit TspSliceSystem(SystemHardwareConfiguration hardware = {},
                            bool fast = false, StreamWorkspace* workspace = nullptr)
        : hardware_configuration_(hardware)
        , stream_layout_(configured_layout())
        , active_stream_routes_ {
            stream_layout_.topology.default_route_selection(),
            stream_layout_.topology.default_route_selection(),
        }
        , mems_ {
            MemArrayModel(stream_layout_.mem_ports),
            MemArrayModel(stream_layout_.mem_ports),
        }
        , streams_(acquire_fabrics(fast, workspace))
        , sxms_ {
            SxmSlice(stream_layout_.sxm_ports, SystemHardwareConfiguration::sxm_transpose_architecture),
            SxmSlice(stream_layout_.sxm_ports, SystemHardwareConfiguration::sxm_transpose_architecture),
        }
    {
        if (stream_layout_.vxm_input.column != stream_layout_.vxm_output.column)
            throw std::invalid_argument("quantizer requires one shared VXM boundary SR column");
        if (stream_layout_.fabric_names.size() != hw::kHemispheres) {
            throw std::invalid_argument(
                "stream layout fabric count does not match the CModel");
        }
        for (std::size_t index = 0; index < hw::kHemispheres; ++index) {
            if (stream_layout_.fabric_names[index]
                != hemisphere_name(static_cast<Hemisphere>(index))) {
                throw std::invalid_argument(
                    "stream layout fabric order does not match Hemisphere");
            }
        }
        for (const auto& transfer : stream_layout_.system_transfers) {
            if (transfer.latency_cycles != 1) {
                throw std::invalid_argument(
                    "TspSliceSystem supports one-cycle system stream transfers only");
            }
        }
        configure_hardware(hardware_configuration_);
        if (fast) enable_fast_timing();
    }

    // The caller must discard this chip immediately after return. No loader,
    // memory contents, queue, callback or activity record survives the call.
    void recycle_streams(StreamWorkspace& workspace) && {
        require_phase(CyclePhase::Idle, "recycling stream storage");
        for (auto& fabric : streams_) fabric.reset();
        workspace.slots_[fast_].emplace(std::move(streams_));
    }

    void configure_hardware(SystemHardwareConfiguration hardware)
    {
        require_phase(CyclePhase::Idle, "configuring hardware");
        hardware.validate();
        routing_.configure(hardware.routing);
        hardware_configuration_ = hardware;
        for (auto& mem : mems_)
            mem.set_sram_depth_rows(hardware.sram_depth_rows);
    }

    const SystemHardwareConfiguration& hardware_configuration() const noexcept
    {
        return hardware_configuration_;
    }

    const StreamLayout& stream_layout() const noexcept
    {
        return stream_layout_;
    }

    StreamTopology::RouteSelection& stream_route_selection(
        Hemisphere hemisphere) noexcept
    {
        return active_stream_routes_[hemisphere_index(hemisphere)];
    }

    const StreamTopology::RouteSelection& stream_route_selection(
        Hemisphere hemisphere) const noexcept
    {
        return active_stream_routes_[hemisphere_index(hemisphere)];
    }

    NativeLoads& loads(Hemisphere h) {return loads_.at(hemisphere_index(h));}
    const NativeLoads& loads(Hemisphere h) const {return loads_.at(hemisphere_index(h));}

    void attach_c2c(
        Hemisphere hemisphere,
        C2cLink& outbound_link,
        C2cLink& inbound_link,std::size_t port=0)
    {
        require_phase(CyclePhase::Idle, "attaching C2C");
        auto& p=peers_.at(hemisphere_index(hemisphere)).at(port);
        if(p.endpoint) throw std::logic_error("Peer already attached");
        p.endpoint.emplace(stream_layout_.c2c_ports,"Peer");
        p.tx=&outbound_link; p.rx=&inbound_link;
    }
    C2cEndpoint& peer_endpoint(Hemisphere h,std::size_t port) {
        return peers_.at(hemisphere_index(h)).at(port).endpoint.value();
    }

    void attach_c2c_dma(
        Hemisphere hemisphere,
        C2cDmaEngine& dma)
    {
        require_phase(CyclePhase::Idle, "attaching C2C DMA");
        const auto index = hemisphere_index(hemisphere);
        c2cs_[index].emplace(stream_layout_.c2c_ports, "C2C DMA",
            true);
        c2c_dmas_[index] = &dma;
    }

    C2cDmaEngine& c2c_dma(Hemisphere hemisphere)
    {
        auto* dma = c2c_dmas_[hemisphere_index(hemisphere)];
        if (dma == nullptr) {
            throw std::logic_error("TSP hemisphere has no C2C DMA");
        }
        return *dma;
    }

    const C2cDmaEngine& c2c_dma(Hemisphere hemisphere) const
    {
        return const_cast<TspSliceSystem*>(this)->c2c_dma(hemisphere);
    }

    bool has_c2c(Hemisphere hemisphere) const noexcept
    {
        const auto i=hemisphere_index(hemisphere);
        return c2cs_[i] || peers_[i][0].endpoint || peers_[i][1].endpoint;
    }

    bool has_c2c() const noexcept
    {
        return has_c2c(Hemisphere::East) || has_c2c(Hemisphere::West);
    }

    void detach_c2c(Hemisphere hemisphere)
    {
        require_phase(CyclePhase::Idle, "detaching C2C");
        const auto index = hemisphere_index(hemisphere);
        c2cs_[index].reset();
        peers_[index]={};
        c2c_dmas_[index] = nullptr;
    }

    void detach_c2c()
    {
        require_phase(CyclePhase::Idle, "detaching all C2C endpoints");
        for (std::size_t index = 0; index < hw::kHemispheres; ++index) {
            c2cs_[index].reset();
            peers_[index]={};
            c2c_dmas_[index] = nullptr;
        }
    }

    C2cEndpoint& c2c_endpoint(Hemisphere hemisphere)
    {
        return const_cast<C2cEndpoint&>(std::as_const(*this).c2c_endpoint(hemisphere));
    }

    const C2cEndpoint& c2c_endpoint(Hemisphere hemisphere) const
    {
        const auto& endpoint = c2cs_[hemisphere_index(hemisphere)];
        const auto& link = peers_[hemisphere_index(hemisphere)][0].endpoint;
        if (link && (!endpoint || !AxiProfile::distributed)) return *link;
        if (!endpoint.has_value()) {
            throw std::logic_error(
                "TSP hemisphere has no attached C2C endpoint");
        }
        return *endpoint;
    }

    void initialize_mem_sram_lane_byte(
        std::size_t column,
        std::size_t tile,
        std::size_t row,
        std::size_t lane,
        std::uint8_t value)
    {
        initialize_mem_sram_lane_byte(Hemisphere::East, column, tile, row, lane, value);
    }

    void initialize_mem_sram_lane_byte(
        Hemisphere hemisphere,
        std::size_t column,
        std::size_t tile,
        std::size_t row,
        std::size_t lane,
        std::uint8_t value)
    {
        mems_[hemisphere_index(hemisphere)].set_sram_lane_byte(column, tile, row, lane, value);
    }

    void initialize_mem_sram_lane_byte(
        Hemisphere hemisphere,
        std::size_t column,
        std::size_t bank,
        std::size_t tile,
        std::size_t row,
        std::size_t lane,
        std::uint8_t value)
    {
        mems_[hemisphere_index(hemisphere)].set_sram_lane_byte(
            column, bank, tile, row, lane, value);
    }

    std::uint8_t read_mem_sram_lane_byte(
        std::size_t column,
        std::size_t tile,
        std::size_t row,
        std::size_t lane) const
    {
        return read_mem_sram_lane_byte(Hemisphere::East, column, tile, row, lane);
    }

    std::uint8_t read_mem_sram_lane_byte(
        Hemisphere hemisphere,
        std::size_t column,
        std::size_t tile,
        std::size_t row,
        std::size_t lane) const
    {
        return mems_[hemisphere_index(hemisphere)].sram_lane_byte(column, tile, row, lane);
    }

    std::uint8_t read_mem_sram_lane_byte(
        Hemisphere hemisphere,
        std::size_t column,
        std::size_t bank,
        std::size_t tile,
        std::size_t row,
        std::size_t lane) const
    {
        return mems_[hemisphere_index(hemisphere)].sram_lane_byte(
            column, bank, tile, row, lane);
    }

    InstructionControlUnit& icu()
    {
        return icu_;
    }

    const InstructionControlUnit& icu() const
    {
        return icu_;
    }

    const VxmSlice& vxm_unit() const noexcept
    {
        return vxm_;
    }

    const SxmSlice& sxm_unit(Hemisphere hemisphere) const noexcept
    {
        return sxms_[hemisphere_index(hemisphere)];
    }

    VxmSlice& vxm_unit() noexcept
    {
        return vxm_;
    }

    void initialize_native_vxm_lut(unsigned bank, unsigned row, std::uint64_t word,
                                   std::uint16_t minimum=0, std::uint16_t width=0x3c00)
    {
        vxm_.configure_native_lut(bank,row,word,minimum,width);
    }

    void configure_vxm_input_group_source(
        std::size_t group, Hemisphere source)
    {
        if (group >= hw::kStreamsPerDirection / 2)
            throw std::out_of_range("VXM input group is outside 0..15");
        vxm_.configure_input_group_source(group, source);
    }

    void configure_vxm_output_block_destination(
        std::size_t block, Hemisphere destination)
    {
        if (block >= hw::kVxmAluCount / 2)
            throw std::out_of_range(
                "VXM output block exceeds the configured physical block count");
        vxm_.configure_output_block_destination(block, destination);
    }

    const StreamRegisterFabric& stream_fabric(
        Hemisphere hemisphere) const noexcept
    {
        return streams_[hemisphere_index(hemisphere)];
    }

    StreamRegisterFabric& stream_fabric(
        Hemisphere hemisphere) noexcept
    {
        return streams_[hemisphere_index(hemisphere)];
    }

    const MemArrayModel& mem_array(Hemisphere hemisphere) const noexcept
    {
        return mems_[hemisphere_index(hemisphere)];
    }

    MemArrayModel& mem_array(Hemisphere hemisphere) noexcept
    {
        return mems_[hemisphere_index(hemisphere)];
    }

    Mxm& mxm_unit(std::size_t mxm)
    {
        require_active_mxm(mxm);
        return mxms_.at(mxm);
    }

    const Mxm& mxm_unit(std::size_t mxm) const
    {
        require_active_mxm(mxm);
        return mxms_.at(mxm);
    }

    void tick(std::ostream& os)
    {
        LogSinks sinks {&os, &os, &os, &os, &os};
        tick(sinks);
    }

    // Select once on a fresh device: Fast storage contains timing tokens
    // and must never become the input to a numerical invocation.
    void enable_fast_timing() {
        if (cycle_ || fast_) throw std::logic_error("Fast requires a fresh chip");
        for (auto& mxm : mxms_) mxm.enable_timing();
        icu_.enable_event_dispatch();
        for (auto& mem : mems_) mem.enable_bank_events();
        for (auto& fabric : streams_) fabric.enable_segment_events();
        fast_ = true;
    }
    bool fast_timing() const noexcept { return fast_; }
    void start_unit_activity() {
        activity_ = {};
        ready_activity_ = {};
        collecting_activity_ = true;
    }
    void mark_output_ready() {
        if (collecting_activity_) ready_activity_ = activity_;
    }
    const UnitActivity& ready_activity() const noexcept { return ready_activity_; }

    // Host-side attribution only. Never consulted for scheduling or readiness.
    struct HostProfile {
        using Clock = std::chrono::steady_clock;
        bool enabled{};
        std::uint64_t ticks{}, dispatch_ns{}, routing_ns{}, mxm_ns{}, vxm_ns{},
            commit_ns{}, loader_ns{}, ddr_ns{}, mxm_idle_entry_ns{}, vxm_idle_entry_ns{},
            mxm_idle_entries{}, vxm_idle_entries{};
        // Subintervals of commit_ns, summed across both hemispheres.
        std::uint64_t mem_ns{}, sxm_ns{}, c2c_ns{}, routes_ns{}, fabric_ns{}, end_ns{};

        static std::uint64_t lap(Clock::time_point& start) {
            const auto now = Clock::now();
            const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(now - start);
            start = now;
            return elapsed.count();
        }
    };

    void enable_host_profile(bool enabled = true) { host_profile_ = HostProfile{enabled}; }
    const HostProfile& host_profile() const noexcept { return host_profile_; }

    void tick(LogSinks sinks)
    {
        auto& p = host_profile_;
        HostProfile::Clock::time_point mark{};
        if (p.enabled) {
            ++p.ticks;
            mark = HostProfile::Clock::now();
        }
        begin_cycle_phase(sinks);
        dispatch_phase(sinks);
        if (collecting_activity_) observe_busy();
        if (p.enabled) p.dispatch_ns += HostProfile::lap(mark);
        if (compute_frozen_) {
            // Leave command inputs, MAC/ACC, LUT pipelines, column delays
            // and all tile-local clocks at precisely the edge before C.
            for (auto& fabric : streams_) fabric.hold_compute_cells();
            phase_ = CyclePhase::VxmEvaluated;
        } else {
            if (!fast_ || !icu_.routing_iq().done() || !icu_.routing_descriptors().empty())
                routing_phase(sinks.icu);
            bool mxmIdle = false, vxmIdle = false;
            if (p.enabled) {
                p.routing_ns += HostProfile::lap(mark);
                // An idle pipeline can accept new work on this edge. These
                // buckets are not a bound on safely skippable cycles.
                mxmIdle = std::all_of(mxms_.begin(), mxms_.end(),
                    [](const auto& unit) { return unit.idle(); });
                vxmIdle = vxm_.idle();
                mark = HostProfile::Clock::now();
            }
            mxm_phase(sinks);
            if (p.enabled) {
                const auto ns = HostProfile::lap(mark);
                p.mxm_ns += ns;
                if (mxmIdle) { ++p.mxm_idle_entries; p.mxm_idle_entry_ns += ns; }
            }
            vxm_phase(sinks);
            if (p.enabled) {
                const auto ns = HostProfile::lap(mark);
                p.vxm_ns += ns;
                if (vxmIdle) { ++p.vxm_idle_entries; p.vxm_idle_entry_ns += ns; }
            }
        }
        if (collecting_activity_) {
            if (!compute_frozen_) {
                for (std::size_t i=0; i<mxms_.size(); ++i) {
                    const auto& compute = mxms_[i].core().output().compute;
                    activity_.observe(activity_.compute[i], !compute.empty() && bool(compute.front()));
                }
                for (auto bits = vxm_.sfu_stages(0); bits; bits &= bits - 1)
                    activity_.observe(activity_.sfu[std::countr_zero(bits)], true);
                const auto stages = vxm_.arithmetic_stages(0);
                for (auto bits = stages; bits; bits &= bits - 1) {
                    const auto stage = static_cast<std::size_t>(std::countr_zero(bits));
                    if (stage < activity_.arithmetic.size()) activity_.observe(activity_.arithmetic[stage], true);
                }
            }
            ++activity_.ticks;
        }
        mem_sxm_commit_phase(sinks);
        const auto endStart = p.enabled ? HostProfile::Clock::now() : HostProfile::Clock::time_point{};
        end_cycle_phase();
        if (p.enabled) {
            p.commit_ns += HostProfile::lap(mark);
            p.end_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(mark - endStart).count();
        }
    }

    // Per-program opt-in. The runtime selects the mixed native ABI. As with
    // compute_enabled(), compute_frozen() describes the last dispatch edge.
    void set_compute_hold_enabled(bool enabled)
    {
        require_phase(CyclePhase::Idle, "selecting common-barrier clock domains");
        if (compute_frozen_ && enabled != compute_hold_enabled_)
            throw StaticScheduleError("cannot change compute HOLD policy while frozen");
        compute_hold_enabled_ = enabled;
    }

    bool compute_frozen() const noexcept { return compute_frozen_; }


    std::size_t cycle() const
    {
        return cycle_;
    }

    // The runtime may query this after the last visible MEM commit before
    // notifying an event. Transport must leave shared issue/SR resources.
    bool common_barrier_resources_drained() const noexcept
    {
        if (!vxm_.idle()) return false;
        for (const auto& mxm : mxms_) if (!mxm.idle()) return false;
        for (std::size_t h = 0; h < hw::kHemispheres; ++h)
            if (!mems_[h].idle() || !sxms_[h].idle() || !quantizers_[h].idle() || !streams_[h].empty()) return false;
        return true;
    }

    bool program_resources_drained() const noexcept {
        if(!routing_.idle() || routing_.plan_in_use() || !expert_tasks_.idle() || !expert_weights_.idle() || !expert_macros_.idle() || !routing_combine_.idle() || routing_pending_)return false;
        if (!common_barrier_resources_drained()) return false;
        for (std::size_t h=0;h<hw::kHemispheres;++h) {
            if(!loads_[h].pending().empty()) return false;
            for (const auto& port : peers_[h])
                if (!port.drained()) return false;
            if (c2cs_[h] && (!c2cs_[h]->tx().idle() || !c2cs_[h]->rx().idle())) return false;
            if (c2c_dmas_[h] && !c2c_dmas_[h]->drained()) return false;
        }
        return true;
    }
    bool can_load_program() const {return phase_==CyclePhase::Idle && icu_.program_queues_done() && program_resources_drained();}
    // Only task execution state changes; SRAM, DDR/DMA and device time survive.
    void reset_program() {
        require_phase(CyclePhase::Idle, "switching program");
        if (!can_load_program()) throw std::logic_error("previous kernel has not drained");
        compute_hold_enabled_ = compute_frozen_ = false;
        // Compute-only iMEM reloads keep the current transport generation.
        // A full program switch retires it on both sides after the drain.
        for (auto& mem : mems_) mem.reset_program_transport_commits();
        for (auto& table : loads_) table.reset_program();
        for(auto* dma:c2c_dmas_) if(dma) {
            while(dma->take_completion_sync_tag()) {}
            while(dma->take_completion_notification()) {}
        }
        expert_tasks_.reset_program();expert_tasks_.disconnect_if(&expert_macros_);expert_weights_.reset();expert_macros_.reset();routing_combine_.reset();routing_.reset_program();routing_pending_.reset();
        icu_.reset_program();
    }

    bool common_compute_resources_drained(std::uint64_t ignored_routing_owner = 0) const noexcept
    {
        if (!vxm_.idle()) return false;
        for (const auto& mxm : mxms_) if (!mxm.idle()) return false;
        for (std::size_t h = 0; h < hw::kHemispheres; ++h)
            if (!mems_[h].compute_idle(ignored_routing_owner) || !sxms_[h].idle() || !quantizers_[h].idle()
                || !streams_[h].compute_empty()) return false;
        return true;
    }

    bool common_transport_resources_drained() const noexcept
    {
        for (std::size_t h = 0; h < hw::kHemispheres; ++h) {
            if (!mems_[h].transport_idle() || !streams_[h].transport_empty()
                || !loads_[h].pending().empty()
                || (c2cs_[h] && !c2cs_[h]->rx().idle())) return false;
            for (const auto& port : peers_[h])
                if (AxiProfile::distributed ? !port.drained()
                    : port.endpoint && !port.endpoint->rx().idle()) return false;
        }
        return true;
    }

    std::size_t passive_bridge_transfer_count(
        Hemisphere source, std::size_t stream) const
    {
        if (stream >= hw::kWestStreams)
            throw std::out_of_range("passive bridge stream is outside the westbound stream set");
        return passive_bridge_transfer_counts_[hemisphere_index(source)][stream];
    }

    std::optional<std::size_t> last_passive_bridge_cycle(
        Hemisphere source, std::size_t stream) const
    {
        if (stream >= hw::kWestStreams)
            throw std::out_of_range("passive bridge stream is outside the westbound stream set");
        const auto encoded =
            last_passive_bridge_cycles_[hemisphere_index(source)][stream];
        return encoded == 0
            ? std::nullopt
            : std::optional<std::size_t> {encoded - 1};
    }

    void reset_execution_state()
    {
        require_phase(CyclePhase::Idle, "resetting execution state");
        compute_hold_enabled_ = compute_frozen_ = false;
        expert_tasks_.reset();expert_tasks_.disconnect_if(&expert_macros_);expert_weights_.reset();expert_macros_.reset();routing_combine_.reset();routing_.reset();routing_pending_.reset();
        for (auto& mem : mems_) mem.reset_execution_state();
        for (auto& streams : streams_) streams.reset();
        vxm_.reset();
        for (auto& q : quantizers_) q.reset();
        for (auto& sxm : sxms_) sxm.reset();
        for (auto& mxm : mxms_) mxm.reset();
        icu_.reset();
        icu_.reset_batch_statistics();
        for (auto& counts : passive_bridge_transfer_counts_) counts.fill(0);
        for (auto& cycles : last_passive_bridge_cycles_) cycles.fill(0);
        loads_={};
        for(auto& side:peers_) for(auto& p:side) if(p.endpoint) p.endpoint->reset();
        for (auto& endpoint : c2cs_) {
            if (endpoint.has_value()) endpoint->reset();
        }
        cycle_ = 0;
        for (auto* dma : c2c_dmas_) {
            if (dma != nullptr) dma->reset();
        }
    }

    RoutingControlUnit& routing() {return routing_;}
    const RoutingControlUnit& routing() const {return routing_;}
    ExpertTaskController& expert_tasks() {return expert_tasks_;}
    const ExpertTaskController& expert_tasks() const {return expert_tasks_;}
    ExpertWeightLoader& expert_weights() {return expert_weights_;}
    const ExpertWeightLoader& expert_weights() const {return expert_weights_;}
    ExpertMacroExecutor& expert_macros() {return expert_macros_;}
    const ExpertMacroExecutor& expert_macros() const {return expert_macros_;}
    RoutingCombineController& routing_combine() {return routing_combine_;}
    const RoutingCombineController& routing_combine() const {return routing_combine_;}
    const std::optional<RoutingInstruction>& routing_descriptor_pending() const {return routing_pending_;}
    std::size_t routing_descriptor_ready_cycle() const {return routing_descriptor_due_;}
private:
    void routing_phase(std::ostream* log) {
        if(!hardware_configuration_.routing.enabled || !icu_.program_issue_enabled() || icu_.program_loading())return;
        auto& queue=icu_.routing_iq();
        if(routing_pending_) {
            queue.hold_and_prefetch_cycle();
            const auto& scheduled = icu_.routing_descriptors().at(routing_pending_->descriptor);
            const bool start_due =
                (routing_pending_->opcode != RoutingOpcode::SelectVxm ||
                 icu_.logical_cycle() + 4 >= scheduled.vxm_select.first_bundle_cycle) &&
                (routing_pending_->opcode != RoutingOpcode::ImportTopK ||
                 icu_.logical_cycle() >= scheduled.import_after_cycle);
            if (cycle_ >= routing_descriptor_due_ && start_due) {
                const auto instruction=*routing_pending_;routing_pending_.reset();
                if(instruction.opcode==RoutingOpcode::Dispatch) {
                    routing_combine_.invalidate_outputs();
                    const ExpertWeightTableDescriptor *table=nullptr;
                    for(const auto &d:icu_.routing_descriptors())if(d.opcode==RoutingOpcode::WeightTable)table=&d.weight_table;
                    expert_weights_.configure(table);
                    expert_tasks_.connect_weights(table?&expert_weights_:nullptr);
                    bool has_template = false;
                    for(const auto &d:icu_.routing_descriptors())if(d.opcode==RoutingOpcode::ExpertTemplate) {
                        const auto &a=icu_.routing_descriptors().at(icu_.routing_descriptors()[instruction.descriptor].dispatch.address_template_descriptor_id).address;
                        expert_macros_.configure(d.expert_template,a,table);
                        if (expert_weights_.supports_prefetch()) expert_macros_.validate_double_buffer_layout(icu_);
                        expert_tasks_.connect(&expert_macros_);
                        has_template = true;
                    }
                    if (expert_weights_.supports_prefetch() && !has_template)
                        throw std::invalid_argument("expert double buffering requires a resident expert template");
                    expert_tasks_.start(instruction,icu_.routing_descriptors(),icu_.routing_generation(),routing_);
                }
                else if(instruction.opcode==RoutingOpcode::Combine) {
                    const auto &d=icu_.routing_descriptors().at(instruction.descriptor);
                    if(d.opcode!=RoutingOpcode::Combine)throw std::invalid_argument("combine descriptor opcode mismatch");
                    routing_combine_.start(instruction,d.combine,icu_.routing_generation(),routing_);
                } else {
                    const auto& descriptor = icu_.routing_descriptors()[instruction.descriptor];
                    const bool vxm_select = instruction.opcode == RoutingOpcode::SelectVxm;
                    if (vxm_select && icu_.logical_cycle() >= descriptor.vxm_select.first_bundle_cycle)
                        throw std::logic_error("VXM SELECT descriptor missed its first input window");
                    if (vxm_select && !vxm_.topk_available())
                        throw std::logic_error("ROUTE_SELECT_VXM overlaps an active VXM program");
                    if (is_routing_select(instruction.opcode) || instruction.opcode == RoutingOpcode::Plan)
                        routing_combine_.invalidate_outputs();
                    routing_.start(instruction, descriptor, icu_.routing_generation());
                    if (vxm_select)
                        vxm_.begin_topk(descriptor, icu_.routing_generation(), instruction.completion);
                }
                if(log)*log<<"  RCU cycle="<<cycle_<<' '<<routing_opcode_name(instruction.opcode)<<" descriptor="<<instruction.descriptor<<" instance="<<instruction.completion<<" generation="<<icu_.routing_generation()<<" start\n";
            }
        } else if(routing_.idle() && expert_tasks_.idle() && routing_combine_.idle()) {
            if(!queue.done())if(auto instruction=queue.dispatch_next()) {
                if(instruction->descriptor>=icu_.routing_descriptors().size())throw std::invalid_argument("routing descriptor reference");
                const auto words=encode_routing_descriptors({icu_.routing_descriptors()[instruction->descriptor]}).size()-2;
                routing_.observe_descriptor_fetch(words);routing_pending_=*instruction;routing_descriptor_due_=cycle_+words;
            }
        } else queue.hold_and_prefetch_cycle();
        if (auto word = vxm_.topk().submission_word()) {
            if (routing_.submit_vxm_selection(*word)) {
                vxm_.topk().accept_submission();
                if (log) *log << "  VXM SELECT commit word=" << word->index
                              << " generation=" << word->generation << '\n';
            } else {
                vxm_.topk().wait_submission();
            }
        }
        routing_.tick(mems_,streams_,&vxm_);
        if(auto completed=routing_.take_completion()) {
            if(completed->task_id)expert_tasks_.input_committed(*completed);
            else icu_.routing_completion(completed->generation,completed->instance);
            if(log)*log<<"  RCU cycle="<<cycle_<<' '<<routing_opcode_name(completed->opcode)<<" instance="<<completed->instance<<" generation="<<completed->generation<<" committed\n";
        }
        std::array<C2cEndpoint*,hw::kHemispheres> endpoints{};
        for(std::size_t h=0;h<hw::kHemispheres;++h)if(c2cs_[h])endpoints[h]=&*c2cs_[h];
        expert_weights_.tick(mems_,endpoints,c2c_dmas_);
        const auto expert_drained = expert_weights_.supports_prefetch()
            ? common_compute_resources_drained(ExpertWeightLoader::owner)
            : common_barrier_resources_drained();
        expert_macros_.tick(icu_,mems_,expert_drained,cycle_);
        expert_tasks_.tick(routing_);
        if(auto completed=expert_tasks_.take_completion()) {
            for(const auto &d:icu_.routing_descriptors())if(d.opcode==RoutingOpcode::ExpertTemplate) {
                const auto &last=expert_macros_.trace().back().task;
                routing_combine_.publish_outputs(completed->generation,last.identity.plan_epoch,last.route_context_id,d.expert_template.output);
            }
            icu_.routing_completion(completed->generation,completed->instance);
        }
        routing_combine_.tick(routing_,mems_,streams_,vxm_,common_barrier_resources_drained(),stream_layout_.vxm_input.column,stream_layout_.vxm_output.column);
        if(auto completed=routing_combine_.take_completion()) {
            icu_.routing_completion(completed->generation,completed->instance);
            if(log)*log<<"  RCU cycle="<<cycle_<<" ROUTE_COMBINE instance="<<completed->instance<<" generation="<<completed->generation<<" committed\n";
        }
    }
    void require_active_mxm(std::size_t mxm) const
    {
        if (mxm >= kMxmCount
            || mxm % hw::kMxmsPerHemisphere
                >= hardware_configuration_.mxms_per_hemisphere)
            throw std::out_of_range(
                "MXM unit is disabled by the system hardware configuration");
    }

    enum class CyclePhase {
        Idle,
        Begun,
        Dispatched,
        MxmEvaluated,
        VxmEvaluated,
        MemSxmCommitted,
    };

    void require_phase(CyclePhase expected, const char* operation) const
    {
        if (phase_ != expected) {
            throw std::logic_error(
                std::string("TSP cycle phase violation while ") + operation);
        }
    }

    void begin_cycle_phase(LogSinks sinks)
    {
        require_phase(CyclePhase::Idle, "beginning cycle");
        if (sinks.system != nullptr) {
            *sinks.system << "system cycle " << cycle_ << '\n';
        }
        for (auto& streams : streams_) {
            streams.begin_cycle();
        }
        phase_ = CyclePhase::Begun;
    }

    void validate_compute_hold()
    {
        bool mxm_program = false;
        for (std::size_t m = 0; m < kMxmCount; ++m)
            mxm_program |= !icu_.native_mxm_iq(m).program().runs.empty();
        if (!mxm_program || !icu_.native_vxm_iq().has_wave_program()
            || !icu_.transport_overlap_enabled() || icu_.program_loading()
            || !icu_.program_issue_enabled())
            throw StaticScheduleError("compute HOLD requires a mixed NVX3 wave/MXM program and independent transport");
        if (!icu_.routing_iq().done() || !icu_.routing_descriptors().empty()
            || !routing_.idle() || routing_.plan_in_use() || routing_pending_
            || !expert_tasks_.idle() || !expert_weights_.idle()
            || !expert_macros_.idle() || !routing_combine_.idle())
            throw StaticScheduleError("routing cannot cross compute HOLD");
        for (std::size_t q = 0; q < InstructionControlUnit::kVxmQueues; ++q)
            if (!icu_.vxm_iq(q).done())
                throw StaticScheduleError("non-native VXM queue cannot cross compute HOLD");
        for (std::size_t h = 0; h < hw::kHemispheres; ++h) {
            const auto side = static_cast<Hemisphere>(h);
            for (const auto& port : peers_[h])
                if (!port.drained())
                    throw StaticScheduleError("active Peer cannot cross compute HOLD");
            if (!sxms_[h].idle() || !quantizers_[h].idle()
                || !icu_.c2c_tx_iq(side).done()
                || (c2cs_[h] && (!c2cs_[h]->tx().idle() || !c2c_dmas_[h])))
                throw StaticScheduleError("compute HOLD requires idle SXM/quantizer and RX-only DMA transport");
        }
    }

    void dispatch_phase(LogSinks sinks)
    {
        require_phase(CyclePhase::Begun, "dispatching ICU instructions");
        // Validate before consuming even an early-ready barrier at cycle C.
        // All other programs keep the original drained-boundary contract.
        if (icu_.common_barrier_due() && compute_hold_enabled_) {
            validate_compute_hold();
        } else if (icu_.common_barrier_due()) {
            if (!vxm_.idle())
                throw StaticScheduleError("unsafe common barrier: VXM has in-flight computation");
            for (const auto& mxm : mxms_)
                if (!mxm.idle())
                    throw StaticScheduleError("unsafe common barrier: MXM has in-flight computation");
            for (std::size_t hemisphere = 0; hemisphere < hw::kHemispheres; ++hemisphere) {
                if (!(icu_.transport_overlap_enabled() ? mems_[hemisphere].compute_idle() : mems_[hemisphere].idle())
                    || !sxms_[hemisphere].idle() || !quantizers_[hemisphere].idle()
                    || !(icu_.transport_overlap_enabled() ? streams_[hemisphere].compute_empty() : streams_[hemisphere].empty()))
                    throw StaticScheduleError("unsafe common barrier: MEM/SXM/SR has in-flight data; schedule a drain window before C");
            }
        }
        auto c2c_endpoints =
            std::array<C2cEndpoint*, hw::kHemispheres> {};
        auto c2c_dmas =
            std::array<C2cDmaEngine*, hw::kHemispheres> {};
        for (std::size_t hemisphere = 0;
             hemisphere < hw::kHemispheres;
             ++hemisphere) {
            c2c_endpoints[hemisphere] = c2cs_[hemisphere].has_value()
                ? &*c2cs_[hemisphere] : nullptr;
            c2c_dmas[hemisphere] = c2c_dmas_[hemisphere];
        }
        for(std::size_t unit=0;unit<kMxmCount;++unit)
            if(!icu_.native_mxm_iq(unit).done())require_active_mxm(unit);
        std::array<std::array<C2cEndpoint*,2>,hw::kHemispheres> peers{};
        for(unsigned h=0;h<hw::kHemispheres;++h) for(unsigned n=0;n<2;++n)
            if(peers_[h][n].endpoint) peers[h][n]=&*peers_[h][n].endpoint;
        icu_.dispatch(
            mems_, vxm_, sxms_, mxms_, sinks.icu, c2c_endpoints, c2c_dmas, peers);
        compute_frozen_ = compute_hold_enabled_ && !icu_.program_loading()
            && icu_.program_issue_enabled() && icu_.common_barrier_holding();
        phase_ = CyclePhase::Dispatched;
    }

    void observe_busy() {
        for (std::size_t i=0; i<mxms_.size(); ++i)
            activity_.observe(activity_.mxm[i], mxms_[i].occupied());
        activity_.observe(activity_.vxm, !vxm_.idle());
        for (std::size_t h=0; h<hw::kHemispheres; ++h) {
            activity_.observe(activity_.mem[h], !mems_[h].idle());
            activity_.observe(activity_.sxm[h], !sxms_[h].idle());
            activity_.observe(activity_.sr[h], !streams_[h].empty());
            activity_.observe(activity_.dma[h], c2c_dmas_[h] && !c2c_dmas_[h]->drained());
        }
    }

    void mxm_phase(LogSinks sinks)
    {
        require_phase(CyclePhase::Dispatched, "evaluating MXM");
        tick_mxm_datapaths(sinks);
        phase_ = CyclePhase::MxmEvaluated;
    }

    void vxm_phase(LogSinks sinks)
    {
        require_phase(CyclePhase::MxmEvaluated, "evaluating VXM");
        if (fast_ && vxm_.idle()) vxm_.advance_idle(1);
        else if (fast_ || !vxm_.advance_if_settled()) {
            vxm_.prepare_cycle(fast_);
            transfer_mem_edges_to_vxm(sinks);
            vxm_.tick(sinks.vxm, sinks.vxm_log_tile, fast_);
            vxm_.consume_streams(streams_, stream_layout_.vxm_input.column, stream_layout_.vxm_input.direction);
            transfer_vxm_to_mem_edges(sinks);
        }
        for (std::size_t h = 0; h < hw::kHemispheres; ++h) {
            auto& iq = icu_.quantize_iq(static_cast<Hemisphere>(h));
            const auto dispatch = [&](auto& queue) {
                if (fast_ && queue.can_advance_empty()) {
                    queue.fast_empty_edge(true);
                    return decltype(queue.dispatch_next()){};
                }
                return queue.dispatch_next();
            };
            auto command = icu_.compute_enabled() ? dispatch(iq) : std::nullopt;
            auto& scale_iq = icu_.quant_scale_iq(static_cast<Hemisphere>(h));
            auto load = icu_.compute_enabled() ? dispatch(scale_iq) : std::nullopt;
            if (fast_ && !command && !load && quantizers_[h].idle()) quantizers_[h].advance_idle(1);
            else quantizers_[h].tick(streams_[h], stream_layout_.vxm_input.column, command, load, fast_);
        }
        transfer_unconsumed_streams_across_vxm(sinks);
        phase_ = CyclePhase::VxmEvaluated;
    }

    // The system owns its immutable topology. Selections are externally
    // mutable (even by assignment), so compare the actual switch vector.
    // Rebuild in route order and publish only a fully validated selection.
    void stage_selected_links(std::size_t hemisphere, StreamRegisterFabric& fabric)
    {
        if (fabric.column_count() != stream_layout_.topology.column_count())
            throw std::invalid_argument("stream fabric column count does not match topology");
        auto& cache = route_cache_[hemisphere];
        const auto& selection = active_stream_routes_[hemisphere];
        if (!cache.valid || cache.switches != selection.switches()) {
            auto links = stream_layout_.topology.active_links(selection);
            cache.switches = selection.switches();
            cache.links = std::move(links);
            cache.valid = true;
        }
        fabric.stage_links(cache.links);
    }

    void mem_sxm_commit_phase(LogSinks sinks)
    {
        require_phase(CyclePhase::VxmEvaluated, "committing MEM and SXM");
        // Text sinks may alias and must see complete records in source order.
        // External chip links can also be shared by the system harness.
        const bool serial = fast_ || host_profile_.enabled || sinks.mem || sinks.sxm ||
            std::ranges::any_of(peers_, [](const auto& side) {
                return std::ranges::any_of(side, [](const auto& port) { return port.rx != nullptr; });
            });
        mxm_dispatch_.tick_sides(serial, [&](std::size_t hemisphere, MxmDispatch::TransportOrder* order) {
            try {
                auto& fabric = streams_[hemisphere];
                if (sinks.mem != nullptr) {
                    *sinks.mem << "mem." << hemisphere_short_name(static_cast<Hemisphere>(hemisphere))
                               << " cycle " << cycle_ << '\n';
                }

                const bool trace = sinks.mem != nullptr || sinks.capture_mem_trace;
                auto& p = host_profile_;
                HostProfile::Clock::time_point mark{};
                if (p.enabled) mark = HostProfile::Clock::now();
                if (compute_frozen_) {
                    mems_[hemisphere].evaluate_transport_only(fabric, trace);
                } else {
                    mems_[hemisphere].evaluate(fabric, trace);
                }
                if (p.enabled) p.mem_ns += HostProfile::lap(mark);
                if (!compute_frozen_) {
                    if (fast_ && sxms_[hemisphere].idle()) sxms_[hemisphere].advance_idle(1);
                    else sxms_[hemisphere].evaluate(fabric);
                    if (p.enabled) p.sxm_ns += HostProfile::lap(mark);
                }
                loads_[hemisphere].commit(mems_[hemisphere], cycle_);
                if (p.enabled) p.mem_ns += HostProfile::lap(mark);
                if (order && hemisphere == 1 && !order->wait()) return;
                if (has_c2c(static_cast<Hemisphere>(hemisphere))) {
                    evaluate_c2c(hemisphere, fabric);
                    if (p.enabled) p.c2c_ns += HostProfile::lap(mark);
                }
                if (order && hemisphere == 0) order->release();
                const auto& selection = active_stream_routes_[hemisphere];
                if (fast_) {
                    auto& cache = routes_[hemisphere];
                    if (cache.destinations.empty() || cache.version != selection.version()) {
                        const auto links = stream_layout_.topology.active_links(selection);
                        cache.destinations.assign(fabric.column_count(), {});
                        for (const auto& link : links)
                            cache.destinations.at(link.source_column)[link.direction == StreamDirection::West]
                                .push_back(link.destination_column);
                        cache.version = selection.version();
                    }
                    if (!fabric.empty()) fabric.stage_live_links(cache.destinations);
                } else {
                    stage_selected_links(hemisphere, fabric);
                }
                if (p.enabled) p.routes_ns += HostProfile::lap(mark);
                fabric.commit_cycle();
                if (p.enabled) p.fabric_ns += HostProfile::lap(mark);

                if (sinks.mem != nullptr) {
                    mems_[hemisphere].log_cycle(
                        *sinks.mem, sinks.mem_log_tile);
                    log_streams(
                        *sinks.mem, fabric, sinks.mem_log_tile);
                }
            } catch (const std::exception& error) {
                throw std::logic_error(
                    "MEM/SXM commit failed at system cycle "
                    + std::to_string(cycle_) + " in hemisphere "
                    + hemisphere_short_name(static_cast<Hemisphere>(hemisphere))
                    + ": " + error.what());
            }
            if (!compute_frozen_ && sinks.sxm != nullptr) {
                *sinks.sxm << "sxm."
                            << hemisphere_short_name(static_cast<Hemisphere>(hemisphere))
                            << " system_cycle " << cycle_ << '\n';
                sxms_[hemisphere].log_cycle(*sinks.sxm);
            }
        });
        phase_ = CyclePhase::MemSxmCommitted;
    }

    void end_cycle_phase()
    {
        require_phase(CyclePhase::MemSxmCommitted, "ending cycle");
        for (std::size_t hemisphere = 0;
             hemisphere < hw::kHemispheres;
             ++hemisphere) {
            auto* dma = c2c_dmas_[hemisphere];
            if (dma == nullptr) continue;
#if FTLPU_DETAILED_DMA
            if (fast_) dma->tick_events();
            else
#endif
                dma->tick();
            bool internal_weight_completion=false;
            if (const auto tag = dma->take_completion_sync_tag()) {
                internal_weight_completion=expert_weights_.matches(hemisphere,*tag);
                if(!icu_.program_loading() && !internal_weight_completion) icu_.notify_tagged(IcuLocation::C2cDma(
                    static_cast<Hemisphere>(hemisphere)), *tag);
            }
            if (dma->take_completion_notification()) {
                if(!icu_.program_loading() && !internal_weight_completion) icu_.notify(IcuLocation::C2cDma(
                    static_cast<Hemisphere>(hemisphere)));
            }
        }
        icu_.advance_barrier_events();
        ++cycle_;
        phase_ = CyclePhase::Idle;
    }

    void evaluate_c2c(
        std::size_t hemisphere,
        StreamRegisterFabric& fabric)
    {
        auto& endpoint = c2cs_[hemisphere];

        if (c2c_dmas_[hemisphere] != nullptr &&
            (!fast_ || !endpoint->tx().idle() || !endpoint->rx().idle())) {
            if (!fast_ || !endpoint->tx().idle())
                endpoint->tx().evaluate(fabric, *c2c_dmas_[hemisphere]);
            while (const auto request =
                       endpoint->tx().take_mem_read_request()) {
                const auto& consumer = request->consumer;
                const auto location = IcuLocation::Mem(
                    consumer.hemisphere, consumer.mem_slice,
                    consumer.mem_bank);
                icu_.notify_mem_synchronized(location,
                    request->sync_tag == 0
                        ? request->stream_index : request->sync_tag);
            }
            const auto notify = [this](C2cReceiveNotification received) {
                const auto h=hemisphere_index(received.consumer.hemisphere);
                if(expert_weights_.matches(h,received.sync_tag)) {
                    expert_weights_.notify_vector(received.vector_tag);return;
                }
                const auto& consumer = received.consumer;
                if (consumer.notify_mem) {
                    const auto location = IcuLocation::Mem(
                        consumer.hemisphere,
                        consumer.mem_slice,
                        consumer.mem_bank);
                    if (received.sync_tag == 0) {
                        icu_.notify(location);
                        icu_.notify_mem_synchronized(
                            location, received.stream_index);
                    } else
                        icu_.notify_mem_synchronized(
                            location, received.sync_tag);
                }
            };
            const auto ready = [this, hemisphere](const C2cInstruction& received) {
                const auto h=hemisphere_index(received.consumer.hemisphere);
                const auto& consumer = received.consumer;
#if FTLPU_DETAILED_DMA
                if (consumer.notify_mem && h != hemisphere)
                    throw std::logic_error("D RX cannot notify a remote MEM");
                if (expert_weights_.matches(h, received.sync_tag))
                    expert_weights_.validate_receiver(received,
                        c2c_dmas_[h]->front_received(received.stream_index).vector_tag);
#endif
                if (expert_weights_.matches(h, received.sync_tag)) return expert_weights_.can_receive();
                if (!consumer.notify_mem) return true;
                const auto location = IcuLocation::Mem(
                    consumer.hemisphere,
                    consumer.mem_slice,
                    consumer.mem_bank);
                const auto tag = received.sync_tag == 0
                    ? received.fabric_stream_index : received.sync_tag;
                if (!icu_.mem_accepts_synchronized_notification(location, tag)) return false;
#if FTLPU_DETAILED_DMA
                return loads_[h].grant(received.stream_index, consumer.mem_slice, consumer.mem_bank,
                    cycle_, c2c_dmas_[h]->front_received(received.stream_index).vector_tag,
                    icu_.program_generation());
#else
                return true;
#endif
            };
            if (!fast_ || !endpoint->rx().idle())
                endpoint->rx().evaluate_shared(
                    fabric, *c2c_dmas_[hemisphere],
                    hardware_configuration_.c2c_streams_per_direction,
                    ready, notify);
        }
        for(auto& port:peers_[hemisphere]) if(port.endpoint) {
            auto notification=port.endpoint->evaluate(fabric,*port.tx,*port.rx);
            if (notification.has_value()
            && notification->consumer.notify_mem) {
            const auto location = IcuLocation::Mem(
                notification->consumer.hemisphere,
                notification->consumer.mem_slice,
                notification->consumer.mem_bank);
            if (notification->sync_tag == 0) {
                icu_.notify(location);
                icu_.notify_mem_synchronized(
                    location, notification->stream_index);
            } else
                icu_.notify_mem_synchronized(
                    location, notification->sync_tag);
        }
        }
    }

    static Hemisphere mxm_hemisphere(std::size_t mxm)
    {
        return static_cast<Hemisphere>(mxm / kMxmCountPerHemisphere);
    }

    static std::size_t local_mxm_index(std::size_t mxm)
    {
        return mxm % kMxmCountPerHemisphere;
    }

    void tick_mxm_datapaths(LogSinks sinks)
    {
        if (!fast_ && mxm_dispatch_.enabled()) {
            mxm_dispatch_.tick(mxms_, [&](std::size_t i) -> auto& {
                return streams_[hemisphere_index(mxm_hemisphere(i))];
            }, [&](std::size_t i) {
                if (sinks.mxm) *sinks.mxm << "native MXM" << i << " cycle " << cycle_ << '\n';
            }, stream_layout_.mxm_activation_input.column, stream_layout_.mxm_weight_input.column,
               stream_layout_.mxm_weight_input.direction, stream_layout_.mxm_result_output.column, cycle_);
            return;
        }
        for (std::size_t mxm = 0; mxm < kMxmCount; ++mxm) {
            const auto h = hemisphere_index(mxm_hemisphere(mxm));
            try {
                mxms_[mxm].tick(streams_[h], stream_layout_.mxm_activation_input.column,
                    stream_layout_.mxm_weight_input.column, stream_layout_.mxm_weight_input.direction,
                    stream_layout_.mxm_result_output.column);
            } catch (const std::exception& e) {
                throw std::logic_error("MXM" + std::to_string(mxm) + " at cycle " +
                    std::to_string(cycle_) + ": " + e.what());
            }
            if (sinks.mxm) *sinks.mxm << "native MXM" << mxm << " cycle " << cycle_ << '\n';
        }
    }

    bool has_complete_vxm_input(std::size_t tile) const
    {
        const auto& required_streams = vxm_.required_streams_at(tile);
        if (!required_streams.has_value()) {
            return false;
        }

        for (std::size_t group = 0;
             group < VxmInputBuffer::kGroupCount;
             ++group) {
            const auto base = group * VxmInputBuffer::kGroupBytes;
            if (!(*required_streams)[base]
                && !(*required_streams)[base + 1]) {
                continue;
            }

            const auto source = vxm_.input_group_source(group);
            const auto& fabric = streams_[hemisphere_index(source)];
            for (std::size_t lane = 0;
                 lane < hw::kLanesPerTile;
                 ++lane) {
                for (std::size_t byte = 0;
                     byte < VxmInputBuffer::kGroupBytes;
                     ++byte) {
                    if (!fabric.cell(
                            stream_layout_.vxm_input.column,
                            tile, lane,
                            stream_layout_.vxm_input.direction
                                == StreamDirection::East
                                ? StreamId::East(base + byte)
                                : StreamId::West(base + byte))
                             .valid) {
                        return false;
                    }
                }
            }
        }
        return true;
    }

    bool vxm_requires_stream_from(
        Hemisphere source,
        std::size_t tile,
        std::size_t stream) const
    {
        if (vxm_.grouped())
            return (vxm_.group_inputs(tile, source) >> stream) & 1u;
        const auto& required = vxm_.required_streams_at(tile);
        if (!required.has_value() || !(*required)[stream]) {
            return false;
        }
        const auto group = stream / VxmInputBuffer::kGroupBytes;
        return vxm_.input_group_source(group) == source;
    }

    void transfer_mem_edges_to_vxm(LogSinks sinks)
    {
        if (!vxm_.topk().active()) {
            vxm_.read_streams(streams_, stream_layout_.vxm_input.column, stream_layout_.vxm_input.direction, fast_);
            return;
        }
        for (std::size_t tile = 0; tile < hw::kTileRows; ++tile) {
            if (!has_complete_vxm_input(tile)) {
                const auto& required = vxm_.required_streams_at(tile);
                if (sinks.vxm != nullptr && required.has_value()
                    && (!sinks.vxm_log_tile.has_value()
                        || tile == *sinks.vxm_log_tile)) {
                    *sinks.vxm << "  MEM.edge -> VXM tile " << tile
                               << " incomplete:";
                    for (std::size_t group = 0;
                         group < VxmInputBuffer::kGroupCount; ++group) {
                        const auto base = group * VxmInputBuffer::kGroupBytes;
                        if (!(*required)[base] && !(*required)[base + 1])
                            continue;
                        const auto source = vxm_.input_group_source(group);
                        const auto& fabric =
                            streams_[hemisphere_index(source)];
                        bool missing = false;
                        for (std::size_t lane = 0;
                             lane < hw::kLanesPerTile && !missing; ++lane) {
                            for (std::size_t byte = 0;
                                 byte < VxmInputBuffer::kGroupBytes; ++byte) {
                                missing = !fabric.cell(
                                    stream_layout_.vxm_input.column,
                                    tile, lane,
                                    stream_layout_.vxm_input.direction
                                        == StreamDirection::East
                                        ? StreamId::East(base + byte)
                                        : StreamId::West(base + byte)).valid;
                                if (missing) break;
                            }
                        }
                        if (missing)
                            *sinks.vxm << " group=" << group
                                       << " source="
                                       << hemisphere_short_name(source);
                    }
                    *sinks.vxm << '\n';
                }
                continue;
            }

            const auto& required = *vxm_.required_streams_at(tile);
            auto required_groups = std::size_t {0};
            for (std::size_t group = 0;
                 group < VxmInputBuffer::kGroupCount;
                 ++group) {
                const auto base = group * VxmInputBuffer::kGroupBytes;
                if (required[base] || required[base + 1]) {
                    ++required_groups;
                }
            }
            vxm_.configure_input_buffer(tile, required_groups);

            for (std::size_t group = 0;
                 group < VxmInputBuffer::kGroupCount;
                 ++group) {
                const auto base = group * VxmInputBuffer::kGroupBytes;
                if (!required[base] && !required[base + 1]) {
                    continue;
                }

                const auto source = vxm_.input_group_source(group);
                auto input = StreamInputPort(
                    streams_[hemisphere_index(source)],
                    stream_layout_.vxm_input.column,
                    stream_layout_.vxm_input.direction,
                    "VXM input");
                auto values = VxmSlice::InputBuffer::GroupVector {};
                for (std::size_t lane = 0;
                     lane < hw::kLanesPerTile;
                     ++lane) {
                    for (std::size_t byte = 0;
                         byte < VxmInputBuffer::kGroupBytes;
                         ++byte) {
                        const auto cell = input.consume_cell(
                            tile, lane, base + byte);
                        if (!cell.valid) {
                            throw std::logic_error(
                                "VXM input group became incomplete during MEM-edge capture");
                        }
                        values[lane][byte] = cell.data;
                    }
                }
                vxm_.capture_stream_group(tile, group, values);
            }

            if (sinks.vxm != nullptr
                && (!sinks.vxm_log_tile.has_value()
                    || tile == *sinks.vxm_log_tile)) {
                *sinks.vxm << "  MEM.edge -> VXM tile " << tile
                           << " groups=" << required_groups << '\n';
            }
        }
    }

    void transfer_unconsumed_streams_across_vxm(LogSinks sinks)
    {
        for (const auto& transfer : stream_layout_.system_transfers) {
            if (transfer.kind
                != target::StreamSystemTransferKind::PassiveBridge) {
                throw std::logic_error(
                    "unsupported stream system transfer kind");
            }
            const auto source_index = transfer.source_fabric;
            const auto destination_index = transfer.destination_fabric;
            const auto source = static_cast<Hemisphere>(source_index);
            const auto& source_fabric = streams_[source_index];
            if (!source_fabric.has_live_port(transfer.source.column, transfer.source.direction))
                continue;
            // The layout owns the stable diagnostic string for this whole
            // edge. Stage through the fabric directly to avoid an owning
            // port (and a name allocation) per active bridge per cycle.
            auto& destination = streams_[destination_index];
            const auto column = transfer.destination.column;
            if (column >= destination.column_count())
                throw std::out_of_range("stream output port column is outside fabric");
            // Keep tile/stream ordering for arbitration, diagnostics and
            // first-fault behaviour, independent of the order of SR writes.
            static_assert(hw::kStreamsPerDirection <= 64);
            std::array<std::uint64_t, hw::kTileRows> pending{};
            source_fabric.for_each_valid_segment(
                transfer.source.column, transfer.source.direction,
                [&](std::size_t tile, std::size_t stream, bool consumed) {
                    if (!consumed) pending[tile] |= std::uint64_t{1} << stream;
                });
            for (std::size_t tile = 0; tile < hw::kTileRows; ++tile) {
                for (auto mask = pending[tile]; mask; mask &= mask - 1) {
                    const std::size_t stream = std::countr_zero(mask);
                    // The VXM output and passive bypass share one boundary
                    // mux. Legacy results take priority. NVX3 also checks
                    // for an unrelated live input needing the same output.
                    const auto stream_id = transfer.source.direction
                        == StreamDirection::East
                        ? StreamId::East(stream)
                        : StreamId::West(stream);
                    auto vxm_output_owns_destination = false;
                    for (const auto& output : vxm_.outputs_at(tile)) {
                        if (vxm_.output_stream_destination(output)
                                != static_cast<Hemisphere>(destination_index)
                            || stream < output.stream
                            || stream >= output.stream + output.byte_count) {
                            continue;
                        }
                        vxm_output_owns_destination = true;
                        break;
                    }
                    if (vxm_output_owns_destination) {
                        if (vxm_.grouped() && !vxm_requires_stream_from(source, tile, stream)
                            && source_fabric.segment_available_for_forwarding(
                                transfer.source.column, tile, stream_id))
                            throw std::logic_error("NVX3 result conflicts with passive bridge");
                        continue;
                    }
                    if (transfer.source.column == stream_layout_.vxm_input.column
                        && transfer.source.direction
                            == stream_layout_.vxm_input.direction
                        && vxm_requires_stream_from(source, tile, stream)) {
                        continue;
                    }

                    // A bridge forwards provenance, but is not a new
                    // transport ingress. Preserve per-lane metadata on
                    // mixed, initialised and C2C-originating segments.
                    const auto* p = source_fabric.packed_view(transfer.source.column, tile, stream_id);
                    const auto output_id = transfer.destination.direction == StreamDirection::East
                        ? StreamId::East(stream) : StreamId::West(stream);
                    if (p && !p->transport && !p->last_all)
                        destination.stage_payload_segment(column, tile, output_id, p->bytes,
                            p->tag, transfer.name.c_str());
                    else
                        destination.stage_segment(column, tile, output_id, source_fabric.segment_view(
                            transfer.source.column, tile, stream_id), transfer.name.c_str());
                    ++passive_bridge_transfer_counts_[source_index][stream];
                    last_passive_bridge_cycles_[source_index][stream] = cycle_ + 1;
                    if (sinks.system != nullptr) {
                        *sinks.system << "  passive VXM bridge "
                                      << stream_layout_.fabric_names[source_index]
                                      << '.'
                                      << (transfer.source.direction
                                              == StreamDirection::East ? 'E' : 'W')
                                      << stream
                                      << " -> "
                                      << stream_layout_.fabric_names[destination_index]
                                      << '.'
                                      << (transfer.destination.direction
                                              == StreamDirection::East ? 'E' : 'W')
                                      << stream << " tile " << tile << '\n';
                    }
                }
            }
        }
    }

    void transfer_vxm_to_mem_edges(LogSinks sinks)
    {
        for (std::size_t tile = 0; tile < hw::kTileRows; ++tile) {
            for (const auto& output : vxm_.outputs_at(tile)) {
                if (output.stream + output.byte_count
                    > hw::kStreamsPerDirection) {
                    throw std::out_of_range(
                        "VXM output is outside the fixed 32-byte stream set");
                }
                const auto destination =
                    vxm_.output_stream_destination(output);
                auto stream_output = StreamOutputPort(
                    streams_[hemisphere_index(destination)],
                    stream_layout_.vxm_output.column,
                    stream_layout_.vxm_output.direction,
                    "VXM output");
                for (std::size_t byte = 0; byte < output.byte_count; ++byte) {
                    const auto stream = output.stream + byte;
                    if (fast_) {
                        stream_output.write_payload_segment(tile, stream, {});
                        continue;
                    }
                    StreamPayloadTileSegment data;
                    for (std::size_t lane = 0; lane < hw::kLanesPerTile; ++lane)
                        data[lane] = output.byte_values[lane][byte];
                    stream_output.write_payload_segment(tile, stream, data);
                }
                if (sinks.mem != nullptr && (!sinks.mem_log_tile.has_value() || tile == *sinks.mem_log_tile)) {
                    *sinks.mem << "  VXM -> MEM." << hemisphere_short_name(destination)
                               << " tile " << tile << " stream " << output.stream
                               << " bytes=" << output.byte_count << '\n';
                }
            }
        }
    }

    static void print_hex_bytes(
        std::ostream& os,
        const StreamPayloadTileSegment& bytes)
    {
        const auto old_flags = os.flags();
        const auto old_fill = os.fill();
        os << std::hex << std::setfill('0');
        for (const auto byte : bytes) {
            os << std::setw(2) << static_cast<unsigned>(byte);
        }
        os.flags(old_flags);
        os.fill(old_fill);
    }

    static bool collect_stream_bytes(
        const StreamRegisterFabric& fabric,
        std::size_t tile,
        std::size_t reg_column,
        StreamId stream,
        StreamPayloadTileSegment& bytes)
    {
        bool any = false;
        for (std::size_t lane = 0; lane < hw::kLanesPerTile; ++lane) {
            const auto& slot = fabric.cell(reg_column, tile, lane, stream);
            bytes[lane] = slot.valid ? slot.data : 0;
            any = any || slot.valid;
        }
        return any;
    }

    static void log_streams(
        std::ostream& os,
        const StreamRegisterFabric& fabric,
        std::optional<std::size_t> log_tile)
    {
        os << "  stream_registers (E/W combined):\n";
        const auto first_tile = log_tile.value_or(0);
        const auto end_tile = log_tile.has_value()
            ? first_tile + 1
            : hw::kTileRows;
        for (std::size_t tile = first_tile; tile < end_tile; ++tile) {
            os << "    tile " << tile << ":\n";
            for (std::size_t reg = 0; reg < fabric.column_count(); ++reg) {
                os << "      sreg " << reg << ":";
                bool any = false;

                for (std::size_t stream = 0;
                     stream < hw::kEastStreams;
                     ++stream) {
                    StreamPayloadTileSegment bytes{};
                    if (collect_stream_bytes(
                            fabric, tile, reg, StreamId::East(stream),
                            bytes)) {
                        any = true;
                        os << " E" << stream << "=0x";
                        print_hex_bytes(os, bytes);
                    }
                }

                for (std::size_t stream = 0;
                     stream < hw::kWestStreams;
                     ++stream) {
                    StreamPayloadTileSegment bytes{};
                    if (collect_stream_bytes(
                            fabric, tile, reg, StreamId::West(stream),
                            bytes)) {
                        any = true;
                        os << " W" << stream << "=0x";
                        print_hex_bytes(os, bytes);
                    }
                }

                if (!any) {
                    os << " empty";
                }
                os << '\n';
            }
        }
    }

    class NullStream {
    public:
        std::ostream& stream()
        {
            return stream_;
        }

    private:
        class Buffer : public std::streambuf {
        public:
            int overflow(int c) override
            {
                return c;
            }
        };

        Buffer buffer_{};
        std::ostream stream_{&buffer_};
    };

    RoutingControlUnit routing_{};
    ExpertTaskController expert_tasks_{};
    ExpertWeightLoader expert_weights_{};
    ExpertMacroExecutor expert_macros_{};
    RoutingCombineController routing_combine_{};
    std::optional<RoutingInstruction> routing_pending_{};
    std::size_t routing_descriptor_due_{};
    SystemHardwareConfiguration hardware_configuration_{};
    static const StreamLayout& configured_layout() {
        static const auto layout = make_configured_stream_layout();
        return layout;
    }
    static Fabrics acquire_fabrics(bool fast, StreamWorkspace* workspace) {
        if (workspace && workspace->slots_[fast]) {
            auto result = std::move(*workspace->slots_[fast]);
            workspace->slots_[fast].reset();
            ++workspace->hits_[fast];
            return result;
        }
        const auto columns = configured_layout().topology.column_count();
        return {StreamRegisterFabric(columns, fast), StreamRegisterFabric(columns, fast)};
    }
    const StreamLayout& stream_layout_;
    std::array<StreamTopology::RouteSelection, hw::kHemispheres>
        active_stream_routes_;
    struct ActiveRoutes {
        std::vector<bool> switches;
        std::vector<StreamRegisterFabric::Link> links;
        bool valid{};
    };
    std::array<ActiveRoutes, hw::kHemispheres> route_cache_{};
    std::array<MemArrayModel, hw::kHemispheres> mems_;
    std::array<StreamRegisterFabric, hw::kHemispheres> streams_;
    VxmSlice vxm_{};
    std::array<rtl::ActivationQuantizer, hw::kHemispheres> quantizers_;
    std::array<SxmSlice, hw::kHemispheres> sxms_;
#if FTLPU_DETAILED_DMA
    bool quiet_load() const {
        return icu_.quiet_loading() && quiet_datapath();
    }
    bool quiet_datapath() const {
        if (!fast_ || phase_ != CyclePhase::Idle || !program_resources_drained() ||
            !vxm_.command_ready()) return false;
        for (const auto& side : peers_)
            for (const auto& port : side) if (port.endpoint) return false;
        for (auto* dma : c2c_dmas_) if (!dma || !dma->awaiting_response()) return false;
        return true;
    }

    // Only the loader owns the bus. No instruction can launch on these edges.
    void advance_quiet_load(std::size_t n) {
        icu_.advance_quiet_load(n);
        advance_empty_datapath(n);
    }
    void advance_empty_datapath(std::size_t n) {
        vxm_.advance_idle(n);
        for (std::size_t h = 0; h < hw::kHemispheres; ++h) {
            mems_[h].advance_empty(n);
            streams_[h].advance_empty(n);
            sxms_[h].advance_idle(n);
            quantizers_[h].advance_idle(n);
            c2c_dmas_[h]->advance_wait(n);
        }
        cycle_ += n;
        if (collecting_activity_) activity_.ticks += n;
        if (host_profile_.enabled) host_profile_.ticks += n;
    }
#endif
    friend class C2cDmaSystem;
    HostProfile host_profile_{};
    bool fast_{}, collecting_activity_{};
    UnitActivity activity_{}, ready_activity_{};
    struct RouteCache {
        std::size_t version{};
        StreamRegisterFabric::Destinations destinations;
    };
    std::array<RouteCache, hw::kHemispheres> routes_{};
    std::array<Mxm, kMxmCount> mxms_{};
    MxmDispatch mxm_dispatch_;
    InstructionControlUnit icu_{};
    bool compute_hold_enabled_{false};
    bool compute_frozen_{false};
    std::array<std::optional<C2cEndpoint>, hw::kHemispheres> c2cs_{};
    std::array<NativeLoads,hw::kHemispheres> loads_{};
    struct PeerPort {
        std::optional<C2cEndpoint> endpoint;
        C2cLink *tx{}, *rx{};
        bool drained() const noexcept {
            if (!endpoint) return true;
            // A sent vector may have left the TX pipeline but still be
            // serializing, in flight, in the receiver FIFO or awaiting credit.
            return endpoint->tx().idle() && endpoint->rx().idle() &&
                (!AxiProfile::distributed || (!tx->outstanding_vector_count() &&
                                             !rx->outstanding_vector_count()));
        }
    };
    std::array<std::array<PeerPort,2>,hw::kHemispheres> peers_{};
    std::array<C2cDmaEngine*, hw::kHemispheres> c2c_dmas_{};
    std::size_t cycle_{0};
    std::array<std::array<std::size_t, hw::kWestStreams>, hw::kHemispheres>
        passive_bridge_transfer_counts_{};
    std::array<std::array<std::size_t, hw::kWestStreams>, hw::kHemispheres>
        last_passive_bridge_cycles_{};
    CyclePhase phase_{CyclePhase::Idle};
};

} // namespace ftlpu
