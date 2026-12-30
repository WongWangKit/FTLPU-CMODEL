#pragma once

#include "ftlpu/c2c/c2c.hpp"
#include "ftlpu/system/tsp_slice_system.hpp"
#include "ftlpu/system/program_loader.hpp"

#include <array>
#include <cstddef>

namespace ftlpu {

// One physical clock, shared I+D service. Peer links attach independently.
class C2cDmaSystem {
public:
    explicit C2cDmaSystem(
        Ddr4Config ddr4_config = {},
        std::size_t dma_fifo_depth_vectors = hw::config::kDmaFifoDepthVectors,
        SystemHardwareConfiguration hardware = {},
        ProgramLoadConfig program_load = {}, bool fast = false,
        TspSliceSystem::StreamWorkspace* workspace = nullptr)
        : ddr4_(ddr4_config)
        , dmas_ {
            C2cDmaEngine(ddr4_, AxiProfile::data_rx_depth(dma_fifo_depth_vectors),
                hardware.c2c_streams_per_direction),
            C2cDmaEngine(ddr4_, AxiProfile::data_rx_depth(dma_fifo_depth_vectors),
                hardware.c2c_streams_per_direction,hw::kC2cStreamsPerDirection)}
        , chip_(hardware, fast, workspace)
        , program_loader_(ddr4_, chip_.icu(), dma_fifo_depth_vectors, program_load)
    {
        program_loader_.set_drain_checker([this]{return chip_.can_load_program();});
        program_loader_.set_program_reset([this]{chip_.reset_program();});
        for (std::size_t index = 0; index < hw::kHemispheres; ++index) {
            const auto hemisphere = static_cast<Hemisphere>(index);
            chip_.attach_c2c_dma(hemisphere, dmas_[index]);
#if FTLPU_DETAILED_DMA
            chip_.icu().rx_windows_[index] = &chip_.loads(hemisphere);
            chip_.c2c_endpoint(hemisphere).rx().windows_ = &chip_.loads(hemisphere);
            dmas_[index].window_owns_port_ = [this, hemisphere](std::size_t port) {
                return chip_.loads(hemisphere).owns_port(port);
            };
#endif
        }
    }

    TspSliceSystem& chip() noexcept { return chip_; }
    const TspSliceSystem& chip() const noexcept { return chip_; }

    Ddr4Model& ddr4() noexcept { return ddr4_; }
    const Ddr4Model& ddr4() const noexcept { return ddr4_; }

    C2cDmaEngine& dma(Hemisphere hemisphere) noexcept
    {
        return dmas_[hemisphere_index(hemisphere)];
    }
    const C2cDmaEngine& dma(Hemisphere hemisphere) const noexcept
    {
        return dmas_[hemisphere_index(hemisphere)];
    }

    // Both helpers below program existing iMEM queues. Reject a late plan
    // before reserving a commit owner or appending half of the queue pair.
    void check_receive_setup(Hemisphere h, std::size_t queue, std::size_t words,
                             bool independent = false) {
        auto& icu=chip_.icu();
        auto& mem=independent ? icu.mem_transport_iq(queue) : icu.mem_iq(queue);
        auto& rx=icu.c2c_rx_iq(h);
        if(icu.program_loading() || mem.cycle() || rx.cycle() ||
           !mem.accepts_native_append() || !rx.accepts_native_append() ||
           mem.imem_occupancy()+words>InstructionControlUnit::MemIcu::imem_depth ||
           rx.imem_occupancy()>=InstructionControlUnit::C2cRxIcu::imem_depth)
            throw std::logic_error("plan requires idle, writable MEM and RX queues with space");
    }

#if FTLPU_DETAILED_DMA
    // Link a timed native MEM write to the real RX queue. No host SRAM copy.
    // The completion below is distinct from the AXI source completion.
    void submit_load(Hemisphere h, NativeWindow w, std::uint64_t address,
                     std::size_t row, std::size_t stride=32, std::size_t row_step=1) {
        if(hemisphere_index(h)>=hw::kHemispheres || !AxiProfile::distributed || address%32 || !stride || stride%32 ||
            w.port>=dma(h).stream_count() || !row_step || chip_.icu().program_loading())
            throw std::invalid_argument("invalid D load binding");
        auto& table=chip_.loads(h);
        table.validate(w,cycle_);
        auto depth=chip_.hardware_configuration().sram_depth_rows;
        if(row>=depth || w.quota-1>(depth-1-row)/row_step)
            throw std::invalid_argument("invalid D load extent");
        auto load=C2cDmaInstruction::Load(address,w.quota,stride,
            std::uint64_t(w.sequence)<<32,w.port);
        load.station=w.slice*7/hw::kMemSliceColumns;
        // RX consumes its port in FIFO order. Check ownership and credits before
        // allocating a MEM commit slot, touching iMEM, or advancing the sequence.
        dma(h).validate_issue(load, true);
        auto& icu=chip_.icu();
        if (icu.program_generation() && w.generation != icu.program_generation())
            throw std::logic_error("native load does not match active program generation");
        if (!chip_.mem_array(h).routing_bank_available(w.slice, w.bank))
            throw std::logic_error("native load conflicts with MEM bank owner");
        const auto sr=AxiProfile::data_sr(w.port);
        // The engine cannot see a descriptor still in local ICU storage.
        // Decode headers only, never mistake a continuation for an opcode.
        const auto& descriptors = icu.c2c_dma_iq(h);
        for (std::size_t pc = 0; pc < descriptors.imem_occupancy(); ++pc) {
            const auto word = descriptors.read_committed_imem(pc);
            if (detail::raw_icu_opcode(word) != isa::IcuCommandOpcode::Instruction) continue;
            const auto route = C2cIcuPacketCodec::decode_dma_route(word);
            if (route.lane == w.port && route.direction == C2cDmaDirection::Ddr4ToC2c)
                throw std::logic_error("native window conflicts with an existing raw DMA load");
            ++pc;
        }
        // A previously queued RX can consume a window's head beat even with
        // MEM notifications disabled. Count only this D port, excluding Peer.
        auto& rx_queue = icu.c2c_rx_iq(h);
        std::size_t paired = 0;
        for (const auto& r : table.pending()) paired += r.window.port == w.port;
        for (std::size_t pc = 0; pc < rx_queue.imem_occupancy(); ++pc) {
            const auto word = rx_queue.read_committed_imem(pc);
            if (detail::raw_icu_opcode(word) != isa::IcuCommandOpcode::Instruction) continue;
            const auto prior = C2cIcuPacketCodec::decode_rx(word);
            if (prior.lane != w.port || prior.fabric_stream >= AxiProfile::peer_sr(0)) continue;
            if (!paired) throw std::logic_error("native window conflicts with an existing raw RX");
            --paired;
        }
        if (chip_.c2c_endpoint(h).rx().pending_on_port(w.port))
            throw std::logic_error("native window conflicts with an existing direct RX");
        const auto q=InstructionControlUnit::mem_queue(h,w.slice,w.bank);
        // A compute HOLD stops the normal MEM PC. Its page-in must run on
        // the separate owned transport queue, or the barrier waits on itself.
        const bool independent=icu.transport_overlap_enabled();
        check_receive_setup(h,q,2,independent);
        const auto pc=(independent ? icu.mem_transport_iq(q) : icu.mem_iq(q)).imem_occupancy();
        auto write=MemInstruction::Write(row,StreamId::West(sr));
        auto rx=C2cInstruction::Receive(w.port,h,w.slice,w.bank,true,row,w.quota,row_step,sr);
        const auto rx_packet = C2cIcuPacketCodec::encode(C2cRxIcuInstruction::FromEndpoint(h,rx));
        const auto packet=InstructionControlUnit::encode_mem_synchronized_packet(
            w.quota,sr,w.distance(),row_step,write);
        icu.check_mem_transport_owner(q, pc, w.generation, w.sequence, independent);
        chip_.mem_array(h).configure_transport_commit(w.generation,w.sequence,w.slice,w.bank,w.quota);
        icu.configure_mem_transport_owner(q,pc,w.generation,w.sequence,independent);
        if (independent) icu.push_mem_transport_synchronized_raw(q,packet);
        else icu.push_mem_synchronized_raw(q,packet);
        rx_queue.push_encoded_c2c_endpoint_packet(rx_packet);
        table.arm(w,cycle_);
        dma(h).enqueue_validated(load);
    }
#endif

    std::size_t cycle() const noexcept { return cycle_; }
    ProgramLoader& program_loader() noexcept { return program_loader_; }
    const ProgramLoader& program_loader() const noexcept { return program_loader_; }

    std::size_t jump_count() const noexcept { return jumps_; }
    std::size_t skipped_cycles() const noexcept { return skipped_; }

    std::size_t execution_skipped_cycles() const noexcept { return execution_skipped_; }

    // An enabled, totally drained execution gap. Every queue must certify
    // its own deadline. No packet, frontend work or external release may run.
    std::size_t fast_forward_execution(std::size_t limit) {
#if FTLPU_DETAILED_DMA
        if (limit < 2 || !chip_.fast_timing() || !program_loader_.execution_active() ||
            !ddr4_.drained() || !chip_.quiet_datapath()) return 0;
        auto n = chip_.icu().quiet_run_edges(ddr4_.quiet_edges(limit));
        if (n < 2) return 0;
        chip_.icu().advance_quiet_run(n);
        chip_.advance_empty_datapath(n);
        ddr4_.advance_quiet(n);
        cycle_ += n;
        skipped_ += n;
        execution_skipped_ += n;
        ++jumps_;
        return n;
#else
        (void)limit;
        return 0;
#endif
    }

    // Only for clients with no external per-edge work. Stop before the first
    // load commit, DDR response, or caller-supplied deadline.
    std::size_t fast_forward_load(std::size_t limit) {
#if FTLPU_DETAILED_DMA
        if (!chip_.fast_timing() || !chip_.icu().quiet_loading()) return 0;
        auto n = program_loader_.quiet_edges(cycle_, limit);
        if (n < 2 || (n = ddr4_.quiet_edges(n)) < 2 || !chip_.quiet_load()) return 0;
        program_loader_.advance_wait(n);
        chip_.advance_quiet_load(n);
        ddr4_.advance_quiet(n);
        cycle_ += n;
        skipped_ += n;
        ++jumps_;
        return n;
#else
        (void)limit;
        return 0;
#endif
    }

    void tick(TspSliceSystem::LogSinks sinks = {})
    {
        using Profile = TspSliceSystem::HostProfile;
        auto& p = chip_.host_profile_;
        Profile::Clock::time_point mark{};
        if (p.enabled) mark = Profile::Clock::now();
        program_loader_.tick(cycle_);
        if (p.enabled) p.loader_ns += Profile::lap(mark);
#if FTLPU_DETAILED_DMA
        if (!sinks.system && !sinks.icu && !sinks.mem && !sinks.vxm && !sinks.mxm && !sinks.sxm &&
            !sinks.capture_mem_trace && chip_.quiet_load()) chip_.advance_quiet_load(1);
        else
#endif
            chip_.tick(sinks);
        if (p.enabled) mark = Profile::Clock::now();
        if (chip_.fast_timing()) ddr4_.tick_events();
        else ddr4_.tick();
        if (p.enabled) p.ddr_ns += Profile::lap(mark);
        ++cycle_;
        program_loader_.observe_completion(cycle_);
        if (p.enabled) p.loader_ns += Profile::lap(mark);
    }

    bool kernel_done() const {return program_loader_.kernel_done();}
    bool can_load_program() const {return program_loader_.can_load_program();}

    // Prepare a standalone direct transport program after the previous task
    // drained. Device and shared DMA/DDR clocks are deliberately preserved.
    void clear_completed_program() {
        if(!can_load_program()) throw std::logic_error("previous program has not drained");
        chip_.reset_program();
        chip_.icu().set_program_loading(false);
        chip_.icu().set_program_issue_enabled(true);
    }

    void reset_execution_state()
    {
        program_loader_.reset();
        chip_.reset_execution_state();
        ddr4_.reset_execution_state();
        jumps_ = skipped_ = execution_skipped_ = 0;
        cycle_ = 0;
    }

private:
    Ddr4Model ddr4_;
    std::array<C2cDmaEngine, hw::kHemispheres> dmas_;
    TspSliceSystem chip_{};
    ProgramLoader program_loader_;
    std::size_t jumps_{}, skipped_{}, execution_skipped_{};
    std::size_t cycle_{0};
};

} // namespace ftlpu
