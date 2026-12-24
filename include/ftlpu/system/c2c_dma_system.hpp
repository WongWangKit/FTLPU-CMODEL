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
        ProgramLoadConfig program_load = {})
        : ddr4_(ddr4_config)
        , dmas_ {
            C2cDmaEngine(ddr4_, dma_fifo_depth_vectors,
                hardware.c2c_streams_per_direction),
            C2cDmaEngine(ddr4_, dma_fifo_depth_vectors,
                hardware.c2c_streams_per_direction,hw::kC2cStreamsPerDirection)}
        , chip_(hardware)
        , program_loader_(ddr4_, chip_.icu(), dma_fifo_depth_vectors, program_load)
    {
        program_loader_.set_drain_checker([this]{return chip_.can_load_program();});
        program_loader_.set_program_reset([this]{chip_.reset_program();});
        for (std::size_t index = 0; index < hw::kHemispheres; ++index) {
            const auto hemisphere = static_cast<Hemisphere>(index);
            chip_.attach_c2c_dma(hemisphere, dmas_[index]);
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
           mem.imem_occupancy()+words>InstructionControlUnit::MemIcu::imem_depth ||
           rx.imem_occupancy()>=InstructionControlUnit::C2cRxIcu::imem_depth)
            throw std::logic_error("plan requires idle, writable MEM and RX queues with space");
    }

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
        if(row>=depth || w.quota-1>(depth-1-row)/row_step || !dma(h).can_issue())
            throw std::invalid_argument("D extent or descriptor credit");
        auto& icu=chip_.icu();
        const auto sr=AxiProfile::data_sr(w.port);
        const auto q=InstructionControlUnit::mem_queue(h,w.slice,w.bank);
        // A compute HOLD stops the normal MEM PC. Its page-in must run on
        // the separate owned transport queue, or the barrier waits on itself.
        const bool independent=icu.transport_overlap_enabled();
        check_receive_setup(h,q,2,independent);
        const auto pc=(independent ? icu.mem_transport_iq(q) : icu.mem_iq(q)).imem_occupancy();
        auto load=C2cDmaInstruction::Load(address,w.quota,stride,
            std::uint64_t(w.sequence)<<32,w.port);
        load.station=w.slice*7/hw::kMemSliceColumns;
        auto write=MemInstruction::Write(row,StreamId::West(sr));
        auto rx=C2cInstruction::Receive(w.port,h,w.slice,w.bank,true,row,w.quota,row_step,sr);
        (void)C2cIcuPacketCodec::encode(C2cRxIcuInstruction::FromEndpoint(h,rx));
        const auto packet=InstructionControlUnit::encode_mem_synchronized_packet(
            w.quota,sr,w.distance(),row_step,write);
        chip_.mem_array(h).configure_transport_commit(w.generation,w.sequence,w.slice,w.bank,w.quota);
        icu.configure_mem_transport_owner(q,pc,w.generation,w.sequence,independent);
        if (independent) icu.push_mem_transport_synchronized_raw(q,packet);
        else icu.enqueue_mem_synchronized_write(q,write,w.quota,w.distance(),row_step);
        icu.enqueue_c2c(h,rx);
        table.arm(w,cycle_);
        dma(h).issue(load);
    }

    std::size_t cycle() const noexcept { return cycle_; }
    ProgramLoader& program_loader() noexcept { return program_loader_; }
    const ProgramLoader& program_loader() const noexcept { return program_loader_; }

    void tick(TspSliceSystem::LogSinks sinks = {})
    {
        program_loader_.tick(cycle_);
        chip_.tick(sinks);
        ddr4_.tick();
        ++cycle_;
        program_loader_.observe_completion(cycle_);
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
        cycle_ = 0;
    }

private:
    Ddr4Model ddr4_;
    std::array<C2cDmaEngine, hw::kHemispheres> dmas_;
    TspSliceSystem chip_{};
    ProgramLoader program_loader_;
    std::size_t cycle_{0};
};

} // namespace ftlpu
