#pragma once

#include "ftlpu/c2c/c2c.hpp"
#include "ftlpu/system/c2c_dma_system.hpp"

#include <array>
#include <cstddef>
#include <stdexcept>

namespace ftlpu {

class DualChipC2cSystem {
public:
    // A common configuration, not a shared memory: both chips retain
    // independent DDR pages, credits, service calendars and counters.
    explicit DualChipC2cSystem(C2cLinkConfig link_config = {}, Ddr4Config ddr = {})
        : chips_{C2cDmaSystem(ddr), C2cDmaSystem(ddr)}
        , chip_0_to_1_{C2cLink(link_config),C2cLink(link_config),C2cLink(link_config),C2cLink(link_config)}
        , chip_1_to_0_{C2cLink(link_config),C2cLink(link_config),C2cLink(link_config),C2cLink(link_config)}
    {
        for(unsigned h=0;h<2;++h) for(unsigned p=0;p<2;++p) {
            auto& out=chip_0_to_1_[2*p+h];
            auto& in=chip_1_to_0_[2*p+1-h];
            chip(0).attach_c2c(static_cast<Hemisphere>(h),out,in,p);
            chip(1).attach_c2c(static_cast<Hemisphere>(1-h),in,out,p);
        }
    }

    C2cDmaSystem& system(std::size_t index) {return chips_.at(index);}
    TspSliceSystem& chip(std::size_t index) { return chips_.at(index).chip(); }
    const TspSliceSystem& chip(std::size_t index) const
    {
        return chips_.at(index).chip();
    }

    C2cLink& link_0_to_1(Hemisphere source,std::size_t port=0)
    {
        return chip_0_to_1_.at(2*port+hemisphere_index(source));
    }
    C2cLink& link_1_to_0(Hemisphere source,std::size_t port=0)
    {
        return chip_1_to_0_.at(2*port+hemisphere_index(source));
    }
    C2cLink& link_0_to_1() noexcept
    {
        return link_0_to_1(Hemisphere::East);
    }
    C2cLink& link_1_to_0() noexcept
    {
        return link_1_to_0(Hemisphere::West);
    }

    // Compatibility is an explicit schedule: native P -> reserved MEM row
    // -> ordinary westbound Read. It is not a second link/router.
    struct Relay {
        unsigned logical_lane,port,output_sr;
        Hemisphere destination;
        std::size_t slice,bank,row;
    };
    void enqueue_relay(std::size_t receiver,const Relay& r) {
        auto& target=chip(receiver);
        if(receiver>1 || hemisphere_index(r.destination)>1 || r.logical_lane>=hw::kC2cStreamsPerDirection ||
           r.port>=2 || r.output_sr>=hw::kStreamsPerDirection ||
           r.slice>=hw::kMemSliceColumns || r.bank>=hw::kMemBanksPerSlice ||
           r.row>=target.hardware_configuration().sram_depth_rows ||
           r.slice/hw::kMemSlicesPerGroup+1>=hw::kMemEastBoundaryStreamRegisterColumn)
            throw std::invalid_argument("invalid Peer staging plan");
        const auto sr=AxiProfile::peer_sr(r.port);
        auto& icu=target.icu();
        const auto q=InstructionControlUnit::mem_queue(r.destination,r.slice,r.bank);
        system(receiver).check_receive_setup(r.destination,q,5);
        if(icu.mem_iq(q).imem_occupancy() || !target.mem_array(r.destination).routing_bank_available(r.slice,r.bank))
            throw std::logic_error("Peer staging bank unavailable");
        const auto d=hw::kMemEastBoundaryStreamRegisterColumn-(r.slice/hw::kMemSlicesPerGroup+1);
        icu.enqueue_c2c_receive(r.destination,r.port,r.destination,r.slice,r.bank,true,r.row,1,1,sr);
        icu.enqueue_control(IcuLocation::Mem(r.destination,r.slice,r.bank),IcuControlInstruction::Sync());
        if(d>1) icu.enqueue_mem_nop(q,d-1);
        icu.enqueue_mem(q,MemInstruction::Write(r.row,StreamId::West(sr)));
        icu.enqueue_mem_nop(q,hw::kTileRows);
        icu.enqueue_mem(q,MemInstruction::Read(r.row,StreamId::West(r.output_sr)));
    }

    std::size_t cycle() const noexcept { return cycle_; }

    void tick()
    {
        chips_[0].tick(TspSliceSystem::LogSinks {});
        chips_[1].tick(TspSliceSystem::LogSinks {});
        for (auto& link : chip_0_to_1_) link.tick();
        for (auto& link : chip_1_to_0_) link.tick();
        ++cycle_;
    }

    void reset_execution_state()
    {
        chips_[0].reset_execution_state();
        chips_[1].reset_execution_state();
        for (auto& link : chip_0_to_1_) link.reset();
        for (auto& link : chip_1_to_0_) link.reset();
        cycle_ = 0;
    }

private:
    std::array<C2cDmaSystem,2> chips_;
    std::array<C2cLink,4> chip_0_to_1_,chip_1_to_0_;
    std::size_t cycle_{0};
};

} // namespace ftlpu
