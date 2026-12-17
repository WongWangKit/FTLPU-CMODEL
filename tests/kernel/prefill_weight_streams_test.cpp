#include "ftlpu/system/c2c_dma_system.hpp"

#include <iostream>
#include <memory>

using namespace ftlpu;

namespace {
constexpr unsigned vectors = 65;
constexpr auto side = Hemisphere::East;
void require(bool valid, const char* message) {
    if (!valid) throw std::runtime_error(message);
}
C2cVector payload(unsigned expert, unsigned i) {
    C2cVector v{};
    for (unsigned t=0;t<hw::kTileRows;++t)
        for (unsigned l=0;l<hw::kLanesPerTile;++l)
            v.payload[t][l]=1+(expert*107+i*13+t*8+l)%253;
    return v;
}
}

int main() try {
    SystemHardwareConfiguration cfg;
    cfg.routing.enabled=true;
    auto system=std::make_unique<C2cDmaSystem>(Ddr4Config{},hw::config::kDmaFifoDepthVectors,cfg);
    auto& weights=system->chip().expert_weights();
    auto& ddr=system->ddr4();
    auto table=make_expert_weight_table(1,{{0,1},{1,1}},
        {{0,vectors,0,16,0,10,AxiProfile::data_sr(0)},
         {8192,vectors,0,16,0,10,AxiProfile::data_sr(0)}});
    for (unsigned e=0;e<2;++e)
        for (unsigned i=0;i<vectors;++i)
            ddr.initialize_vector(e*8192+i*hw::kPhysicalVectorBytes,payload(e,i));
    weights.set_double_buffered(true);
    weights.configure(&table);
    auto step=[&] {
        if (system->cycle()>=2000) {
            auto s=weights.statistics();
            std::cerr<<"table="<<s.table_reads<<" dma="<<s.dma_segments<<" committed="
                     <<s.committed_vectors<<" bytes="<<ddr.read_bytes_transferred()<<'\n';
            throw std::runtime_error("expert page transfer timed out");
        }
        system->tick();
    };
    auto verify=[&](unsigned expert) {
        for (unsigned i=0;i<vectors;++i)
            for (unsigned t=0;t<hw::kTileRows;++t)
                for (unsigned l=0;l<hw::kLanesPerTile;++l)
                    require(system->chip().read_mem_sram_lane_byte(side,16,expert,t,10+i,l)
                        ==payload(expert,i).payload[t][l],"wrong bank, stale data or early release");
    };

    ExpertTaskContext a{}, b{};
    a.identity={1,1,1};
    a.more=true; // another block for the same expert uses the retained page
    b.identity={1,1,3};
    b.expert_id=1;
    weights.start(a);
    while (!weights.ready(a.identity)) step();
    require(weights.statistics().committed_vectors==vectors,"A visible before tile commit");
    verify(0);
    auto t_a=system->cycle();
    weights.prefetch(b);
    weights.release_task(a.identity);
    ++a.identity.task_id;
    a.more=false;
    weights.start(a);
    require(weights.ready(a.identity) && weights.statistics().residency_hits==1,"lost A residency");
    while (weights.statistics().committed_vectors<2*vectors) step();
    verify(0);
    weights.release_task(a.identity);
    weights.start(b);
    while (!weights.ready(b.identity)) step();
    require(weights.buffer_for(b.identity)==1 && weights.statistics().prefetch_hits==1,
            "B prefetch did not switch slots");
    verify(1);
    weights.release_task(b.identity);
    while (!weights.idle()) step();
    require(ddr.read_bytes_transferred()==2*vectors*hw::kPhysicalVectorBytes &&
            weights.statistics().dma_segments==2,"unexpected refetch");
    std::cout<<"expert A_ready="<<t_a<<" released="<<system->cycle()
             <<" committed="<<weights.statistics().committed_vectors
             <<" read_bytes="<<ddr.read_bytes_transferred()<<'\n';
} catch (const std::exception& error) {
    std::cerr<<"expert prefetch failed: "<<error.what()<<'\n';
    return 1;
}
