#include "ftlpu/c2c/ddr4.hpp"
#include "ftlpu/c2c/link.hpp"
#include "ftlpu/icu/distributed_queue.hpp"

#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
void require(bool condition, const char* message)
{
    if (!condition) throw std::runtime_error(message);
}
}

int main() try
{
    using namespace ftlpu;
    C2cVector vector;
    vector.vector_tag=91;
    for (std::size_t i=0;i<hw::kPhysicalVectorBytes;++i)
        vector.payload[i/hw::kLanesPerTile][i%hw::kLanesPerTile]=static_cast<std::uint8_t>(i+1);
    constexpr auto beatBytes = hw::kC2cBytesPerStreamPerCycle;
    const C2cLinkConfig linkConfig{beatBytes,0,1};
    C2cLink link(linkConfig);
    link.send(vector);
    const auto beats=(hw::kPhysicalVectorBytes+beatBytes-1)/beatBytes;
    for (std::size_t i=0;i<beats;++i) {
        link.tick();
        require(link.receive_ready()==(i+1==beats),"C2C exposed a partially assembled vector");
        require(!link.can_send(),"C2C released credit before the whole vector was consumed");
    }
    const auto received=link.pop_received();
    require(received.payload==vector.payload && received.vector_tag==91, "C2C reassembly failed");
    for (std::size_t t=0;t<linkConfig.credit_latency_cycles;++t) {
        require(!link.can_send(),"C2C returned credit before its registered edge");
        link.tick();
    }
    require(link.can_send(),"C2C credit return failed");
    Ddr4Config config;
    // Isolate serialization from open-row and refresh timing. Real BANKED
    // timing is checked by the burst and DDR bank tests.
#if FTLPU_DETAILED_DMA
    config.ideal=true;
#else
    config.bank_timing=false;
#endif
    config.beat_bytes=beatBytes;config.read_latency_cycles=0;config.write_latency_cycles=0;
    config.read_latency_jitter_cycles=0;config.write_latency_jitter_cycles=0;
    config.transfer_channels=1;
    config.peak_bandwidth_bytes_per_second=config.lpu_clock_hz*beatBytes;
    Ddr4Model ddr(config);
    ddr.initialize_vector(0x1000,vector);
    const auto request=ddr.request_read(0x1000);
    for (std::size_t i=0;i<beats;++i) {
        ddr.tick();
        require(ddr.read_completion_ready(request)==(i+1==beats),"DDR completed a partial vector");
        require(ddr.read_bytes_transferred()==std::min<std::size_t>((i+1)*beatBytes,hw::kPhysicalVectorBytes),
            "DDR byte accounting used link beats as logical vectors");
    }
    require(ddr.pop_read_completion(request).vector.payload==vector.payload,"DDR read lost upper vector lanes");
    // Multiple pending requests share a physical lane rather than creating
    // extra link bandwidth. Other lanes retain independent DDR capacity.
    config.transfer_channels=2;
    config.peak_bandwidth_bytes_per_second=config.lpu_clock_hz*2*beatBytes;
    Ddr4Model concurrent(config);
    concurrent.initialize_vector(0x1000,vector);
    concurrent.initialize_vector(0x1100,vector);
    const auto first=concurrent.request_read(0x1000,0);
    auto second = config.bank_timing ? Ddr4Model::RequestId{} : concurrent.request_read(0x1100,0);
    if (config.bank_timing)
        require(!concurrent.can_accept_request(0),"same address lane accepted two AR in one tick");
    for (std::size_t i=0;i<2*beats;++i) {
        const auto before=concurrent.read_bytes_transferred();
        concurrent.tick();
        if (i==0 && config.bank_timing)
            second=concurrent.request_read(0x1100,0);
        require(concurrent.read_bytes_transferred()-before<=beatBytes,
            "pending requests multiplied one C2C lane's beat bandwidth");
        if (i+1<2*beats)
            require(!(concurrent.read_completion_ready(first)&&concurrent.read_completion_ready(second)),
                "two vectors on one C2C lane completed faster than physical link bandwidth");
    }
    require(concurrent.read_completion_ready(first)&&concurrent.read_completion_ready(second),
        "per-lane transport arbitration did not complete both requests");
    Ddr4Model independent(config);
    independent.initialize_vector(0x1000,vector);
    independent.initialize_vector(0x1100,vector);
    const auto left=independent.request_read(0x1000,0);
    const auto right=independent.request_read(0x1100,2);
    for (std::size_t i=0;i<beats;++i) independent.tick();
    require(independent.read_completion_ready(left)&&independent.read_completion_ready(right)
        && independent.read_bytes_transferred()==2*hw::kPhysicalVectorBytes,
        "per-lane arbitration unnecessarily serialized independent C2C lanes");
    std::cout << "wide_transport_codec_test passed: lanes=" << hw::kPhysicalVectorBytes
        << " c2c_beats=" << beats << '\n';
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';return 1;
}
