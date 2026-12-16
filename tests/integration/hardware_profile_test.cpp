#include "ftlpu/system/tsp_slice_system.hpp"

#include <iostream>
#include <memory>
#include <stdexcept>

namespace {
void require(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}
}

int main() try {
    using namespace ftlpu;
    auto system = std::make_unique<TspSliceSystem>();
    for (std::size_t i = 0; i < hw::kMxmCount; ++i)
        (void)system->mxm_unit(i);
    bool rejected = false;
    try { (void)system->mxm_unit(hw::kMxmCount); }
    catch (const std::out_of_range&) { rejected = true; }
    require(rejected, "physical MXM array is not bounded by the target");
    rtl::Accumulator acc;
    std::vector<std::uint32_t> values(hw::kLanesPerTile,0x3f800000);
    const auto row=hw::kMxmAccumulatorRows-1;
    acc.initialize(row,values);
    for(unsigned cycle=0;cycle<7;++cycle) {
        std::optional<rtl::Accumulator::Request> request;
        if(cycle==0)request=rtl::Accumulator::Request{{rtl::BackendOperation::AccStore,std::uint16_t(row),false},7};
        std::optional<std::vector<rtl::Value>> partial;
        if(cycle==3)partial=std::vector<rtl::Value>(hw::kLanesPerTile,rtl::Value{0x3f800000,7});
        require(!acc.tick(request,partial).fault,"native last-row accumulation fault");
    }
    for(auto value:acc.memory(row))require(value==0x40000000,"last ACC row accumulation failed");
    rejected=false;
    try{acc.initialize(row+1,values);}catch(const std::out_of_range&){rejected=true;}
    require(rejected,"ACC overflow was not rejected");
    Sram bank;
    bank.set_byte(hw::kSramDepthRows-1, hw::kSramRowBytes-1, 0xa5);
    require(bank.byte(hw::kSramDepthRows-1, hw::kSramRowBytes-1) == 0xa5,
        "last SRAM byte roundtrip failed");
    rejected = false;
    try { bank.set_byte(hw::kSramDepthRows, 0, 0); }
    catch (const std::out_of_range&) { rejected = true; }
    require(rejected, "SRAM overflow was not rejected");
    std::cout << "hardware_profile_test passed: lanes=" << hw::kPhysicalVectorBytes
        << " physical_mxms=" << hw::kMxmCount
        << " mem_bytes=" << hw::kPublicTotalSramBytes
        << " acc_bytes_per_mxm=" << hw::kMxmAccumulatorBytes
        << " c2c_beat_bytes=" << hw::kC2cBytesPerStreamPerCycle << '\n';
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
