#include "ftlpu/system/icu.hpp"
#include <memory>

#include <iostream>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

void require(bool condition, const char* message)
{
    if (!condition) throw std::runtime_error(message);
}

} // namespace

int main()
try {
    using namespace ftlpu;
    auto icu = std::make_unique<InstructionControlUnit>();

    const IcuMemStreamNdSchedule schedule {
        3,
        3,
        {3, 2, 2},
        {2, 8, 20},
        {1, 16, 64},
    };
    auto& queue = icu->mem_iq(0);
    icu->enqueue_mem_stream_nd(0, schedule, MemInstruction::Read(100, 0));
    icu->enqueue_mem_stream_nd(0, IcuMemStreamNdSchedule {
        4, 1, {3, 1, 1}, {4, 1, 1}, {1, 0, 0}},
        MemInstruction::Read(200, 1));
    require(queue.raw_macro_mode(), "MEM schedule must use the packed program");
    require(icu->prime_raw_macro_frontends() > 0 && queue.imem_occupancy() > 1,
        "MEM schedule bypassed the physical macro decoder");

    std::vector<std::pair<std::size_t, std::size_t>> issues;
    for (std::size_t cycle = 0; cycle < 36; ++cycle) {
        if (const auto instruction = queue.tick())
            issues.emplace_back(cycle, instruction->address);
    }
    require(issues == std::vector<std::pair<std::size_t, std::size_t>> {
        {3, 100}, {4, 200}, {5, 101}, {7, 102}, {8, 201},
        {11, 116}, {12, 202}, {13, 117}, {15, 118},
        {23, 164}, {25, 165}, {27, 166}, {31, 180},
        {33, 181}, {35, 182}},
        "MEM_STREAM_ND emitted incorrect cycles or addresses");
    require(queue.done(), "MEM_STREAM_ND queue did not complete");

    require(queue.macro_decoder_statistics().decoded_contexts == 3,
        "3D launch should produce two planes and the interleaved read");
    InstructionControlUnit::MemIcu invalid;
    auto bad = schedule;
    bad.operand_strides[2] = -101;
    bool rejected = false;
    try { invalid.push_mem_stream_nd(bad, MemInstruction::Read(100, 0)); }
    catch (const std::out_of_range&) { rejected = true; }
    require(rejected && invalid.done(), "invalid plane partially installed a program");
    std::cout << "icu_mem_stream_nd_test passed\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << "icu_mem_stream_nd_test failed: " << error.what() << '\n';
    return 1;
}
