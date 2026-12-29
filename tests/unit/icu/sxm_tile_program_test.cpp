#include "ftlpu/icu/distributed_queue.hpp"

#include <iostream>
#include <stdexcept>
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
    using Queue = DistributedIcuQueue<SxmInstruction, 96, 64, 16, 1, 4, IcuQueueRole::SxmPermute>;
    using TransposeQueue = DistributedIcuQueue<SxmInstruction, 96, 64, 16, 1, 4, IcuQueueRole::SxmTranspose>;
    const auto instruction = SxmInstruction::VectorRotate({0}, {16}, hw::kTileRows-1);

    Queue queue;
    queue.push_sxm_tile_program(IcuSxmTileProgramSchedule {
        4, 2, {3, 2, 1}, {2, 11, 1}, {0, 0, 0},
        IcuInductionTarget::None}, instruction);
    std::vector<std::size_t> issueCycles;
    for (std::size_t cycle = 0; cycle <= 19; ++cycle) {
        if (const auto issued = queue.tick()) {
            require(issued->opcode == SxmOpcode::VectorRotate
                    && issued->shift_distance == instruction.shift_distance
                    && issued->src_streams == instruction.src_streams
                    && issued->dst_streams == instruction.dst_streams,
                "SXM schedule changed the vector rotation");
            require(queue.last_trace().action == IcuQueueAction::FunctionalIssue,
                "SXM schedule did not issue a native word");
            issueCycles.push_back(cycle);
        }
    }
    require(issueCycles == std::vector<std::size_t> {
                4, 6, 8, 15, 17, 19},
        "SXM_TILE_PROGRAM emitted at incorrect cycles");
    require(queue.done(), "SXM_TILE_PROGRAM queue did not complete");

    TransposeQueue transpose;
    const auto local = SxmInstruction::LocalTranspose({16}, {4});
    transpose.push_instruction(local);
    transpose.push_repeat({2, hw::kLanesPerTile, 0});
    issueCycles.clear();
    for (std::size_t t=0; t<=2*hw::kLanesPerTile; ++t) {
        if (const auto op = transpose.tick()) {
            require(op->opcode == local.opcode && op->src_streams == local.src_streams,
                    "unexpected T queue instruction");
            issueCycles.push_back(t);
        }
    }
    require(issueCycles == std::vector<std::size_t>{0,hw::kLanesPerTile,2*hw::kLanesPerTile}
        && transpose.done(), "native transpose repeat timing");

    // Read two words from the physical image. The second must issue on
    // the cycle after the last rotation, including with a zero inter-op gap.
    for (unsigned ii : {1u, 3u}) {
        const auto rotate = SxmInstruction::VectorRotate({0}, {16}, 2);
        Queue packed;
        constexpr unsigned period = 17;
        auto word = isa::encode_sxm_loop(rotate, {4, ii, 3, period, 4, 3});
        packed.append_program(word);
        packed.push_instruction(instruction);
        require(packed.imem_occupancy() == 2, "SXM loop was expanded at install");
        const unsigned next = 2*period + 3*ii + 1;
        for (unsigned t = 0; t <= next; ++t) {
            const auto op = packed.tick();
            const unsigned offset = t % period;
            const bool scheduled = t == next || (offset % ii == 0 && offset / ii < 4);
            require(bool(op) == scheduled, "SXM loop issue cycle");
            if (!op) continue;
            const auto shift = t == next ? instruction.shift_distance : (2+3*(offset/ii))%4;
            require(op->shift_distance == shift && op->src_streams == rotate.src_streams &&
                    op->dst_streams == rotate.dst_streams, "SXM modulo or outer reset");
        }
        require(packed.done(), "SXM loop did not retire");
        word.lanes[2] &= 0xffff0000u;
        Queue malformed;
        malformed.append_program(word);
        bool rejected = false;
        try { (void)malformed.tick(); } catch (const StaticScheduleError&) { rejected = true; }
        require(rejected, "invalid SXM outer period accepted");
    }

    // Validate imported i-MEM words even when the host builder is bypassed.
    for (auto header : {0u, 8u, 12u, 16u}) {
        Queue invalid;
        invalid.append_program(isa::SxmImemWord{{header, 0, 0}});
        bool rejected = false;
        try { (void)invalid.tick(); } catch (const StaticScheduleError&) { rejected = true; }
        require(rejected, "P accepted an old packet or a T instruction");
    }
    TransposeQueue wrong;
    bool rejected = false;
    try { wrong.push_instruction(instruction); }
    catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, "T accepted a P instruction");

    std::cout << "icu_sxm_tile_program_test passed\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << "icu_sxm_tile_program_test failed: "
              << error.what() << '\n';
    return 1;
}
