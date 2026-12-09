// Historical pre-native schedule; excluded from current CMake targets.
// Current whole-chip coverage: native_mxm_test.cpp / native_vxm_test.cpp.
#include "ftlpu/mxm/control_slice.hpp"

#include <cstdint>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>

namespace {

ftlpu::MxmControlSlice::WeightInput row_input(std::size_t tile, std::size_t supercell_column)
{
    ftlpu::MxmControlSlice::WeightInput input{};
    const auto base = static_cast<std::uint8_t>((tile * 20 + supercell_column) & 0xff);
    for (std::size_t lane = 0; lane < ftlpu::hw::kLanesPerTile; ++lane) {
        for (std::size_t stream = 0; stream < ftlpu::hw::kMxmSupercellColumns; ++stream) {
            input[lane][stream] = ftlpu::MxmArray::Supercell::InputWord {
                ftlpu::Fp16::from_float(
                    static_cast<float>(base + lane + stream)).bits(),
                stream + 1 == ftlpu::hw::kMxmSupercellColumns,
            };
        }
    }
    return input;
}

} // namespace

int main(int argc, char** argv)
{
    const std::string log_path = argc > 1 ? argv[1] : "mxm_control_trace.log";
    std::ofstream log(log_path);
    if (!log) {
        std::cerr << "failed to open log file: " << log_path << '\n';
        return 1;
    }

    auto array = std::make_unique<ftlpu::MxmArray>();
    ftlpu::MxmControlSlice control(*array);
    constexpr std::size_t kBuffer = 0;

    for (std::size_t column = 0; column < ftlpu::hw::kMxmSupercellsPerPlane; ++column) {
        control.issue_south(
            ftlpu::MxmControlInstruction::IWDirect16(kBuffer));
    }
    auto provider = [&control](std::size_t tile) {
        const auto token = control.cycle() - tile;
        const auto target_column = ftlpu::hw::kMxmSupercellsPerPlane - 1 - token;
        return row_input(tile, target_column);
    };
    for (std::size_t cycle = 0; cycle < 2 * ftlpu::hw::kMxmSupercellsPerPlane - 1; ++cycle) {
        control.tick(log, provider);
    }

    std::cout << "wrote MXM control trace log: " << log_path << '\n';
    return 0;
}
