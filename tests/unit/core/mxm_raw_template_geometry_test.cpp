#include "ftlpu/core/instruction_codec.hpp"
#include <iostream>
#include <stdexcept>

int main() try {
    using namespace ftlpu;
    using Wire = isa::MxmMacroWireLayout;
    if constexpr (hw::kLanesPerTile <= 8) {
        if (Wire::kWsTemplateBits != 16 || Wire::kComputeTemplateBits != 49 ||
            Wire::kIsTemplateBits != 29 || Wire::kLoadOperandBits != 2 ||
            Wire::kComputeOperandBits != 13)
            throw std::runtime_error("legacy MXM packet width changed");
    }
    if constexpr (hw::kMxmSupportsWsVector) {
        const auto stream = hw::kLanesPerTile > 8 ? 16u : 0u;
        for (std::size_t lane = 0; lane < hw::kLanesPerTile; ++lane) {
            const auto iw = MxmControlInstruction::IWColumn(
                0, 0, lane, MxmWeightInputMode::Direct16, stream);
            const auto raw = isa::pack_mxm_load_template(isa::encode_mxm_instruction(iw));
            if ((raw >> Wire::load_template_bits(raw)) != 0)
                throw std::runtime_error("direct16 IW template overflow");
            const auto out = isa::decode_mxm_instruction(isa::unpack_mxm_load_template(raw));
            if (out.weight_inner_column != lane || out.weight_stream_base != stream ||
                out.weight_input_mode != iw.weight_input_mode || out.weight_load_mode != iw.weight_load_mode)
                throw std::runtime_error("MXM template lost a lane, stream or mode");
        }
    }
    std::cout << "lanes=" << hw::kLanesPerTile << " layout=" << hw::kIcuIsaLayoutVersion
              << " WS_bits=" << Wire::kWsTemplateBits << " PASS\n";
    return 0;
} catch (const std::exception& ex) {
    std::cerr << ex.what() << '\n';
    return 1;
}
