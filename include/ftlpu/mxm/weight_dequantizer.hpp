#pragma once

#include "ftlpu/core/bf16.hpp"
#include "ftlpu/mxm/native_instruction.hpp"

#include <cstdint>
#include <stdexcept>

namespace ftlpu {

// Legacy compiler metadata only. A scale is parameter data, not a native
// dequant word. The caller must arrange the matching parameter load.
enum class MxmWeightInputMode {
    Int8DequantBf16 = 0,
    Direct16 = 1,
    Fp8DequantBf16 = 2,
};

struct MxmDequantInstruction {
    std::uint16_t scale_bf16{Bf16::from_float(1.0f).bits()};

    static MxmDequantInstruction Scale(float scale)
    {
        return MxmDequantInstruction {Bf16::from_float(scale).bits()};
    }

    static constexpr MxmDequantInstruction ScaleBits(
        std::uint16_t scale_bf16) noexcept
    {
        return MxmDequantInstruction {scale_bf16};
    }

    float scale() const noexcept
    {
        return Bf16::from_bits(scale_bf16).to_float();
    }
};

enum class MxmDataFormat : std::uint8_t { Float16 = 0, BFloat16 = 1 };

// Translate only a format selection, never the old instruction or its timing.
// Legacy Direct16 (1) collides with native FP4 (1); require the payload type.
inline rtl::DequantInstruction mxm_dequant_selector(
    MxmWeightInputMode mode, MxmDataFormat payload, bool parameter_buffer)
{
    if (payload != MxmDataFormat::BFloat16)
        throw std::invalid_argument("native MXM requires BF16 weights after dequant");
    rtl::WeightFormat format;
    switch (mode) {
    case MxmWeightInputMode::Int8DequantBf16: format = rtl::WeightFormat::Int8; break;
    case MxmWeightInputMode::Fp8DequantBf16: format = rtl::WeightFormat::Fp8E4M3Fn; break;
    case MxmWeightInputMode::Direct16: format = rtl::WeightFormat::Bf16Direct; break;
    default: throw std::invalid_argument("unknown MXM weight mode");
    }
    const rtl::DequantInstruction selection{format, parameter_buffer};
    (void)selection.encode(); // Native restrictions, including direct + bank 1.
    return selection;
}

} // namespace ftlpu
