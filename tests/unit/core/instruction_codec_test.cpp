#include "ftlpu/core/instruction_codec.hpp"
#include "ftlpu/vxm/program.hpp"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

bool same_mem(const ftlpu::MemInstruction& lhs, const ftlpu::MemInstruction& rhs)
{
    return lhs.opcode == rhs.opcode
        && lhs.address == rhs.address
        && lhs.stream == rhs.stream
        && lhs.map_stream == rhs.map_stream
        && lhs.preserve_stream == rhs.preserve_stream;
}

bool require(bool condition, const std::string& message)
{
    if (!condition) {
        std::cerr << message << '\n';
        return false;
    }
    return true;
}

template <typename Fn>
bool require_throws(Fn fn, const std::string& message)
{
    try {
        fn();
    } catch (const std::exception&) {
        return true;
    }

    std::cerr << message << '\n';
    return false;
}

bool verify_mem_codec()
{
    const ftlpu::MemInstruction instructions[] {
        ftlpu::MemInstruction::Read(
            ftlpu::hw::kSramDepthRows / 2, 45),
        ftlpu::MemInstruction::Write(ftlpu::hw::kSramDepthRows - 1, 63),
        ftlpu::MemInstruction::WriteTap(123, 34),
        ftlpu::MemInstruction::Gather(7, 55),
        ftlpu::MemInstruction::Scatter(36, 12),
    };

    for (const auto& instruction : instructions) {
        const auto encoded = ftlpu::isa::encode_mem_instruction(instruction);
        const auto decoded = ftlpu::isa::decode_mem_instruction(encoded);
        if (!require(same_mem(instruction, decoded), "MEM instruction codec round-trip failed")) {
            return false;
        }
    }

    if (!require_throws(
        [] {
            ftlpu::isa::encode_mem_instruction(
                ftlpu::MemInstruction::Read(
                    ftlpu::hw::kSramDepthRows, 0));
        },
        "MEM codec should reject row addresses outside the configured bank")) {
        return false;
    }
    return require_throws(
        [] {
            const auto reserved_address_bit =
                static_cast<std::uint64_t>(ftlpu::hw::kSramDepthRows) << 15;
            static_cast<void>(ftlpu::isa::decode_mem_instruction(
                reserved_address_bit));
        },
        "MEM codec should reject address bits above the modeled row depth");
}

bool verify_vxm_codec()
{
    ftlpu::VxmCommand log;
    auto& config = log.resident.config;
    config.global.chain = 1;
    config.active = {true, true, true, true};
    config.words[3] = 0x26;
    const ftlpu::VxmProgram program{{{2, log, false}}};
    const auto image = ftlpu::encode_vxm_program_image(program);
    const auto [decoded, rows] = ftlpu::decode_vxm_program_image(image);
    if (!require(rows == 1 && ftlpu::encode_vxm_program_image(decoded) == image,
                 "native VXM Log roundtrip failed"))
        return false;
    config.words[3] = 0x27;
    return require_throws([&] { ftlpu::validate_vxm_command(log); },
                   "VXM codec accepted noncanonical Log");
}

bool verify_icu_command_codec()
{
    const auto nop = ftlpu::isa::encode_icu_nop(1234);
    if (!require(ftlpu::isa::decode_icu_command_opcode(nop) == ftlpu::isa::IcuCommandOpcode::Nop, "ICU NOP opcode decode failed")) {
        return false;
    }
    if (!require(ftlpu::isa::decode_icu_nop_cycles(nop) == 1234, "ICU NOP cycle decode failed")) {
        return false;
    }

    const auto repeat = ftlpu::IcuRepeat {7, 3, -16};
    const auto decoded = ftlpu::isa::decode_icu_repeat(ftlpu::isa::encode_icu_repeat(repeat));
    if (!require(
            decoded.count == repeat.count
                && decoded.interval == repeat.interval
                && decoded.address_stride == repeat.address_stride,
            "ICU Repeat codec round-trip failed")) {
        return false;
    }

    return require_throws(
        [] {
            ftlpu::isa::encode_icu_repeat(ftlpu::IcuRepeat {1, 1, 2048});
        },
        "ICU Repeat codec should reject strides wider than signed 12 bits");
}

bool verify_sxm_codec()
{
    using namespace ftlpu;
    for (auto planes : {1u, 2u}) {
        for (const auto& op : {SxmInstruction::LocalTranspose({0},{32},planes),
                               SxmInstruction::VectorRotate({32},{4},hw::kTileRows-1,planes)}) {
            const auto raw = isa::encode_sxm_instruction(op);
            const auto decoded = isa::decode_sxm_instruction(raw);
            if (!require(decoded.opcode == op.opcode && decoded.src_streams == op.src_streams
                    && decoded.dst_streams == op.dst_streams && decoded.shift_distance == op.shift_distance,
                    "SXM stream codec round-trip failed")) return false;
        }
    }
    return require_throws([] { (void)isa::decode_sxm_instruction({{2u, 0u}}); },
        "SXM codec accepted reserved opcode 2");
}

} // namespace

int main()
try
{
    if (!verify_mem_codec()) {
        return 1;
    }
    if (!verify_vxm_codec()) {
        return 1;
    }
    if (!verify_icu_command_codec()) {
        return 1;
    }
    if (!verify_sxm_codec()) {
        return 1;
    }
    return 0;
}
catch (const std::exception& ex) {
    std::cerr << "instruction_codec_test failed: " << ex.what() << '\n';
    return 1;
}
