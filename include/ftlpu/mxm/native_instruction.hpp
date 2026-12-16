#pragma once
#include "ftlpu/core/port_config.hpp"

namespace ftlpu::rtl {
struct ComputeInstruction {
  std::uint8_t activation_stream = 0;
  bool weight_buffer = false;
  std::uint8_t encode() const {
    if (activation_stream >= 64)
      throw std::invalid_argument("stream");
    return (activation_stream << 1) | weight_buffer;
  }
  static ComputeInstruction decode(std::uint8_t v) {
    if (v & 0x80)
      throw std::invalid_argument("compute word");
    return {std::uint8_t(v >> 1), bool(v & 1)};
  }
};
struct LoadInstruction {
  bool weight_buffer = false, column = false;
  std::uint8_t encode() const { return (weight_buffer << 1) | column; }
  static LoadInstruction decode(std::uint8_t v) {
    if (v > 3)
      throw std::invalid_argument("load word");
    return {bool(v & 2), bool(v & 1)};
  }
};
enum class WeightFormat : std::uint8_t { Int8, Fp4E2M1, Fp8E4M3Fn, Bf16Direct };
enum class WeightScaleMode : std::uint8_t { Bf16, Fp32, Ue8m0, NvFp4 };
enum class WeightZeroMode : std::uint8_t { Implicit, Int8, Reserved2, Reserved3 };

struct ParamLoadInstruction {
  WeightScaleMode scale_mode = WeightScaleMode::Bf16;
  WeightZeroMode zero_mode = WeightZeroMode::Implicit;
  bool parameter_buffer = false;
  static constexpr unsigned bits = 5;
  std::uint8_t encode() const {
    if (unsigned(scale_mode) > 3 || unsigned(zero_mode) > 3)
      throw std::invalid_argument("parameter load word");
    return (unsigned(zero_mode) << 3) | (unsigned(scale_mode) << 1) |
           parameter_buffer;
  }
  static ParamLoadInstruction decode(std::uint8_t word) {
    if (word >= (1u << bits))
      throw std::invalid_argument("parameter load word");
    return {WeightScaleMode((word >> 1) & 3), WeightZeroMode(word >> 3),
            bool(word & 1)};
  }
};

struct DequantInstruction {
  WeightFormat format = WeightFormat::Int8;
  bool parameter_buffer = false;
  static constexpr unsigned bits = 3;
  std::uint8_t encode() const {
    if (unsigned(format) > 3 || (format == WeightFormat::Bf16Direct && parameter_buffer))
      throw std::invalid_argument("dequant word");
    return (unsigned(format) << 1) | parameter_buffer;
  }
  static DequantInstruction decode(std::uint8_t word) {
    if (word >= 7)
      throw std::invalid_argument("dequant word");
    return {WeightFormat(word >> 1), bool(word & 1)};
  }
};

enum class BackendOperation : std::uint8_t {
  DirectOut,
  Store,
  AccStore,
  AccOut
};
struct BackendInstruction {
  BackendOperation operation = BackendOperation::DirectOut;
  std::uint16_t address = 0;
  bool bf16 = false;
  std::uint32_t encode(const Config &c) const {
    if (address >= c.accumulator_depth || unsigned(operation) > 3 ||
        (bf16 && (operation == BackendOperation::Store ||
                  operation == BackendOperation::AccStore)))
      throw std::invalid_argument("backend word");
    return unsigned(operation) | (std::uint32_t(address) << 2) |
           (std::uint32_t(bf16) << (c.address_bits() + 2));
  }
  static BackendInstruction decode(std::uint32_t word, const Config &c) {
    const unsigned b = c.address_bits();
    if (word >> (b + 3))
      throw std::invalid_argument("backend reserved bits");
    BackendInstruction r{BackendOperation(word & 3),
                         std::uint16_t((word >> 2) & ((1u << b) - 1)),
                         bool((word >> (b + 2)) & 1)};
    r.encode(c);
    return r;
  }
};
} // namespace ftlpu::rtl
