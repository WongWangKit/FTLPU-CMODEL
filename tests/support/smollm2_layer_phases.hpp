#pragma once

#include "ftlpu/system/tsp_slice_system.hpp"

#include <cstddef>
#include <filesystem>
#include <vector>

namespace ftlpu::test::smollm2_layer {

constexpr std::size_t kPrefillLength = 128;
constexpr std::size_t kHidden = 576;
constexpr std::size_t kIntermediate = 1536;

struct PhaseResult {
    std::vector<float> output;
    std::vector<float> key_cache;
    std::vector<float> value_cache;
    std::size_t cycles{0};
};

// Old synthetic-weight phase functions are archived with their implementations.
// New callers provide weights and quantized KV explicitly to kernels::Native.
} // namespace ftlpu::test::smollm2_layer
