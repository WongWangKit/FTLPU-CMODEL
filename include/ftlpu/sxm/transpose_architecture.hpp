#pragma once
#include "ftlpu/core/hardware_config.hpp"
#include <stdexcept>
#include <string_view>
namespace ftlpu {
enum class SxmTransposeArchitecture { MemBuffered, LocalBlocks, WideStreaming, Fifo };

inline constexpr auto kDefaultSxmArchitecture = hw::config::kSxmUseFifo
    ? SxmTransposeArchitecture::Fifo : SxmTransposeArchitecture::MemBuffered;

inline SxmTransposeArchitecture sxm_architecture_from_name(const char* name) {
    if (!name) return kDefaultSxmArchitecture;
    const std::string_view value(name);
    if (value == "mem-buffered") return SxmTransposeArchitecture::MemBuffered;
    if (value == "fifo" || value == "wide") return SxmTransposeArchitecture::Fifo;
    throw std::invalid_argument("SXM architecture must be mem-buffered or fifo");
}
} // namespace ftlpu
