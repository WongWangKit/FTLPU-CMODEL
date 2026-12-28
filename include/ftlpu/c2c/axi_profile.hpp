#pragma once
#include "ftlpu/core/hardware_params.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <ostream>

namespace ftlpu {
namespace pins = hw::config::axi;
struct AxiProfile {
    static constexpr bool distributed = pins::version == 1;
    static constexpr std::size_t beat = 32, burst = 32, chains = 4;
    static constexpr std::size_t data_ports = 8, peer_ports = 2;
    // lpu_dma_axi_read.sv: both contexts on a D port share ram[128].
    // Pending responses and unread data occupy the same physical slots.
    static constexpr std::size_t data_rx_beats =
        distributed ? 128 : hw::config::kDmaFifoDepthVectors;
    static constexpr std::size_t data_rx_depth(std::size_t legacy_fifo) {
        return legacy_fifo == hw::config::kDmaFifoDepthVectors ? data_rx_beats : legacy_fifo;
    }
    // Compatibility profiles may have more than eight D streams per side.
    static constexpr std::size_t instruction_base = hw::kHemispheres * hw::kC2cStreamsPerDirection;
    static constexpr std::size_t data_sr(std::size_t port) {
        if (port >= data_ports) throw std::out_of_range("D port");
        return pins::data_sr[port];
    }
    static constexpr std::size_t peer_sr(std::size_t port) {
        if (port >= peer_ports) throw std::out_of_range("Peer port");
        return pins::peer_sr[port];
    }
    static constexpr std::size_t length(std::uint64_t addr, std::size_t left,
                                        std::size_t stride, std::size_t limit) {
        if (stride != beat || addr % beat || hw::kPhysicalVectorBytes != beat)
            return left ? 1 : 0;
        return std::min({left, burst, limit, (4096 - (addr & 4095)) / beat});
    }
    static constexpr std::size_t last_use(bool store, std::size_t distance) {
        // Store: round trip + one read stage + T-1. Load includes the
        // registered notification and the MEM commit edge measured at the top.
        return store ? 2 * distance + hw::kTileRows : 1 + distance + hw::kTileRows;
    }
    static constexpr std::uint64_t abi() {
        std::uint64_t hash = pins::version;
        for (auto v : {hw::kTileRows,hw::kLanesPerTile,hw::kMemSliceColumns,hw::kSramDepthRows,
                       hw::kMxmSupercellsPerPlane,hw::kIcuIsaLayoutVersion})
            hash = hash * 65537 + v;
        for (auto v : {pins::mem_records,pins::mxm_records,pins::sxm_records,pins::vxm_records,pins::qctl_targets})
            hash=hash*65537+v;
        for (auto v : pins::data_sr) hash = hash * 37 + v;
        for (auto v : pins::peer_sr) hash = hash * 37 + v;
        // The same target JSON can be built with either timing model.
        // Bind the manifest to resolved fields, including FIFO and service limits.
        for (auto c : pins::profile_hash)
            hash = hash * 37 + static_cast<unsigned char>(c);
        return hash;
    }
};
struct AxiLimits {
    std::size_t read_ids=pins::d_read_outstanding, write_ids=pins::d_write_outstanding;
    std::size_t tx=pins::d_tx_beats, numerator=pins::desc_rate_num, denominator=pins::desc_rate_den;
    unsigned input_bits=256;
    // Physical RID namespace / registered credit boundary for endpoint replay.
    unsigned rid_base{};
    bool registered_credit{};
    void validate() const {
        if (!read_ids || read_ids>48 || rid_base>256-read_ids || !write_ids || write_ids>32 || !tx || tx>64 ||
            !numerator || !denominator || denominator>65536 || numerator>denominator ||
            (input_bits!=256 && input_bits!=512) || numerator*512>denominator*input_bits)
            throw std::invalid_argument("AXI credits or descriptor rate exceeds port width");
    }
};
} // namespace ftlpu
