#pragma once

#include "ftlpu/core/hardware_params.hpp"
#if FTLPU_DETAILED_DMA
#include "ftlpu/c2c/axi_profile.hpp"
#endif

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace ftlpu {

// DDR command scheduler ported from dma_hz 79b7838, independent of the
// distributed LPU32 AXI endpoint. Times are registered consumer edges.
struct DdrBankTiming {
    static constexpr std::size_t channels = 2;
    static constexpr std::size_t banks = 16;
    static constexpr std::size_t row_bytes = 8192;
    static constexpr std::size_t stripe_bytes = 256;
    static constexpr std::size_t data_ports = hw::kHemispheres * hw::kC2cStreamsPerDirection;
#if FTLPU_DETAILED_DMA
    static_assert(AxiProfile::distributed && hw::kPhysicalVectorBytes == AxiProfile::beat);
    static_assert(pins::ddr_banks == banks && pins::row_bytes == row_bytes);
    static constexpr std::size_t ports = data_ports + AxiProfile::chains;
#else
    static constexpr std::size_t ports = data_ports;
#endif
    static constexpr std::size_t no_port = ports;

    struct Address {
        std::size_t channel, bank;
        std::uint64_t row;
        std::size_t remaining;
        std::size_t key() const { return bank * channels + channel; }
    };

    static constexpr Address decode(std::uint64_t address) {
        const auto offset = address % stripe_bytes;
        const auto stripe = address / stripe_bytes;
        const auto page = ((stripe / channels) * stripe_bytes + offset) / row_bytes;
        return {static_cast<std::size_t>(stripe % channels),
            static_cast<std::size_t>(page % banks), page / banks,
            stripe_bytes - static_cast<std::size_t>(offset)};
    }

    static constexpr unsigned distance(std::size_t port, std::size_t channel) {
        // The unbound traffic generator in dma_hz uses East D0 for locality.
        // Only a physical lane takes a port credit.
        if (port == no_port) port = 0;
#if FTLPU_DETAILED_DMA
        // Two read-only I ports per side, both close to their local DDR.
        if (port >= data_ports) return (port - data_ports) / 2 == channel ? 0 : 2;
#endif
        // West starts after ALL physical East streams. On each side the
        // first four D stations are near, as in the source controller.
        if (port / hw::kC2cStreamsPerDirection != channel) return 2;
        return port % hw::kC2cStreamsPerDirection >= 4 ? 1 : 0;
    }

    struct Bank {
        bool open{}, write{};
        std::uint64_t row{};
        std::size_t ready{}, last_command{};
    };
    struct Candidate {
        std::size_t index{}, score{}, rank{};
        unsigned hit{};
        bool valid{};
    };
    std::array<Bank, channels * banks> state{};
    std::array<Candidate, channels * banks> winners{};
    std::array<std::size_t, channels> refresh_counts{}, until_refresh{};
    std::array<bool, channels> refreshing{};
    std::array<std::uint64_t, channels> capacity{};
    std::array<std::uint64_t, channels> beat_phase{};
    bool beat_phase_initialized{};
    std::uint64_t remainder{};
    unsigned extra_channel{};

    template<class Config>
    void allocate_bandwidth(const Config& c) {
        const auto hz = c.lpu_clock_hz;
        // The original DMA port issues whole beats. Preserve the two-cycle
        // channel phase difference on profiles with one beat per vector.
        if constexpr (stripe_bytes % hw::kPhysicalVectorBytes == 0) {
            if (c.beat_bytes == hw::kPhysicalVectorBytes &&
                hz <= std::numeric_limits<std::uint64_t>::max() / (channels * c.beat_bytes)) {
                const auto denominator = hz * channels * c.beat_bytes;
                const auto step = c.peak_bandwidth_bytes_per_second % denominator;
                const auto advance = [&](auto& phase) {
                    const bool carry = phase >= denominator - step;
                    phase = carry ? phase - (denominator - step) : phase + step;
                    return carry;
                };
                if (!beat_phase_initialized) {
                    advance(beat_phase[1]);
                    advance(beat_phase[1]);
                    beat_phase_initialized = true;
                }
                for (unsigned ch = 0; ch < channels; ++ch) {
                    capacity[ch] = (c.peak_bandwidth_bytes_per_second / denominator +
                                    advance(beat_phase[ch])) * c.beat_bytes;
                }
                return;
            }
        }
        // Wide vectors straddle 256 B stripes. MAX meters fragment bytes,
        // including a partial grant when a channel reaches 600 B this cycle.
        const auto fractional = c.peak_bandwidth_bytes_per_second % hz;
        const bool carry = remainder >= hz - fractional;
        remainder = carry ? remainder - (hz - fractional) : remainder + fractional;
        const auto budget = c.peak_bandwidth_bytes_per_second / hz + carry;
        capacity.fill(budget / channels);
        if (budget % channels) {
            ++capacity[extra_channel];
            extra_channel ^= 1;
        }
    }

    // No arbitration and no refresh start on the skipped interior edges.
    // Discard all unused bandwidth, retaining only the fractional phase
    // and the owner of the next odd byte. Use normal begin() on the last
    // edge, including when that edge is a refresh boundary.
    template<class Config>
    void advance_quiet(std::size_t first, std::size_t last, const Config& c) {
        if (first < last) begin(first++, c); // initialize staggered beat phases
        const auto n = last - first;
        if (n) {
            const auto hz = c.lpu_clock_hz;
            const auto rate = c.peak_bandwidth_bytes_per_second;
            const auto max = std::numeric_limits<std::uint64_t>::max();
            const bool whole = stripe_bytes % hw::kPhysicalVectorBytes == 0 &&
                c.beat_bytes == hw::kPhysicalVectorBytes && hz <= max / (channels * c.beat_bytes);
            const auto denominator = whole ? hz * channels * c.beat_bytes : hz;
            const auto step = rate % denominator;
#if FTLPU_DETAILED_DMA
            if (c.ideal) return begin(last, c);
#endif
            if (step && n > (max - denominator) / step) {
                // Unusually large clocks or intervals. Keep arithmetic exact.
                for (; first < last; ++first) allocate_bandwidth(c);
            } else if (whole) {
                for (auto& phase : beat_phase) phase = (phase + n * step) % denominator;
            } else {
                const auto sum = remainder + n * step;
                remainder = sum % hz;
                const auto odd = ((n % 2) * ((rate / hz) % 2) + sum / hz) % 2;
                extra_channel ^= static_cast<unsigned>(odd);
            }
        }
        begin(last, c);
    }

    template<class Config>
    void begin(std::size_t edge, const Config& c) {
        winners.fill({});
#if FTLPU_DETAILED_DMA
        // Explicit port-test fixtures. The normal system keeps both bank
        // locality and all bandwidth limits; no runtime fallback selects these.
        if (c.ideal || !c.locality) {
            if (c.ideal) capacity.fill(std::numeric_limits<std::uint64_t>::max());
            else allocate_bandwidth(c);
            return;
        }
#endif
        // Neither an unused grant nor bandwidth lost to refresh rolls over.
        allocate_bandwidth(c);
        for (unsigned ch = 0; ch < channels; ++ch) {
            const auto interval = c.refresh_interval;
            const auto start = ch ? interval / 2 : interval;
            const auto phase = (edge + interval - start) % interval;
            until_refresh[ch] = interval - phase;
            refreshing[ch] = edge >= start && phase < c.refresh_cycles;
            if (!refreshing[ch]) continue;
            capacity[ch] = 0;
            if (!phase) {
                ++refresh_counts[ch];
                for (unsigned b = 0; b < banks; ++b) state[b * channels + ch] = {};
            }
        }
    }

    template<class Config>
    void consider(const Config& c, std::size_t index, Address addr, bool write,
        std::size_t port, std::size_t arrival, std::size_t cycle) {
        const auto& bank = state[addr.key()];
        const auto edge = cycle + 1;
        if (refreshing[addr.channel] || edge < bank.ready ||
            (bank.open && bank.write != write && edge - bank.last_command < c.turn_cycles))
            return;
        const unsigned hit = !bank.open ? 1 : bank.row == addr.row ? 0 : 2;
        const std::size_t age = cycle - arrival;
        const std::size_t limit = c.command_age_limit;
        const auto score = age + (age >= limit ? 2 * limit : hit == 0 ? limit : 0);
        const auto rank = 2 * (port == no_port ? ports :
            (port + ports - cycle % ports) % ports) + write;
        auto& w = winners[addr.key()];
        if (!w.valid || score > w.score || (score == w.score && rank < w.rank))
            w = {index, score, rank, hit, true};
    }
};

} // namespace ftlpu
