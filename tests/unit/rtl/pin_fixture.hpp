#pragma once
#include "ftlpu/mem/port.hpp"
#include <cstdint>
#include <type_traits>
#include <stdexcept>

// The RTL fixtures use a 64-bit pattern. The MAX port carries a full byte
// array. Fill the other lanes as well and compare the complete word.
namespace pin_fixture {
template<class Word = ftlpu::rtl::MemPort::Word>
Word pattern(std::uint64_t low, std::uint8_t upper = 0) {
    if constexpr (std::is_integral_v<Word>) {
        return low;
    } else {
        Word result{};
        for (std::size_t i = 0; i < result.size(); ++i)
            result[i] = i < 8 ? std::uint8_t(low >> (8*i)) : upper;
        return result;
    }
}

// The legacy probe exports exactly 64 bits and only drives those lanes.
template<class Word>
std::uint64_t probe_data(const Word& word) {
    if constexpr (std::is_integral_v<Word>) {
        return word;
    } else {
        std::uint64_t bits = 0;
        for (std::size_t i = 0; i < word.size(); ++i) {
            if (i < 8) bits |= std::uint64_t(word[i]) << (8*i);
            else if (word[i]) throw std::logic_error("unexpected high lane in 64-bit probe");
        }
        return bits;
    }
}
} // namespace pin_fixture
