#include "ftlpu/core/batch_dot.hpp"

#include <array>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>

using namespace ftlpu::rtl::fp;

template<unsigned N>
void check_dot(BatchDot fn, const char* name) {
    if (!fn) return;
    std::mt19937 rng(0x45ee9u);
    std::array<std::uint16_t,N> a{};
    std::array<std::array<std::uint16_t,N>,N> b{};
    std::array<std::uint16_t,N*N> t{};
    std::array<Dot,N> got{};
    unsigned fallback = 0;
    constexpr std::uint16_t edge[] = {
        0,0x8000,0x7f,0x807f,0x80,0x8080,0x7f7f,0xff7f,
        0x3f80,0xbf80,0x4000,0x3f00,0x7f80,0xff80,0x7fc1,0xffff
    };
    for (unsigned trial = 0; trial < 32000; ++trial) {
        auto gen = [&]() -> std::uint16_t {
            const unsigned w = rng();
            switch (trial % 6) {
            case 0: return w;                                    // specials
            case 1: return edge[w % 12];                         // DAZ and extremes
            case 2: return w % 3 ? (w & 0x807f) | ((w%12+120)<<7) : 0;
            case 3: return (w & 0x807f) | ((1+w%254)<<7);
            case 4: return (w & 0x807f) | ((65+w%65)<<7);         // cutoff
            default:return (w & 0x807f) | (127<<7);              // cancellation
            }
        };
        for (auto& v : a) v = gen();
        for (unsigned k = 0; k < N; ++k)
            for (unsigned j = 0; j < N; ++j) {
                auto value = gen();
                if (trial%6 == 5 && (j & 1)) {
                    a[j] = a[j-1];
                    value = b[k][j-1] ^ 0x8000;
                }
                if (trial < 16) a[0] = edge[trial];
                t[j*N + k] = b[k][j] = value;
            }
        bool nonfinite = false;
        for (auto x : a) nonfinite |= (x & 0x7f80) == 0x7f80;
        for (auto y : t) nonfinite |= (y & 0x7f80) == 0x7f80;
        if (!fn(a.data(), t.data(), got.data())) {
            if (!nonfinite) throw std::logic_error("finite SIMD dot unexpectedly rejected");
            ++fallback;
            continue;
        }
        if (nonfinite) throw std::logic_error("missed non-finite scalar fallback");
        for (unsigned k = 0; k < N; ++k) {
            const auto ref = dot(a, b[k]);
            if (got[k].bits != ref.bits || got[k].alignment_lost != ref.alignment_lost)
                throw std::logic_error(std::string(name)+" mismatch, trial "+
                                       std::to_string(trial)+" output "+std::to_string(k));
        }
    }
    std::cout << name << " width=" << N << " batches=32000 scalar_fallback=" << fallback << '\n';
}

int main() {
    if (batch_dot(8,16) || batch_dot(16,8) || batch_dot(5,5))
        throw std::logic_error("unsupported batch geometry");
#ifdef FTLPU_X86_DOT
    if (__builtin_cpu_supports("avx2")) {
        check_dot<8>(dot_avx2<8>, "avx2");
        check_dot<16>(dot_avx2<16>, "avx2");
    }
    if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw"))
        check_dot<16>(dot_avx512<16>, "avx512");
#endif
}
