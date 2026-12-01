#pragma once
#include <array>
#include <cstdint>
#include <optional>
#include <span>

namespace ftlpu::product_peer {
// Opt-in, pre-launch contract for the two product profiles. Never restricts
// the general link model. Words are little-endian physical Native96 lanes.
using Word = std::array<std::uint32_t, 3>;
struct Endpoint { unsigned half; Word word; };
struct Image {
    std::optional<Endpoint> tx, rx;
    unsigned global_mem_bank;
    std::span<const Word> mem;
};
enum class Admission { ok, not_drained, geometry, shape, tx_pair, rx_pair, consumer };
inline Admission validate(const Image& image, unsigned vector_bytes, bool drained) {
    if (!drained) return Admission::not_drained;
    constexpr unsigned banks = 104;
    if ((vector_bytes != 16 && vector_bytes != 32) || image.global_mem_bank >= 2*banks)
        return Admission::geometry;
    const unsigned rows = vector_bytes == 32 ? 8192 : 1024;
    const auto half=image.global_mem_bank/banks, bank=image.global_mem_bank%banks;
    const auto head=static_cast<unsigned>(image.tx.has_value());
    const auto m=image.mem;
    const bool follow=image.rx && m.size()==head+4;
    if ((!image.tx && !image.rx) || (m.size()!=head+(image.rx?2:0) && !follow))
        return Admission::shape;
    auto mem_ok=[rows](const Word& w, bool west){
        return !w[1] && !w[2] && w[0]>>17<rows && ((w[0]>>11)&63)==0 &&
            ((w[0]>>10)&1)==west && (w[0]&31)==(west?4u:0u);
    };
    if (image.tx) {
        const auto w=image.tx->word;
        if (image.tx->half!=half || w[2] || w[1] || w[0]>>12 || (w[0]&15)!=8*half ||
            !mem_ok(m[0],false) || ((m[0][0]>>5)&31)!=((w[0]>>7)&31)) return Admission::tx_pair;
    }
    if (image.rx) {
        const auto w=image.rx->word;
        const auto high=w[1], sr=(w[0]>>7)&31, tag=((high&4095)<<4)|(w[0]>>28);
        const auto hdr=std::uint64_t(m[head][1])<<32 | m[head][0];
        const auto& wr=m[head+1];
        if (image.rx->half!=half || w[2] || high>>21 || ((high>>20)&1)!=(bank&1) ||
            ((high>>14)&63)!=bank/2 || ((high>>13)&1)!=half || !(high&(1u<<12)) ||
            ((w[0]>>12)&65535) || (w[0]&15)!=8*half+4 ||
            (m[head][2]>>24)!=6 || (m[head][2]&0xffffff)>=16 ||
            ((hdr>>18)&65535)!=(tag?tag:sr) || (hdr&0x3ffff)!=3 ||
            bank/8>=banks/8-1 || ((hdr>>34)&65535)!=banks/8-2-bank/8 ||
            !mem_ok(wr,true) || ((wr[0]>>5)&31)!=sr) return Admission::rx_pair;
        if (follow) {
            const auto& gap=m[head+2]; const auto& read=m[head+3];
            if (gap[2] || gap[1] || gap[0]>>10 || (gap[0]&3)!=1 || gap[0]>>2<vector_bytes/8 ||
                !mem_ok(read,false) || read[0]>>17!=wr[0]>>17) return Admission::consumer;
        }
    }
    return Admission::ok;
}
} // namespace ftlpu::product_peer
