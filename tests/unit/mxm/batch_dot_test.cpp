#include "ftlpu/mxm/native_core.hpp"

#include <array>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>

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

#ifdef FTLPU_X86_DOT
__attribute__((target("avx512f,avx512dq")))
static void check_aligned_finish() {
    alignas(64) std::uint64_t v[8] = {
        0, 1, UINT64_MAX, 0x8000000000000000ULL, 0x7fffffffffffffffULL,
        (1ULL<<24)+1, (1ULL<<24)+3, 0xffffffffffffffffULL-(1ULL<<30)
    };
    std::int32_t exps[8];
    Dot out[8];
    std::mt19937_64 gen(0x05ead);
    for (int trial=0; trial<20000; ++trial) {
        for (unsigned j=0; j<8; ++j) {
            exps[j] = 254+58+(trial<2 ? (trial ? 64 : -126) : int(gen()%191)-126);
            if (trial>=2) v[j] = gen();
        }
        const auto lost = static_cast<unsigned char>(gen());
        if (!finish_normal_octet(_mm512_load_si512(v),exps,lost,out))
            throw std::logic_error("normal octet rejected");
        for (unsigned j=0; j<8; ++j) {
            const auto ref = finish_dot(v[j],exps[j],58,(lost>>j)&1);
            if (out[j].bits!=ref.bits || out[j].alignment_lost!=ref.alignment_lost)
                throw std::logic_error("aligned RNE or loss mismatch");
        }
    }
    for (auto offset : {-127,65}) {
        exps[7]=254+58+offset;
        if (finish_normal_octet(_mm512_load_si512(v),exps,0,out))
            throw std::logic_error("exponent boundary bypassed integer pack");
    }
}

static void check_packet_encoding() {
    if (!narrow_available()) return;
    std::mt19937 rng(7218);
    std::array<std::uint16_t,256> data{};
    for (unsigned t=0; t<8192; ++t) {
        const unsigned span = t % 24, head = rng()%16;
        const unsigned lo = 1 + rng()%(255-span);
        for (auto& v:data) {
            const unsigned e = t%29==0 || rng()%13==0 ? 0 : lo+rng()%(span+1);
            v = std::uint16_t((rng() & 0x807f) | (e<<7));
        }
        if (t%31==0) data[rng()%256] |= 0x7f80;
        NarrowWeights w{},ref{};
        prepare_weights(ref,data.data(),head);
        prepare_packet_weights(w,data.data(),head);
        if (w.base!=ref.base || !w.prepared || w.compact!=ref.compact ||
            (ref.base && ref.largest!=w.largest)) throw std::logic_error("packet weights mask");
        if (ref.base)
            for (unsigned k=0; k < (ref.compact ? 8u : 16u); ++k)
                if (!std::equal(w.coeff[k], w.coeff[k]+16, ref.coeff[k]))
                    throw std::logic_error("packet weight encoding");
        for (unsigned r=0;r<16;++r) {
            NarrowOperand a{},b{};
            prepare_operand(a,&data[16*r]);
            prepare_packet_operand(b,&data[16*r]);
            if (a.base!=b.base || a.compact!=b.compact || a.split!=b.split ||
                (a.base && (a.magnitude_sum!=b.magnitude_sum ||
                 !std::equal(a.coeff,a.coeff+16,b.coeff))) ||
                ((a.compact||a.split) && !std::equal(a.pairs,a.pairs+8,b.pairs)) ||
                (a.split && !std::equal(a.upper,a.upper+8,b.upper)))
                throw std::logic_error("packet operand encoding");
        }
    }
}

static void check_packed_terms() {
    if (!narrow_available()) return;
    std::mt19937 rng(35271);
    unsigned small=0, expanded=0, wide=0, split=0;
    std::array<std::uint16_t, 256> weights{};
    std::array<std::uint16_t, 16> input{};
    std::uint32_t out[16];
    const auto saved = _mm_getcsr();
    for (unsigned t=0; t<24000; ++t) {
        const unsigned head = rng() % 16;
        _mm_setcsr((saved & ~0xe040u) | ((t&3)<<13) | ((t%13==0)?0x8040u:0));
        // Include signed cancellation, 15-bit operands with a sum that
        // exceeds 31 bits, and wide inputs paired with compact weights.
        auto fill = [&](auto& a, unsigned span) {
            for (auto& x : a)
                x = std::uint16_t((rng()&0x807f) | ((111+rng()%(1+span))<<7));
            a.front()=111u<<7;
            a.back()=((111+span)<<7)|127;
        };
        fill(input,t%6 == 1 ? 21 : t%6 == 2 ? 7 : t%6 == 4 ? 8 + rng()%13 : rng()%6);
        fill(weights,t%6 == 3 ? 21 : t%6 == 2 ? 7 : rng()%7);
        if (t%6==2)
            std::fill(input.begin()+1,input.end(),std::uint16_t((118u<<7)|127u));
        if (t%6==4 && (t/6)%5==0) {
            // Exact cancellation across signed 13-bit limb boundaries.
            input[0] = 111u<<7;
            input[2] = 116u<<7; // rebased coefficient 4096
            input[4] = 122u<<7;
            for (unsigned i=1; i<16; i+=2) input[i] = input[i-1]^0x8000u;
            for (unsigned i=1; i<256; i+=2) weights[i] = weights[i-1];
        }
        if (t%6==0) {
            for (unsigned i=1;i<16;i+=2) input[i] = input[i-1]^0x8000u;
            for (unsigned i=1;i<256;i+=2) weights[i] = weights[i-1];
        }
        NarrowWeights w{};
        NarrowOperand a{};
        prepare_weights(w,weights.data(),head);
        prepare_operand(a,input.data());
        if (!narrow_dot(a,w,out)) throw std::logic_error("finite narrow terms rejected");
        if (fits_signed_dot(a,w)) ++small;
        else if (fits_split_dot(a,w)) ++split;
        else if (w.compact) ++expanded;
        else ++wide;
        for (unsigned i=0;i<16;++i) {
            const auto expected=dot(input,{&weights[16*((head+i)%16)],16});
            if (out[i]!=expected.bits || expected.alignment_lost)
                throw std::logic_error("signed packed dot drift");
        }
    }
    _mm_setcsr(saved);
    if (!wide || (__builtin_cpu_supports("avx512vnni") && (!small || !expanded || !split)))
        throw std::logic_error("missing narrow path coverage");
    std::cout << "pair batches=" << small << " wide batches=" << wide
              << " split=" << split << " re-expanded=" << expanded << '\n';
}

static void check_extended_terms() {
    if (!narrow_available() || !__builtin_cpu_supports("avx512vnni")) return;
    std::mt19937 rng(0x5c160);
    std::uint16_t x[16], w[256];
    std::uint32_t bits[16];
    NarrowOperand a{};
    NarrowWeights b{};
    const auto saved = _mm_getcsr();
    for (unsigned t=0; t<24000; ++t) {
        const int span = 22 + int(t % 15);
        const unsigned head = t % 16;
        const int scale = (t/15)%4 == 0 ? -126 : (t/15)%4 == 1 ? 64 : int(rng()%191)-126;
        const int low = (scale + 268) / 2, base = scale + 268 - low;
        auto word = [&](int e) { return std::uint16_t((e<<7) | (rng()&0x807f)); };
        for(auto& r : x) r = word(low+int(rng()%(span+1)));
        for(auto& r : w) r = word(base+int(rng()%8));
        x[0] = word(low);
        x[15] = word(low+span);
        w[0] = word(base);
        w[255] = word(base+7);
        if (t%7==0) {
            x[1] = 0x807f; // DAZ
            w[17] = 0;
        } else if (t%7==1) {
            for (int i=2;i<16;++i) x[i] = std::uint16_t(((low+span)<<7)|127);
            for (int i=2;i<256;++i) w[i] = std::uint16_t(((base+7)<<7)|127);
        } else if (t%7==2) {
            x[14]=x[15];
            for (unsigned i=1;i<16;i+=2) x[i]=x[i-1]^0x8000;
            for (unsigned i=1;i<256;i+=2) w[i]=w[i-1];
        }
        _mm_setcsr((saved & ~0xe040u) | ((t&3)<<13) | ((t%13==0)?0x8040u:0));
        prepare_packet_operand(a,x);
        prepare_packet_weights(b,w,head);
        if (a.extended_base!=low || !b.compact || !narrow_dot(a,b,bits))
            throw std::logic_error("extended exponent pair not encoded");
        for (unsigned j=0; j<16; ++j) {
            auto ref = dot(x, {w+16*((j+head)&15),16});
            if (ref.bits!=bits[j] || ref.alignment_lost)
                throw std::logic_error("extended signed dot mismatch");
        }
        x[15]=word(t%2?low+37:255);
        prepare_packet_operand(a,x);
        if (a.extended_base || narrow_dot(a,b,bits))
            throw std::logic_error("stale extended encoding");
    }
    _mm_setcsr(saved);
}

static void check_add_packet() {
    if (!narrow_available()) return;
    std::mt19937 rng(0x5861);
    alignas(64) std::uint32_t x[16], y[16], z[16];
    auto csr = _mm_getcsr();
    for (unsigned n=0; n<80000; ++n) {
        _mm_setcsr((csr & ~0xe040u) | (((n >> 8)&3)<<13) | ((n%19==0)?0x8040:0));
        for (unsigned i=0; i<16; ++i) {
            x[i] = rng();
            y[i] = rng();
            switch (i%8) {
                case 0: x[i] &= 0x807fffffu; y[i] &= 0x80ffffffu; break;
                case 1: y[i] = x[i] ^ 0x80000000u; break;
                case 2: x[i] &= 0x80000000u; y[i] &= 0x80000000u; break;
                case 3: x[i] |= 0x7f800000u; break;
                case 4: y[i] = (x[i]^0x80000000u)+1; break;
            }
        }
        add_packet(x,n%11?y:nullptr,z);
        for (unsigned i=0; i<16; ++i)
            if (z[i]!=add(x[i],n%11?y[i]:0)) throw std::logic_error("packet partial add");
    }
    _mm_setcsr(csr);
}

#endif

#ifdef FTLPU_HOST_AVX2
static void check_activation_line() {
    using namespace ftlpu::rtl;
    std::mt19937 rng(5551);
    for (auto n : {1u, 3u, 8u, 20u, 65u}) {
        PacketCell::ActivationLine line(n);
        std::vector<std::optional<Activation>> reference(n);
        for (unsigned t=0;t<500;++t) {
            if (t == 247) {
                line.reset();
                reference.assign(n, {});
            }
            std::optional<Activation> a;
            if (t < 420 && t % 7) {
                a.emplace();
                a->buffer = (t % 3 == 0);
                a->tag = std::uint16_t(t);
                for (unsigned j = 0; j < 16; ++j) a->values.push_back(std::uint16_t(rng()));
            }
            for (auto i=n-1;i>0;--i) reference[i] = reference[i-1];
            reference[0] = a;
            line.advance(a);
            for (unsigned c=0; c<n; ++c) {
                const auto& src = reference[c];
                const auto& got = line.at(c);
                if (got.valid != bool(src) || (src && (src->tag != got.tag ||
                    src->buffer != got.buffer || !std::equal(src->values.begin(),
                    src->values.end(),got.words.begin()))))
                    throw std::logic_error("activation link mismatch");
            }
        }
    }
}

// Exercise the 256-bit fallback on development hosts that normally select
// AVX-512. Check signed ties, sticky flags, alternate rounding, FTZ and DAZ.
static void check_avx2_packets() {
    if (!has_avx2()) return;
    std::mt19937 rng(173);
    std::array<std::uint16_t,16> a{};
    std::array<std::uint16_t,256> b{};
    std::uint32_t left[16],right[16],actual[16],sum[16];
    constexpr std::uint32_t edge[] = {
        0,0x80000000,1,0x807fffff,0x00800000,0x7f7fffff,0x7f800000,0xff800000,
        0x7f800001,0xffc00000,0x3f800000,0xbf800000,0x33800000,0x33800001,0x3f800001,0x80800000
    };
    unsigned paths[5]{};
    const unsigned saved = _mm_getcsr();
    for (unsigned t=0; t<24576; ++t) {
        const unsigned head=rng()%16;
        const unsigned sx=std::array{2,7,13,20,21,22,5,16}[t%8];
        const unsigned sw=t%8<6 ? 7 : 20;
        auto term = [&](unsigned span) {
            return std::uint16_t((rng()&0x807f) | ((rng()%13 ? 104+rng()%(span+1) : 0)<<7));
        };
        for (auto& x:a) x=term(sx);
        for (auto& x:b) x=term(sw);
        if (t%27==0) b[rng()%256]=0x7fc1;
        if (t%29==0) a[rng()%16]=0xff80;
        if (t%31==0) {
            // Exact cancellation.
            for (unsigned j=0; j<16; j+=2) {
                a[j+1]=a[j];
                for (unsigned i=0; i<256; i+=16) b[i+j+1]=b[i+j]^0x8000;
            }
        }
        NarrowOperand x{};
        NarrowWeights w{};
        prepare_operand(x,a.data());
        prepare_weights(w,b.data(),head,true);
        for (unsigned j=0; j<16; ++j) {
            left[j] = t%3 ? rng() : edge[j];
            right[j] = t%3 ? rng() : edge[(j+t)%16];
        }
        const auto rhs = t%7 ? right : nullptr;
        const unsigned caller = 0x1f80u | ((t%4)<<13) | (t%5 ? 0x8040u : 0) | (t & 63);
        _mm_setcsr(caller);
        bool eligible;
        {
            PacketRoundScope rne;
            eligible = narrow_dot_avx2(x,w,actual);
            add_packet_avx2(left,rhs,sum);
        }
        const auto after = _mm_getcsr();
        _mm_setcsr(saved);
        if (after != caller) throw std::logic_error("AVX2 changed MXCSR");
        for (unsigned j=0; j<16; ++j)
            if (sum[j] != add(left[j],rhs ? right[j] : 0))
                throw std::logic_error("AVX2 partial add mismatch");
        if (!eligible) {
            ++paths[4];
            continue;
        }
        ++paths[!w.compact ? 3 : fits_signed_dot(x,w) ? 0 : fits_split_dot(x,w) ? 1 : 2];
        for (unsigned j=0; j<16; ++j) {
            std::array<std::uint16_t,16> weight;
            std::copy_n(b.data()+16*((head+j)&15),16,weight.data());
            const auto expected=dot(a,weight);
            if (expected.alignment_lost || expected.bits!=actual[j])
                throw std::logic_error("AVX2 packet mismatch trial "+std::to_string(t));
        }
    }
    if (std::count(std::begin(paths),std::end(paths),0u))
        throw std::logic_error("missing AVX2 packet path");
    std::cout<<"AVX2 packed/split/unpack/wide/fallback";
    for (auto count : paths) std::cout<<" "<<count;
    std::cout<<"\n";
}

template<bool Avx2>
static void check_cells() {
    using namespace ftlpu::rtl;
    if (Avx2 ? !has_avx2() : !narrow_available()) return;
    Config c;
    c.terms=c.outputs=16;
    Supercell bottom(c,true,false), top(c,false,true);
    PacketCell p,q;
    std::mt19937 rng(421);
    auto check = [](const Supercell& cell,const PacketCell& fast) {
        auto& expected = cell.output();
        if (expected.fault!=fast.fault || fast.idle()!=cell.idle() ||
            bool(expected.activation)!=fast.activation_valid ||
            bool(expected.weight)!=fast.weight.valid)
            throw std::logic_error("cell edge");
        if (expected.weight && (fast.weight.buffer!=expected.weight->buffer ||
            !std::equal(expected.weight->values.begin(),expected.weight->values.end(),
                        fast.weight.words.begin()))) throw std::logic_error("weight forwarding");
        for (unsigned n=0;n<16;++n) {
            auto match = [n](auto& opt, const auto& reg) {
                return bool(opt)==bool(reg.mask&(1u<<n)) &&
                    (!opt || (opt->bits==reg.bits[n] && opt->tag==reg.tag &&
                              opt->alignment_lost==bool(reg.lost&(1u<<n))));
            };
            if (!match(expected.dot[n],fast.dot()) || !match(expected.partial[n],fast.partial()))
                throw std::logic_error("packet register");
        }
    };
    unsigned applications=0;
    for (unsigned epoch=0;epoch<232;++epoch) {
        bottom.reset();top.reset();p.reset();q.reset();
        for (unsigned t=0;t<320;++t) {
            Supercell::Input in;
            auto words=[&]() {
                std::vector<std::uint16_t> a(16);
                const unsigned lo=epoch%9==2?1:epoch%9==3?230:epoch%9==4?70:111;
                for(auto& x:a) {
                    const unsigned r=rng();
                    x=epoch>=200 ? (r&0x807f)|((1+(r>>8)%254)<<7) : epoch%9==0?r:(r%11==0?r&0x807f:
                        (r&0x807f)|((lo+(r>>9)%(epoch%9==1?22:12))<<7));
                }
                return a;
            };
            if (t<260 && (t<48 || rng()%3))
                in.weight=Weight{words(),bool((t/24)&1)};
            if (t<280 && (t>=24 || epoch%4==0) && rng()%5)
                in.activation=Activation{words(),bool(((t/24)&1)^1),std::uint16_t(t)};
            if (t==190 && epoch%5==0 && in.weight && in.activation)
                in.activation->buffer=in.weight->buffer;
            PacketCell::ActivationPort a;
            PacketCell::WeightPort w;
            a.assign(in.activation);
            w.assign(in.weight);
            // The second row intentionally sees mistagged and missing operands.
            top.tick_ports(in.activation,in.weight,bottom.output().partial);
            q.tick<Avx2>(a,w,p.partial(),true);
            bottom.tick(in);
            p.tick<Avx2>(a,w,{},false);
            check(bottom,p);check(top,q);
            applications+=2;
        }
    }
    std::cout<<"differential cell edges="<<applications<<"\n";
}
#endif

// Reconstruct all physical down/left links independently. Observe one
// fabric from the first edge and one only after multiple wraps.
static void check_return_links() {
    using namespace ftlpu::rtl;
    std::mt19937 rng(253);
    using Link = std::optional<Batch>;
    auto equal = [](const Link& a, const Link& b) {
        if (bool(a) != bool(b)) return false;
        if (!a) return true;
        if (a->size() != b->size()) return false;
        for (std::size_t i=0; i<a->size(); ++i) {
            const auto& x = (*a)[i];
            const auto& y = (*b)[i];
            if (x.bits != y.bits || x.tag != y.tag || x.alignment_lost != y.alignment_lost)
                return false;
        }
        return true;
    };
    for (unsigned n : {1u, 4u, 7u, 20u}) {
        Config cfg;
        cfg.rows = cfg.columns = n;
        ResultReturn a(cfg), b(cfg);
        std::vector<Link> down(n*n), left(n*n), input(n);
        auto& observed = a.left_links();
        for (unsigned t=0; t<200+n; ++t) {
            for (auto& x : input) {
                x.reset();
                if (t < 200 && (rng() % 3)) {
                    x.emplace(cfg.outputs);
                    for (auto& v : *x)
                        v = {std::uint32_t(rng()),std::uint16_t(rng()),bool(rng()&1)};
                }
            }
            for (unsigned r=0; r<n; ++r)
                for (unsigned c=0; c<=r; ++c) {
                    const auto i = r*n+c;
                    auto& arrived = r+1==n ? input[c] : down[i+n];
                    if (r>c) down[i] = arrived;
                    left[i] = r==c ? arrived : left[i+1];
                }
            a.tick(input);
            b.tick(input);
            if (t == 94) {
                a.reset();
                b.reset();
                down.assign(n*n, {});
                left.assign(n*n, {});
            }
            auto out = b.output();
            for (unsigned r=0; r<n; ++r)
                if (!equal(a.row(r),left[r*n]) || !equal(out[r],left[r*n]))
                    throw std::logic_error("return edge mismatch");
            for (unsigned i=0; i<n*n; ++i)
                if (!equal(a.down_links()[i],down[i]) || !equal(observed[i],left[i]) ||
                    (t>=88 && (!equal(b.down_links()[i],down[i]) || !equal(b.left_links()[i],left[i]))))
                    throw std::logic_error("return link mismatch");
        }
        if (!a.idle() || !b.idle()) throw std::logic_error("invalid return drain");
    }
}

int main() {
    check_return_links();
    if (batch_dot(8,16) || batch_dot(16,8) || batch_dot(5,5))
        throw std::logic_error("unsupported batch geometry");
#ifdef FTLPU_X86_DOT
    check_add_packet();
    if (narrow_available()) check_aligned_finish();
    check_packet_encoding();
    check_packed_terms();
    check_extended_terms();
    check_cells<false>();
    if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw"))
        check_dot<16>(dot_avx512<16>, "avx512");
#endif
#ifdef FTLPU_HOST_AVX2
    check_activation_line();
    check_avx2_packets();
    check_cells<true>();
    if (has_avx2()) {
        check_dot<8>(dot_avx2<8>, "avx2");
        check_dot<16>(dot_avx2<16>, "avx2");
    }
#endif
}
