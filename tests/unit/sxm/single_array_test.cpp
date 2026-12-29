#include "ftlpu/sxm/slice.hpp"
#include "ftlpu/sxm/transpose_shift_array.hpp"
#include <algorithm>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

using namespace ftlpu;
namespace {
constexpr auto S = hw::kTileRows, K = hw::kLanesPerTile;
// Count the register groups needed to reach S choices by doubling the fan-in.
constexpr std::size_t expected_rotate_latency() {
    std::size_t choices = 1, cycles = 0;
    do {
        for (std::size_t i=0; i<hw::config::kSxmRotateMuxLevelsPerCycle && choices<S; ++i)
            choices *= 2;
        ++cycles;
    } while (choices < S);
    return S-1+cycles;
}
constexpr auto rotate_latency = expected_rotate_latency();
static_assert(sxm_config::rotate_latency == rotate_latency);
static_assert(sxm_config::rotate_segment_registers == S*rotate_latency);
void check(bool ok, const char* why) { if (!ok) throw std::runtime_error(why); }
struct Job { std::size_t start, id; SxmInstruction op; bool transpose; };
StreamCell value(std::size_t id, std::size_t sl, std::size_t row, std::size_t lane, std::size_t plane) {
    return StreamCell::Valid(static_cast<std::uint8_t>(id*71 + sl*37 + row*13 + lane*5 + plane*113),
        lane == K-1, (id+1)*100000 + sl*1000 + row);
}

// Compare the entire departing edge with a physical cell-by-cell shift,
// including invalid bytes, tags, and C2C provenance on mixed-direction runs.
void check_mixed_edges() {
    using Array = SxmTransposeShiftArray;
    using Planes = Array::Planes;
    Array array;
    std::array<Planes, K> old{};
    std::mt19937 rng(345);
    for (unsigned tick = 0; tick < 1500; ++tick) {
        Planes input{}, expected{};
        for (auto& plane : input)
            for (auto& v : plane)
                v = StreamCell{std::uint8_t(rng()), bool(rng()&1), bool(rng()&1),
                               (std::uint64_t(tick)<<32) | rng(), bool(rng()&1)};
        const bool up = rng() & 1;
        if (up) {
            expected = old[0];
            std::shift_left(old.begin(), old.end(), 1);
            old.back() = input;
        } else {
            for (std::size_t r=0; r<K; ++r)
                for (std::size_t p=0; p<input.size(); ++p) {
                    auto& lane = old[r][p];
                    expected[p][r] = lane.front();
                    std::shift_left(lane.begin(), lane.end(), 1);
                    lane.back() = input[p][r];
                }
        }
        auto result = array.clock(up ? Array::Direction::Up : Array::Direction::Left, input);
        for (std::size_t r=0; r<K; ++r)
            for (std::size_t p=0; p<input.size(); ++p) {
                auto& a = result[p][r];
                auto& b = expected[p][r];
                check(a.data == b.data && a.valid == b.valid && a.last == b.last &&
                      a.vector_tag == b.vector_tag && a.transport == b.transport,
                      "mixed transpose edge");
            }
    }
}

// Switch direction after a partial fill to observe the physical positions of
// the injected rows. A complete matrix alone cannot distinguish indexed writes.
void check_shift_edges() {
    using Array = SxmTransposeShiftArray;
    using Direction = Array::Direction;
    for (const auto fill : {Direction::Up, Direction::Left}) {
        const auto drain = fill == Direction::Up ? Direction::Left : Direction::Up;
        for (std::size_t count=1; count<=K; ++count) {
            Array array;
            for (std::size_t row=0; row<count; ++row) {
                Array::Planes input{};
                for (std::size_t p=0; p<input.size(); ++p)
                    for (std::size_t lane=0; lane<K; ++lane)
                        input[p][lane] = value(1,0,row,lane,p);
                const auto old = array.clock(fill,input);
                for (const auto& plane : old) for (const auto& cell : plane)
                    check(!cell.valid,"data passed through multiple registers in one cycle");
            }
            for (std::size_t col=0; col<K; ++col) {
                const auto edge = array.clock(drain,{});
                for (std::size_t p=0; p<edge.size(); ++p) for (std::size_t lane=0; lane<K; ++lane) {
                    const auto& cell = edge[p][lane];
                    if (lane<K-count) {
                        check(!cell.valid,"shift did not preserve leading bubbles");
                        continue;
                    }
                    const auto expected = value(1,0,lane-(K-count),col,p);
                    check(cell.valid && cell.data==expected.data && cell.vector_tag==expected.vector_tag
                        && cell.last==expected.last,"wrong register at transpose exit edge");
                }
            }
            const auto empty = array.clock(fill,{});
            for (const auto& plane : empty) for (const auto& cell : plane)
                check(!cell.valid,"stale data after shifting in bubbles");
        }
    }
}

// Reference comes only from external matrix/vector coordinates. No internal
// storage, orientation, address helper, or delay helper is read by the test.
void stream_run(SxmSlice& slice, StreamRegisterFabric& fabric, bool reverse) {
    std::vector<Job> jobs;
    std::size_t start=0;
    for (std::size_t i=0;i<12;++i) {
        if (i) start += K + (i%4 == 0 ? K+3 : i%4 == 2 ? 1 : 0);
        const auto src = reverse ? StreamId::West(0) : StreamId::East(0);
        const auto dst = i%2 ? StreamId::West(4) : StreamId::East(4);
        jobs.push_back({start,i,SxmInstruction::LocalTranspose({src.packed()},{dst.packed()},i%3 ? 2 : 1),true});
    }
    const auto transpose_end = start + S + 2*K;
    for (std::size_t t=0;t<transpose_end;++t) {
        if (t>=S && (t%11 == 5 || t%11 == 6)) continue;
        const auto src = reverse ? StreamId::East(16) : StreamId::West(16);
        const auto dst = t%2 ? StreamId::East(20) : StreamId::West(20);
        const auto shift = t < S ? t : (3*t+1)%S;
        jobs.push_back({t,100+t,SxmInstruction::VectorRotate({src.packed()},{dst.packed()},shift,t%3 ? 2 : 1),false});
    }
    const auto end = transpose_end + rotate_latency + S + 2;
    auto inject = [&](std::size_t t) {
        for (const auto& job : jobs) for (std::size_t sl=0;sl<S;++sl) {
            const auto first=job.start+sl, duration=job.transpose ? K : 1;
            if (t<first || t>=first+duration) continue;
            const auto row=t-first;
            for (std::size_t p=0;p<job.op.src_streams.size();++p) {
                StreamTileSegment data{};
                for (std::size_t lane=0;lane<K;++lane) data[lane]=value(job.id,sl,row,lane,p);
                fabric.stage_segment(0,sl,StreamId::from_packed(job.op.src_streams[p].stream),data,"test input");
            }
        }
    };
    fabric.begin_cycle(); inject(0); fabric.commit_cycle();
    std::size_t checked=0;
    for (std::size_t t=0;t<end;++t) {
        fabric.begin_cycle();
        for (const auto& job : jobs) if (job.start==t) {
            check(slice.can_issue(job.op),"legal continuous issue refused");
            slice.issue(job.op);
            check(!slice.can_issue(job.op),"same-cycle issue accepted twice");
        }
        slice.evaluate(fabric); inject(t+1); fabric.commit_cycle();
        for (std::size_t sl=0;sl<S;++sl) {
            std::array<StreamTileSegment, hw::kStreams> expected{};
            for (const auto& job : jobs) {
                const auto first=job.start+sl+(job.transpose ? K : rotate_latency);
                const auto duration=job.transpose ? K : 1;
                if (t<first || t>=first+duration) continue;
                const auto source=job.transpose ? sl : (sl+S-job.op.shift_distance)%S;
                for (std::size_t p=0;p<job.op.dst_streams.size();++p)
                    for (std::size_t lane=0;lane<K;++lane)
                        expected[job.op.dst_streams[p].stream][lane] = job.transpose
                            ? value(job.id,source,lane,t-first,p) : value(job.id,source,0,lane,p);
            }
            for (std::size_t sr=0;sr<hw::kStreams;++sr) for (std::size_t lane=0;lane<K;++lane) {
                const auto actual=fabric.cell(1,sl,lane,StreamId::from_packed(sr));
                const auto want=expected[sr][lane];
                check(actual.valid==want.valid,"output valid cycle or byte-plane mismatch");
                if (!want.valid) continue;
                if (actual.data!=want.data || actual.last!=want.last || actual.vector_tag!=want.vector_tag) {
                    std::cerr << "t=" << t << " SL=" << sl << " lane=" << lane << " SR=" << sr << '\n';
                    throw std::runtime_error("transpose/rotate data or tag mismatch");
                }
                ++checked;
            }
        }
    }
    check(checked>0 && slice.idle(),"pipeline failed to drain");
}

void invalid_and_reset() {
    SxmSlice slice(SxmStreamPortMap::SameDirection(0,1));
    auto reserved=SxmInstruction::LocalTranspose({0},{4});
    reserved.opcode = static_cast<SxmOpcode>(2);
    check(!slice.can_issue(reserved),"reserved SXM opcode accepted");
    bool rejected=false;
    try { slice.issue(reserved); } catch(const std::invalid_argument&) { rejected=true; }
    check(rejected && slice.idle(),"reserved SXM opcode was not rejected");
    StreamRegisterFabric fabric(2);
    slice.issue(SxmInstruction::LocalTranspose({0},{4}));
    fabric.begin_cycle();
    rejected=false;
    try { slice.evaluate(fabric); } catch(const std::logic_error&) { rejected=true; }
    check(rejected && slice.cycle()==0,"missing input silently stalled/advanced");
    slice.reset(); fabric.reset();
    check(slice.idle() && slice.cycle()==0,"reset failed");
    for(std::size_t t=0;t<2*K+2*S;++t) {
        fabric.begin_cycle(); slice.evaluate(fabric); fabric.commit_cycle();
        for(std::size_t sl=0;sl<S;++sl) for(std::size_t lane=0;lane<K;++lane)
            check(!fabric.cell(1,sl,lane,StreamId::East(4)).valid,"stale output after reset");
    }
    // An in-flight rotation must also disappear on reset.
    slice.issue(SxmInstruction::VectorRotate({0},{20},S-1));
    slice.reset();
    check(slice.idle(),"pending rotation survived reset");
}
}
int main() try {
    check_mixed_edges();
    check_shift_edges();
    SxmSlice slice(SxmStreamPortMap::SameDirection(0,1));
    StreamRegisterFabric fabric(2);
    stream_run(slice,fabric,false);
    slice.reset(); fabric.reset();
    stream_run(slice,fabric,true);
    invalid_and_reset();
    std::cout << "single-array transpose + bounded rotate passed: S=" << S << " K=" << K
        << ", mux levels=" << sxm_config::rotate_mux_levels << ", SL0 latency=" << rotate_latency
        << ", back-to-back blocks, gaps, concurrent T/P, planes, directions, tags, reset\n";
} catch(const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
