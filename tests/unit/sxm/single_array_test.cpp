#include "ftlpu/sxm/slice.hpp"
#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace ftlpu;
namespace {
constexpr auto S = hw::kTileRows, K = hw::kLanesPerTile;
void check(bool ok, const char* why) { if (!ok) throw std::runtime_error(why); }
struct Job { std::size_t start, id; SxmInstruction op; bool transpose; };
StreamCell value(std::size_t id, std::size_t sl, std::size_t row, std::size_t lane, std::size_t plane) {
    return StreamCell::Valid(static_cast<std::uint8_t>(id*71 + sl*37 + row*13 + lane*5 + plane*113),
        lane == K-1, (id+1)*100000 + sl*1000 + row);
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
        if (t%11 == 5 || t%11 == 6) continue;
        const auto src = reverse ? StreamId::East(16) : StreamId::West(16);
        const auto dst = t%2 ? StreamId::East(20) : StreamId::West(20);
        jobs.push_back({t,100+t,SxmInstruction::VectorRotate({src.packed()},{dst.packed()},(3*t+1)%S,t%3 ? 2 : 1),false});
    }
    const auto end = transpose_end + 2*S + 2;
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
                const auto first=job.start+sl+(job.transpose ? K : S);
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
    SxmSlice slice(SxmStreamPortMap::SameDirection(0,1), SxmTransposeArchitecture::MemBuffered);
    const auto legacy=SxmInstruction::Transpose({{0},{1}},{{4},{5}});
    check(!slice.can_issue(legacy),"whole-matrix transpose unexpectedly active");
    bool rejected=false;
    try { slice.issue(legacy); } catch(const std::invalid_argument&) { rejected=true; }
    check(rejected && slice.idle(),"retired operation was not rejected");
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
    SxmSlice slice(SxmStreamPortMap::SameDirection(0,1), SxmTransposeArchitecture::MemBuffered);
    StreamRegisterFabric fabric(2);
    check(slice.transpose_architecture()==SxmTransposeArchitecture::MemBuffered,"wrong selected SXM");
    stream_run(slice,fabric,false);
    slice.reset(); fabric.reset();
    stream_run(slice,fabric,true);
    invalid_and_reset();
    std::cout << "single-array transpose + bounded rotate passed: S=" << S << " K=" << K
        << ", back-to-back blocks, gaps, concurrent T/P, planes, directions, tags, reset\n";
} catch(const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
