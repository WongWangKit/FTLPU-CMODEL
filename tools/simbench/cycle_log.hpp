// Test-only passive observers. Installed only in temporary audit builds.
// Signatures are computed in simulation order. No host address or padding
// participates. The profiled and timed binaries do not contain these hooks.
#pragma once
#include <array>
#include <string>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <type_traits>
#include <vector>
#include <bit>
#include <cstddef>

namespace simbench {
using U = std::uint64_t;
struct Digest {
    U a=0xcbf29ce484222325ull,b=0x6a09e667f3bcc909ull,n=0;
    void word(U v) {
        ++n;
        a = (a ^ v) * 0x100000001b3ull;
        b = std::rotl(b + 0x9e3779b97f4a7c15ull + v, 29) * 0xd6e8feb86659fd93ull;
    }
    template<class... Args> void operator()(Args... args) {
        (word(static_cast<U>(args)), ...);
    }
    template<class Values> void list(const Values& values) {
        for (auto v : values) (*this)(v);
    }
    template<class Packet> void packet(const Packet& p) {
        for (const auto& row : p.payload) list(row);
    }
};
inline Digest ddr, mem, mxm, vxm, system_edge;
inline thread_local U side;
// Keep the historical east-then-west digest order even with concurrent
// private MEM engines. Only the west task writes this scratch and the main
// thread drains it after the edge barrier, before either side can issue again.
inline std::vector<std::array<U,17>> west;
struct Sink {
    std::FILE *out=nullptr;
    explicit Sink(const char* suffix = "") {
        auto *name=std::getenv("SIMBENCH_EVENT_FILE");
        if (!name || !(out=std::fopen((std::string(name)+suffix).c_str(),"wb"))) std::abort();
    }
    ~Sink() { if (std::fclose(out)) std::abort(); }
};
// Log accepted endpoint commands, including those active during compute
// freezes. The edge ordinal spans the entire session, independent of each
// queue's local clock. This companion file leaves the v1 row ABI intact.
inline U edge_number{};
inline Sink& endpoint_log() {
    static Sink sink(".issues.tsv");
    return sink;
}
template<class Queue, class... Detail>
inline void endpoint(U side_id, const char* kind, const Queue& q, Detail... fields) {
    static Sink& sink = endpoint_log();
    const auto& t = q.last_trace();
    const auto emit = [&](U v) {
        if (std::fprintf(sink.out, "\t%llu", static_cast<unsigned long long>(v)) < 0)
            std::abort();
    };
    if (std::fprintf(sink.out, "%llu\t%s", static_cast<unsigned long long>(edge_number), kind) < 0)
        std::abort();
    emit(side_id);
    emit(t.cycle);
    emit(t.issue_pc.value_or(~std::size_t{}));
    (emit(static_cast<U>(fields)), ...);
    if (std::fputc('\n', sink.out) == EOF) std::abort();
}

template<class Mem>
inline void issue(U s, U b, U t, const Mem& op) {
    if (side == 1) {
        west.push_back({side,s,b,t,op.address,op.stream,U(op.opcode),op.map_stream,
            op.preserve_stream,op.transport_generation,op.transport_launch,
            op.diagonal_phase,op.routing_owner,op.routing_transfer,
            op.expert_task_generation,op.expert_task_id,op.delay3});
        return;
    }
    mem(side,s,b,t,op.address,op.stream,op.opcode,op.map_stream,
        op.preserve_stream,op.transport_generation,op.transport_launch,
        op.diagonal_phase,op.routing_owner,op.routing_transfer,
        op.expert_task_generation,op.expert_task_id,op.delay3);
}
template<class Units, class Vector, class Fabrics, class Switches>
inline void observe(const Units& units, const Vector& vec, const Fabrics& sr, const Switches& sxm) {
    for (const auto& insn : west) mem.list(insn);
    west.clear();
    for (auto& unit:units) {
        const auto& o=unit.core().output();
        mxm(o.fault);
        mxm.list(o.enqueue_ready); mxm.list(o.launch_ready); mxm.list(o.launched);
        for (const auto& c:o.weight_consume) {
            // This is the per-stream lane mask, not just the instruction.
            U i=0;
            for (auto mask:c) {
                if (mask) mxm(i,mask);
                ++i;
            }
            mxm(~U{});
        }
        for (auto* bus: {&o.top,&o.returned}) {
            for (const auto& batch:*bus) {
                mxm(bool(batch));
                if (batch) for (auto& v:*batch) mxm(v.bits,v.tag,v.alignment_lost);
            }
        }
        for (const auto& r:o.result) {
            mxm(r.bf16,r.fault,r.address,r.tag,bool(r.values));
            if (r.values) mxm.list(*r.values);
            for (const auto& ev:r.bank) mxm(ev.valid,ev.write,ev.row);
        }
    }
    for (U i=0;i<Vector::kTileCount;++i) {
        const auto& o=vec.tile_output(i);
        vxm(o.issued_stages,o.arithmetic_stages,o.execute_ready,o.configure_ready,o.done,o.fault);
        vxm.list(o.consume); vxm.list(o.valid);
        for (U j=0;j<o.valid.size();++j) if (o.valid[j]) vxm.list(o.bytes[j]);
    }
    for (const auto& f:sr) {
        const auto& a=f.last_cycle_activity();
        system_edge(a.staged_writes,a.east_staged_writes,a.west_staged_writes,a.c2c_staged_writes);
    }
    for (const auto& s:sxm) system_edge(s.cycle(),s.idle());
}
template<class Dram> inline void edge(U cycle,bool frozen,bool enabled,bool held,const Dram& dram) {
    static Sink sink;
    system_edge(cycle,frozen,enabled,held);
    for (auto& g:dram.grants())
        ddr(7,g.request,g.address,g.issue,g.command,g.ready,g.service,g.port,g.channel,
            g.bank,g.bytes,g.hit,g.distance,g.write,g.tail);
    ddr.list(dram.refresh_counts());
    const U row[] = {cycle,ddr.a,ddr.b,ddr.n,mem.a,mem.b,mem.n,
        mxm.a,mxm.b,mxm.n,vxm.a,vxm.b,vxm.n,system_edge.a,system_edge.b,system_edge.n};
    if (std::fwrite(row,sizeof(row),1,sink.out)!=1) std::abort();
    ++edge_number;
    ddr={};mem={};mxm={};vxm={};system_edge={};
}
}
