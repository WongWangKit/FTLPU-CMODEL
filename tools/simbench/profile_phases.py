"""Exclusive wall-time attribution in a disposable source extract.

No hooks in production. These measurements estimate opportunities and do not
participate in the speed comparison. Call from the extracted build root with
the two source directories as arguments.
"""
from pathlib import Path
import sys

HEADER = r"""
#pragma once
#include <cstdint>
#include <chrono>
#include <cstdio>
#include <cstdlib>

namespace simtime {
enum Phase {
    Before, Loader, PreMemIssue, MemIssue, Dispatch, Routing, MxmInput, MxmComputeAndSync, MxmOutput,
    VxmIn, Vxm1, Vxm2, VxmOut, Quant, Bridge, MemPrepare, MemOps, Mem, Sxm, C2c, Links, Commit, Dma, Ddr, Paging, Trace, After, Count
};
struct Profile {
    using Clock = std::chrono::steady_clock;
    unsigned mode{};
    Clock::time_point start;
    std::uint64_t counts[3]{}, sections[3][Count]{};
    void begin() { start = Clock::now(); }
    void stop(Phase tag) {
        const auto end = Clock::now();
        sections[mode][tag] += std::chrono::duration_cast<std::chrono::nanoseconds>(end-start).count();
        start = end;
    }
    ~Profile() {
        auto* path = std::getenv("SIMBENCH_PHASES");
        if (!path) return;
        auto* log = std::fopen(path,"w");
        if (!log) return;
        std::fprintf(log,"clock,edges,before,loader,pre_mem_icu,mem_icu,dispatch,routing,mxm_input,mxm_compute_sync,mxm_output,vxm_in,vxm1,vxm2,vxm_out,quant,bridge,mem_prepare,mem_ops,mem,sxm,c2c,links,commit,dma,ddr,paging,trace,after\n");
        for (unsigned m=0; m<3; ++m) {
            std::fprintf(log,"%s,%llu", m==0?"transport":m==1?"compute":"hold",
                         (unsigned long long)counts[m]);
            for (auto n: sections[m]) std::fprintf(log,",%llu", (unsigned long long)n);
            std::fputc('\n',log);
        }
        std::fclose(log);
    }
};
inline Profile stats;
} // namespace simtime
"""


def instrument(cm, rt, option=None):
    if option not in (None, '--serial', '--matched'):
        raise ValueError('pass CM RT [--serial | --matched]')
    cm, rt = Path(cm).resolve(), Path(rt).resolve()
    for root in (cm, rt):
        if any((p/".git").exists() for p in [root, *root.parents]):
            raise ValueError("extract a separate archive before instrumenting")
    folder = cm / "include/ftlpu"
    # A matched profile uses only the same outer boundaries before and
    # after packetization. All rows are added together for comparisons.
    matched = option == '--matched'
    header = (HEADER.replace('mxm_output,', 'mxm_total,').replace('bridge,', 'vxm_total,')
              if matched else HEADER)
    (folder/"simbench_phases.hpp").write_text(header)

    def patch(path, anchors):
        code = path.read_text()
        for line, phase in anchors:
            if code.count(line) != 1:
                raise ValueError(f"missing/nonunique {line}")
            if phase.startswith("@"):
                new = phase[1:] + "\n" + line
            else:
                new = line + "\n simtime::stats.stop(simtime::" + phase + ");"
            code = code.replace(line, new)
        path.write_text('#include "ftlpu/simbench_phases.hpp"\n'+code)

    patch(folder/"system/c2c_dma_system.hpp", [
        ("        program_loader_.tick(cycle_);", "@simtime::stats.begin();"),
        ("        program_loader_.tick(cycle_);", "Loader"),
        ("        program_loader_.observe_completion(cycle_);", "Ddr"),
    ])
    system = folder/"system/tsp_slice_system.hpp"
    route = ("                stage_selected_links(hemisphere, fabric);"
             if "stage_selected_links(" in system.read_text()
             else "                stream_layout_.topology.stage_active_routes(")
    # Parallel sides overlap. Time the single enclosing scope on the parent,
    # never accumulate worker-thread seconds into exclusive wall time.
    parallel = "tick_sides(" in system.read_text() and option is None
    if option and "tick_sides(" in system.read_text():
        # Side-local marks are only safe on the thread driving the edge.
        patch(system, [
            ("        dispatch_phase(sinks);",
             '@if (mxm_dispatch_.enabled()) throw std::logic_error("profile built for a single host thread");'),
        ])
    if option:
        patch(folder/"mem/mem_array.hpp", [
            ("        execute_current_instructions(fabric);", "@simtime::stats.stop(simtime::MemPrepare);"),
            ("        execute_current_instructions(fabric);", "MemOps"),
        ])
    patch(folder/"system/icu.hpp", [
        ("        for (std::size_t queue = 0; queue < kMemQueues; ++queue) {\n"
         "            queue_control_transport_ticked_[queue]=false;", "@simtime::stats.stop(simtime::PreMemIssue);"),
        ("        if (compute_enabled_)\n"
         "        for (std::size_t hemisphere = 0; hemisphere < hw::kHemispheres; ++hemisphere) {\n"
         "            const auto transpose = sxm_transpose_queues_[hemisphere].dispatch_next();",
         "@simtime::stats.stop(simtime::MemIssue);"),
    ])
    memory = [("        mem_sxm_commit_phase(sinks);", "Commit")] if parallel else [
        ("                    mems_[hemisphere].evaluate(fabric, trace);", "Mem"),
        ("                    mems_[hemisphere].evaluate_transport_only(fabric, trace);", "Mem"),
        ("                if (c2cs_[hemisphere].has_value()) {\n                    evaluate_c2c", "@simtime::stats.stop(simtime::Sxm);"),
        (route, "@simtime::stats.stop(simtime::C2c);"),
        ("                fabric.commit_cycle();", "@simtime::stats.stop(simtime::Links);"),
        ("                fabric.commit_cycle();", "Commit"),
    ]
    patch(system, [
        ("        dispatch_phase(sinks);", "Dispatch"),
        ("        if (compute_frozen_) {\n            // Leave command",
         "@simtime::stats.mode = compute_frozen_?2:unsigned(icu_.compute_enabled()); ++simtime::stats.counts[simtime::stats.mode];"),
        ("            phase_ = CyclePhase::VxmEvaluated;", "Routing"),
        ("            routing_phase(sinks.icu);", "Routing"),
        ("            mxm_phase(sinks);", "MxmOutput"),
        *([] if matched else [
            ("            transfer_mem_edges_to_vxm(sinks);", "VxmIn"),
            ("            transfer_vxm_to_mem_edges(sinks);", "VxmOut"),
            ("        transfer_unconsumed_streams_across_vxm(sinks);", "@simtime::stats.stop(simtime::Quant);"),
        ]),
        ("            vxm_phase(sinks);", "Bridge"),
        *memory,
        ("        end_cycle_phase();", "Dma"),
    ])
    if not matched:
        patch(folder/"vxm/slice.hpp", [
            ("    settled_ = clearing_edge && idle();",
             "@#ifdef FTLPU_EXPERIMENTAL_VXM_COLUMNS\n"
             "    simtime::stats.stop(command_.columns ? simtime::Vxm2 : simtime::Vxm1);\n"
             "#else\n    simtime::stats.stop(simtime::Vxm1);\n#endif"),
        ])
        patch(folder/"system/mxm_dispatch.hpp", [
            ("        const unsigned used = std::min(threads_, count);", "MxmInput"),
            ("            workers_[i-1]->finish();", "MxmComputeAndSync"),
        ])
    patch(rt/"runtime/src/runtime/cmodel_runtime.cpp", [
        ("    sinks.capture_mem_trace=mem_execution_trace_enabled_;", "@simtime::stats.begin();"),
        ("    tick_(sinks);", "@simtime::stats.stop(simtime::Before);"),
        ("    if (execution_trace_enabled_)\n        execution_trace_.sample(\n            system_, physical_cycles_-loaded_physical_cycle_, enabled, nullptr);", "@simtime::stats.stop(simtime::Paging);"),
        ("    ++physical_cycles_;\n    advance_common_transport();", "@simtime::stats.stop(simtime::Trace);"),
        ("    return enabled;\n}", "@simtime::stats.stop(simtime::After);"),
    ])


if __name__ == "__main__":
    instrument(*sys.argv[1:])
