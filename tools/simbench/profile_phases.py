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
    Before, Loader, Dispatch, Routing, MxmInput, MxmComputeAndSync, MxmOutput,
    Vector, Mem, C2c, SR, Dma, Ddr, Paging, Trace, After, Count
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
        std::fprintf(log,"clock,edges,before,loader,dispatch,routing,mxm_input,mxm_compute_sync,mxm_output,vxm_quant_bridge,mem_sxm,c2c,sr,dma,ddr,paging,trace,after\n");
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


def instrument(cm, rt):
    cm, rt = Path(cm).resolve(), Path(rt).resolve()
    for root in (cm, rt):
        if any((p/".git").exists() for p in [root, *root.parents]):
            raise ValueError("extract a separate archive before instrumenting")
    folder = cm / "include/ftlpu"
    (folder/"simbench_phases.hpp").write_text(HEADER)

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
    patch(system, [
        ("        dispatch_phase(sinks);", "Dispatch"),
        ("        if (compute_frozen_) {\n            // Leave command",
         "@simtime::stats.mode = compute_frozen_?2:unsigned(icu_.compute_enabled()); ++simtime::stats.counts[simtime::stats.mode];"),
        ("            phase_ = CyclePhase::VxmEvaluated;", "Routing"),
        ("            routing_phase(sinks.icu);", "Routing"),
        ("            mxm_phase(sinks);", "MxmOutput"),
        ("            vxm_phase(sinks);", "Vector"),
        ("                if (c2cs_[hemisphere].has_value()) {\n                    evaluate_c2c", "@simtime::stats.stop(simtime::Mem);"),
        (route, "@simtime::stats.stop(simtime::C2c);"),
        ("                fabric.commit_cycle();", "SR"),
        ("        end_cycle_phase();", "Dma"),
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
