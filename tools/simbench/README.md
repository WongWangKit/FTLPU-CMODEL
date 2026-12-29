# CModel equivalence and speed bench

Use Linux, GCC 11+ with C++20, CMake, Ninja, Python 3.10+, GNU time, and taskset.
Open [the offline snapshot](../../docs/simulation-speed/index.html) directly in a browser.
The JSON next to it is the machine-readable source. Do not compare runs across
different programs, input manifests, machines, hardware profiles or trace modes.

## Frozen inputs

Use a separate scratch directory. Extract the original CModel
`e0a63a78cec8928f4b67e06735719ac698756e5b` to `src/baseline/cm` and
`src/base/cm`. For each stage, extract the appropriate CModel to
`src/$stage/cm` and its SOFTWARE checkout to `src/$stage/rt`.
The common runtime measurement harness is SOFTWARE `26ca26c` based on
`38f7817d01c14dfc127814ebb86618a430c08c4b`. All runs, including the original,
use identical timing and diagnostic switches. Full is the default. Off removes
diagnostic collection and file exports, retaining model execution, DDR and output.
The alternate page-building host path starts at SOFTWARE `e3b9925`.

| Stage | CModel | Change |
|---|---|---|
| base | e0a63a7 | Pinned reference |
| idleb | d8d2a12 | Empty MXM drain and idle gating |
| fabricb | 3400fdd | Sparse fabric, active banks |
| arrayb | 545b55f | In-place clock, ring buffers |
| simd | 61fc255 | Aligned integer SIMD dot |
| packet | 52874d0 | Native packet cells, narrow exact accumulation |
| page | 52874d0 | Same model, new SOFTWARE page builder |

The two-block image fixture is the unmodified W8A16 S320 L00 and L01
12-package chain at `fixtures/image`. Retain its original launch files
and oracles. SHA-256 of chain.json
`b13131305e38241947b46d3180ad218fe857faba5f5fa23c03cd58c2d6014070`.
The private archive is not part of the repository. Verify every entry in
`chain.json["sources"]` before launching. The separate FFN and attention
cases materialize the same predecessor bytes from the fixture and do not
time that setup. The continuous run uses actual device DDR handoffs.
Single-package and chained cycle counts differ. No stepping, tracing or
profiling switches change the clock frequency, memory timing or tile shape.

## Reproduce

Run from the scratch directory. Use different free CPU cores for concurrent
runs, keep the host identical within a comparison and avoid other jobs.
Set `B` to the absolute path of this tools directory. Use fresh tags.

```bash
set -eu
mkdir -p logs
python3 "$B/standalone.py" fixtures/image fixtures/standalone
for stage in base page; do
    bash "$B/build.sh" "$stage" 6
    for mode in full off; do
        bash "$B/bench.sh" "$stage" "$mode" 3 "$stage-$mode" 12
        bash "$B/bench.sh" "$stage" "$mode" 3 "$stage-attention-$mode" attention
        bash "$B/bench.sh" "$stage" "$mode" 3 "$stage-ffn-$mode" ffn
    done
done
python3 "$B/collect.py" logs/timing.json {base,page}{,-attention,-ffn}-{full,off}
python3 "$B/board.py" logs/timing.json logs/index.html
node "$B/test_dashboard.cjs" logs/index.html
```

The last argument of bench.sh may also be 1 (first modulation) or 6
(first complete block). Compare like for like. Timings use the whole process
wall clock, including final diagnostic readback. Device utilization separately
excludes the last readback. Input to ready, net invocation, pure page waits and
physical-issue overlap are derived from the full trace. All counters are
unions, including repeated and strided intervals. The collector checks all
outputs against the frozen oracle, compares the page event log and checks the
complete trace tree including ICU images byte for byte via a sorted SHA-256
manifest. A missing comparison never supplies an inferred speed-up.

## Independent audit and profiling

For audit, prepare two extra extracted copies named `auditbase` and
`audit<stage>`. Build and run full with tags matching the stage names plus
`-full`. The builder adds passive observers in the extracted copies only.
Each edge records the physical clock and five triples of two ordered 64-bit
signatures and a field count in edge.bin. These cover DDR requests, payloads,
grants, completions, refreshes, MEM operations at each tile, MXM launch and
accumulator events, returned payloads, VXM issued and active stages, stream
consumption, outputs, SXM status, SR counts and compute enable/hold.
Use `cmp` and the collector to compare the binary records. These are signatures
of selected signals, not a snapshot of every bit of SRAM. The ordinary output
and trace comparisons are independent. Do not time these audit binaries for
the performance table.

On x86-64 Linux the profiler is a separate non-PIE executable. Use a tag
starting with `prof`, then run `python3 "$B/profile_report.py" build/page/runtime/runner-profile runs/prof-example-full/prof.pc`.
SIGPROF samples executable PCs at 3 ms of CPU time per tick. Percentages are
sample shares, not mutually exclusive wall-clock phases. Unresolved shared
library PCs remain unassigned. Only the ordinary executable is eligible for
performance records.
