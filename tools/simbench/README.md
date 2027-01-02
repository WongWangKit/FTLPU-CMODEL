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
| page | 52874d0 | Same model, SOFTWARE e3b9925 page builder |
| classify | 21c1fe7 | Canonical NaN handling and host register reuse |
| limbs2 | 4f58b78 | Lossless four-limb signed packet path |
| hotq | 4c181cd | Bounded MXM queues, bridge and ICU reuse |
| hotstore | df77a89 | Compact ICU clock state, reuse issue slots |
| wavephase | 6e8560c | Advance payload planes at array scope |
| pkt256 | 389c525 | AVX2 accumulation with a scoped FP environment |
| clockpgo | 389c525 | Separate GNU profile-guided build of pkt256 |
| portavx | d6ca3f0 | MSVC x64 AVX2 dispatch, Linux retest using the same GNU profile procedure |

For hotq, hotstore, wavephase, pkt256, clockpgo and portavx use SOFTWARE `89b1255`. For a CModel-only
control, build the same CModel with SOFTWARE `26ca26c`. These controls are
tagged newold, clockcm, clockwp and clockpk for the first four stages respectively. The reverse control oldnew uses
CModel `e0a63a7` with SOFTWARE `89b1255`. Keep the pre-existing DDR
model, queue limits and the hardware JSON identical. See the
[measured scope and evidence](../../docs/simulation-speed/README.md).

`FTLPU_SIM_MXM_THREADS` defaults to one. Setting it to four lets three
workers and the owner clock independent MXM arrays. The same workers
may service independent hemispheres outside the MXM phase. The host
joins them before the next dependent phase. A full-trace measurement
uses the same execution program as its off counterpart. Profile and
instrumentation builds are additional controls.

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
for stage in base pkt256; do
    bash "$B/build.sh" "$stage" 6
    export FTLPU_SIM_MXM_THREADS=1
    if [ "$stage" = pkt256 ]; then export FTLPU_SIM_MXM_THREADS=4; fi
    for mode in full off; do
        bash "$B/bench.sh" "$stage" "$mode" 20-25 "$stage-$mode" 12
        bash "$B/bench.sh" "$stage" "$mode" 20-25 "$stage-attention-$mode" attention
        bash "$B/bench.sh" "$stage" "$mode" 20-25 "$stage-ffn-$mode" ffn
        bash "$B/bench.sh" "$stage" "$mode" 20-25 "$stage-block1-$mode" 6
    done
done
python3 "$B/collect.py" --verify-sources logs/timing.json {base,pkt256}{,-attention,-ffn,-block1}-{full,off}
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

## Append a validated batch

For a long-running experiment, use a separate report for every completed
batch. Collect all new tags with their original controls in the same call.
Do not collect a partial batch over the historical results file. To append
a batch with `--verify-sources` evidence, run the following in the scratch
directory, after the control and both new runs have exited successfully.

```bash
python3 "$B/collect.py" --verify-sources logs/new.json {base,portavx}-{full,off}
python3 "$B/merge.py" logs/timing.json logs/new.json
python3 "$B/board.py" logs/timing.json logs/index.html
node "$B/test_dashboard.cjs" logs/index.html
```

The merge is idempotent. It checks the chain and source evidence, run
identity, original host and mode, package boundaries, outputs, pages, edge
signatures, traces, utilization and timing before replacing the report.
A changed run under an existing tag is an error. Audit-only observations
may be retained without a same-host control but cannot contribute timing
ratios. Archive the raw runs independently for offline verification.
The snapshot can be regenerated with `--phases`, `--rows`, `--workers` and
`--msvc` when those separate reports are available.

## Optional GCC profile-guided host build

For GCC 11 use a fresh source copy such as `src/clockpgo/{cm,rt}`. Use the
same sources as the uninstrumented run and a verified standalone full-trace
FFN from the original simulator. Run from the same scratch directory.

```bash
bash "$B/profile_build.sh" clockpgo 8 base-ffn-full 4
export FTLPU_SIM_MXM_THREADS=4
for mode in full off; do
    bash "$B/bench.sh" clockpgo "$mode" 20-25 "clockpgo-$mode" 12
done
python3 "$B/collect.py" --verify-sources logs/host-pgo.json {base,clockpgo}-{full,off}
```

The CPU argument pins one execution of the FFN to collect branch counts.
Its program comes from the frozen packages. The wrapper checks cycles, page
events, raw output and trace hashes before using the counts. Both builds
disable FP contraction. The first uses atomic profile updates. The second
rebuilds the same object paths with partial training so unvisited functions
keep normal optimization. Keep the build and source directories fixed.
Check `logs/clockpgo.use.log` for missing counts and compiler diagnostics.
The generate and use times, training process time, and normal run time are
separate measurements. The collector rejects the reserved `train-` tags.
Training metadata and the checksum list are in `build/clockpgo/pgo`.
Use a separate fresh `auditio-` stage if collecting physical edge hashes.

## Independent audit and profiling

For a physical audit with endpoint records, prepare fresh extracted copies
named `auditio-base` and `auditio-pkt256`. Run both modes with tags matching
the stage names followed by `-full` and `-off`. The builder adds passive observers in the extracted copies only.
Each edge records the physical clock and five triples of two ordered 64-bit
signatures and a field count in edge.bin. These cover DDR requests, payloads,
grants, completions, refreshes, MEM operations at each tile, MXM launch and
accumulator events, returned payloads, VXM issued and active stages, stream
consumption, outputs, SXM status, SR counts and compute enable/hold.
Also inspect edge.bin.issues.tsv for physical C2C and SXM launches. Each
record identifies the endpoint, PC, queue-local clock, physical edge and
opcode-specific fields. The signatures cover selected signals. The
benchmark does not copy every SRAM bit every cycle. The ordinary output
and trace comparisons are independent. Do not time these audit binaries for
the performance table.

On x86-64 Linux the profiler is a separate non-PIE executable. Use a tag
starting with `prof`, then run `python3 "$B/profile_report.py" build/page/runtime/runner-profile runs/prof-example-full/prof.pc`.
SIGPROF samples executable PCs at 3 ms of CPU time per tick. Percentages are
sample shares, not mutually exclusive wall-clock phases. Unresolved shared
library PCs remain unassigned. Only the ordinary executable is eligible for
performance records.

## Audit commands

Run in the same private fixture directory as the ordinary measurements.
Extract each audit source once into a clean directory before building.

```bash
for name in auditio-base auditio-pkt256; do
    bash "$B/build.sh" "$name" 4
    export FTLPU_SIM_MXM_THREADS=1
    if [ "$name" = auditio-pkt256 ]; then export FTLPU_SIM_MXM_THREADS=4; fi
    for mode in full off; do
        bash "$B/bench.sh" "$name" "$mode" 20-25 "$name-$mode" 12
    done
done
for mode in full off; do
    cmp runs/auditio-{base,pkt256}-$mode/edge.bin
    cmp runs/auditio-{base,pkt256}-$mode/edge.bin.issues.tsv
done
python3 "$B/collect.py" --verify-sources logs/audit.json auditio-{base,pkt256}-{full,off}
python3 "$B/archive.py" logs/evidence.zip {base,pkt256}-{full,off}
python3 "$B/archive.py" logs/evidence.zip
```

Keep each run immutable. The full artifact tree contains the launched ICU
images and actual runtime pipeline. The archive stores its relative-path
manifest and deduplicated diagnostics without the model tensors. A new
machine needs its own original control for each case and trace mode.

## Verify already downloaded receipts

```bash
python3 "$B/check_receipts.py" pkt256-evidence.zip base-pkt256-long.zip --receipt receipt.json
```

This runs both ZIP validators, checks GNU time records, CPU affinity,
package intervals and page histories, and recomputes the full diagnostic
windows directly from the archived pipeline CSVs. Identical traces are
parsed once per digest and duration. The archives retain output hashes
instead of model tensors. Checking new numerical outputs still requires the
frozen input fixtures and running the simulator.

## CPU fallback and stress verification

On the Xeon hosts, the following optional procedure verifies the AVX2 path
without changing the vector width of the modeled device. The fresh tree and
the mask report are distinct from the production sources. Never overwrite a
measured executable. The siblings `novnni` and `scalar` can be generated
with different destination names. The feature mask controls dispatch only.
This does not measure a different host.

```bash
python3 "$B/host_cap.py" pkt256 p256avx2 avx2
bash "$B/build.sh" p256avx2 4
export FTLPU_SIM_MXM_THREADS=4
for mode in full off; do
    bash "$B/bench.sh" p256avx2 "$mode" 20-25 "p256avx2-$mode" 12
done
python3 "$B/collect.py" --verify-sources logs/host.json {base,p256avx2}-{full,off}
```

For the separate endpoint test, copy the same uninstrumented source tree
into a fresh `auditio-p256avx2` directory. Run the audit commands above on
that tree and compare both streams to the original. Use matching targets
and thread settings. To run the DDR comparison, build the LPU32 NVX1
reference in `build/test-credit-32v1`. The MAX reference header is under
`build/base`. Compile the **same** 32-seed driver against each checkout.

```bash
mkdir -p logs/replay32
for target in test-credit-32v1 base; do
    for v in baseline pkt256; do
        key=pkt256-$target-$v
        g++ -std=c++20 -Wall -Wextra -Werror -O2 -Ibuild/$target/generated/include \
            -Isrc/$v/cm/include "$B/ddr_replay.cpp" -o "build/$key"
        "build/$key" > "logs/replay32/$key.txt"
    done
    cmp logs/replay32/pkt256-$target-{baseline,pkt256}.txt
done
```

For the CTest comparison save full CTest logs in
`logs/test-pkt256-{32v1,32v2,max-fifo32v1,max-fifo32v2}-final.log`.
Use the corresponding target JSON, `FTLPU_DDR_TIMING=AUTO`, `-O2 -UNDEBUG
-ffp-contract=off` and enable experimental columns and all-special only
for the v2 configurations. Preserve failures. Pass the four reference
logs in the same order to `--baseline`.

```bash
python3 "$B/check_matrix.py" pkt256 logs/pkt256-matrix.json \
    --replay-dir logs/replay32 --endpoints --audit-stage pkt256 \
    --baseline logs/{32v1,32v2,max-fifo32v1,max-fifo32v2}-original.log
```

## Long sequence and dashboard

The separate `fixtures/rows` archive needs `proof.json`, `rows.json`
and all the files authenticated by that proof. This is the isolated FFN,
with real sequence length and synthetic activations. The example runs
serially. Independent single-thread baseline requests may be split over
disjoint cores and request indices. Sum the process wall times in that
case for the single-request metric. Measure pool wall time separately. Exclude compilation,
profiling builds and scheduler wait time from all speed comparisons.

```bash
for mode in full off; do
    python3 "$B/row_bench.py" base "$mode" base 2 1 {0..23}
    python3 "$B/row_bench.py" pkt256 "$mode" pkt256 20-25 4 {0..23}
done
python3 "$B/row_report.py" logs/rows.json base pkt256
python3 "$B/row_archive.py" logs/base-pkt256-long.zip base pkt256
python3 "$B/row_archive.py" logs/base-pkt256-long.zip
python3 "$B/board.py" logs/timing.json logs/index.html --rows logs/rows.json
node "$B/test_dashboard.cjs" logs/index.html
```

Add `--phases logs/phases.json` to the board command for separately
validated phase measurements from `phase_report.py`. Use `--verify-sources`
whenever collecting timing records. Build each stage at most once per tag.
A repeated trial uses the existing binary and a new **run** tag.

For an additional fixed-core throughput comparison, run the following
once per build. Keep the two CPU lists disjoint. Use a fresh tag each time.
The local baseline measurements used `base` as both stage and tag. The
new measurements used `portavx` as stage and `portavx6` as tag.

```bash
stage=portavx tag=portavx6
pids=()
for mode in full off; do
    if [ "$mode" = full ]; then pins=(3 4 5 6 7 24); else pins=(8 9 10 11 26 27); fi
    for i in {0..5}; do
        nice -n 5 python3 -B "$B/row_bench.py" "$stage" "$mode" "$tag" "${pins[i]}" 1 \
            "$i" "$((i+6))" "$((i+12))" "$((i+18))" > "logs/rows-$tag-$mode-$i.log" 2>&1 &
        pids+=("$!")
        sleep 1
    done
done
for p in "${pids[@]}"; do wait "$p" || exit 1; done
python3 -B "$B/row_report.py" logs/pool.json base portavx6
python3 -B "$B/row_cohort.py" logs/pool.json logs/workers.json base portavx6
python3 -B "$B/board.py" logs/timing.json logs/index.html --rows logs/pool.json --workers logs/workers.json
```

The worker report checks all per-request clocks and counter records, CPU
assignments, output hashes, page histories and trace identities. It times
each mode separately from its first launch to its last verified output.
The CPU percentage adds user and system time for the whole pool. Peak
RSS refers to the largest process. Aggregated cycles/s is a host throughput
measurement and does not change the device utilization denominator.


## Windows x64 host check

Use a Developer PowerShell with the x64 MSVC compiler, CMake and Ninja on
PATH. Keep the same two trees and frozen `fixtures/rows` folder in the
scratch directory. The recorded builds used MSVC 14.51.36231, CModel
`d6ca3f0`, SOFTWARE `89b1255` and no global AVX2 flag. Use the current
bench scripts as `$B`. The scalar control disables the handwritten dot
product acceleration in the optimized simulator. It does not roll back
other stages.

```powershell
$B = "$PWD/cm/tools/simbench"
$opts = @('-G','Ninja','-DCMAKE_BUILD_TYPE=Release',
  '-DCMAKE_TRY_COMPILE_CONFIGURATION=Release','-DFTLPU_BUILD_COMPILER=OFF',
  "-DFTLPU_CMODEL_DIR=$PWD/cm",
  "-DFTLPU_HARDWARE_CONFIG=$PWD/cm/config/ftlpu-max-fifo32.json",
  '-DFTLPU_DDR_TIMING=BANKED','-DFTLPU_EXPERIMENTAL_VXM_COLUMNS=ON',
  '-DFTLPU_EXPERIMENTAL_VXM_ALL_SPECIAL=ON','-DFTLPU_EXPERIMENTAL_PAGE_HOLD=ON',
  '-DFTLPU_EXPERIMENTAL_VXM_FP32_IO=ON')
cmake -S rt -B ms-scalar @opts '-DCMAKE_CXX_FLAGS=/DWIN32 /D_WINDOWS /EHsc /DFTLPU_SCALAR_DOT=1'
cmake -S rt -B ms-packet @opts
foreach ($build in 'ms-scalar','ms-packet') {
  cmake --build $build --target resident_stage_pair_runner --parallel 1
  if ($LASTEXITCODE) { throw "Build failed in $build" }
}
python -B "$B/windows_row.py" ms-scalar winrows/scalar-f23 full 23 --threads 1
python -B "$B/windows_row.py" ms-packet winrows/packet-f23 full 23 --threads 1 --reference winrows/scalar-f23
python -B "$B/windows_row.py" ms-packet winrows/packet-o23 off 23 --threads 1
python -B "$B/windows_row.py" ms-scalar winrows/scalar-o23 off 23 --threads 1
python -B "$B/windows_report.py" cm/docs/simulation-speed/rows.json windows.json --full winrows/scalar-f23 winrows/packet-f23 --off winrows/scalar-o23 winrows/packet-o23
```

The launcher uses below-normal priority and inherits the CPU affinity of the
terminal. Each destination must be new. Keep the four run directories, the
fixture and the build trees until the report has rechecked the artifacts.
Its reference to the Linux run is limited to the device record. It never
forms a throughput ratio between hosts. Pass `--msvc windows.json` to
`board.py` to include the report.
