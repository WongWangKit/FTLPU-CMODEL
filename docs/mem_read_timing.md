# MEM read timing

[MemArrayModel](../include/ftlpu/mem/mem_array.hpp) selects `ReadTiming` at construction.
The horizontal group size `stream_topology.bindings.mem.slices_per_group` is independent of the vertical Superlane count.

## Main

`TspSliceSystem` and the default `MemArrayModel` use `ReadTiming::Main`.
A read samples SRAM and stages the SR output in the same `evaluate()` call.
The fabric then commits that output. MEM checks transport provenance and accounts for SRAM commits in both modes.

## Explicit registered-read mode

```cpp
ftlpu::MemArrayModel mem(
    ftlpu::MemStreamPortMap::BetweenBoundaries(),
    ftlpu::MemArrayModel::MissingStreamPolicy::Error,
    ftlpu::MemArrayModel::ReadTiming::RegisteredR1);
```

- At A, SRAM data/address/tile/stream/tag are captured in `read_responses()`.
- At the next evaluate, the captured response is staged for fabric commit B;
  SRAM is not reread. `staged_read_responses()` is an observation, not another stage.
- Write/WriteTap sampling and consumption do not change.
- `idle()`, `compute_idle()` and `transport_idle()` include the corresponding
  pending R1 read responses. Staged responses belong to the fabric's lifecycle.
- Reset clears pending responses and observation/commit counts, retaining the
  selected mode; execution reset preserves SRAM.
- In Main mode, both response views are empty. Execution trace remains at the
  SRAM sampling cycle in either mode and does not control correctness.

An R1 consumer schedule must allow one extra edge for the read response.

## Local MEM profiles and tests

`config/mem-profiles/ftlpu-lpu{16,32,64}.json` preserve the local 2/4/8-tile,
52-slice, two-bank, 1024/2048/2048-row geometry and four slices per horizontal
group. Read timing is selected at the MEM interface.

- `unit.mem.array` tests Main; `unit.mem.array_r1` runs the same cases explicitly in R1.
- `unit.mem.sync_read` retains the local R1 phase/snapshot/throughput/reset tests.
- `unit.mem.read_mode` compares both timings, tail idle domains, trace-disabled
  transport commit counters, reset and missing/wrong-provenance payload rejection.
- `unit.mem.replay_copy` checks the Main-mode schedule.

The R1 tests cover the MEM interface. Whole-chip schedules use Main.
