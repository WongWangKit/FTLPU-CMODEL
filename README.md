# FTLPU-CMODEL

The whole-chip VXM now uses native tiles and resident controllers, including
8-cycle special functions, FP32 two-beat SR transfers and MoE integration.
See the [native VXM integration guide](docs/native_vxm_system.zh-CN.md).

Native projection, SwiGLU, RMSNorm, masked Softmax, FFN and quantized-KV attention
are available through `ftlpu/kernels/native.hpp`. Current integration tests build
by default; archived codec tests use a separate profile when explicitly enabled.
See [compatibility and regression scope](docs/native_compatibility.zh-CN.md).

[English](README.md) | [简体中文](README.zh-CN.md)

## Current RTL block models

Use `#include "ftlpu/cmodel.hpp"` and `ftlpu::CModel` for the current MEM,
MXM and VXM replacement blocks. The default target is
[`config/ftlpu-rtl-lpu32.json`](config/ftlpu-rtl-lpu32.json): BF16/FP32 MXM,
1024 accumulator rows, MEM 1/3-cycle command hops and native VXM instructions.
Primitive MXM/MEM words contain no COUNT; repetition belongs to the macro layer.
See [RTL alignment and timing](docs/rtl_alignment.md) for the API, instruction
fields, cycle convention, differential tests and integration boundaries.
See the [documentation index](docs/README.md) for the shared MXM, MEM and VXM hardware references.

```powershell
cmake -S . -B build-rtl
cmake --build build-rtl --config Release
ctest --test-dir build-rtl -C Release --output-on-failure
```

`TspSliceSystem` now connects the same native three-cycle MXM core to the
local MEM/SXM stream network, ICU and MoE task executor. Its five instruction
streams replace the old one-hop MXM interface. MEM `delay3` is supported by
ordinary instructions and macro queues. See the
[whole-chip/MoE API and timing guide](docs/native_mxm_system.zh-CN.md).

The architecture and workload results below are archived descriptions of the
retired MXM ISA. Native kernel entry points have been restored with new schedules;
the original full-size schedules are retained in `tests/archive/`. Historical
performance results do not describe the new bounded regression fixtures.

The project is inspired by public Groq LPU/TSP material, but it is not a
bit-accurate implementation of private Groq hardware or ISA. Its purpose is to
provide a concrete target for dataflow scheduling and future compiler work.

## Legacy Architecture Snapshot

| Block | Current model |
| --- | --- |
| Vector shape | 4 tiles/superlanes x 8 lanes = 32 elements |
| Streams | 32 eastward + 32 westward streams, one byte per register |
| MEM | 52 slices per hemisphere, two bank queues per slice, 208 ICU queues total |
| SRAM | Native LPU32: two 2048-row single-port banks per slice (128 KiB per slice) |
| Accumulators | Legacy target: result length 32, depth 128 (4 contexts); native target: depth 1024 |
| MXM | Native BF16/INT8 datapath, three-cycle superlane input spacing |
| MXM weights | Two buffers; separate parameter, load, dequant, compute and backend streams |
| VXM | One central native slice; 16 ALUs per lane, resident command controller, 2/4/8-stage mirrored chains |
| SXM | One four-tile slice per hemisphere for Transpose/Permute |
| ICU | 208 MEM queues; native MXM/VXM program queues; SXM and C2C/DMA queues |

The fixed full-chip topology is:

```text
MXM2/MXM3 <-> SXM.W <-> MEM.W <-> VXM <-> MEM.E <-> SXM.E <-> MXM0/MXM1
```

Each hemisphere uses local stream-register columns `sreg0..sreg15`.
`sreg0` is next to VXM, MEM occupies the thirteen groups between
`sreg0..sreg13`, C2C attaches at `sreg13`, and SXM spans `sreg14` to the MXM
boundary at `sreg15`.

Stream reads are broadcast-capable: multiple functional units may consume the
same register value in one cycle. A consumed value no longer propagates
passively, and multiple producers still cannot write different values to the
same stream register.

## Execution Model

Whole-system workloads follow an offline-only contract:

1. Initialize external input data in MEM before cycle 0.
2. Generate the complete instruction timeline and enqueue every ICU queue.
3. Start the clock and call only `TspSliceSystem::tick()`.
4. Read final MEM state and compare it with a software golden model.

`kernels::Native` prepares successive input tiles at drained program boundaries.
Each tile follows the clocked execution contract above; host preparation time
is outside its device cycle count.

MEM, MXM, VXM, and SXM instructions must meet their stream operands in the same
cycle. Each MEM slice has independent bank-0 and bank-1 queues. A bank is
single-port and performs at most one read or write per tile per cycle; the two
banks may operate concurrently. Queue-local `NOP N` and `Repeat n,d` commands
encode delays and regular instruction trains. MEM repeats may also apply a
signed address stride.

## Current Workload Validation

| Test mode (`native_kernel_test`) | Shape / behavior |
| --- | --- |
| `projection` | `[3,35] x [35,37]`, tails and accumulator across K tiles |
| `swiglu` | 71 FP32 elements and residual addition |
| `rmsnorm` / `softmax` | `[5,35]` normalization / `[5,13]` masked softmax |
| `ffn` / `attention` | `[3,35]` FFN with intermediate 37 / quantized KV attention |
| `decode_attention` | one query, 129 KV entries |
| `layer` | continuous RMSNorm, Q/attention/O, residual, RMSNorm, FFN, residual |
| `ffn_full` (opt-in) | `[1,576] -> [1,1536] -> [1,576]` |

MEM/SXM, native MXM/VXM, DMA, program loading, and MoE have separate integration
regressions. See [compatibility and validation boundaries](docs/native_compatibility.zh-CN.md).
The former IS/Direct16 and compact VXM schedules are historical references;
their cycle counts and full-model performance claims do not describe this build.

## Legacy Build

The legacy hardware target is defined in
[`config/ftlpu-lpu32.json`](config/ftlpu-lpu32.json). CMake validates this file
and generates the compile-time constants used by fixed-size CModel structures.
Select another compatible target at configure time with
`-DFTLPU_HARDWARE_CONFIG=<target.json>`. FTLPU-SOFTWARE uses the same cache
variable and JSON file, so changing physical geometry requires reconfiguring
and rebuilding both projects.

The current Windows build is tested with Visual Studio 2026 Community:

```powershell
cmake -S . -B build-vs2026 `
  -G "Visual Studio 18 2026" `
  -A x64 -DFTLPU_HARDWARE_CONFIG=config/ftlpu-lpu32.json -DFTLPU_BUILD_LEGACY_TARGETS=ON
cmake --build build-vs2026 --config Release
ctest --test-dir build-vs2026 -C Release --output-on-failure
```

For another CMake generator:

```powershell
cmake -S . -B build -DFTLPU_HARDWARE_CONFIG=config/ftlpu-lpu32.json -DFTLPU_BUILD_LEGACY_TARGETS=ON
cmake --build build
ctest --test-dir build --output-on-failure
```

Run the two largest regressions directly:

```powershell
build-vs2026\Release\dual_hemisphere_w8a16_swiglu_test.exe
build-vs2026\Release\smollm2_attention_test.exe
```

Whole-system logging is disabled by default because per-cycle traces are
expensive. Small tests and demos can provide `TspSliceSystem::LogSinks` for
separate ICU, MEM, MXM, VXM, SXM, and system logs.

### Selecting the SXM transpose engine

Set the top-level field `sxm.transpose_architecture` in the hardware JSON
passed to CMake with `-DFTLPU_HARDWARE_CONFIG=<profile.json>`. Its default
is `mem-buffered`. This uses local transpose and vector rotation with
compiler-scheduled MEM for inter-block exchange. Set the field to `fifo`
to enable full-matrix SR-to-SR transpose on each hemisphere as well.
The FIFO and local stream operations share the slice and must drain before
switching between the two.

For a vector width of N, the FIFO accepts a new N-by-N transpose every N
cycles using two consecutive byte streams. On LPU32 (4 superlanes with 8
lanes each), SL0 emits the first output at issue + 32. Assemble the raw
macro for the transpose ICU using the current CModel codec. Build
`sxm_fifo_transpose_test` and `sxm_single_array_test`, then run
`ctest --test-dir <build> -R "unit.sxm.(fifo_transpose|single_array)"`.

The no-log path skips MEM/VXM/SXM trace construction. SRAM geometry comes from
the hardware target JSON. The explicit legacy target uses 8192 bank-local rows at
32 bytes per row, giving 256 KiB per bank and 512 KiB per MEM slice. Backing
storage is allocated lazily in 4 KiB pages.

## Schedule Diagrams

- [W8A16 projection pipeline](docs/figures/w8a16_projection_pipeline.svg)
- [Full FFN pipeline](docs/figures/w8a16_swiglu_pipeline.svg)
- [Full FFN detailed ICU schedule](docs/figures/w8a16_swiglu_schedule_detail.svg)
- [SmolLM2 attention pipeline](docs/figures/smollm2_attention_pipeline.svg)
- [Attention optimization comparison](docs/figures/smollm2_attention_pipeline_optimization.svg)
- [Attention detailed ICU schedule](docs/figures/smollm2_attention_schedule_detail.svg)

Regenerate the FFN schedule:

```powershell
$env:FTLPU_SCHEDULE_TRACE = "$PWD\logs\w8a16_swiglu\schedule.csv"
$env:FTLPU_SCHEDULE_TRACE_ONLY = "1"
build-vs2026\Release\dual_hemisphere_w8a16_swiglu_test.exe
python scripts\render_swiglu_schedule_trace.py `
  logs\w8a16_swiglu\schedule.csv `
  docs\figures\w8a16_swiglu_schedule_detail.svg
```

Regenerate the attention schedule:

```powershell
$env:FTLPU_SCHEDULE_TRACE = "$PWD\logs\smollm2_attention\schedule.csv"
$env:FTLPU_SCHEDULE_TRACE_ONLY = "1"
build-vs2026\Release\smollm2_attention_test.exe
python scripts\render_schedule_trace.py `
  logs\smollm2_attention\schedule.csv `
  docs\figures\smollm2_attention_schedule_detail.svg
```

Accumulator bars in detailed diagrams use purple for partial sums retained in
an MXM-local accumulator and red for final `stream+clear` operations.

## Repository Layout

- `include/ftlpu/core/`: hardware constants, streams, FP16, and ISA codec.
- `include/ftlpu/mem/`: homogeneous SRAM slices and MEM instruction pipelines.
- `include/ftlpu/mxm/`: supercells, arrays, control slices, GEMM datapath, and
  MXM-local accumulators.
- `include/ftlpu/vxm/`: ALU, lane, superlane, and central VXM slice.
- `include/ftlpu/sxm/`: Shift/Distribute/Transpose/Permute models.
- `include/ftlpu/system/`: ICU, stream topology, and full-chip integration.
- `tests/`: unit and offline whole-system numerical regressions.
- `examples/`: small trace-oriented demos.
- `scripts/`: schedule visualization tools.
- `docs/`: architecture notes, optimization studies, and diagrams.

## Documentation

- [JSON hardware configuration guide (Chinese)](docs/hardware_configuration.zh-CN.md)
- [Architecture reference](docs/architecture.md)
- [中文架构说明](docs/architecture.zh-CN.md)
- [MEM ICU N-D stream descriptor](docs/icu_mem_stream_nd.md)
- [MXM ICU N-D stream descriptor](docs/icu_mxm_stream_nd.md)
- [Attention pipeline optimization study](docs/attention_pipeline_optimization.md)
- [Editable topology diagram](docs/FTLPU.drawio)
