# FTLPU-CMODEL

[Fast timing mode for static programs](docs/fast_timing.zh-CN.md) covers the hardware entry points, counters and compatibility limits.

[Simulation speed and validation](docs/simulation-speed/README.md) ·
[Full and Fast integration checks](docs/simulation-speed/integration.zh-CN.md) ·
[Offline dashboard](docs/simulation-speed/index.html) ·
[Benchmark commands](tools/simbench/README.md)

The whole-chip VXM uses native tiles and resident controllers, including
8-cycle special functions, FP32 two-beat SR transfers and MoE integration.
See the [native VXM integration guide](docs/native_vxm_system.zh-CN.md).

Native projection, SwiGLU, RMSNorm, masked Softmax, FFN and quantized-KV attention
are available through `ftlpu/kernels/native.hpp`. Current integration tests build
by default. Codec tests and the full system use the same hardware profile.
See [compatibility and regression scope](docs/native_compatibility.zh-CN.md).

[English](README.md) | [简体中文](README.zh-CN.md)

## Current RTL block models

Each hardware profile specifies the execution classes, storage layouts and timing
in its own `sxm`, `mem`, `mxm` and `vxm` sections.

Use `#include "ftlpu/cmodel.hpp"` and `ftlpu::CModel` for the current MEM,
MXM and VXM block models. The default target is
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

`TspSliceSystem` and `ftlpu::CModel` use the same `rtl::MxmCore`. With input
sampling at L1, INT8/FP4/FP8 weights reach the first Supercell at L5 and raw
BF16 at L3. Adjacent Superlanes receive inputs three cycles apart. Each
FP32 accumulator uses two single-port banks and writes `AccStore` results
back to the original address. See the
[whole-chip/MoE API and timing guide](docs/native_mxm_system.zh-CN.md).

Use `MxmProgram` to generate NMX2 images and RCU6 expert templates.

The project is inspired by public Groq LPU/TSP material, but it is not a
bit-accurate implementation of private Groq hardware or ISA. Its purpose is to
provide a concrete target for dataflow scheduling and future compiler work.

## Default LPU32 architecture

| Block | Current model |
| --- | --- |
| Vector shape | 4 tiles/superlanes x 8 lanes = 32 elements |
| Streams | 32 eastward + 32 westward streams, one byte per register |
| MEM | 52 slices per hemisphere, two bank queues per slice, 208 ICU queues total |
| SRAM | Native LPU32: two 2048-row single-port banks per slice (128 KiB per slice) |
| Accumulators | 1024 FP32 rows, two banks per group, 32 contexts |
| MXM | BF16 Supercells, FP32 accumulation, INT8/FP4/FP8 dequantization and raw BF16 load |
| MXM weights | Two buffers; separate parameter, load, dequant, compute and backend streams |
| VXM | One central native slice; 16 ALUs per lane, resident command controller, 2/4/8-stage mirrored chains |
| SXM | One four-SL slice per hemisphere with `mem-buffered` or `fifo` transpose |
| ICU | 208 MEM queues; native MXM/VXM program queues; SXM and C2C/DMA queues |

The fixed full-chip topology is:

```text
MXM2/MXM3 <-> SXM.W <-> C2C.W <-> MEM.W <-> VXM <-> MEM.E <-> C2C.E <-> SXM.E <-> MXM0/MXM1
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
banks may operate concurrently. `NOP N` delays one queue by N cycles.
The host scheduler expands `Repeat` and `Repeat2D` into native words and NOPs
for MEM, SXM and VXM control queues. MEM repeats support signed row strides.
See [Repeat2D scheduling](docs/icu_repeat_2d.md).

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

## Selecting a profile and running integrated tests

CMake generates one hardware header from the selected JSON for tests, demos, port models and the full system.
Reconfigure and rebuild after changing geometry or `sxm.transpose_architecture`. Select the same profile in the compiler.

```sh
cmake -S . -B build -DFTLPU_HARDWARE_CONFIG=config/ftlpu-rtl-lpu32.json -DFTLPU_BUILD_EXTENDED_TESTS=ON -DFTLPU_BUILD_FULL_SHAPE_TESTS=ON
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

Enable cycle logging with `TspSliceSystem::LogSinks`. These examples show SL0 issue intervals for the East schedule in the [LPU32 integration test](tests/subsystem/sxm/mem_vector_rotate_test.cpp).

- [MEM diagonals and rotation](docs/figures/sxm-lpu32-mem-buffered.svg) · [CSV](docs/traces/sxm-lpu32-mem-buffered.csv)
- [Staggered per-SL FIFOs](docs/figures/sxm-lpu32-fifo.svg) · [CSV](docs/traces/sxm-lpu32-fifo.csv)

## Repository Layout

- `include/ftlpu/core/`: hardware constants, streams, FP16, and ISA codec.
- `include/ftlpu/mem/`: [shared bank execution, SRAM and raw port adapter](docs/rtl_alignment.md#mem).
- `include/ftlpu/mxm/` contains the native program frontend, weight ingress, Supercell array and FP32 accumulators.
- `include/ftlpu/vxm/`: native ALU, tile, resident controller, NVX3 local and grouped programs, slice and MoE routing.
- [SXM](docs/sxm_instruction_status.md) supports `mem-buffered` and `fifo` matrix transpose through `sxm.transpose_architecture`. Both use one shift register array per superlane and support `VectorRotate` through pipelined 2:1 muxes.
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
- [MXM scheduling contract](docs/mxm_scheduling_contract.md)
- [Editable topology diagram](docs/FTLPU.drawio)
