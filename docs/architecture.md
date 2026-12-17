# FTLPU-CMODEL Architecture Reference

The examples use the default LPU32 configuration.
Public Groq LPU/TSP material is architectural inspiration only; field widths,
timing rules, and functional behavior here belong to this CModel.

## 1. Current Configuration

The central vector shape is:

```text
4 tiles/superlanes x 8 lanes = 32 elements
```

| Property | Value |
| --- | ---: |
| Hemispheres | 2 |
| MEM slices | 52 per hemisphere, 104 total |
| MEM groups | 13 per hemisphere, 4 slices per group |
| Stream-register columns | 16 per hemisphere (`sreg0..sreg15`) |
| Streams per lane | 32 eastward + 32 westward |
| External C2C lanes | 8 eastward + 8 westward (runtime-selectable subset) |
| External C2C bandwidth | 32 bytes/lane/cycle, 256 bytes/cycle per direction |
| Stream-register width | 1 byte |
| SRAM capacity | 2 x 256 KiB single-port banks per slice, 52 MiB full chip |
| MXM units | 4 total, 2 per hemisphere |
| MXM array | 32 x 32 BF16 multiplication with FP32 accumulation |
| VXM | 1 central slice, 16 ALUs per lane |
| SXM | 1 four-tile slice per hemisphere |

SRAM geometry is selected by the hardware target JSON. The default target has
two independent `8192 x 32-byte = 256 KiB` single-port banks per MEM slice.
Each row spans all four tiles; one tile accesses its local 8-byte segment when
the instruction wave reaches that tile. The model has 104 homogeneous slices
across two hemispheres, for `104 x 2 x 256 KiB = 52 MiB` total SRAM. Bank
selection belongs to the ICU queue identity; the MEM instruction carries a
bank-local row address.

## 2. Full-Chip Topology

```text
MXM2/MXM3 <-> SXM.W <-> C2C.W <-> MEM.W(52) <-> VXM <-> MEM.E(52) <-> C2C.E <-> SXM.E <-> MXM0/MXM1
```

Both hemispheres use the same local orientation:

- `sreg0` is adjacent to VXM.
- Thirteen MEM groups occupy the boundaries `sreg0..sreg13`.
- Compute traffic retains `E0..E31/W0..W31`. External C2C lane IDs are
  independent, but shared-mode DMA ingress maps them onto selected ordinary SRs.
- [Distributed AXI](distributed_axi.zh-CN.md) attaches Peer and DMA simultaneously on disjoint fixed SRs.
- A shared-mode DMA `Load` moves `DDR4 -> per-lane DMA RX FIFO -> C2C RX ->
  west SR -> MEM Write -> SRAM`. Up to eight 32-byte vectors can enter selected
  SRs in one cycle and target independent slice/bank rows. The lane count is
  selected by `SystemHardwareConfiguration`.
  A DMA `Store` moves `MEM -> east SR -> C2C TX -> DMA TX FIFO -> DDR4`.
- The two hemisphere DMA engines have independent ICU queues and C2C-facing
  FIFOs; `C2cDmaSystem` models them sharing one sparse DDR4 address space.
- DDR4 latency and data beats advance cycle by cycle; DMA completion notifies
  its ICU queue so a following `Sync` releases only after the last beat.
- One SR hop separates C2C from SXM: `sreg14` is the C2C/SXM boundary.
- SXM connects `sreg14` to the MXM boundary `sreg15`.
- Topology `forward` flow moves from VXM toward MXM; the runtime/ISA represents
  that local flow with streams `E0..E31`.
- Topology `reverse` flow moves from MXM toward VXM; the runtime/ISA represents
  that local flow with streams `W0..W31`.
- Fabric names `east` and `west` are global hemisphere locations. Flow is local:
  East-fabric `forward` is physically eastward, while West-fabric `forward` is
  physically westward.

Global MEM queues `0..103` and MXMs `0..1` select East. MEM queues `104..207`
and MXMs `2..3` select West.

The shared stream fabric is double-buffered by cycle: functional units read
current state and stage next state, then the system commits once. A value written
this cycle is visible next cycle.

### Broadcast Consumption

Multiple functional units may consume the same physical stream-register cell
in one cycle and observe identical data and vector tags. Consumption is
idempotent and means "at least one consumer":

- any consumption suppresses passive propagation of that value;
- multiple readers are legal;
- multiple producers targeting the same next-state cell remain illegal.

Broadcast consumption lets two local MXMs share one activation stream pair. It
does not allow weight and activation data to occupy the same stream ID.

## 3. Clock and Control Flow

MXM input instructions advance three cycles per Superlane. Coordinate MEM
reads using `delay3`. The MXM backend and output advance one cycle per
Superlane. Each tile must receive both operands and control on the same edge.

VXM captures the two input operands independently once the chain head is
pending. Schedule the low and high FP32 beats on the same pair of SRs.
The next scheduled command requires the preceding one to have drained.

`TspSliceSystem::tick()` performs one complete system cycle:

1. ICU dispatches the next command from every queue.
2. MEM, SXM, VXM, and MXM read current stream-register state.
3. Functional units consume operands and stage outputs.
4. Unconsumed values stage passive links.
5. The shared stream fabric commits next state.

Whole-system tests initialize data and ICU queues before cycle 0. After clocking
starts, they call only `tick()` until the offline schedule completes.

## 4. MEM

### Organization

The port model (`CModel::mem`) and `TspSliceSystem` use the same
`MemArrayModel::Bank` for SRAM, execution and command propagation.
See the [port and instruction guide](rtl_alignment.md#mem).

Each hemisphere has 52 MEM slice columns and two instruction queues per slice,
one for each single-port bank.
Four adjacent slices form a group between two stream-register boundaries. All
52 slices are homogeneous SRAM; no MEM group has accumulator behavior.

A MEM instruction is a single-port operation for its selected bank. The same
bank cannot read and write in one cycle. Bank 0 and bank 1 may operate
concurrently, including at the same bank-local row number.

### Instructions

- `Read(address, stream)` reads the tile-local 8-byte SRAM segment and writes it
  to one stream ID.
- `Write(address, stream)` consumes one 8-byte stream segment and stores it.
- `WriteTap` observes a valid input without consuming it.
- `DiagonalRead` and `DiagonalWrite` advance one row per Superlane, wrapping
  within the aligned group of rows.
- `Gather` reads the vector row supplied by the routing address FIFO.
  Lane-wise `Scatter` remains unsupported.

Parallel read/write is expressed by issuing ordinary instructions on the two
bank queues.

Each instruction wave eventually visits all four tiles, so a complete wave
moves one 32-byte physical vector row as four skewed 8-byte segments.

### Addressing

`MemInstruction::address` is a row within the bank selected by the queue.
The default LPU32 range is `0..2047`. The [native MEM word](mem_instructions.md)
reserves 15 bits for the row. The [initial Macro address](icu_macro_scheduler.zh-CN.md)
uses the bit width required by the configured bank depth.

## 5. MXM

`TspSliceSystem` and `ftlpu::CModel` use `rtl::MxmCore`. Each MXM has
five independent command streams, row-local weight ingress, a BF16
Supercell array and FP32 accumulation. See the [scheduling contract](mxm_scheduling_contract.md)
and [instruction encoding](mxm_instructions.md).

The first Supercell accepts quantized INT8, FP4 and FP8 weights at L5 after
sampling at L1. Raw BF16 uses E6/E7 and writes at L3. The two paths share
a write port. The Load command selects Matrix or Column and a weight buffer.

## 6. VXM

The port API (`CModel::vxm`) and the whole-chip `VxmSlice` use the same
`rtl::VxmTile` and `rtl::VxmAlu`. Each superlane has its own tile and resident
controller. Eight local words configure C0–C7 and their mirrors C8–C15.
The two halves keep independent operands, accumulators and results.

Use `VxmProgram` for arithmetic. Each run supplies its start, resident
configuration, immediate values and optional per-token repeat scaling.
The controller executes chains of length 2, 4 or 8. For head block b,
LHS and RHS arrive on stream pairs starting at 4b and 4b+2. Tail block b
writes the pair starting at 2b. FP16 and BF16 take one beat, FP32 takes
two. Group and block selectors route streams to and from each hemisphere.
Unconsumed external streams use the passive bridge.

The ALU supports Bypass, Add, Subtract, Multiply, Negate, Max, Exp,
Reciprocal, Rsqrt and Log. The four special functions use 64-row LUTs.
Use `ProgramStorage::NativeVxm` and NVX1 for arithmetic images. Schedule programs using the [VXM guide](native_vxm_system.zh-CN.md).
Control queues retain synchronization and Top-K.


## 7. SXM

Each hemisphere has one SXM with separate T and P queues. The
`sxm.transpose_architecture` field selects `mem-buffered` or `fifo`. Both take SR inputs in either direction. An 8-bit element
uses one byte stream and a 16-bit element uses two consecutive streams.

- T issues `LocalTranspose` directly on a stream, including MXM output.
  Each SL has a single L×L shift register array. It shifts up from the bottom
  edge or left from the right edge. One shift drains the previous block and
  accepts the next block, with the direction alternating between blocks.
  On LPU32, the first column appears after eight cycles and blocks can start
  eight cycles apart.
- P issues one `VectorRotate` per cycle. Pipelined 2:1 muxes rotate whole
  segments across SLs and preserve lane order. Default LPU32 spends three
  cycles on input alignment and two on switching. SL0 emits at t+5.

With `mem-buffered`, MEM holds intermediate blocks for the compiler-scheduled write, diagonal
read, rotation and diagonal write. With `fifo`, T can issue `FifoTranspose` on two byte streams.
The shift arrays feed staggered per-SL FIFOs and a registered exchange network.
On LPU32 this transposes a 32×32 matrix with a first output and issue interval of 32 cycles. The [SXM timing contract](sxm_scheduling_contract.md)
gives latency and storage formulas for other SL counts.

## 8. ICU and ISA

The reference system exposes these queue groups.

| Queue class | Count |
| --- | ---: |
| MEM | 208 |
| MXM program | 4 units, each with Compute, Load, Parameter, Dequant and Backend |
| VXM | 1 resident program queue and 8 control queues (Top-K on queue 0) |
| SXM Transpose/Permute | 4 |
| C2C TX/RX/DMA | 6 |

`NOP N` delays one queue by N cycles. On MEM, SXM and VXM control queues,
the host expands `Repeat n,d` into n copies spaced d cycles apart with NOPs
between issues as needed. MEM supports signed row strides.
See [Repeat2D scheduling](icu_repeat_2d.md).

Synchronization, notifications and event waits use [queue controls](queue_control_shared_pool.zh-CN.md).

The compact model codec currently covers:

- 96-bit native queue words containing 32-bit [MEM instructions](mem_instructions.md)
- 32-bit NMX2 storage words for the [native MXM frontend](fu_instruction_frontends.zh-CN.md)
- 32-bit NVX1 storage words for VXM arithmetic and a 96-bit ICU envelope for Top-K and control

The `LocalTranspose`, `FifoTranspose` and `VectorRotate` commands each occupy one
96-bit native i-MEM word. All three carry source and destination SRs.
`FifoTranspose` requires two byte planes. P also carries the shift distance. See
[`native_packet.hpp`](../include/ftlpu/sxm/native_packet.hpp).

## 9. Scheduling Patterns

### W8A16 Weight and Activation Coexistence

INT8 weights use E0 by default. Parameter loads use E1 through E5 as
needed. Place activations on a separate pair of byte streams, such as E8/E9,
and schedule MEM reads for the appropriate input edges.

### Ping-Pong Weights

For projection reductions, Compute uses buffer `k mod 2` while MEM, Dequant,
and Load prepare reduction `k+1` in the other buffer. SRAM slices, stream IDs,
and the MXM Dequant/load queues are explicit scheduling resources.

### Accumulator Lifetime

On RTL LPU32 each result group has 1,024 logical rows. Address `a` selects
bank `a % 2` and row `a / 2`. For a Backend launch at L, AccStore reads at
L+1, captures the incoming partial at L+3 and writes the sum back to the
same location at L+6. AccOut emits the sum without changing memory.

### Single-Port MEM

Different addresses do not remove a slice conflict. Read and Write windows must
be disjoint whenever they reserve the same physical slice.

## 10. Validated Whole-System Workloads

### W8A16 Projection

The native projection tests use INT8 weights, BF16 scales and activations, and FP32 accumulation. See [kernel coverage](native_compatibility.zh-CN.md).

### RMSNorm

`kernel.native.rmsnorm` executes squares, accumulation, mean scaling, epsilon,
Rsqrt and per-feature multiplication on the native VXM.

### Attention

`kernel.native.attention` and `kernel.native.decode_attention` use native
projection and VXM softmax with supplied quantized K/V inputs.

### Decoder-Layer Decode

`kernel.native.layer` runs RMSNorm, Q projection, attention, output projection,
residual addition, RMSNorm, FFN and the final residual in sequence.
It uses externally supplied K/V without RoPE or a cache update.

See [native kernel and model tests](native_compatibility.zh-CN.md) for current shapes and validation scope.

### Multi-executable boundaries

`TspSliceSystem::reset_execution_state()` establishes a clean cycle-zero
boundary between command binaries. It resets ICU queues, MEM instruction and
stream state, MXM datapaths and accumulators, VXM, SXM, and the system cycle,
while preserving MEM SRAM contents. This distinction is required for
model-level execution: decoder activations can remain resident in SRAM while
each layer starts with no stale pipeline or stream state.

## 11. Logs and schedules

Use `TspSliceSystem::LogSinks` for per-module cycle logs. The examples show [MEM diagonals](figures/sxm-lpu32-mem-buffered.svg) and [FIFO transpose](figures/sxm-lpu32-fifo.svg).

## 12. Validation scope

The host schedules tensor tiling, layout and handoff between kernels. See [kernel coverage](native_compatibility.zh-CN.md) for tested shapes and [program formats](fu_instruction_frontends.zh-CN.md) for executable images. RTL comparisons run separately.
