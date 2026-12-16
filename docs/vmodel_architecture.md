# CModel and VMODEL module boundaries

The RTL component names below identify the external VMODEL project. The CModel target is defined by the
[hardware profile](hardware_configuration.zh-CN.md), with integration in [TspSliceSystem](../include/ftlpu/system/tsp_slice_system.hpp).
The [instruction frontends](fu_instruction_frontends.zh-CN.md) describe program storage and issue.

### MEM and SXM

The LPU32 target uses 52 MEM slices per hemisphere and two 2048-row banks per slice.
Each bank has a 32-bit native instruction and a dedicated 96-bit ICU queue. A wave advances by one or three cycles per SL.
[MEM operations](mem_instructions.md) cover local SRAM transfers, diagonal accesses, and Gather.
[SXM](sxm_instruction_status.md) uses one shift array per SL. The profile selects MEM and rotation or per-SL FIFO exchange.

### MXM module boundaries

The compiler-facing timing, input and bank-scheduling obligations are collected
in [the MXM scheduling contract](mxm_scheduling_contract.md), including the
distinction between hardware guarantees and compiler padding policies.

The parameterized BF16 Supercell uses two weight register buffers, a 64-bit common-
exponent CSA dot-product pipeline and three-stage FP32 upward addition.
Activation broadcasts to all local output groups simultaneously and advances
right through one link register per cell; local group outputs are aligned.
Weight tails also cross one register per cell with data/valid/buffer ID together,
so each cell can start replacing its retired buffer on the following edge.
Continuous 32-activation tiles now overlap 32-beat loads of four distinct weight
tiles without compute bubbles; a 40-activation test also keeps compute continuous
while weight inputs idle. MATRIX and COLUMN use the same registered weight
shift chain for MATRIX_N beats or one beat. Column addressing and selective
group writes are removed; the input sequence determines placement. See
[`mxm_supercell.md`](mxm_supercell.md) for ports, numerical rules, cycle
conventions and executable regressions. The new `lpu_mxm_frontend` now connects
the physical array to count-free queue-specific instructions: 7-bit compute
(6-bit activation stream, 1-bit weight buffer), 2-bit load (buffer, mode; byte sources fixed in configuration),
and a default 13-bit independent backend word (BF16 format, 10-bit explicit
address, 2-bit operation). Backend width is 3+clog2(DEPTH), with even DEPTH in
2..65536. Every compute/backend launch describes one beat; repeated equal words
require repeated valid launches. There is no encoded length, repeat loop,
per-instruction compute index or backend base+index address generator.
The compiler retains groups of at least 32 continuous compute beats and even
complete in-place accumulation passes, including the specified bank phase.
Both frontend streams relay through two intermediate registers plus the next
local register per Superlane: three-cycle latency with II=1. Valid bubbles and
16-bit per-beat transaction tags travel with the word; no forwarding timers remain.
MATRIX retains its fixed MATRIX_N-beat INT8 loading controller (32 by default),
COLUMN one beat; consecutive COLUMN launches are supported. A third independent
queue in `lpu_mxm_backend` relays one beat per cycle, one cycle between Superlanes.
It controls DIRECT_OUT/STORE/ACC_STORE/ACC_OUT, two 1RW 512x256-bit banks per
output position at default depth, actual bank/dependency detection and five-cycle
read-to-write latency. `lpu_mxm_core` connects the array and backend through a static
down/left `lpu_mxm_result_return` fabric. In a square grid, top column c
descends to bottom-indexed row c, turns left, and enters that Superlane's
local accumulator. Downward and leftward streams have separate registers
at crossing cells. Each path has ROWS registers (four by default), retaining
the one-cycle inter-Superlane phase without added alignment waits. Both output opcodes
select FP32 or BF16 RNE using the highest backend bit (default bit12). A shared registered output stage
gives all four combinations the same six-cycle launch-to-output latency.
Commands launch two cycles before left-edge returned data availability: SRAM
is prefetched, and the fresh returned bus directly enters A1 with SRAM B. Left-edge availability to
output is four cycles, and top-array availability to output is eight by default. STORE uses the existing three-stage passthrough so all writes
share the accumulation writeback phase and retain five-cycle read-to-write timing.
BF16 occupies the low half of each 32-bit core lane with a format sideband;
the [MXM program guide](native_mxm_system.zh-CN.md) defines SR packing.

### VXM module boundaries

| Module | Hardware responsibility |
| --- | --- |
| `lpu_vxm_control` | Advances eight heterogeneous local words and the global configuration through four Tile rows, one row per cycle. |
| `lpu_vxm_input_converter` | Performs supported chain-head conversions among FP16, BF16, and FP32 while preserving a stable 32-bit container. |
| `lpu_vxm_alu` | Validates format/opcode, dispatches Basic versus position-specific Special execution, and detects result collisions. |
| `lpu_vxm_float_unpack` | Combinationally extracts the selected format's sign, exponent, fraction, and class; arithmetic fields apply DAZ while raw-bit operations bypass the module. |
| `lpu_vxm_basic_opcode_decode` | Decodes the six Basic opcodes in parallel with operand unpack and produces one-hot operation enables. |
| `lpu_vxm_basic_alu` | Executes FP16/BF16/FP32 Bypass/Add/Subtract/Multiply/Negate/Max with one/two-cycle timing. ADD/SUBTRACT/MAX share one comparator front end, and all formats share the segmented adder and multiplier. |
| `lpu_vxm_segmented_addsub` | Implements one 27-bit shared significand add/subtract datapath as carry-connected 14-bit and 13-bit groups, plus a carry output. BF16/FP16 isolate the high group; per-format operand masking selects 11/14/27 active bits. |
| `lpu_vxm_grouped_lzc` | Encodes leading zeros from one format-masked 27-bit subtraction result using four 7/7/7/6-bit groups (low to high); only the near-subtraction path enables it. |
| `lpu_vxm_shared_float_adder` | Consumes the common unpackers' fields and Zero/Inf/NaN flags without reclassifying raw bits; selects FP16/BF16/FP32, isolates special/idle operands, uses 7-bit or 10-bit signed working exponents, and shares the 14+13 add/subtract hardware. Near subtraction uses the grouped LZC; far subtraction needs at most one left shift. The variable shifter remains behavioral before RNE/FTZ packing. |
| `lpu_vxm_mul8x8` | Defines one operand-isolated 8x8 unsigned multiplier boundary while leaving its internal implementation to synthesis. |
| `lpu_vxm_significand_multiplier` | Builds a shared 24x24 significand multiplier from nine gated 8x8 blocks; BF16 enables one block, FP16 up to four, and FP32 up to nine. |
| `lpu_vxm_shared_float_multiplier` | Left-aligns FP16/BF16/FP32 significands, drives the shared block multiplier, performs FP32-style normalization/RNE, and packs the selected result format. |
| `lpu_vxm_shared_float_compare` | Consumes the common unpacked fields and implements shared magnitude/ordered relations: FP16/BF16 use the low 15-bit layer and FP32 adds a high 16-bit layer. MAX result semantics remain in the Basic ALU. |
| `lpu_vxm_lut_sram` | Implements one private single-read function/Lane SRAM with 64 rows; each row holds a complete coefficient pair or Log entry (26/32/50 bits). |
| `lpu_vxm_tile_lut` | Implements one private Tile/Superlane LUT set: one single-read SRAM for every special-function/Lane pair, with one-cycle Stage-tagged return and no cross-Superlane read sharing. |
| `lpu_vxm_special_alu` | Performs range reduction, waits for its tagged external LUT response, interpolates `k*dx+b`, and restores the result exponent. |
| `lpu_vxm_fp16_pkg` | Implements FP16 classification, FTZ, RNE arithmetic, division, square-root, reciprocal, and rsqrt helpers. |
| `lpu_vxm_math_pkg` | Retains reusable format-conversion and FP32 helpers shared by the remaining RTL. |
| `lpu_vxm_stream_bridge` | Arbitrates external East traffic, unconsumed cross-hemisphere West traffic, and active VXM result producers. |

The CModel uses a VxmTile and resident controller per SL. Local words configure mirrored physical positions.
Arithmetic uses NVX1 programs. Top-K and synchronization use the control queues.
[Timing and fixed SR outputs](native_vxm_system.zh-CN.md) are defined independently of the testbench.

### C3 Log extension

Log runs at C3, C7, C11 and C15. The six-bit Q3 or Q7 word is `0x26`.
Function bank 3 holds 64 rows per lane. Each 50-bit row packs a 28-bit log base above a 22-bit reciprocal.
For address i, the anchor is `c = 1 + i/64`, the base is `RNE(ln(c) * 2^28)`, and the reciprocal is `RNE((1/c) * 2^21)`.
The arithmetic model normalizes nonzero FP32 subnormals. FP16 and BF16 use flush-to-zero.
The ALU returns the result on the eighth edge. Internal pipeline registers are outside the model.
See [RTL verification](vxm_rtl_verification.md) for external simulation commands.
