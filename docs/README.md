# Documentation layout

- [Distributed DMA and DDR](distributed_axi.zh-CN.md) describes the opt-in LPU32 endpoints,
  the shared BANKED controller and the baseline interface.
  [Migration tests](dma_hz_validation.zh-CN.md) lists the tested modes and their limits.

- [Experimental NVX3 ALU groups](vxm_groups.zh-CN.md) documents the dual SR ports, FP32 forwarding, feedback and whole-chip MEM measurements.

- [Experimental NVX2 column programs](vxm_columns.zh-CN.md) covers opt-in builds, the ISA, SR timing and hardware limits.

- [FU programs and issue paths](fu_instruction_frontends.zh-CN.md) covers MXM, MEM, VXM, SXM and MoE.
- [Hardware configuration](hardware_configuration.zh-CN.md) describes the shared JSON and the two SXM architectures.
- [Team merge-audit commands](github-merge-audit-commands.md): check current implementation
  ownership and real integration, then inspect recent commits for unintended restoration of older behavior.

- [Native interface compatibility and kernel regressions](native_compatibility.zh-CN.md):
  build targets, host scheduling API, program formats and validation scope.

- [Native MXM whole-chip and MoE integration](native_mxm_system.zh-CN.md): five command streams,
  MEM delay3, SR layout, task binding and DMA program images.

- [Current MEM/MXM/VXM RTL alignment](rtl_alignment.md) documents the native
  entry point, current instructions, cycle contracts and port-level RTL comparisons.

- [MXM scheduling contract](mxm_scheduling_contract.md), [instruction encoding](mxm_instructions.md),
  and [weight ingress](mxm_weight_ingress.md) are the shared VMODEL references.
  The linked [Supercell](mxm_supercell.md) and [accumulator](mxm_accumulator.md) notes cover the datapath.
  Run their RTL commands in VMODEL and the CModel comparisons from [RTL alignment](rtl_alignment.md).

- [MEM instruction encoding](mem_instructions.md) and the [MEM scheduling contract](mem_scheduling_contract.md)
  describe the native 32-bit word, 1/3-cycle propagation, valid management and compiler timing.
- The [VMODEL hardware architecture](vmodel_architecture.md) explains the RTL module boundaries,
  [VXM data paths and instructions](vmodel_architecture.md#vxm-module-boundaries), and the [C3 Log extension](vmodel_architecture.md#c3-log-extension).
- [VXM RTL verification](vxm_rtl_verification.md) describes external VMODEL checks.
- Open the [MEM data wavefront](visualizations/mem-stream-edge.html) and [MEM/MXM timing view](visualizations/mem-mxm-phase-3d.html)
  locally in a browser. These diagrams show scheduling examples.

- `FTLPU.drawio` is the editable architecture source.
- `figures/` contains rendered SVG schedules.
- `traces/` contains LPU32 example schedules for Pipeline Viewer.
- Markdown design notes remain directly under `docs/`.
- `c2c_shared_streams.md` and `c2c_shared_streams.zh-CN.md` describe the
  default C2C RX -> ordinary SR -> MEM Write path.
- [VXM resident programs and stream timing](native_vxm_system.zh-CN.md) covers NVX1 and per-token repeats.
- [SXM scheduling](icu_sxm_tile_program.md) and its [Chinese version](icu_sxm_tile_program.zh-CN.md)
  describe host expansion into native T/P words and NOPs.
- `icu_mem_slice_program.md` and `icu_mem_slice_program.zh-CN.md` describe the
  multi-operation program executed by one physical MEM slice ICU.
- [SXM timing contract](sxm_scheduling_contract.md) covers the shared shift array, VectorRotate and FIFO alignment.
- [SXM instructions](sxm_instruction_status.md) covers native commands and the FIFO T queue.
- [SXM/MEM regression](sxm_mem_regression.md) runs both architectures on three geometries.
- [MEM Main/R1 timing](mem_read_timing.md) describes unchanged Main defaults and explicit R1 use.

Open either schedule with the [Pipeline Viewer](../tools/pipeline_viewer/README.md).

- [MEM and rotation](traces/sxm-lpu32-mem-buffered.csv)
- [FIFO transpose](traces/sxm-lpu32-fifo.csv)
