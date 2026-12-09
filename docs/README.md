# Documentation layout

- [FU 指令前端与编译器迁移](fu_instruction_frontends.zh-CN.md) covers MXM/MEM macro issue, SXM/VXM native issue and retired binary formats.

- [CModel integration and compiler migration report](main-integration.zh-CN.md) covers the upstream file inventory, module header paths, downstream ABI changes and local regression results.
- [Team merge-audit commands](github-merge-audit-commands.md): check current implementation
  ownership and real integration, then inspect recent commits for unintended restoration of older behavior.

- [Native interface compatibility and kernel regressions](native_compatibility.zh-CN.md):
  current build targets, host scheduling API, archived codecs and validation limits.

- [Native MXM whole-chip and MoE integration](native_mxm_system.zh-CN.md): five command streams,
  MEM delay3, SR layout, task binding and DMA program images.

- [Current MEM/MXM/VXM RTL alignment](rtl_alignment.md) documents the native
  entry point, current instructions, cycle contracts and port-level RTL comparisons.
  Older MXM IS/Direct16 and dense-kernel schedules below are archived;
  the whole-chip integration above uses native MXM instructions.

- [MXM scheduling contract](mxm_scheduling_contract.md), [instruction encoding](mxm_instructions.md),
  and [weight ingress](mxm_weight_ingress.md) are the shared VMODEL references.
  The linked [Supercell](mxm_supercell.md) and [accumulator](mxm_accumulator.md) notes cover the datapath.
  Run their RTL commands in VMODEL and the CModel comparisons from [RTL alignment](rtl_alignment.md).

- [MEM instruction encoding](mem_instructions.md) and the [MEM scheduling contract](mem_scheduling_contract.md)
  describe the native 32-bit word, 1/3-cycle propagation, valid management and compiler timing.
- The [VMODEL hardware architecture](vmodel_architecture.md) explains the RTL module boundaries,
  [VXM data paths and instructions](vmodel_architecture.md#vxm-module-boundaries), and the [C3 Log extension](vmodel_architecture.md#c3-log-extension).
- [VXM RTL verification](vxm_rtl_verification.md), [Lane and Superlane chains](vxm_chain_verification.md),
  and [physical ALU positions](vxm_alu_position_verification.md) describe the RTL test scope and commands.
- Open the [MEM data wavefront](visualizations/mem-stream-edge.html) and [MEM/MXM timing view](visualizations/mem-mxm-phase-3d.html)
  locally in a browser. These diagrams show scheduling examples.

- `FTLPU.drawio` is the editable architecture source.
- `figures/` contains rendered PNG and SVG documentation figures.
- `traces/` contains generated schedule CSV files for Pipeline Viewer.
- Markdown design notes remain directly under `docs/`.
- `c2c_shared_streams.md` and `c2c_shared_streams.zh-CN.md` describe the
  default C2C RX -> ordinary SR -> MEM Write path.
- `icu_vxm_stream_nd.md` and `icu_vxm_stream_nd.zh-CN.md` describe the merged
  VXM packet and N-D launch domain.
- `icu_sxm_tile_program.md` and `icu_sxm_tile_program.zh-CN.md` describe the
  coarse transpose/permute tile program.
- `icu_mem_slice_program.md` and `icu_mem_slice_program.zh-CN.md` describe the
  multi-operation program executed by one physical MEM slice ICU.
- [SXM instruction status](sxm_instruction_status.md) describes the opt-in typed
  matrix reference, unchanged legacy ABI, and the remaining RTL/CModel boundaries.
- [SXM/MEM regression](sxm_mem_regression.md) contains repository-local commands,
  the validated small-regression results, and publication scope.
- [SXM cycle-23 fix](sxm_mem_transpose_timing.md) records the legacy ICU scheduling fix.
- [MEM Main/R1 timing](mem_read_timing.md) describes unchanged Main defaults and explicit R1 use.

Generated files keep stable names so they can be regenerated in place. For
example, serve the repository and open:

```text
http://127.0.0.1:8765/tools/pipeline_viewer/?trace=/docs/traces/smollm2_attention_schedule.csv
```

- [Native VXM whole-chip integration and MoE scheduling](native_vxm_system.zh-CN.md)
