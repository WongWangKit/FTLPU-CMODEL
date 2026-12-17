# Test Organization

- [Distributed AXI: default LPU32 configuration, timing and test evidence](distributed_axi.zh-CN.md).

Tests are organized by behavioral scope.

| Layer | Directory | CTest prefix | Scope |
| --- | --- | --- | --- |
| Unit | `tests/unit` | `unit.` | One class or functional block without a whole-chip route |
| Subsystem | `tests/subsystem` | `subsystem.` | Multiple hardware blocks connected through physical SR routes |
| Kernel | `tests/kernel` | `kernel.` | One neural-network operator or fused operator pipeline |
| Model | `tests/model` | `model.` | Model-shaped phases and complete layer schedules |

Shared helpers live under `tests/support`. All compiled tests use the selected `FTLPU_HARDWARE_CONFIG`.
Run these commands from the repository root.

```sh
cmake -S . -B build -DFTLPU_BUILD_EXTENDED_TESTS=ON -DFTLPU_BUILD_FULL_SHAPE_TESTS=ON
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
python scripts/run_sxm_mem_regression.py
```

| Test | Coverage |
|---|---|
| `unit.icu.raw_macro_decoder` | MEM address width, DDB, binding |
| `unit.icu.mem_stream_nd`, `unit.icu.mem_slice_program` | Host schedules through the physical Macro v1 frontend |
| `unit.sxm.single_array`, `unit.sxm.fifo_transpose` | Shift arrays, MUX, SL timing, T/P queues |
| `subsystem.sxm.mem_vector_rotate` | MEM and MXM input, transpose, SRAM writeback |
| `subsystem.mxm.native`, `subsystem.vxm.native` | Arithmetic and MoE execution |
| `subsystem.program.loader` | DDR, DMA, program commit, launch and drain |
| `kernel.native.layer`, `model.native.ffn_full` | Native layer and optional 576/1536 FFN |
