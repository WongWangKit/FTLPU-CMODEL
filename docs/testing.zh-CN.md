# 测试分层与命名

当前默认配置与测试边界见[分布式 AXI](distributed_axi.zh-CN.md)。

测试按照行为范围组织。

| 层级 | 目录 | CTest 前缀 | 范围 |
| --- | --- | --- | --- |
| Unit | `tests/unit` | `unit.` | 单个类或功能块，不经过完整芯片路由 |
| Subsystem | `tests/subsystem` | `subsystem.` | 多个硬件单元通过物理 SR 路径协作 |
| Kernel | `tests/kernel` | `kernel.` | 单个神经网络算子或融合算子流水 |
| Model | `tests/model` | `model.` | 模型形状的阶段和完整层调度 |

共享辅助代码位于 `tests/support`。所有测试均使用 `FTLPU_HARDWARE_CONFIG` 选择的配置。
在项目根目录执行下列命令。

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
