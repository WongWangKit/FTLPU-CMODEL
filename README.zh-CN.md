# FTLPU-CMODEL

[仿真速度与逐拍核验](docs/simulation-speed/README.md) ·
[主线集成回归](docs/simulation-speed/integration.zh-CN.md) ·
[Fast 静态时序](docs/fast_timing.zh-CN.md) ·
[离线性能看板](docs/simulation-speed/index.html) ·
[复现命令](tools/simbench/README.md)

整机 VXM 使用原生 tile 和驻留控制器，包含八拍特殊函数、FP32 两拍 SR 传输和 MoE 集成。
接口、时序和执行边界见 [VXM 整机说明](docs/native_vxm_system.zh-CN.md)。

投影、SwiGLU、RMSNorm、带 mask 的 Softmax、FFN 和量化 KV Attention 已有原生算子入口，
集成、指令编解码与算子测试使用同一份硬件配置。
具体范围见 [兼容与回归说明](docs/native_compatibility.zh-CN.md)。

[English](README.md) | [简体中文](README.zh-CN.md)

## 当前 RTL 模块模型

每份机型 JSON 的 `sxm`、`mem`、`mxm`、`vxm` 段分别记录实现入口、存储结构和周期参数。
各字段的含义和校验规则见[硬件配置指南](docs/hardware_configuration.zh-CN.md#四个模块的实现)。

当前 MEM、MXM、VXM 使用 `#include "ftlpu/cmodel.hpp"` 和 `ftlpu::CModel`。
默认配置为 [ftlpu-rtl-lpu32.json](config/ftlpu-rtl-lpu32.json)：MXM 使用 BF16 输入、
FP32 部分和，累加器深度为 1024；MEM 支持 1/3 拍指令传播；VXM 使用当前局部指令。
基础 MXM/MEM 指令不包含 COUNT，重复数量在 macro 层展开。
接口、位域、周期约定及对拍方法见 [RTL 对齐说明](docs/rtl_alignment.md)。
MXM、MEM、VXM 的硬件说明和调度约定见 [文档索引](docs/README.md)。

```powershell
cmake -S . -B build-rtl
cmake --build build-rtl --config Release
ctest --test-dir build-rtl -C Release --output-on-failure
```

`TspSliceSystem` 和 `ftlpu::CModel` 共用 `rtl::MxmCore`。从本行采样的 L1 算起，
INT8、FP4、FP8 权重经反量化在 L5 写入首列，BF16 直装在 L3 写入。相邻 Superlane 输入相差 3 拍。
FP32 累加器按地址奇偶交替访问两个单端口 Bank，`AccStore` 写回原地址。
MEM 普通指令和宏指令均可携带 `delay3`。
入口 SR、Scale/Zero 布局及缓冲配置见 [MXM 权重入口](docs/hardware_configuration.zh-CN.md#权重入口)。整机调度见 [MXM 与 MoE 接口](docs/native_mxm_system.zh-CN.md)。

使用 `MxmProgram` 生成 NMX2 镜像和 RCU6 专家模板。

项目参考公开的 Groq LPU/TSP 资料，但不追求与私有 Groq 硬件或 ISA
bit-accurate。当前目标是提供一个可验证的数据流调度目标，并为后续编译器开发
建立清晰的硬件行为边界。

## 默认 LPU32 架构

| 模块 | 当前模型 |
| --- | --- |
| 向量形态 | 4 个 tile/superlane x 8 lane = 32 个元素 |
| Stream | 32 条 eastward + 32 条 westward，每个寄存器 1 byte |
| MEM | 每个 hemisphere 52 个 slice，每 slice 两条 bank queue，全芯片 208 条 ICU queue |
| SRAM | 原生 LPU32 每 bank 2048 行，每 slice 两个单口 bank，共 128 KiB |
| Accumulator | 1024 行 FP32 部分和，每组双 Bank，32 个累加上下文 |
| MXM | BF16 Supercell 阵列、FP32 累加、INT8/FP4/FP8 反量化和 BF16 直装 |
| MXM 权重 | 两个 buffer；参数、加载、反量化、计算、后端五条指令流 |
| VXM | 中心原生 slice；每 lane 16 个 ALU，驻留控制器，2/4/8 级镜像链 |
| SXM | 每个 hemisphere 一个四 SL 的 slice，转置可选 `mem-buffered` 或 `fifo` |
| ICU | 208 MEM queue；原生 MXM/VXM 程序队列；SXM 和 C2C/DMA queue |

固定的完整芯片拓扑为：

```text
MXM2/MXM3 <-> SXM.W <-> C2C.W <-> MEM.W <-> VXM <-> MEM.E <-> C2C.E <-> SXM.E <-> MXM0/MXM1
```

每个 hemisphere 使用局部 `sreg0..sreg15`。`sreg0` 靠近 VXM，MEM 的 13 个
group 位于 `sreg0..sreg13`，C2C 接在 `sreg13`，SXM 跨接 `sreg14` 到 MXM
边界 `sreg15`。

Stream 支持广播读取：同一拍内多个功能单元可以消费同一个寄存器值。只要有一个
消费者，该值就不再被动传播；多个生产者仍不能向同一个 stream register 写入
不同数据。

## 执行模型

整系统 workload 遵循严格的离线控制契约：

1. cycle 0 前把外部输入初始化到 MEM。
2. 离线生成完整指令时间线，并装入所有 ICU queue。
3. 启动时钟后只调用 `TspSliceSystem::tick()`。
4. 结束后读取最终 MEM，并与软件 golden model 比较。

`kernels::Native` 在已排空的程序边界分批准备下一块输入；每批运行期间仍按上述规则
推进时钟。该宿主调度接口与预先装入完整模型的离线程序具有不同的性能统计边界。

MEM、MXM、VXM 和 SXM 指令必须在正确周期与 stream operand 相遇。队列以 `NOP N` 表示延迟。
MEM、SXM、VXM 控制队列的宿主排程器会把 `Repeat` 和 `Repeat2D` 展开成原生字和 NOP。
MEM 重复可按有符号步长改变行地址。详见 [Repeat2D 排程](docs/icu_repeat_2d.zh-CN.md)。

## 当前 Workload 验证

| `native_kernel_test` 模式 | 尺寸与行为 |
| --- | --- |
| `projection` | `[3,35] x [35,37]`，尾块与跨 K 块累加 |
| `swiglu` | 71 个 FP32 元素与残差加法 |
| `rmsnorm` / `softmax` | `[5,35]` 归一化 / `[5,13]` 带 mask Softmax |
| `ffn` / `attention` | hidden 35、intermediate 37 的 FFN / 量化 KV Attention |
| `decode_attention` | 单 query、129 项 KV |
| `layer` | 连续 RMSNorm、Q/Attention/O、残差、RMSNorm、FFN、残差 |
| `ffn_full`（可选） | `[1,576] → [1,1536] → [1,576]` |

MEM/SXM、原生 MXM/VXM、DMA、程序加载和 MoE 另有独立集成回归，详见
[兼容与验证边界](docs/native_compatibility.zh-CN.md)。

## 选择机型并运行联合回归

CMake 从所选的机型 JSON 生成一份硬件头文件。所有测试、示例、端口模型和整机共用这份配置。
调整几何参数或 `sxm.transpose_architecture` 后重新配置、构建，并同步编译器的机型选择。

```sh
cmake -S . -B build -DFTLPU_HARDWARE_CONFIG=config/ftlpu-rtl-lpu32.json -DFTLPU_BUILD_EXTENDED_TESTS=ON -DFTLPU_BUILD_FULL_SHAPE_TESTS=ON
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

逐拍日志通过 `TspSliceSystem::LogSinks` 开启。以下示例来自 [LPU32 联合测试](tests/subsystem/sxm/mem_vector_rotate_test.cpp) 的 East 排程，展示 SL0 发射区间。

- [MEM 对角线与旋转](docs/figures/sxm-lpu32-mem-buffered.svg) · [CSV](docs/traces/sxm-lpu32-mem-buffered.csv)
- [逐 SL 延迟的 FIFO](docs/figures/sxm-lpu32-fifo.svg) · [CSV](docs/traces/sxm-lpu32-fifo.csv)

## 仓库布局

- `include/ftlpu/core/`：硬件常量、stream、FP16 和 ISA codec。
- `include/ftlpu/mem/` 包含[共用的 Bank 执行逻辑、SRAM 和独立端口适配器](docs/rtl_alignment.md#mem)。
- `include/ftlpu/mxm/` 包含原生程序前端、权重入口、Supercell 阵列和 FP32 累加器。
- `include/ftlpu/vxm/` 包含原生 ALU、Tile、驻留控制器、NVX3 本地流与分组程序、整机 Slice 和 MoE 路由。
- [SXM](docs/sxm_instruction_status.md) 通过 `sxm.transpose_architecture` 选择 `mem-buffered` 或 `fifo` 整矩阵转置。两者每个 SL 都使用一份移位寄存器阵列，`VectorRotate` 使用分级 2 选 1 MUX。
- `include/ftlpu/system/`：ICU、stream topology 和完整芯片集成。
- `tests/`：单元测试和离线整系统数值回归。
- `examples/`：用于观察 trace 的小型 demo。
- `scripts/`：调度可视化工具。
- `docs/`：架构说明、优化分析和调度图。

## 更多文档

- [JSON 硬件配置指南](docs/hardware_configuration.zh-CN.md)
- [架构说明](docs/architecture.zh-CN.md)
- [English architecture reference](docs/architecture.md)
- [MEM ICU N 维流描述符](docs/icu_mem_stream_nd.zh-CN.md)
- [MXM 编译器调度约定](docs/mxm_scheduling_contract.md)
- [SXM TILE_PROGRAM](docs/icu_sxm_tile_program.zh-CN.md)
- [可编辑拓扑图](docs/FTLPU.drawio)
