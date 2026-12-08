# FTLPU-CMODEL

整机 VXM 已切换到原生 tile 和驻留控制器，包含八拍特殊函数、FP32 两拍 SR 传输和 MoE 集成。
接口、时序和迁移边界见 [新版 VXM 整机说明](docs/native_vxm_system.zh-CN.md)。

投影、SwiGLU、RMSNorm、带 mask 的 Softmax、FFN 和量化 KV Attention 已有原生算子入口，
当前集成回归默认参与构建。历史编码测试使用独立配置。
具体范围见 [兼容与回归说明](docs/native_compatibility.zh-CN.md)。

[English](README.md) | [简体中文](README.zh-CN.md)

## 当前 RTL 模块模型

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

`TspSliceSystem` 已接入同一个新版 MXM 核心：相邻 superlane 输入相差 3 拍，
采用五条指令流，并接入 ICU、MEM/SXM、MoE 任务执行器和 DMA 程序加载。
MEM 普通指令和宏指令均可携带 `delay3`。
使用方法见 [整机与 MoE 的新版 MXM 接口](docs/native_mxm_system.zh-CN.md)。

下方旧架构、旧 kernel 和性能数字作为历史资料保留。旧 MXM 执行目标已退出构建，
IS/Direct16 等旧程序不能直接运行，需使用 `MxmProgram` 重新生成调度。

项目参考公开的 Groq LPU/TSP 资料，但不追求与私有 Groq 硬件或 ISA
bit-accurate。当前目标是提供一个可验证的数据流调度目标，并为后续编译器开发
建立清晰的硬件行为边界。

## Legacy 架构概览

| 模块 | 当前模型 |
| --- | --- |
| 向量形态 | 4 个 tile/superlane x 8 lane = 32 个元素 |
| Stream | 32 条 eastward + 32 条 westward，每个寄存器 1 byte |
| MEM | 每个 hemisphere 52 个 slice，每 slice 两条 bank queue，全芯片 208 条 ICU queue |
| SRAM | 原生 LPU32 每 bank 2048 行，每 slice 两个单口 bank，共 128 KiB |
| Accumulator | Legacy 配置：结果长度 32、深度 128（4 contexts）；native 配置：深度 1024 |
| MXM | 原生 BF16/INT8 通路，superlane 输入间隔三拍 |
| MXM 权重 | 两个 buffer；参数、加载、反量化、计算、后端五条指令流 |
| VXM | 中心原生 slice；每 lane 16 个 ALU，驻留控制器，2/4/8 级镜像链 |
| SXM | 每个 hemisphere 一个四-tile Transpose/Permute slice |
| ICU | 208 MEM queue；原生 MXM/VXM 程序队列；SXM 和 C2C/DMA queue |

固定的完整芯片拓扑为：

```text
MXM2/MXM3 <-> SXM.W <-> MEM.W <-> VXM <-> MEM.E <-> SXM.E <-> MXM0/MXM1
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

MEM、MXM、VXM 和 SXM 指令必须在正确周期与 stream operand 相遇。每条 queue
通过 `NOP N` 表示延迟，通过 `Repeat n,d` 表示规则指令序列；MEM Repeat 还可以
携带 signed address stride。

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
[兼容与验证边界](docs/native_compatibility.zh-CN.md)。旧 IS/Direct16 和 compact VXM
调度保留为历史参考，其周期数及整模型性能数字不代表当前构建。

## Legacy 构建

Legacy 硬件 target 定义在
[`config/ftlpu-lpu32.json`](config/ftlpu-lpu32.json)。CMake 会严格校验该文件，
并为需要固定数组尺寸的 CModel 结构生成编译期常量。可在配置阶段通过
`-DFTLPU_HARDWARE_CONFIG=<target.json>` 选择其他兼容配置。FTLPU-SOFTWARE 使用
同一个 cache 变量和同一份 JSON，因此修改物理几何参数后需要重新配置并构建两个工程。

当前 Windows 配置使用 Visual Studio 2026 Community：

```powershell
cmake -S . -B build-vs2026 `
  -G "Visual Studio 18 2026" `
  -A x64 -DFTLPU_HARDWARE_CONFIG=config/ftlpu-lpu32.json -DFTLPU_BUILD_LEGACY_TARGETS=ON
cmake --build build-vs2026 --config Release
ctest --test-dir build-vs2026 -C Release --output-on-failure
```

使用其他 CMake generator：

```powershell
cmake -S . -B build -DFTLPU_HARDWARE_CONFIG=config/ftlpu-lpu32.json -DFTLPU_BUILD_LEGACY_TARGETS=ON
cmake --build build
ctest --test-dir build --output-on-failure
```

直接运行两个最大的整系统回归：

```powershell
build-vs2026\Release\dual_hemisphere_w8a16_swiglu_test.exe
build-vs2026\Release\smollm2_attention_test.exe
```

整系统日志默认关闭，因为逐拍 trace 会显著拖慢模拟。小型测试和 demo 可以通过
`TspSliceSystem::LogSinks` 分别输出 ICU、MEM、MXM、VXM、SXM 和 system 日志。
SRAM 几何参数来自硬件 target JSON。显式选择 legacy 配置时，每个 bank 有 8192 个本地 row，
每 row 32 byte，因此每个 bank 为 256 KiB、每个 MEM slice 为 512 KiB。
后备存储按 4 KiB page 延迟分配。

## 调度图

- [W8A16 projection pipeline](docs/figures/w8a16_projection_pipeline.svg)
- [完整 FFN pipeline](docs/figures/w8a16_swiglu_pipeline.svg)
- [完整 FFN 详细 ICU 调度](docs/figures/w8a16_swiglu_schedule_detail.svg)
- [SmolLM2 attention pipeline](docs/figures/smollm2_attention_pipeline.svg)
- [Attention 优化对比](docs/figures/smollm2_attention_pipeline_optimization.svg)
- [Attention 详细 ICU 调度](docs/figures/smollm2_attention_schedule_detail.svg)

重新生成 FFN 调度图：

```powershell
$env:FTLPU_SCHEDULE_TRACE = "$PWD\logs\w8a16_swiglu\schedule.csv"
$env:FTLPU_SCHEDULE_TRACE_ONLY = "1"
build-vs2026\Release\dual_hemisphere_w8a16_swiglu_test.exe
python scripts\render_swiglu_schedule_trace.py `
  logs\w8a16_swiglu\schedule.csv `
  docs\figures\w8a16_swiglu_schedule_detail.svg
```

重新生成 attention 调度图：

```powershell
$env:FTLPU_SCHEDULE_TRACE = "$PWD\logs\smollm2_attention\schedule.csv"
$env:FTLPU_SCHEDULE_TRACE_ONLY = "1"
build-vs2026\Release\smollm2_attention_test.exe
python scripts\render_schedule_trace.py `
  logs\smollm2_attention\schedule.csv `
  docs\figures\smollm2_attention_schedule_detail.svg
```

详细图中，紫色 accumulator 条带表示 partial sum 保留在 MXM 本地 accumulator；红色表示最终
`stream+clear`。

## 仓库布局

- `include/ftlpu/core/`：硬件常量、stream、FP16 和 ISA codec。
- `include/ftlpu/mem/`：同构 SRAM slice 和 MEM 指令流水线。
- `include/ftlpu/mxm/`：supercell、阵列、控制 slice、GEMM datapath 和 MXM 本地
  accumulator。
- `include/ftlpu/vxm/`：ALU、lane、superlane 和中心 VXM slice。
- `include/ftlpu/sxm/`：Shift/Distribute/Transpose/Permute 模型。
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
- [MXM ICU N 维流描述符](docs/icu_mxm_stream_nd.zh-CN.md)
- [VXM_STREAM_ND 与 N 维启动描述符](docs/icu_vxm_stream_nd.zh-CN.md)
- [SXM TILE_PROGRAM](docs/icu_sxm_tile_program.zh-CN.md)
- [Attention pipeline 优化分析](docs/attention_pipeline_optimization.md)
- [可编辑拓扑图](docs/FTLPU.drawio)
