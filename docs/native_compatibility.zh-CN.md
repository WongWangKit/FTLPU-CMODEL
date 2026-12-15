# 原生接口兼容与回归

指令镜像及编译器迁移见[四个 FU 的指令前端](fu_instruction_frontends.zh-CN.md)。

当前整机保留本地 MEM/SXM，统一使用三拍 MXM 和原生 VXM。兼容工作面向新的指令
语义与数据格式：旧 IS/Direct16、compact VXM、旧 LUT 不会被重新接入整机执行。

## 可调用的算子入口

`include/ftlpu/kernels/native.hpp` 提供 `ftlpu::kernels::Native`：

| 方法 | 数据与计算路径 |
|---|---|
| `projection` | BF16 激活、INT8 权重、BF16 scale，经 MEM、原生反量化、MXM、累加 SRAM、MEM 写回 |
| `swiglu` | 原生 VXM 的 Negate、Exp、Add、Reciprocal、Multiply 链 |
| `rmsnorm` | VXM 平方、逐特征累加、均值与 epsilon、Rsqrt、gamma 缩放 |
| `softmax` | 带有效长度 mask 的 Max、减最大值、Exp、求和、倒数、归一化 |
| `residual` | 原生 VXM Add |
| `ffn` | Gate/Up 两次投影、SwiGLU、Down 投影 |
| `attention` | 量化 KV 的 QK、带 mask 的 Softmax、PV |

投影处理非整块的 K/N 和不足一个向量的 token 尾部；跨 K 块的部分和存放在原生
MXM accumulator SRAM 中。VXM 使用真实 FP32 两拍输入和输出，特殊函数查表的镜像链
错开一拍。计算结果经 MEM 写回后读取，不用宿主数学库替代执行路径。
构造 `Native` 时会初始化其 Exp、Reciprocal、Rsqrt、Log LUT；如需自定义系数，应使用
底层原生程序接口自行配置。帧接口接受从 C0 开始的一组 FP32 镜像链，并在写队列前验证。

这是宿主驱动的算子调度接口：宿主负责张量布局整理、分块和相邻算子的输入准备。
输入来自已提供的张量，算术由设备模型执行。它要求独占、已排空的程序边界，使用
East MEM bank 0 的 scratch slices；不能在已被 RCU 占用的 expert 任务中递归调用。
RCU 的设备内任务继续使用 `ExpertMacroTemplateDescriptor` 的原生 MXM/VXM 程序。
算子间宿主整理的耗时不计入设备周期，因此不能把此接口的周期当作原有全片并行调度性能。

KV 显式采用当前 MXM 支持的 INT8 与 BF16 scale；原来的 Direct16 浮点权重程序需要
重新量化和调度，不能逐字转换。数学库只用于初始化 LUT、编译期常量和测试参考答案。

## 构建分类

```powershell
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

`FTLPU_BUILD_EXTENDED_TESTS=ON` 默认启用当前 MEM、SXM、DMA、ICU、算子及集成测试。
`FTLPU_BUILD_LEGACY_TARGETS=ON` 额外编译历史编码/独立部件回归。这些历史编码测试使用
单独生成的 `ftlpu-lpu32.json` 头文件和库，避免把 8192 行 SRAM 的旧字节镜像按 2048 行
配置误解码；这不会改变当前整机目标或启用旧整机执行。

Release 测试保留断言。Windows 整机测试包含大型对象，构建时为可执行文件配置
16 MiB 栈保留空间；之前默认的 1 MiB 不足以承载部分整机夹具。

当前硬件配置只接受实际实现的原生结构：两个 MXM weight buffer、16 个 VXM ALU，
以及原生 dequant/overlap 数据通路。不能仅保存一个无效的配置值而继续按另一种结构执行。
逻辑 SRAM 深度与启用的 MXM 数量仍可按现有约束选择。

## 历史程序与验证边界

原始大规模调度保存在 `tests/archive/`。当前恢复的算子/model 测试入口使用原生接口，
其中小规模回归包含非整块矩阵和 mask；历史 SmolLM2 全尺寸性能数字不代表这些新调度。
旧完整模型的性能与逐拍等价不能由几个小规模测试推导出来。

`kernel.native.layer` 连续执行 RMSNorm、Q 投影、量化 KV Attention、O 投影、残差、
RMSNorm、FFN 和残差，所有中间输入来自上一阶段结果。其验证尺寸为 2 token、hidden 16、
intermediate 35、KV 长度 13；KV 由外部给定，不包含 RoPE 或缓存更新。
`kernel.native.decode_attention` 覆盖单 query、129 项 KV。
全尺寸 decode FFN 数值用例为 `[1,576] → [1,1536] → [1,576]`，可运行
`native_kernel_test ffn_full`，或配置 `-DFTLPU_BUILD_FULL_SHAPE_TESTS=ON` 加入 CTest。
这些入口均不声称复现历史调度的吞吐率。

2026-12-08 本地验证：Windows LLVM-MinGW Release、`ftlpu-rtl-lpu32.json`，开启扩展
及历史独立部件测试，CTest **88/88 通过**。另行运行 `ffn_full` 通过（设备模型累计
309,561 拍，包含宿主逐块装入后的串行设备调度）。`kernel.native.boundary` 验证了
577 特征的 RMSNorm/Softmax 跨 256 条命令批次保留累加状态，以及 35 token 跨物理向量分块。

MEM/SXM 回归脚本现在构建当前目标，不再引用已移除的 FP32 VXM 测试名称。
整机仍保留明确的能力边界，例如原有未实现指令不会因为本次接口迁移而自动实现。
本次 C++ 回归也不等于整芯片 RTL 对拍；RTL 对拍需要另外提供 VMODEL 源码和仿真工具。
