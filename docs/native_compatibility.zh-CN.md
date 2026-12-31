# 原生算子与联合回归

指令镜像及发射规则见[四个 FU 的指令前端](fu_instruction_frontends.zh-CN.md)。

整机使用本地 MEM/SXM、原生 MXM 和原生 VXM。MXM 的相邻 Superlane 输入间隔为 3 拍，量化权重和 BF16 直装分别在 L5、L3 写入首列。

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
MXM accumulator SRAM 中。VXM 帧使用 FP32 两拍输入，镜像链同步查表。
默认 FP32 输出两拍，启用 `bf16_output` 后输出一拍。计算结果经 MEM 写回后读取。
构造 `Native` 时会初始化其 Exp、Reciprocal、Rsqrt、Log LUT；如需自定义系数，应使用
底层原生程序接口自行配置。帧接口接受从 C0 开始的一组 FP32 镜像链，并在写队列前验证。

这是宿主驱动的算子调度接口：宿主负责张量布局整理、分块和相邻算子的输入准备。
输入来自已提供的张量，算术由设备模型执行。它要求独占、已排空的程序边界，使用
East MEM bank 0 的 scratch slices；不能在已被 RCU 占用的 expert 任务中递归调用。
RCU 的设备内任务继续使用 `ExpertMacroTemplateDescriptor` 的原生 MXM/VXM 程序。
算子间宿主整理的耗时不计入设备周期，设备周期只包含模型执行时间。

KV 算子采用 INT8 权重和 BF16 scale。原始 BF16 权重可通过 `Dequant=110` 配合 E6/E7 直装。数学库只用于初始化 LUT、编译期常量和测试参考答案。

## 构建和验证边界

`FTLPU_HARDWARE_CONFIG` 同时决定编解码器、模块和整机使用的硬件几何。
`FTLPU_BUILD_EXTENDED_TESTS=ON` 启用 ICU、DMA、路由、MEM、SXM 和编解码联合测试。
`FTLPU_BUILD_FULL_SHAPE_TESTS=ON` 启用 `model.native.ffn_full`，执行 576→1536→576 的单 token FFN。

```sh
cmake -S . -B build -DFTLPU_BUILD_EXTENDED_TESTS=ON -DFTLPU_BUILD_FULL_SHAPE_TESTS=ON
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

投影、RMSNorm、SwiGLU、Softmax、Attention 及组合层由 `kernel.native.*` 覆盖，包含非整块输入和 mask。
`subsystem.mxm.native` 覆盖 1、3、32 行专家任务。程序装载及整机转置分别由
`subsystem.program.loader` 和 `subsystem.sxm.mem_vector_rotate` 验证。
上述命令验证 C++ 模型。RTL 仿真与外部编译器的程序验证需要各自的工具和输入。
