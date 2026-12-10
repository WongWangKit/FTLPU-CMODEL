# 整机与 MoE 的新版 MXM 接口

`TspSliceSystem` 现在使用 `rtl::MxmCore`。整机不再执行旧的单拍 MXM、
`IWDirect16`、IS 或计算/累加混合指令。MEM 的 group、bank、slice 组织及本地 SXM
实现保持原样；MEM 增加逐指令的 `delay3`，用于对齐新版 MXM。

`ftlpu::CModel` 仍是独立 RTL 模块的端口模型；整机包含 ICU、MEM、SR、SXM、VXM、
DMA 和 MoE 控制器，入口是 `ftlpu/system/tsp_slice_system.hpp`。

## 原始 BF16 权重

Dequant 的 native 值 `110` 选择 BF16 直装，`111` 非法。配对的 Load 决定 weight buffer 和 Matrix/Column 长度。每行在 L1 原子接收 E6 低字节和 E7 高字节，原始 16 bit 在 L3 被首列写口采样。此模式不需要 ParamLoad。原量化路径保留既有写入延迟，同时请求同一写口会置 fault 并抑制两个写入。排程在切换格式前应排空旧流水。

端口回归 `unit.mxm.bf16_direct` 覆盖两个 buffer、32 拍 Matrix、1 拍 Column、缺失单 lane 的半字、保留编码和混合格式写冲突。将 VModel 的 `lpu_mxm_bf16_direct_tb` 输出与 `mxm_bf16_direct_test` 输出分别保存为文本，再执行 `python scripts/compare_mxm_bf16_direct.py rtl.trace cmodel.trace`，以消费首拍为原点，逐项对照 528 条写入观测。

## 五条独立指令流

| `MxmStream` | 原始指令 | 用途 |
| --- | --- | --- |
| `Compute` | `rtl::ComputeInstruction`，7 bit | BF16 activation 流号、权重 buffer |
| `Load` | `rtl::LoadInstruction`，2 bit | 权重 buffer、Matrix/Column 加载 |
| `Parameter` | `rtl::ParamLoadInstruction`，5 bit | scale/zero 格式及参数 buffer |
| `Dequant` | `rtl::DequantInstruction`，3 bit | INT8/FP4/FP8 格式及参数 buffer |
| `Backend` | `rtl::BackendInstruction` | DirectOut/Store/AccStore/AccOut、地址、输出精度 |

`MxmProgram` 包含单元号、SR 绑定和 `MxmCommandRun` 列表。
每个 run 的 `start/count/interval` 是相对于程序启动的 **launch** 时刻，
ICU 在 launch 前一拍 enqueue，所以 `start` 必须至少为 1。每个时刻每条流最多
发一条指令；不同流可以同拍发射。缺少输入、错误后端时序或队列溢出会报错，不自动等待。

```cpp
ftlpu::MxmProgram program;
program.unit = 0;
program.result_stream = ftlpu::StreamId::West(16).packed();
program.runs = {
    {ftlpu::MxmStream::Parameter, 32, 1, 1,
     ftlpu::rtl::ParamLoadInstruction{}.encode()},
    {ftlpu::MxmStream::Load, 36, 1, 1,
     ftlpu::rtl::LoadInstruction{}.encode()},
    {ftlpu::MxmStream::Dequant, 36, 32, 1,
     ftlpu::rtl::DequantInstruction{}.encode()},
    {ftlpu::MxmStream::Compute, 84, 32, 1,
     ftlpu::rtl::ComputeInstruction{8, false}.encode()},
    {ftlpu::MxmStream::Backend, 107, 32, 1,
     ftlpu::rtl::BackendInstruction{
         ftlpu::rtl::BackendOperation::DirectOut, 0, true}.encode({})}
};
system.icu().install_mxm_program(program);
system.icu().launch_mxm_program(0);
```

这是 LPU32 的 MXM 控制部分；运行前还要安排对应的 MEM 读写。
完整可运行数据链路见 `tests/subsystem/system/native_mxm_test.cpp`。
后端 `address_step` 可逐次改变累加器行地址，其他流不使用该字段。

## 数据与时序

activation 占相邻两条 byte stream，低字节在前，6 bit 流号包含 E/W 方向。
流号不能落在同方向最后一条 SR。默认权重量化值用流 0，参数用流 1..5，
通过 `weight_q_stream/parameter_streams` 配置；参数和权重从现有 MXM weight 边界取数。
BF16 scale=1 的两字节是 `0x80, 0x3f`。Matrix Load 在每个 SL 本地连续接收
`SL 数 × lane 数` 拍权重，Dequant 必须逐拍配套。权重移入链的排列与旧 Direct16 不同，
编译器必须按新版顺序准备权重；测试中的单位矩阵覆盖了该排列。

结果默认写 W16 起的连续 stream：BF16 用两条、FP32 用四条，低字节在前。
MXM 的第 c 个结果列映射到第 c 个 SL，每个 lane 保存一个输出元素。

设 SL 数为 S、Compute 在 T 拍 launch：

| 边界事件 | 周期 |
| --- | --- |
| 第 s 个 SL 采样 activation | `T + 1 + 3*s` |
| 对应 Backend 在南端 launch | `T + 4*S + 7` |
| 第 s 个 SL 的结果写入 MXM 输出 SR | `T + 4*S + 13 + s` |

参数、权重与 Dequant 的采样同样按 3 拍逐 SL 错开。Backend 和结果返回按 1 拍逐列错开。
上表是本模型时钟沿约定；下游 FU 读取输出 SR 还需要下一拍及实际布线路径延迟。

MEM macro 的原生模板可用 `MemInstruction::Read(...).with_delay3()` 对齐输入。bit 30 保存在完整模板中，同一读指令在相邻 SL 间错开三拍。
MXM 输出写回通常使用 1 拍 MEM 指令，因为输出相邻 SL 相差 1 拍。
最后一条 3 拍指令在 L 发射后，同一队列切回 1 拍最早是 `L + 1 + 2*(S-1)`。

## MoE 任务与程序加载

`ExpertMacroTemplateDescriptor::mxm_programs` 保存新版 MXM 程序。
MEM/VXM/SXM 仍放在 `queues` 中，旧 MXM queue kind 1/2/3 会被拒绝。
每次 expert 任务在输入 Gather、权重搬运完成后绑定模板，统一启动各条流。
run 的 `per_token=true` 表示次数为 `count × valid_rows`；
`task_weight_buffer=true` 将 Compute/Load 的 buffer 绑定到该任务选中的权重缓冲区。
需要固定批长或 padding 的 kernel 应显式安排对应次数和数据，运行时不隐式补 token。

MEM 的输入/输出基址、token 数仍由现有任务绑定器更新。任务完成需要同时满足：
指令流结束、MXM/MEM/SXM/SR 等流水排空、所有有效 token 的输出提交 SRAM。
测试重用同一模板执行 1、3、32 个 token 的任务，验证了地址绑定与提交计数。
原来的四拍 Gate 权重绑定及 `gate_hit_cycle_advance` 属于旧格式，会明确拒绝；
新模板必须显式安排新版 Matrix Load/Dequant。

含新版 MXM 的 expert 使用 `RCU6`，内含 `NMX2`。VXM 专用模板可使用 `RCU5`。
独立整机程序通过 `encode_mxm_program_image` 产生 `NMX2`，使用
`ProgramStorage::NativeMxm`、`IcuQueueMode::Macro` 经 DDR/DMA ProgramLoader 加载。
镜像中的 unit 必须与 `ProgramImage::queue_index` 一致，字宽为 4 byte。
旧 MXM iMEM 镜像会被拒绝。旧 kernel 的性能数字不适用于新接口。

## 验证

```powershell
cmake -S . -B out/native -G Ninja -DCMAKE_CXX_COMPILER=clang++
cmake --build out/native
ctest --test-dir out/native --output-on-failure
```

默认回归包含 MEM 1/3 拍切换、原生 MXM 数值/时序、MEM→MXM→MEM、MoE 模板复用、
MXM→SXM 转置、routing、量化边界和 DMA 程序加载。旧 MXM 执行测试和旧 kernel 已退出
构建；旧 ISA 编解码资料仅供识别历史文件，不提供旧执行通路。
