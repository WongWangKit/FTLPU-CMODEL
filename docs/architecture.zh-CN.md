# FTLPU-CMODEL 架构说明

本文以默认的 LPU32 配置为例。公开 Groq LPU/TSP 资料只作为架构参考。
本文中的字段宽度、时序规则和功能行为均属于本 CModel。

## 1. 当前配置

中心向量形态为：

```text
4 个 tile/superlane x 8 lane = 32 个元素
```

| 属性 | 当前值 |
| --- | ---: |
| Hemisphere | 2 |
| MEM slice | 每侧 52 个，全芯片 104 个 |
| MEM group | 每侧 13 个，每组 4 个 slice |
| Stream-register column | 每侧 16 个（`sreg0..sreg15`） |
| 每 lane stream | 32 条 eastward + 32 条 westward |
| Stream-register 位宽 | 1 byte |
| SRAM 容量 | 每 slice 两个 256 KiB 单口 bank，全芯片 52 MiB |
| MXM | 共 4 个，每侧 2 个 |
| MXM 阵列 | 32 × 32 BF16 乘法、FP32 累加 |
| VXM | 中心 1 个 slice，每 lane 16 个 ALU |
| SXM | 每侧 1 个四-tile slice |

SRAM 几何参数由硬件 target JSON 选择。默认配置中，每个 MEM slice 拥有两个独立的
`8192 x 32-byte = 256 KiB` 单口 bank。每个 row 横跨 4 个 tile；指令波到达某个
tile 时，该 tile 只访问自己的 8-byte segment。两个 hemisphere 共 104 个同构
slice，总容量为 `104 x 2 x 256 KiB = 52 MiB`。bank 由 ICU queue 身份选择，
MEM 指令携带 bank-local row address。

## 2. 完整芯片拓扑

```text
MXM2/MXM3 <-> SXM.W <-> C2C.W <-> MEM.W(52) <-> VXM <-> MEM.E(52) <-> C2C.E <-> SXM.E <-> MXM0/MXM1
```

两个 hemisphere 使用相同的局部朝向：

- `sreg0` 靠近 VXM；
- 13 个 MEM group 位于 `sreg0..sreg13`；
- 每个 hemisphere 在 MEM 边界 `sreg13` 各有独立的 C2C TX/RX endpoint；
- [分布式接口](distributed_axi.zh-CN.md)中，D 与 Peer 同时连接，分别使用固定的普通 west stream，数据沿 SR 传播后由目标 MEM `Write` 写入 SRAM；
- C2C 与 SXM 之间增加一拍 SR，`sreg14` 是 C2C/SXM 边界；
- SXM 把 `sreg14` 连接到 MXM 边界 `sreg15`；
- topology 的 `forward` flow 从 VXM 流向 MXM，runtime/ISA 使用 `E0..E31`
  表示这组局部 stream；
- topology 的 `reverse` flow 从 MXM 流向 VXM，runtime/ISA 使用 `W0..W31`
  表示这组局部 stream；
- fabric 名称 `east`/`west` 表示全局 hemisphere 位置，flow 则是局部方向：East
  fabric 的 `forward` 在物理上向东，West fabric 的 `forward` 在物理上向西。

全局 MEM queue `0..103`、MXM `0..1` 属于 East；MEM queue `104..207`、MXM
`2..3` 属于 West。

共享 stream fabric 采用逐拍 current/next state：功能单元读取当前状态并暂存输出，
整系统最后统一 commit。当前拍写入的数据到下一拍才可见。

### 广播消费

同一拍内，多个功能单元可以消费同一个物理 stream-register cell，并观察到相同的
数据和 vector tag。消费是幂等的，只表示“至少有一个消费者”：

- 任一消费者都会阻止该值继续被动传播；
- 多个读取者合法；
- 多个生产者向同一个 next-state cell 写不同数据仍然非法。

广播允许本地两个 MXM 共用一对 activation stream，但不能让权重和 activation
占用相同 stream ID。

## 3. 时钟与控制流

MXM 输入指令每 3 拍推进一个 Superlane，MEM 读指令用 `delay3` 与之对齐。后端与结果每拍推进一个 Superlane。各 tile 的指令和数据须同拍到达。

一次 `TspSliceSystem::tick()` 完成：

1. ICU 从每条 queue 分发下一条 command；
2. MEM、SXM、VXM、MXM 读取当前 stream-register state；
3. 功能单元消费 operand，并暂存输出；
4. 未被消费的数据暂存 passive link；
5. 共享 stream fabric commit next state。

整系统测试在 cycle 0 前初始化输入并装入 ICU queue。时钟开始后只调用 `tick()`，
直到离线 schedule 完成。

## 4. MEM

### 组织方式

独立端口 `CModel::mem` 与整机 `TspSliceSystem` 共用 `MemArrayModel::Bank` 的 SRAM、
指令传播和执行逻辑。接口和示例见 [MEM 端口说明](rtl_alignment.md#mem)。

每个 hemisphere 有 52 个 MEM slice column，每个 slice 有两条独立指令队列，
分别控制 bank0 和 bank1。相邻四个
slice 组成一个 group，位于两个 stream-register boundary 之间。全部 52 个 slice
均使用同构 SRAM。MXM 累加器位于各自的后端。

每个 bank 是单端口：同一 bank 同拍只能执行一次 Read 或 Write；bank0 和 bank1
可以同拍工作，包括访问相同的 bank-local row 编号。

### 指令

- `Read(address, stream)` 读取 tile-local 8-byte SRAM segment，写入一条 stream；
- `Write(address, stream)` 消费一条 8-byte stream segment 并写入 SRAM；
- `WriteTap` 观察有效输入，保留其继续传播的资格。
- `DiagonalRead`、`DiagonalWrite` 在对齐行组内逐 SL 循环递增行号。
- `Gather` 从路由地址 FIFO 取得向量行号。`Scatter` 仅有编码，逐 lane 写入尚未实现。

一条指令波最终经过四个 tile，因此完整指令波以四个错拍的 8-byte segment 搬运
一个 32-byte 物理向量 row。

### 地址

`MemInstruction::address` 是 Bank 内的行号，由 `mem.rows_per_bank` 限定。
默认 LPU32 使用 `0..2047`。队列选择 Bank。
[原生 MEM 字](mem_instructions.md) 为行号预留 15 位，[Macro 初始地址](icu_macro_scheduler.zh-CN.md) 的位宽由 Bank 深度计算。

## 5. MXM

`TspSliceSystem` 和 `ftlpu::CModel` 共用 `rtl::MxmCore`，包括五条独立指令流、逐行权重入口、BF16 Supercell 阵列和 FP32 累加后端。详见 [指令编码](mxm_instructions.md) 和 [时序约定](mxm_scheduling_contract.md)。

以本行入口采样为 L1，INT8、FP4、FP8 经反量化在 L5 写入首列，原始 BF16 从 E6/E7 直装在 L3 写入。两条路径共用写口。Load 指令选择 Matrix 或 Column 以及目标权重 Buffer。

## 6. VXM

端口入口 `CModel::vxm` 和整机入口 `VxmSlice` 共用 `rtl::VxmTile` 和 `rtl::VxmAlu`。
每个 Superlane 配一套 Tile 和驻留控制器。Q0 至 Q7 同时配置 C0 至 C7 和镜像 C8 至 C15。
两侧各自保存数据、累加器和输出状态。

算术程序使用 `VxmProgram`。每个 run 指定起拍、驻留配置、立即数和可选的逐 token 重复。
支持 2、4、8 级链。链头所在 block b 从 4b 和 4b+2 起始的两对 SR 读取左右操作数。
链尾所在 block b 从 2b 起始的一对 SR 写出。FP16 和 BF16 各一拍，FP32 在同一对 SR
上分低、高两拍传输。未消费的外部流通过被动桥转发。

支持 Bypass、Add、Subtract、Multiply、Negate、Max、Exp、Reciprocal、Rsqrt、Log。
四种特殊函数均使用 64 行 LUT。算术镜像使用 `ProgramStorage::NativeVxm` 和 NVX1。
发射时序见[原生 VXM 接口](native_vxm_system.zh-CN.md)。
控制队列保留同步和 Top-K。

## 7. SXM

系统的每个 hemisphere 有一个独立的 SXM 和 T、P 两条 ICU 队列。通过 `sxm.transpose_architecture` 选择 `mem-buffered` 或 `fifo`。
两者都允许从两个方向的 SR 取数，8 位和 16 位元素分别使用一条和两条相邻的字节流。

- T 队列的 `LocalTranspose` 可直接接 MXM 直出。每个 SL 只有一份 L×L 移位寄存器阵列。
  数据从底边向上或从右边向左逐拍移位，装入下一块时沿同一方向移出上一块。
  LPU32 每 8 拍可启动一块，首列在 8 拍后输出。
- P 队列的 `VectorRotate` 每拍可发射一次。分级 2 选 1 MUX 在 SL 之间循环移动整段数据，
  保持段内 lane 顺序。LPU32 默认输入对齐 3 拍，交换 2 拍，SL0 在发射后第 5 拍输出。

`mem-buffered` 将中间数据保存在 MEM。编译器安排普通写入、对角线读、旋转和对角线写。
`fifo` 允许 T 队列发出 `FifoTranspose`，使用连续两条字节 SR、逐 SL 延迟和交换网络完成整矩阵转置。
在 LPU32 上，32×32 矩阵的首段延迟和发射间隔均为 32 拍。
不同 SL 数量的延迟计算和存储规模见 [SXM 时序约定](sxm_scheduling_contract.md)。

## 8. ICU 与 ISA

参考配置的队列分组如下。

| Queue 类别 | 数量 |
| --- | ---: |
| MEM | 208 |
| MXM 程序 | 4 个单元，每个有 Compute、Load、Parameter、Dequant、Backend 五条指令流 |
| VXM | 1 条驻留程序队列和 8 条控制队列，Top-K 使用队列 0 |
| SXM Transpose/Permute | 4 |
| C2C TX/RX/DMA | 6 |

`NOP N` 使本地队列等待 N 拍。宿主将 MEM、SXM 和 VXM 控制队列的 `Repeat n,d` 展开成
间隔 d 拍的 n 条副本及所需的 NOP。MEM 可指定有符号行步长。二维排程见 [Repeat2D](icu_repeat_2d.zh-CN.md)。

同步、通知和事件等待见[队列控制](queue_control_shared_pool.zh-CN.md)。

当前紧凑 codec 覆盖：

- MEM 原生队列的 96 位字中包含 32 位 [MEM 指令](mem_instructions.md)。
- 以 32 位字存储的 [NMX2 程序](fu_instruction_frontends.zh-CN.md)
- VXM 算术程序使用 32 位 NVX1 存储字，Top-K 与同步控制使用 96 位 ICU 队列。

`LocalTranspose`、`FifoTranspose` 和 `VectorRotate` 各占一个 96 位 native i-MEM 字。
源、目的 SR 和字节平面数由指令给出，P 另含 shift。见
[`native_packet.hpp`](../include/ftlpu/sxm/native_packet.hpp)。

## 9. 调度模式

### W8A16 权重与 Activation 共存

INT8 量化权重默认从 E0 输入，参数按需读取 E1 至 E5。激活值可选用独立的相邻两条字节流，例如 E8/E9。编译器须按各自采样沿安排 MEM 读取。

### 权重乒乓

projection reduction 中，Compute 使用 buffer `k mod 2`，MEM、Dequant 和 Load 同时把
reduction `k+1` 准备到另一个 buffer。SRAM slice、stream ID、MXM Dequant queue 和
load queue 都是显式调度资源。

### Accumulator 生命周期

RTL LPU32 的每个结果组有 1024 个逻辑地址。地址 `a` 对应 Bank `a % 2`、行 `a / 2`。以 Backend 发射为 L，AccStore 在 L+1 读、L+3 采样新部分和、L+6 写回原地址。AccOut 输出结果，不修改 SRAM。

### 单端口 MEM

地址不同也不能消除 slice 冲突。只要 Read、Write 占用同一物理 slice，其时间窗口
就必须错开。

## 10. 已验证整系统 Workload

### W8A16 Projection

原生投影回归覆盖 INT8 权重、BF16 scale 和激活、FP32 累加，见[算子验证范围](native_compatibility.zh-CN.md)。

### RMSNorm

`kernel.native.rmsnorm` 通过原生 VXM 完成平方、累加、求均值、加 epsilon、Rsqrt 和逐特征缩放。

### Attention

`kernel.native.attention` 和 `kernel.native.decode_attention` 使用原生投影、VXM Softmax 和外部提供的量化 K/V。

### Decoder Layer Decode

`kernel.native.layer` 依次执行 RMSNorm、Q 投影、Attention、输出投影、残差、RMSNorm、FFN 和残差。
该测试直接使用外部 K/V，未包含 RoPE 和缓存更新。

当前模型规模和验证范围见[原生算子与模型回归](native_compatibility.zh-CN.md)。

### 多 executable 边界

`TspSliceSystem::reset_execution_state()` 在 command binary 之间建立干净的
cycle-0 边界。它会 reset ICU queue、MEM 指令与 stream 状态、MXM datapath
和 accumulator、VXM、SXM 以及系统 cycle，但保留 MEM SRAM 内容。模型级执行
需要区分这两类状态：decoder activation 可以继续驻留在 SRAM，而每一层都不会
继承上一层残留的 pipeline 或 stream 状态。

## 11. 日志与调度图

`TspSliceSystem::LogSinks` 可开启按模块的逐拍记录。示例排程覆盖 [MEM 对角读写](figures/sxm-lpu32-mem-buffered.svg) 和 [FIFO 转置](figures/sxm-lpu32-fifo.svg)。

## 12. 验证边界

原生算子由宿主负责分块、布局和相邻算子的输入准备。测试张量规模见[算子与联合回归](native_compatibility.zh-CN.md)。
程序镜像、SRAM 容量和队列边界由[整机执行路径](fu_instruction_frontends.zh-CN.md)及机型 JSON 定义。RTL 对拍需独立运行。
