# 参数化 MEM 指令与内部编码

[MemInstruction](../include/ftlpu/mem/instruction.hpp) 是整机和端口的共同入口。
[编解码器](../include/ftlpu/core/instruction_codec.hpp) 根据每个 Bank 的实际深度校验地址。
物理指令使用 32 位容器，row 字段为 `[29:15]`，未使用的高位必须为零。
指令时序、模式交接和编译器空拍规则见 [MEM 时序](mem_scheduling_contract.md)。

## 内部标准位域

| 位 | 名称 | 含义 |
|---|---|---|
| `[31]` | preserve | Write 时 0 为消费输入，1 为 WriteTap；Read 必须为 0 |
| `[30]` | delay3 | 0：每个 Superlane 交界处传播 1 拍；1：传播 3 拍 |
| `[29:15]` | row | 15 位 SRAM 行地址，须小于物理深度和有效深度 |
| `[14:9]` | map_stream | 普通及对角访问忽略此字段，路由指令携带映射流 |
| `[8]` | direction | 0 为 East，1 为 West |
| `[7:3]` | stream_index | Stream Register 编号 0～31 |
| `[2:0]` | opcode | Read=0、Write=1、Gather=3、Scatter=4、DiagonalRead=5、DiagonalWrite=6。2、7 保留。 |

Bank 由物理队列选择。每条指令随 Superlane 传播，重复通过队列调度。

## 操作语义

- Read：读取本地 SRAM 行，按 direction/stream_index 产生带有效位的读响应。
- Write：从所选 Stream Register 接收完整行，写入 SRAM 并消费输入；缺少有效数据时报告故障。
- WriteTap：与 Write 使用同一 opcode，设置 preserve=1；写入但不消费输入。
  输入无效时是本地空操作，地址等合法性检查仍生效。

- DiagonalRead 和 DiagonalWrite 按 SL 数对齐地址组，逐 SL 在组内循环加一。见 [SXM 排程](sxm_scheduling_contract.md)。
- Gather 从 Bank 的地址 FIFO 读取向量地址，用于路由数据访问。
- Scatter 支持编解码，执行时报告错误。

`delay3` 只改变指令到达下一 Superlane 的时间；不改变本地操作、SRAM 响应延迟或数据宽度。
每条有效指令在每个 Superlane 执行一次，两种模式均支持每拍一条。
连续相同字仍是连续的多个操作。模式随指令传播，不修改其他在途指令的模式。

示例：`0x00000000` 为短模式 Read 行 0、East Stream 0；
`0x40000000` 为相同本地操作，采用 3 拍层间传播。

## 发令入口

普通指令通过 `enqueue_mem` 发射，二维循环调度用 `enqueue_mem_macro`。
`enqueue_mem_stream_nd` 和 `enqueue_mem_slice_program` 将多维排程展开为 Macro v1。
独立端口与整机的执行范围见 [MEM 指令能力](rtl_alignment.md#mem)。
