# ICU Repeat2D 宿主排程

`Repeat2D` 将上一条功能指令视为坐标 `(0, 0)`，先遍历内层 i，再推进外层 o。
两个计数都包含基点。

```text
cycle(o, i) = base_cycle + o * outer_interval + i * inner_interval
delta(o, i) = o * outer_stride + i * inner_stride
```

## 整机入口

[队列生成器](../include/ftlpu/icu/distributed_queue.hpp) 的 `append_native_copies`
在装载前为 MEM、SXM T/P 和 VXM 控制队列逐点生成原生字，并为发射间隔插入 NOP。
每条副本和 NOP 都占本地 i-MEM 空间。发射时间必须严格递增，计数和间隔均须为正。
这些队列的原生镜像会拒绝直接写入的 `Repeat` 和 `Repeat2D` 描述符。

`MemAddress` 把 delta 加到基点的 Bank 内行地址，结果必须落在该 Bank 内。
SXM 与 VXM 控制指令使用 `None`，有效维度步长为零。需要压缩 MEM 指令时可使用
[MEM 多维排程](icu_mem_stream_nd.zh-CN.md)。MXM 使用 [NMX2 描述符](fu_instruction_frontends.zh-CN.md)，
VXM 运算使用 [驻留控制器](native_vxm_system.zh-CN.md)。

## 通用控制字编解码

下表给出 [独立编解码器](../include/ftlpu/core/instruction_codec.hpp) 的 96 位格式。
其字段限制只适用于显式编码该控制字的调用方。

| 位段 | 字段 |
| --- | --- |
| 1:0 | `Extended` 扩展控制 opcode |
| 11:2 | inner_count |
| 21:12 | outer_count |
| 37:22 | inner_interval |
| 53:38 | outer_interval |
| 69:54 | 有符号 inner_stride |
| 85:70 | 有符号 outer_stride |
| 87:86 | induction target |
| 91:88 | 扩展 subtype = 1 |
| 95:92 | 保留 |

字段范围为 count `1..1023`、interval `1..65535`、stride
`-32768..32767`。`outer_interval` 必须大于一个 inner wave 的最后发射 offset。
