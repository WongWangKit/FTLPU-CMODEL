# C2C 共享 SR 接收通路

默认 LPU32 的 D 口和 Peer 口分别接入不同的普通 SR。绑定、方向及兼容转送见[分布式 AXI](distributed_axi.zh-CN.md)。

系统不再提供直写 SRAM 或专用 C2C stream 的接收旁路：

```text
host -> DDR4 -> C2C DMA -> C2C RX -> 普通 west SR -> MEM Write -> SRAM
```

每个物理 `(hemisphere, slice, bank)` 只有一个 MEM ICU、一个本地 i-MEM、
一个 FIFO 和一个程序计数器。native 模式下，普通 MEM 读、写和 tap 指令
与 `MEM_WRITE_SYNC` 共用这一条程序流；不存在 C2C sidecar MEM queue 或第二个
命令上下文。`MEM_WRITE_SYNC` 在 i-MEM 中占连续两个 96-bit 字：第一个字是同步
header，第二个字是原生 MEM write template。

runtime loader 在 launch 之前把这条两字指令插入 MEM 程序；launch 之后不会追加
或修改本地 i-MEM。唯一的程序计数器走到 `MEM_WRITE_SYNC` 后，该指令占据队头，
等待 C2C RX 发给目标 MEM ICU 的匹配点对点通知，后续普通 MEM 指令不能旁路。
描述符保存 vector 数量、目标起始地址和步长、SR ID，以及固定的 RX-to-MEM
传播延迟。每个通知 token 自带一个从 0 开始的相对 age counter；每个 ICU tick
完成发射判断后，该 counter 增加 1。age 达到 `transport_latency + 1` 时，对应的
`Write` 才可发射，其中额外的 1 拍表示寄存后的到达边界。ICU 不保存或比较任何
全局/绝对 cycle。连续 vector 因而可以每拍写一个；DDR 延迟抖动产生气泡时，
唯一的 MEM 命令流会停在当前指令，不会读取无效 SR segment。

普通同步写仍受 MEM 单口、SR 生产者和路由冲突约束。发出最后一条写指令不能发布页；
要等对应代次、序号、slice 和 Bank 的最后一个 tile 实际提交。显式窗口另有限期。

DDR 服务、预取及整机时序见[分布式 AXI](distributed_axi.zh-CN.md)。host 的 `initialize_vector` 和
`read_vector` 只访问外存，不能绕过片内路径。
