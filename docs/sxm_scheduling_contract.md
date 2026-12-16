# SXM transpose / MEM / permute 时序约定

[SxmSlice](../include/ftlpu/sxm/slice.hpp) 根据 `sxm.transpose_architecture` 选择 `mem-buffered` 或 `fifo`。
[时序常量](../include/ftlpu/sxm/config.hpp) 中 S 为 Superlane 数，L 为每层 lane 数，W=S×L 为向量宽度。

## `mem-buffered` 整矩阵转置

`MXM → LocalTranspose（可选）→ MEM 源区 → DiagonalRead → VectorRotate → DiagonalWrite → MEM 目标区`

`MemBuffered` 指跨块重排的中间数据存放在 MEM 的 SRAM。局部转置通过 SR 接收 MXM 直出或 MEM 读出的数据，
每个 SL 在自己的寄存器阵列内完成 L×L 转置并写回 SR。只做局部转置时，无需分配 MEM 中间区。
完整的块间 permute 由 MEM 变址访问与 SXM 循环平移共同完成。
矩阵块之间的数据依赖由 MEM 保存数据、编译器安排时间解决。该配置无需分配整矩阵转置 FIFO。
SXM 指令携带源 SR、目的 SR、字节平面数，P 指令额外携带 shift。SRAM 地址只属于 MEM 指令。

## `fifo` 整矩阵转置

`MXM 或 MEM → SR → 局部移位阵列 → 入口 FIFO → SL 交换网络 → 出口 FIFO → SR`

一条 `FifoTranspose` 从相邻两条同向 SR 读取 W×W 个 16 位元素。每个 SL 连续输入 W 拍，每 L 行切换一次移位方向。
每个时刻按目的 SL 交换整段 L 个元素。S 为 2 的幂时使用 S−1 级寄存器的蝶形交换网络，否则使用 S 级相邻交换。
输入端 SR 已有每 SL 一拍的偏移，因此只需额外补 L−1 拍。出口按相反顺序补齐，恢复相邻 SL 相差一拍的输出时序。

| 行为 | 时序 |
|---|---|
| SL s 采样原矩阵第 r 行 | t+s+r，0≤r<W |
| 入口 FIFO 深度 | s×(L−1) |
| 出口 FIFO 深度 | (S−1−s)×(L−1) |
| 首次输出延迟 F | S 为 2 的幂时为 W，其他情况为 W+1 |
| SL s 输出转置结果第 r 行的对应段 | t+F+s+r |
| 下一条整矩阵 T 最早发射 | t+W |
| 单矩阵从发射到排空 | F+W+S−1 拍 |

LPU32 的入口深度依次为 0、7、14、21，出口深度为 21、14、7、0。首段在 t+32 输出，末段在 t+66 输出。
单矩阵共占 67 拍，可在 t+32 开始接收下一矩阵。切换至局部 T 或 P 前须排空 FIFO 通路，反向切换也须排空局部通路。

## 两种实现共用的移位寄存器阵列

每个 SL 只有一份 [L×L×16 bit 移位寄存器阵列](../include/ftlpu/sxm/transpose_shift_array.hpp)。
`planes=1/2` 分别使用一条或两条连续字节 SR。每个有效移位拍，所有寄存器同时向上或向左移动一格。
每个位置按方向选择下方或右方邻居的旧值，最下行和最右列从对应输入边界取数。
输出取移位前的上边或左边。周期计数只控制采样和输出窗口，不生成阵列写地址。

以 LPU32 的 SL0 连续接收 A、B、C 三块为例。

| 周期 | 移位方向 | 移入 | 移出 |
|---|---|---|---|
| 0～7 | 向上 | 底边接 A 的各行 | 无有效输出 |
| 8～15 | 向左 | 右边接 B 的各行 | 左边依次送出 A 的各列 |
| 16～23 | 向上 | 底边接 C 的各行 | 上边依次送出 B 的各列 |
| 24～31 | 向左 | 右边移入空值 | 左边依次送出 C 的各列 |

同一 SL 的输入和输出重叠时只移位一次。只有输出时，输入边界补无效值，上一块仍按期排空。
只有输入时继续移入，移出的空值不写 SR。没有输入和输出时阵列保持。字节平面、valid 和标签同步移动。

下表给出一条 `LocalTranspose` 在 t 发射时的局部时序。

| 行为 | SL s 的周期 |
|---|---|
| 输入第 r 行，0≤r<L | t+s+r |
| 输出原块第 c 列，0≤c<L | t+s+L+c |
| 下一块最早发射 | t+L |

相邻块可以间隔 L 拍或更久。每接受一条 T 指令，下一块的装入方向翻转一次。
本块沿与装入方向垂直的方向排出。可以在块边界改变源/目的 SR 和 planes，控制随本块前进。
控制队列仅保存时刻、端口、方向等元数据；在途块不各自分配一份数据存储。

## 向量循环平移

P 每拍最多发射一条，处理一个跨所有 SL 的向量。每个 SL 的 L 个 lane 整段移动，lane 内顺序不变。
右移 shift 时，源 SL s 到达目的 `(s+shift) mod S`，目的 d 取源 `(d−shift) mod S`。

交换网络有 `N = ceil(log2(S))` 级 2 选 1 MUX。第 i 级根据 shift 的第 i 位，
为每个目的 d 选择上一级的 d 或 `(d−2^i) mod S`。各级按真实 S 回绕，支持非 2 的幂。
每拍最多串联 `G = sxm.rotate_mux_levels_per_cycle` 级，默认 G=1。末组也打拍，
交换延迟为 `D = max(1, ceil(N/G))`。S=1 保留一级直通寄存器。shift=0 也经过所有寄存器。

| 阶段 | 周期/固定延迟 |
|---|---|
| SL s 采样 | t+s |
| 输入对齐 | S−1−s 拍，所有段在 t+S−1 对齐 |
| 2 选 1 MUX 流水线 | D 拍 |
| 目的 d 输出 | t+S−1+D+d（输出侧再延迟 d 拍） |

默认 LPU16、32、64 分别有 2、4、8 个 SL，SL0 输出分别在 t+2、t+5、t+10。
最后一段在 t+2(S−1)+D 提交。编译期常量 `sxm_config::rotate_latency` 给出 SL0 延迟。

shift、SR、planes 可以逐条变化。valid/控制与数据同步，空拍也逐级前进，不做反压或弹性等待。
输入和输出均为 SL0 最先，相邻 SL 差一拍。这里仅对齐一个向量，不等待多个矩阵块产生。
T/P 可以并行使用不同的 SR；编译器必须避免同拍重复消费同一输入段或写同一输出段。

## MEM 对角线寻址

源/目标分别分配互不重叠、按 S 行对齐的完整行组。每个 SL 内所有 lane 共用该层地址。
对角线编号 h，0≤h<S：

| 指令 | SL0 参数 | SL s 行为 |
|---|---|---|
| DiagonalRead | 源组首 + ((S−h) mod S) | 读源组首 + ((s−h) mod S) |
| VectorRotate | shift=(S−h) mod S | 数据送往 (s−h) mod S |
| DiagonalWrite | 目标组首 + h | 写目标组首 + ((s+h) mod S) |

MEM 在层间将组内偏移加一并对 S 回绕，组首保持不变；普通 Read/Write 仍逐层使用相同地址。
编译器根据 MEM 请求延迟、实际 SR 传输距离和上述 P 时序倒推发射周期；写后读取必须满足可见性，源/目标不允许未经分析的原位覆盖。

## 存储规模与验证范围

数据位容量（不包括 valid、标签、控制和选择逻辑）：

- 局部 T 阵列占 `S×L×L×16 bit`，每 SL 一份。
- `fifo` 另有两侧 FIFO 合计 `S×(S−1)×(L−1)` 段，加上 `S×exchange_stages` 段交换寄存器。每段为 L×16 bit。
- P 的输入和输出对齐各占 `S(S−1)/2` 段，交换占 `S×D` 段，合计 `S×(S−1+D)×L×16 bit`。
- S=4、L=8、G=1 时，局部阵列为 4096 bit，P 为 2560 bit。`fifo` 的对齐 FIFO 和交换寄存器另占 12288 bit。

`unit.sxm.single_array` 在装入 1 到 L 行后分别切换方向，检查边界数据的位置和空值。
另从 SR 外部检查连续块、空拍、方向/宽度切换、并行 T/P、逐拍 valid、数据、last/tag 和 reset。
`subsystem.sxm.mem_vector_rotate` 检查 MEM→T→MEM→P→MEM 的读写地址和完整矩阵结果；4×8 的 East 用例包含 MXM 输出。

`unit.sxm.fifo_transpose` 检查连续矩阵、间隔发射和逐拍数据。`fifo` 配置还在整机回归中检查整矩阵转置和 MEM 写回。指令与编码见 [SXM 指令说明](sxm_instruction_status.md)。
本次是 CModel 固定容量结构与周期模型更新，不代表 RTL 综合、面积或功耗已验证。
