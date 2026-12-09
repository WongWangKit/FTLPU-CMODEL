# SXM transpose / MEM / permute 时序约定

更新：2026-12-03。范围：CModel 默认 `MemBuffered` 数据通路。
参数定义：`include/ftlpu/sxm/config.hpp`。S 为 Superlane 数，L 为每层 lane 数。

## 数据通路与职责

`MXM → LocalTranspose（可选）→ MEM 源区 → DiagonalRead → VectorRotate → DiagonalWrite → MEM 目标区`

Transpose 只处理每个 SL 内的 L×L 小块；permute 由 MEM 变址访问与 SXM 循环平移共同完成。
矩阵块之间的数据依赖由 MEM 保存数据、编译器安排时间解决。默认通路不包含整块矩阵 FIFO transpose 或 `(L−1)×SL` 长延迟阵列。
SXM 指令携带源 SR、目的 SR、字节平面数，P 指令额外携带 shift。SRAM 地址只属于 MEM 指令。

## 单份转置阵列

每个 SL 只有一份 L×L×16 bit 数据阵列。planes=1/2 分别使用一个/两个连续字节 SR；数据格式只作为位模式搬运。
第一块逐行填入；输出其列时，将下一块的输入行写到已读取的列。下一轮逐行读出，逐行覆盖，再交替方向。
每拍读 L 个旧元素、写 L 个新元素；同拍重用位置必须先读旧值再写新值。不移动未选中的元素。
这是并行读写的寄存器阵列约定，不能直接替换为一拍只支持一次访问的单端口 SRAM。

指令在 t 发射时：

| 行为 | SL s 的周期 |
|---|---|
| 输入第 r 行，0≤r<L | t+s+r |
| 输出原块第 c 列，0≤c<L | t+s+L+c |
| 下一块最早发射 | t+L |

相邻块可以间隔 L 拍或更久；输出不等下一块到来才开始。方向随每条已接受的 T 指令交替，空拍不改变方向。
可以在块边界改变源/目的 SR 和 planes，控制随本块前进。新块不得覆盖旧块尚未读出的数据。
控制队列仅保存时刻、端口、方向等元数据；在途块不各自分配一份数据存储。

## 向量循环平移

P 每拍最多发射一条，处理一个跨所有 SL 的向量。每个 SL 的 L 个 lane 整段移动，lane 内顺序不变。
右移 shift 时，源 SL s 到达目的 `(s+shift) mod S`；目的 d 取源 `(d−shift) mod S`。

| 阶段 | 周期/固定延迟 |
|---|---|
| SL s 采样 | t+s |
| 输入对齐 | S−1−s 拍，所有段在 t+S−1 对齐 |
| 循环交换寄存级 | 1 拍 |
| 目的 d 输出 | t+S+d（输出侧再延迟 d 拍） |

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

- T：`S×L×L×16 bit`，每 SL 一份。
- P：输入对齐 `S(S−1)/2` 段 + 交换 `S` 段 + 输出对齐 `S(S−1)/2` 段，即 `S²×L×16 bit`。
- S=4、L=8 时，T 为 4096 bit，P 为 2048 bit。

`unit.sxm.single_array` 从 SR 外部检查连续块、空拍、方向/宽度切换、并行 T/P、逐拍 valid、数据、last/tag 和 reset。
`subsystem.sxm.mem_vector_rotate` 检查 MEM→T→MEM→P→MEM 的读写地址和完整矩阵结果；4×8 的 East 用例包含 MXM 输出。

旧 `LocalBlocks`、`WideStreaming` 仅为显式选择的历史兼容模型，默认 SXM 不实例化它们。远程 FIFO 方案不接入默认执行路径。
本次是 CModel 固定容量结构与周期模型更新，不代表 RTL 综合、面积或功耗已验证。
