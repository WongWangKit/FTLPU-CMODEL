# SXM 指令与执行路径

整机 `TspSliceSystem` 每个半球实例化一个 [SxmSlice](../include/ftlpu/sxm/slice.hpp)。
通过机型 JSON 的 `sxm.transpose_architecture` 选择整矩阵转置实现，重新配置并编译后生效。

| 配置值 | 实现 | 整矩阵排程 |
|---|---|---|
| `mem-buffered` | [SxmMemBuffered](../include/ftlpu/sxm/mem_buffered.hpp) | 局部 T、MEM 对角线访问和 P |
| `fifo` | [SxmFifoTranspose](../include/ftlpu/sxm/fifo_transpose.hpp) | 一条整矩阵 T，逐 SL 延迟、交换和输出对齐 |

每个 SL 的局部转置使用单份 [移位寄存器阵列](../include/ftlpu/sxm/transpose_shift_array.hpp)。
两种实现均可通过 SR 接收 MXM 直出或 MEM 读出。原有机型继续选 `mem-buffered`。

## 执行与编码

| ICU 队列 | 宿主接口 | 指令 | native 首个 32 位字段 |
|---|---|---|---|
| T | `enqueue_sxm_transpose` | `SxmInstruction::LocalTranspose(src, dst, planes)` | 0 |
| T | `enqueue_sxm_transpose` | `SxmInstruction::FifoTranspose(src, dst)`，仅 `fifo` | 0 |
| P | `enqueue_sxm_permute` | `SxmInstruction::VectorRotate(src, dst, shift, planes)` | 4 |

[原生编解码](../include/ftlpu/sxm/native_packet.hpp) 对每条操作使用一个 96 位 i-MEM 字。
中间 32 位的低 6 位是源 SR，接着 6 位是目的 SR，位 12 为 planes−1，位 13 起为 shift。
末尾 32 位和其他保留位必须为零。局部 T 要求 shift 为零，P 要求 `0 ≤ shift < S`。
整矩阵 T 使用中间字的 `[13:12]=11`，更高位为零，固定为两条字节 SR。该标记只对 T 生效。
`planes=1` 传输一个字节，`planes=2` 使用同方向的相邻两条 SR 传输一个 16 位元素。
两种配置都支持原有局部 T 和 P 并行发射。整矩阵 T 与局部 T/P 切换前需先排空当前通路。
`fifo` 的 T 队列也可装入 packed Macro v1。P 队列使用 native 指令。

局部 T 在 t 发射，SL s 从 t+s 起装入 L 行，t+s+L 起输出原矩阵的 L 列，每 L 拍可发射一次。
P 可每拍发射，目的 SL d 在 `t + sxm_config::rotate_latency + d` 输出。
默认 LPU32 的 L=8、S=4。局部 T 的首列在 t+8 输出，P 的首段在 t+5 输出。
`FifoTranspose` 在 t+32 开始输出 32×32 矩阵的转置，每 32 拍可以发射下一条。
同一配置的所有 shift 共用相同延迟。详见 [SXM 时序约定](sxm_scheduling_contract.md)。

## 程序生成

整机使用机型 JSON。独立 `SxmSlice` 通过 `SxmTransposeArchitecture::MemBuffered` 或 `SxmTransposeArchitecture::Fifo` 选择实现。
设备镜像使用 96 位 native 格式。宿主侧的 `isa::EncodedSxmInstruction` 保存两个 32 位字，分别为流操作标记与操作数。
`push_sxm_tile_program` 在宿主端展开一至二维排程，使用 T 或 P 队列。参见 [ICU 排程](icu_sxm_tile_program.zh-CN.md)。

## `mem-buffered` 的跨块转置

对 S 个 SL、每层 L 个 lane 的稠密矩阵，编译器依次安排局部转置、普通 MEM 写入、对角线读、向量旋转、对角线写和普通行读回。
中间区和目标区使用互不重叠的 S 行对齐地址组。对角线 h 的旋转距离为 `(S−h) mod S`。
源层 j 的数据到达目的层 `(j−h) mod S`，保持 SL 段内 lane 顺序。
完整排程、SR 端口和逐拍地址检查见 [整机回归](../tests/subsystem/sxm/mem_vector_rotate_test.cpp)。
