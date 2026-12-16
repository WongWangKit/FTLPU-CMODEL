# SXM 宿主排程

`enqueue_sxm_transpose_tile_program` 支持 `LocalTranspose`，在 `fifo` 配置下还支持 `FifoTranspose`。
`enqueue_sxm_permute_tile_program` 接收 `VectorRotate`。宿主在 [原生 T/P 队列](../include/ftlpu/icu/distributed_queue.hpp)
将排程展开为每次发射的 96 位字与间隔所需的 NOP。设备侧使用普通 native 指令。

排程支持一维或二维，发射周期为 `start_cycle + i × cycle_strides[0] + j × cycle_strides[1]`。
一维时 j 为零。每个排程内的源 SR、目的 SR、宽度和 shift 固定，操作数步长必须为零。
shift 变化时需要另发指令。T 与 P 使用独立的队列，按各自的程序顺序追加。

例如起拍为 4，计数为 3、2，步长为 2、11 的 P 排程在 4、6、8、15、17、19 拍发射。
`LocalTranspose` 的发射间隔至少为 L 拍，`FifoTranspose` 至少为 S×L 拍。整矩阵 FIFO 和局部 T/P 切换前需排空当前通路。详见 [时序约定](sxm_scheduling_contract.md)
和 [队列测试](../tests/unit/icu/sxm_tile_program_test.cpp)。
