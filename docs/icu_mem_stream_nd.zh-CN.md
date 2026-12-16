# MEM 多维排程

`InstructionControlUnit::enqueue_mem_stream_nd(queue, schedule, instruction)` 接收一到三维的宿主排程。
维度 0 是最内层，维度 1 是外层，维度 2 对应平面。只使用 `rank` 范围内的计数和步长。

```text
cycle = start_cycle + i * cycle_strides[0] + j * cycle_strides[1] + k * cycle_strides[2]
row   = address     + i * operand_strides[0] + j * operand_strides[1] + k * operand_strides[2]
```

每个平面生成一条两层循环的 MEM Macro v1 描述符。计数和时间步长为正，高维时间步长须覆盖低维跨度。
起拍按物理队列局部周期给出。每条描述符保留指令的 SR、preserve 和 delay3。平面之间及不同排程之间允许交错。
描述符在组装位流前按起拍排序。地址越界、取指过晚、同拍多次发射或上下文不足会报错。

写完排程后调用 `prime_raw_macro_frontends()`，再启动程序。实际 i-MEM 用量由打包后的 96 位字数决定。
[单测](../tests/unit/icu/mem_stream_nd_test.cpp) 逐拍核对 3×2×2 排程和另一条交错读取，并检查越界时未留下部分程序。
