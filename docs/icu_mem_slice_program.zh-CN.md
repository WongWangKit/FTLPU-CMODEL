# MEM 单队列多操作排程

`InstructionControlUnit::enqueue_mem_slice_program(queue, program)` 在同一物理 Bank 队列中安排 1 至 16 个操作。
各操作共享 [多维排程](icu_mem_stream_nd.zh-CN.md) 的计数和时间步长。
共享域的 `induction_target` 为 `None`，地址步长全零。每个操作提供独立的起拍偏移、地址步长和 MEM 指令。

宿主为每个操作的每个平面生成一条 Macro v1 描述符，按起拍排序，经过物理 i-MEM 和译码器发射。
程序组装失败时撤销本次新增的描述符。冲突检查遵守单端口 Bank 的每拍一次访问限制。
写完所有队列后执行 `prime_raw_macro_frontends()`。

[测试](../tests/unit/icu/mem_slice_program_test.cpp) 在第 3、5、7 拍读取 100、101、102 行，在第 4、6、8 拍写入 200、202、204 行。
