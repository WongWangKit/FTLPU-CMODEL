# ICU Macro 调度与预取

MEM 使用 96 位 i-MEM。宿主通过 `enqueue_mem_macro`、[多维排程](icu_mem_stream_nd.zh-CN.md) 或
[单队列多操作排程](icu_mem_slice_program.zh-CN.md) 生成描述符。
`encode_mem_macro_image` 将描述符写成 Macro v1 位流，低位在前，字段可以跨字。
程序装载器可从 DDR 装载该格式，或由宿主调用 `write_mem_raw_macro_imem` 和 `configure_mem_raw_macro_imem`。
`fifo` 机型的 SXM T 队列也支持 Macro v1，T 指令使用固定的流操作数。P 队列使用 native 字。

## 物理前端

[译码器](../include/ftlpu/icu/macro_bitstream_decoder.hpp) 读取控制字、差分字典、首条绝对状态、重复段和指令模板。
MEM 初始行地址位宽为 `bit_width(rows_per_bank - 1)`。例如 2048 行占 11 位，8192 行占 13 位。
SXM T 不携带地址递增字段。译码结果进入有容量限制的 DDB。
`prime_raw_macro_frontends()` 同步预填充 MEM 和已启用的 T 队列，预取期间程序时钟保持。

每个 [active context](../include/ftlpu/icu/active_macro_context.hpp) 占 256 位，记录原生操作、循环、时间和地址状态。
[队列](../include/ftlpu/icu/distributed_queue.hpp) 比较所有有效槽的下一发射时刻。一个队列每拍最多发射一条。
同拍多个命中、错过发射周期及无法按期分配上下文都会抛出 `StaticScheduleError`。
`macro_queue_frontend_statistics()` 返回实际装入的 MEM 和 SXM T 队列统计。

## 整机接口

MXM 使用 NMX2 的五条指令流，VXM 运算使用 NVX1 驻留程序。详见[指令前端](fu_instruction_frontends.zh-CN.md)。
`unit.icu.macro_schedule` 检查 40 个在途上下文及第 41 个超容量请求。
`unit.icu.raw_macro_decoder` 独立检查位域、差分、绑定和反压。两者与整机共用所选机型。
