# 共享 QCTL 控制池

每芯片 512 条共享记录，单队列上限 16 条，每队列 4 条缓存。共享读端口为 1，读延迟 2 拍，请求启动间隔 1 拍。
配置来自机型 JSON 的 ICU 段。程序装载器在 DMA 提交后预取控制记录。

`WAIT_EVENT` 消费匹配令牌后可以同拍执行后继操作。SYNC 释放和 NOTIFY 各占用一拍。
控制在 Macro 发射之前检查。等待时本队列保持逻辑时钟、循环、活跃上下文和译码状态，已发出的请求仍可返回。
其他队列及已经发出的数据流水继续推进。

`MEM_PACKET` 在队列边界激活独立 transport store，由 MEM 同步包控制握手、占用时间与完成通知。
全局屏障见 [BARR](common_barrier_protocol.zh-CN.md)。测试入口为 `unit.icu.queue_control`、`unit.icu.common_barrier` 和 `subsystem.program.loader`。
