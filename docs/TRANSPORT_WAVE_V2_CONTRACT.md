# Product transport profile
[ProductTransportWave](../include/ftlpu/system/product_transport_wave.hpp) 是独立的 boundary 周期模型；在同一次 tick 提供当前两个 offer 和各自 ACK，读取 Edge.grant/start/retire、credit、result 和错误。new profile 不改变通用 TspSliceSystem、C2cDmaSystem、机器码 loader 或 validator。它有两半真实 MemArrayModel / SRF、Ddr4Model 和有限 ticket/FIFO；只有完整向量获准，实际 MEM commit 或 E 端 gather 退休。初始化及驱动见 [CTest](../tests/subsystem/c2c/product_transport_wave_test.cpp)。通过 stop_admission、set_boundary_enabled、reset_drained 与外部协调者交接，调用者必须提供真实外部 quiet 信号。此 profile 不是共享同一 TspSliceSystem SRAM 的整机异步后端。DDR transaction/burst 与 RTL 相位差见 r03 alignment report，不能用 CModel 拍数代替 RTL 延迟。
 
该专用 C++ 类只有显式构造后才启用，构造参数 independent 默认 true；传 false 得到描述符独占对照。产品 RTL 的 TRANSPORT_WAVE 参数则默认 0，联调时应显式指定双方配置。软件与设备统一语义见 [主契约](../../FTLPU-SOFTWARE/docs/PEER_DMA_HANDOFF.md)；[RTL 对照](../../FTLPU-VMODEL/docs/TRANSPORT_WAVE_V2_CONTRACT.md)。

## r04 冻结的建模边界
ProductTransportWave::Command 是已译码的普通线性 DMA 或单向量 Peer；没有 index address、未分类 Loader command table 或 REFILL 状态，所以不修改通用 C2C 模型，也不增加虚假的 cycle 对齐。驱动不能将 Indexed 展开成若干普通 LOAD 后并称为同一个并发 Context。Indexed/机器码交由专用执行路径；切换时先停双端准入、消费活动结果并验证外部链路和真实 drain。Loader command table 中已接收/当拍正接收的 endpoint LOAD，包括未分类窗口首次 Peer REFILL，使用 RTL 排他边界；不能只根据 ip_config 推断可预取。该 Profile 既不模拟 command-table ready 的边沿，也不与 TspSliceSystem 共享一份 SRAM。
