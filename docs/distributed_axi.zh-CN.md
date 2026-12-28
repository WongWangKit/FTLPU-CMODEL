# LPU32 分布式 AXI、DMA 与 DDR

本页说明基于 `main@e0a63a7` 迁入 [`dma_hz@79b7838`](https://github.com/WongWangKit/FTLPU-CMODEL/tree/79b783896c5a7281451ffaa4797c63d6736aa795) 的事务模型。**原配置默认仍走原 DMA。** 需要四条指令链和分布式数据端口时，在同一份 LPU32 配置上显式开启详细 DMA 和 BANKED 时序。编译器、运行器和 CModel 应共用生成器、配置和选项，使用独立构建目录。

## 选择执行路径

在 CModel 仓库根目录配置。下例使用 `ftlpu-lpu32.json`，也可换成 `ftlpu-rtl-lpu32.json` 并另选构建目录。

```powershell
cmake -S . -B out/axi-lpu32 -DCMAKE_BUILD_TYPE=Release `
  "-DFTLPU_HARDWARE_CONFIG=$PWD/config/ftlpu-lpu32.json" `
  -DFTLPU_DDR_TIMING=BANKED -DFTLPU_DETAILED_DMA=ON
cmake --build out/axi-lpu32 --config Release --target axi_burst_test distributed_axi_test native_window_test
ctest --test-dir out/axi-lpu32 -C Release --no-tests=error --output-on-failure -R '^subsystem[.]axi[.](burst|distributed|native_window)$'
```

| 选择 | 实际入口及适用范围 |
|---|---|
| `FTLPU_DETAILED_DMA=OFF`，默认 | [dma.hpp](../include/ftlpu/c2c/dma.hpp) 和 [program_loader.hpp](../include/ftlpu/system/program_loader.hpp) 选择同目录的 `_baseline.hpp`。单链装载、旧 DMA 和既有接线继续工作。DDR 默认 FLAT，可显式 BANKED。AUTO 只对目标名为 `ftlpu-max` 的配置选 BANKED，包括 FIFO32。 |
| `FTLPU_DETAILED_DMA=ON` | 同一对入口选择 [dma_axi.hpp](../include/ftlpu/c2c/dma_axi.hpp) 和 [program_loader_axi.hpp](../include/ftlpu/system/program_loader_axi.hpp)。要求 BANKED，双侧各 52 个 MEM slice、每 slice 两个 Bank、4×8 B 向量、32 B C2C 与装载总线、500 MHz、64 个 SR。LPU32 的 AUTO 会解析为 FLAT，配置期拒绝该组合。 |
| MAX | 保留[主线宽向量时序](ddr_bank_timing.zh-CN.md)。320 B 向量跨 256 B 条带时按实际片段字节扣费，标准 FIFO16 和独立 FIFO32 配置均不启用详细 DMA。 |

[生成器](../cmake/FTLPUHardwareConfig.cmake) 从目标解析容量和时序。现有 JSON 无需追加 `distributed_axi`。若外部配置显式提供该对象，需要开启详细开关，版本、beat、SR 接线、DDR 几何、指令记录容量和 QCTL 目标数必须满足校验。I RX 和 D TX 容量不能超过目标 FIFO。仅修改生成头会造成编译端和运行端不一致。

### 与源分支的差异

| 项目 | 源分支的默认 RTL-LPU32 | 本实现开启详细 DMA 后 |
|---|---|---|
| SRAM 每 Bank 行数 | 8192 | [RTL-LPU32](../config/ftlpu-rtl-lpu32.json) 仍为 2048，[LPU32](../config/ftlpu-lpu32.json) 仍为 8192。保持各自的 MEM Macro 地址宽度及 ICU 深度。 |
| DDR 峰值配置、效率字段、请求项 | 704 GB/s、100%、4096 | 51.2 GB/s、90%、256。DDR 服务按峰值字段分配拍内预算，效率字段保留给排程估算。 |
| 端口与容量 | 44 个服务槽，D RX/TX 各 128/64，I RX 128 | 16 个 D 口加 4 个只读 I 口。全局 `transfer_channels` 默认 16，D RX 每口共享 128 个 32 B 位置，D TX 和 I RX 保持各 16。服务上限与端口数量独立。 |
| 事务与完成 | 逐 beat 调用 DDR 并附带突发元数据 | 一个地址握手接收整笔事务，按 beat 占用信用。读逐拍回应，写只在末拍后产生一次 B。复用主线 [DdrBankTiming](../include/ftlpu/c2c/ddr_bank_timing.hpp) 和 [Ddr4Model](../include/ftlpu/c2c/ddr4.hpp)，两条路径共享存储和 Bank 实现。 |
| 归属与兼容 | 镜像允许未声明传输 ABI，窗口可能消费同口普通 Load 的数据 | 详细装载器逐镜像校验传输 ABI。窗口占用端口时拒绝混入未配对 Load、RX 或由外部取走队首，发射前检查实际向量标记。 |

## 整机时钟和数据流

### D 口读请求与接收容量

[原 LPU32 的 DMA](../include/ftlpu/c2c/dma_baseline.hpp) 用 `dma_fifo_depth_vectors=16` 统一限制未返回和已返回未消费的向量。[develop_hz 的读引擎](https://github.com/WongWangKit/FTLPU-VMODEL/blob/805f491ccf058d438e97b1bf3816e2090b13bf1b/rtl/dma_distributed/lpu_dma_axi_read.sv#L28-L36) 每个 D 口仅有一块 `ram[128]`，由两个上下文共享。沿[数据口](https://github.com/WongWangKit/FTLPU-VMODEL/blob/805f491ccf058d438e97b1bf3816e2090b13bf1b/rtl/dma_distributed/lpu_dma_data_port.sv#L42-L46)到 Native 传输流水，没有第二级 16 深度 FIFO。详细模式使用 [AxiProfile::data_rx_beats](../include/ftlpu/c2c/axi_profile.hpp) 映射同一接收预算，合计 128 格。直接构造 `C2cDmaEngine` 时可显式指定小容量做回压测试。整机入口仍接受原 JSON 的 FIFO 参数，D RX 取分布式容量，指令装载器保持原有 I RX 容量。

1. 连续读以剩余向量数、32 beat 和 4 KiB 边界确定长度。准备 AR 时检查边沿前的 ID、整笔接收空间，地址寄存器在握手前保持。DDR 只在握手时计费，同拍可准备下一笔。首个 R 到达前可连续发出四笔 32 beat。
2. `reserved_rx_beats()` 包括已准备但未握手的普通读、已发出未交付的 beat 和等候下游取走的数据。索引元数据单独占 ID。RLAST 归还 ID，接收空间仍由数据占用。采样 R 的边沿写入 RAM，下一拍预取，随后 Native 可接受，禁止同拍旁路。
3. Native 每取走一个向量释放一个位置。若第 32 次消费发生在 t，满足其他条件时 t+1 可以准备下一笔 32 beat，t+2 握手。仅剩一个向量时释放一格即可准备尾包。Native 最终写入 MEM 的回执独立计数。

[AXI 测试](../tests/subsystem/c2c/axi_burst_test.cpp) 覆盖 AR 停顿、四笔连续读、满载后按整笔补发、单拍尾包、单 ID 复用、同步读和 4 KiB 分割。更新该时序后应重建使用这些头文件的程序。指令编码、DDR 带宽、I RX、D TX 和旧模型均保持原设定。

每个物理周期只调用一次 [C2cDmaSystem::tick](../include/ftlpu/system/c2c_dma_system.hpp)。它依次推进 ProgramLoader、片内系统（含两侧 DMA 和 ICU）、本芯片共享 DDR，再观察程序完成。不要在外层另调 DDR 或 DMA 的 `tick()`。双芯片用 [DualChipC2cSystem::tick](../include/ftlpu/system/dual_chip_c2c_system.hpp) 驱动两套独立的芯片和 DDR，随后推进双向 Peer 链路。

| 端点 | 物理端口和接线 | 约束 |
|---|---|---|
| 数据 D | DDR 口 0–7 属东侧，8–15 属西侧。每侧 D0–D7 依次接 SR24、25、26、27、28、29、18、19。Load 经 RX 走 W，Store 经 TX 走 E。 | 每口两个读上下文、一个写上下文，默认最多 24 个读 ID 和 16 个写 ID。实际在途量还受 FIFO、DDR 队列和背压约束。 |
| 指令 I | DDR 口 16–19 只读，每侧两条链，同侧按近端计。 | 每链最多两个待处理镜像、8 个在途读事务和 64 B 重组空间。每拍至多向 I 端提交一个新镜像描述符，四链共享 DDR。 |
| Peer P | 每侧 P0、P1 使用 SR30、31，连接到另一芯片的对侧。 | 默认每向量 1 拍串行化，再飞行 2 拍。RX 深度 4，取走数据后信用回程 1 拍。Peer 不产生本地 DDR 请求。 |

调用方应使用 [AxiProfile::data_sr 和 peer_sr](../include/ftlpu/c2c/axi_profile.hpp) 选择接点。D6/SR30 和 D7/SR31 会被拒绝。计算可以在无冲突周期复用 SR。Peer TX 没有同步 MEM 读请求端口，带该通知的发送会报错。跨芯片后需要改用另一条 SR 时，可用 `enqueue_relay` 显式预约空闲 Bank 和暂存行，先从 P 写入 MEM，再按排程读出。发送完成不能替代对端接收和 MEM 提交。程序切换须排空在途数据、接收队列和未回信用，活动 Peer 不能跨计算 HOLD。

## DDR 请求、仲裁与响应

- **D 口读请求准入。** 同一半球内多个已准备好的 AR 竞争有限 DDR 请求信用时，按轮转次序为整笔 Burst 分配空间，跳过 AR 背压的端口。轮到的长请求空间不足时不让后面的短请求连续抢占。共享 DDR 仍按实际握手扣除信用，D 口各自保留 RX 和 ID。该规则处理 CModel 有限请求队列的竞争，未对跨半球和 I 口作同等公平性保证。VMODEL 的双通道服务夹具没有实现相同的队列准入策略。

详细模式的 `request_read_burst(address, lane, burst)` 和 `request_write_burst(address, lane, burst, data)` 使用 `lane=2*port` 表示读，`lane=2*port+1` 表示写。`Burst{id, count, station, access, skid}` 中 `id` 为 8 位 AXI ID，`count` 是向量数，`station` 取 0–6，`access` 取连续、跨步、索引元数据对应的 0、1、2。跨步和元数据请求一次只取一拍。仅写首拍可使用 AW 前已接收的一个 W 缓冲。

- **原子准入。** 每口每方向每拍至多一次地址握手。DDR 在分配请求号前校验方向、整拍对齐、1–32 beat、4 KiB 边界、写载荷数量、ID、地址口和全部请求额度。拒绝不会接收半笔。低层直接提交时不可用会抛错，DMA 引擎会先等信用和握手。
- **命令与数据分离。** 地址 bit 8 选通道，去掉该位后每 8192 B 一页，页号模 16 选 Bank，商选行。每通道每 Bank 每拍最多一条命令。一个 Burst 内同一 256 B 条带共享命令，跨条带后重新仲裁，仅首段读付基础延迟。
- **默认拍数。** 行命中、首次开行、换行分别增加 0、4、10 拍。同侧 D0–D3 为近端，D4–D7 为远端。近、远、跨侧分别加 0、1、3 拍。同 Bank 换方向命令至少间隔 2 拍。命中有优先级，满足时序且等待达到 64 拍的候选按年龄提权。反方向请求仍须等待换向条件。
- **共享带宽。** 每通道每 5 拍提供 8 个 32 B beat。无刷新时两通道从周期 0 开始的额度依次为 `1,2,1,2,2` 和 `1,2,2,1,2`，读写共用，空闲不积累。刷新按 `edge=cycle+1` 判定，通道 1、0 首次分别在边沿 1950、3900，之后每 3900 拍关行并停服 175 拍。已调度数据可在刷新后继续。
- **回包。** 默认 R 为 35 拍加 0–15 拍抖动，末次 W 到 B 为 25 拍加 0–10 拍抖动。抖动由种子、ID、端口以及读地址相位决定。名义时间包含 DMA 下一次采样边沿。仲裁、刷新和 `ready(port)` 的 AR/R/AW/W/B 背压会推迟实际完成。多拍读默认优先最早受理且可服务的请求，纯单拍按 RID 轮转。可显式设 `oldest_ready=false` 观察 ID 轮转。
- **信用。** API 返回首个请求号 `first`，第 i 个 R 的请求号为 `first+i`，唯一 B 对应 `first+count-1`。每次实际服务释放相应拍的请求额度，最后一个写额度保留至 B。ID 在同口同方向内独占至 RLAST 或 B。DMA 按发起顺序将读数据交给 RX。写数据服务按本口请求号归还 TX 信用，Store 完成还要等所有 B。

### 最小独立测试

下面用 D0 一次 AR 读取地址 224 与 256。两个向量分别落在通道 0 和 1。仅在这种独立 DDR 测试中直接驱动它的时钟。整机调用方使用上文系统入口。

```cpp
#include "ftlpu/c2c/ddr4.hpp"
#include <stdexcept>

void read_two_beats() {
    ftlpu::Ddr4Model ddr;
    ftlpu::C2cVector a{}, b{};
    a.payload[0][0] = 11;
    b.payload[0][0] = 22;
    ddr.initialize_vector(224, a);
    ddr.initialize_vector(256, b);
    const auto first = ddr.request_read_burst(224, 0, {7, 2});
    for (unsigned t = 0; t < 256 && !ddr.read_completion_ready(first + 1); ++t)
        ddr.tick();
    if (!ddr.read_completion_ready(first + 1) ||
        ddr.pop_read_completion(first).vector.payload != a.payload ||
        ddr.pop_read_completion(first + 1).vector.payload != b.payload ||
        !ddr.drained())
        throw std::runtime_error("AXI read failed");
}
```

同样的两拍请求从 4064 开始会跨 4 KiB，DDR 直接拒绝。在 [DMA 引擎](../include/ftlpu/c2c/dma_axi.hpp) 上发 `C2cDmaInstruction::Load(4064, 33)`，引擎会按页边界和实际 FIFO 拆成 1、16、16 三次 AR。每侧 D 描述符默认 512 bit，以 256 bit/拍发布，空闲不积攒额度，各口描述符 FIFO 深度 8。地址及非零步长均须按 32 B 对齐。引擎检查同口读写别名，跨口依赖由排程保证。

## 何时可以使用数据或启动程序

**数据到达 RX 后仍需提交到 MEM。** [显式窗口](../include/ftlpu/c2c/native_window.hpp) 用 `C2cDmaSystem::submit_load` 配对 DMA、RX 和同步 MEM 写。按代际、阶段、序号、端口、slice 和 Bank 管理归属。每侧最多 16 个待退休窗口，每口最多两个，默认每口最多 21 个已发射且未完全提交的向量。提交方必须在相关队列启动前完成计划。

窗口区间为 `[first, limit)`。设路由距离为 d，Load 末次发射后需预留 `1+d+4` 拍。控制器逐拍检查期限，即使 R 停顿或计算 HOLD 也会报超时。启用独立搬运时使用 transport MEM 队列，HOLD 仍须有目标支持和正确的屏障程序。最后一个 tile 真正提交后才可按序退休。未读回执保留到 `acknowledge()`。普通静态分页使用同步标签、屏障及真实提交，不会自动获得窗口回执。Store 的容量公式只给排程下界，当前显式窗口接口只实现 Load。

**指令读完后仍需写入和准备前端。** [ProgramLoader](../include/ftlpu/system/program_loader_axi.hpp) 根据 `owner()` 将目标分到四链。非对齐镜像覆盖首尾整拍，重组时丢弃前缀和尾部无效字节。例如源地址 4093、长度 1920 B 时传输 1952 B，实际写入 1920 B。控制表和 `wait_for_previous` 要等此前镜像全部提交后的下一拍才可进入。运行中的程序可预取独立的下一批普通 iMEM、原生 MXM 或 VXM 镜像到有限 RX，须等当前程序完成且资源排空后再 `activate_prefetched()`，预取不改写活动 iMEM。

检查 `statistics()` 中的 `source_done`（每镜像）、`all_images_committed`、`frontend_ready`、`program_start`、`kernel_done_cycle`。只有启动请求和外部依赖均就绪，[ICU](../include/ftlpu/system/icu.hpp) 才开始从已装载的物理队列取指、译码和发射。直接装载程序不会产生这段指令 DMA 时间。

## 兼容、诊断与边界

- `ProgramImage::transport_abi` 在详细构建中新建时默认使用 `AxiProfile::abi()`。详细装载器拒绝零值和不匹配值，也检查目标重复、混合代际和控制目录顺序。旧格式基线可接收零值。ABI 绑定解析后的目标、接线、容量和配置摘要。跨模式请重新编译程序及包含 C++ 头的目标，不能给旧包直接补一个当前 ABI 值。
- `indexed` 只用于显式 C++ Load。DDR 先读对齐的元数据向量，按小端 u32 索引检查范围和地址溢出，再按 512 B 步进。旧 raw DMA 包不能表示 indexed 或非零 station，编码时拒绝。窗口和代际信息也保留在清单或调度侧。
- `ddr4().dump(out)` 输出本次设置。`grants()` 只保留最近一拍，逐拍采集 `issue/command/ready/service`、实际字节数、ID、条带和端口。`histogram()` 给出命令分类，`counters()` 可区分描述符、ID、RX、TX、队首和别名等待。不同端口的等待会重叠，不能相加当作整机延迟。
- `locality=false`、`ideal=true` 和扩大独立端点 FIFO 仅供显式诊断。正常详细模式保留 Bank、带宽和背压。当前实现描述事务与周期，未覆盖完整引脚级锁存、窄写掩码、错误注入及任意跨任务错误隔离。芯片性能和 RTL 等价需另行实测。
- [突发与共享带宽](../tests/subsystem/c2c/axi_burst_test.cpp)、[整机与 Peer](../tests/subsystem/c2c/distributed_axi_test.cpp)、[窗口归属](../tests/subsystem/c2c/native_window_test.cpp)、[装载器](../tests/subsystem/system/program_loader_test.cpp) 是相应场景的验证入口。基线路径另保留 [Bank 时序测试](../tests/subsystem/c2c/ddr_bank_timing_test.cpp)。本页仅作功能参考。
