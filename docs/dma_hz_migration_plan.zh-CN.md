# 从 dma_hz 向 main 迁移 DMA 与 DDR 功能

2026-12-27 · CModel 本地分支 `codex/dma-hz-port` · 迁移前的评审快照

下文保留制定计划时的版本和实测值。实现和当前开关见[分布式 AXI 功能参考](distributed_axi.zh-CN.md)。按后续要求，旧 DMA 专属测试只在基线模式注册。最终交付范围和结果见[迁移验收记录](dma_hz_validation.zh-CN.md)。

**建议保留 main 的 DDR 控制器，先增加能原子接收整笔突发事务的接口，再接入数据 DMA、指令 DMA 和 Peer。** 最新 main 已移植源分支的 Bank 命令时序。如果直接替换 `ddr4.hpp`，会丢失 MAX 宽向量、部分带宽计量和现有的地址准入约束。首批交付建议只在两份现有 LPU32 配置上显式启用新端点，保留默认路径。

**优先解决三个问题。** 当前 main 的两份 LPU32 配置在 BANKED 下已有一项测试失败。现有 DDR 单地址接口无法直接承接多拍事务。源端普通 Load 与窗口 Load 混用会写错全部 32 B 仍返回成功。第 3 节给出复测结果，第 4 节按六批列出实现与验收，第 5 节提供复现命令。

本轮只建立分支、审查两侧实现、复测基线和制定计划。输入包括硬件配置、DDR 初始字节、程序镜像、ICU 队列和背压序列。需比较的输出包括 iMEM、SRAM、DDR 与对端收到的字节，以及每次授予、提交、回执和排空的时刻。跨拍状态包括 Bank 开行、刷新相位、队列信用、事务 ID、代际和提交归属。没有指定模型、层、序列长度、权重精度或 KV 状态，本轮不验收模型。

## 1. 比较范围和取舍

| 角色 | 固定版本 | 如何使用 |
|---|---|---|
| 目标与新分支起点 | [main · e0a63a7](https://github.com/WongWangKit/FTLPU-CMODEL/commit/e0a63a78cec8928f4b67e06735719ac698756e5b) | 远端核实。保留 [Bank 时序](ddr_bank_timing.zh-CN.md)、MAX FIFO16/32、NVX1 和可选 NVX2。原工作树的本地 main 及未提交修改不进入候选。 |
| 功能来源 | [dma_hz · 79b7838](https://github.com/WongWangKit/FTLPU-CMODEL/commit/79b783896c5a7281451ffaa4797c63d6736aa795) | 对照 [源端契约](https://github.com/WongWangKit/FTLPU-CMODEL/blob/79b783896c5a7281451ffaa4797c63d6736aa795/docs/distributed_axi.zh-CN.md)、实现和实测。只取经过验证的行为。 |
| 历史试验 | 本机 CModel `005569e → 0a64375 → 77eab8a → dbfc597` | 参考窗口互斥、W 信用归属、FIFO 限制、四链测试。该分支早于本次 DDR 更新。不要复制其中的旧版基线头和第二套 DDR 控制器。 |
| 联调对象 | [SOFTWARE · dd48a4f](https://github.com/WongWangKit/FTLPU-SOFTWARE/commit/dd48a4fd3f87788925627cb01a163576885f4cec) | 只读核对远端提交。旧试验 `062eecf / 7f7c5de / 4cfd24d` 基于 `83ff10b`，另有未提交修改，不能视作当前联调结果。 |

Git 共同祖先为 `c49f6ac`。两端各有 37 和 9 个独有提交。祖先到来源涉及 354 个文件，含 132 新增、111 修改和 111 删除。源分支通过快照同步过 `d188800`，从该内容基准到来源只有 66 个文件。当前两端树直接比较有 78 个文件不同。

以 `d188800 → 79b7838` 建立功能清单，逐项向 `e0a63a7` 的现有实现补缺。两侧相对内容基准同时改动了 7 个文件，包括根 CMake、配置生成器和模板、两份 C2C 文档、`c2c/ddr4.hpp`、`c2c/dma.hpp`。这些位置逐项重新实现和评审。不能沿用旧报告的零冲突结论，也不能只摘取末次提交，前序 `ad6ebcc` 已经包含主体功能。

| 处理方式 | 内容 |
|---|---|
| 沿用 main | [DdrBankTiming](../include/ftlpu/c2c/ddr_bank_timing.hpp)、[Ddr4Model](../include/ftlpu/c2c/ddr4.hpp) 的存储、命令、预算、刷新和既有单向量接口。保留 [DMA](../include/ftlpu/c2c/dma.hpp) 的分方向准入、Store 长度保护、MEM 提交追踪、HOLD、QCTL 和所有原测试。 |
| 提取并适配 | `c2c/axi_profile.hpp` 的拓扑和突发切分、事务 ID 与重排、`native_window.hpp`、四链装载、Peer 接线与信用、专家分页接口和逐请求轨迹。源测试按目标能力改写。 |
| 不随迁移引入 | 源端硬件 JSON、额外 SRAM 和缓冲、旧 FU 兼容头、MEM AffineRun 压缩、FFN 内核和手写排程、VXM/LUT 变更、历史带宽结论。保留 main 的 raw MEM/SXM Macro、NMX2、NVX1 及显式开启的 NVX2。 |

## 2. 时钟、接口和配置

[单芯片系统](../include/ftlpu/system/c2c_dma_system.hpp) 每个物理拍按下图推进。双芯片系统每芯片各有一个 DDR，Peer 走芯片间链路。程序装载和两侧数据搬运都只能向本芯片的同一个 DDR 请求服务。

```text
C2cDmaSystem::tick(t)
  ProgramLoader::tick(t)    I 取数、重组、iMEM 写入和就绪判断
  TspSliceSystem::tick      ICU 译码发令，D/P、SR 和 MEM 推进
  Ddr4Model::tick           本拍唯一一次 DDR 仲裁、数据服务和响应
  ++cycle                   已产生的响应在后续端点采样时可见
  observe_completion(t+1)   判定任务完成及排空
```

现有 BANKED 按地址 bit 8 每 256 B 切换通道。去掉通道位后，每 8192 B 为一页，页号模 16 选 Bank，商为行号。每通道每 Bank 每拍至多一条命令。命中、首次开行、换行分别增加 0、4、10 拍，同 Bank 换方向间隔至少 2 拍，近、远、跨侧增加 0、1、3 拍。64 拍是可调度请求的提权阈值，不能当作完成上界。通道 1/0 在寄存边沿 1950/3900 首次刷新，此后间隔 3900 拍，停服并关行 175 拍。后续事务只向该控制器提交命令，不重复计算开行和延迟。

### 建议的构建选择

保留 `FTLPU_DDR_TIMING=FLAT|BANKED|AUTO`。另提议增加默认关闭的 `FTLPU_DETAILED_DMA`，让端点协议和 DDR 时序独立可辨。下表的 ON 是待实现方案，当前新分支没有该开关。

| 选择 | 入口及行为 |
|---|---|
| OFF + FLAT 或 BANKED | 继续通过 `c2c/dma.hpp` 与 `system/program_loader.hpp` 使用现有 D、单链 I 和端口共享关系。只切换 DDR 时序不改变原有镜像格式。 |
| OFF + AUTO | 沿用 main，仅目标名为 `ftlpu-max` 时选择 BANKED，包括独立的 FIFO32 配置。 |
| ON + BANKED，且拓扑匹配 LPU32 | 拟启用新 D、四链 I、Peer 和显式窗口。编译器、运行器和 CModel 共用生成头、配置和接线表。一次程序执行中不切换协议。 |
| ON + 不兼容配置 | 配置期和运行时均拒绝。包括实际解析为 FLAT、向量与 beat 不一致、错误 SR 映射、容量越界、MAX 320 B 直接套用 32 B 接口。拒绝原因须显示字段与目标。 |

- CModel 默认 `ftlpu-rtl-lpu32.json` 每 Bank 2048 行，SOFTWARE 默认 `ftlpu-lpu32.json` 每 Bank 8192 行。各自保留 500 MHz、32 B 向量、51.2 GB/s、90% 调度效率字段、256 个请求和默认 FIFO16。不要强制两者 SRAM 相同，也不要重复折减控制器带宽。51.2 GB/s 下双通道合计平均 3.2 个 32 B beat/拍，单通道每 5 拍 8 个，空闲额度不跨拍积累。
- 源配置使用 704 GB/s、4096 项、D 接收 128、发送 64、I 接收 128。其 44 beat/拍是预算。实际 I+D 最多 20 个读口和 16 个写口，Peer 不产生 DDR 请求。这些配置只供源端对照。新端点按现有队列、FIFO 和实际接线限流，绝不靠增加存储解除停顿。新增队列深度、物理连线或变更默认硬件均需单独确认。
- MAX 保留 1 GHz、320 B 向量、每通道 600 B/拍、West 物理起点 16 和现有可编码的每侧 8 路。宽向量按 256 B 边界及剩余字节配额分段，标准 FIFO16 与独立 FIFO32 各自回归。

## 3. 本轮复测与阻塞项

本轮在 Windows x64、MSVC 19.44、CMake 3.31.6、Ninja、Release 下分别构建两棵树。以下是**迁移前**结果。LPU32 五项为程序装载、配置解析、双芯片、DMA/DDR、Bank 时序。来源的第五项换成分布式 AXI。MAX 仅跑 Bank 定向测试。Bank 测试会自行设置 `bank_timing=true`，因此 FLAT 通过该项不能证明默认路径时序。

| 版本及配置 | 实跑结果 | 关键观察 |
|---|---:|---|
| main，rtl-lpu32 / lpu32，FLAT | 各 5/5 | 两个现有默认配置均通过定向测试。 |
| main，rtl-lpu32 / lpu32，BANKED | 各 4/5 | 都在 `subsystem.c2c.dma_ddr4` 首次写数据断言失败。其余四项通过。 |
| main，max AUTO / max-fifo32 BANKED | 各 1/1 | 2 × 8 路、2,457,600 B 排空分别为 4487 / 2661 拍。独立带宽夹具均达 1200 B/拍。 |
| dma_hz，原版 rtl-lpu32，AXI v1 | 5/5 | 另跑 64 KiB 窗口 Load 和同口混用反例。源端硬件配置不同，不能把拍数当成目标 LPU32 的预算。 |

### 首先分清三类失败

1. **main 既有测试假设。** [ideal_ddr4](../tests/subsystem/c2c/dma_ddr4_test.cpp#L35) 继承构建时的 Bank 开关，却固定预期第三次 tick 写 8 B。用相同地址 `0x800`、8 B/拍总预算、读写各 2 拍、无抖动复测。FLAT 第 3–6 次 tick 每次写 8 B，第 6 次完成。BANKED 冷开行后第 5–12 次 tick 每次写 4 B，第 13 次收到写完成。两者最终 32 B 均正确。这里按调用次数从 1 开始。先将旧理想夹具显式绑定 FLAT 并保留全部原断言，再增加 BANKED 逐拍断言和默认路径测试，继续查首个失败之后尚未执行的用例。不能仅改成等待任意拍数。
2. **两边的入口不兼容。** 在 main 的 LPU32 BANKED 上实测同拍调用 `request_read(0,0)`、`request_read(32,0)`，第二次报 `DDR address port unavailable`，第一笔仍完成。源端 [read/write](https://github.com/WongWangKit/FTLPU-CMODEL/blob/79b783896c5a7281451ffaa4797c63d6736aa795/include/ftlpu/c2c/dma.hpp#L408) 每次 AR/AW 后循环创建多个 beat，照搬会留下部分事务。另测得 `ports == no_port == 16`，源端 I0 的读 lane 32 被 main 拒绝。需要区分物理端口、按方向编码的 lane 和无端口请求。
3. **源端回执与实际数据不一致。** 单窗口和故意混用两种场景都提交了 4 个 tile 段、均在第 102 拍退休。East D0 的 `0x1000` 填满 `0x11`、`0x2000` 填满 `0x22`。对 slice 20、Bank 1、行 0 仅调用 `submit_load` 读取后者，32 B 全对。先插入没有配对 RX 的普通 Load 读取前者，再发相同窗口，MEM 全为 `0x11`，正确的 `0x22` 仍在 RX 队首。源端 [grant/commit](https://github.com/WongWangKit/FTLPU-CMODEL/blob/79b783896c5a7281451ffaa4797c63d6736aa795/include/ftlpu/c2c/native_window.hpp#L59) 只检查目标和计数，无法证明数据来源。已确认的是两个公开入口混用，未推断合法配对的 ICU 程序同样出错。

### 为什么必须看最后一个 tile

源端 `distributed_axi_test` 的 16 个 D 口各读 128 个 32 B 向量。实测 2048 次 DDR 服务，以下为从 0 计的**物理拍号**。同一笔工作在四个位置分别观察，后两列来自窗口回执。

| DDR 服务区间 | RX 向片内发射区间 | 各口最后一个 MEM tile 提交 | 各口按序退休 |
|---|---|---|---|
| 39–195 | 90–217 | 228–229 | 229 |

最后一次 DDR 服务比最后一个 tile 提交早 34 拍。D4–7 在第 228 拍已提交，仍等到第 229 拍才退休。分页依赖必须观察目标 MEM 的真实提交，跨任务资源回收还要检查有序退休和排空。源端这组轨迹只验证独立窗口程序。

## 4. 分批迁移和验收

每批独立提交并可撤回，测试跟随功能进入同一批。第 1–3 批顺序实施，第 4、5 批在第 3 批后可并行，第 6 批合验。新模式未接通之前只运行单元夹具，禁止用基线执行结果标记新模式通过。

### 第 1 批　固定旧路径、配置和程序契约

- 分离第 3 节的两种测试时序。记录两目标的单口和多口 Load/Store、I 与 D0 同口争用、背压、HOLD、任务切换、默认路径字节及拍号。保留 [shared_ports](../tests/subsystem/c2c/ddr_bank_timing_test.cpp) 的地址口和 B 响应检查。
- 在 [配置生成器](../cmake/FTLPUHardwareConfig.cmake) 和 [生成头模板](../cmake/hardware_config.hpp.in) 中生成一份端口与容量表。新定义归 `c2c/`，系统层只装配。校验 4 × 8 B、beat、SR 双向映射及唯一性、可用 lane、FIFO、请求深度、iMEM 和时序选择。旧 JSON、默认构建与公开头文件路径不变。
- 新模式用显式传输版本声明拓扑、容量和指令兼容信息。目标、调度参数和重放选项另留匹配记录。保留旧模式的镜像契约，跨端点版本须重新编译和排程。检查外部包原始声明后才能重链接或构造本地镜像。不得让缺失或为零的 ABI 被本机构造默认值补齐。覆盖直装、计时装载、预取、懒加载和重放。
- **验收**　旧路径按相同配置、数据、抖动种子逐拍一致。错误 beat 16/32 组合、旧包跨版本、缺少 ABI、错误行位宽、错误 SR、编译器和运行器配置不一致均在状态变更前失败。保留各目标原有的 11/13 位 MEM 初始行地址编码和 ICU 容量限制。

### 第 2 批　只扩展现有 BANKED 控制器的事务接口

- 在 [ddr4.hpp](../include/ftlpu/c2c/ddr4.hpp) 新增整笔读写突发的原子准入。一次 AR/AW 同时预检地址范围、对齐、页界、方向、ID、整笔请求额度和端点信用。成功后一次登记全部 beat，失败时不消耗 ID、地址口或 TX 数据。旧单向量接口继续按原规则执行。
- 详细模式下 D 口 0–15，I 口 16–19 只读，I0/1 在东、I2/3 在西。把未绑定请求与全部物理口分离。同步修改 `ready_`、`accepted_`、候选数组、方向校验、距离、轮转和日志。物理口数、每拍服务上限 `transfer_channels`、字节预算分别校验，不能由其中之一推导另两项。
- 连续 INCR 不超过 32 beat，按 4 KiB 截断，再受目标 FIFO 和队列上限约束。32 B 对齐的非连续步长按单 beat。条带内共享一次命令，逐 beat 扣带宽。跨 256 B 等前段数据传完再竞争下一条命令，只收一次首段基础读延迟。复用现有开行、刷新、换向和宽向量逻辑。
- 保持同一 ID 内顺序。源端多拍读在可服务项中优先最早请求，纯单拍使用 RID 轮转。分清命令仲裁与返回仲裁，不能让一个阻塞的 RID 独占 Bank。源端抖动由地址、ID 和端口等决定，没有使用打印出的随机种子。保留 main 的种子语义，用零抖动比较确定性轨迹，再测同种子复现和换种子扰动。
- 保留 `Grant` 的 request、issue、command、ready、service、bytes 和向量尾标志，另记端点类型、事务 ID、beat 序号和突发尾标志。记录地址等待、ID 耗尽、队首阻塞、FIFO 满、B 等待、SR 占用及 MEM 提交。按同一条请求轨迹核对每口字节与时刻，避免把同一突发的每个 beat 都算成开行。
- **验收**　从 224 B 连读两个向量产生 1 次 AR、2 条通道命令，从 4064 B 读两个产生 2 次 AR。覆盖 1/16/17/32/33 beat、ID 复用、队列差一项、持续竞争、刷新边界、AR/R/AW/W/B 独立停顿。FIFO16 下长突发必须拆开并能排空。保留 MAX 的字节、通道上限和两档基线拍数。

### 第 3 批　接入 D 口、ICU、窗口和 MEM

- 沿用 `C2cDmaEngine` 公共入口。详细实现放在 `c2c/`，共享描述符类型、DDR、ICU 和 SRAM。迁入每侧描述符发布、每口 2 读 1 写上下文、ID、接收重排及同口地址冲突检查。源端每侧 256 bit/拍，512 bit 描述符每 2 拍发布一个，空闲不累积整条额度。源端 24/16 读写 ID 是上限，不能绕开 FIFO16。描述符仅计费，未模拟环形表访存。
- Load 经 R、重排、RX、W 向 SR、同步 MEM 写和最后一个 tile 提交。Store 先预留 TX 信用，再从 MEM 经 E 向 SR 采样，按口有序发送 W，允许独立地址和数据背压。按具体待写请求回收 W 信用，拒绝无关写释放本口信用。每个突发仅以尾拍对应的 B 确认成功，未返回的 B 仍占额度。跨口同址依赖交给排程或显式屏障。
- 在 `system/c2c_dma_system.hpp`、`system/icu.hpp`、`c2c/slice.hpp` 和 `system/tsp_slice_system.hpp` 统一归属。优先采用同口普通 Load/RX 与窗口互斥，允许同类合法双窗口和跨口并行。准入前检查待发队列、在途上下文、残余 RX 和 MEM 归属。消费前核对代际、序号、端口及向量次序。非法请求在写 iMEM、登记 owner、修改 FIFO 之前拒绝。
- 显式窗口按 phase、半开时间区间、配额、目标与在途波数限制发射。到期无数据也必须报告错误。按 `generation + sequence + slice + bank` 验证最后一个 tile，按序退休。HOLD 只冻结计算，装页走独立拥有的 transport 队列。保留普通分页的同步标签、BARR/QCTL 和真实 MEM 提交。窗口 Load 的回执不覆盖普通 Store 或任意 raw 程序。
- **验收**　将第 3 节的错页反例改成自动断言，另测反向混用、残留队首、直接取走受保护 RX、raw RX 插队、超时、跨代、同口双窗口和末 tile 乱序。拒绝后比较队列、信用、目标字节及回执。Store 还需测 W 先到、B 延迟、末向量越界和未排空切换。

### 第 4 批　四链指令 DMA 和程序生命周期

- 从 [ProgramLoader](../include/ftlpu/system/program_loader.hpp) 接入四个独立的只读端口，共享第 2 批的 DDR 预算。源端 `owner` 将 MEM/MXM 按半球及本地队列奇偶分链，SXM 按转置和置换分链，VXM 按逻辑队列奇偶分链。每链两个镜像上下文、64 B 重组缓冲，源端每拍全局最多准入一个镜像。每链并发度、重组、写入口和驻留深度均受目标约束。
- 非对齐源按覆盖范围取整拍，在重组时剔除前缀和尾部多读，分别记录有效字节和物理 DMA 字节。控制目录及 `wait_for_previous` 须等早先镜像实际提交后下一拍才准入。运行 A 时只允许将独立 B 预取到有界 RX，不能改写活动 iMEM，A 排空后才激活。
- 跟踪 `source_done → image_committed → frontend_ready → program_start → kernel_done`。由 ICU 从已提交的物理队列取指、译码、发令，不能交错执行同一队列的不同指令。源端 `ProgramImage::transport_abi` 允许零值，迁移时按第 1 批收紧新模式外部边界。
- **验收**　以同一最终程序逐字节比较直接与计时装载的 iMEM、真实发令及执行输出。测 4093 起始的 1920 B 镜像只提交 1920 B、实际传输 1952 B，另测四链争用、混合代际、超容量、首拍依赖和活动镜像保护。I+D 同时工作时总授予不超过唯一 DDR 的预算。

### 第 5 批　Peer、专家权重和可选索引

| 每侧端点 | 接线和实际路径 | 必测条件 |
|---|---|---|
| D0–D5、D6、D7 | 依次使用 SR24–29、18、19。Load 向 W，Store 向 E。 | 在 ICU 分发前拒绝 D6/SR30、D7/SR31。检查计算对无冲突 SR 的复用，不永久占用这些 SR。 |
| P0、P1 | 使用 SR30、31，经 `C2cLink` 到对端反侧。源端飞行 2 拍、RX4、信用回程 1 拍。 | 双向并行、信用耗尽、对端停顿、链路飞行中切换任务。Peer 流量不能计入任一芯片 DDR。 |

- 双芯片按 [DualChipC2cSystem](../include/ftlpu/system/dual_chip_c2c_system.hpp) 分别驱动两个单芯片系统，再推进链路。接收方需换 SR 时显式预留暂存行，经过真实 MEM 写回和再读取。检查同步 Peer TX 是否有处理 `take_mem_read_request` 的消费者。若无，提前拒绝该组合。排空还须覆盖链路中数据、未读 RX 和未回信用。
- 在 `routing/expert_weight_{descriptor,loader}.hpp`、`expert_macro_executor.hpp` 验证显式端口绑定、两个 Bank 的读者释放、任务与代次匹配、末 tile 和复用。不引入模型级计算。
- 将索引寻址作为独立子项。源端的 `INDEXED_LOAD` 经 DDR 读取小端 u32、校验索引与溢出后按 512 B 步进。先确认调用方和可表达的接口，再单测元数据计费。旧 raw 包不能表达 indexed 或非零 station，必须明确拒绝。禁止占用保留位或悄悄改成普通 Load。
- **验收**　D、I 和 P 并发时核对每口数据、SR 占用、DDR 字节和回程信用。专家切页测旧读者未释放、同步标签错误、跨代提交，索引测越界、非对齐和元数据背压。

### 第 6 批　SOFTWARE 联调与发布条件

1. **从最新软件接口接入。** 用 `FTLPU_CMODEL_DIR` 显式指向新工作树，两个项目使用相同 JSON、生成头和模式。统一 `target_abi.hpp`、目标描述、`projection_transfer.hpp` 采样和实际运行设置。检查 `model_session.cpp::configure_external_transport` 对 `transfer_channels` 的覆盖，避免端口数被当成吞吐预算。
2. **分页和回读共用映射。** `dd48a4f` 已有 `weight_ddr_layout.hpp`、`C2cWeightPageFence::rx_streams` 和 `common_stop_cycle`。保留这部分及 MAX 的 AUTO/LINEAR 布局差异。其 `c2c_weight_pager.cpp` 仍有 `base + lane`，`model_session.cpp` 仍按连续 SR 查释放时间。分页、输入、回写、冲突检查和物理日历都要按实际 lane ↔ SR 表分配与反查。保护跨段 DDR 快照、局部权重、MoE 暂存和镜像的地址范围。
3. **真实计时。** 当前 `ModelSession` 执行入口仍调用 `runtime_.load`。完成输入和常量准备、分页链接及最终镜像校验后，详细模式使用 `CModelRuntime::load_timed` 或复用其实现的已驻留输入入口，避免覆盖 SRAM。外部输入就绪与程序启动依赖保留。由本程序搬入的逻辑第零拍页面交给 BARR/QCTL 等待，避免程序未启动就等自己发起 DMA。请求至全部镜像提交的拍数包含在请求至启动的拍数内，二者不能相加。
4. **真实编译链。** 保留 Kernel → Plan → Tensor → Stream → Schedule → 校验 → Command → 设备镜像。旧版本保存的计划、绑定和排程不可跨契约误用。重跑 `weight_ddr_layout_test`、`program_load_runtime_test`、`native_compute_image_test`、`c2c_weight_ping_pong_test`、`runtime_common_barrier_test`、`model_session_c2c_io_test`、`device_schedule_replay_test`、`triton_native_device_test`、`macro_domain_lowering_test` 和 `ftlpu_physical_resource_calendar_test`。连接图用 `connected_tensor_handoff_test.py` 覆盖保存计划与 `--fresh-plan`，传入 `--opt` 做独立 Stream 重放。
5. **区分验收层级。** 新模式通过定向、整机、编译器和运行时联调后才可作为显式选项交付。所有旧模式测试保留，失败或跳过逐项解释。模型验收另按已登记的 LPU32/MAX、Prefill/Decode、分页与 MoE 用例协调负责人，固定模型、形状、精度和状态。核对局部输出、最终输出和持久状态，保存实际 ICU 程序与 runtime pipeline。记录总窗口、净窗口、两种分母下 MXM/VXM 利用率、有效 MAC、外存等待及诊断回读。未取得证据的用例不得登记通过。
6. **默认启用另行决策。** 先在相同请求、种子和背压下与 RTL 对拍，覆盖地址握手、R/W/B、刷新、同 Bank 争用、SR 和最后一个 tile。源端仍缺完整 AXI 引脚锁存、窄写掩码、错误隔离和同程序 RTL 证据。若新路径失败，停止该次运行并报告具体端口、代际和请求。需要回退时显式关闭选项、重新构建并使用匹配的旧程序，不自动切换时序或复用不匹配产物。

## 5. 复现本轮证据

在新工作树根目录、已配置 MSVC x64 的 PowerShell 中按顺序运行。不同目标分别使用独立构建目录。下列命令不需要新端点选项。现有日志位于本机各构建目录的 `ctest.log`，构建缓存和轨迹不纳入版本控制。

| 本机工作树相对路径 | 可核对的证据 |
|---|---|
| `out/plan-<profile>-<mode>/ctest.log` | 目标配置、测试名、原始失败消息和 MAX 排空拍数 |
| `out/plan-lpu32-BANKED/contract.cpp`、`contract.log` | 两次同口地址请求、I0、单次写入在 FLAT/BANKED 下的逐拍差异 |
| `out/build-79b7838/probe.cpp`、`probe.log` | 窗口回执、错误字节数及残留队首 |
| `out/build-79b7838/trace.log`、`trace.csv`、`trace.csv.ddr.csv`、`trace.csv.sr.csv` | 双侧 16 口的窗口、逐拍提交、DDR 和 SR 轨迹 |

```powershell
git merge-base e0a63a7 79b7838
git rev-list --left-right --count e0a63a7...79b7838
git diff --find-renames --name-status c49f6ac 79b7838
git diff --find-renames --name-status d188800 79b7838
git diff --stat e0a63a7 79b7838

$flags = @('-G','Ninja','-DCMAKE_BUILD_TYPE=Release','-DCMAKE_TRY_COMPILE_CONFIGURATION=Release',
           '-DCMAKE_CXX_FLAGS_RELEASE=/O1 /DNDEBUG /bigobj /utf-8','-DFTLPU_BUILD_EXTENDED_TESTS=ON')
$targets = @('c2c_dma_ddr4_test','c2c_test','program_loader_test')
$filter = '^subsystem[.](c2c[.](dma_ddr4|dual_chip|ddr_bank_timing)|program[.](loader|configuration))$'
foreach ($profile in 'rtl-lpu32','lpu32','max','max-fifo32') {
    $modes = switch ($profile) { 'max' {'AUTO'} 'max-fifo32' {'BANKED'} default {'FLAT','BANKED'} }
    foreach ($mode in $modes) {
        $b = "out/plan-$profile-$mode"
        cmake -S . -B $b @flags "-DFTLPU_HARDWARE_CONFIG=$PWD/config/ftlpu-$profile.json" "-DFTLPU_DDR_TIMING=$mode"
        if ($LASTEXITCODE) { throw "configure $b" }
        $jobs = @('ddr_bank_timing_test')
        $rx = '^subsystem[.]c2c[.]ddr_bank_timing$'
        if ($profile -notlike 'max*') { $jobs += $targets; $rx = $filter }
        cmake --build $b --parallel 3 --target @jobs
        if ($LASTEXITCODE) { throw "build $b" }
        ctest --test-dir $b -C Release -V --no-tests=error --timeout 180 -R $rx
        if ($LASTEXITCODE) { Write-Warning "检查 $b 的失败项目" }
    }
}
```

来源可在独立空目录导出，始终保留其原版配置。对照时不要将源文件覆盖到当前工作树。

```powershell
$s = 'out/source-79b7838'
$b = 'out/build-79b7838'
if (!(Test-Path -LiteralPath $s)) {
    New-Item -ItemType Directory -Path $s | Out-Null
    git archive --format=tar --output=out/source-79b7838.tar 79b7838 CMakeLists.txt cmake config include src tests examples scripts tools
    tar -xf out/source-79b7838.tar -C $s
}
cmake -S $s -B $b @flags
cmake --build $b --parallel 2 --target distributed_axi_test @targets
ctest --test-dir $b -C Release -V --no-tests=error --timeout 180 -R '^subsystem[.](axi[.]distributed|c2c[.](dma_ddr4|dual_chip)|program[.](loader|configuration))$'
& "$b/distributed_axi_test.exe" "$b/trace.csv"
Import-Csv "$b/trace.csv.ddr.csv" | Measure-Object -Property service -Minimum -Maximum
```

本机额外小测保留了源码和日志，可直接重跑。第一个程序检查同拍地址、I0 和两种首次写入时序。第二个程序复用原审查中的 `probe.cpp`，本轮重新链接到纯 `79b7838`。检查打印的 `wrong_bytes`、`residual_rx` 和回执字段，进程退出码本身不能说明数据正确。

```powershell
& ./out/plan-lpu32-BANKED/contract.exe
& ./out/build-79b7838/probe.exe
```

在其他机器复建第二个反例时，创建两个全新 `C2cDmaSystem`，按第 3 节初始化两个向量。仅在第二个系统先调用 `dma(East).issue(C2cDmaInstruction::Load(0x1000))`。两者均调用 `submit_load(East, NativeWindow{1,0,1,0,20,1,90,2000,1}, 0x2000, 0)`，每拍只调用一次系统 tick，直至出现回执或第 2000 拍超时。逐 tile、逐 lane 读回全部 32 B，并检查 D0 剩余 RX。迁移后应将此步骤编入正式测试。

**本轮没有构建功能合成版本、运行 SOFTWARE 联调、模型数值或 RTL 对拍。** 最终评审时按 [merge.md](../merge.md) 对实际候选提交重新与目标比较，核对默认入口、装载拒绝、配置、测试注册及覆盖变化，附上新一轮的实测证据。
