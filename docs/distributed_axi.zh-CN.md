# LPU32 分布式 AXI：执行契约、排程与合并核查

2026-12-24，main `d188800` 集成 `c9847a4` 的分布式搬运，并对照 VMODEL 本地 `sim/miu/ddr4_dual_channel.sv`（SHA-256 前缀 `fc30530b9f5d`）补充 DDR 调度。目标是按实际事务、SR 传播和 MEM 提交估算排程，**不是板卡带宽报告，也不是 RTL 逐拍等价证明**。物理时钟统一为 500 MHz；下文 1 拍为 2 ns，周期从 0 起计。事件区间为左闭右开。

## 1. 入口和单一配置源

- 片外数据与程序从 [C2cDmaSystem](../include/ftlpu/system/c2c_dma_system.hpp) 进入。每拍依次推进 I 前端、片内系统（含 D/P）、共享 DDR，最后观察程序退出。两芯片用 [DualChipC2cSystem](../include/ftlpu/system/dual_chip_c2c_system.hpp)，各有自己的 DDR；双向链路独立。不要再额外 tick 同一 DDR。
- `ftlpu::CModel` 仍是端口模型 `rtl::Model`；`kernels::Native(TspSliceSystem&)` 保持原算术入口。`Native(C2cDmaSystem&)` 在执行算子时同步推进外存和装载器；`projection_resident` 直接读取 D 已写入的东侧 bank 0 权重页与 9/10 号 slice 的 BF16 逐 K 缩放，按 N 块、K 块排列，块内输出列反排。它不自动生成搬运，调用者须先检查目标提交与排空。
- [默认 JSON](../config/ftlpu-rtl-lpu32.json) → [解析与拒绝条件](../cmake/FTLPUHardwareConfig.cmake) → [生成头模板](../cmake/hardware_config.hpp.in) → [AxiProfile、AxiLimits](../include/ftlpu/c2c/axi_profile.hpp)。不传 `FTLPU_HARDWARE_CONFIG` 就选这个文件。不要手改生成头。改配置必须重新配置、构建。
- `AxiProfile::abi()` 区分接线、几何和 ISA 等约束；`ProgramImage::transport_abi` 非零时不一致拒绝，零仅表示旧调用者未声明能力，不能据此证明旧镜像兼容。未向 96/192 位指令保留位写新字段。生成头规范化后取 SHA-256；相同字段省略默认值或显式填写得到同一摘要。它描述构建配置，不是所有运行期覆盖的哈希。用 `ddr4().dump(out)` 并同时记录覆盖项和测试输入。未带 distributed_axi 的旧 JSON 标记 v0；本次 mixed16 只复核原有几何和 codec，没有开 16 B→32 B AXI 打包。

|约束 / 任务项|默认生效值与边界|实现 → 证据|
|---|---|---|
|AX-01 / §1.1|T4 × 8 B，32 B/向量；每侧 52 slice × 2 Bank，8192 行/Bank，全片 52 MiB；旧默认 13 MiB。8192 是深度，不是行号。|Config::profile、SystemHardwareConfiguration → V01 最高行 8191，行 8192 被拒绝|
|AX-02 / §1.2、2.1|时钟 500 MHz；704000 MB/s；效率字段 100%，不再打折；4096 项外部请求；双逻辑通道共享读写预算。|[Ddr4Model](../include/ftlpu/c2c/ddr4.hpp) → V02/03 service、nominal_timing|
|AX-03 / §2.2|每侧 8 个 D：0…7 依次绑定 24、25、26、27、28、29、18、19。Load 使用 W，Store 使用 E。每口 2 读 + 1 写上下文；O24/16 个事务，RX128/TX64 个向量，Load S21 条在途波。|[C2cDmaEngine](../include/ftlpu/c2c/dma.hpp)、[TX/RX](../include/ftlpu/c2c/slice.hpp) → V04/05 data、stalls、store|
|AX-04 / §2.3|每侧 256 bit/拍，512 bit/D 条，1/2 条每拍，desc_fifo 每口 8；入口按整数分子/分母推进，空闲不能积累整条额度。|AxiLimits::validate、tick → V10 rates。1/1 要求显式 512 bit，属反事实，不是默认硬件|
|AX-05 / §2.3|I 四只读链，每链 2 上下文，O8、RX128、重组 64 B，单写口。记录约束 MEM/MXM/SXM/VXM 为 3136/8192/1024/1536，逻辑 QCTL 目标数 228。|[ProgramLoader](../include/ftlpu/system/program_loader.hpp) → V07 images、subsystem.program.loader；MEM/SXM 有物理上限检查，NMX2/NVX1 仍按原生目录和存储格式校验，不能把 32-bit 目录字数直接当记录数|
|AX-06 / §2.4|每侧 P0/P1 固定 30/31，飞行 2 拍、RX4、信用回程 1 拍，支持显式 0 拍回程对照。|[Link](../include/ftlpu/c2c/link.hpp)、InstructionControlUnit::dispatch、enqueue_relay → V08 peer、images、subsystem.c2c.dual_chip|
|AX-07 / §2.4、2.5|按 generation、phase、sequence、slice/Bank 区分装载；通知、末次发射、末 tile 提交、顺序退休分开。|[NativeLoads](../include/ftlpu/c2c/native_window.hpp)、[ExpertWeightBufferLoader](../include/ftlpu/routing/expert_weight_loader.hpp) → V06 native、V09 kernel.prefill_weight_streams|

## 2. 预期布局与计时

~~~mermaid
flowchart LR
  C0[逻辑通道 0] --- DDR[逐 beat 解码 bit 8 / 共享服务]
  C1[逻辑通道 1] --- DDR
  DDR --> I[16..19 四条 I 链] --> IQ[目标 iMEM / 分区控制]
  DDR <--> DE[0..7 东 D] <--> SE[东 W/E 固定接点] <--> ME[东 13 组 MEM]
  DDR <--> DW[8..15 西 D] <--> SW[西 W/E 固定接点] <--> MW[西 13 组 MEM]
  ME <--> PE[东 SR30/31] <--> R[对端反侧]
  MW <--> PW[西 SR30/31] <--> R
~~~

图示接点与流向，不是综合后布局。两侧均按本地 E/W 记方向，普通指令仍可在非冲突时使用全部 SR。D/P 无全片互斥。物理接入固定与编译器选择性留空是两件事，不能根据纯装载热图声称某条 SR 天然冷。

**DDR。** 32 B × 500 MHz = 16 GB/s。4I + 16D 读写 + 4P 收发合计 44 beat/拍；Peer 只贡献选型余量，不产生请求。独立服务层测 2 × 22 beat/拍，即 1408 B/拍。产品实际只有 20 个 I+D 读口、16 个写口；全读最多 320 GB/s，读写合计最多 576 GB/s，取决于供给、地址与信用。每通道用整数余数日历（第二通道相移两拍），空闲不结转。改回 51200 MB/s 仅供独立夹具回放，每通道 8 beat/5 拍。

|字段|取值方式|
|---|---|
|通道、Bank、行|通道取地址 bit 8。去掉该位的字节地址除以 row_bytes=8192，商 mod 16 选 Bank，再除以 16 选行。每 (通道,Bank) 维护开行与方向；复位或重配置关闭。|
|端口与位置|物理端口 0…15 为两侧 D，16…19 为 I。每侧 D0…3 近、D4…7 远；I 按每侧两口计，同侧近。不同侧统一跨侧。兼容机型的 I 基址按两侧实际 D 流数顺延。|
|条件时延|以连续同通道片段（不跨 256 B 边界）为命令，命中/首次/换行额外 0/4/10 拍，近/远/跨侧 0/1/3 拍；同 Bank 命令换方向间距至少 2 拍。首段读付基准延迟，后续段等前段传完再竞争，不重复收取首段延迟。|
|命令和刷新|每 Bank 每拍最多一条命令，同年龄命中优先；未满 64 拍先开行命中，满 64 拍后优先处理最老请求。通道 0/1 在寄存响应边沿 3900/1950 首次刷新，此后每 3900 拍关行并停止服务 175 拍。不能跨刷新开新行；已调度段可在刷新后继续。查看 `refresh_counts()`。|
|夹具项|读名义 35 + ((addr[12:5]+RID+port) mod 16)，B 名义 25 + ((BID+port) mod 11)。服务日历减一，下一 DMA tick 可见寄存响应。端口起点轮转、读写优先级交替、旧夹具按可服务 ID 轮转。新策略见下文；每物理口每方向每拍最多一次。|
|统计口径|histogram() 的键为写标记、连续/跨步/元数据、行类型、距离、名义段延迟；按同类段计数归一化，实际等待另看 grants 的 issue/due/service。固定 trace 决定分布，seed 为兼容字段，不重新随机抽样。V03 的 0/32/256/262144 B 四次独立访问产生首次近、命中近、首次跨侧、冲突近各 1 次，条件频率各 1/4，不外推到 FFN。|

**接线与排程规则**

1. D 选口后由表反查 SR，不能按 `24+lane` 覆盖 P。连续 INCR 最多 32 beat，4 KiB 处分段；地址非整拍、步长非 32 B 整数倍由 v1 引擎拒绝。Down 的跨步读按单 beat，多 ID 吸收延迟。就绪数据可乱序到达，但按序交付；RX 满、队首空洞、ID 用尽、地址握手阻塞分别看 counters。不要把节省一个描述符等同于更短的关键路径。
2. 256 B 对齐交替通道；相同 bit 8 的 512 B 步长会制造热点。长段和短段尽可能分口，分批启动前检查页边界、旧读者、同口别名与跨口写依赖。跨口同址依赖由排程保证。写入同一口可用下一个 AW 而不等上一个 B；同一口不并发多条 W 数据流。同步读先保留 TX 空间，切 Bank 先等旧采样收齐。
3. 例：`NativeWindow{1,0,1,6,18,1,90,2000,128}` 对应 D6→W18、slice 18 Bank 1，phase 0，第 90 拍以前不发射。Load 在末次发射后还要 d+T+1 拍；Store 下界 2d+1+T−1，T=4、d=7 时 [100,132) 只有 100…113 合法。现有窗口 API 负责 Load；Store 下界是容量检查，不等于已实现双向窗口仲裁。按实际最后 tile 标记可用，不能用 DDR 最后一次 R、W 或 TX 退休发布。
4. I 链按半球和本地目标奇偶，SXM T/P 各一条；VXM 按当前逻辑队列奇偶。将等价目标打散，不把所有指令放在一条链。显式 `wait_for_previous` 等较早镜像全部 ACK 后下一拍。旧 I 镜像可从非对齐字节开始；用覆盖首尾的对齐请求读取，重组器丢弃前缀。1920 B 从地址 3 或 4093 读取需要 1952 B，整拍起点仍为 1920 B。A 运行期仅允许独立 B 在有界 RX 预取，等 A 退出才 `activate_prefetched`；不能向活动 iMEM 追加指令。
5. `lane=5,E31→W19` 兼容路径须提供 P1 和空闲暂存位置，经 W31、MEM 写、读 W19。逻辑 lane 仅作显式计划标识，不取模、不直接驱动 SR，也没有在线重映射。预约的行必须受排程保护；跨芯片接收完成不能从发送端退休推断。
6. 专家预取要求显式启用 Routing 和双缓冲。权重表指定 D 绑定，另一页 Bank 取反，末 tile 完成后核对代次、任务与读者；同一专家下一块可复用。INDEXED_LOAD 的 u32 索引读也花 DDR 带宽，地址按 512 B 步进；这是宿主 API，旧 ICU 包不提供该编码。

## 3. 软件栈交接（只读核查）

SOFTWARE `05ff535a528d020979907e6a05d8971596dde61d` 本地树；未改其源码，也没有编译联测。

|文件和函数|需同步的行为|
|---|---|
|compiler/src/Target/LPUTargetModel.cpp：from_json、transport_latency|解析版本、接线、8192 行、物理和启用 MXM 数，校验 ABI 与实际时钟，分开原生时延和外存统计。|
|compiler/src/Dialect/Kernel/Transforms/LogicalKernelGraphToSchedule.cpp：lowerConnectedDecoderGraph、compile_logical_kernel_graph|发射前检查固定接点、Bank/有效期、最后读者、显式转送，按 I 链和依赖打包。|
|runtime/src/runtime/model_session.cpp：ModelSession::configure_external_transport|当前按 hemispheres × c2c_streams 写回 transfer_channels 会降成 16。避免覆盖 44 拍额度及重复乘 90%。1129/1141 附近引用的 ddr4().axi().counters()、program_loader().failed()、data_error() 与本基线接口不一致，需要对接错误状态，不可用空成功占位。|
|同目录 weight_prefetch_plan.cpp：assign_disjoint_residency_pages、plan_weight_prefetches、schedule_weight_prefetches|依据页租期、分批、通道着色、消费口距离和截止拍选口；不要重写在用页。|
|同目录 c2c_weight_pager.cpp：allocate_c2c_lanes、resolve_fabric_streams、lower_c2c_weight_page_to_icu|共享 AX-03 的绑定清单，区分同步写通知和真实末 tile。显式生成兼容中转所需的 MEM 资源。|

## 4. 历史实测与限制（2026-12-16，无刷新）

以下 §4 数字保留用于历史比较，不作为新控制器的验收值。当前设置请看 §2、§5。

主测试 [distributed_axi_test.cpp](../tests/subsystem/c2c/distributed_axi_test.cpp)；分批读写另见 [DMA 整机测试](../tests/subsystem/c2c/dma_ddr4_test.cpp)，镜像见 [程序装载测试](../tests/subsystem/system/program_loader_test.cpp)，驻留见 [预取测试](../tests/kernel/prefill_weight_streams_test.cpp)。以下用例独立计时，不能相加。

- V01–03：默认生成头摘要 `c83c760780e906bb4fcae44c0f860870542f25fa4fa28e9824852984cdcba529`，ABI 13313992850388564931，seed 1179929680。独立已就绪全读和混合均 1408 B/拍，单通道 704 B/拍。关闭额外位置开销时端口 0、ID 0、地址 0 的 AR→R 35 拍、WLAST→B 25 拍。校验旧夹具 5 拍服务相位；没有用同一随机向量对 RTL 全接口逐拍对拍。
- V04/05：跨步连续 24 个 AR；阻塞消费将 RX 推到 128，队首未到但后方已返回累计 275 个端口拍。1/31/32/33/128 向量跨 4 KiB 读写及两边保护向量通过。D7/E19 同步读 128 向量、AW 关闭到第 150 拍；等待阶段恰好 64 条 MEM 读，解除后隔离局部性时 W 连续 128 拍，总长 309 拍；默认局部性最长 32 拍、325 拍。两者均写回 4096 B、4 个 B。说明完整路径的空泡还取决于服务时序，不是统一 T−1 间隔。
- V06：两侧 16 个口各装 128 个向量，逐字节核对 65536 B，观察 0…229 拍。DDR 在 37…187 拍服务，两通道各 1024 beat；MEM 在 98…229 拍提交 8192 个 tile。两段重叠 90 拍，**不是计算覆盖率**。首波第 90 拍；最迟末 tile 在 229。按 2048 个 beat 统计从所属 AR 发出到本 beat 服务，平均 103.625 拍，P95/P99/最大 160/169/175 拍，含同 burst 前序拍和外存仲裁。SR 按每拍任意列、tile、lane 有效求并集，原生与 transport 分开，±floor(0.005N) 平滑。结果只代表这一装载。
- V07/08：4 链装 5 份 96 bit MEM 程序，活动 A 的控制队列执行期间 B 在 192 拍发 AR，A 结束边界 447，B 在 513 拍提交完。接收端预装 D、Peer 和 MEM 指令的联合例中 I+D 同拍获服务 5 次，W19 首个 tile 在 263，D 的最后一字节在 325 可见。发送端在接收端启动后加入，独立相位；不是两颗芯片都跑完整应用。另一个显式转送例按独立时基测得暂存末 tile 19、W19 首 tile 21，观察列 4 未出现 W5 有效数据。
- V09：启用 Routing 后以两个 65 向量的专家页检查 A 的下一块驻留命中及 B 的预取命中，新策略 A 可用边界 157，释放至空闲边界 311（原 ID 轮转为 188、373）；130 个向量仅实际读取 4160 B。未声称做了完整专家计算。
- V10：单侧 8 口，固定有效数据 32768 B，按块轮转端口，计至全部 RX 消费。数值为总拍数，括号是入口等待拍，**不是**所有请求排队延时之和。

|描述符率|256 B/条|512 B/条|1024 B/条|
|---|---:|---:|---:|
|1/4|563 (384)|314 (192)|213 (96)|
|1/2 默认|511 (128)|267 (64)|196 (32)|
|1/1 假设加宽|503 (0)|258 (0)|188 (0)|

单侧 8 口目标 256 B/拍，1/2 条每拍至少要 512 B/条，若同时满读满写则需 1024 B/条。短块受描述符率限制；1024 B 从 1/2 提至 1/1 仅省 8 拍，不能把入口等待减少的 32 拍全部计入端到端收益。当前测试改变分块也改变了端口和地址相位，不能把差值单独归因到 DRAM。

### 4.1 多 burst 返回策略与整层实测（2026-12-16 续测）

此前的 ID 轮转会把多个长包的返回打散。Native 必须按原地址序消费，后包先到会占用 RX 而无法向 MEM 发射。禁止把“DDR 已服务”直接视作“SR 可消费”。

- LPU32 工作区 JSON 的 `distributed_axi.read_order=oldest-ready` 是**待硬件确认的控制器策略**，相对于原任务的 ID 轮转是一项实验性变更。缺字段或指定 `id-rr` 使用原行为；运行期可通过 `Ddr4Config::oldest_ready` 做同二进制对照。只在当前口有可服务的多拍读时优先最早被接纳的可服务 beat，按单调请求序号而非循环 RID 判断年龄。老请求未到期、受前拍或通道预算限制时，允许其他事务填空；纯单拍、写、端口轮转、同包顺序及到期算法不变。不得把此收益计入不控制响应顺序的外部 DDR。
- 旧端点验证用 `AxiLimits::rid_base`、`registered_credit` 表示物理 RID 空间和延后一拍可见的 RLAST/原生出队信用。默认基址 0，不延后。AR 被阻塞时保持 ID；未获得空间不锁 ID。Grant 的 tail 是向量最后一个传输片段，burst_last 是所在向量为包尾。计数器 hol_wait 累加各口重排队首缺数且后面有已返回数据的拍，可能被下游已有 FIFO 内容隐藏，不能直接折算总耗时。
- 旧定时端点实测 12 对同构测试，分别核对 AR、R、Native、ret、在途 ID、预留量与暂存量，旧策略差 0 拍；新策略连续 32 beat 从 1793 降为 1690 拍，受压 3344→3298。纯跨步的 O24/32/48 时间和事件未变。64 KiB 双侧装载在上一版为 296 拍，当前为 230 拍，DDR 最后服务拍均为 187。
- SmolLM2-135M L0，32×576→1536→576。三组 Q8 与缩放经 D 共 2,820,096 B，结果逐阶段对旧策略逐位相等；旧策略 553,863 拍，新策略 553,617 拍。单算子逐 tile 启动，非原 RTL 的 67 段双缓冲排程。Attention 9Q/3KV×64，32 token 为 251,927 拍，128+1 为 579,049 拍。RoPE 与布局转换在主机，不计硬件拍；KV 经 D 写入、由 MEM 实读后打包，验证前缀和追加内容。
- 旧速率 R04 预填，用历史循环 ID 和定时波道适配器驱动产品 DDR，335,558 对 335,682 拍（−0.037%），不是完整顶层等价。LPU32 新配置整机 168 页预填 87,181 拍；并发段 1,102 拍，4I、12D、4P 的实际服务/首 tile 三者同拍 81 次；B 写入并执行另 666 拍。旧 RTL 与该段程序不同，不能以两者差值作建模误差。

## 5. 去重与防回退

本次的共同基点为 `c5ba286`。在 `d188800` 上按职责选取 AXI 增量，不以旧分支整文件替换新版执行器。按 [merge.md](../merge.md) 检查。

|时间线|可核查的行为|
|---|---|
|93feea4 → 4c5fd40|原生集成后加入团队审查工具。使用本地 Git 作者标识 fzd；没有根据昵称断定账户关系。|
|7145bad → 42fac5e（另一父 274d4c4）→ e262278|前一父引入宽几何、output_each 等，合并另一父的 ICU/直装能力。e262278 保留渐进下溢、公开 BF16 直装时序。|
|c5ba286 → d188800|保留 NVX2 列程序、FP32 成对 SR、末行反馈、双 MXM 返回、原生发射统计和可选计算 HOLD。FFN 的沿前采样只用于显式开启的 NVX1，不改变 NVX2 发布时序。|
|整程序切换|沿用 main 的 MEM 提交表回收点。整程序排空后重置两侧窗口的代号、相位与序号，保留未读回执、SRAM、DDR 和系统时钟。只重载计算 iMEM 不能抢占旧 owner。|
|独立搬运|先启用 transport overlap 再提交的 D Load 使用独立 MEM 队列。支持公共屏障的配置可在计算停拍时装页；软件在验证末 tile 后通知屏障。默认 RTL-LPU32 没有声明公共屏障，不能仅凭打开 NVX2 便假定 HOLD 可用。|

Bank 命令调度和数据返回顺序独立。默认保留多 beat 的 oldest-ready；设置 `oldest_ready=false` 才选 ID 轮转（不等同于 SV 物理槽号轮转）。`ideal=true` 去掉控制器等待和共享预算，但保留端口、反压、前后依赖与响应边沿，不自动把工作负载变为驻留。未附 burst 的主机向量请求不经过物理命令选择器；验证硬件时序应使用 I/D 入口。兼容 profile 保留共享字节预算，允许宽向量跨拍传输。没有把新的 LPU32 接线强加给 MAX。

- Ddr4Model、C2cDmaEngine、ProgramLoader 各只有一个定义。两个芯片持有两个系统是实例数，不是两份实现。D/I 使用相同事务引擎，P 只过链路。
- 933a6a1 保留两个测试名却共用 projection 源码。现在 kernel.w8a16_projection 保留原校验；kernel.prefill_weight_streams 使用独立的实际权重测试。保留旧同步协议、两种 SXM 和 ISA 兼容路径。未因文件同名删除模块。
- [架构](architecture.zh-CN.md)、[硬件配置](hardware_configuration.zh-CN.md) 引用本表；[三档表格](hardware_profiles.zh-CN.md) 仅留历史值。中英文 C2C 页保留通知年龄和同步写细节，接线/带宽/发布语义收敛至本页。保留[同步](common_barrier_protocol.zh-CN.md)及[测试入口](testing.zh-CN.md)，旧 prefill_weight_streams.zh-CN.md 在基线已不存在。
- **边界**：写数据为整向量、AW 之前仅一拍缓冲，无完整 AXI pin 级锁存、窄 WSTRB、错误注入和事务隔离协议。D 描述符按带宽计费，不模拟真实描述符环访存；动态窗口只接了显式 Load 计划，不代表任意原始包都受双方向窗口验证。专家装载仍等待共享端点排空。没有新增远程 QCTL 分站原子协议、完整页管理器或多芯片计算。本次整层算子与 I/D/P 容量并发是独立负载，尚无同排程全图 RTL 误差界限。不要据此签核全架构或发布 main。

## 6. 复测入口

从正式 CModel 根目录在全机共享队列中运行。外部目录 `B`、`OUT` 指向独立 scratch，MinGW GCC，Release 使用 `-O1 -DNDEBUG`，检查型 target 延用 `-UNDEBUG`。示例为调度器中实际负载指令，不能绕过 AGENTS 排队。

~~~text
cmake -S . -B B -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release "-DCMAKE_CXX_FLAGS_RELEASE=-O1 -DNDEBUG" -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DFTLPU_BUILD_EXTENDED_TESTS=ON -DFTLPU_BUILD_FULL_SHAPE_TESTS=ON
cmake --build B --parallel 3
B/distributed_axi_test.exe OUT/trace.csv
ctest --test-dir B --output-on-failure --no-tests=error
python -B ../../learn/axi_sr_20261213/scripts/cmodel_trace.py OUT/trace.csv OUT/charts
~~~

请保留 trace.csv、.sr.csv、.ddr.csv 三件套。统计图同时调用 SOFTWARE 的 Pipeline Viewer 实际 CSV worker 和可见区间裁剪逻辑，不通过浏览器截图。本次续测的入口、对照和日志索引见 LPU 根下 `learn/axi_sr_20261213/results/cmodel_hol_20261216/README.md`，运行根为 `D:/LPU-scratch/cmodel-axi/20261216-hol/`。此前 ID 轮转实验索引在 LPU 根下 `learn/axi_sr_20261213/results/cmodel_20261216_final/README.md`。构建、早期失败、完整轨迹与审计 JSON 在 `D:/LPU-scratch/cmodel-axi/20261216-2231/`。VModel 只读版本 f81b97e，方案与夹具跟原任务记录哈希不同；本次使用工作区方案 8d55457eb951beed629090833ec0482e7810071e11fcb24c953844587ebf6b6b，sim/miu/ddr4_dual_channel.sv 为 6db9aa114bd37b5f8d53eeae0bc1e06572965bf8efcb319582b749d712387d3a。
