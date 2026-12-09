# CModel 临时合并与 SOFTWARE 迁移报告

> 本文保留原版本的实现或测试记录。当前 FU 的程序格式、发射路径和迁移要求见[指令前端说明](fu_instruction_frontends.zh-CN.md)。

评审对象为分支 `codex/cmodel-main-integration`。本地 CModel 的共同基点为 `e2b409b`，远端两次提交依次为 `a81c5b7`、`93feea4`。先将原工作树的 5 个已修改源码文件及 3 个合并规范文件复制到临时分支，形成快照 `849cdec`，再合并固定的远端提交。合并提交 `28ef390` 的两个父提交分别是 `849cdec` 和 `93feea4`。随后单独整理文件布局。SOFTWARE 影响分析核对了远端 `1f4dff5` 和本地 `8c0806c` 工作树（含未提交的专家分页开发）。

## 评审结论与责任边界

上游替换了整机 MXM/VXM 执行核心，并重做了两类程序的装载协议。MEM、SXM 和 DMA 的部分能力也发生变化。整机入口是 `system/tsp_slice_system.hpp`，独立端口模型的公共入口是 `ftlpu/cmodel.hpp`。CModel 自身的数值回归、旧指令的编解码回归、SOFTWARE 生成程序的端到端验收是三种不同证据。

| 范围 | 上游带入的变化 | 对已有程序的影响 |
|---|---|---|
| CORE、配置、SR | RTL LPU16/32/64 及业务 profile 更新。部分可变 MEM 几何配置退役。SR 可判断一段数据能否转发。新增独立 SR 激活量化单元及参数队列。 | 编译前读取实际 profile 的 bank 深度、可用 MXM 和 SR 边界。使用 SR 量化需要编译、镜像和加载链路的支持。 |
| ICU、MEM | 新增或恢复 FU 3D、短包、兼容转换及 RUN_2D。MEM 保留 packed Macro 与逐指令 delay3，Gather 地址按 bank 排队；部分旧 map-stream 和控制操作退出。 | MEM 的 opcode、队列模式、循环地址与排程分别校验。输入跨 SL 传播间隔可取 3 拍，结果回写通常取 1 拍。旧 MXM/VXM codec 文件仍可用于历史回归。 |
| MXM | 整机使用原生核心，参数、装载、反量化、计算、后端五条流独立发射。部分和管理转入 Backend，原有 IWDirect16/IS 和旧 iMEM 图像退出整机。 | lowering 需联合排 MEM 与五流，重排权重并选择受支持的量化参数。BF16 激活不能推出能装原始 BF16 权重。 |
| VXM | 驻留控制器、2/4/8 级链、特殊函数 LUT，FP32 通过同一对 SR 分两拍传输。 | 旧 compact 指令、顺序 NOP 与新程序的启动、重复、归约语义不同。需要重排配置、常数、LUT 和传输。 |
| SXM | 默认 MemBuffered；以 MEM 对角访问、局部单阵列和旋转完成转置。LocalBlocks/Wide 有显式入口，FIFO 路径退役。 | 转置/置换要依据目标组织安排读、旋转、写，重新分配 scratch 和周期；从旧目标移植时需检查旧指令选择。 |
| C2C、DDR、ProgramLoader | 删除 row_index 动态索引与旧同代续装。常规 DMA base/stride 可用。ProgramLoader 可装载 NMX1、NVX1，检查队列身份、格式和 generation。 | 页地址选择、程序分页和任务边界需要重审。采用新一代程序时须证明原本跨段存活的数据、事件和权重状态。 |
| 路由、专家、Combine | RCU 模板携带原生 MXM/VXM 程序，按 valid_rows 和 weight buffer 绑定。旧 Gate 命中提前发射策略退役。Combine 采用原生 FP32 乘加，末次贡献后收集两拍结果。 | 重新序列化模板并按能力版本选择 RCU4/RCU5；需验证任务排空与有效行输出提交。单位矩阵的 1/3/32 行模板回归与真实专家池验收分别记录。 |
| Kernel、模型和测试 | 新增宿主分块驱动的 native 投影、激活、归一化、注意力与 FFN 接口，归档旧大规模模型排程，现行入口覆盖较小数值图及可选全尺寸 FFN。 | 周期数字只能在相同尺寸、分块、主机参与方式和计时边界下比较。全尺寸测试为 576→1536→576，独立于 Qwen3-Next 2048→512→2048。 |

## 本地改动的处置

- `icu/distributed_queue.hpp`、`system/icu.hpp`、`system/program_image.hpp` 保留本地 short-NOP 代码。旧 96-bit VXM iMEM 即使带有 `vxm_short_slots`，新版整机加载器仍会拒绝。快照可恢复旧路径；新目标需要把节拍语义迁到 NVX1。
- `routing/instruction.hpp`、`routing/expert_task_controller.hpp` 保留单 assignment 的 FP32 系数读取和 `assignment_weight_bits`。这个本地选项有 `block_rows == 1` 约束；迁移到多行专家任务时需分别检查各行系数。
- 以上 5 个文件中有 4 个与上游同文件修改，Git 自动整合；另一个为 `expert_task_controller.hpp`。这说明字面修改能结合，整机行为以相应测试为准。原有 `AGENTS.md`、`merge.md`、`.agents/skills/cmodel-merge/SKILL.md` 随快照进入临时分支。

## 本分支的目录迁移

下表路径相对 `include/ftlpu/`。公共 C++ 类型沿用 `ftlpu::rtl` 名字空间，原生模型语义及指令编码沿用候选版。直接 include 旧文件的下游需要改用表中的正式路径。保留的 `tests/unit/rtl`、`examples/rtl` 是测试/示例分类，SV 源路径及旧提交的验证哈希按历史事实保留。

| 原 rtl/ 头文件 | 正式模块路径 |
|---|---|
| activation_quantizer.hpp | sr/activation_quantizer.hpp（两侧 SR 数据路径的激活量化器） |
| config.hpp | core/port_config.hpp（共享几何）；mem/port_instruction.hpp、mxm/native_instruction.hpp（各 FU 编解码） |
| float_bits.hpp | core/float_bits.hpp（位级数值与共享格式转换）；mxm/native_dequant.hpp（权重反量化） |
| pipeline.hpp | core/pipeline.hpp |
| mem.hpp | mem/bank_column.hpp；整机仍由 mem/mem_array.hpp 持有存储阵列 |
| mxm.hpp、mxm_core.hpp | mxm/native_datapath.hpp、mxm/native_core.hpp；整机适配器为 mxm/native_mxm.hpp，模块入口为 mxm/mxm.hpp |
| vxm.hpp、vxm_tile.hpp | vxm/native_datapath.hpp、vxm/native_tile.hpp；整机适配器为 vxm/slice.hpp |
| program.hpp | icu/port_command_run.hpp（端口测试/驱动使用的通用重复描述）；vxm/resident_controller.hpp（VXM 专属控制器） |
| model.hpp | system/port_model.hpp（聚合）；profile 与外部代码的公共入口统一为 ftlpu/cmodel.hpp |

配置生成器、测试源码、探针、示例及开发文档均随实际引用调整。两份 RTL 对拍脚本从模块头目录收集源文件哈希，历史 `rtl_alignment_verification.json` 继续描述原提交，不能充当本候选的 RTL 验证结果。

## 编译器和 runtime 的改动清单

| 优先级及工作 | SOFTWARE 起点 | 具体改动与验收 |
|---|---|---|
| P0 目标能力与镜像 | runtime/src/runtime/binary.cpp、icu_program.cpp、cmodel_runtime.cpp；compiler/src/Target/CommandBinary.cpp | 使旧三队列和新 NMX1/NVX1 成为可识别的目标能力，写入镜像后用真实 ProgramLoader 装载。检查 word 宽度、unit/queue 对应、保留位、启动及排空；不兼容镜像应在装载前给出具体错误。 |
| P0 MXM 投影、权重 | compiler/src/Dialect/Schedule/Transforms/LinearProjectionScheduleEmitter.cpp、compiler/src/Target/CommandBinary.cpp、runtime/src/runtime/csa2_program.cpp、moe_tile_program.cpp | 后两处仍构造 IWDirect16；CommandBinary 中还处理旧 PackedFp4Ue8m0。按项目确认的 BF16/量化权重契约选择新布局，生成 Parameter、Load、Dequant、Compute、Backend。以双 K 块验证 Store→AccOut，再验真实 Gate 全部输出及跨 64 块部分和。若采用量化，应另给原始 BF16 参考误差。 |
| P0 MEM 与 SXM 排程 | 投影/转置 schedule emitter、core 指令打包、runtime 宏队列链接 | 输入激活及权重按三拍逐 SL 对齐；结果按一拍逐 SL 返回，计入到 MEM 的距离。分别覆盖 MEM packed Macro 和需要的 3D 格式；检验同队列 3→1 切换及写回。为 MemBuffered SXM 验证对角地址、rotate、临时空间、非满 tile 及方向。 |
| P0 VXM 与激活 | compiler/src/Dialect/Schedule/Transforms/GatedDeltaRuleScheduleEmitter.cpp、runtime/src/runtime/icu_program.cpp；本地 VXM short-NOP 路径 | 从算子语义生成驻留 program 和 LUT 配置，处理 FP32 两拍、镜像链查表错拍、repeat 的首末次及末次输出。用真实 SwiGLU+Down 验证端到端四个检查点。 |
| P0 动态访存与程序续装 | runtime/src/runtime/row_table_input.cpp、本地 indexed_expert_pager.cpp 及 cmodel_runtime.cpp | 源码已证实 pager 设置 segment.row_index 并依赖 row_index_resolved，row_table 同样填入索引；runtime 还调用已移除的 set_continuation_pending。需在合法设备端地址选择方案与恢复硬件契约间作出决定。静态 base/stride 只能验证已知地址；动态 dispatch 验收要证明按 expert ID 读取不同权重页和跨段正确延续。 |
| P1 专家模板与能力号 | runtime/src/runtime/moe_tile_program.cpp、binary.cpp 以及本地 paged_expert_dispatch.cpp | 替换 gate_hit_cycle_advance 和旧队列描述，生成 mxm_programs、vxm_program。原生 MXM 模板至少能力 10、包含原生 VXM 至少 11。用两个不同真实专家核对选页、系数、有效行、尾块哨兵和 Combine。 |
| P1 profile、构建依赖与回归 | 编译器 target 配置、runtime 含 CModel 头的调用方、双仓 CI | 清除旧 include，按公共入口或模块路径编译。不再选择已删除的 mem24～48 profile；复核 accumulator、SRAM 容量和 DDR 性能参数。保存一对候选提交号，回归小算子、CSA2/Top-512、真实 Qwen 专家和 DeepSeek 路径。 |

SOFTWARE 远端另有 Plan/Tensor 分层，本地还有未提交的分页和模型工作。上述路径用于定位产物与调用契约；本次没有改写 SOFTWARE，也未验证其完整构建。RTL 指令是否符合最终硬件，仍需设计方核对 RTL 版本并进行逐拍差分。

## 本地验证和复现

验证提交为 `2053a43`，工具链为 Windows x64、MSVC 19.44.35228、CMake/Ninja、Release，目标为 `ftlpu-rtl-lpu32`。迁移前在 `28ef390` 先跑 `unit.mem.delay3`、`subsystem.mxm.native`、`subsystem.vxm.native`、`unit.rtl.native`，4/4 通过。迁移后全部目标编译成功，**89/89 CTest 通过**（46.53 秒），上述 4 项也在其中。该结果包含历史独立编码测试，不能将其解读为旧镜像在原生整机可执行。

| 关注项 | 本次证据 |
|---|---|
| 新目录能否作为下游入口 | 16 个公开/迁移头各作唯一 include，分别以 MSVC C++20 语法编译，通过。工作树中已无 `include/ftlpu/rtl` 目录，也无现行 C++/脚本/profile 残留旧路径引用。 |
| 新 MXM/VXM 是否真正接入 | 原生端口、MEM→MXM、MEM→VXM、专家模板和 ProgramLoader 集成用例通过。给现有 loader 回归增加了本地旧 VXM short-NOP 镜像：长度/slot 数合法时仍应拒绝；合法原生程序继续测试装载、执行与排空。 |
| 整层与 FFN | `kernel.native.layer` 报告 12,624 个物理周期；可选 `model.native.ffn_full` 的 1×576→1536→576 数值测试通过并报告 309,561 个周期。此处为 CModel 原生算子接口，含宿主在算子/分块边界准备数据。 |
| 尚待验证 | SOFTWARE 生成的 .ftlpu 与当前分支的端到端兼容、本地 DeepSeek/CSA2 与专家分页、真实 BF16 Qwen 单专家、RTL 联合仿真均未在本次运行。前述接口冲突应在切换正式 main 前逐项决策。 |

在配置好 MSVC x64 开发环境的终端运行下列命令。单独构建目录可避免其他 profile 的 CMake cache 干扰。

```powershell
cmake -S . -B build-integration -G Ninja -DCMAKE_BUILD_TYPE=Release -DFTLPU_BUILD_LEGACY_TARGETS=ON -DFTLPU_BUILD_EXTENDED_TESTS=ON -DFTLPU_BUILD_FULL_SHAPE_TESTS=ON
cmake --build build-integration --parallel 4
ctest --test-dir build-integration --parallel 3 --output-on-failure
```

提交范围可独立复查。第一条显示远端净变更，第二条显示本地快照，第三条显示本分支迁移和新增的针对性回归。

```sh
git diff --find-renames --name-status e2b409b 93feea4
git diff --name-status e2b409b 849cdec
git diff --find-renames --name-status 28ef390 2053a43
```


## 上游净差异的逐文件清单

范围为 `git diff --find-renames --name-status e2b409b 93feea4`，共 204 条记录，重命名只算一条。来源列 A 为 `a81c5b7`，B 为 `93feea4`，AB 表示两次都涉及。状态列 A/M/D/R 为新增、修改、删除和重命名，R 后的数字为 Git 相似度。各表按表头目录补全文件名，原始路径用于复核上游；本分支的最终头路径见迁移表。

### 仓库根目录

| 状态 | 文件 | 来源 | 修改内容 |
|---|---|---|---|
| M | `.gitignore` | A | 移除对 clock_experiment 和 timing_refactor 的专用忽略项。 |
| M | `CMakeLists.txt` | AB | 注册 native/扩展/历史回归、全尺寸 FFN 开关和 Windows 栈设置；更新现行构建目标。 |
| M | `README.md` | AB | 更新整机入口、执行通路、工作负载与验证边界。 |
| M | `README.zh-CN.md` | AB | 更新整机入口、执行通路、工作负载与验证边界。 |

### cmake

| 状态 | 文件 | 来源 | 修改内容 |
|---|---|---|---|
| M | `FTLPUHardwareConfig.cmake` | A | 调整 profile 读取、校验及生成参数。 |
| M | `hardware_config.hpp.in` | A | 移除不再生成的硬件参数字段。 |

### config

| 状态 | 文件 | 来源 | 修改内容 |
|---|---|---|---|
| M | `ftlpu-lpu16-decode.json` | A | 更新业务目标几何、资源与参数。 |
| M | `ftlpu-lpu32-edge.json` | A | 更新业务目标几何、资源与参数。 |
| D | `ftlpu-lpu32-mem24.json` | A | 移除按 MEM slice 数区分的旧测试 profile。 |
| D | `ftlpu-lpu32-mem28.json` | A | 移除按 MEM slice 数区分的旧测试 profile。 |
| D | `ftlpu-lpu32-mem32.json` | A | 移除按 MEM slice 数区分的旧测试 profile。 |
| D | `ftlpu-lpu32-mem36.json` | A | 移除按 MEM slice 数区分的旧测试 profile。 |
| D | `ftlpu-lpu32-mem40.json` | A | 移除按 MEM slice 数区分的旧测试 profile。 |
| D | `ftlpu-lpu32-mem48.json` | A | 移除按 MEM slice 数区分的旧测试 profile。 |
| R073 | `config/ftlpu-max.json` → `ftlpu-lpu64-cloud.json` | A | max 配置转为 cloud64 名称并调整字段。 |
| M | `ftlpu-rtl-lpu16.json` | AB | 更新 RTL 对齐配置及已接入整机的接口说明。 |
| M | `ftlpu-rtl-lpu32.json` | AB | 更新 RTL 对齐配置及已接入整机的接口说明。 |
| M | `ftlpu-rtl-lpu64.json` | AB | 更新 RTL 对齐配置及已接入整机的接口说明。 |

### docs

| 状态 | 文件 | 来源 | 修改内容 |
|---|---|---|---|
| M | `README.md` | AB | 更新文档索引和现行模块/验证入口。 |
| A | `activation_quantizer.md` | A | 新增 activation_quantizer 专项说明、行为边界或验证记录。 |
| M | `architecture.md` | A | 修订 architecture 专项说明、行为边界或验证记录。 |
| M | `architecture.zh-CN.md` | A | 修订 architecture 专项说明、行为边界或验证记录。 |
| M | `hardware_profiles.zh-CN.md` | A | 修订 hardware_profiles 专项说明、行为边界或验证记录。 |
| M | `icu_macro_scheduler.zh-CN.md` | A | 修订 icu_macro_scheduler 专项说明、行为边界或验证记录。 |
| M | `icu_mem_slice_program.md` | A | 更新该调度说明的历史/现行标注；最终整机执行能力见各 FU 说明。 |
| M | `icu_mem_slice_program.zh-CN.md` | A | 更新该调度说明的历史/现行标注；最终整机执行能力见各 FU 说明。 |
| M | `icu_mem_stream_nd.md` | A | 更新该调度说明的历史/现行标注；最终整机执行能力见各 FU 说明。 |
| M | `icu_mem_stream_nd.zh-CN.md` | A | 更新该调度说明的历史/现行标注；最终整机执行能力见各 FU 说明。 |
| M | `icu_mxm_stream_nd.md` | AB | 将旧 ND 调度入口标为历史，列出当前整机替代接口。 |
| M | `icu_mxm_stream_nd.zh-CN.md` | AB | 将旧 ND 调度入口标为历史，列出当前整机替代接口。 |
| M | `icu_repeat_2d.md` | A | 更新该调度说明的历史/现行标注；最终整机执行能力见各 FU 说明。 |
| M | `icu_repeat_2d.zh-CN.md` | A | 更新该调度说明的历史/现行标注；最终整机执行能力见各 FU 说明。 |
| M | `icu_sxm_tile_program.md` | A | 更新该调度说明的历史/现行标注；最终整机执行能力见各 FU 说明。 |
| M | `icu_sxm_tile_program.zh-CN.md` | A | 更新该调度说明的历史/现行标注；最终整机执行能力见各 FU 说明。 |
| D | `icu_vxm_sequential.md` | A | 移除已退役调度或 permute 路径的独立说明。 |
| M | `icu_vxm_stream_nd.md` | AB | 将旧 ND 调度入口标为历史，列出当前整机替代接口。 |
| M | `icu_vxm_stream_nd.zh-CN.md` | AB | 将旧 ND 调度入口标为历史，列出当前整机替代接口。 |
| A | `native_compatibility.zh-CN.md` | B | 新增 native_compatibility 专项说明、行为边界或验证记录。 |
| A | `native_mxm_system.zh-CN.md` | B | 新增 native_mxm_system 专项说明、行为边界或验证记录。 |
| A | `native_vxm_system.zh-CN.md` | B | 新增 native_vxm_system 专项说明、行为边界或验证记录。 |
| M | `prefill_weight_streams.zh-CN.md` | B | 补充历史接口/排程的适用范围。 |
| M | `rtl_alignment.md` | AB | 修订 rtl_alignment 专项说明、行为边界或验证记录。 |
| A | `rtl_alignment_verification.json` | A | 记录上游 RTL 对拍环境、源文件哈希和结果；与本次分支实测区分。 |
| M | `sxm_instruction_status.md` | A | 修订 sxm_instruction_status 专项说明、行为边界或验证记录。 |
| A | `sxm_scheduling_contract.md` | A | 新增 sxm_scheduling_contract 专项说明、行为边界或验证记录。 |
| A | `sxm_validation_20261203.md` | A | 新增 sxm_validation_20261203 专项说明、行为边界或验证记录。 |
| D | `sxm_vector_permute.md` | A | 移除已退役调度或 permute 路径的独立说明。 |
| M | `testing.md` | B | 修订 testing 专项说明、行为边界或验证记录。 |
| M | `testing.zh-CN.md` | B | 修订 testing 专项说明、行为边界或验证记录。 |
| M | `vxm_alu_position_verification.md` | B | 补充历史接口/排程的适用范围。 |
| M | `vxm_chain_verification.md` | B | 补充历史接口/排程的适用范围。 |
| M | `vxm_fp32_input.md` | B | 补充历史接口/排程的适用范围。 |

### examples/mxm

| 状态 | 文件 | 来源 | 修改内容 |
|---|---|---|---|
| M | `control_trace_demo.cpp` | B | 标注旧整机排程的历史状态和现行测试位置。 |

### include/ftlpu/c2c

| 状态 | 文件 | 来源 | 修改内容 |
|---|---|---|---|
| M | `ddr4.hpp` | A | 移除从旧硬件常量构造默认 DDR 时序的 target_ddr4_config。 |
| M | `dma.hpp` | A | 移除索引回读、地址解析与 trace，保留常规 DMA 数据传输。 |
| M | `dma_instruction.hpp` | A | 删除 C2cRowIndex 和 DMA 指令的 row_index 字段/校验。 |
| M | `icu_instruction.hpp` | A | 去除 ICU DMA 描述向执行指令转交行索引信息的路径。 |

### include/ftlpu

| 状态 | 文件 | 来源 | 修改内容 |
|---|---|---|---|
| M | `cmodel.hpp` | B | 说明独立端口入口与整机入口及原生核心的关系。 |

### include/ftlpu/core

| 状态 | 文件 | 来源 | 修改内容 |
|---|---|---|---|
| M | `hardware_params.hpp` | A | 按更新后的 profile 修订编译期常量及静态几何约束。 |
| M | `instruction_codec.hpp` | AB | 调整 MEM/SXM/C2C 编码、3D 包和已退役的指令字段；MEM 原始字加入 delay3。 |
| M | `stream_fabric.hpp` | A | 增加逐段检查 SR 是否有效且尚未消费的入口。 |

### include/ftlpu/icu

| 状态 | 文件 | 来源 | 修改内容 |
|---|---|---|---|
| M | `active_macro_context.hpp` | A | 为共享 Macro 上下文加入 SXM 本地转置/旋转操作数的恢复与保存。 |
| M | `distributed_queue.hpp` | AB | 接入 FU3D、RUN_2D、短包和旧描述符转换，扩展队列装载、译码与发射。 |
| A | `fu_3d_codec.hpp` | AB | 实现 FU3D 编解码、短格式选择与校验；MEM 扩展包可表示 delay3。 |
| A | `fu_3d_instruction.hpp` | AB | 定义各 FU 循环、寻址和展开操作；MEM 的三拍标记传递到原始访存。 |
| M | `instruction.hpp` | A | 增设 Repeat2D 与 ND 调度表达。 |
| A | `legacy_fu_3d_adapter.hpp` | AB | 将支持的旧调度描述转换为 FU3D；与 raw packed Macro 分属不同入口。 |
| M | `macro_bitstream_decoder.hpp` | A | 调整 packed Macro 解析和队列支持范围。 |
| D | `native_word.hpp` | A | 移除旧 ICU 原始字公共头。 |
| M | `packet_bit_codec.hpp` | A | 将位流助手转入 FU3D codec 的实现命名空间。 |
| D | `sxm_macro_instruction.hpp` | A | 移除旧 SXM 宏指令定义。 |
| A | `sxm_run_2d.hpp` | A | 增加 SXM 二维循环包的编码、解码和检查。 |
| M | `vxm_instruction.hpp` | A | 调整旧 VXM ICU 原始字与二维包的衔接。 |
| A | `vxm_run_2d.hpp` | A | 实现旧 VXM RUN_2D 描述；新版整机另用原生 VxmProgram。 |

### include/ftlpu/kernels

| 状态 | 文件 | 来源 | 修改内容 |
|---|---|---|---|
| A | `native.hpp` | B | 新增宿主调度接口，按块调用原生 projection、激活、归一化、attention、FFN。 |

### include/ftlpu/mem

| 状态 | 文件 | 来源 | 修改内容 |
|---|---|---|---|
| M | `mem_array.hpp` | AB | 更新 Gather 地址队列、控制端行为及三拍中继；busy/drain 覆盖在途中继。 |
| M | `slice.hpp` | AB | 修订访存接口并增加逐指令 delay3。 |

### include/ftlpu/mxm

| 状态 | 文件 | 来源 | 修改内容 |
|---|---|---|---|
| M | `control_slice.hpp` | A | 调整旧控制与权重装载相关实现，现行原生核心由另一入口驱动。 |
| M | `mxm.hpp` | B | 旧整机实现替换为指向 native_mxm.hpp 的模块转发头。 |
| A | `native_mxm.hpp` | B | 在原生 MXM 与整机 SR 间采样输入、发命令并输出结果。 |
| A | `program.hpp` | B | 定义原生五流 run、校验、逐拍发射和 NMX1 镜像。 |
| M | `weight_dequantizer.hpp` | A | 移除旧权重反量化通路的部分格式支持。 |

### include/ftlpu/routing

| 状态 | 文件 | 来源 | 修改内容 |
|---|---|---|---|
| M | `combine_controller.hpp` | B | 发原生乘法/累加命令，跨专家累加 FP32，两拍收集后转换并写回。 |
| M | `expert_macro_executor.hpp` | B | 安装并同步启动任务绑定的原生程序，等待队列、流水和有效输出提交。 |
| M | `instruction.hpp` | B | 扩展模板与容器版本，编码原生程序并检查能力号。 |

### include/ftlpu/rtl

| 状态 | 文件 | 来源 | 修改内容 |
|---|---|---|---|
| A | `activation_quantizer.hpp` | A | 增加片上 SR 量化、scale 装载、数值转换与打包。 |
| M | `model.hpp` | A | 独立端口模型接入激活量化队列。 |
| M | `mxm.hpp` | B | 补充原生 supercell、反量化器和累加器的整机接入能力。 |
| M | `mxm_core.hpp` | B | 补充原生阵列的 idle、SR 重绑等整机集成支持。 |
| M | `vxm.hpp` | B | 更新原生 VXM 运算与状态接口供整机使用。 |
| M | `vxm_tile.hpp` | B | 补充原生 tile 的整机控制与数据交换接口。 |

### include/ftlpu/sxm

| 状态 | 文件 | 来源 | 修改内容 |
|---|---|---|---|
| A | `config.hpp` | A | 定义 SXM 模块局部配置。 |
| R100 | `tests/reference/ftlpu/sxm/distributor.hpp` → `distributor.hpp` | A | 参考目录中的 SXM 部件转为模块代码，参与显式架构实现。 |
| D | `fifo_timing.hpp` | A | 删除 FIFO 转置的专用时序定义。 |
| D | `fifo_transpose.hpp` | A | 删除 FIFO 转置实现。 |
| M | `instruction.hpp` | A | 调整可表达的局部转置/旋转指令及操作数。 |
| A | `legacy_slice.hpp` | A | 隔离旧 SXM 路径，供显式配置及回归使用。 |
| R100 | `tests/reference/ftlpu/sxm/matrix.hpp` → `matrix.hpp` | A | 参考目录中的 SXM 部件转为模块代码，参与显式架构实现。 |
| R100 | `tests/reference/ftlpu/sxm/matrix_mem.hpp` → `matrix_mem.hpp` | A | 参考目录中的 SXM 部件转为模块代码，参与显式架构实现。 |
| R100 | `tests/reference/ftlpu/sxm/matrix_vxm.hpp` → `matrix_vxm.hpp` | A | 参考目录中的 SXM 部件转为模块代码，参与显式架构实现。 |
| A | `mem_buffered.hpp` | A | 实现默认 MEM 中转的局部转置/旋转路径。 |
| R100 | `tests/reference/ftlpu/sxm/permute.hpp` → `permute.hpp` | A | 参考目录中的 SXM 部件转为模块代码，参与显式架构实现。 |
| R100 | `tests/reference/ftlpu/sxm/shift.hpp` → `shift.hpp` | A | 参考目录中的 SXM 部件转为模块代码，参与显式架构实现。 |
| M | `slice.hpp` | A | 按配置分派默认 MemBuffered 和可选旧/宽架构。 |
| A | `stream_port_map.hpp` | A | 独立描述 SXM 两个方向的 SR 端口。 |
| R100 | `tests/reference/ftlpu/sxm/transpose.hpp` → `transpose.hpp` | A | 参考目录中的 SXM 部件转为模块代码，参与显式架构实现。 |
| M | `transpose_architecture.hpp` | A | 调整可选转置架构与默认选择。 |
| R095 | `tests/reference/ftlpu/sxm/unit_group.hpp` → `unit_group.hpp` | A | 参考目录中的 SXM 部件转为模块代码，参与显式架构实现。 |
| A | `wide_transpose.hpp` | A | 实现显式选择的宽转置路径。 |

### include/ftlpu/system

| 状态 | 文件 | 来源 | 修改内容 |
|---|---|---|---|
| M | `c2c_dma_system.hpp` | A | 调整整机 DMA/DDR 初始化以匹配配置接口。 |
| M | `hardware_configuration.hpp` | B | 按实际原生单元能力检查整机配置。 |
| M | `icu.hpp` | AB | 接入原生程序的装载、启动、tick 和排空，拒绝旧 MXM/VXM 镜像。 |
| M | `program_image.hpp` | B | 增加 NativeMxm/NativeVxm 控制存储类别及四字节传输宽度。 |
| M | `program_loader.hpp` | AB | 按新类别统计装载；移除同代 reload、continuation 和对应排空检查接口。 |
| M | `tsp_slice_system.hpp` | AB | 整机组合本地 MEM/SXM、原生 MXM/VXM 与 SR 量化，调整控制与 tick。 |

### include/ftlpu/vxm

| 状态 | 文件 | 来源 | 修改内容 |
|---|---|---|---|
| A | `program.hpp` | B | 定义驻留配置的队列、时序检查与 NVX1 镜像。 |
| A | `route_lane.hpp` | B | 抽出路由候选筛选依赖的 lane 行为。 |
| M | `route_weights.hpp` | B | 用原生算术与特殊 ALU 计算路由权重。 |
| M | `slice.hpp` | B | 由旧 lane/superlane 调度改为原生 tile 与 resident controller。 |

### scripts

| 状态 | 文件 | 来源 | 修改内容 |
|---|---|---|---|
| M | `generate_rtl_profiles.py` | AB | 调整 native profile 的生成字段和接口说明。 |
| M | `run_sxm_mem_regression.py` | B | 更新 SXM/MEM 回归所构建和运行的目标。 |

### tests/archive

| 状态 | 文件 | 来源 | 修改内容 |
|---|---|---|---|
| A | `README.md` | B | 更新整机入口、执行通路、工作负载与验证边界。 |

### tests/archive/kernel

| 状态 | 文件 | 来源 | 修改内容 |
|---|---|---|---|
| A | `prefill_weight_streams_test.cpp` | B | 归档旧 prefill_weight_streams_test.cpp 的调度/参考实现，保留历史覆盖内容。 |
| A | `rmsnorm_test.cpp` | B | 归档旧 rmsnorm_test.cpp 的调度/参考实现，保留历史覆盖内容。 |
| A | `w8a16_projection_test.cpp` | B | 归档旧 w8a16_projection_test.cpp 的调度/参考实现，保留历史覆盖内容。 |

### tests/archive/model/decoder

| 状态 | 文件 | 来源 | 修改内容 |
|---|---|---|---|
| A | `decode_layer_test.cpp` | B | 归档旧 decode_layer_test.cpp 的调度/参考实现，保留历史覆盖内容。 |

### tests/archive/model/smollm2

| 状态 | 文件 | 来源 | 修改内容 |
|---|---|---|---|
| A | `decode_ffn_test.cpp` | B | 归档旧 decode_ffn_test.cpp 的调度/参考实现，保留历史覆盖内容。 |
| A | `layer_phases.hpp` | B | 归档旧 layer_phases.hpp 的调度/参考实现，保留历史覆盖内容。 |
| A | `prefill_attention_test.cpp` | B | 归档旧 prefill_attention_test.cpp 的调度/参考实现，保留历史覆盖内容。 |

### tests/archive/support

| 状态 | 文件 | 来源 | 修改内容 |
|---|---|---|---|
| A | `smollm2_layer_phases.hpp` | B | 归档旧 smollm2_layer_phases.hpp 的调度/参考实现，保留历史覆盖内容。 |
| A | `smollm2_norm_residual_harness.hpp` | B | 归档旧 smollm2_norm_residual_harness.hpp 的调度/参考实现，保留历史覆盖内容。 |
| A | `softmax_dataflow_harness.hpp` | B | 归档旧 softmax_dataflow_harness.hpp 的调度/参考实现，保留历史覆盖内容。 |
| A | `w8a16_swiglu_dataflow_harness.hpp` | B | 归档旧 w8a16_swiglu_dataflow_harness.hpp 的调度/参考实现，保留历史覆盖内容。 |

### tests/integration

| 状态 | 文件 | 来源 | 修改内容 |
|---|---|---|---|
| M | `hardware_profile_test.cpp` | B | 修订覆盖 各目标 profile 的字段和几何 的用例。 |

### tests/kernel

| 状态 | 文件 | 来源 | 修改内容 |
|---|---|---|---|
| A | `native_test.cpp` | B | 原生 kernel 模式选择、长归约和跨物理向量分块 |
| M | `prefill_weight_streams_test.cpp` | AB | 原用例入口转接当前原生数值验证；历史排程见 archive 下对应文件。 |
| M | `rmsnorm_test.cpp` | B | 原用例入口转接当前原生数值验证；历史排程见 archive 下对应文件。 |
| M | `w8a16_projection_test.cpp` | B | 原用例入口转接当前原生数值验证；历史排程见 archive 下对应文件。 |

### tests/model/decoder

| 状态 | 文件 | 来源 | 修改内容 |
|---|---|---|---|
| M | `decode_layer_test.cpp` | B | 原用例入口转接当前原生数值验证；历史排程见 archive 下对应文件。 |

### tests/model/smollm2

| 状态 | 文件 | 来源 | 修改内容 |
|---|---|---|---|
| M | `decode_ffn_test.cpp` | B | 原用例入口转接当前原生数值验证；历史排程见 archive 下对应文件。 |
| M | `layer_phases.hpp` | B | 原用例入口转接当前原生数值验证；历史排程见 archive 下对应文件。 |
| M | `prefill_attention_test.cpp` | AB | 原用例入口转接当前原生数值验证；历史排程见 archive 下对应文件。 |

### tests/reference/ftlpu/sxm

| 状态 | 文件 | 来源 | 修改内容 |
|---|---|---|---|
| D | `vector_permute.hpp` | A | 移除覆盖 vector permute 的用例。 |

### tests/subsystem/c2c

| 状态 | 文件 | 来源 | 修改内容 |
|---|---|---|---|
| M | `dma_ddr4_test.cpp` | A | 删去连续两条 store 共用 TX FIFO 的专用用例，相关覆盖应单独评估。 |

### tests/subsystem/mxm

| 状态 | 文件 | 来源 | 修改内容 |
|---|---|---|---|
| M | `bf16_test.cpp` | B | 注明旧调度的历史定位及当前原生整机回归入口。 |
| M | `decode_streamed_weight_test.cpp` | AB | 修订覆盖 decode streamed weight 的用例。 |

### tests/subsystem/sxm

| 状态 | 文件 | 来源 | 修改内容 |
|---|---|---|---|
| M | `mem_transpose_test.cpp` | A | 修订覆盖 跨 MEM/SXM 转置 的用例。 |
| M | `mem_vector_rotate_test.cpp` | AB | 修订覆盖 MEM 对角访问、SXM rotate 和写回 的用例。 |

### tests/subsystem/system

| 状态 | 文件 | 来源 | 修改内容 |
|---|---|---|---|
| M | `full_chip_topology_test.cpp` | B | 注明旧调度的历史定位及当前原生整机回归入口。 |
| M | `hardware_configuration_test.cpp` | B | 修订覆盖 硬件配置合法性 的用例。 |
| A | `native_mxm_test.cpp` | B | 新增覆盖 MEM→MXM→MEM 逐拍数值、任务绑定及提交 的用例。 |
| A | `native_vxm_test.cpp` | B | 新增覆盖 原生 VXM 输入输出、LUT 和整机时序 的用例。 |
| M | `program_loader_test.cpp` | B | 修订覆盖 程序镜像装载、启动与非法格式 的用例。 |
| A | `quantizer_boundary_test.cpp` | A | 新增覆盖 整机 SR 量化边界 的用例。 |
| M | `stream_topology_test.cpp` | A | 修订覆盖 SR 拓扑与消耗/转发 的用例。 |
| M | `vxm_repeated_distributed_input_test.cpp` | B | 注明旧调度的历史定位及当前原生整机回归入口。 |

### tests/support

| 状态 | 文件 | 来源 | 修改内容 |
|---|---|---|---|
| A | `native_kernel_validation.hpp` | B | 新增原生算子验证的参考、输入和误差检查。 |
| M | `smollm2_layer_phases.hpp` | B | 更新 smollm2_layer_phases.hpp 夹具，旧排程另行归档。 |
| M | `smollm2_norm_residual_harness.hpp` | B | 更新 smollm2_norm_residual_harness.hpp 夹具，旧排程另行归档。 |
| M | `softmax_dataflow_harness.hpp` | B | 更新 softmax_dataflow_harness.hpp 夹具，旧排程另行归档。 |
| D | `sxm_macro_fixture.hpp` | A | 删除旧 SXM 宏测试夹具。 |
| M | `w8a16_swiglu_dataflow_harness.hpp` | B | 更新 w8a16_swiglu_dataflow_harness.hpp 夹具，旧排程另行归档。 |

### tests/unit/core

| 状态 | 文件 | 来源 | 修改内容 |
|---|---|---|---|
| M | `geometry_encoding_test.cpp` | A | 修订覆盖 不同几何下的指令编码与边界 的用例。 |
| M | `wide_transport_codec_test.cpp` | AB | 修订覆盖 传输格式与宽字编解码 的用例。 |

### tests/unit/icu

| 状态 | 文件 | 来源 | 修改内容 |
|---|---|---|---|
| M | `common_barrier_test.cpp` | B | 修订覆盖 公共 barrier 协调 的用例。 |
| A | `fu_3d_codec_test.cpp` | A | 新增覆盖 FU3D 编解码 的用例。 |
| A | `legacy_fu_3d_adapter_test.cpp` | A | 新增覆盖 旧接口转 FU3D 的用例。 |
| M | `macro_schedule_test.cpp` | A | 修订覆盖 宏排程与循环展开 的用例。 |
| A | `mem_single_icu_3d_test.cpp` | A | 新增覆盖 单 MEM ICU 的 3D 发射 的用例。 |
| A | `mem_slice_program_test.cpp` | A | 新增覆盖 mem slice program 的用例。 |
| A | `mem_stream_nd_test.cpp` | A | 新增覆盖 mem stream nd 的用例。 |
| A | `mem_write_read_2d_test.cpp` | A | 新增覆盖 二维写/读组合 的用例。 |
| A | `mxm_stream_nd_test.cpp` | A | 新增覆盖 mxm stream nd 的用例。 |
| M | `queue_control_test.cpp` | AB | 修订覆盖 队列控制 的用例。 |
| A | `qwen2_5_up_3d_instruction_test.cpp` | A | 新增覆盖 Qwen2.5 Up 尺寸的指令描述与容量 的用例。 |
| A | `repeat_2d_test.cpp` | AB | 新增覆盖 repeat 2d 的用例。 |
| A | `short_packet_test.cpp` | A | 新增覆盖 短包选择和解码 的用例。 |
| A | `sxm_run_2d_instruction_test.cpp` | A | 新增覆盖 sxm run 2d instruction 的用例。 |
| A | `sxm_tile_program_test.cpp` | A | 新增覆盖 sxm tile program 的用例。 |
| A | `vxm_run_2d_instruction_test.cpp` | A | 新增覆盖 vxm run 2d instruction 的用例。 |
| D | `vxm_sequential_instruction_test.cpp` | A | 移除覆盖 vxm sequential instruction 的用例。 |
| A | `vxm_stream_nd_test.cpp` | A | 新增覆盖 vxm stream nd 的用例。 |

### tests/unit/mem

| 状态 | 文件 | 来源 | 修改内容 |
|---|---|---|---|
| A | `delay3_test.cpp` | B | 新增覆盖 三拍传播、模式切换和排空 的用例。 |
| M | `mem_array_test.cpp` | A | 修订覆盖 分 bank 阵列读写 的用例。 |
| D | `mem_gather_test.cpp` | A | 移除覆盖 旧通用 Gather 的用例。 |

### tests/unit/mxm

| 状态 | 文件 | 来源 | 修改内容 |
|---|---|---|---|
| M | `accumulator_test.cpp` | A | 修订覆盖 累加器结果与状态 的用例。 |

### tests/unit/rtl

| 状态 | 文件 | 来源 | 修改内容 |
|---|---|---|---|
| A | `activation_quantizer_test.cpp` | A | 新增覆盖 激活量化与 scale 操作 的用例。 |
| M | `alu_oracle.sv` | A | 调整 alu 对拍台文件路径和仿真器文件 I/O 处理。 |
| M | `backend_oracle.sv` | A | 调整 backend 对拍台文件路径和仿真器文件 I/O 处理。 |
| M | `cell_oracle.sv` | A | 调整 cell 对拍台文件路径和仿真器文件 I/O 处理。 |
| M | `controller_oracle.sv` | A | 调整 controller 对拍台文件路径和仿真器文件 I/O 处理。 |
| M | `conversion_oracle.sv` | A | 调整 conversion 对拍台文件路径和仿真器文件 I/O 处理。 |
| M | `dequant_oracle.sv` | A | 调整 dequant 对拍台文件路径和仿真器文件 I/O 处理。 |
| M | `mem_oracle.sv` | A | 调整 mem 对拍台文件路径和仿真器文件 I/O 处理。 |
| M | `mxm_core_oracle.sv` | A | 调整 mxm_core 对拍台文件路径和仿真器文件 I/O 处理。 |
| M | `vxm_tile_oracle.sv` | A | 调整 vxm_tile 对拍台文件路径和仿真器文件 I/O 处理。 |

### tests/unit/sxm

| 状态 | 文件 | 来源 | 修改内容 |
|---|---|---|---|
| D | `fifo_transpose_test.cpp` | A | 移除覆盖 fifo transpose 的用例。 |
| M | `local_blocks_timing_test.cpp` | A | 修订覆盖 local blocks timing 的用例。 |
| A | `single_array_test.cpp` | A | 新增覆盖 单阵列转置及 rotate 的用例。 |
| M | `slice_test.cpp` | A | 修订覆盖 slice 的用例。 |
| D | `vector_permute_test.cpp` | A | 移除覆盖 vector permute 的用例。 |
| M | `wide_transpose_test.cpp` | A | 修订覆盖 wide transpose 的用例。 |

### tools

| 状态 | 文件 | 来源 | 修改内容 |
|---|---|---|---|
| D | `configure_mem_slices.py` | A | 删除旧可变 slice profile 的生成工具。 |
| M | `generate_workbook_profiles.py` | A | 更新工作簿导出 profile 的命名与字段。 |
