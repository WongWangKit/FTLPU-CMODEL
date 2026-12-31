# NVX3 分组 VXM 的整机接口与带宽实测

本轮从 `main@48b587c` 建立临时分支 `codex/vxm-groups`，按 `new_vxm_fzd@c034138` 的 `tools/vxm/broadcast.hpp` 和 `organization.hpp` 移植分组、广播和 SFU 位置选择。两个源分支的共同基点为 `09374a5`。本轮没有合并研究分支的 NVX1、FIFO、模型排程或性能估计代码。

**结论**　在 LPU32 和 MAX 整机 CModel 中，16 条独立 FP16 ADD 或 MUL 链连续处理 96 行，每条链每拍接收一行。16 条 FP32 SUM 或 MAX 反馈链同样达到 II=1。16 个基本 ALU 在两类测试里都已占满。二元和反馈是分开执行的两种程序，不能据此把 16 次二元计算和 16 次累加合并计作同拍 32 次基本运算。

## 入口和兼容性

| 使用方式 | 执行路径 |
| --- | --- |
| 默认构建 | 保持 NVX1、字典、原生 tile 和原驻留控制器。默认装载器拒绝 NVX3。 |
| 启用 `FTLPU_EXPERIMENTAL_VXM_GROUPS`，提交 NVX3 | `ProgramStorage::NativeVxm` → [ICU 写入与 seal](../include/ftlpu/system/icu.hpp) → [VxmProgramQueue](../include/ftlpu/vxm/program.hpp) → [VxmSlice](../include/ftlpu/vxm/slice.hpp) → 每 SL 一个原驻留控制器和一个 [VxmGroupEngine](../include/ftlpu/vxm/group_engine.hpp)。 |
| 同时启用 NVX2 | NVX1、NVX2、NVX3 分别按镜像版本选择。NVX3 使用独立程序，禁止在同一镜像混排。NVX2 的 HOLD 条件未扩展到 NVX3。 |
| 端口级 `CModel::vxm()` | 继续使用原 tile。双侧 SR 和 MEM 的测试入口为 [TspSliceSystem](../include/ftlpu/system/tsp_slice_system.hpp)。 |

开启选项后 `VxmCommand`、`VxmSlice`、`VxmTile`、`UnitActivity` 的 C++ 布局发生变化。消费者要继承 `ftlpu_cmodel` 的 PUBLIC 定义并一起重编译。已有 NVX1/NVX2 镜像沿用原字节和时序。要使用新结构，需要显式生成 NVX3 并按新端口日历排程。当前 SOFTWARE 没有生成该镜像，默认目标 JSON 不宣称该能力。

## 端口、计算与反馈

每 lane 有 8 组，G0 靠西、G7 靠东。Gg 包含两个基本 ALU（编号 2g、2g+1）和一个独立 SFU。组间 7 个边界各有两个方向的 SR，每方向 16 对 16 位轨道。数据每拍跨一个边界。每条轨道到达所属组后结束，第一对轨道在下游区段可以承载该组向同一方向发送的结果。每方向任一边界最多 32 B/lane/拍。未选中的外部输入仍走原被动桥，NVX3 结果与需要过桥的有效数据抢同一目的端口时报错。

| 每 lane、每拍 | 西半区 | 东半区 | 总计 |
| --- | --- | --- | --- |
| Gg 输入 | 字节 4g 至 4g+3 | 同号 4 字节 | 8 B |
| Gg 输出 | 字节 2g、2g+1 | 同号 2 字节 | 4 B |
| 8 组输入 | 32 B | 32 B | 64 B |
| 8 组输出 | 16 B | 16 B | 32 B |

- 默认 L1 偶链从西侧取 A、B，奇链从东侧取 A、B。CrossWest 交换两条链的 B 来源。East 和 CrossEast 反转 A 的起始侧。默认偶链写西、奇链写东，`swap_output` 对调。两侧的同号流独立记录请求、消费和结果目的地。
- L2、L4 的链头按长度对齐，默认前半链头写西、后半写东，使用尾组输出端口。Extra 从首组 A 对侧的第一对取数。L4 的第二组可读取本地 LocalA 和 LocalB，按第一组延迟对齐。组间结果通过独立的一拍 FP32 寄存链路传递，随行保存后续指令所需的原始操作数。普通 SR 存储输入为 FP16/BF16。
- Q[i % L] 广播同一组基本操作。每个物理组可将 SFU 关闭、放在两基本 ALU 之前、之间或之后。L1 只能在单条链前后插入，同一对启用两条 L1 链时禁止请求共享 SFU。每组每 lane 各有一份 EXP、RCP、RSQRT、LOG LUT，沿用原配置广播路径和原生算术。
- 基本延迟 1 拍，MUL 2 拍，SFU 8 拍。各运算单元可每拍接收一次发射。发射于 T 的运算在 T+延迟退休，后继在再下一拍取得 FP32 转发。ADD/MAX 在退休沿先更新本 ALU 的 FP32 累加值，同沿允许下一行读取。按命令初始化为 0 或负无穷，每条链最多一个归约点，只有末行向下游提交。命令之间不保存累加值。
- 输出在尾端一次性按原生舍入规则转为 FP16/BF16。FP32 输出沿同一对字节分低、高两拍，逐行 FP32 输出的 II 至少为 2。FP32 内部转发与反馈无需占用此双拍端口。

## 镜像和周期约定

[指令定义和时序计算](../include/ftlpu/vxm/group_program.hpp)使用 32 位小端字。首三字为 `0x3358564e`、任务行数、运行记录数。每条记录依次包含命令接受拍、全局字、16 位链头掩码、L 个基本操作字及按需紧随的 FP32 立即数、向上取整的 L/2 个 SFU 字。

| 全局字段 | 位 |
| --- | --- |
| log₂(L)，L 取 1、2、4 | 1..0 |
| 重复次数 1..1023、间隔 1..255 | 11..2、19..12 |
| 路由、输出对调 | 21..20、22 |
| A 与 B 输入格式、输出格式 | 23、24、26..25 |
| 重复次数乘任务行数 | 27 |

基本字低 3 位为基本操作，6..3 为右操作数来源，左操作数取当前值。SFU 字 1..0 为位置，3..2 为函数。保留位必须为零。物理字数包含头、立即数与所有运行记录，受 2048 × 96 位容量及原生程序记录数上限双重校验。单条 L1 ADD 测试镜像共 8 个 32 位字。

命令在 SL0 接受拍为 T，各 SL 按序每拍传播一级。以下偏移针对当前 SL 的本地接受沿，行号 r 从 0 开始，d 为当前组距来源或目的端的边界数。

| 事件 | 本地周期偏移 |
| --- | --- |
| 首次驻留执行握手 | 3 |
| 链头输入在 VXM 外部端口被消费 | 11 − d + r × II |
| 链头发射 | 12 + r × II |
| L1 ADD / MUL 到达 VXM 外部输出 | ADD 为 13 + d + r × II，MUL 为 14 + d + r × II |
| 第二条命令最早接受 | 全部 SL 最后一个输出拍之后第 2 拍 |

MEM 指令使用现有 1 拍 SL 传播模式。SL0 的 READ 排在外部消费沿前 `1 + floor(slice/4)` 拍，WRITE 排在外部产生沿后相同拍数。归约仅调度末行写回。缺字节、SR 冲突、提前切换和非法操作直接报错。该静态排程没有新增停顿重试或 pending 命令。

## 整机实测

[测试源码](../tests/subsystem/system/vxm_group_test.cpp)按字节平面预置真实 SRAM，编码 MEM raw Macro 和 NVX3，调用 ICU 的 validate、write、seal 并回读已提交字节。预取 MEM 前端后从周期 0 开始逐拍执行。程序在周期 32 接受。每个测试检查每个 SL 的每拍读写地址、端口和发射掩码，并逐个 lane 比较 SRAM 结果。Full 与 Fast 的逐拍 CSV 必须一致，Fast 只用于时序。测试内部使用 C++ 参考值做比较。SFU 插入位置用配置的 EXP 表和原生算术作对照，另测 RCP、RSQRT 和 LOG 的已知值。

二元输入按 [行, 16 条链, 2 个操作数, SL, lane] 排布，归约输入每链仅一个操作数。输出去掉操作数维，归约只保留最后一行。没有模型权重、KV cache、DDR 或 C2C 传输。LPU32 为 4 SL × 8 lane，MAX 为 20 SL × 16 lane。两侧均使用 slice 0..31 的 bank 0 输入。LPU32 输出用 slice 32..47 的 bank 0，MAX 每侧只有 44 个 slice，输出使用 slice 0..15 的 bank 1。每个 slice、bank 有独立队列。

下表为 SL0，区间两端都计入。SL t 的相同窗口均顺延 t 拍。16 位发射掩码在发射区间内每拍为 `0xffff`。II 由实际连续发射沿检查。另一个间隔 3 对照用例测得 II=3。

| 用例 | 发射拍 | 16 路反馈有效拍 | VXM 同拍 64 B 入、32 B 出 | LPU32 MEM 同拍 64 B 读、32 B 写 | MAX MEM 同拍 64 B 读、32 B 写 |
| --- | --- | --- | --- | --- | --- |
| ADD 96 行 | 44–139 | 无 | 52–131，80 拍 | 64–123，60 拍 | 56–123，68 拍 |
| MUL 96 行，交叉取 B、对调输出 | 44–139 | 无 | 53–131，79 拍 | 65–123，59 拍 | 57–123，67 拍 |
| SUM 832 行 | 44–875 | 45–875，831 拍 | 每拍 32 B 新输入，末行写回 | 同左 | 同左 |
| MAX 96 行，全负数 | 44–139 | 45–139，95 拍 | 每拍 32 B 新输入，末行写回 | 同左 | 同左 |

ADD、MUL 各有 89 拍达到每 lane 64 B 输入。输入、输出、MEM 同拍读写与 ALU 连续发射各有各的起止拍。首行以初始化值计算，之后 831 或 95 拍每拍都校验 16 个反馈行号。SUM 从至少 2048 的初值连续加小整数，用于识别错误的 FP16 反馈。L4 按 `−(2048 + 1) + 2048 + B` 计算，每条链每行应为 B−1，提前缩窄会得到 B。

| 用例 | LPU32 实查 FP16 结果 | MAX 实查 FP16 结果 | LPU32 首读至末写 / 基本 ALU 占用 | MAX 首读至末写 / 基本 ALU 占用 |
| --- | ---: | ---: | --- | --- |
| ADD | 49,152 | 491,520 | 135 拍 / 71.11% | 143 拍 / 67.13% |
| MUL | 49,152 | 491,520 | 136 拍 / 70.59% | 144 拍 / 66.67% |
| SUM | 512 | 5,120 | 871 拍 / 95.52% | 879 拍 / 94.65% |
| MAX | 512 | 5,120 | 135 拍 / 71.11% | 143 拍 / 67.13% |

以上结果全部逐位一致。占用率按逐拍所有 SL 有效基本运算槽之和除以 16 × SL 数 × 窗口拍数，各 SL 内所有 lane 同步工作。窗口从首个 MEM 读到最后一个 MEM 写，含片上灌入和排空。四项 SFU 与 MXM 均未使用。无外存等待，两个窗口的分母相同。ICU 预取 12 拍在计时之前，诊断 SRAM 回读在运行之后。另测 L2 三种插入位置，8 个 EXP 同拍连续发射 24 行，LPU32 的基本 ALU 与 SFU 整窗占用各为 34.78%（69 拍），MAX 各为 31.17%（77 拍）。

## 复现和回归

以下命令在配置好 MSVC x64 工具链的 PowerShell 中从 CModel 工作树根目录运行。MAX 使用 `build-max` 目录，在配置命令中追加 `-DFTLPU_HARDWARE_CONFIG=config/ftlpu-max.json`。

```powershell
cmake -S . -B build-g -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_TRY_COMPILE_CONFIGURATION=Release -DFTLPU_EXPERIMENTAL_VXM_GROUPS=ON
cmake --build build-g --parallel 3 --target vxm_group_test
ctest --test-dir build-g -R '^subsystem\.vxm\.groups$' -V
```

每个主用例在构建目录生成 `<用例>-icu.csv` 和 `<用例>-pipeline.csv`。前者保存已经回读核对的 raw MEM 96 位字与 NVX3 32 位字，后者记录周期、SL、MEM 读写次数、两侧字节掩码、基本运算、SFU、反馈和跨组转发掩码。带 `-fast` 的文件用于时序比对。读写计数以一个 SL 上的一条字节流为单位，每次搬运该 SL 的全部 lane。

| MSVC 19.44 Release 构建 | 本轮实跑 |
| --- | --- |
| LPU32，分组选项开启 | 新整机测试 1/1。原生 kernel、VXM、RTL 模型、量化、路由、装载、被动桥、硬件及 ICU 配置 22/22。 |
| LPU32，选项关闭 | NVX3 拒绝、原生 VXM、数据通路、程序装载 4/4。 |
| LPU32，同时开启 GROUPS、COLUMNS、ALL_SPECIAL | NVX1、NVX2、NVX3 编解码与整机数据通路 5/5。 |
| MAX，分组选项开启 | 原生和分组整机测试 2/2。 |

测试还覆盖同组 SFU 争用、非法反馈、早切换、缺失输入、被动桥冲突、镜像截断及容量越界的拒绝。连续配置依次执行 SUM → RCP、RSQRT、LOG，核对 FP32 低高拍和 BF16 写回。这里验证的是指令级 CModel 的可调度性和数值，单拍 FP32 加法反馈及 8 份 LUT 的时钟频率、面积、功耗仍需 RTL 与综合验证。本轮未做全量 CTest、DMA 装载 NVX3、SOFTWARE 编译、模型执行或 RTL 联合仿真。
