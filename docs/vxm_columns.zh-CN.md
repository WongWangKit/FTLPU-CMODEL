# NVX2 单向列程序实验

> 本文记录 `005569e` 的 NVX2 实验和当时的构建方法。当前主线仅装载 NVX3。迁移请查阅[整机接口](native_vxm_system.zh-CN.md)和[集成验证](simulation-speed/integration.zh-CN.md)。

本实验扩展整机 CModel 的 VXM 指令和列间数据通路。实验开关默认关闭。既有 [NVX1 接口](https://github.com/WongWangKit/FTLPU-CMODEL/blob/005569e822b0c661a83b0c3d0a982bbd543651e4/docs/native_vxm_system.zh-CN.md) 仍走原生路径。实验结果仅描述 CModel 行为，未完成 RTL、面积、布线或时钟验证。

## 独立构建和回归

在 CModel 根目录执行以下命令。切换开关、机型或生成头文件时使用不同构建目录。

```sh
cmake -S . -B build-columns-max -DFTLPU_EXPERIMENTAL_VXM_COLUMNS=ON -DFTLPU_HARDWARE_CONFIG=config/ftlpu-max.json
cmake --build build-columns-max --config Release --target vxm_column_program_test vxm_column_datapath_test native_vxm_system_test
ctest --test-dir build-columns-max -C Release -R 'vxm\.(native$|column_)' --output-on-failure

cmake -S . -B build-native
cmake --build build-native --config Release --target vxm_column_program_test native_vxm_system_test
ctest --test-dir build-native -C Release -R 'vxm\.(native$|column_program)' --output-on-failure
```

`ftlpu_cmodel` 开启时向依赖目标传递 `FTLPU_EXPERIMENTAL_VXM_COLUMNS=1`。该宏会改变 `VxmCommand` 和 `VxmSlice` 的 C++ 布局。编译器、运行时、整机和测试必须使用相同目标 JSON、生成头和宏。关闭时不要定义宏，包括手工指定为 0。

- `unit.vxm.column_program` 校验 NVX1 固定字、版本和拒绝路径。开启后还覆盖混合镜像、截断、非法字段、容量、列顺序、端口冲突和最短排空。
- `subsystem.vxm.column_datapath` 仅在开启时构建。通过整机 ICU 装入 NVX2，验证两对东侧 MEM 读和一对西侧 MEM 写。另逐 SL 检查跨界、同源二元读取、Tap、舍入再扩展、特殊函数、缺流、复位及运算掩码。
- `subsystem.vxm.native` 在两种构建下都检查既有原生指令和整机路径。

## 镜像布局

以 32 位无符号字计数。字段范围与保留位由 [program.hpp](https://github.com/WongWangKit/FTLPU-CMODEL/blob/005569e822b0c661a83b0c3d0a982bbd543651e4/include/ftlpu/vxm/program.hpp) 和 [column_program.hpp](https://github.com/WongWangKit/FTLPU-CMODEL/blob/005569e822b0c661a83b0c3d0a982bbd543651e4/include/ftlpu/vxm/column_program.hpp) 校验。未用位必须为 0，镜像不能截断或多出尾字。

| 位置 | 内容 |
|---|---|
| 0 | 仅旧指令用 NVX1，`0x3158564e`。至少一条列指令用 NVX2，`0x3258564e` |
| 1 | 任务行数 `rows`，1 到 32 |
| 2 | 指令记录数，1 到 4096。记录合计至多 4096 × 25 个字 |
| 每条记录字 0 | 相对程序启动的接受拍 `start`，按记录严格递增 |
| 每条记录字 1 | 位 0 为 `per_token`，位 1 为列模式。位 1 为零时整条沿用 25 字 NVX1 编码 |
| 列记录字 2、3 | 重复次数、间隔 `II`。若 `per_token` 置位，重复次数乘 `rows`。最终次数 1 到 1023，间隔 1 到 255 |
| 列记录字 4、5 | `first_column` 为 0 到 15，随后是 16 位活动列掩码 |
| 后续 | 按物理列编号升序仅存活动列。每列两个固定字，后接零至两个立即数字，按左、右顺序 |

一条列记录占 `6 + 2 × 活动列数 + 立即数个数` 个字。驻留控制要求 `output_each=true`、`output=true`、`accumulate=false`，不能混用 NVX1 全局字、Q 控制、立即数端口或 phase。

| 每列字及位 | 内容 |
|---|---|
| 控制字 3..0 | 0–8 对应 `VxmOperation`，9–12 为全列配置的显式特殊函数 |
| 4 | 结果格式，0 为 FP32，1 为 BF16 |
| 5 | `emit`，置位时按结果格式输出 |
| 8..6 | 外发输出对 0 到 7，未外发时为 0 |
| 18..9 | 首行 ALU 发令偏移 `issue`，3 到 1023 |
| 操作数字 13..0、27..14 | 左、右操作数，各 14 位。单目指令的右输入为全零 |

每个操作数的位 1..0 分别编码空输入 0、外部流 1、上游列 2、立即数 3。位 5..2 为输入对或物理列号，位 6 为格式，位 13..7 保留，必须为零。编码和解码均拒绝非零等待，旧镜像如依赖额外延迟，必须重新排程。立即数只有类型位非零，另用一个字给出 FP32 位模式。

| 操作码 | 算术 | 列限制 |
|---|---|---|
| 0、4 | Bypass、Negate | 任意 |
| 1、2、3、5 | Add、Subtract、Multiply、Max | 任意 |
| 6 | Exp 或 Reciprocal | 列号模 4 为 1 执行 Exp，为 3 执行 Reciprocal |
| 7、8 | Rsqrt、Log | 列号模 4 为 3 |
| 9、10、11、12 | Exp、Reciprocal、Rsqrt、Log | 仅全列配置，C0–C15 均可 |
| 13–15 | 保留 | 始终拒绝 |

## 数据通路和计时

十六列独立配置。按 `(列号 + 16 − first_column) mod 16` 排序，列输入只可引用严格较早的活动列，除专用归约反馈外，禁止反向、反馈或绕行第二圈。相邻正向连线一拍，15 到 0 需要十五拍，跳过非活动列仍计算物理距离。内部 SR 由源物理列号唯一标识。多个下游列、同列两个操作数可读取同一令牌。每个活动结果必须被读取或外发，至少一列外发。一个结果可同时被读取和外发，只能选择一对外部输出。

每条指令令 `C=start`，`s` 为从 0 起的 SL 编号，`r` 为从 0 起的重复序号，`T=C+s+r×II`。以下均为时钟边沿。

| 事件 | 时刻或约束 |
|---|---|
| 控制 | 首次装载在 `C+s+1`，每行执行脉冲在 `T+2` |
| 外部输入 | `T+issue−1`，最早为 `T+2`。每对 0 到 15 每行只能采样一次，复用必须有同一采样拍 |
| ALU 发令 | `T+issue`，运算统一使用 FP32 |
| 结果 | `T+R`，其中 `R=issue+vxm_operation_cycles(op)−1` |
| 内部输入 | 源列 i 到列 j 必须满足 `issue[j] = R[i] + distance(i,j)`，早一拍或晚一拍均拒绝 |
| Done | 当前 SL 全列末次结果退休且无未读令牌。最早下一条接受拍为 `C+(count−1)×II+max(R)+SL数−1+2`，执行还要检查控制器及整片 ready |

每个外部输入只用一级采样寄存器，采样后的下一拍必须使用。每条列间 SR 在每个物理列距上只有一级寄存器，每个计算拍自动前进一级，空拍也会覆盖前拍内容。接收端只能读取本列这一拍到达的值。同源可以沿途多次读取，不能在目标列驻留或回查。C15 到 C0 沿原返回路径依次经过 15 级。全局计算域冻结期间，所有级一起冻结。归约的跨行反馈仅限下述专用路径。

例如 C1 在第 3 拍输出 x，C2 在第 4 拍取 x 求负，C3 在第 5 拍同时取 x 和 −x 求最大值。C8 在第 10 拍同时取得 x 和 |x|。即使中间某列不做运算，数据也会逐拍前进。若另一条运算路径多耗一拍，C8 不能等到第 11 拍再取原值。

BF16 使用两个相邻字节流，FP32 使用四个。每列可独立选择结果保持 FP32，或经原生 `vxmath::convert` 以最近偶数舍入到 BF16。后级按源格式重新扩展，沿用 BF16 冲零规则。禁止跳过中间舍入。[column_engine.hpp](https://github.com/WongWangKit/FTLPU-CMODEL/blob/005569e822b0c661a83b0c3d0a982bbd543651e4/include/ftlpu/vxm/column_engine.hpp) 的行号只用于核验。

整机通过 `configure_vxm_input_group_source` 和 `configure_vxm_output_block_destination` 选择各对所在半球。四片一组、每组一拍的当前配置下，令 `g=floor(slice/4)`。输入对 p 的两个字节在各自 MEM 片使用 `StreamId::West(2p+b)`，输出对 q 使用 `StreamId::East(2q+b)`，其中 b 为 0 或 1。SL0 的读发令为 `C+r×II+issue−1−(g+1)`，写发令为 `C+r×II+R+g+1`。每个字节按实际片号分别计算，SL 偏移由硬件传播。测试中 C15 在 +37 发乘法、+38 退休，C0 在 +53 发加法并退休。两个输入分别在 +36、+52 采样，MEM 读分别从 +35−g、+51−g 开始，写从 +54+g 开始。

## 硬件边界

### 每列独立的特殊函数

配置 `FTLPU_EXPERIMENTAL_VXM_COLUMNS=ON` 和 `FTLPU_EXPERIMENTAL_VXM_ALL_SPECIAL=ON` 后，NVX2 的 C0–C15 均能执行以下四种单输入 FP32 特殊函数。这个开关默认关闭，同时启用时优先于双 LUT 配置。旧操作码 0–8 保持原意，旧 Special0 仍按物理列选择。NVX1 保持原指令集和原执行限制。

| NVX2 低 4 位 | 函数序号 | 函数 | 乘法器级掩码 |
|---:|---:|---|---:|
| 9 | 0 | EXP | 0xfb |
| 10 | 1 | Reciprocal | 0x26 |
| 11 | 2 | Rsqrt | 0x56 |
| 12 | 3 | Log | 0x7e |

控制字的其余位、列顺序、操作数字和立即数编码均不变。13–15 保留并拒绝。显式函数在解码后用 `op=Special0` 和 `special_function=0..3` 表达。禁用扩展的读者拒绝 9–12。每个 ALU 每 lane 每拍可发一个请求，8 拍延迟，发令后第 7 拍退休。每个 ALU 仍只有一个退休口，保留乘法器级、SR、输出口、队列和排空检查。

每个 SL 的每个 lane 有 16 套独立存储，每套含四张 64 行表。C0 在 NVX2 模式独占原有四张表，C1–C15 各有四张私有副本。每张表有自己的数据数组和读口，编号为 `4 * column + function`。各列独立寻址，同一拍 16 列可查同种函数的 16 个不同地址。表系数由配置指令广播更新。原 NVX1 与 NVX2 不同时执行。

对 MAX，按 20 SL × 16 lanes × 16 列 × 64 行 × (26+32+32+50) bit 计算，系数共 5600 KiB，较单套多 5250 KiB。此为系数有效位，不含寄存器、数据通路、配置扇出、存储对齐或布线。C++ 模型用 uint64_t 存每项，内存占用与硬件位数不同。尚无 RTL 和综合验证。

### 共同约束

- [VxmSlice](https://github.com/WongWangKit/FTLPU-CMODEL/blob/005569e822b0c661a83b0c3d0a982bbd543651e4/include/ftlpu/vxm/slice.hpp) 的两种模式共用控制器和命令窗口，不能并行发两条 VXM 指令。NVX1 沿用原 `VxmAlu::tick` 的忙闲规则。NVX2 使用 [VxmColumnAlu](https://github.com/WongWangKit/FTLPU-CMODEL/blob/005569e822b0c661a83b0c3d0a982bbd543651e4/include/ftlpu/vxm/column_engine.hpp) 的独立流水，每列每 lane 每拍至多接收一条运算。`vxm_column_initiation_interval` 返回 1。满足固定到达条件的 II=8 指令仍可运行。
- 未开启全列配置时，默认每个 SL 的每种函数、每个 lane 各有一个 LUT 读口。启用 `FTLPU_EXPERIMENTAL_VXM_DUAL_LUT` 时，C0–C7 和 C8–C15 各有一份 EXP 表和倒数表，配置同时写两份。LOG 和 RSQRT 仍各自共用一个读口。[column_lut.hpp](https://github.com/WongWangKit/FTLPU-CMODEL/blob/005569e822b0c661a83b0c3d0a982bbd543651e4/include/ftlpu/vxm/column_lut.hpp) 定义列到读口的映射。静态校验覆盖全体重复，执行时复核实际查表。同一 SL 同一读口的访问必须错开。相邻 SL 的查表可同拍。外发同一对的结果禁止撞拍。
- 双 LUT 开关默认关闭，要求启用列程序。它没有新增 SR 回线、输入对或延迟寄存器。对需要双读口的程序，编译器和执行端都应显式开启该选项。NVX1 维持原有端口规则。
- 入口仍须满足 MEM、SR、ICU 队列、iMEM、页租约和读写寿命。列程序校验不能证明外部 MEM 发令无冲突。缺失字节、未排空或错配令牌会报错。VXM Done 不包含后续 MEM 飞行与排空。
- `issued_stages(sl)` 记录实际发令，`arithmetic_stages(sl)` 排除 Bypass。用 `tile_output(sl)`、`tile_idle(sl)` 观察当前模式。日志的 `columns=1` 标明列程序，不能仅用命令时长推算运算占用。
- 列独立选择、输出复用器、立即数广播、逐列转发、跨界长线和显式格式转换均为新增实验能力。当前未测量寄存器面积、端口扇出、布线与转换的时钟余量，也未提供支持 NVX2 的 RTL。正式硬件仍以经验证的目标和指令版本为准。

## 每拍发令的硬件假设

设发令为第 0 拍。基本运算同拍退役，普通乘法在第 1 拍退役，特殊函数在第 7 拍退役。每列每 lane 最多有 8 个不同年龄的令牌，每个带有行号、结果和故障位。提交前预订唯一结果口，拒绝两条运算预订同一退役拍。读取输入和 LUT 时，沿用 NVX1 的位级算术求值。固定深度的环形寄存器保存各拍的结果和乘法端口预约，直到指定边沿才对下游可见。每级按行号核验，不按标签搜索或重排。

| 运算 | 占用本列乘法端口的级号 | 乘法用途 |
|---|---|---|
| Multiply | 0 | 乘积，第 1 拍可同时接收下一条和输出上一条 |
| Exp | 0、1、3、4、5、6、7 | 两次范围变换、区段起点、三次多项式乘法、系数乘 |
| Reciprocal | 1、2、5 | 定点插值、规格化尾数乘初值、校正乘 |
| Rsqrt | 1、2、4、6 | 定点插值、初值平方、规格化尾数乘平方、校正乘 |
| Log | 1、2、3、4、5、6 | 区段内变量、三次多项式乘法、末项乘、指数乘常数 |

表中每个级号对应一个独立物理端口。连续 Exp 在稳态可有七级同时进行不同令牌的乘法。不同列的端口独立，同列按命令选择运算，查表、定点乘、常数乘、插值及范围归约都假定具备该吞吐。CModel 在发令时计算位级结果，跟踪上述资源及固定延迟，未模拟级内组合路径。每 SL 独立查表和多级乘法资源均为硬件实验的新增成本。

## FP32 外部字与行归约实验

仅在 `FTLPU_EXPERIMENTAL_VXM_COLUMNS` 下生效。NVX2 沿用输入格式位和输出格式位。FP32 外部字占两个相邻的双字节 SR 对，首对编号为偶数，同拍小端收发四字节。输入对编号为 0 到 15，输出为 0 到 7。允许相同格式、同一时刻的多次读取，拒绝半对覆盖、冲突时刻、错位和未到齐的数据。已有 BF16 双字节收发保持不变。

当且仅当 FP32 单拍 Add 或 Max 的右端为当前列自身、该列开启外部输出时，自引用选择一个每列每 lane 的 FP32 反馈寄存器。首行的 Add 使用正零，Max 使用负无穷，后续各行取前一次退休值。每个 superlane 独立。归约列只发最后一行，禁止把中间行接到其它列。两个镜像输出各自占用一列反馈 ALU。除反馈外列间路径仍按有向转发、逐跳到达时刻及 LUT 端口检查。原有镜像中的普通列没有自引用。

硬件成本包括输入对拼接、四字节输出选择以及每个支持反馈的 ALU 的旁路和寄存器。MAX 若 16 列全部实现，反馈数据位共 16 × 320 × 32 = 163840 bit。此实验仅验证 CModel。未验证 RTL、时序收敛和面积。

## 换页时冻结计算域

`TspSliceSystem::set_compute_hold_enabled(true)` 显式启用换页冻结。复位后默认关闭，普通程序仍须在公共屏障排空计算。启用时，系统在消费屏障之前检查传输所有权，包括提前就绪的边界。冻结期间计算域及其流保持原拍，独立 C2C 接收继续推进。计算与接收访问冲突时拒绝执行。配套的 SOFTWARE 实验配置同时开启 `FTLPU_EXPERIMENTAL_VXM_COLUMNS`、`FTLPU_EXPERIMENTAL_VXM_FP32_IO`、`FTLPU_EXPERIMENTAL_PAGE_HOLD`，由 runtime 识别相应程序。

在 MAX 配置上构建并运行以下四个目标可检查换页、列流水、编码及原生 VXM 兼容性。验证范围限 CModel，RTL 与综合尚未验证。

```sh
cmake -S . -B build-hold -DFTLPU_HARDWARE_CONFIG="$PWD/config/ftlpu-max.json" -DFTLPU_EXPERIMENTAL_VXM_COLUMNS=ON
cmake --build build-hold --config Release --target icu_common_barrier_test vxm_column_datapath_test vxm_column_program_test native_vxm_system_test
ctest --test-dir build-hold -C Release -R "common_barrier|vxm.column|vxm.native" --output-on-failure
```
