# 整机原生 VXM 接口

整机仅接收 NVX3 镜像，旧的 NVX1 和 NVX2 必须重新编译。下文详述本地流模式。独立组与广播模式见 [NVX3 分组 VXM 和带宽实测](vxm_groups.zh-CN.md)。

`TspSliceSystem::vxm_unit()` 现在使用每个 superlane 一个 `rtl::VxmTile`
和 `rtl::VxmController`。端口模型 `CModel::vxm()` 使用同一个 Tile 实现。
整机算术路径为 `VxmProgramQueue → VxmSlice → rtl::VxmTile → rtl::LocalSlot`。
程序编码位于 `vxm/program.hpp`，运算和延迟位于 `vxm/native_datapath.hpp`。

FP32 运算保留非规格化输入和可表示的非规格化结果。Log、Reciprocal 和 Rsqrt 等运算对非规格化输入先归一化，再按指数修正结果。FP16 和 BF16 沿用冲零规则，见机型配置的 `vxm.subnormals`。输出端口仍按原有固定连线选择。Log 保持 8 拍输出，模型没有逐拍拆分内部算术。

## 指令与调度

`VxmCommand` 包含原生驻留配置 `resident`、8 个 scalar immediate 端口，以及
供 MoE 分次贡献使用的可选 `phase`。配置包含 15 位 global 和 Q0…Q7 local words，
Q0…Q7 同时控制物理 C0…C7、C8…C15。链长支持 2、4、8；输入、计算格式支持
FP16、BF16、FP32。整机入口当前接受正向、全宽配置；不支持的方向/宽度显式拒绝。

```cpp
VxmCommand command;
auto& r = command.resident;
r.config.global.compute = rtl::Format::Fp32;
r.config.global.lhs = rtl::Format::Bf16;
r.config.active[0] = r.config.active[1] = true;
r.config.words[0] = 3 | (1 << 5); // C0/C8: stream * immediate
r.config.words[1] = 0;            // C1/C9: bypass previous
command.immediate[0] = 0x40000000; // FP32 2.0
VxmProgram program{{{20, command, false}}};
system.icu().install_vxm_program(program);
system.icu().launch_vxm_program();
```

`start` 是相对程序 launch 的 command 接受边沿。驻留配置装载、execute、输入捕获、
ALU 执行各自占用实际边沿；不能把 `start` 当作 MEM 输入或输出周期。
配置以每 SL 一拍传播。控制器根据 execute-ready 推进 repeat；默认 repeat count=1，
字段上限为 count=1023、interval=255。多个 command 的 start 必须递增，上一条尚未
排空时发下一条会报调度错误，不会暗中推迟 MEM 时间线。

驻留命令默认只在最后一次重复输出。处理独立的逐行向量时，设置
`resident.output_each = true` 可让同一条命令每次重复都输出。比如
`count = 3` 时，BF16 共输出 3 拍，FP32 共输出 3 对低、高半字。
每行的发射仍由 `execute_ready` 和 `interval` 共同约束。重复次数不改变
配置传播、链长、固定输出连线或最后一行完成后的排空条件。

## NVX3 本地流格式

整个程序共享同一模式。每 lane 有 8 个组，每组两个基本 ALU 和一个独立 SFU。双侧输入合计最多 64 B/拍，输出最多 32 B/拍。本地流按需使用其中的 32 B 输入和 16 B 输出。每个组可从分布式 SR 抽头取数，跨组的前级结果、原操作数和辅助值随令牌逐跳传递。FP32 计算保持全宽，低精度计算在每级按指定格式舍入。独立组模式支持双侧满宽输入、成对 FP32 轨道和显式中间舍入。

镜像头三个 32 位字为 NVX3、任务行数、逻辑命令数。普通本地流记录包含一个发令拍和以下 12 个字。位号从最低位 0 开始。

| 字 | 含义 |
| --- | --- |
| 0 | 位 31 选本地流，30 为 per_token，22–29 为立即数掩码，18–21 为四对镜像组的使能，10–17 为间隔，0–9 为次数 |
| 1 | 0–14 为全局配置，16–18 为累加、输出、逐行输出，19–23 为 phase。其余位保留 |
| 2、3 | 每组两个字节，低四位为操作，高四位为源选择。操作 0–5 占用基本 ALU，6–9 分别为 Exp、Reciprocal、Rsqrt、Log，占用组内 SFU，第二个基本 ALU 空闲 |
| 4–11 | 八个立即数，未绑定值为零 |

命令数最高位置位时，第四个字给出模板数。每个模板保存上述 12 个字，随后是发令拍、模板号及重复数，重复时还有周期。iMEM 始终按实际编码长度校验。输出逐行开启时必须启用输出、关闭累加且没有 phase 覆盖。归约只输出末次结果。跨命令的累加状态按 phase 控制，发射读取边沿之前的状态，退休时写回。

`vxm.lanes` 必须等于 `topology.lanes_per_tile`。切换机型需重新编译。
默认 LPU32 采用 4×8，`config/ftlpu-max.json` 采用 20×16 和 FIFO 转置。
VXM 输入与输出每个 stream 在一个 SL 上传输一个字节向量，长度与 lane 数相同。
端口模型的 `MemPort::Word` 在 8 lanes 下保持为 uint64_t，在 16 lanes 下
使用按 lane 索引的字节数组。整机和端口模型均使用同一个 `rtl::VxmTile`。
`issued_stages(sl)` 和 `arithmetic_stages(sl)` 记录实际接收操作的 ALU 掩码，
后者排除 Bypass 以及发往 SFU 的操作。特殊函数的活动位由 sfu_stages(sl) 单列。

## SR 与时序

| 项目 | 当前行为 |
|---|---|
| 链头输入 | 物理 block b 的 LHS 使用 SR[4b,4b+1]，RHS 使用 SR[4b+2,4b+3] |
| 输入选边 | 每个两字节 group 选择 East/West fabric |
| FP16/BF16 | 一拍捕获；后续边沿执行 |
| FP32 | 同一对 SR 先低 16 位、后高 16 位；两拍后才可执行 |
| 输出 | block b 使用 SR[2b,2b+1]；FP32 同一对 SR 分低/高两拍 |
| 基础 ALU | 1 拍；Multiply 2 拍 |
| Exp/Recip/Rsqrt/Log | 8 拍；每个特殊 ALU 仅一项在途 |
| 完成 | 控制器退休、所有 SL 管线和输出排空；整机任务还等待 MEM 写回和 SR 排空 |

整机 SR 网络仍采用静态调度。VXM 仅消费 native tile 确认 capture 的字节；等待某个操作数
期间其他操作数可独立组装。输出遵守固定 stream 对，目的端必须按输出周期接收，不能假定
有一个无限 FIFO 保存错过的数据。

## LUT

使用 `system.initialize_native_vxm_lut(bank,row,packed_word,minimum,width)`，每 bank 64 行，
写入时广播到所有 SL/lane 副本，要求 VXM 空闲且没有其他控制者。

| bank | 函数 | 每行位宽 |
|---|---|---|
| 0 | Exp | 26 |
| 1 | Reciprocal | 32 |
| 2 | Rsqrt | 32 |
| 3 | Log | 50 |

Exp 的 minimum/width 是 FP16 位模式。执行使用原生定点系数、舍入、插值/多项式和指数恢复；
不直接调用宿主 `exp/log`。测试里的数学库只用于生成初始系数和独立数值参考。

每个组的 SFU 按 lane 独占一套 LUT。每个副本的每个函数有一个读口。
不同组可同拍查询相同函数。
LUT 以 64 行打包系数初始化。

Log 在 Q3 或 Q7 使用 `0x26`，对应 C3、C7、C11、C15。bank 3 的高 28 位
保存定点对数基值，低 22 位保存倒数。`VxmArithmetic::log` 在请求接受时完成数值计算，
`VxmAlu` 在第 8 个边沿返回结果。模型没有单独模拟 Log 内部各级寄存器。
初始化查表数据不会触发 Log，运行时需要显式下发该操作。

## MoE 与程序加载

- Expert 模板增加 `vxm_program`，与 `mxm_programs` 和 MEM 队列同步 launch。
  `per_token` 将 resident count 乘以本次 `valid_rows`，适用于任务行数决定的重复/归约。
  不能据此推断普通逐 token FFN 已自动生成完整的新调度。
- 路由权重的 Exp/Reciprocal 使用原生 LUT 和八拍特殊 ALU；其 FP32 加减乘也使用原生位运算模型。
- Combine 使用原生 `Multiply → accumulator Add`，保留跨 expert 的 FP32 累加。
  末次贡献的结果按 FP32 两拍收集，再按目标格式转换为 FP16/BF16，最后写回 MEM。
- Top-K 的候选筛选、expert ID、平分规则和 RCU 提交仍是 MoE 控制扩展，不属于
  `rtl::VxmTile` 的 local ISA。筛选保留获选原始分数位模式。
- DMA 程序加载使用 `ProgramStorage::NativeVxm`，payload 由 `encode_vxm_program_image`
  生成（NVX3、32 位小端 words）。加载完成之前不执行，start 后才运行。
  VXM 专用模板使用 RCU5，含 MXM 的模板使用 RCU6，要求 routing ISA 11。

输出固定连接到链尾对应的 SR，专家模板的输出保留字必须为零。
`VxmProgram::runs` 指定起拍，`resident.count/interval` 指定重复配置。
控制队列处理同步，`enqueue_vxm_topk` 仅向队列 0 发送 Top-K。见[算子与回归](native_compatibility.zh-CN.md)。

## 回归范围

`unit.vxm.native_datapath` 检查 4 个 Log 位置、3 种精度、第 8 拍返回、LUT 读取、
任务重复及原生 Tile 的 2/4/8 级链。测试直接向各链头提供不同的输入，检查每个链尾的输出流和字节顺序。

默认构建覆盖真实 MEM→VXM 的三种格式与四种特殊函数、FP32 两拍输出、SL 传播、非法 LUT
读口冲突、路由 softmax 权重、FP16/BF16 Combine，以及 1/3/32 行 expert 的原生 MXM/VXM
联合调度、任务复用和完成等待。程序加载测试覆盖 NVX3 从 DDR 到 ICU、start 门控及排空。
这些是 C++ 集成回归；本次没有重新完成整芯片 RTL 差分对拍。


## 两种机型的 VXM 回归

在仓库根目录运行以下命令。LPU32 使用单独的构建目录和
`config/ftlpu-lpu32.json`，测试目标相同。

```sh
cmake -S . -B build-vxm-max -DCMAKE_BUILD_TYPE=Release -DFTLPU_HARDWARE_CONFIG=config/ftlpu-max.json
cmake --build build-vxm-max --config Release --target native_vxm_system_test vxm_native_datapath_test vxm_input_buffer_test vxm_local_program_test vxm_group_test
ctest --test-dir build-vxm-max -C Release -R 'unit.vxm|subsystem.vxm' --output-on-failure
```

整机测试通过 NVX3 编解码、ICU、MEM 与两组镜像链验证三次重复的 BF16 和
FP32 输出，检查逐行数据、归约、相邻 SL 一拍偏移、FP32 双拍、发射掩码与排空。
这些测试覆盖 VXM，不能据此推断整模型性能或 RTL 时序。
