# 整机原生 VXM 接口

`TspSliceSystem::vxm_unit()` 现在使用每个 superlane 一个 `rtl::VxmTile`
和 `rtl::VxmController`。端口模型 `CModel::vxm()` 使用同一个 Tile 实现。
整机算术路径为 `VxmProgramQueue → VxmSlice → rtl::VxmTile → rtl::VxmAlu`。
程序编码位于 `vxm/program.hpp`，运算和延迟位于 `vxm/native_datapath.hpp`。

FP32 运算保留非规格化输入和可表示的非规格化结果。Log、Reciprocal 和 Rsqrt 等运算对非规格化输入先归一化，再按指数修正结果。FP16 和 BF16 沿用冲零规则，见机型配置的 `vxm.subnormals`。输出端口仍按原有固定连线选择。Log 保持 8 拍输出，模型没有逐拍拆分内部算术。

## 指令与调度

`VxmCommand` 包含原生驻留配置 `resident`、8 个 scalar immediate 端口，以及
供 MoE 分次贡献使用的可选 `phase`。配置包含 16 位 global 和 Q0…Q7 local words，
Q0…Q7 同时控制物理 C0…C7、C8…C15。链长支持 2、4、8；输入、计算格式支持
FP16、BF16、FP32。整机入口当前接受正向、全宽配置；不支持的方向/宽度显式拒绝。

```cpp
VxmCommand command;
auto& r = command.resident;
r.config.global.compute = rtl::Format::Fp32;
r.config.global.lhs = rtl::Format::Bf16;
r.config.global.bf16_output = true;
r.count = 24;
r.interval = 1;
r.output_each = true;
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

NVX1 每条 run 的 flags 位 0、1、2 分别是 `accumulate`、`output`、
`output_each`。位 2 为零的已有镜像按原语义执行。逐行输出要求开启输出、
关闭累加且没有 phase 覆盖。编码器和装载器均拒绝非法组合。归约保留
末次输出。

NVX1 的 global 位 15 是 `bf16_output`。置位要求 FP32 计算，链尾在串行化之前
使用 [ActivationQuantizer](activation_quantizer.md) 的 BF16 转换通路。
累加器、链内值和反馈仍保留 FP32。清零时输出格式等于计算格式。
每个 run 仍为 25 个字，使用该位的镜像需要支持 16 位 global 的装载器。

`vxm.lanes` 必须等于 `topology.lanes_per_tile`。切换机型需重新编译。
默认 LPU32 采用 4×8，`config/ftlpu-max.json` 采用 20×16 和 FIFO 转置。
VXM 输入与输出每个 stream 在一个 SL 上传输一个字节向量，长度与 lane 数相同。
端口模型的 `MemPort::Word` 在 8 lanes 下保持为 uint64_t，在 16 lanes 下
使用按 lane 索引的字节数组。整机和端口模型均使用同一个 `rtl::VxmTile`。
`issued_stages(sl)` 和 `arithmetic_stages(sl)` 记录实际接收操作的 ALU 掩码，
后者排除 Bypass。

## SR 与时序

| 项目 | 当前行为 |
|---|---|
| 链头输入 | 物理 block b 的 LHS 使用 SR[4b,4b+1]，RHS 使用 SR[4b+2,4b+3] |
| 输入选边 | 每个两字节 group 选择 East/West fabric |
| FP16/BF16 | 一拍捕获；后续边沿执行 |
| FP32 | 同一对 SR 先低 16 位、后高 16 位；两拍后才可执行 |
| 输出 | block b 使用 SR[2b,2b+1]。BF16 用一拍，FP32 同一对 SR 分低/高两拍 |
| 基础 ALU | 1 拍；Multiply 2 拍 |
| Exp/Recip/Rsqrt/Log | 接收沿为第 1 拍，第 8 拍出结果。同配置下每拍可接收一组独立数据 |
| 完成 | 控制器退休、所有 SL 管线和输出排空；整机任务还等待 MEM 写回和 SR 排空 |

链头为每次 execute 保存阶段控制，上一行发射时可同时采样下一行。
每个链头的 4 项控制 FIFO 覆盖采样、发射、ready 返回和镜像输入相差一拍的情况。
每列按运算延迟配置 1、2 或 8 项环形 FIFO，随路保存 original、auxiliary 及 first/last 等控制位。
流水空拍不占 FIFO，结果按序出队。阻塞时，相关列的算术和随路信息同步冻结。
尾部累加器可向紧随其后的加法或最大值操作转发刚提交的值。
最后一组的所有链、FIFO、输出低半字和高半字全部排空后，Tile 才报告完成。
一个 Slice 的全部 SL 完成后才能装载下一配置。

以 MAX 的 16 lane 为例，一个特殊函数列的 8 项 FIFO 若完整保存两路 FP32
操作数，需要 `8 × 2 × 16 × 32 = 8192` 位数据，另加每项共享的阶段控制位。
环形 FIFO 只在入队时写目标项。容量相同的移位寄存器也需要保存同样多的数据位。
面积差异取决于寄存器、读选择器及可用的存储宏，需要用 RTL 综合评估。

要连续逐行输出，使用 `interval=1`、`output_each=true` 和每拍可传输的输入输出格式。
每个 FP32 操作数或未转换的 FP32 输出仍独占其 SR 对两拍，编译器需据此安排数据间隔。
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

每个 SL 的每个 lane 为每个函数配置 4 份单读口 LUT。
C0–C3、C4–C7、C8–C11、C12–C15 各使用一份，可以同时查询不同地址。
SL 间也独立。初始化时广播写入，执行过程中禁止写表。
按上表的有效位宽计算，MAX 机型的系数容量为
`20 × 16 × 4 × 64 × (26 + 32 + 32 + 50) = 11,468,800` 位，
不含控制位、SRAM 宏对齐及冗余。CModel 的宿主存储按 64 位字保存每行。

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
  BF16 目标在末次贡献输出时直接转换并用一拍收集。FP16 目标收集两拍 FP32 后转换。
- Top-K 的候选筛选、expert ID、平分规则和 RCU 提交仍是 MoE 控制扩展，不属于
  `rtl::VxmTile` 的 local ISA。筛选保留获选原始分数位模式。
- DMA 程序加载使用 `ProgramStorage::NativeVxm`，payload 由 `encode_vxm_program_image`
  生成（NVX1、32 位小端 words）。加载完成之前不执行，start 后才运行。
  VXM 专用模板使用 RCU5，含 MXM 的模板使用 RCU6，要求 routing ISA 11。

输出固定连接到链尾对应的 SR，专家模板的输出保留字必须为零。
`VxmProgram::runs` 指定起拍，`resident.count/interval` 指定重复配置。
控制队列处理同步，`enqueue_vxm_topk` 仅向队列 0 发送 Top-K。见[算子与回归](native_compatibility.zh-CN.md)。

## 回归范围

`unit.vxm.native_datapath` 检查 4 个 Log 位置、3 种精度、第 8 拍返回、LUT 读取、
任务重复及原生 Tile 的 2/4/8 级链。测试直接向各链头提供不同的输入，检查每个链尾的输出流和字节顺序。

默认构建覆盖真实 MEM→VXM 的三种格式与四种特殊函数、FP32 两拍输出、SL 传播、
四组并发查表、连续 24 行发射、MEM 连续供数 16 行、单侧输出停顿和精度切换、路由 softmax 权重、
FP16/BF16 Combine，以及 1/3/32 行 expert 的原生 MXM/VXM
联合调度、任务复用和完成等待。程序加载测试覆盖 NVX1 从 DDR 到 ICU、start 门控及排空。
这些是 C++ 集成回归；本次没有重新完成整芯片 RTL 差分对拍。


## 两种机型的 VXM 回归

在仓库根目录运行以下命令。LPU32 使用单独的构建目录和
`config/ftlpu-lpu32.json`，测试目标相同。

```sh
cmake -S . -B build-vxm-max -DCMAKE_BUILD_TYPE=Release -DFTLPU_HARDWARE_CONFIG=config/ftlpu-max.json
cmake --build build-vxm-max --config Release --target native_vxm_system_test vxm_native_datapath_test vxm_input_buffer_test
ctest --test-dir build-vxm-max -C Release -R 'unit.vxm|subsystem.vxm.native' --output-on-failure
```

整机测试通过 NVX1 编解码、ICU、MEM 与两组镜像链验证三次重复的 BF16 和
FP32 输出，检查逐行数据、归约、相邻 SL 一拍偏移、FP32 双拍、发射掩码与排空。
这些测试覆盖 VXM，不能据此推断整模型性能或 RTL 时序。
