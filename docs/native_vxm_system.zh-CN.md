# 整机原生 VXM 接口

`TspSliceSystem::vxm_unit()` 现在使用每个 superlane 一个 `rtl::VxmTile`
和 `rtl::VxmController`。旧 `VxmLane/VxmSuperlane` 不再执行整机指令。
本地 MEM/SXM 和此前迁移的三拍 MXM 保持原有实现。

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

默认 `resident.output_each=false`，保持原有反馈行为。累加模式只在最后一次输出。
独立向量可设 `resident.output_each=true`，此时必须同时满足 `output=true`、
`accumulate=false`，且不能覆盖 phase。每次迭代都发送结果，只有最后一次返回完成标记。
NVX1 的 flags 位 0、1、2 分别表示 accumulate、output、output_each，仍为每条 25 个字。
FP32 每次仍占低、高两个输出拍。interval 是最小执行间隔，编译器还需按链延迟、
execute-ready 及两侧输入错拍安排实际 MEM 访问。

对应 RTL 控制器的 `command_output_each_i` 传到内部 repeat 控制位 4。单次执行的
`lpu_vxm_slice` 仍将该位固定为 0，控制器和 Tile 的测试不覆盖顶层程序加载。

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

同一 SL、同一 lane、同一函数的 LUT 只有一个读口。C1/C9 等级同时查同一 bank 会抛异常，
调度需将相应输入错拍；不同 lane 或不同函数互不占用这个读口。旧版 128 行 FP16 k/b LUT
不是原生格式，旧初始化接口明确报错。

## MoE 与程序加载

- Expert 模板增加 `vxm_program`，与 `mxm_programs` 和 MEM 队列同步 launch。
  `per_token` 将 resident count 乘以本次 `valid_rows`，适用于任务行数决定的重复/归约。
  不能据此推断普通逐 token FFN 已自动生成完整的新调度。
- 路由权重的 Exp/Reciprocal 使用原生 LUT 和八拍特殊 ALU；其 FP32 加减乘也使用原生位运算模型。
- Combine 使用原生 `Multiply → accumulator Add`，保留跨 expert 的 FP32 累加。
  末次贡献的结果按 FP32 两拍收集，再按目标格式转换为 FP16/BF16，最后写回 MEM。
- Top-K 的候选筛选、expert ID、平分规则和 RCU 提交仍是 MoE 控制扩展，不属于
  `rtl::VxmTile` 原有 local ISA；它不再实例化旧算术 lane，并保留获选原始分数位模式。
- DMA 程序加载使用 `ProgramStorage::NativeVxm`，payload 由 `encode_vxm_program_image`
  生成（NVX1、32 位小端 words）。加载完成之前不执行，start 后才运行。
  带原生 VXM 的路由模板使用 RCU5 描述符，要求 routing ISA 11。

旧 compact VXM 执行、旧 VXM iMEM 镜像、expert 的旧 VXM queue 均显式拒绝。
旧 lane/superlane 与 codec 文件只供历史测试/资料使用；依赖旧整机 VXM 的调度保留为历史参考。
投影、SwiGLU、RMSNorm、Softmax、FFN 和量化 KV Attention 已用原生接口重新调度，见
[兼容说明](native_compatibility.zh-CN.md)。旧字节码不自动翻译。

## 回归范围

默认构建覆盖真实 MEM→VXM 的三种格式与四种特殊函数、FP32 两拍输出、SL 传播、非法 LUT
读口冲突、路由 softmax 权重、FP16/BF16 Combine，以及 1/3/32 行 expert 的原生 MXM/VXM
联合调度、任务复用和完成等待。程序加载测试覆盖 NVX1 从 DDR 到 ICU、start 门控及排空。
这些是 C++ 集成回归；本次没有重新完成整芯片 RTL 差分对拍。
