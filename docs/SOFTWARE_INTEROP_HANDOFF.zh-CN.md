# SOFTWARE ↔ CModel：旧调度描述、原生发射与联合构建交接

核查日期：2026-12-24。CModel `main@d188800` 加本机未提交的分布式 AXI / DDR 改动和本轮兼容改动；SOFTWARE `product/c2c-dma-stage12@05ff535` 加工作树中的既有改动。以下路径分别相对两仓根目录，引用的是磁盘版本。**软件编译器和运行时还不能作为整体构建，也不能把旧二进制直接交给这版 CModel 运行。** 本报告区分可复用的源级类型和真正的机器契约。

## 1. 已经可用的部分

- `include/ftlpu/mem/slice.hpp`、`sxm/fifo_timing.hpp` 分别只包含 `mem/instruction.hpp`、`sxm/config.hpp`。MEM 的三个直接使用处是 `compiler/include/ftlpu/compiler/Dialect/Schedule/Analysis/affine_domains.hpp:5`、`runtime/src/runtime/c2c_weight_pager.cpp:7`、`model_session.cpp:11`。当前 SOFTWARE 无直接包含旧 SXM 头的地方。转发头不会恢复自由 permute 或旧执行器。
- `include/ftlpu/icu/macro_bitstream_decoder.hpp` 中 `isa::EncodedMemIcuWord` 是 `IcuRawImemWord96` 的别名，也是 `InstructionControlUnit::MemIcu::Entry` 的真实类型。三段 32 位原样交给现有控制字 codec，不重写编码。
- `MemArrayModel::bank_writes_drained` 复用 `routing_bank_idle`：等待该 bank 的排队、在途和未完成的控制传输，不把已采样、只等 R1 输出的读响应当成待写；它不表示所有 DMA/Peer 已退休。`TspSliceSystem::set_mem_read_timing` 只在整机程序切换边界许可时同时配置两侧，`MemArrayModel::set_read_timing` 也检查本地空闲。默认仍是 Main；显式 RegisteredR1 在采样后再加一拍。它不会自动改编译器日历。
- `include/ftlpu/c2c/weight_page.hpp` 提供 `WeightPageId / WeightPageSegment / WeightPageRequest`。调度字段沿用本机历史对象 `5e39f37` 的数据契约，物理段、字序和校验仍由现行 `routing/expert_weight_descriptor.hpp` 提供。不恢复另一套 WeightPageService，也不把请求当作已授权的 DMA。
- `src/mxm/accumulator.cpp` 仅为旧构建清单保留翻译单元，包含原生头 `mxm/native_datapath.hpp`；无第二个 accumulator、无旧 ABI。生成配置恢复 `hw::config::kConfigurationFingerprint`（输入 JSON 原始字节 SHA-256）；`hw::config::axi::profile_hash` 仍由解析后的字段生成。前者用于追溯文件，后者用于比较生效配置，不能替代可执行 ISA 版本或互相替换。

## 2. 两个旧 MXM 接口：保留什么、拒绝什么

| SOFTWARE 旧入口 | 本次可复用范围 | 原生边界 |
|---|---|---|
| `mxm/control_slice.hpp` | `MxmControlInstruction` 的逻辑字段、缓冲区、列、ACC 行和流区间检查，IW / IWColumn / Compute / AccumulatorRead / IS 等描述工厂，服务 `affine_domains.hpp:7` | 仅表示调度意图；IS 的形状、旧 FP16、自由选权重 SR 或逐列地址不能据此认定硬件可发射。不提供旧 `MxmControlSlice`，也不将其隐式转换为 `MxmCommandRun`。 |
| `mxm/weight_dequantizer.hpp` | `MxmDequantInstruction::Scale / ScaleBits / scale` 复用 `Bf16`；`mxm_dequant_selector` 显式选原生格式并调用现有编码校验 | 不恢复旧 `MxmWeightDequantizer`。旧 scale 是数据，原生 dequant 指令只选格式及参数 bank。INT8/FP8 必须另行投递参数；不可丢弃 scale，或把它塞进指令。 |

**静默错误的最小例子：** 旧 Direct16 的枚举值 1 在原生 `rtl::WeightFormat` 中是 FP4。确认是 BF16 直通才选原生格式 3，对应三位指令字 6；FP16、直通加参数 bank 1、未知枚举均拒绝。INT8 和 FP8 E4M3Fn 选 bank 1 分别编码为 1、5。它们只是格式选择，不能据此推导权重何时可见。

旧软件按 Load / Compute / Dequant 三种队列发射。现行 `include/ftlpu/mxm/program.hpp` 以单元为粒度装载 NMX2，内含 Compute、Load、Parameter、Dequant、Backend 五种独立流。旧计算中合并的 accumulator 操作要另排 Backend；指令的 start 是实际 launch edge，ICU 提前一拍入队。以 `mxm_backend_offset`、`mxm_first_result_offset` 和当前 profile 为准。原生 Load 字只带 buffer 与 column 标志，不包含任意列号和 SR 基地址。默认 LPU32 量化数据流 0，参数流 1–5，BF16 直通流 6、7。不可把旧 INT8 连续 8 流折算成同拍 8 个原生权重输入。

## 3. SOFTWARE 需接手的修改（未修改 SOFTWARE）

以下缩写：`C` = `compiler/src`，`CH` = `compiler/include/ftlpu/compiler`，`R` = `runtime/src/runtime`，`RH` = `runtime/include/ftlpu/software/runtime`。

### 先修建模入口和目标 ABI

1. `CMakeLists.txt:21–34` 的 `FTLPU_HARDWARE_CONFIG` 默认文件 `config/ftlpu-lpu32-mixed.json` 已不存在。短期显式传入 `config/ftlpu-rtl-lpu32.json`；长期由目标选择器给出真实 profile 并拒绝不支持的 ISA。不能给旧文件名套一份新 JSON。`runtime/CMakeLists.txt:10–14,43–45` 两份列表同时移除已头文件化的 accumulator 源路径后，可退役 CModel 的过渡翻译单元。
2. `CH/Target/lpu_target_model.hpp:85–89,107–108,273`，`C/Target/LPUTargetModel.cpp` 的 `from_json / from_operation / to_attribute / validate / abi_fingerprint / external_read_transfer_cycles`，`RH/target_abi.hpp` 的 `ExecutableHardwareConfig` 与 `lpu_32stream_target_abi` 必须同步。移除旧 WS/IS capability、固定 load streams/cycle、旧宏上下文宽度的硬编码假设；按实际 NMX2 格式、parameter 绑定、MEM Main/R1、SXM 模型、VXM ISA、I/D/Peer 绑定和 DDR 参数版本化。新旧文件须按版本分流，缺字段明确拒绝。
3. `RH/target_abi.hpp:62–79` 和 `R/model_session.cpp::configure_external_transport`：不要用一个 `kMemReadResponseCycles` 覆盖两种读模式。旧 `kC2cDmaSizing.{p,rt,q}` 把程序响应、数据 FIFO 与全局 AXI 事务池绑定；现从 `pins::i_rx_beats`、`hw::config::kDmaFifoDepthVectors`、`Ddr4Config::request_queue_depth` 分别取值，区分 beat、向量、请求，不能把全局请求深度当作单口 outstanding。此配置分别为 128、128、4096。D 口按序接 SR 24–29、18、19，Peer 接 SR 30、31；调用 `AxiProfile::data_sr / peer_sr`，勿按旧 lane 号直推。

### 再修发射、资源日历与执行观察

4. `CH/Dialect/Schedule/Analysis/affine_domains.hpp` 的 `validate_mxm_load_domain / mxm_load_domain_instruction / mxm_compute_domain_instruction` 可继续做逻辑域展开。`C/Dialect/Schedule/Analysis/FfnUp3DLowering.cpp::lowerFfnUpToMacroDomains` 第 173、226、277 行按 `kMxmInt8WeightStreamsPerCycle` 限宽、检查布局和遍历 MEM slice，且假定 load / dequant 同拍。这里必须重新构建量化数据、scale/zero、双缓冲切换和首个 compute 之间的依赖，不能简单把常量补成 8 或 1。
5. `C/Dialect/Command/Transforms/MacroCommandMaterializer.cpp::native_command / make_schedule / emit_domain`，`R/macro_bitstream.cpp::write_template / read_template`，`RH/icu_program.hpp::QueueKind / IcuProgram::emit_mxm_*`，`R/icu_program.cpp::encode_mxm_command / validate_mxm_queue_opcode / queue_location / load_raw_macro_queue / prepare_program_images / load_queue_programs_into_icu`：不要恢复 `IcuInductionTarget::MxmAccumulatorAddress / MxmWeightColumn`、`isa::encode_mxm_instruction` 等旧线码。使用 `MxmProgramImage → encode_mxm_program_image → ProgramStorage::NativeMxm`，经现有 loader 装载；按单元、任务和绝对 launch 时间安排五种 run，分别检查参数复用、load 相位、compute、ACC、SR 可见性。元数据兼容头现在也从历史公共入口 `core/instruction_codec.hpp` 可见，不代表该入口能生成旧 MXM 包。
6. `R/imem_capacity.cpp::macro_context_capacity_for / macro_context_bits_for`、`R/issue_inspector.cpp::canonical_instruction / repeat_instruction`、`RH/common_overlap.hpp::CommonOverlapCalendar` 以及 `R/model_session.cpp` 中对 `mxm_*_iq` 的访问：按真实镜像长度、原生流及实际触发边沿重做检查和统计，移除对三条独立 raw iMEM 的依赖。旧计数器缺失不能记为零。
7. SXM：`MacroCommandMaterializer.cpp` 约 119–122 行、`R/icu_program.cpp::encode_sxm_command / decode_sxm_command` 和 `R/macro_bitstream.cpp` 的模板读写仍涉及旧 `Transpose / permute_map / IcuSxmActiveMacroContextCodec`。按 `sxm/instruction.hpp` 和 `core/instruction_codec.hpp` 的本地转置、FIFO 转置及向量 rotate 重做合法化；此 LPU32 选择 mem-buffered，不能原样解释旧任意置换。不可表达的图要拆分或拒绝。
8. VXM：末尾仍缺三个旧头。`CH/Target/vector32_triangular_solve.hpp::plan_vector32_triangular_solve` 和 `CH/Target/vxm_chain_lowering.hpp::lowerVxmChainOperand / validateVxmChainControls` 依赖 `compact_instruction.hpp`。同步修改 `R/icu_program.cpp::encode_vxm_command`、`R/cmodel_runtime.cpp::initialize_vxm_luts`，改为 `VxmProgram / encode_vxm_program_image / ProgramStorage::NativeVxm`、`initialize_native_vxm_lut`。旧链深和 lane 微操作不可视为原生字。测试 `runtime/tests/runtime/gdn_vector32_solve_test.cpp:2` 的 `VxmSuperlane` 与 `compiled_smollm2_decoder_layer_runtime_test.cpp:10` 的 `makeReferenceVxmSpecialAlu` 分别依赖 `superlane.hpp / special_alu.hpp`；迁移为原生 tile 输入与独立 LUT 数值参考，不能用被测实现本身冒充 golden。不要默认打开实验性列程序。

### 事件、权重与异常语义须联合定约

9. `RH/queue_phase_release.hpp::release_queue_phase` 依赖 `take_phase_fire / event_in_ready / push_event / uses_qctl_event`、旧 MXM location；当前 ICU 有 `configure_queue_completion_events / queue_completion_ready / notify_tagged` 等不同接口。逐一确认 generation、实例计数、消费握手、广播与 phase 释放边沿；不等价时须另定产品契约，不能把通知当成接收成功。
10. `RH/weight_dma_calendar.hpp::from_pager / issue_expert / prove`、`RH/static_weight_port.hpp::reserve / published / retire_handshake` 和 `R/c2c_weight_pager.cpp::transport_ready / ready / observe_tick`：复用页和物理段描述，按实际 SR、端口、bank 和最后一个 tile 的 MEM 提交更新窗口；同一页 DDR 返回、RX credit 和可读不是一个事件。测试 `runtime/tests/runtime/weight_calendar_wire_test.cpp` 本轮直接语法检查，未进入该配置的编译数据库；报错仍来自其依赖的 ICU、ABI 和 overlap 头，不能宣称权重页端到端通过。
11. `R/icu_program.cpp:33–34` 与 `R/model_session.cpp:1129–1141` 读取旧 `ddr4().axi().config()/counters()`；按现行 DDR、分端口 DMA 与程序读取端的统计口径改写。地址范围需由目标显式给出并校验溢出。`R/cmodel_runtime.cpp::step_physical / recover_failed_task` 与 pager 使用 `ProgramLoader::failed / C2cDmaEngine::error / C2cDmaSystem::data_error / begin_task_error_recovery / finish_task_error_recovery`。当前 CModel 没有这套可恢复状态机。需在双方决定异常终止还是新增可恢复协议后再改；不可加恒 false 查询、吞异常、假装恢复或放开下一代任务。

## 4. 验收顺序与证据

**实测状态（同一份 ftlpu-rtl-lpu32 配置）**

| 检查 | 结果 |
|---|---|
| 971 个 SOFTWARE 文件内容清单；343 个候选源码/模板 | 64 个文件直接引用 CModel 头，共 92 处、25 种头。缺失头从 7 种降为 3 种。另有 26 种 hw / isa 标识符末段拼写未检出，仅作线索。 |
| CModel 定向 CTest | 10/10 通过，包括原生 MXM、MEM 双模式与写提交、SXM FIFO、程序加载、分布式 AXI、配置指纹、兼容接口；不代表完整软件回归。 |
| SOFTWARE 官方静态库与真实 affine 头联合探针 | 通过。MEM 地址展开至第 5 行，链接库 SRAM 取值 2；逻辑列 7→8 时缓冲区 0→1，原生 INT8 2 × BF16 0.5 得到 0x3f80；NMX2 选择字往返一致。 |
| 正式目标与扩展诊断 | `ftlpu_compiler ftlpu_software` 构建失败，首先停止于 binary.cpp 引入的 `icu_program.hpp:129`。单独继续编译时，16/17 个运行时编译单元、5 个选定编译器单元及 GDN 测试报错。不是 22 个独立根因。 |

另需迁移 `MacroCommandMaterializer.cpp::induce` 和 `R/issue_inspector.cpp::canonical_instruction` 对私有 `detail::apply_macro_induction` 的依赖。新 Active Context 的地址递推只支持 MEM，不能借此递推旧 MXM 列或 ACC。按队列类型拆开：MEM 按现有上下文和地址范围检查，MXM 按 NMX2 run/Backend 地址步长生成。不能直接导出一个同名函数对所有队列套用。

**下一轮验收**

- 先使目标 JSON、ABI 与编译器资源模型一致，旧镜像按版本拒绝；官方 `ftlpu_cmodel_static`、`ftlpu_software`、`ftlpu_compiler` 均应无额外强制包含地构建成功。
- 再由 SOFTWARE 生成小型 INT8/BF16、FP8、直接 BF16 三例，生产 loader 接入。逐流核对参数、运算、ACC 及首拍消费，检查双缓冲翻转、尾段、类型非法和 bank 冲突。旧 Direct16 误作 FP4、缺少参数、跨版本解释都应有负例。MEM Main/R1 各核对一个有依赖的读写，SXM 与 VXM 按真实配置过数值参考。
- 最后核对按页预取、最后 tile、重复通知、代际隔离、错误传播与恢复；再恢复 SmolLM2 和 GDN 整体用例。未经上述步骤，不对旧软件全图、性能或二进制兼容性作结论。

本次证据保存在本机项目根目录下 `learn/axi_sr_20261213/results/cmodel_sw_interop_20261224/`。入口为该目录的 README，含工具链、脚本、编译参数、原始首错和核查边界。直接依赖见 `headers.csv`，构建路径见 `build_refs.csv`，符号检索见 `symbol_refs.csv`。诊断按批次分开，早期失败不是当前遗留清单。构建输出不随产品源码存放。
