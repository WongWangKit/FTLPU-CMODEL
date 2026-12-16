# 四个 FU 的指令前端

编译器与加载器根据机型 JSON 选择执行入口。表中列出整机接受的指令与镜像格式。

| FU | 程序与入口 | 每拍送往执行部件的内容 |
| --- | --- | --- |
| MXM | `MxmProgram` → `encode_mxm_program_image` → `ProgramStorage::NativeMxm`，队列类型为 `IcuMacroQueueKind::Mxm`，模式为 `Macro` | `MxmProgramQueue` 从驻留 macro 字读取描述符并分配到对应流的 active context。到期的 context 生成 Compute、Load、Parameter、Dequant 或 Backend 的一个 native 操作。各流独立，每流每拍最多一条。 |
| MEM | `encode_mem_macro_image` 生成 packed Macro v1，或者由 `enqueue_mem_macro` 在启动前组装；程序装载器使用 `Imem / Mem / Macro` | bitstream decoder → 已译码描述符缓冲（DDB）→ 256-bit active context → native MEM 操作。context 推进时间、地址与计数。传输同步使用独立的 native 程序模式。 |
| SXM | `enqueue_sxm_transpose`、`enqueue_sxm_permute` 或相应 native i-MEM 镜像 | T/P 队列分别执行 `LocalTranspose` 和 `VectorRotate`，`fifo` 配置的 T 队列还支持 `FifoTranspose` 和 packed Macro v1。每条 native 指令占一个 96-bit 字。P 的 shift 逐条指定，输出时刻按 [MUX 流水级数](sxm_scheduling_contract.md) 计算。 |
| VXM | `ProgramStorage::NativeVxm`、`IcuMacroQueueKind::Vxm`、`IcuQueueMode::Native`，程序为 `NVX1` | resident controller 接收 native 配置。count/interval 属于该配置的执行语义。专用 Top-K 直发单条 native 操作。 |

## MXM 与 MEM 的建模精度

MXM 的 `NMX2` 描述符用两个 32-bit 字保存流、原生模板、任务绑定标志和首次 launch 拍。count、interval 和有符号地址步长各按需增加一个字，每条共 2–5 字。装入时校验时序冲突和每流的 context 容量；程序启动后，描述符在进入 context 时读一次。后续重复只更新 context。对 launch 拍 `T`，前端在 `T-1` 拍向 MXM 对应的硬件指令队列 enqueue。五流可并行，Backend 可在交错的两个 context 间切换。

MXM 建模到 macro 准入、每拍 native enqueue/launch 和 FU 流水。当前假定同拍到期的不同流都能读出描述符，未模拟共享取指总线、变长字取数带宽或 DDB 延迟。MEM 沿用原有物理 decoder 的取数、预填充、DDB 和 context credit 模型。统计取指带宽时需要分别看这两个前端。

MEM 的 `with_delay3()` 控制一条原生指令从一个 SL 传到下一个 SL 的三拍间隔。该标志保存在 macro 的原生模板中。普通单次 MEM 访问、NOP、事件与 C2C 同步搬运仍可在 native 模式执行。一个队列的一份程序选择一种编码模式。`push_mem_write_read_2d` 是宿主排程助手，配对读写在启动前生成 MEM macro 描述符。

## 加载器与 MoE

| 程序 | `ProgramStorage` | `IcuMacroQueueKind` | `IcuQueueMode` |
|---|---|---|---|
| MXM 五流 NMX2 | NativeMxm | Mxm | Macro |
| VXM 驻留 NVX1 | NativeVxm | Vxm | Native |
| MEM | Imem | Mem | Native 或 Macro |
| SXM 局部或整矩阵转置 | Imem | SxmTranspose | Native，`fifo` 还支持 Macro |
| SXM 向量旋转 | Imem | SxmPermute | Native |

MXM 的目标是专用程序存储，`queue_index` 必须匹配 `MxmProgram::unit`。VXM 驻留程序的队列编号为 0。
专家模板通过 `mxm_programs` 和 `vxm_program` 绑定算术程序。含 MXM 的模板使用 RCU6，只有 VXM 时使用 RCU5。
VXM 的输出连线固定，保留字段必须为零。专家任务的物理队列列表支持 MEM 和 SXM T/P，任务地址绑定仅用于 MEM。

MEM 的 `enqueue_mem_stream_nd` 与 `enqueue_mem_slice_program` 在宿主端生成二维 Macro v1 描述符。
三维排程按外层拆分，发射前按起拍排序，统一经过物理 i-MEM、DDB 和 active context。
调用 `prime_raw_macro_frontends()` 可同时预填充 MEM 和 SXM 转置的 Macro 队列。

## 联合验证

- `subsystem.program.loader` 从 DDR 读入程序并校验 MEM → SXM → MEM 的转置结果、算术镜像与任务排空。
- `unit.icu.raw_macro_decoder` 按目标 SRAM 深度校验位宽，`unit.icu.macro_schedule` 覆盖解码时刻、容量和冲突。
- `unit.icu.mem_stream_nd` 与 `unit.icu.mem_slice_program` 从整机 ICU 入口验证每拍读写。
- [算子与联合回归](native_compatibility.zh-CN.md) 和 [SXM 两种配置回归](sxm_mem_regression.md) 提供构建命令。
