# 四个 FU 的指令前端

适用于基线 `824912d`（含远端 main `4c5fd40`）之后的本次改动。设备不再识别 FU 三维循环指令。以下区分设备执行的格式、宿主生成镜像的 API，以及 FU 自身的重复执行能力。

| FU | 程序与入口 | 每拍送往执行部件的内容 |
| --- | --- | --- |
| MXM | `MxmProgram` → `encode_mxm_program_image` → `ProgramStorage::NativeMxm`，模式为 `Macro` | `MxmProgramQueue` 从驻留 macro 字读取描述符并分配到对应流的 active context。到期的 context 生成 Compute、Load、Parameter、Dequant 或 Backend 的一个 native 操作。各流独立，每流每拍最多一条。 |
| MEM | `encode_mem_macro_image` 生成 packed Macro v1，或者由 `enqueue_mem_macro` 在启动前组装；程序装载器使用 `Imem / Mem / Macro` | 原 bitstream decoder → 已译码描述符缓冲（DDB）→ 256-bit active context → native MEM 操作。context 推进时间、地址与计数。传输同步使用独立的 native 程序模式。 |
| SXM | `enqueue_sxm_transpose`、`enqueue_sxm_permute` 或相应 native i-MEM 镜像 | T/P 两条队列各自取一条 native 指令。常用连续流和保留 lane 的 tile 置换可用一个 96-bit 字，任意置换使用完整操作数。每一拍要执行的置换由程序给出。 |
| VXM | `ProgramStorage::NativeVxm`、`IcuQueueMode::Native`，程序为 `NVX1` | resident controller 接收 native 配置。count/interval 属于该配置的执行语义。专用 Top-K 直发单条 native 操作。 |

## MXM 与 MEM 的建模精度

MXM 的 `NMX2` 描述符用两个 32-bit 字保存流、原生模板、任务绑定标志和首次 launch 拍。count、interval 和有符号地址步长各按需增加一个字，每条共 2–5 字。装入时校验时序冲突和每流的 context 容量；程序启动后，描述符在进入 context 时读一次。后续重复只更新 context。对 launch 拍 `T`，前端在 `T-1` 拍向 MXM 对应的硬件指令队列 enqueue。五流可并行，Backend 可在交错的两个 context 间切换。

MXM 建模到 macro 准入、每拍 native enqueue/launch 和 FU 流水。当前假定同拍到期的不同流都能读出描述符，未模拟共享取指总线、变长字取数带宽或 DDB 延迟。MEM 沿用原有物理 decoder 的取数、预填充、DDB 和 context credit 模型。统计取指带宽时需要分别看这两个前端。

MEM 的 `with_delay3()` 控制一条原生指令从一个 SL 传到下一个 SL 的三拍间隔。该标志保存在 macro 的原生模板中。普通单次 MEM 访问、NOP、事件与 C2C 同步搬运仍可在 native 模式执行。一个队列的一份程序选择一种编码模式。`push_mem_write_read_2d` 是宿主排程助手，配对读写在启动前生成 MEM macro 描述符。

## 编译器与 runtime 迁移

1. MXM 发射器按五流构造描述符，重新生成 `NMX2`，将 runtime 的 queue mode 改为 `Macro`。独立 `NMX1` 和历史 Load/Compute/Dequant 三队列镜像会被拒绝。包含新 MXM 的 expert 模板写为 `RCU6`。历史 routing 容器中已有的语义 run 可由兼容读取器转到同一执行前端。
2. MEM 把循环读写改为 packed macro，保留原地址步长、起拍、SL 传播拍数。原 FU 长短包及专用的配对读写包在 raw 队列中均非法。SXM 将每次 T/P 操作的实际源、目的和置换写进 native 程序。VXM 使用原生驻留程序。
3. SOFTWARE 先重生成已有的双 K 累加程序，并在 runtime 联合提交 MEM macro 和 MXM 镜像。验收时检查两个 K 块各自的贡献、Backend 累加地址和 MEM 写回。此变更的验证范围是 CModel；官方 Qwen 专家 Gate 的重新编译和数值比较需要在 SOFTWARE 适配后进行。

## 回归入口

本次在 Windows MSVC、Ninja Release、`config/ftlpu-rtl-lpu32.json` 下运行全部 82 项 CTest，82 项通过。启用了 legacy、extended 和 full-shape，未进行 RTL 联合仿真或 SOFTWARE 端到端验收。

在已初始化编译器环境的终端运行以下命令。Windows MSVC 构建可额外设置 `-DCMAKE_CXX_FLAGS="/bigobj /EHsc"`。

```sh
cmake -S . -B build-fu -G Ninja -DCMAKE_BUILD_TYPE=Release -DFTLPU_BUILD_LEGACY_TARGETS=ON -DFTLPU_BUILD_EXTENDED_TESTS=ON -DFTLPU_BUILD_FULL_SHAPE_TESTS=ON
cmake --build build-fu
ctest --test-dir build-fu --output-on-failure
```

- `subsystem.mxm.native` 检查交错 context 的有符号地址步长、每条 macro 的解码次数、五流时序以及 1、3、32 token 的任务执行。
- `subsystem.program.loader` 联合装载 MEM/MXM 镜像，覆盖模式、旧包、队列和长度检查。
- `subsystem.sxm.mem_transpose` 检查连续矩阵、两种方向、逐拍 T/P 发射、数值和完整排空；`subsystem.vxm.native` 覆盖驻留 VXM。
- 仅验证已删除编码本身的旧用例随 codec 退役。数值、时序、DMA、MoE 和 full-shape 用例继续走当前路径。启用 legacy 测试时，软件参考调度器仍可验证历史多维排程，其描述符不能送入物理 FU 队列。
