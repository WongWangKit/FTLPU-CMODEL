# NVX2 预集成版本的回归记录

本页仅适用于 CModel `84fcb96` 和 SOFTWARE `d3c1f6b`。当前 NVX3 的构建与迁移方法见[主线集成验证](integration.zh-CN.md)。

本次将 CModel `48b587c` 上的 Fast 时序、分布式 DMA 和 ICU 装载路径，与 `e0a63a7..749ec1c` 的 Full 主机加速实现合并。配套 SOFTWARE [`d3c1f6b`](https://github.com/WongWangKit/FTLPU-SOFTWARE/commit/d3c1f6ba511515fe609373de2af8da18c9712ae6) 包含 `903e9d3` 上的链接器、`89b1255` 的加速运行时和已提交的 H3 编译器更新。[原加速分支的分阶段测量](README.md)沿用各自的旧版本。本页数据来自合并后的运行器。

## 执行入口和兼容范围

- SOFTWARE 的 `resident_stage_pair_runner --package` 在同一 `ModelSession` 内运行给定的程序包。`CModelRuntime::load_impl` 检查目标，直接装载时通过 `load_queue_programs_into_icu` 和镜像写入、封存、启动进入 [InstructionControlUnit](../../include/ftlpu/system/icu.hpp)。定时装载仍由加载器推进。发令须满足共同屏障、各队列时序及资源条件。
- MXM 使用原生 NMX2 队列。`mxms[mxm].issue(q.tick())` 将命令交给 [MXM 核心](../../include/ftlpu/mxm/native_core.hpp)。Full 在 `terms == 16 && outputs == 16` 且主机支持时使用分组单元计算，保留标量路径。MSVC x64 在运行时检查 AVX2，无需全局 `/arch:AVX2`。`FTLPU_SIM_MXM_THREADS` 只调整主机并行度，默认 1。
- MEM、SR、VXM 继续按物理拍传送和消费数据。Full 使用循环缓冲、活动队列和空闲检查减少主机工作。`native_vxm_queue_.tick(vxm.command_ready())` 仍检查 VXM 接收条件。路由合并按目标的 `kLanesPerTile` 处理全部 lane。DDR/C2C 保留 profile 选定的带宽、延迟、信用和背压。
- [TspSliceSystem::enable_fast_timing](../../include/ftlpu/system/tsp_slice_system.hpp) 只能在新设备上启用。Fast 使用事件分发、bank 事件、SR 分段和 MXM 时序模型。Fast 仅供静态程序计时，数值、状态和实际流水验收使用默认 Full。详见 [Fast 适用范围](../fast_timing.zh-CN.md)。
- 本次没有更改默认硬件 JSON。使用者须按相同目标和实验开关重新编译两个仓库。下列已有程序无需改排程。目标不匹配的镜像仍须按目标重新编译，分布式 AXI 还要求编译时 SRAM 深度匹配。NVX2 须显式启用。

## 本次回归

Linux x86-64、GCC 11、Release、BANKED DDR。CModel 扩展 CTest 在 LPU32 详细 DMA 和 MAX FIFO32 两档各通过 74/74。SOFTWARE 运行时在 LPU32 通过所选 35 项 CTest 和 3 条专项命令，在 MAX 通过所选 23 项和 8 条专项命令。Windows x64 MSVC Release 下，MAX 通过 74/74。LPU32 并发构建期间两次遇到 `subsystem.system.side_dispatch` 超时。其余 73 项通过，该项随后在原 30 秒限制下独立连续通过三次。 之后保持原测试参数串行复跑 LPU32 全套，74/74 通过。

在 gpu01 上使用 MAX FIFO32 和 4 个主机线程，`FTLPU_PACKAGE_TRACE=off` 和 `full` 的模型输出和逐包设备边界一致。运行器 SHA-256 为 `73c79db9b3499e8636ad285b77ecb37c97e9c6258126104ed3708dd2df55d77f`。数据均来自冻结的 W8A16 程序，无跨请求持久状态。单次四线程实测 FFN 关闭追踪 / 完整追踪用时 50.88 / 54.68 秒，两层分别为 160.59 / 176.85 秒。主机还有并发任务，耗时只记录本次运行。

| 计算范围 | 含外存拍数 | MXM / VXM / 有效 MAC | 净拍数 | MXM / VXM / 有效 MAC | 纯等页 | 诊断回读 |
| --- | ---: | --- | ---: | --- | ---: | ---: |
| H3 第 0 层 FFN，544 行 | 342682 | 91.0815% / 3.6314% / 89.6099% | 316273 | 98.6869% / 3.9346% / 97.0924% | 6348 | 20716 |
| H3-Image S320，第 0 和 1 个 DiT Block | 2218508 | 28.3967% / 2.8472% / 27.4635% | 872498 | 72.2046% / 7.2397% / 69.8317% | 236188 | 25964 |

按实际流水统计 4 个 MXM Compute 和 16 个 VXM 运算槽。含外存从首装到最终输出就绪，净窗口取设备调用并集并扣除 MXM、VXM 都无运算的等页拍。逻辑 MAC 分母为 `4 × 102400 × 窗口拍数`。末次诊断回读单列。两例的含外存窗口分别为 `[0, 342682)` 和 `[0, 2218508)`。

- FFN 为 14896 行样本的最后一个独立请求，官方权重量化，合成 BF16 输入，输入输出均为 `[544, 5376]`，中间宽度 14336。核对 229 个物理绑定，输出与原生顺序参考逐位一致。单线程与四线程的实际 ICU 和流水文件也逐字节一致。输出 SHA-256 为 `a743ffd3760fcc37c70e5feb511e8dbfff9eef77a37ac084d1ea4d0bb0b7e090`。
- H3-Image 使用原第 0 步两层的 12 个顺序包，校验清单 752 项。每层含调制、Attention、残差、调制、FFN 和残差。层间通过设备 DDR 传递实际输出。BF16 `[320, 5376]` 末输出 SHA-256 为 `c5f96f3f9b128d6fef318d14434aa5d2a241ea86e2322b2b1aeb2c82bf7631d7`。12 个包各自匹配冻结参考。未覆盖其余层、完整采样和解码。
- 同一运行器用 `--stats-json` 另跑 Full 和 Fast，FFN 以及连续 12 包的每段设备计数相同。Full 提供输出，Fast 仅核对统计。
- 在 Windows 用合并后的 SOFTWARE 编译器读取 544 行旧 Plan。独立 Tensor 和 Stream 重放对齐 22290 条操作，6 个损坏输入均被拒绝。与旧包比较时，测试脚本的二进制同一性断言失败。新物理图增加了列视图等描述，设备镜像从 1943709 降到 1853313 字节。用上面的运行器重跑原包和重编包时，都用第 23 号请求的 229 份实际输入，其中 17 个激活字覆盖原序列从第 14352 行起的 544 行，末字补零 64 列。
- 重编包 SHA-256 为 `56550a66486e754dae528e039d1634b424916593e9281cb93e832fb2ace126ca`。两次实际链接镜像编码不同，四个 NMX2 的宏数从 11475 变为 5186。用 [program.hpp](../../include/ftlpu/mxm/program.hpp) 的 `decode_mxm_program_image` 解码，对每条宏按 `mxm_issue_count` 展开，比较单元、队列、`mxm_issue_edge` 和 `mxm_run_word`。3235950 次发令逐项一致，输出及 94412 行实际流水文件逐字节一致，流水 SHA-256 为 `2487bf0167454785ff07d6d9f121f79ae4670ecb9e33de9c18bf107947dd059e`。
- 与旧加速分支分开比较。旧版 FFN 544 行的净窗口同为 316273 拍，含外存为 343248 拍，纯等页 6914 拍，诊断回读 20195 拍。合并后保留 SOFTWARE 主线的 DMA 分段放行和回读路由。105 页的计划一致，首次实际起传差异为绑定 20 从 22562 提前至 22536。输出未变，实际链接镜像及完整流水发生变化。不能将跨运行时版本的周期变化归因于主机 SIMD。

## 复现

在两个仓库的父目录用 Bash 运行。把 `package` 和 `launch` 设为已有的 FFN 模型包与请求输入清单的绝对路径。使用全新构建目录。LPU32 配置改用 `ftlpu-lpu32.json`、`FTLPU_DETAILED_DMA=ON` 并关闭下面所有 `FTLPU_EXPERIMENTAL_*`。模型包和权重见[冻结样本说明](../../tools/simbench/README.md)，不随源码发布。

```bash
set -eu
ulimit -s 65536
cm="$PWD/FTLPU-CMODEL"
sw="$PWD/FTLPU-SOFTWARE"
opts=(-G Ninja -DCMAKE_BUILD_TYPE=Release -DFTLPU_DDR_TIMING=BANKED
      -DFTLPU_HARDWARE_CONFIG="$cm/config/ftlpu-max-fifo32.json"
      -DFTLPU_EXPERIMENTAL_VXM_COLUMNS=ON -DFTLPU_EXPERIMENTAL_VXM_ALL_SPECIAL=ON
      -DFTLPU_DETAILED_DMA=OFF)
cmake -S "$cm" -B check-cm "${opts[@]}" -DFTLPU_BUILD_EXTENDED_TESTS=ON
cmake --build check-cm --parallel 4
ctest --test-dir check-cm --output-on-failure
cmake -S "$sw" -B check-sw "${opts[@]}" -DFTLPU_CMODEL_DIR="$cm" \
  -DFTLPU_BUILD_COMPILER=OFF -DFTLPU_EXPERIMENTAL_PAGE_HOLD=ON \
  -DFTLPU_EXPERIMENTAL_VXM_FP32_IO=ON
cmake --build check-sw --parallel 4 --target resident_stage_pair_runner
runner="$PWD/check-sw/runtime/resident_stage_pair_runner"
export FTLPU_SIM_MXM_THREADS=4 FTLPU_PACKAGE_TIMING=1
export FTLPU_FILE_RUNNER_SXM_ARCHITECTURE=fifo FTLPU_WEIGHT_DDR_LAYOUT=AUTO
for trace in off full; do
  FTLPU_PACKAGE_TRACE="$trace" "$runner" --package "$package" "$launch" "check-$trace"
done
cmp check-off/output0.bin check-full/output0.bin
sha256sum check-full/{output0.bin,runtime.pipeline.csv,task0/actual.runtime.ftlpu}
```

FFN 对照使用编号 23 的请求，从行 14352 开始，实际激活来自该请求的输入清单。两层回归在同一个 `--package` 后按 `chain.json` 顺序提供 12 组程序包、清单和独立目录。计数对照另加 `--sim-mode full` 或 `--sim-mode fast` 及 `--stats-json PATH`，逐包核对。详细流水单独运行并省略 `--stats-json`。本次没有执行 RTL 对拍、综合或全模型加速比复测。
