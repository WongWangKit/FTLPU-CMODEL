# DMA 和 DDR 迁移验收记录

2026-12-27 · 本地 `codex/dma-hz-port` · CModel 主线 `e0a63a7` · 功能来源 `dma_hz@79b7838` · SOFTWARE 主线 `dd48a4f`

代码和测试对应 CModel `4e2ff52`、SOFTWARE `66b5fa3`。两仓库各自从主线向前提交，按功能迁入。旧工作树、硬件 JSON 和默认开关保持原样。原始对照见[迁移计划](dma_hz_migration_plan.zh-CN.md)，接线、时序、调用示例和接口限制见[功能参考](distributed_axi.zh-CN.md)。

## 入口、选择和兼容性

| 本地提交 | 变更及评审入口 | 调用方影响 |
|---|---|---|
| `5024cf1` | [配置生成器](../cmake/FTLPUHardwareConfig.cmake) 和 [AxiProfile](../include/ftlpu/c2c/axi_profile.hpp) 从现有配置生成接线和约束。[原测试](../tests/subsystem/c2c/dma_ddr4_test.cpp) 分开断言 FLAT 和 BANKED。 | 32 B 写、每拍 4 B 的夹具中，BANKED 先开行，数据在第 5–12 次 tick 服务，单笔 B 在第 13 次 tick 可见。FLAT 夹具显式指定其时序。 |
| `dbe72f8` | 现有 [Ddr4Model](../include/ftlpu/c2c/ddr4.hpp) 及 [Bank 时序](../include/ftlpu/c2c/ddr_bank_timing.hpp) 承接完整突发。复用开行、刷新、换向、距离和通道额度。 | 原单向量方法仍在。新接口在第一次 AR/AW 前整笔检查，D 和 I 共用仲裁和带宽。读从地址 224 起跨两个条带只发一次 AR，从 4064 起跨页则由 DMA 拆成两次。 |
| `2bfa210` | [DMA 入口](../include/ftlpu/c2c/dma.hpp) → [详细引擎](../include/ftlpu/c2c/dma_axi.hpp) → [片上系统](../include/ftlpu/system/c2c_dma_system.hpp)。[ICU](../include/ftlpu/system/icu.hpp) 与 [窗口](../include/ftlpu/c2c/native_window.hpp) 在队列写入前验证归属。 | 详细模式下 D6/7 使用 SR18/19，P0/1 使用 SR30/31。普通 RX 与窗口同口混用提前拒绝。Peer 同步 TX 缺少相应 MEM 读取端口，明确拒绝。索引从真实 DDR 取小端 u32，旧 raw 包拒绝索引和非零 station。 |
| `00aae04` | [ProgramLoader](../include/ftlpu/system/program_loader.hpp) → [四链装载](../include/ftlpu/system/program_loader_axi.hpp)，按队列分链，对齐物理读，区分镜像提交、前端就绪和程序启动。 | 详细模式检查传输 ABI 和队列容量。4093 起始的 1920 B 镜像，物理传输 1952 B。跨模式程序、计划和调度需在匹配模式重新生成。 |
| `4a75cac`、`b80f48c` | [专家预取](../include/ftlpu/routing/expert_weight_loader.hpp)、[整机测试](../tests/subsystem/c2c/distributed_axi_test.cpp)、[测试注册](../CMakeLists.txt)。 | 基线仍注册 `dma_ddr4` 和 `ddr_bank_timing`。详细模式改跑 `axi.burst`、`axi.native_window`、`axi.distributed`，两种模式都跑种子重放、装载器、双芯片和分页。 |

**保持硬件边界。** 详细模式需同时打开 `FTLPU_DETAILED_DMA=ON` 和 `FTLPU_DDR_TIMING=BANKED`。两份 LPU32 分别保留每 Bank 2048/8192 行，500 MHz、51.2 GB/s、256 项、FIFO16。每个物理拍只有一次 DDR tick。没有采用来源的 704 GB/s、额外 FIFO 和 SRAM，也未移入模型级计算。MAX 继续走原端点和宽向量分片。实际 RTL 信号等价、其他配置组合、全模型及全仓测试不在此记录的结论内。

## CModel 实测

Windows x64，VS 2022 MSVC 19.44、CMake、Ninja、Release。下面按构建目录名列出独立 CTest 结果，相同测试在不同配置分别计数。每个目录的 `CMakeCache.txt` 可复核目标和开关。

| 目录 | 目标与选择 | 通过项次 |
|---|---|---:|
| `c0`、`c1` | rtl-lpu32、lpu32，FLAT，OFF | 各 8/8 |
| `c2`、`cb` | rtl-lpu32、lpu32，BANKED，OFF | 各 8/8 |
| `cr`、`cd` | rtl-lpu32、lpu32，BANKED，ON | 各 9/9 |
| `cm`、`cf` | max AUTO、max-fifo32 BANKED，OFF，仅 DDR 与 DMA 时序 | 各 2/2 |
| `ch` | lpu32 BANKED，ON，另开实验 NVX2，仅列程序、列数据通路、分布式 AXI | 3/3 |
| `cd` 增补 | ICU 屏障、队列控制、Macro、MEM、SXM、拓扑、宽传输编解码及配置 | 13/13 |
| `cm`、`cb` 增补 | MAX 与 LPU32 基线的宽传输编解码及 ICU 配置 | 各 2/2 |

共 74/74 项次。增补结果见 `*-auxiliary.log`。其中[配置测试](../tests/subsystem/system/icu_configuration_test.cmake)对两个输入分别核验文件指纹，再比较全部解析字段及传输 ABI。省略默认字段不改变实际配置。[宽传输测试](../tests/unit/core/wide_transport_codec_test.cpp)按配置核对信用回程，在详细模式逐拍发同口地址，使用独立理想夹具检查序列化。真实 BANKED 时序由上表对应专项验证。

- 原主线两份 LPU32 在 BANKED 下的首次写入失败已消除。MAX 单独的峰值夹具仍为 1200 B/拍。两侧各 8 路搬运 2,457,600 B，FIFO16 用 4487 拍，FIFO32 用 2661 拍，与迁移前一致。
- 另将同一份独立夹具分别链接到 `e0a63a7` 与本分支 OFF 的 LPU32 头文件。两侧共 16 个端口，每口 64 个向量，从 `4064 + 65536 × 端口号` 连续传输，每逢 `(拍号 + 端口号) % 7 == 0` 停一次端点收发。每轮实传 32,768 B，核对全部字节、每个端点的收发拍、DDR Grant 字段和排空时刻。下列 8 组迁移前后的完整日志逐字节一致。本机夹具和 `before.log`、`after.log` 在 SOFTWARE 主工作区 `out/dma27/comparison-e0a63a7/`。

| 基线时序 | 读，抖动 0 / 10 拍 | 写，抖动 0 / 10 拍 |
|---|---:|---:|
| FLAT | 403 / 430 | 361 / 370 |
| BANKED | 379 / 388 | 1736 / 1744 |

表内为至完全排空的拍数。对照夹具使用默认种子，分别设置读、写延迟的抖动上界。以下场景使用详细模式。

- [同口错页反例](../tests/subsystem/c2c/native_window_test.cpp) 覆盖双向插队、残留 RX、已排队的原始指令、无数据超时、受保护的 RX、无关写错误回收信用，以及先提交后有序退休。先发普通 Load 再发同口窗口时，第二次准入即失败，普通数据仍可正确取回。
- [突发测试](../tests/subsystem/c2c/axi_burst_test.cpp) 验证原子准入、跨条带、读写响应、FIFO 拆分、20 口同预算。整机用例另验证索引元数据 AR/R 独立背压、越界与地址溢出、D6 → SR18 在 HOLD 时装页并恢复、I+D 并发、Peer 暂存和回程信用。混合用例中 I 与 D 同拍服务 8 次，D6 装页恢复夹具用 66 个物理拍。
- LPU32 详细模式的窗口轨迹中，16 个 D 口各有 128 个唯一地址，共 128 笔突发、2048 次服务、65,536 B，每通道 1024 次，单拍至多 4 个完整向量。DDR 服务在拍号 39–754，窗口首次发射为 90，末次发射最晚为 756，最后 tile 提交和退休最晚为 767。**DDR 最后服务后还有 13 拍才完成 MEM 提交**。不同带宽和队列的来源轨迹只作契约对照。

## 复现

在 CModel 根目录的 VS 开发者 PowerShell 下运行。旧模式把 `$detailed` 改为 `OFF`，按表选择目标和时序。MAX 只取下列宽向量适用的两个测试。实验 NVX2 单独配置并指定对应目标。

~~~powershell
$profile = 'lpu32'
$mode = 'BANKED'
$detailed = 'ON'
$b = "out/reg-$profile-$mode-$detailed"
cmake -S . -B $b -G Ninja -DCMAKE_BUILD_TYPE=Release -DFTLPU_BUILD_EXTENDED_TESTS=ON `
  "-DFTLPU_HARDWARE_CONFIG=$PWD/config/ftlpu-$profile.json" `
  "-DFTLPU_DDR_TIMING=$mode" "-DFTLPU_DETAILED_DMA=$detailed"
if ($LASTEXITCODE) { throw 'configure' }
$targets = @('program_loader_test','c2c_test','dma_timing_test','prefill_weight_streams_test','icu_c2c_packet_codec_test')
if ($profile -like 'max*') { $targets = @('ddr_bank_timing_test','dma_timing_test') }
elseif ($detailed -eq 'ON') { $targets += @('axi_burst_test','native_window_test','distributed_axi_test') }
else { $targets += @('c2c_dma_ddr4_test','ddr_bank_timing_test') }
cmake --build $b --parallel 2 --target @targets
if ($LASTEXITCODE) { throw 'build' }
$rx = '^(subsystem[.](axi[.](burst|native_window|distributed)|program[.](loader|configuration)|c2c[.](dual_chip|dma_ddr4|dma_timing|ddr_bank_timing))|kernel[.]prefill_weight_streams|unit[.]icu[.]c2c_packet_codec)$'
if ($profile -like 'max*') { $rx = '^subsystem[.]c2c[.](ddr_bank_timing|dma_timing)$' }
ctest --test-dir $b -C Release -R $rx --no-tests=error -V --timeout 1200
if ($LASTEXITCODE) { throw 'test' }
if ($detailed -eq 'ON') { & "$b/distributed_axi_test.exe" "$PWD/$b/trace.csv" }
if ($profile -eq 'lpu32' -and $detailed -eq 'ON') {
    $more = @('icu_barrier_test','icu_common_barrier_test','icu_queue_control_test','icu_repeat_2d_test','icu_macro_schedule_test','icu_raw_macro_decoder_test','icu_mem_stream_nd_test','icu_mem_slice_program_test','icu_mem_write_read_2d_test','icu_sxm_tile_program_test','stream_topology_test','wide_transport_codec_test')
    cmake --build $b --parallel 2 --target @more
    ctest --test-dir $b -C Release --no-tests=error -R '^(unit[.](core[.]wide_transport_codec|icu[.](barrier|common_barrier|queue_control|repeat_2d|macro_schedule|raw_macro_decoder|mem_stream_nd|mem_slice_program|mem_write_read_2d|sxm_tile_program))|subsystem[.](topology[.]stream|icu[.]configuration))$'
}
~~~

本机证据在 SOFTWARE 主工作区 `out/dma27/`。按目录名查看 `*-final.log`、`*-verified.log`，其中 `cb` 用 `cb-first.log`。详细轨迹见 `cd/trace.log`、`cd/trace.csv`、`cd/trace.csv.sr.csv`、`cd/trace.csv.ddr.csv`。构建、旧轮排障日志及二进制文件不纳入版本库。配套 SOFTWARE 的 `docs/detailed_dma.zh-CN.md` 记录重放、程序装载、分页、模型小图及数值验收。
