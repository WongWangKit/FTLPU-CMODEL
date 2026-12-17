# Excel 三档硬件配置

> 下表是旧规划值，不是当前默认参数。默认构建以[分布式 AXI](distributed_axi.zh-CN.md)为准。

来源：工作区 `LPU参数配置.xlsx`，`三档参数对照` 工作表 C、D、E 列的三档参数。
下表保留仓库中三档配置的工作簿规划值。RTL、FPGA 和整层模型尚需分别验收。

| 参数 | LPU64 cloud | LPU32 edge | LPU16 decode |
|---|---:|---:|---:|
| tiles / lanes | 8 / 64 | 4 / 32 | 2 / 16 |
| 每侧物理 MXM | 2 | 1 | 1 |
| MXM 阵列 | 64×64 | 32×32 | 16×16 |
| 每 MXM ACC contexts / KiB | 4 / 64 | 4 / 16 | 4 / 4 |
| VXM ALUs（规划） | 32 | 16 | 16 |
| VXM ALUs（CModel） | 16 | 16 | 16 |
| 每侧 slices / 每组 slices | 52 / 4 | 52 / 4 | 52 / 4 |
| banks / rows | 2 / 2048 | 2 / 2048 | 2 / 1024 |
| 总 MEM MiB | 26 | 13 | 3.25 |
| 时钟 MHz | 1000 | 500 | 200 |
| SR 编码 stream 数 | 64 | 64 | 64 |
| 每侧 RX 通道 / beat bytes | 8 / 32 | 8 / 32 | 8 / 16 |
| 单 LPU 外存预算 GB/s | 1200 | 68.264 | 25.6 |
| RX 上限 GB/s | 512 | 256 | 51.2 |
| 效率 | 80% | 80% | 80% |
| 估算有效上限 GB/s | 409.6 | 54.6112 | 20.48 |
| 读 / 写基础延时 cycles | 100 / 100 | 50 / 50 | 30 / 30 |
| outstanding 上限 | 512 | 128 | 64 |

## 文件与字段语义

- `config/ftlpu-lpu64-cloud.json`
- `config/ftlpu-lpu32-edge.json`
- `config/ftlpu-lpu16-decode.json`：使用表中 FPGA 档参数试验 decode，未另行提高频率或放大 SRAM。

三档共用 [四个模块的实现](hardware_configuration.zh-CN.md#四个模块的实现)。
生成脚本沿用基准配置的 `vxm.alus = 16` 和 `throughput.vxm_fma_enabled = 0`。
Cloud 档规划的 32 列仍可在 `planning.workbook_rows["25"].value` 中查看。

新增 `mxm.instances_per_hemisphere` 控制 CModel 实际 MXM 数组和 ICU 数量；
省略时保留原来的每侧两个物理实例。`throughput.mxms_per_hemisphere`
仍表示本程序启用数量，不得超过物理实例数。

外存 `ddr_peak_bandwidth_mbytes_per_second` 使用
`min(单 LPU 带宽预算, RX 入口)`，再通过效率字段施加表中的 80%，
从而与表中第 56 行一致。存储器原始峰值、容量、类型均保留在 `planning.workbook_rows`。
这些规划字段不自动实现内存容量限制或控制器协议。
表中没有给延时抖动，三档设为零；基础延时保留 ns 到周期的换算。

布局种子使用 `attention_mask_base_row = rows_per_bank - 256`、
`matmul_result_base_row = min(1600, rows_per_bank/2)`，避免直接沿用越界地址。
这不是完整的张量生命周期分配，也不保证整个模型能放下。

ICU 仍为每个 slice bank 一个队列、每队列一个活动指令、IQ 深度 16；
这些值目前与表一致但仍是实现常量。FPGA 的 iMEM 分段装载尚未实现。

## 生成与构建

生成脚本只读取 Excel，依赖 `openpyxl`，不修改工作簿。公式必须具有缓存值。

```powershell
python tools/generate_workbook_profiles.py ../LPU参数配置.xlsx
cmake -S . -B build-lpu16-decode -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_TRY_COMPILE_CONFIGURATION=Release -DFTLPU_HARDWARE_CONFIG="$PWD/config/ftlpu-lpu16-decode.json"
cmake --build build-lpu16-decode --target hardware_profile_test geometry_encoding_test wide_transport_codec_test vector_roundtrip_test sxm_fifo_transpose_test --parallel 2
ctest --test-dir build-lpu16-decode -R '^(integration.hardware_profile|unit.core.geometry_encoding|unit.core.wide_transport_codec|unit.mem.vector_roundtrip|unit.sxm.fifo_transpose)$' --output-on-failure
```

机型的 SXM 选择字段为 `sxm.transpose_architecture`，两种实现的执行约定见 [SXM 时序](sxm_scheduling_contract.md)。
