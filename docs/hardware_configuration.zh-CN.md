# JSON 硬件配置指南

FTLPU-CMODEL 与 FTLPU-SOFTWARE 使用同一份 JSON 描述物理硬件 target。两个工程在
CMake 配置阶段读取它并生成编译期常量，Software 编译器也可以通过命令行读取同一文件。

## 默认配置和 JSON 格式

CModel 默认使用 [ftlpu-rtl-lpu32.json](../config/ftlpu-rtl-lpu32.json)。使用 `FTLPU_HARDWARE_CONFIG` 可选择其他配置。

### 四个模块的实现

每份机型 JSON 都能独立使用。`target` 记录整机与独立端口入口。
四个顶层模块各自包含实现类 `implementation`、头文件 `header`、存储结构、数据通路和时序。

| 模块 | 实现 | 查阅位置 |
| --- | --- | --- |
| SXM | `ftlpu::SxmSlice` | `transpose_architecture` 选择整矩阵转置方式。`transpose` 并列描述两种实现，`rotate` 给出 2 选 1 MUX 的延迟公式。 |
| MEM | `ftlpu::MemArrayModel::Bank` | `executable_opcodes` 包含对角读写和 Gather，`moe` 描述路由取址。Scatter 目前仅支持编解码。 |
| MXM | `ftlpu::rtl::MxmCore` | `weight_ingress` 给出权重与参数的 SR 编号、参数双缓冲和 Scale/Zero 槽位。`backend` 给出 FP32 累加器的分 Bank 和原位写回时序。 |
| VXM | `ftlpu::rtl::VxmTile` | `basic_cycles`、`multiply_cycles`、`special_cycles` 给出运算拍数，`lut` 描述定点表位宽和 Log 精度。Log 计算结果按八拍时序输出，内部各拍寄存器尚未建模。 |

CMake 直接读取所选 JSON，校验实现名、固定时序和指令约束，将编译期常量写入 `hardware_config.hpp`。
现行实现要求使能 MXM 本地反量化和权重激活重叠，关闭 VXM FMA。
配置 MXM 的入口参数时使用 `mxm.weight_ingress`。
三份 RTL 配置由 `scripts/generate_rtl_profiles.py` 从对应的 `config/mem-profiles/` 机型生成。
运行 `python scripts/generate_rtl_profiles.py --check` 可只检查差异。

以下为基础结构示意，完整字段以配置文件为准。

```json
{
  "schema_version": 2,
  "target": {
    "name": "ftlpu-rtl-lpu32"
  },
  "topology": {
    "hemispheres": 2,
    "tiles_per_slice": 4,
    "lanes_per_tile": 8
  },
  "sxm": {
    "implementation": "ftlpu::SxmSlice",
    "transpose_architecture": "mem-buffered",
    "transpose_storage": "shift_register",
    "transpose_arrays_per_superlane": 1,
    "rotate_mux_inputs": 2,
    "rotate_mux_levels_per_cycle": 1
  },
  "mem": {
    "implementation": "ftlpu::MemArrayModel::Bank",
    "slices_per_hemisphere": 52,
    "banks_per_slice": 2,
    "rows_per_bank": 2048,
    "bytes_per_lane": 1,
    "ports_per_bank": 1,
    "hops": [1, 3],
    "gather_address_depth": 8
  },
  "sr": {
    "registers_per_lane": 64,
    "bytes_per_stream_per_lane": 1
  },
  "mxm": {
    "implementation": "ftlpu::rtl::MxmCore",
    "accum_contexts": 32,
    "supported_modes": ["ws-vector"],
    "dequant_stages": 5,
    "bf16_direct_stages": 3,
    "banks_per_result_group": 2,
    "accumulator_read_to_write_cycles": 5,
    "weight_ingress": {
      "stream_count": 32,
      "quantized_weight_stream": 0,
      "parameter_streams": [1, 2, 3, 4, 5],
      "bf16_direct_streams": [6, 7],
      "parameter_buffers": 2,
      "zero_point_enable": true,
      "weight_formats": ["int8", "fp4_e2m1", "fp8_e4m3fn", "bf16"],
      "scale_formats": ["bf16", "fp32", "ue8m0", "nvfp4"]
    }
  },
  "throughput": {
    "mxm_weight_buffers": 2,
    "mxm_local_dequant_enabled": 1,
    "mxm_weight_activation_overlap_enabled": 1,
    "vxm_fma_enabled": 0
  },
  "vxm": {
    "implementation": "ftlpu::rtl::VxmTile",
    "alus": 16,
    "subnormals": {"fp32": "gradual_underflow", "fp16": "flush_to_zero", "bf16": "flush_to_zero"},
    "basic_cycles": 1,
    "multiply_cycles": 2,
    "special_cycles": 8
  }
}
```

### `icu`：存储、队列与 Macro 前端

ICU 参数也由同一 JSON 生成，CModel 的实际队列模板与 SOFTWARE 的调度、容量分析共用生成值。QCTL 使用 512 条共享池，每队列最多 16 条及 4 条缓存。

以下深度均为每队列；`mem/mxm/vxm/sxm/c2c` 是字段名前缀，不是五份独立配置文件。

| 字段 | MEM | MXM | VXM | SXM | C2C |
|---|---:|---:|---:|---:|---:|
| `*_instruction_bits` | 96 | 32 | 96 | 96 | 96 |
| `*_imem_depth` | 131072 | 65536 | 2048 | 2048 | 32768 |
| `*_iq_depth` | 16 | 16 | 16 | 16 | 16 |
| `*_macro_contexts` | 32 | 40 | 4 | 4 | 4 |

| 公共字段 | 默认值 | 含义 |
|---|---:|---|
| `mem_macro_context_bits` | 256 | MEM packed-v1 活跃 Context 位宽 |
| `fetch_latency_cycles` | 1 | i-MEM 读响应延迟 |
| `macro_imem_request_ii_cycles` | 1 | Macro 取指请求间隔 |
| `barrier_latency_cycles` | 35 | 原生同步通知传播延迟 |
| `macro_reservoir_words` | 3 | 保留的 i-MEM 字数 |
| `macro_decode_window_bits` | 64 | 解码窗口位宽 |
| `macro_ddb_depth` | 8 | DDB 项数 |
| `macro_admission_lookahead` | 8 | Context admission 的前视窗口 |
| `macro_ddb_run_capacity` | 8 | 每 DDB 项可保留的展开 run 数 |
| `queue_control_capacity` / `queue_control_cache_depth` | 16 / 4 | 每队列控制上限 / 缓存条数 |
| `queue_control_read_latency` / `queue_control_read_ports` | 2 / 1 | 控制 RAM 读取延迟 / 端口数 |
| `queue_control_storage_version` | 1 | 共享池模式；0 为独立 RAM 兼容模式 |
| `queue_control_pool_capacity` / `queue_control_pool_read_ii` | 512 / 1 | 全片共享池容量 / 请求间隔 |
| `common_barrier_capacity` | 1024 | BARR 的全片表容量 |

修改物理配置后，两工程须使用同一文件重新配置和构建（CMake 参数 `-DFTLPU_HARDWARE_CONFIG=<JSON绝对路径>`），再以该文件作为 SOFTWARE 的 `--target-config` 重新编译程序。配置文件变化会触发 CMake 重新生成头文件；不必再修改 `hardware_params.hpp` 或队列模板。

MXM 的 `mxm_instruction_bits` 指 NMX2 镜像的 32 位存储字。每个描述符占 2 到 5 个字。五条硬件指令流各有独立的指令位宽和 context 容量，详见 [指令前端说明](fu_instruction_frontends.zh-CN.md)。MEM 的 packed-v1 Context 固定为 256 位。

修改硬件配置后应同步重建模型和编译器，重新生成程序镜像。整机使用 `NMX2`，含 MXM 的专家模板使用内嵌 `NMX2` 的 `RCU6`。

`subsystem.icu.configuration` 比较显式默认值与省略可选字段时生成的头文件，
检查自定义参数是否传递，并验证非法配置被拒绝。队列行为见 `unit.icu.queue_control`。

### `stream_topology`（schema v2）

`stream_topology.fabric_template` 描述每个 hemisphere 共用的物理 SR 网络模板：

- `replicas` 给出模板实例名，数量必须等于 `topology.hemispheres`。
- `columns` 按稳定 ID 顺序声明物理 SR column；descriptor 中的端口和 route 都使用该 ID。
- `paths` 是连续链路的简写。生成器按 `columns` 顺序展开 `forward` 逐跳 route；当
  `bidirectional` 为 `true` 时同时生成 `reverse` route。path 中的 column 必须遵循
  `fabric_template.columns` 的顺序，因此不需要额外声明方向。
- `routes` 声明无法用连续 path 表达的显式 route，例如 bypass。字段为 `name`、
  `source`、`destination`、`flow`、`kind`、`enabled_by_default`、
  `multicast_allowed` 和 `latency_cycles`。

`stream_topology.bindings` 把 MEM boundary、SXM、MXM、VXM 和 C2C 端口绑定到 column；
端口由 `{"column": "...", "flow": "forward|reverse"}` 表示。`forward` 表示沿
column ID 递增方向传播，`reverse` 表示沿 column ID 递减方向传播；两者都是 fabric
局部方向。
`system_transfers` 描述 fabric 实例之间的传输，source/destination 还包含 `fabric`。
数组中存在的 transfer 即被生成并执行；不需要传输时应从数组中删除对应项。当前支持的
跨 fabric 类型为 `passive_bridge`。完整的 LPU32 实例见
[`config/ftlpu-lpu32.json`](../config/ftlpu-lpu32.json)。

`stream_topology.bindings.mem.slices_per_group` 独立于
`topology.tiles_per_slice`：前者定义 MEM slice 共用 SR 边界的分组，后者定义
数据通路的 tile 数。分组必须为正整数，且整除 `mem.slices_per_hemisphere`；
MEM 边界数量为 `slices_per_hemisphere / slices_per_group + 1`。
例如 52 slices、每组 4 slices 始终对应 13 组和 14 个 MEM 边界，增加 tile 数
不会改变这些 SR 边界。compiler、CModel 和 target ABI 都读取独立的分组配置。

SXM 的 `LocalTranspose`、`FifoTranspose` 和 `VectorRotate` 各占一个 96-bit native i-MEM 字。
旋转距离取值为 0 到 SL 数减一。
MXM 以 `NMX2` 的 32 位字存储镜像。`MxmProgram` 的每条描述符有两个必需字，
按需增加 count、interval 和地址步长，每条共 2 到 5 个字。
Backend 用 `ceil(log2(accumulator_depth))` 位表示地址，默认深度 1024 时地址为 10 位。
程序加载须使用 `ProgramStorage::NativeMxm`、`IcuMacroQueueKind::Mxm` 和 `IcuQueueMode::Macro`。
详见 [指令前端](fu_instruction_frontends.zh-CN.md)。

`c2c.beat_bytes` 独立指定每条 C2C lane 每拍传输字节数。未设置时默认
32 B（小于 32 B 的物理 vector 使用其自身宽度）；值必须为正且不大于
物理 vector 宽度。默认配置及 8-tile 实验都保持 32 B，因此 32 B vector
一拍完成，64 B vector 两拍完成；完整 vector 收到后才交给片内 SR。
DDR 使用同一 beat 宽度，字节带宽与延时仍由 `external_memory` 独立配置。
DMA 请求携带物理 C2C hemisphere/lane/direction 身份，DDR 调度每周期最多
服务该方向的同一 lane 一次；增加 outstanding 请求不会增加链路带宽。
不同 lane 仍可并行，且共享 DDR 总字节预算和 request queue。
在 RTL LPU16/32/64 配置中，每个 MXM 有 1024 行 FP32 累加存储，总容量分别为 64、128 和 256 KiB。

`fabric` 名称 `east`/`west` 表示全局物理 hemisphere；`flow` 不使用 east/west，避免
和全局位置混淆。对于默认的对称模板，East fabric 的 `forward` 是全局向东，West
fabric 的 `forward` 是全局向西。跨 VXM 的全局方向由
`source.fabric -> destination.fabric` 唯一确定。

CMake 在 configure 阶段校验名称、引用、数量、flow 和 latency，并将 path 展开为
`ftlpu::hw::config::kStreamTopology` constexpr descriptor。

## 字段含义

### 基本信息和拓扑

| 字段 | 含义 | 默认值 |
| --- | --- | ---: |
| `schema_version` | JSON schema 版本，目前必须为 2 | 2 |
| `target.name` | target 名称，进入 target ABI、MLIR 和诊断信息 | `ftlpu-lpu32` |
| `topology.hemispheres` | 芯片的 hemisphere 数量 | 2 |
| `topology.tiles_per_slice` | 一个数据 slice 覆盖的 tile 数 | 4 |
| `topology.lanes_per_tile` | 每个 tile 的 lane 数 | 8 |

`target.name` 只能包含字母、数字、点、下划线和连字符。创建不同物理配置时应使用不同名称。

一个 row 的 lane 数为：

```text
row_lanes = tiles_per_slice × lanes_per_tile
```

默认配置中为 `4 × 8 = 32 lanes`。tile 和 lane 数还会影响 MEM row 宽度、MXM
矩阵宽度、stream 数据宽度及每周期吞吐量。

### MEM

| 字段 | 含义 | 默认值 |
| --- | --- | ---: |
| `mem.slices_per_hemisphere` | 每个 hemisphere 的 MEM slice 数 | 52 |
| `mem.banks_per_slice` | 每个 MEM slice 的 bank 数 | 2 |
| `mem.rows_per_bank` | 单个 bank 的 row depth | 2048 |
| `mem.bytes_per_lane` | 一个 row 中每条 lane 的字节数 | 1 |

容量按照以下关系派生：

```text
row_bytes           = tiles_per_slice × lanes_per_tile × bytes_per_lane
slice_depth_rows     = banks_per_slice × rows_per_bank
slice_capacity_bytes = row_bytes × slice_depth_rows
chip_capacity_bytes  = hemispheres × slices_per_hemisphere × slice_capacity_bytes
```

默认 `ftlpu-rtl-lpu32.json` 的容量如下。

```text
row_bytes        = 4 × 8 × 1 = 32 bytes
slice_depth      = 2 × 2048 = 4096 rows
单 slice 容量   = 32 × 4096 = 128 KiB
全芯片 MEM 容量 = 2 × 52 × 128 KiB = 13 MiB
```

显式选择 `ftlpu-lpu32.json` 时，8192 行配置使用同一个 Bank 实现。
整机几何取自编译期 JSON，独立端口还可用 `Config::profile` 选取 2、4 或 8 个 SL。
见 [MEM 接口和时序](rtl_alignment.md#mem)。

`rows_per_bank` 是单个 bank 的地址深度，不是整个 slice 在两个 bank 之间平分后的
总深度。修改该值后，CModel 和 Software 都需要重新配置并构建。

### SR

| 字段 | 含义 | 默认值 |
| --- | --- | ---: |
| `sr.registers_per_lane` | 每条 lane 可编码的 stream/register 数 | 64 |
| `sr.bytes_per_stream_per_lane` | 每条 stream 在每条 lane 上的字节宽度 | 1 |

当前 6-bit stream ISA 要求 `registers_per_lane = 64`，派生为 eastward 和 westward
各 32 条 stream。当前 byte-stream 数据通路要求两个 byte-width 字段都为 1。

### SXM

修改所选 JSON 的 `sxm.transpose_architecture` 后，重新运行 CMake 配置和构建。两种实现由同一 `SxmSlice` 入口接入，每个 SL 共用一份移位阵列。

- `mem-buffered` 由 `LocalTranspose` 完成局部转置，配合 MEM 对角线读写和 `VectorRotate` 完成跨块重排。
- `fifo` 用 `FifoTranspose` 接收连续两条字节 SR 上的 16 位元素，在 SXM 内完成整矩阵转置。入口延迟逐 SL 增加，出口延迟反向递减。`transpose.fifo.delay_step_cycles` 必须等于 `lanes_per_tile − 1`。

两种配置都支持 `LocalTranspose` 和 `VectorRotate`，切换配置后需显式发出 `FifoTranspose` 才会走整矩阵 FIFO 通路。

| 字段 | 默认值 | 硬件含义 |
|---|---:|---|
| `transpose_architecture` | `"mem-buffered"` | 整矩阵转置选择 `"mem-buffered"` 或 `"fifo"`。详细参数分别见 `transpose` 下的同名条目。 |
| `transpose_storage` | `"shift_register"` | 固定使用移位寄存器。纵向从底边输入、上边输出，横向从右边输入、左边输出。 |
| `transpose_arrays_per_superlane` | 1 | 每个 SL 固定一份 L×L×16 bit 阵列，L 取自 `topology.lanes_per_tile`。一次移位同时送出旧块和接收新块。 |
| `rotate_mux_inputs` | 2 | 每级固定采用 2 选 1 MUX，由对应的 shift 位控制。 |
| `rotate_mux_levels_per_cycle` | 1 | 每拍最多串联的 MUX 逻辑级数，取正整数。值越大，每拍组合路径越长。 |

令 S 为 `topology.tiles_per_slice`，G 为 `rotate_mux_levels_per_cycle`。MUX 总级数由
`ceil(log2(S))` 推导，交换占 `D = max(1, ceil(ceil(log2(S))/G))` 拍。
每拍可发一条 `VectorRotate`，目的 SL d 的固定输出延迟为 `S−1+D+d`，与 shift 无关。
LPU32 在 G=1 时 SL0 延迟 5 拍，在 G=2 时延迟 4 拍，消费指令和 MEM 写回按实际延迟安排。
详见 [SXM 时序约定](sxm_scheduling_contract.md) 和 [硬件常量](../include/ftlpu/sxm/config.hpp)。

### MXM

| 字段 | 含义 | 默认值 |
| --- | --- | ---: |
| `mxm.accum_contexts` | 每个 MXM 的 FP32 累加 tile 数，乘以矩阵行数得到逻辑地址深度 | 32（RTL LPU32） |
| `mxm.supported_modes` | 权重驻留，Load 指令选择 Matrix 或 Column | `["ws-vector"]` |
| `mxm.dequant_stages` | INT8、FP4、FP8 从入口采样到首列写入的拍数 | 5 |
| `mxm.bf16_direct_stages` | BF16 直装从入口采样到首列写入的拍数 | 3 |
| `mxm.banks_per_result_group` | 每个结果组的单端口 Bank 数 | 2 |
| `mxm.accumulator_read_to_write_cycles` | AccStore 从读到原位写回的间隔 | 5 |

上述四个 `mxm` 字段由 CMake 校验并写入生成的硬件头文件。两种入口拍数都从采样沿 L1 开始计算，详见 [权重入口与原位累加](native_mxm_system.zh-CN.md)。

#### 权重入口

在 [默认配置](../config/ftlpu-rtl-lpu32.json) 中，`stream_topology.bindings.mxm.weight_input` 选择物理边界和方向，`mxm.weight_ingress` 选择这个方向内的 SR 编号。默认入口使用 forward 方向的 E0～E31，每个 lane 的每条 SR 每拍传输一个字节。

| 字段 | 默认值 | 对应的硬件行为 |
|---|---|---|
| `stream_count` | 32 | 每个方向可选的 SR 数量 |
| `quantized_weight_stream` | 0 | E0 输入 INT8、FP8 或打包的 FP4 |
| `parameter_streams` | [1, 2, 3, 4, 5] | 参数字节槽按顺序绑定到 E1～E5 |
| `bf16_direct_streams` | [6, 7] | E6 低字节，E7 高字节，L3 写入首列 |
| `parameter_buffers` | 2 | 每个 Superlane 独立的两套 Scale/Zero 参数 |
| `zero_point_enable` | true | 允许 INT8 显式零点。关闭时仍可使用隐式零 |
| `weight_formats` | INT8、FP4 E2M1、FP8 E4M3FN、BF16 | 顺序对应 `Dequant[2:1]`，BF16 只接受 `110` |
| `scale_formats` | BF16、FP32、UE8M0、NVFP4 | 顺序对应 `ParamLoad[2:1]` |

`ParamLoad` 和 `Dequant` 分别用 bit 0 选写入组和读取组。量化时可同拍读写不同组，同组冲突会拒绝双方。`throughput.mxm_weight_buffers` 控制 Supercell 的两套 BF16 权重存储，与入口的两套参数独立。后端的两个单端口 Bank 则由累加地址的奇偶选择。

| `ParamLoad` 模式 | Scale（低字节在前） | 显式 INT8 Zero | 分组 Scale |
|---|---|---|---|
| BF16 | E1、E2 | E3 | — |
| FP32 | E1～E4 | E5 | — |
| UE8M0 | E1 | E2 | — |
| NVFP4 | E1～E4 | 禁止 | E5 |

更改 `parameter_streams` 会按槽位顺序整体重映射上表。CMake 要求 8 个默认入口编号互不重复，均为 0～31 的整数。缓冲数量和格式编码顺序由指令位域限定。使用 `scripts/generate_rtl_profiles.py` 重建 RTL 配置时，入口参数继承自对应的 `config/mem-profiles/ftlpu-lpu*.json`。

编译后，`rtl::Config`、新建的 `MxmProgram` 和原生投影算子使用生成的绑定。NMX2 镜像保存量化权重和五条参数流的显式编号。CModel 保留程序级改绑能力，与固定接线 RTL 对拍时必须使用硬件编译时的编号。已有镜像需要重新生成，BF16 直装的两个编号仅由构建配置指定。

#### 权重入口验证

多格式反量化以 E0～E5 为默认入口，在 L5 写入首列。BF16 直装从 E6/E7 采样并在 L3 写入首列。
`unit.mxm.bf16_direct` 和 `subsystem.mxm.native` 覆盖 CModel 的直装与整机路径。
进行 RTL 对拍前，须确认外部 VMODEL 的 `lpu_mxm_config_pkg.sv` 和
`lpu_mxm_weight_dequant_pipe.sv` 支持待测格式、端口绑定和采样时序。

### VXM

#### B+ 广播配置（H3 架构实验）

[`vxm_organization_study --broadcast`](vxm_organization_study.zh-CN.md) 中的 B+ 只支持 L1、L2、L4。
[`kBroadcastMaxLength`](../tools/vxm/organization.hpp) 限定最长链为 4。
16 个基本 ALU 分成 4 个四列区域，每个区域含 2 个共享 SFU，链不能跨区域。
每列独立保留 FP32 归约状态。

| 链长 | Global 低两位 | 局部操作配置 | SFU 选择字数 | 最多并行链数 |
|---|---|---|---:|---:|
| L1 | `00` | Q0 | 1 | 16（调用 SFU 时为 8） |
| L2 | `01` | Q0、Q1 | 1 | 8 |
| L4 | `10` | Q0 至 Q3 | 2 | 4 |

[`BroadcastCommand`](../tools/vxm/broadcast.hpp) 保留一条顺序指令流，当前配置和待生效配置各存至多 4 个 Q、4 个立即数和 2 个 SFU 选择字。
Q 按链内位置广播，所有列同步切换。编码 `11` 保留，译码器拒绝使用该编码的旧命令。
机型 JSON 中的 `vxm.chain_lengths` 和 `vxm.local_instruction_bits` 属于下述整机 NVX1 接口，不控制 B+ 实验。

#### 整机 NVX1

`vxm.alus` 固定为 16，表示每个 lane 有两条镜像八级数据通路。
Q0 至 Q7 同时配置 C0 至 C7 与 C8 至 C15。CMake 与 C++ 均会拒绝其他列数。
链长 2、4、8 由驻留配置选择。
`special_cycles=8`、`special_initiation_interval=1` 和 `special_metadata_fifo_depth=8`
分别表示无阻塞延迟、连续发射间隔和每个特殊 ALU 的随路 FIFO 深度。
`head_phase_fifo_depth=4` 用于每条链头的发射控制，允许镜像链输入相差一拍。
`lut.copies_per_lane_per_bank=4`，每份 1 个读口，覆盖连续 4 列。
`drain_before_reconfigure` 要求切换前排空。16 位 global 的位 15 选择 FP32 链尾
直接输出 BF16，独立 SR 转换使用 `bf16_quant_mode=5`。
`vxm.subnormals` 记录并校验各格式的非规格化数规则。FP32 使用渐进下溢（`gradual_underflow`），FP16 和 BF16 使用冲零（`flush_to_zero`）。

`icu.vxm_instruction_bits` 对应 96 位 ICU 控制字。8 条控制队列保留同步功能，
队列 0 还支持 Top-K。算术命令由一个独立的 `VxmProgramQueue` 发射。
`ProgramStorage::NativeVxm` 使用 NVX1 镜像，每个存储字 32 位，头部 3 个字，
每个 run 25 个字，最多 4096 个 run。镜像构造、输入时序和重复字段见
[原生 VXM 整机说明](native_vxm_system.zh-CN.md)。

## 修改机型配置

1. 在 `config/` 下选定实际构建使用的机型文件，在相应模块段修改参数。
2. 选择 SXM 整矩阵转置路径时，只需设置 `sxm.transpose_architecture`，两套结构参数保留在同一文件中。
3. 用这份 JSON 重新配置并构建 CModel。联合编译时，FTLPU-SOFTWARE 应指定同一份 JSON 并重新生成程序镜像。

JSON 已加入 CMake configure dependency，修改后执行 `cmake --build` 通常会自动重新配置。
为了确保两个工程的 CMake cache 指向同一个文件，修改物理参数后仍建议显式重新执行两边的
configure 命令。不需要删除整个 build 目录。

## CModel 读取指定 JSON

在 FTLPU-CMODEL 目录执行：

```powershell
cmake -S . -B build-custom `
  -DFTLPU_HARDWARE_CONFIG="E:/path/to/FTLPU-CMODEL/config/ftlpu-rtl-lpu32.json"

cmake --build build-custom --config Debug
```

CMake 会校验 JSON，并在 build 目录的 `generated/include` 下生成
`ftlpu/core/hardware_config.hpp`。这是构建产物，不应手工编辑。

## FTLPU-SOFTWARE 读取同一 JSON

在 FTLPU-SOFTWARE 目录执行：

```powershell
cmake -S . -B build-custom `
  -DFTLPU_CMODEL_DIR="E:/path/to/FTLPU-CMODEL" `
  -DFTLPU_HARDWARE_CONFIG="E:/path/to/FTLPU-CMODEL/config/ftlpu-rtl-lpu32.json"

cmake --build build-custom --config Release
```

`FTLPU_CMODEL_DIR` 指向配套的 CModel 源码目录。两个工程的
`FTLPU_HARDWARE_CONFIG` 必须指向同一文件，建议使用绝对路径。

## `ftlpu_opt` 读取指定 JSON

```powershell
.\build-custom\compiler\ftlpu_opt.exe `
  --input .\model.stablehlo.mlir `
  --output .\model.kernel.mlir `
  --pipeline ftlpu-stablehlo-to-kernel `
  --target-config "E:/path/to/FTLPU-CMODEL/config/ftlpu-rtl-lpu32.json"
```

省略 `--target-config` 时，工具使用构建 Software 时生成的默认 target。自动化脚本中建议
始终显式传入该参数。

需要区分两种读取方式：

- CMake 读取用于生成固定数组尺寸、指令相关常量和 runtime ABI，修改后必须重新构建。
- `ftlpu_opt --target-config` 用于选择和验证编译 target，不能把已构建的 Software 动态变成
  任意硬件；若固定结构或支持模式与构建配置不一致，工具会拒绝该 JSON。

## 校验规则和注意事项

- `schema_version` 必须为 2。
- 所有数量和尺寸字段必须是正整数。
- `target.name` 不能为空，只能包含字母、数字、`.`、`_` 和 `-`。
- `sr.registers_per_lane` 必须为 64，以匹配当前 6-bit stream ISA。
- `mem.bytes_per_lane` 和 `sr.bytes_per_stream_per_lane` 必须为 1。
- `mem.rows_per_bank` 必须是 64 到 32768 之间的 2 的幂。
- `mxm.accum_contexts` 不能超过 256。
- `mxm.supported_modes` 不能为空、不能重复，只能包含已实现模式。
- 修改 tile、lane、bank、row 或 accumulator 数量后必须重新构建两个工程。
- CModel 和 Software 使用不同 JSON 时，可能造成地址、容量或 target ABI 不匹配。
- 不要修改 generated header；应修改 JSON 后重新运行 CMake。

配置不满足约束时，CMake 会在 configure 阶段报告具体字段错误；Software 命令行读取 JSON
时也会执行相同的核心检查。

## 检查配置是否生效

CMake configure 会输出 target 名称和 JSON 路径。也可以运行一次 Kernel lowering，在输出
MLIR 顶部检查 `ftlpu.target`，例如：

```text
name = "ftlpu-lpu32"
hemispheres = 2
slices_per_hemisphere = 52
banks_per_slice = 2
sram_depth_rows = 8192
mxm_accumulator_blocks = 4
vxm_alus = 16
```

其中 `sram_depth_rows` 是单 bank depth；单 slice 总 depth 还需要乘以
`banks_per_slice`。

上例 `ftlpu-lpu32` 的 4 个 context 共 16 KiB。默认 `ftlpu-rtl-lpu32` 的 32 个 context 共 128 KiB。
编译器按配置分配 ACC 行地址，缩小容量后须重新分配地址。

## DMA 程序装载模型（首版）

共享 JSON 另外接受以下仿真参数。字段缺省时使用表中默认值；CMake 生成
`hw::config` 常量，`C2cDmaSystem`、程序 DMA 和 `ProgramLoadConfig` 使用这些值初始化。
修改 JSON 后重新 configure/build 即可改变模型时序；这些参数不进入指令 ABI。

| 字段 | 默认值 |
| --- | ---: |
| `external_memory.dma_fifo_depth_vectors` | 16 |
| `program_load.bus_bytes_per_cycle` | 32 |
| `program_load.route_latency_cycles` | 1 |
| `program_load.imem_write_ii_cycles` | 1 |
| `program_load.imem_write_commit_latency_cycles` | 1 |

五项均为 `[1, 2147483647]` 范围内的整数。带宽以 bytes/cycle 计，其余三项时序以物理周期计。
也可以在构造 C2cDmaSystem 时传入 FIFO 深度及第四个参数 ProgramLoadConfig，或在没有
活动装载时调用 `program_loader().configure(config)`。DDR 仍是系统原有的同一个实例，
程序读取与权重/数据读取共同受其请求容量和带宽限制。

32 bytes/cycle 和两个 1-cycle 延迟是首版建模假设，不表示已经确认的 RTL 位宽和延迟。
装载器固定单活动程序、单活动目标，并按 runtime 提交清单的顺序处理；上一个目标最后
一次写入提交后才允许下一个目标开始 DDR 读取。

硬件接口位于 `include/ftlpu/system/program_loader.hpp`：

```cpp
auto& loader = system.program_loader();
loader.submit(images, system.cycle()); // images 是已经解析的 ProgramImage 清单
loader.start();                       // 可以提前请求；请求会保留
loader.set_dependencies_ready(inputs_and_initial_weights_ready);
system.tick();                       // 每调用一次，物理时钟和共享 DDR 前进一拍
```

MEM Macro 映像使用 96 位字。MXM 使用 `ProgramStorage::NativeMxm` 和 `IcuQueueMode::Macro`，NMX2 镜像以 32 位字传输。
长度包含物理控制 word、物理 word 尾部填充，不包含 DMA 32-byte vector 的尾部填充。
每个 word 内 lane 0 对应最低 32 bit，每个 lane 按 little-endian 字节顺序传输。
按编码后的物理字数计算传输长度。

接收 FIFO 与 outstanding 共用同一 DMA credit 上限；64-byte 重组缓存、每拍最多接收
一个 packet 的弹性传输流水线、提交延迟决定容量的写流水线都是有限资源。完整 word
才会请求写入，每拍最多接受一个；内容在接受周期加 commit latency 时才可见。
传输流水线末端受阻时逐级反压，最终停止发出新的 DDR 请求。

`all_images_committed()` 后，各 Macro 前端每个物理周期并行预取一拍。
`ready_to_start()` 表示程序映像和本地前端已经就绪；统一启动还要求外部依赖门控为真。
`statistics().program_start` 记录统一启动且本次 kernel 逻辑周期 0 发射的物理周期。
程序切换仅重置计算队列，不复位 DDR、权重 DMA、传输队列或物理时钟。

`statistics()` 提供逐队列 source_done、最后提交、首笔请求/返回，以及全程序提交、
预取完成、启动时间戳、有效映像/DMA 字节数、word 数、DMA credit/总线/写端等待周期。
`statistics().print(os)` 输出这些数据，装载和预取时间直接由时间戳相减得到。
总线等待统计部分 vector 由于带宽限制仍需后续拍传输的周期；写端等待统计已有完整
word 但写端尚不能接受的周期；DMA credit 等待统计仍有请求且 FIFO 加 outstanding
已满的周期。这些等待可以重叠，不能相加作为总装载时间。

验收测试：`subsystem.program.loader` 和 `subsystem.program.configuration`。
