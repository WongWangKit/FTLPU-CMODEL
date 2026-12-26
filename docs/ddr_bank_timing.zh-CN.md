# MAX DDR 行为模型

## 移植范围和执行入口

本次以 CModel `005569e822b0c661a83b0c3d0a982bbd543651e4` 为基线，移植
`dma_hz` 的 `79b783896c5a7281451ffaa4797c63d6736aa795` 中的 DDR 命令时序。
两支的公共祖先为 `c49f6ac0dcc455b84c8f69d46c7518233310a09a`。

[整机](../include/ftlpu/system/c2c_dma_system.hpp) 的程序装载与两侧数据
[DMA](../include/ftlpu/c2c/dma.hpp) 继续访问同一个 [Ddr4Model](../include/ftlpu/c2c/ddr4.hpp)。
每拍由 `tick()` 选择原始传输逻辑或 `tick_banked()`。
[命令调度](../include/ftlpu/c2c/ddr_bank_timing.hpp) 管理行状态、时序、刷新与通道预算。
DMA 按请求顺序交付数据，C2C、SR、MEM 同步写和页就绪判定保持原有路径。
程序装载与数据共用物理地址口时也必须竞争，不能同一拍重复受理同方向请求。

默认构建使用 `-DFTLPU_DDR_TIMING=FLAT`，保留原时序和独立模型的默认参数。
显式选择 `BANKED` 启用分 Bank 时序，`AUTO` 仅对 `ftlpu-max` 启用。
CMake 从目标 JSON 的 `external_memory` 生成分 Bank 模型参数。SOFTWARE 的 ModelSession 继续从目标配置填写
Ddr4Config，保留构建时选择的时序模式。独立测试可直接设置 `config.bank_timing` 和通道参数。
重新配置 DDR 前须取走已有读写完成事件，以免新请求误用上一批响应。
程序包、ICU 格式、加载器校验和模型计算不变。C++ 结构布局有变化，需重新编译所有包含这些头文件的目标。
本次没有引入源分支的分布式 AXI 端点、独立指令口、Peer 路径和突发描述符。

## 参数和时序

| 项目 | MAX 实现 |
|---|---|
| 频率及总峰值 | 1 GHz，1,200,000 MB/s，两个通道每拍各 600 字节，读写共享 |
| 传输几何 | 每向量 20 × 16 字节。每侧按 16 个物理流编址，West 起点 16。现有 3 位 ICU 流号每侧可使用 8 路 |
| 队列 | 512 项 DDR 请求，标准每流 16 向量 DMA FIFO，对照为 32。未返回的写响应继续占用请求额度 |
| 基础延迟 | 读取首段 100 拍，末次写数据到 B 响应 100 拍，抖动均为 0。延迟包含 DMA 下次采样边沿 |
| 地址 | 地址位 8 选通道，去掉该位后每 8192 字节一页，页号模 16 为 Bank，商为行号 |
| 命令 | 每通道每 Bank 每拍至多一条。命中、首次开行、换行分别加 0、4、10 拍，换方向命令相隔至少 2 拍 |
| 距离 | 同侧前四口、其余同侧口、跨侧分别加 0、1、3 拍 |
| 刷新 | 通道 1 和 0 首次分别为寄存边沿 1950 和 3900，之后各每 3900 拍刷新 175 拍 |

保留源分支以拍数定义的额外开销，未将 500 MHz 的拍数换算成等纳秒时间。
行命中有优先级，等待达到 64 拍后按年龄优先。这个规则只覆盖满足 Bank 方向和时序的候选，
不承诺所有请求 64 拍内完成。连续同方向命中可能使反向请求等到下一次刷新，关闭刷新会失去这一打断机会。
刷新时关闭行并停止该通道传输，另一通道独立工作。已经进入传输等待的片段在刷新结束后可继续。

320 字节向量按 256 字节地址边界分段，跨通道或跨行不拆成多个软件请求。
后段等前段传完再竞争命令，首段读基础延迟只付一次。片段可能用多拍耗完预算，拍内按实际字节扣减，
不重复收开行代价。每个物理口的 R、W 各至多一次，仲裁端口起点轮转，读写次序交替。
可服务的读取优先按请求序号选择，较早的通道用尽预算后仍可用另一通道。写数据按口有序。
可整除通道条带且一拍一向量的目标按完整拍计算带宽并保留通道相位。
`grants()` 提供最近一拍实际服务的地址、字节数、端口、Bank、距离、行状态和各时刻。
`refresh_counts()` 按通道计数。评估实际延迟请使用完成事件和运行时流水。

## 可复现的测试

在 CModel 仓库运行下列命令。改用 `ftlpu-rtl-lpu32.json` 或
`ftlpu-rtl-lpu64.json` 可复核其他向量宽度。测试显式选择分 Bank 模式。

```sh
cmake -S . -B build-max -DCMAKE_BUILD_TYPE=Release \
  -DFTLPU_HARDWARE_CONFIG="$PWD/config/ftlpu-max.json" -DFTLPU_DDR_TIMING=AUTO
cmake --build build-max --target ddr_bank_timing_test -j4
ctest --test-dir build-max -R '^subsystem[.]c2c[.]ddr_bank_timing$' --output-on-failure
```

[定向测试](../tests/subsystem/c2c/ddr_bank_timing_test.cpp) 覆盖地址跨界、行冲突、
64 拍老化、刷新、读写换向、同口竞争、AR/R/AW/W/B 背压、写响应额度、部分预算、双通道和数据重组。
本次合并在 Windows MSVC 2026 Release、Ninja 上以相同的物理流、目标时钟和带宽重测两档配置。
MAX 读测试使用 512 个物理请求。双侧各 8 路 DMA 测试传输 2,457,600 字节，首路延迟消费到第 512 拍。

| 硬件配置 | 构建时序选项 | 峰值（字节/拍） | DMA 排空（拍） |
|---|---|---:|---:|
| [标准 MAX](../config/ftlpu-max.json) | AUTO | 1,200 | 4,487 |
| [MAX 深度 32](../config/ftlpu-max-fifo32.json) | BANKED | 1,200 | 2,661 |

两份 MAX 的生成头只有 FIFO 深度不同。复核第二行时使用独立构建目录。

```sh
cmake -S . -B build-max32 -DCMAKE_BUILD_TYPE=Release \
  -DFTLPU_HARDWARE_CONFIG="$PWD/config/ftlpu-max-fifo32.json" -DFTLPU_DDR_TIMING=BANKED
cmake --build build-max32 --target ddr_bank_timing_test -j1
ctest --test-dir build-max32 -R '^subsystem[.]c2c[.]ddr_bank_timing$' -V
```

本次另验证 MAX 深度 16 和 `ftlpu-rtl-lpu32.json` 的 FLAT 构建。
两者的显式分 Bank 测试均通过，LPU32 还通过原有 `subsystem.c2c.dma_ddr4`，
合计五项通过。FLAT 构建上显式分 Bank 夹具仍会自行开启 Bank 时序并设置参数，
该夹具的结果仅代表分 Bank 模式。

```sh
cmake -S . -B build-rtl32 -DCMAKE_BUILD_TYPE=Release \
  -DFTLPU_HARDWARE_CONFIG="$PWD/config/ftlpu-rtl-lpu32.json" -DFTLPU_DDR_TIMING=FLAT
cmake --build build-rtl32 --target c2c_dma_ddr4_test ddr_bank_timing_test -j1
ctest --test-dir build-rtl32 -R '^subsystem[.]c2c[.](dma_ddr4|ddr_bank_timing)$' -V
```

配置改变后要重编运行器。旧设备程序可继续使用原配置，无需转换 ICU 指令。
SOFTWARE 若要复现深度 32 的对照，编译器、运行器及目标 JSON 必须选择同一份深度 32 配置。

`external_memory.dma_fifo_depth_vectors` 同时决定两侧 DMA 和程序加载器的默认深度。
每路未完成读取与已返回未消费的向量共用 FIFO 额度。16 路数据流合计 256 或 512 项，
共享 DDR 请求队列固定 512 项，向量宽度、读写延迟、通道路由和峰值带宽保持不变。
以上是 CModel 内部传输测试，不代表 Attention 或 FFN 的实测时延。完整系统仍需验证实际输入、程序和排程。

以下为本次移植前的历史记录。

在相同 32 字节配置下，原分支以显式单拍 Burst 走分布式 DDR 命令路径，
本分支以绑定物理流的请求走 BANKED 路径。两者基础延迟 1、抖动 0，
四组用例覆盖行命中竞争、交错刷新、换向和近远端访问。153 条记录的请求号、
地址、发起拍、最早就绪拍、服务拍、端口、通道、Bank、行类型、距离和方向均相同。
该对照限于这些命令场景，不覆盖完整 AXI 协议或 RTL。
