# CModel 手写程序与回归入口：分布式 AXI、DMA 和 Peer

本版 CModel 已接入新的 DDR、I-DMA、D-DMA 和 Peer C2C 周期模型。可直接用作
**LPU32 手写排程、运行现有原生程序和比较搬运策略**的基线。以
[main 的 d188800](https://github.com/WongWangKit/FTLPU-CMODEL/commit/d188800cea3c1356069cbb904ca3146996c20803)
为基础，集成 c9847a4 的搬运模型及双池错相刷新、按 Bank 选命令。原有
[NVX2 列执行](vxm_columns.zh-CN.md)保持显式开启，未改变 NVX1 或 NVX2 的默认选择。
下面的快速检查不依赖 SOFTWARE、Vivado、模型权重或仓外实验代码。

## 1. 选对执行入口

| 目标 | 应使用的入口 | 可直接参考 |
|---|---|---|
| 单个 FU 或端口 | `ftlpu::CModel`（端口模型），或 `TspSliceSystem`（片内整机） | [MEM 端口测试](../tests/unit/mem/port_test.cpp) |
| 程序装载、外存及计算的统一计时 | [C2cDmaSystem](../include/ftlpu/system/c2c_dma_system.hpp)，经 `chip()` 访问片内资源 | [手写 D/I/Peer 程序](../tests/subsystem/c2c/distributed_axi_test.cpp) |
| 运行原生指令镜像 | `C2cDmaSystem::program_loader()` + `ProgramImage` | [native_vxm_load、sxm_mem_load](../tests/subsystem/system/program_loader_test.cpp) |
| 双芯片互传 | [DualChipC2cSystem](../include/ftlpu/system/dual_chip_c2c_system.hpp)，两边各有自己的 DDR | [双芯片测试](../tests/subsystem/c2c/dual_chip_test.cpp) |

单芯片时每个物理拍只调一次 `system.tick()`。它推进 ProgramLoader、芯片和 DDR，
再观察完成；不要另调 DDR 或 DMA 的 tick。只运行片内算子不能据此推算外存等待。

默认 [ftlpu-rtl-lpu32.json](../config/ftlpu-rtl-lpu32.json) 选择分布式 AXI v1：
500 MHz、32 B/beat、双逻辑通道总预算 704 GB/s（非单口实测带宽）。
I 有 4 条只读链；D 每侧 8 口，端口 0–7 依次绑定 SR24–29、18、19，
Load 用 W，Store 用 E，每口读/写在途上限为 24/16。Peer 每侧两口绑定 SR30/31。
接线约束只限定搬运入口，不把对应 SR 变成 DMA 私有寄存器。
DDR 服务按地址、行状态、距离、刷新和队列仲裁决定，不应以字节数除峰值代替 tick。
物理服务是默认值。仅做对照时可在构造系统前设 `Ddr4Config::ideal=true`；
它不预装数据、不跳过 AXI 传输和 MEM 提交，驻留计时的开始点由调用者控制。

## 2. 先跑仓内已有程序

在仓库根目录使用 CMake 3.20+ 和 C++20 编译器，选择新的仓外构建目录。
以下为 Windows PowerShell + MinGW 示例。共用实验机上，所有构建、CTest 和手写程序
都要经本机统一调度；下方函数使用 LPU 工作区已有的准入脚本。独立检出时该脚本不在
CModel 仓内，可在自己的构建环境用表中同名 CMake/CTest 命令和本地队列。

~~~powershell
$B = "D:/LPU-scratch/cmodel-quick-" + (Get-Date -Format yyyyMMddHHmmss)
$gate = (Resolve-Path ../../learn/vmodel_main_icu_merge_20261201/scripts/v1_admit.py).Path
function RunCase($tag, [string[]]$cmd) {
    $rest = @($cmd | Select-Object -Skip 1)
    python -B $gate "${B}-log/$tag" (Get-Command $cmd[0]).Source @rest
    if ($LASTEXITCODE) { throw "Failed: $tag" }
}
RunCase configure @('cmake','-S','.','-B',$B,'-G','MinGW Makefiles',
    '-DCMAKE_BUILD_TYPE=Release','-DCMAKE_CXX_FLAGS_RELEASE=-O1 -DNDEBUG -Wa,-mbig-obj',
    '-DFTLPU_BUILD_EXTENDED_TESTS=ON','-DFTLPU_BUILD_FULL_SHAPE_TESTS=ON')
RunCase build @('cmake','--build',$B,'--parallel','1','--target',
    'distributed_axi_test','program_loader_test','c2c_test','c2c_dma_ddr4_test',
    'streamed_ffn_test','native_kernel_test')
RunCase check @('ctest','--test-dir',$B,'--output-on-failure','--no-tests=error','-j','1',
    '-R','^(subsystem[.](axi[.]distributed|program[.]loader|c2c[.](dual_chip|dma_ddr4))|kernel[.]streamed_ffn|kernel[.]native[.]ffn|model[.]native[.]ffn_full)$')
RunCase trace @("$B/distributed_axi_test.exe","$B/trace.csv")
~~~

最后一个程序应打印 `distributed AXI PASS`。输出 `trace.csv`（逐拍服务和 MEM 提交）、
`trace.csv.sr.csv`（片内与传输 SR 掩码）、`trace.csv.ddr.csv`（请求到服务的时刻）。
`kernel.streamed_ffn` 主要检查排程和指令重放；`model.native.ffn_full` 测原尺寸单行
FFN。它们都不是外部真实权重的 32 行、67 段性能实验。

## 3. 一个可以独立运行的手写 Load

以下例子在东侧 D0 发起一个向量的搬运，通过 W24 写入 slice 20、bank 1、第 0 行。
初始化只写 DDR，不预填目标 SRAM。用末 tile 提交回执和全部 32 字节读回判断成功。

~~~cpp
#include "ftlpu/system/c2c_dma_system.hpp"
#include <iostream>
#include <memory>

int main() {
    using namespace ftlpu;
    static_assert(AxiProfile::distributed && hw::kPhysicalVectorBytes == 32);
    auto sys = std::make_unique<C2cDmaSystem>();
    constexpr auto h = Hemisphere::East;
    C2cVector input{};
    for (unsigned t = 0; t < hw::kTileRows; ++t)
        for (unsigned l = 0; l < hw::kLanesPerTile; ++l)
            input.payload[t][l] = 1 + t * hw::kLanesPerTile + l;
    sys->ddr4().initialize_vector(0x1000, input);
    // generation, phase, sequence, port, slice, bank, first, limit, quota
    NativeWindow w{1, 0, 1, 0, 20, 1, 90, 2000, 1};
    sys->submit_load(h, w, 0x1000, 0);
    auto& loads = sys->chip().loads(h);
    while (loads.receipts().empty() && sys->cycle() < w.limit) sys->tick();
    if (loads.receipts().empty()) return 1;
    const auto& r = loads.receipts().front();
    if (r.window.sequence != w.sequence || !r.last_tile || !r.retired ||
        r.committed != hw::kTileRows) return 2;
    for (unsigned t = 0; t < hw::kTileRows; ++t)
        for (unsigned l = 0; l < hw::kLanesPerTile; ++l)
            if (sys->chip().read_mem_sram_lane_byte(h, 20, 1, t, 0, l)
                != input.payload[t][l]) return 3;
    std::cout << "PASS last_tile=" << *r.last_tile << " retired=" << *r.retired << '\n';
    loads.acknowledge();
}
~~~

将上述代码保存到构建目录的 `load.cpp`，沿用第 2 节的生成头和库：

~~~powershell
RunCase compile_load @('g++','-std=c++20','-O1','-Wa,-mbig-obj',
    "-I$B/generated/include",'-Iinclude',"$B/load.cpp","$B/libftlpu_cmodel.a",
    '-Wl,--stack,16777216','-o',"$B/load.exe")
RunCase load @("$B/load.exe")
~~~

程序应打印 `PASS`，分别报告 `last_tile` 和 `retired`。前者是末 tile 提交，
后者还要等更早的请求，两者不保证同拍。
`first`、`limit` 是绝对拍，`quota` 是向量数。按同一代递增 sequence。
`submit_load` 是手写 D 描述符和配对 MEM/RX 的入口，不包含主机写寄存器或 I 镜像装载时间。
不要把 DDR 返回、末次原生发射、末 tile 写回、顺序退休和消费者首拍混为一项。

## 4. 把已有程序迁到这个版本

1. 使用与构建一致的硬件 JSON 重新编译。不要混用旧生成头和新静态库。
   旧的非 distributed_axi 配置、MAX 20×16 仍按各自 profile 校验，不能默认套用上述接线。
2. 已有原生手写程序可沿用 MEM Macro、MXM NMX2、VXM NVX1。按队列生成小端镜像，
   将有效字节写入 DDR，配置地址、队列号、字节数、模式和存储类型。
   `transport_abi` 非零时必须匹配；零只是未声明，不保证旧程序兼容。
   新映射可能要求重新分配 SR 或改排程；不支持直接运行所有历史二进制。
3. 以 `loader.submit(images, system.cycle())` 提交，推进到 `ready_to_start()`；
   确认数据依赖满足后置 `set_dependencies_ready(true)` 并 `start()`。
   继续 tick 到 `kernel_done()`，切换前检查 `can_load_program()`。所有等待都设置超时；
   跨段复用同一系统，保留物理时钟与存储内容。
4. 对照 [分布式 AXI 契约](distributed_axi.zh-CN.md)、[FFN 排程](ffn67_schedule.zh-CN.md)
   和 [原生兼容说明](native_compatibility.zh-CN.md)。旧 MXM Macro v3 和 VXM compact
   需要迁移到当前指令前端。CModel 周期用于排程和差分验证，不能直接当成新 RTL 实测。
