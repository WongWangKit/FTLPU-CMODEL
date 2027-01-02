# NVX3 主线与数值加速集成验证

**已有 NVX1、NVX2 设备程序需要重新编译。** 当前运行器执行 NVX3。默认 Full 计算模型数值，Fast 用于时序统计。两种模式的主机执行时间取决于程序和并发负载。

## 版本与执行入口

本次以 CModel [4e0e4c0](https://github.com/WongWangKit/FTLPU-CMODEL/commit/4e0e4c0e3119fe1e5719d3d67af6dc51405323e9) 的 NVX3 为基础，合并 [84fcb96](https://github.com/WongWangKit/FTLPU-CMODEL/commit/84fcb967d526b82ade92d7d5655c0c175677cc9a) 已验证的 Full 加速、Fast 时序和分布式 DMA。Full 加速包含加速分支至 `abc7af5` 的改动。配套 [SOFTWARE 1a21f77](https://github.com/WongWangKit/FTLPU-SOFTWARE/commit/1a21f77b261c918a986536ea1a89758a4179bb3a) 基于 `7daf0f7`，合入 `d3c1f6b` 的运行时和 H3 编译器。旧 NVX2 构建的[单独回归记录](integration-nvx2.zh-CN.md)和[原分支的加速测量](README.md)保留各自版本和测试条件。

| 模块 | 合并后的执行路径和约束 |
| --- | --- |
| 编译器和装载器 | `ftlpu-compile` 从 Kernel 和 Plan 生成物理排程、raw-macro 程序和模型包。列表达式保留在编译阶段。SOFTWARE 中 `resident_stage_pair_runner --package` 通过 `ModelSession`、`CModelRuntime::load_impl` 装载，直接装载和定时装载均受镜像格式、队列与硬件容量检查。 |
| VXM | [程序字典和解码](../../include/ftlpu/vxm/program.hpp) 经 `VxmProgramQueue::install_image` 接入 [Slice](../../include/ftlpu/vxm/slice.hpp)。本地流经原生 Tile 执行，分组指令进入 [VxmGroupEngine](../../include/ftlpu/vxm/group_engine.hpp)，独立调度的波形进入 [VxmWaveEngine](../../include/ftlpu/vxm/group_wave_engine.hpp)。两种分组路径在 Full 模式复用 [basic_lanes](../../include/ftlpu/vxm/column_vector.hpp)，对支持的 16 lane 运算按主机能力选择 AVX-512 或标量计算。旧列执行器不再参与装载。本次用旧 FFN 实际镜像调用新版 ICU 导出器，得到 `expected NVX3 image`。 |
| MXM | NMX2 经 [整机分发](../../include/ftlpu/system/mxm_dispatch.hpp)和 [native_core](../../include/ftlpu/mxm/native_core.hpp) 执行。Full 保留 [packet_cell](../../include/ftlpu/mxm/packet_cell.hpp) 的分组计算及标量回退。线程数和可用 SIMD 影响主机耗时，硬件的 Load、Compute、Backend 仍各自按原时刻发令。 |
| ICU、MEM、SR、SXM | [整机](../../include/ftlpu/system/tsp_slice_system.hpp) 和 [ICU](../../include/ftlpu/system/icu.hpp) 保留主机侧活动队列、空闲跳过、循环缓冲和路由加速。转置直送时，编译器按 SXM 实际发令、首个输出延迟和至 VXM 输入的传播时间固定两字节采样，保护物理整字的尾部。冲突或缺失半字会被拒绝。 |
| DDR、C2C | 保留所选硬件配置的 DDR 时序与 DMA 端口约束。LPU32 分布式全宽传输受固定 W29 的传播时间限制。单目标可选其他流时也要等同一队列最后一个 delay3 superlane 完成。 |
| 计时 | [Fast](../fast_timing.zh-CN.md) 显式开启，省去数值工作。数值、实际流水和 ICU 按 Full 验证，另对照两模式统计。 |

例如，第一个 H3-Image 归一化包从设备第 29163 拍开始执行，首条 NVX3 指令接受拍为 406，实际流水的接受事件在第 29569 拍。544 行 FFN 首装 20061 拍，第一条 NVX3 接受拍为 15817，此前有 2498 拍计算冻结，实际接受事件在第 38376 拍。计入每个实际冻结区间后复核完整时间轴。

## 验证范围

Linux gpu01，GCC 11.4，Release，BANKED DDR。CModel 扩展 CTest 在详细 DMA 的 LPU32 通过 75/75，MAX FIFO32 通过 74/74。SOFTWARE 运行时选测分别通过 36/36 和 24/24，MAX 编译器通过 7 项基础测试和 `projected_head_columns_test`。Windows x64 MSVC Release 两档各通过 7 项 CModel 专项，MAX 通过 10 项编译器和运行时冒烟测试。未运行其余 SOFTWARE 全套用例、RTL 对拍或综合。

模型使用 MAX FIFO32、SOFTWARE 的 `FTLPU_EXPERIMENTAL_PAGE_HOLD=ON`、主机 4 个 MXM 线程。重新编译两个 W8A16 样本，未修改模型精度、阈值或正式验收基线。两个样本均无跨请求持久状态。

| 范围 | 含外存拍数 | MXM / VXM / 逻辑 MAC | 净拍数 | MXM / VXM / 逻辑 MAC | 纯等页 | 末次诊断回读 |
| --- | ---: | --- | ---: | --- | ---: | ---: |
| H3 第 0 层 FFN，544 行 | 342726 | 91.0698% / 2.4206% / 89.5984% | 316293 | 98.6807% / 2.6229% / 97.0863% | 6372 | 20671 |
| H3-Image 第 0 步，前两层 S320 | 1978191 | 31.8465% / 2.1298% / 30.7999% | 768466 | 81.9794% / 5.4826% / 79.2852% | 207960 | 26008 |

- 两个含外存窗口分别为 `[0,342726)` 和 `[0,1978191)`，从首个输入开始装载到最终输出就绪，包括中间包之间的 DDR 交接。净窗口取实际设备调用区间并集，扣除标记为等页且无 MXM、VXM 有效运算的周期。FFN 首装 20061 拍。两层总装载 494333 拍，段间回存 507432 拍。
- [流水采集工具](../../tools/simbench/collect.py)按 4 个 MXM、16 个基本 ALU 和 8 个 SFU 统计。FFN 对应 MXM/VXM 有效槽拍 1248480/199104，两层为 2519936/1011172。逻辑 MAC 按张量计算量除以 `4 × 320 × 320 × 窗口拍数`。NVX2 存档仍使用 16 个向量槽，两代 VXM 百分比不能直接横比。
- FFN 取 14896 行序列的第 23 号请求，逻辑行从 14352 开始。官方权重量化，合成 BF16 激活，输入输出 `[544,5376]`，中间宽度 14336。复用已核对的旧 Plan，重建 229 个物理绑定对应的程序，运行时使用该请求的实际激活。输出和原生顺序参考逐位一致，SHA-256 为 `a743ffd3760fcc37c70e5feb511e8dbfff9eef77a37ac084d1ea4d0bb0b7e090`。
- H3-Image 用冻结的第 0 步第 0、1 层。每层依次运行调制、Attention、残差、调制、FFN、残差，12 个包在一个会话内通过设备 DDR 交接真实输出。核对 752 项来源记录和 1198 个绑定。四个归一化包的增益从按 token 重复的表改为单行，对照每段 320 个有效通道和末段 256 个有效通道，按新版顺序绑定。12 处输出逐位符合原生参考。最终 BF16 `[320,5376]` 的 SHA-256 为 `c5f96f3f9b128d6fef318d14434aa5d2a241ea86e2322b2b1aeb2c82bf7631d7`。未测试其余层、第二步或 VAE。
- 关闭和开启完整追踪时全部输出、逐包起止时刻一致。解码 13 个程序的 33 份实际计算指令镜像，逐拍核对 3768416 个 MXM Compute 槽拍和 1434 个 NVX3 接受时刻。另用 `--stats-json` 对照，Full 和 Fast 每段的设备计数相同。主机耗时不参与相等检查。
- 本次关闭追踪 / 完整追踪耗时分别为 FFN 53.00 / 54.84 秒，前两层 164.28 / 175.34 秒。对比预集成 NVX2 包，同输入 FFN 含外存增加 44 拍、净增加 20 拍，两层含外存减少 240317 拍、净减少 104032 拍。跨版本差异包含重新编译和换代，不能用来推断主机加速比。

## 复现

在两个仓库的父目录中用 Bash 执行。使用新目录和同一目标构建两个仓库。运行前将 `package` 和 `launch` 指向配套编译器重新生成的 NVX3 模型包和物理输入清单。若使用[旧冻结样本](../../tools/simbench/README.md)，应从 Kernel 重新出包，并按当前 `graph_plan.json` 核实布局。LPU32 改用 `ftlpu-lpu32.json`、`FTLPU_DETAILED_DMA=ON` 和 `FTLPU_EXPERIMENTAL_PAGE_HOLD=OFF`。

```bash
set -eu
ulimit -s 65536
cm="$PWD/FTLPU-CMODEL"
sw="$PWD/FTLPU-SOFTWARE"
opts=(-G Ninja -DCMAKE_BUILD_TYPE=Release -DFTLPU_DDR_TIMING=BANKED
      -DFTLPU_HARDWARE_CONFIG="$cm/config/ftlpu-max-fifo32.json"
      -DFTLPU_DETAILED_DMA=OFF)
cmake -S "$cm" -B check-cm "${opts[@]}" -DFTLPU_BUILD_EXTENDED_TESTS=ON
cmake --build check-cm --parallel 4
ctest --test-dir check-cm --output-on-failure
cmake -S "$sw" -B check-sw "${opts[@]}" -DFTLPU_CMODEL_DIR="$cm" \
  -DFTLPU_BUILD_COMPILER=OFF -DFTLPU_EXPERIMENTAL_PAGE_HOLD=ON
cmake --build check-sw --parallel 4 --target resident_stage_pair_runner ftlpu_icu_program_export
runner="$PWD/check-sw/runtime/resident_stage_pair_runner"
export FTLPU_SIM_MXM_THREADS=4 FTLPU_PACKAGE_TIMING=1
export FTLPU_FILE_RUNNER_SXM_ARCHITECTURE=fifo FTLPU_WEIGHT_DDR_LAYOUT=AUTO
for trace in off full; do
  FTLPU_PACKAGE_TRACE="$trace" "$runner" --package "$package" "$launch" "check-$trace"
done
cmp check-off/output0.bin check-full/output0.bin
sha256sum check-full/{output0.bin,runtime.pipeline.csv,task0/actual.runtime.ftlpu}
check-sw/runtime/ftlpu_icu_program_export check-full/task0/actual.runtime.ftlpu check-icu \
  --compute-imem-segments --pre-execution-dir check-full/task0/actual.pre_execution
for mode in full fast; do
  FTLPU_PACKAGE_TRACE=off "$runner" --sim-mode "$mode" --stats-json "check-$mode.json" \
    --package "$package" "$launch" "check-timing-$mode"
done
```

两层用例在同一个 `--package` 后按清单顺序提供 12 组三元参数。输入、权重和原始运行数据不随源码发布。本轮验证包 `main-nvx3-verification.zip` 的 SHA-256 为 `29af7328810a3d340b523f74562843758309460c88e4f249f2919b1926acef34`。其中 `verification.json` 汇总结果，`verify_runtime.py` 按实际冻结时段将发令映射到设备流水，`MANIFEST.json` 列出 7340 项摘要。

本次编译器 SHA-256 为 `9cce194058b394ed17b0b0df593a9e8b1f409b7f034cd0f50b7a30baaab2b2aa`，运行器为 `9009dcfc2b9b8faf6ae732dfb8cfdef1591660735fb9ecde0c84629dd8276c91`。
