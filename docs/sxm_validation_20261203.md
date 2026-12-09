# SXM 单阵列转置与 MEM 中转验证

日期：2026-12-03。验证对象是本次 CModel 修改；未改 VMODEL RTL，也未进行综合。

## 本次验证

| 配置（SL×lane） | 检查 | 结果 |
|---|---|---|
| 默认 RTL 对齐配置，4×8 | 单阵列转置、固定容量循环平移 | 通过 |
| ftlpu-lpu32，4×8 | 同上；完整 MEM 中转；MEM 阵列；指令编码；量化整机接入 | 5 项通过 |
| 5×8 | 单阵列/平移黑盒；完整 MEM 中转、非 2 次幂回绕 | 2 项通过 |
| 20×16 | 单阵列/平移黑盒；完整 MEM 中转 | 2 项通过 |

单元测试同时运行 T/P，交替改变源/目的方向、1/2 字节宽度、每向量 shift，包含连续小块、插空拍、最后一块单独排空、同拍重复发射拒绝、缺失输入报错和 reset。
检查仅使用模块的指令与 SR 边界，参考结果直接从矩阵坐标/源目的 SL 推导；不调用内部转置函数或查看内部数据阵列。
逐拍检查所有输出 SR 的 valid，以及有效数据的 byte、last、vector_tag。

系统测试沿用 `subsystem.sxm.mem_vector_rotate`，在新默认架构下检查实际 SRAM 地址、输出周期、MEM 源区/目标区的数据、最终普通行读出的完整转置结果。
4×8 East 包含 BF16 MXM 单位矩阵乘输出，其余配置/West 由 MEM 供数。

## 整机配置边界

另外尝试的 3×8、16×20 未进入仿真：前者被已有的 320-byte 参考向量整除约束拦截；后者被原有 MXM 加载/SXM 旧并发流数量与 32 个单方向 SR 的约束拦截。
本次没有为通过测试而修改这些全局硬件约束，不能将这两个配置算作已通过。5×8 覆盖非 2 次幂 SL 数；20×16 覆盖较大的 SL/lane 数。

## 复现

在项目目录运行：

```powershell
cmake -S . -B out/sxm-check -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=clang++ -DFTLPU_HARDWARE_CONFIG="$PWD/config/ftlpu-lpu32.json" -DFTLPU_BUILD_LEGACY_TARGETS=ON
cmake --build out/sxm-check --target sxm_single_array_test sxm_mem_vector_rotate_test mem_array_separated_test geometry_encoding_test quantizer_boundary_test --parallel 4
ctest --test-dir out/sxm-check -R '^(unit.sxm.single_array|subsystem.sxm.mem_vector_rotate|unit.mem.array|unit.core.geometry_encoding|subsystem.quantizer.boundary)$' --output-on-failure
```

5×8/20×16 可复制 `config/ftlpu-lpu32.json`，更改 topology 的 tiles_per_slice / lanes_per_tile；分别设置 mxm.is_columns=1/2，再通过 FTLPU_HARDWARE_CONFIG 选择该配置。

本次默认实例只分配单份局部转置阵列和固定容量 P 对齐流水线。旧 LocalBlocks/WideStreaming 保留为显式兼容选项，相关旧测试显式使用历史实现，不作为新硬件验证成绩。
