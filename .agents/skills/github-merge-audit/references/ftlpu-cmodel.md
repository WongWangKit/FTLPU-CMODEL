# FTLPU-CMODEL 审计适配

本文件提供仓库导航和验证入口，不替代 `SKILL.md` 的完整源码树唯一性检查与逐提交历史检查。以下路径按适配时的 `93feea4505d5bcea2fe852192e1e71f54e05cde2` 核对；后续审计必须重新读取目标 SHA，路径变更时追踪其替代入口。

## 三层入口分别追踪

| 层次 | 导航起点 | 需要建立的证据 |
|---|---|---|
| 公开块模型 | `include/ftlpu/cmodel.hpp` → `include/ftlpu/rtl/model.hpp` | `ftlpu::CModel` 的实际别名、成员类型，以及通过公开头构造和调用的测试 |
| 整机模型 | `include/ftlpu/system/tsp_slice_system.hpp` | `tick()` 如何调度 MEM/SXM/MXM/VXM、ICU 和流网络，成员对象实际调用哪些实现 |
| 算子/MoE | `include/ftlpu/kernels/native.hpp`、`include/ftlpu/routing/`、整机任务接口 | 算子和任务是否经整机到达预期硬件模型，是否回退到旧核心或宿主数值计算捷径 |

适配时的 MXM 路径为 `TspSliceSystem → ftlpu::Mxm → rtl::MxmCore`：
`include/ftlpu/mxm/mxm.hpp`、`native_mxm.hpp`、`rtl/mxm_core.hpp`。
VXM 从 `include/ftlpu/vxm/slice.hpp` 进入 `rtl::VxmTile` 和控制器。
SXM 从 `include/ftlpu/sxm/slice.hpp` 追踪实际架构选择，确认整机默认值及受支持配置。

- `CModel` 和 `TspSliceSystem` 的 API 边界不同，不能要求两个类型字面相同；需要核查重合功能是否共享预期核心，以及各自入口是否残留另一套算法。
- 多个物理实例、端口适配、调度器和共享计算核心，不因为各自有状态就自动算重复实现；确认状态承担的职责，检查适配层是否又实现了旧算法。
- `include/ftlpu/rtl/` 下的 `.hpp` 是 C++。目录名称不能证明它属于外部 RTL 或已经接入。
- 对 MEM、ICU、DMA 等其他功能，同样从使用它们的整机/程序入口追踪，不能把本表的三个入口误当成只检查 MXM/VXM 的范围限制。

## CMake、配置与测试选择

先读目标版本的 `CMakeLists.txt`、`cmake/FTLPUHardwareConfig.cmake`、当前硬件 JSON 和文档：
`docs/rtl_alignment.md`、`docs/native_mxm_system.zh-CN.md`、`docs/native_vxm_system.zh-CN.md`、`docs/native_compatibility.zh-CN.md`。

1. `ftlpu_cmodel` 是静态库，但大量核心在头文件中；不能因为新头没有列在 `add_library` 的源文件列表里就判断未接入。核对 include 搜索次序、实际依赖文件/预处理输出和成员调用。
2. 核对 `FTLPU_HARDWARE_CONFIG` 以及构建目录生成的 `generated/include/ftlpu/core/hardware_config.hpp`。默认配置为 `config/ftlpu-rtl-lpu32.json`；旧构建缓存可能选择了不同配置或另一个工作区。
3. 记录 `FTLPU_BUILD_EXTENDED_TESTS`、`FTLPU_BUILD_LEGACY_TARGETS`、`FTLPU_BUILD_FULL_SHAPE_TESTS` 等实际值。不能通过关闭扩展测试、切到旧 profile 或只跑历史 codec 来证明当前产品有效。
4. `tests/archive/` 的历史调度、独立 legacy profile 和参考模型需核实用途及保留授权；“默认 OFF”不能自动豁免重复算法。纯编码兼容测试或独立参考答案也不能按名字直接判成第二套正式实现。
5. 检查 `assert` 在所选配置下是否生效：读取目标的编译选项、`NDEBUG`、`-UNDEBUG` 或 `/UNDEBUG`，以及测试是否使用会实际报错的检查。不要只依据文档声称 Release 保留断言。

按影响范围选择已有测试；以下是入口映射，测试通过本身不替代接入证据：

| CTest 名称 | 构建 target | 验证层次 |
|---|---|---|
| `unit.rtl.native` | `rtl_native_test` | 公开 `CModel` 和原生块模型 |
| `subsystem.mxm.native` | `native_mxm_system_test` | 整机 native MXM 与相关任务路径 |
| `subsystem.vxm.native` | `native_vxm_system_test` | 整机 native VXM 与相关任务路径 |
| `kernel.native.projection`、`kernel.native.swiglu` 等 | `native_kernel_test` | 算子经整机运行 |
| `unit.sxm.single_array` | `sxm_single_array_test` | 单阵列 transpose/rotate |
| `subsystem.sxm.mem_vector_rotate` | `sxm_mem_vector_rotate_test` | MEM/SXM 组合 |
| `unit.mem.delay3` | `mem_delay3_test` | MEM 传播时序 |
| `subsystem.program.loader` | `program_loader_test` | 程序装载集成 |

可在已固定目标 SHA 的干净源码快照上使用下面的示例。`../cmodel-audit-build` 必须是本次新建、未被其他版本占用的构建目录；复用名称前检查缓存，不自动删除已有目录。选择本机可用的 C++20 工具链，Ninja/Make 可额外启用 `CMAKE_EXPORT_COMPILE_COMMANDS=ON`。

```text
cmake -S . -B ../cmodel-audit-build -DCMAKE_BUILD_TYPE=Debug -DFTLPU_BUILD_LEGACY_TARGETS=OFF -DFTLPU_BUILD_EXTENDED_TESTS=ON
cmake --build ../cmodel-audit-build --config Debug --parallel 2 --target rtl_native_test native_mxm_system_test native_vxm_system_test native_kernel_test
ctest --test-dir ../cmodel-audit-build -C Debug --show-only=json-v1
ctest --test-dir ../cmodel-audit-build -C Debug --output-on-failure --no-tests=error -R "^(unit\.rtl\.native|subsystem\.(mxm|vxm)\.native|kernel\.native\.(projection|swiglu))$"
```

此示例只是公共/整机入口的起点，不代表 MEM/SXM/DMA/ICU 所有功能都已验证，也不代表发布配置已测试。涉及相应功能时增加对应 target 和用例。用例列表必须包含期望名称；过滤结果为空不是通过。保存配置、实际命令、退出码和日志。

## 历史重点与报告边界

- 同时追踪 `cmodel.hpp` 别名、整机成员及 tick 调用、算子调度、核心头文件、生成配置、CMake target/选项和测试断言。文件未还原而入口或默认配置改回旧路径，也属于回退线索。
- 首尾相同仍检查中间提交。合并结果需与其他父提交比较；必要时沿相关符号的支线追踪。
- 当前版本唯一性与最近提交的回退记录分别给出结论。后续修复不能抹去已确认的历史事件。
- 历史构建如果因 API 已迁移而不兼容，先区分测试入口失效与实现行为回退，不能直接把编译失败或更新期望值当成证明。
- 本次技能发布不构成 CMODEL 代码审计通过。C++ 仿真通过也不代表 VMODEL RTL 对拍、综合或时序验证通过；未运行的验证必须注明。
