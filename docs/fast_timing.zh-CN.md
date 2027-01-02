# 静态执行的 Fast 时序仿真

默认构造仍走 Full。请按同一 profile 和实验开关重新编译 CModel 与 SOFTWARE。当前两种模式均要求 NVX3，旧 NVX1、NVX2 镜像需重新编译。当前兼容范围和配套提交见[主线集成验证](simulation-speed/integration.zh-CN.md)。

## 执行入口

- [C2cDmaSystem](../include/ftlpu/system/c2c_dma_system.hpp) 构造函数在 ProgramLoadConfig 后接受 fast 和可选 StreamWorkspace。独立整机可在第一拍前调用 [TspSliceSystem::enable_fast_timing](../include/ftlpu/system/tsp_slice_system.hpp)。设备一旦开始运行就不能切换模式。常驻调用每次重建设备，仅复用已清空且按模式隔离的 SR 存储。
- Full 继续逐拍执行数值路径。Fast 在同一整机入口启用 [ICU 事件分发](../include/ftlpu/system/icu.hpp)、MEM bank 事件、[SR 段传输](../include/ftlpu/core/stream_events.hpp)、[MXM 波前与返回](../include/ftlpu/mxm/native_timing.hpp)和 [VXM 时序路径](../include/ftlpu/vxm/slice.hpp)。DDR、DMA 和加载器只在安全区间跳过无事件拍。控制器仍须满足发射、同步、背压、提交、写回和排空条件。没有把多拍硬件命令改为单拍完成。
- [激活量化](../include/ftlpu/sr/activation_quantizer.hpp)保留 scale 槽生命周期、分组、打包、消费和输出边沿。[NVX3 分组执行](../include/ftlpu/vxm/group_engine.hpp)保留输入、行标签、列间转发和结果边沿。时序模式省略数值 ALU，不验证输入量化范围，不得读取其结果作模型输出。数据决定的寻址、Routing、TopK 和依赖数值的 LUT 端口共享应使用 Full。
- 调用 start_unit_activity 后从第一个输入装载拍开始累计，末个输出就绪时调用 mark_output_ready。ready_activity 保存至该拍的统计，排除其后的诊断读回。[BusyIntervals](../include/ftlpu/system/unit_activity.hpp)合并按起点排序的半开区间。例如同一资源在 [2,5) 和 [4,7) 忙，共 5 拍。Compute 和 VXM 有效算术槽在当拍发射后采样，HOLD 期间不重复计数。跳过的空拍保留在时钟分母中。

## 历史验收

以下为基线 `641f35b` 的记录，沿用当时的指令格式。

配套 SOFTWARE 基线 6ba7ba4 加本轮改动，MSVC x64 Release，config/ftlpu-lpu32.json，详细 DMA 开，mem-buffered SXM。SOFTWARE 的 CModelRuntime 和 ModelSession 装载前检查目标、队列、分页块、模型包及动态依赖。40 个不同静态程序或模型包逐项对比 Full 和 Fast，7,276,421 拍、各单元忙闲周期、区间数、两个利用率窗口及 447 个执行镜像一致。另测多步 KV、双请求批处理和两组 DDR 交接。具体调用、用例、命令及计数见配套 SOFTWARE 的 runtime/docs/fast_compatibility.zh-CN.md。没有验证动态 MoE、完整多层生成或 RTL 对拍。

以下为同 profile 定向复跑命令。在本轮主构建中使用 SOFTWARE 生成的硬件头和 CModel 静态库，以 MSVC C++20 单独运行对应基线测试，另按实验配置验证列程序。关闭详细 DMA 仅做头文件编译检查。列程序测试分别检查 4096 条未压缩命令的物理容量、字典压缩镜像与逐次发射时刻，保留超容量拒绝用例。

```powershell
$cfg = (Resolve-Path config/ftlpu-lpu32.json).Path
cmake -S . -B out/fast -G Ninja -DCMAKE_BUILD_TYPE=Release -DFTLPU_HARDWARE_CONFIG=$cfg -DFTLPU_DETAILED_DMA=ON -DFTLPU_DDR_TIMING=BANKED -DCMAKE_TRY_COMPILE_CONFIGURATION=Release
cmake --build out/fast --target vxm_native_datapath_test icu_common_barrier_test icu_queue_control_test icu_macro_schedule_test icu_raw_macro_decoder_test activation_quantizer_test quantizer_boundary_test
ctest --test-dir out/fast -R '^(unit.vxm.native_datapath|unit.icu.(common_barrier|queue_control|macro_schedule|raw_macro_decoder)|unit.rtl.activation_quantizer|subsystem.quantizer.boundary)$' --output-on-failure
cmake -S . -B out/columns -G Ninja -DCMAKE_BUILD_TYPE=Release -DFTLPU_HARDWARE_CONFIG=$cfg -DFTLPU_DETAILED_DMA=ON -DFTLPU_DDR_TIMING=BANKED -DCMAKE_TRY_COMPILE_CONFIGURATION=Release -DFTLPU_EXPERIMENTAL_VXM_COLUMNS=ON
cmake --build out/columns --target vxm_column_datapath_test vxm_column_program_test
ctest --test-dir out/columns -R '^(unit.vxm.column_program|subsystem.vxm.column_datapath)$' --output-on-failure
```
