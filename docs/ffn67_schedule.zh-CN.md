# LPU32 双缓冲 FFN 排程：CModel 调用与计时

适用于本工作树的 [分布式 AXI](distributed_axi.zh-CN.md) 和历史 XSim E3S4H1（O24、128 个合并接收槽）。这是独立的 **32 行预填充排程**，不替换原有逐帧 Native kernel，不改变已有软件镜像的默认编码。

## 调用边界

[StreamedFfn](../include/ftlpu/kernels/streamed_ffn.hpp) 生成计算区间的 MEM、MXM、VXM 队列。调用者负责 D 加载 / 存回和同步，在提交 ProgramLoader 之前准备输入。不能每段重建系统；上一段产生的 SRAM、DDR 数据及物理时钟要保留。队列地址是半球内 bank 对应的物理 ICU 队列号，不是逻辑 SR。具体调用可查本机 LPU 根目录下 `learn/axi_sr_20261213/scripts/ffn67.cpp`；[定向测试](../tests/kernel/streamed_ffn_test.cpp) 不依赖外置模型文件。

1. 依次执行 24 对 Gate、Up：每段 `projection(false)`，两组 N，每组 18 个 K 块。SR 0 载入量化权重，1/2/3 为 scale 低、高和 zero，4/5 为 BF16 激活，W0..3 输出四个 FP32 字节面。输入仅在第 1 段装入。Q8 页按 bank 0/6/11/12 分块，K 方向反序，行内第 t 个 tile 偏移 2t；每块 38 行。不要再叠加 delay3。参数、Load/DQ、Compute、Backend 起点分别为 96、128、192、215，加上块号乘以 64；缓冲按块号奇偶轮换。
2. 第 49 段使用 `swiglu()`，在空闲时调用 `bind_swiglu(chip.vxm_unit())`，并初始化对应 LUT。两路输入是 Gate / Up 的高 16 位，第二组迟 8 拍。两条链各执行 768 组、间隔 48 拍，保留每次结果的低、高两拍。与此夹具对比时倒数表斜率为 round(32768/(m·(m+1/64)))，m=1+i/64；不能直接沿用旧斜率。VXM 注册输出模式在前沿采样当前半字，不取本拍刚翻转的半字。该选项在 VxmSlice reset 时清除，跨 program 保留；若后续切回直接模式，须在空闲时恢复 `configure_registered_output(false)` 及目的半球。没有改默认 VXM 输出时序。
3. 后续 18 段 `projection(true)`：第 50 段从 SwiGLU 的两个真实输出面偏移 32 B、步长 64 B 读 1536 行，其后复用。每段 48 个 K 块，周期 256，每块 32 次计算、间隔 8。每个激活行以间隔 2 发 4 次，地址步长 0；再跨行递增。只有真实 SRAM 中的高 16 位作为下一段输入。
4. MEM 用 `plan.image(q)` 生成 Macro v1，MXM / VXM 用原 NMX2 / NVX1 加载。仅有 MEM 的规则多命令队列用 1 项 delta 字典和长 run，仍由原解码器逐条展开。显式请求 AffineRun 会拒绝不一致的模板、调度或超界的字典增量；单参数 `encode_mem_macro_image` 仍为逐条模板编码。代码不改变指令 ABI，也不声称历史 RTL 与 CModel 能共用 NMX2 镜像。

## 对拍规则

- 每段按本段 program_start 对齐，不按最终完成时间倒推。MXM 注册状态在时钟沿前读取；`load_active(row)` 包含首次 Load 后仍在传送的列。VXM 的 `issued_stages` 是刚完成的握手，标注在该 tick，而非下一拍。
- RTL 起点为 program_running 首拍，终点为 STORE 首次接受。CModel 终点为 kernel_done 可见，未把 TB 发 STORE 的延迟塞进计算器。两者每段相差 2 拍。该差值和实际 I 链、描述符、写响应差异单列，勿回填逐段常数。
- 旧夹具的 6 个 I 口与此模型 4 条链不同，D 仅按旧方案占用 24–29。不能从该例推断 18/19 机会口、I/D 同拍竞争或实体芯片的收益。结果索引：`learn/axi_sr_20261213/results/cmodel_ffn67_20261216/README.md`。
