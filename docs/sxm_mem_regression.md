# SXM 与 MEM 回归

使用仓库内的 [回归脚本](../scripts/run_sxm_mem_regression.py)，需要 Python 3、CMake/CTest 和 C++20 编译器。

```sh
python scripts/run_sxm_mem_regression.py --generator Ninja --compiler clang++ --jobs 3
```

脚本默认对每个机型分别跑 `mem-buffered` 和 `fifo`，合计 6 个 Debug 构建、70 次测试。两种配置仅 `sxm.transpose_architecture` 不同，生成的测试输入和 JUnit 报告均保存在构建目录。
用 `--profiles 32 --architectures fifo` 单独跑 LPU32 的 FIFO 配置，用 `--build-root` 指定输出目录，或用 `--dry-run` 预览命令。

| 配置 | 每种实现的测试数 | 硬件配置文件 |
|---|---:|---|
| LPU16 | 8 | `config/mem-profiles/ftlpu-lpu16.json` |
| LPU32 | 19 | `config/ftlpu-lpu32.json` |
| LPU64 | 8 | `config/mem-profiles/ftlpu-lpu64.json` |

三档都检查以下路径。

- `unit.sxm.single_array` 检查移位寄存器部分装入、交替移位、连续块、空拍、宽度切换、并发 T/P 和逐拍数据。
- `unit.sxm.fifo_transpose` 检查逐 SL 延迟、交换、连续矩阵与空拍、双向 SR、元数据、非法输入、复位和机型选择。
- `unit.core.geometry_encoding` 检查最大 shift、各 SL 输出和排空周期、复位及保留编码拒绝。
- `subsystem.sxm.mem_vector_rotate` 逐拍验证 MEM 对角线读写地址、旋转后的 SR 和目标矩阵的每个字节。FIFO 配置另发完整矩阵转置指令并逐拍检查 SR 输出和 MEM 写回。4×8 配置的 East 侧由 MXM DirectOut 输入，其他用例由 MEM 输入。

三档均覆盖 MEM 位宽、物理译码、上下文容量、多维排程与切片程序。LPU32 还执行 DDR 程序装载、原生 SXM 队列、MEM 端口与阵列、MXM 和 VXM 回归。
这里验证 CModel，未执行 RTL 仿真或综合。
另见 [执行入口与编解码](sxm_instruction_status.md) 和 [时序约定](sxm_scheduling_contract.md)。
