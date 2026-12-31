# SR 激活量化单元

东、西半片各有一套量化执行队列和一套参数加载队列。量化单元位于 VXM 旁的 `mem.b0` 双向 Stream Register 边界。每个 Superlane 有本地 A、B 两个参数槽，同一 Superlane 的所有 lane 共用所选槽。硬件复位清除两个槽的有效位。每次加载后，参数一直有效，直到该槽被覆盖或硬件复位。

```
参数 SR ──→ 加载指令选择 A / B ──→ 本地参数槽 A、B
                                      │ 执行指令选槽
激活 SR ──→ BF16 / FP32 ──────────────→ 量化、舍入、打包 ──→ 数据目标 SR
                                      └── 该组的原始 scale 编码 ──→ scale 目标 SR
```

## 加载指令 LOAD_SCALE

每条加载指令从 SR 读取一份参数，写入本地指定槽。单字节值在 lane 0，FP32 在 lane 0–3，小端排列。其余有效的填充字节随同一段被消费。表中 SR 编号包含方向，E0–E31 编为 0–31，W0–W31 编为 32–63。

| 位域 | 含义 |
|---|---|
| [0] | 目标槽，0 为 A，1 为 B |
| [2:1] | scale 格式，见下表 |
| [8:3] | 参数源 SR |
| [31:9] | 保留，写 0 |

| 格式码 | 槽内有效参数 | 输入布局 |
|---|---|---|
| 0 | E8M0 组 scale | 源 SR 的 lane 0 |
| 1 | E4M3FN 组 scale | 源 SR 的 lane 0 |
| 2 | FP32 组 scale | 源 SR 的 lane 0–3 |
| 3 | NVFP4 的 E4M3FN 组 scale 和 FP32 张量 scale | 组 scale 在源 SR 的 lane 0，张量 scale 在同方向下一个 SR 的 lane 0–3；起始 SR 不能为 E31 或 W31 |

指令加载正有限的反量化方向 scale。E8M0 的 0x00 表示 2 的 −127 次幂，0xff 为保留编码。E4M3FN 和 FP32 拒绝零、负值及非有限值。NVFP4 的两个参数由一条加载指令同时写入所选槽。

## 执行指令 QUANT

| 位域 | 含义 |
|---|---|
| [2:0] | 模式，见下表 |
| [3] | 激活格式，0 为 BF16，1 为 FP32 |
| [9:4] | 激活源起始 SR，连续读取同方向的 2 或 4 个字节平面，低字节在前 |
| [15:10] | 数据目标 SR，模式 5 为 BF16 低字节 |
| [21:16] | 组 scale 目标 SR，模式 5 为 BF16 高字节。两个目标必须不同 |
| [22] | 本拍使用的参数槽，0 为 A，1 为 B。模式 5 写 0 |
| [31:23] | 保留，写 0 |

| 模式码 | 数据格式 | 每组元素数 | 所需槽格式 |
|---|---|---:|---|
| 0 | FP8 E4M3FN | 32 | E8M0 |
| 1 | FP4 E2M1 | 32 | E8M0 |
| 2 | FP4 E2M1 | 16 | E4M3FN |
| 3 | NVFP4 E2M1 | 16 | NVFP4 双参数 |
| 4 | FP8 E4M3FN | 128 | FP32 |
| 5 | FP32 → BF16 | 一拍内的所有 lane | 无 |

模式 5 要求输入格式位为 1，直接对每个 FP32 输入按最近偶数舍入，保留有符号零，
将 BF16 非规格化结果冲零并保留 NaN 符号、规范化 payload。无需 LOAD_SCALE，
同拍可独立装载参数。两个输出字节按下述 SR 写回延迟同时写入。

VXM 的 `global.bf16_output` 也使用该转换通路，直接接收链尾 FP32 结果，
在固定 SR 对上输出一拍 BF16，无需另发 QUANT 或先把 FP32 写回 SR。

以下分组、scale 和饱和规则适用于模式 0–4。

每条执行指令采样一个 Superlane 的一拍激活，全部 lane 用所选槽处理。普通模式使用组 scale，NVFP4 使用组 scale 与张量 scale 的乘积。数据按最近偶数舍入，溢出和无穷饱和，保留有符号零；NaN 对 FP8 输出 0x7f，对 FP4 输出 0。zero point 固定为 0。

每组第一份打包数据与组 scale 同拍写回两个目标 SR。写回的组 scale 与加载的组 scale **逐位一致**，单字节放在 lane 0，FP32 放在 lane 0–3，其余 lane 置零。NVFP4 的张量 scale 随张量保留，组结果携带其 E4M3FN 组 scale。FP8 每拍输出一段；FP4 对相邻元素按低、高半字节打包，8 lane 下每两拍写满一段。

## 发射、换槽与时序

两条队列均从 SL0 向上传递，相邻 Superlane 相差一拍。每个 Superlane 的约束如下：

- `LOAD_SCALE A` 的下一拍起可执行 `QUANT A`。同拍可执行 `LOAD_SCALE B + QUANT A`，也可执行 `LOAD_SCALE A + QUANT B`。同槽同拍读写、使用无效槽或参数格式不匹配会触发调度错误。
- 组内连续发射，保持选择的槽、模式和 SR 一致。连续多组可复用一个槽。用完 A 的下一拍即可重装 A，即使上一组的数据仍在写回流水里。
- 编译器安排好源 SR 数据与两条指令的到达周期，并避免同拍对同一目标 SR 的多写冲突。当前 CModel 保留原先的输出拍号，`L = ceil(128 / lanes) + 2`。FP8 在采样拍加 L 时写回；FP4 在该包最后一个输入拍加 L 时写回。写回发生在周期末 SR commit，下游下一周期可读。这是模型调度时距。

以下是 8 lane、32 个元素一组的 FP8 调度示例，L 为 18。两组读取 W4/W5，数据写 E10，组 scale 写 E11。

| SL0 周期 | 参数队列 | 执行队列 | 对应写回 |
|---|---|---|---|
| C0 | 从 W12 加载 A | 空 | A 从 C1 可用 |
| C1 | 从 W12 加载 B | 第一组第 1 拍，选 A | C19 写数据和 A 的 scale |
| C2–C4 | 空 | 第一组余下 3 拍，选 A | C20–C22 写数据 |
| C5 | 可为再下一组加载 A | 第二组第 1 拍，选 B | C23 写数据和 B 的 scale |
| C6–C8 | 空 | 第二组余下 3 拍，选 B | C24–C26 写数据 |

## CModel 接口

原生模型分别使用 `model.quant_scale_iq(side).enqueue(load.encode())` 和 `model.quantize_iq(side).enqueue(q.encode())`。每个打开的 fabric 周期调用一次 `model.tick_quantizer(...)`，两条队列可同时发射。整机模型对应 `system.icu().quant_scale_iq(side).push_instruction(load)` 和 `system.icu().quantize_iq(side).push_instruction(q)`。这些接口提供原语编解码及 C++ 调度；部署用的 ProgramImage 与编译器二进制下发仍需集成。

张量 scale 由加载指令预先写入槽位，执行字 [22] 指定槽号。
