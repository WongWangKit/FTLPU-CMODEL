# ICU Repeat2D scheduling

`Repeat2D` uses the previous functional instruction as `(0, 0)`.
The inner index i varies first. Both counts include the base point.

```text
cycle(o, i) = base_cycle + o * outer_interval + i * inner_interval
delta(o, i) = o * outer_stride + i * inner_stride
```

## Whole-chip scheduling

The [queue builder](../include/ftlpu/icu/distributed_queue.hpp) calls `append_native_copies`
to emit native words and timing NOPs before loading MEM, SXM T/P and VXM control
queues. Each word and NOP occupies local i-MEM. Issue times must increase strictly.
Counts and intervals must be positive. Raw images for those queues reject
`Repeat` and `Repeat2D` descriptors.

`MemAddress` adds delta to the base row within one MEM bank. Every row must fit.
SXM and VXM controls use `None` with zero strides on active dimensions.
Use [MEM multidimensional scheduling](icu_mem_stream_nd.md) for compressed MEM programs,
[NMX2 descriptors](fu_instruction_frontends.zh-CN.md) for MXM and the
[resident controller](native_vxm_system.zh-CN.md) for VXM arithmetic.

## Generic control word codec

The [standalone codec](../include/ftlpu/core/instruction_codec.hpp) uses the
following 96-bit layout. Its field limits apply to explicit control word encoding.

| Bits | Field |
| --- | --- |
| 1:0 | `Extended` control opcode |
| 11:2 | inner_count |
| 21:12 | outer_count |
| 37:22 | inner_interval |
| 53:38 | outer_interval |
| 69:54 | signed inner_stride |
| 85:70 | signed outer_stride |
| 87:86 | induction target |
| 91:88 | extended subtype = 1 |
| 95:92 | reserved |

Counts are `1..1023`, intervals are `1..65535`, and strides are
`-32768..32767`. The outer interval must be greater than the final issue
offset of one inner wave.
