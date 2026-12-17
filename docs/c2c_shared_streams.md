# Shared C2C Receive Path

See [distributed AXI](distributed_axi.zh-CN.md) for the LPU32 D and Peer bindings on ordinary SRs.

There is no direct-to-SRAM or dedicated-stream receive path:

```text
host -> DDR4 -> C2C DMA -> C2C RX -> ordinary west SR -> MEM Write -> SRAM
```

Each physical `(hemisphere, slice, bank)` owns exactly one MEM ICU, one local
i-MEM, one FIFO, and one program counter. In native mode, ordinary MEM read, write,
and tap instructions share that same program stream with
`MEM_WRITE_SYNC`; there is no C2C sidecar MEM queue or second command context.
`MEM_WRITE_SYNC` occupies two consecutive 96-bit i-MEM words: a synchronization
header followed by the native MEM write template.

The runtime loader inserts the two-word command into the MEM program before
launch. It does not append to or modify local i-MEM after launch. When the
single program counter reaches `MEM_WRITE_SYNC`, that command owns the queue
head and waits for the matching point-to-point notifications from C2C RX.
Later ordinary MEM commands cannot bypass it. The descriptor records the
vector count, destination base/stride, SR ID, and fixed RX-to-MEM transport
latency. Each notification token carries its own relative age counter, starting
at zero and advancing once per ICU tick after dispatch. Its corresponding
`Write` becomes eligible when the age reaches `transport_latency + 1`, including
the registered arrival boundary. The ICU stores and compares no global or
absolute cycle. Consecutive vectors therefore write one per cycle, while a DDR
latency bubble stalls the sole MEM command stream instead of reading an invalid
SR segment.

MEM ports, SR producers and route conflicts still apply. Publication requires
the last tile commit for the matching generation, sequence, slice and bank;
neither RX delivery nor issuing the last write is sufficient.

See [distributed AXI](distributed_axi.zh-CN.md) for the memory service and prefetch contract.
Host `initialize_vector` and `read_vector` access external memory only.
