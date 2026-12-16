# SXM host scheduling

`enqueue_sxm_transpose_tile_program` accepts `LocalTranspose` on either target or `FifoTranspose` on a `fifo` target, and
`enqueue_sxm_permute_tile_program` accepts one `VectorRotate`.
The [host scheduler](../include/ftlpu/icu/distributed_queue.hpp) expands
each schedule into 96-bit native instructions and intervening NOPs on the
corresponding T or P queue.

A schedule has one or two dimensions. Issue cycles follow
`start_cycle + i * cycle_strides[0] + j * cycle_strides[1]` with j zero
for a one-dimensional schedule. Source, destination, width and shift stay
fixed. Operand strides must be zero. Use separate instructions to change shift.
Each queue appends instructions in program order.

The [queue test](../tests/unit/icu/sxm_tile_program_test.cpp) issues a rotation
at cycles 4, 6, 8, 15, 17 and 19 using counts 3 and 2 and strides 2 and 11.
Space `LocalTranspose` issues by at least L cycles and `FifoTranspose` issues by at least S×L cycles. Drain the current path before switching between whole-matrix FIFO and local T/P operations. See the
[SXM timing contract](sxm_scheduling_contract.md).
