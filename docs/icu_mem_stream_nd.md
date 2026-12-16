# MEM multidimensional schedules

`InstructionControlUnit::enqueue_mem_stream_nd(queue, schedule, instruction)` accepts a host schedule of rank 1 to 3.
The innermost dimension comes first. For each index tuple the issue cycle is the start cycle plus the dot product of indices and cycle strides.
The row is the base address plus the dot product of indices and operand strides.

Each plane of dimension 2 becomes one two-loop Macro v1 descriptor. The assembler sorts descriptors by start cycle within each queue.
The physical program consumes 96-bit i-MEM words. Call `prime_raw_macro_frontends()` before starting the program.
The decoder enforces timing and context capacity. [The test](../tests/unit/icu/mem_stream_nd_test.cpp) checks every issued row and cycle, interleaving, and invalid plane addresses.
