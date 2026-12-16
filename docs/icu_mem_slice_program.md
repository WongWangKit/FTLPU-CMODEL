# MEM slice programs

`InstructionControlUnit::enqueue_mem_slice_program(queue, program)` schedules 1 to 16 operations on a single bank queue.
The [iteration domain](icu_mem_stream_nd.md) supplies counts and cycle strides. Set its operand strides to zero and its induction target to `None`.
Each body entry supplies a MEM operation, an issue offset, and row strides.

The host generates one Macro v1 descriptor per plane per entry. The physical frontend issues at most one operation per bank per cycle.
Prime the resulting program using `prime_raw_macro_frontends()`.
[The test](../tests/unit/icu/mem_slice_program_test.cpp) checks interleaved reads and writes at cycles 3 through 8.
