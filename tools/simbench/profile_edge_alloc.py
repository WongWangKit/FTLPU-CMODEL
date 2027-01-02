"""Insert an optional single-threaded allocation counter around the device edge."""
from pathlib import Path
import sys


def instrument(runtime):
    root = Path(runtime).resolve()
    if any((p / '.git').exists() for p in (root, *root.parents)):
        raise ValueError('instrument a disposable source export')
    path = root / 'runtime/src/runtime/cmodel_runtime.cpp'
    marker = '    tick_(sinks);'
    code = path.read_text()
    if code.count(marker) != 1 or 'simbench_tick_mark' in code:
        raise ValueError('ambiguous or already instrumented physical tick')
    # The ordinary build is linked first. The hook is resolved only when
    # GNU ld includes the allocator wrappers in the diagnostic executable.
    hook = 'extern "C" void simbench_tick_mark(bool) __attribute__((weak));\n'
    scope = """    if (simbench_tick_mark) simbench_tick_mark(true);
    tick_(sinks);
    if (simbench_tick_mark) simbench_tick_mark(false);"""
    path.write_text(hook + code.replace(marker, scope))


if __name__ == '__main__':
    instrument(sys.argv[1])
