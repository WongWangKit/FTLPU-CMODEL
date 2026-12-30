#!/bin/bash
# Relink only. Run this after build.sh, from the same workspace.
set -euo pipefail
stage=${1:?stage}
[[ $stage =~ ^[[:alnum:]_-]+$ ]]
src="$(cd "$(dirname "$0")" && pwd)"
cd "build/$stage"
g++ -O2 -std=c++20 -c "$src/profile_alloc.cpp" -o alloc.o
flags='-no-pie alloc.o -Wl,--wrap=_Znwm,--wrap=_Znam,--wrap=_ZnwmSt11align_val_t,--wrap=_ZnamSt11align_val_t'
ninja -t commands resident_stage_pair_runner | tail -1 | grep ' -o runtime/resident_stage_pair_runner ' | \
    sed "s| -o runtime/resident_stage_pair_runner | $flags -o runtime/runner-alloc |" | bash -e
