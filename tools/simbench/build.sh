#!/bin/bash
# Invoke from a benchmark workspace with sources extracted, not a shared
# checkout. See README for the matching runtime harness and fixture manifests.
set -euo pipefail
stage=$1
jobs=${2:-6}
[[ "$stage" =~ ^[a-zA-Z0-9_-]+$ ]]
top="$PWD"
cm_pass="$(cd "$(dirname "$0")" && pwd)"
cm="$top/src/$stage/cm"
rt="$top/src/$stage/rt"
if [[ "$stage" == audit* ]]; then python3 "$cm_pass/instrument.py" "$cm"; fi
cmake -G Ninja -S "$rt" -B "build/$stage" -DFTLPU_CMODEL_DIR="$cm" \
    -DFTLPU_BUILD_COMPILER=OFF \
    -DFTLPU_HARDWARE_CONFIG="$top/src/baseline/cm/config/ftlpu-max-fifo32.json" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_FLAGS_RELEASE="-O3 -DNDEBUG -g1 -fno-omit-frame-pointer" \
    -DFTLPU_DDR_TIMING=BANKED -DFTLPU_EXPERIMENTAL_PAGE_HOLD=ON \
    -DFTLPU_EXPERIMENTAL_VXM_COLUMNS=ON -DFTLPU_EXPERIMENTAL_VXM_FP32_IO=ON \
    -DFTLPU_EXPERIMENTAL_VXM_ALL_SPECIAL=ON
cfg=generated/include/ftlpu/core/hardware_config.hpp
if [[ "$stage" != base ]]; then cmp "build/$stage/$cfg" "build/base/$cfg"; fi
ninja -C "build/$stage" -j"$jobs" resident_stage_pair_runner
cd "build/$stage"
sha256sum runtime/resident_stage_pair_runner "$cfg"
g++ -O2 -std=c++20 -c "$cm_pass/profile_pc.cpp" -o sample.o
ninja -t commands resident_stage_pair_runner | tail -1 | grep ' -o runtime/resident_stage_pair_runner ' | \
    sed 's| -o runtime/resident_stage_pair_runner | -no-pie sample.o -o runtime/runner-profile |' | bash -e
