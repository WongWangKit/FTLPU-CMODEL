#!/bin/bash
# One optional GNU PGO build. Run from a fresh benchmark workspace stage.
set -euo pipefail
stage=${1:?usage: profile_build.sh STAGE CPU REFERENCE_FFN_TAG [JOBS]}
cpu=${2:?missing training CPU}
ref=${3:?missing original full-trace FFN tag}
jobs=${4:-4}
[[ "$stage" =~ ^[a-zA-Z0-9_-]+$ && "$stage" != base ]]
[[ "$ref" =~ ^[a-zA-Z0-9_-]+-full$ && "$ref" != train-* ]]
[[ "$jobs" =~ ^[1-9][0-9]*$ && "$cpu" =~ ^[0-9]+$ ]]
test ! -e "build/$stage"
test ! -e "runs/train-$stage-ffn-full"
grep -qx 0 "runs/$ref/exit"
tools="$(cd "$(dirname "$0")" && pwd)"
profile="$PWD/build/$stage/pgo"
bin="build/$stage/runtime"
tag="train-$stage-ffn-full"
mkdir -p logs

/usr/bin/time -v -o "logs/$stage.generate.time" bash "$tools/build.sh" "$stage" "$jobs" generate \
    >"logs/$stage.generate.log" 2>&1
grep -Fq 'set(CMAKE_CXX_COMPILER_ID "GNU")' build/"$stage"/CMakeFiles/*/CMakeCXXCompiler.cmake
export FTLPU_SIM_MXM_THREADS=1
bash "$tools/bench.sh" "$stage" full "$cpu" "$tag" ffn

# Check the instrumented build before replacing its binary. Retain that
# executable and its counters, separate from all throughput measurements.
PYTHONPATH="$tools" python3 -B - "$tag" "$ref" "$profile" <<'PY'
import json
from pathlib import Path
import sys
from collect import read_run, require

root = Path.cwd()
chain = json.loads((root / "fixtures/image/chain.json").read_bytes())
sample, control = [read_run(root, root/"runs"/tag, chain, {}) for tag in sys.argv[1:3]]
require(control["stage"] == "base" and sample["case"] == "ffn", "expected baseline FFN")
require(sample["mode"] == "full" and sample["threads"] == 1, "expected one full-trace training run")
for key in ("case", "mode", "cycles", "cfg", "page_log", "artifacts", "artifact_hash"):
    require(sample[key] == control[key], f"training mismatch in {key}")
require(sample["packages"][0]["output"] == control["packages"][0]["output"], "output")
(Path(sys.argv[3])/"training.json").write_text(json.dumps(sample, indent=2)+"\n")
PY

cp "$bin/resident_stage_pair_runner" "$bin/train-runner"
shopt -s nullglob
counters=("$profile"/*.gcda)
if ((${#counters[@]} == 0)) || [[ -z "$(find "$profile" -name '*cmodel_runtime.cpp.gcda' -size +0c -print -quit)" ]]; then
    echo "Missing GCC counters for runtime execution" >&2
    exit 1
fi
sha256sum "$bin/train-runner" "$profile/training.json" "${counters[@]}" >"$profile/verified.sha256"
/usr/bin/time -v -o "logs/$stage.use.time" bash "$tools/build.sh" "$stage" "$jobs" use \
    >"logs/$stage.use.log" 2>&1
sha256sum "$bin/train-runner" "$bin/resident_stage_pair_runner"
grep -F 'missing-profile' "logs/$stage.use.log" || :
