#!/bin/bash
set -euo pipefail
root="$PWD"
stage=$1 mode=$2 cpu=$3 tag=$4 limit=${5:-12}
bin="$root/build/$stage/runtime/resident_stage_pair_runner"
out="$root/runs/$tag"
[[ "$tag" =~ ^[a-zA-Z0-9_-]+$ && "$stage" =~ ^[a-zA-Z0-9_-]+$ ]]
mkdir -p "$root/runs"
mkdir "$out"
exec > "$out/control" 2>&1
trap 'echo $? > "$out/exit"' EXIT
[ "$mode" = full ] || [ "$mode" = off ]
if [[ "$tag" == prof* ]]; then
 bin="$root/build/$stage/runtime/runner-profile"
 export SIMBENCH_PC="/tmp/ftlpu-$USER-$tag.pc"
fi
export FTLPU_SESSION_PROGRESS=1 FTLPU_FILE_RUNNER_SXM_ARCHITECTURE=fifo FTLPU_WEIGHT_DDR_LAYOUT=AUTO FTLPU_PACKAGE_TRACE="$mode" FTLPU_PACKAGE_TIMING=1
export LC_ALL=C
if [[ "$stage" == audit* ]]; then export SIMBENCH_EVENT_FILE="$out/edge.bin"; fi
printf '%s\n' "$stage" "$mode" "$cpu" "$tag" "$limit" "${FTLPU_SIM_MXM_THREADS:-1}" >"$out/context.txt"
cd fixtures/image
ulimit -s 65536
args=(--package)
case "$limit" in
attention|ffn)
    args+=("L00/$limit/model.ftlpum" "$root/fixtures/standalone/$limit.txt" "$out/L00/$limit")
    ;;
1|6|12)
for layer in L00 L01;do
 for k in msa attention res1 mlp ffn res2;do
 q=$layer/$k
 args+=("$q/model.ftlpum" "$q/launch.txt" "$out/$q")
 limit=$((limit-1))
 if ((limit==0));then break 2;fi
 done
done
    ;;
*) echo "Expected package count 1/6/12, attention or ffn" >&2; exit 2;;
esac
sha256sum "$bin"
date -u; hostname; uname -a; uptime; cat /proc/cpuinfo|grep -m1 'model name' || true
printf '%q ' "$bin" "${args[@]}"
echo
/usr/bin/time -v -o "$out/time.txt" taskset -c "$cpu" "$bin" "${args[@]}" >"$out/run.log" 2>&1
date -u
if [ -n "${SIMBENCH_PC:-}" ]; then cp "$SIMBENCH_PC" "$out/prof.pc"; fi
