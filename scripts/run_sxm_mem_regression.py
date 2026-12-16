#!/usr/bin/env python3
"""Portable, bounded SXM/MEM regression; outputs stay under ignored build*/.

Uses only the Python standard library, CMake, CTest and a configured C++ compiler.
Does not fetch, commit, push, modify source files, or invoke RTL/EDA tools.
"""

import argparse
from datetime import datetime, timezone
from itertools import product
import json
from pathlib import Path
import re
import subprocess
import time


STREAM_TESTS = [
    ("sxm_single_array_test", "unit.sxm.single_array"),
    ("sxm_fifo_transpose_test", "unit.sxm.fifo_transpose"),
    ("sxm_mem_vector_rotate_test", "subsystem.sxm.mem_vector_rotate"),
    ("geometry_encoding_test", "unit.core.geometry_encoding"),
    ("icu_raw_macro_decoder_test", "unit.icu.raw_macro_decoder"),
    ("icu_macro_schedule_test", "unit.icu.macro_schedule"),
    ("icu_mem_stream_nd_test", "unit.icu.mem_stream_nd"),
    ("icu_mem_slice_program_test", "unit.icu.mem_slice_program"),
]
LPU32_TESTS = [
    ("program_loader_test", "subsystem.program.loader"),
    ("icu_sxm_tile_program_test", "unit.icu.sxm_tile_program"),
    ("mem_port_test", "unit.mem.port"),
    ("mem_array_separated_test", "unit.mem.array"),
    ("mem_replay_copy_test", "unit.mem.replay_copy"),
    ("mem_sync_read_test", "unit.mem.sync_read"),
    ("mem_array_r1_test", "unit.mem.array_r1"),
    ("mem_read_mode_test", "unit.mem.read_mode"),
    ("vector_roundtrip_test", "unit.mem.vector_roundtrip"),
    ("native_vxm_system_test", "subsystem.vxm.native"),
    ("native_mxm_system_test", "subsystem.mxm.native"),
]


def main():
    repo = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profiles", nargs="+", type=int, choices=[16, 32, 64], default=[16, 32, 64])
    p.add_argument("--architectures", nargs="+", choices=["mem-buffered", "fifo"],
                   default=["mem-buffered", "fifo"])
    p.add_argument("--run-id", default=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ"))
    p.add_argument("--build-root", type=Path, default=repo / "build-sxm-mem-regression")
    p.add_argument("--generator", help="CMake generator; omit to use the environment/platform default")
    p.add_argument("--compiler", help="optional CMAKE_CXX_COMPILER")
    p.add_argument("--make-program", help="optional CMAKE_MAKE_PROGRAM")
    p.add_argument("--cmake", default="cmake")
    p.add_argument("--ctest", default="ctest")
    p.add_argument("--cmake-arg", action="append", default=[], help="extra argument, e.g. --cmake-arg=-DNAME=value")
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--timeout", type=int, default=900, help="seconds per configure/build/test step")
    p.add_argument("--dry-run", action="store_true", help="print commands without creating files or running tools")
    a = p.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", a.run_id) or a.jobs < 1 or a.timeout < 1:
        p.error("invalid run-id, jobs or timeout")
    if len(set(a.profiles)) != len(a.profiles):
        p.error("duplicate profiles")
    if len(set(a.architectures)) != len(a.architectures):
        p.error("duplicate architectures")
    output = a.build_root.resolve() / a.run_id
    records = []
    if not a.dry_run:
        output.mkdir(parents=True, exist_ok=False)

    def run(name, command):
        print(name + ": " + json.dumps(command), flush=True)
        if a.dry_run:
            return
        (output / (name + "_command.json")).write_text(json.dumps(command, indent=2), encoding="utf-8")
        start = time.monotonic()
        error = None
        code = None
        try:
            with (output / (name + ".log")).open("w", encoding="utf-8") as log:
                code = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=a.timeout).returncode
        except (OSError, subprocess.TimeoutExpired) as exc:
            error = str(exc)
        records.append(dict(step=name, exit_code=code, error=error, seconds=round(time.monotonic()-start, 2)))
        (output / "summary.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
        if code != 0 or error:
            raise RuntimeError(f"{name} failed: {error or code}; inspect {output / (name + '.log')}")
        print(name + ": PASS", flush=True)

    for profile, architecture in product(a.profiles, a.architectures):
        name = f"p{profile}_{architecture}"
        build = output / name
        source = repo / ("config/ftlpu-lpu32.json" if profile == 32 else f"config/mem-profiles/ftlpu-lpu{profile}.json")
        # Exercise exactly the same geometry with either SXM. Keep test inputs
        # in the ignored run directory and never edit a checked-in profile.
        config = output / f"{name}.json"
        if not a.dry_run:
            target = json.loads(source.read_text(encoding="utf-8"))
            target["sxm"]["transpose_architecture"] = architecture
            config.write_text(json.dumps(target, indent=2) + "\n", encoding="utf-8")
        tests = STREAM_TESTS + (LPU32_TESTS if profile == 32 else [])
        configure = [a.cmake, "-S", str(repo), "-B", str(build)]
        if a.generator:
            configure += ["-G", a.generator]
        if a.compiler:
            configure += ["-DCMAKE_CXX_COMPILER=" + a.compiler]
        if a.make_program:
            configure += ["-DCMAKE_MAKE_PROGRAM=" + a.make_program]
        configure += a.cmake_arg + ["-DCMAKE_BUILD_TYPE=Debug", "-DFTLPU_BUILD_EXTENDED_TESTS=ON", "-DFTLPU_HARDWARE_CONFIG=" + str(config)]
        run(f"{name}_configure", configure)
        run(f"{name}_build", [a.cmake, "--build", str(build), "--config", "Debug", "--parallel", str(a.jobs),
                               "--target", *[target for target, _ in tests]])
        regex = "^(" + "|".join(re.escape(name) for _, name in tests) + ")$"
        run(f"{name}_ctest", [a.ctest, "--test-dir", str(build), "-C", "Debug", "-R", regex, "-V",
                               "--no-tests=error", "--timeout", str(a.timeout),
                               "--output-junit", str(output / f"{name}_ctest.xml")])
    print("DRY RUN only" if a.dry_run else "PASS: " + str(output), flush=True)


if __name__ == "__main__":
    main()
