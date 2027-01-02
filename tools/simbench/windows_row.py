"""Run one frozen raw-macro FFN request on Windows. One result per directory."""
import argparse
import ctypes
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import socket
import subprocess
import time

from collect import file_hash, require, summation
from row_bench import files, fixture
from row_report import inspect_payload


def resources(proc, seconds):
    """Counters of the runner only. GetProcessTimes reports 100 ns units."""
    class Counters(ctypes.Structure):
        _fields_ = [('size', ctypes.c_uint32), ('faults', ctypes.c_uint32)] + [
            (name, ctypes.c_size_t) for name in
            'peak physical paged_max paged nonpaged_max nonpaged committed committed_max'.split()]

    start, stop, kernel, user = (ctypes.c_uint64() for _ in range(4))
    handle = ctypes.c_void_p(int(proc._handle))
    byref = ctypes.byref
    if not ctypes.windll.kernel32.GetProcessTimes(
            handle, byref(start), byref(stop), byref(kernel), byref(user)):
        raise ctypes.WinError()
    mem = Counters()
    mem.size = ctypes.sizeof(mem)
    if not ctypes.windll.psapi.GetProcessMemoryInfo(handle, byref(mem), mem.size):
        raise ctypes.WinError()
    return dict(seconds=seconds, user=user.value/1e7, system=kernel.value/1e7,
                cpu_pct=round(100*(kernel.value+user.value)/1e7/seconds, 2),
                peak_working_set_kib=mem.peak//1024)


def execute(opts):
    root = Path.cwd()
    folder, plan, proof = fixture(root)
    index = opts.index
    require(0 <= index < len(plan["requests"]), "invalid request index")
    spec = plan["requests"][index]
    package, text = files(folder, proof, index)
    exe = opts.build.resolve()/"runtime/resident_stage_pair_runner.exe"
    cfg = opts.build/"generated/include/ftlpu/core/hardware_config.hpp"
    out = opts.output.resolve()
    inputs = out/"inputs.txt"
    cmd = [str(exe), "--package", str(package), str(inputs), str(out)]
    env = dict(os.environ, FTLPU_SIM_MXM_THREADS=str(opts.threads),
               FTLPU_SESSION_PROGRESS="1", FTLPU_FILE_RUNNER_SXM_ARCHITECTURE="fifo",
               FTLPU_WEIGHT_DDR_LAYOUT="AUTO", FTLPU_PACKAGE_TRACE=opts.mode,
               FTLPU_PACKAGE_TIMING="1")
    host = socket.gethostname()
    ctrl = dict(host=host, platform=platform.platform(), cpu=platform.processor(),
                cfg=file_hash(cfg), runner=file_hash(exe), plan=proof["plan"],
                fixture=file_hash(folder/"proof.json"), rows=spec["live_rows"],
                physical_rows=spec["physical_rows"], argv=cmd, index=index,
                affinity="inherited", load=None, threads=opts.threads, mode=opts.mode,
                priority="below_normal", started=datetime.now(timezone.utc).isoformat())
    out.mkdir(parents=True, exist_ok=False)
    inputs.write_text(text, encoding="utf-8")
    (out/"control.json").write_text(json.dumps(ctrl, indent=2))
    with (out/"run.log").open("xb") as log:
        t = time.perf_counter()
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env,
                                creationflags=(subprocess.BELOW_NORMAL_PRIORITY_CLASS |
                                               subprocess.CREATE_NO_WINDOW))
        status = proc.wait()
        seconds = time.perf_counter() - t
    (out/"exit").write_text(str(status)+"\n")
    require(status == 0, f"runner failed in {out}")
    usage = resources(proc, seconds)
    (out/"time.json").write_text(json.dumps(usage, indent=2))
    record, data = inspect_payload(out, opts.mode, index, proof, ctrl, usage)
    require(len(data) == spec["physical_rows"] * plan["width"] * 2, "output length")
    record.update(ctrl, cps=record["cycles"]/seconds)
    if opts.mode == "full":
        record["windows"] = summation([record["signals"]], spec["live_rows"]*3*5376*14336)
    if opts.reference:
        reference = json.loads((opts.reference/"record.json").read_bytes())
        for key in ("host", "platform", "cpu", "cfg", "fixture", "plan", "mode",
                    "affinity", "priority", "index", "threads", "cycles", "pages",
                    "page_log", "output", "artifacts", "artifact_hash"):
            require(record[key] == reference[key], f"differential mismatch in {key}")
        require((opts.reference/"output0.bin").read_bytes() == data, "raw bit mismatch")
        record["reference"] = str(opts.reference)
        record["speedup"] = reference["seconds"]/seconds
    (out/"record.json").write_text(json.dumps(record, indent=2)+"\n")
    print(out, record["cycles"], usage, record.get("speedup"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("mode", choices=["full", "off"])
    parser.add_argument("index", type=int)
    parser.add_argument("--threads", type=int, default=1, choices=range(1,5))
    parser.add_argument("--reference", type=Path)
    execute(parser.parse_args())
