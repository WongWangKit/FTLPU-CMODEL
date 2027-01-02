"""Rebuild a local MSVC scalar/AVX2 differential from the four raw runs.

Do not use a Linux process time in this comparison. The previously verified
cold sequence supplies only the device reference and the frozen input identity.
"""
import argparse
import json
from pathlib import Path
import re

from collect import file_hash, require, summation
from row_bench import fixture, files
from row_report import inspect_payload

FORMAT = "ftlpu.simbench.msvc.v1"
COMMON = ("host", "platform", "cpu", "threads", "priority", "affinity", "cfg", "fixture",
          "plan", "index", "rows", "physical_rows", "cycles", "output", "pages", "page_log")
SAME_TRACE = ("mode", "artifacts", "artifact_hash", "signals", "windows")


def check_match(control, sample, names):
    for name in names:
        require(control.get(name) == sample.get(name), "different " + name)


def build_options(exe, scalar):
    cache = exe.parents[1] / "CMakeCache.txt"
    values = dict(re.findall(r"^([A-Z_0-9]+):[A-Z_]+=(.*)$", cache.read_text(), re.M))
    require(values["CMAKE_BUILD_TYPE"] == "Release", "expected Release")
    flags = values["CMAKE_CXX_FLAGS"].split()
    flag = "/DFTLPU_SCALAR_DOT=1"
    require(flags.count(flag) == int(scalar), "unexpected scalar override")
    compiler = Path(values["CMAKE_CXX_COMPILER"])
    require(compiler.name.lower() == "cl.exe", "expected MSVC")
    return dict(compiler=file_hash(compiler), flags=[f for f in flags if f != flag],
                release=values["CMAKE_CXX_FLAGS_RELEASE"], switches={
                    k: v for k, v in values.items()
                    if k.startswith("FTLPU_EXPERIMENTAL_") or k == "FTLPU_DDR_TIMING"})


def verify(directory, mode, scalar, inputs):
    folder, plan, proof = inputs
    require((directory / "exit").read_text().strip() == "0", "failed runner")
    ctrl = json.loads((directory / "control.json").read_bytes())
    index = ctrl["index"]
    require(0 <= index < len(plan["requests"]) and ctrl["mode"] == mode, "invocation")
    spec = plan["requests"][index]
    require(ctrl["plan"] == proof["plan"] and ctrl["fixture"] == file_hash(folder / "proof.json")
            and ctrl["rows"] == spec["live_rows"] and ctrl["physical_rows"] == spec["physical_rows"],
            "frozen input mismatch")
    exe = Path(ctrl["argv"][0])
    cfg = exe.parents[1] / "generated/include/ftlpu/core/hardware_config.hpp"
    require(exe.name == "resident_stage_pair_runner.exe" and file_hash(exe) == ctrl["runner"]
            and file_hash(cfg) == ctrl["cfg"], "changed program or target")
    package, text = files(folder, proof, index)
    names = directory / "inputs.txt"
    require(names.read_text(encoding="utf-8") == text and ctrl["argv"] ==
            [str(exe), "--package", str(package), str(names), str(directory)], "command")
    usage = json.loads((directory / "time.json").read_bytes())
    cpu = usage["user"] + usage["system"]
    require(usage["seconds"] > 0 and cpu > 0 and usage["peak_working_set_kib"] > 0 and
            usage["cpu_pct"] == round(100 * cpu / usage["seconds"], 2), "process counters")
    record, output = inspect_payload(directory, mode, index, proof, ctrl, usage)
    require(len(output) == spec["physical_rows"] * plan["width"] * 2, "wrong byte count")
    record.update(ctrl, cps=record["cycles"] / usage["seconds"])
    if mode == "full":
        record["windows"] = summation([record["signals"]], spec["live_rows"] * 3 * 5376 * 14336)
    saved = json.loads((directory / "record.json").read_bytes())
    check_match(record, saved, record)
    record["options"] = build_options(exe, scalar)
    record["program"] = file_hash(package)
    return record, output


def reference_match(reference, record):
    mode = record["mode"]
    base, = [r for r in reference["runs"] if r["mode"] == mode and r["name"] == "base"]
    check_match(base, record, ("fixture", "plan"))
    req = base["requests"][record["index"]]
    check_match(req, record, ("index", "cycles", "pages", "output", "page_log", "signals"))


def assemble(pairs):
    first = pairs["full"][0]
    out = dict(format=FORMAT, runs=[])
    for key in (*COMMON, "program", "options"):
        if key != "host":
            out[key] = first[key]
    out["windows"] = first["windows"]
    for mode in ("full", "off"):
        base, vector = pairs[mode]
        check_match(base, vector, SAME_TRACE)
        require(base["runner"] != vector["runner"], "need two executables")
        require(base["mode"] == mode and (base["artifacts"] > 0) == (mode == "full"),
                "trace mode mismatch")
        for i, r in enumerate((base, vector)):
            check_match(first, r, (*COMMON, "program", "options"))
            require(r["runner"] == pairs["full"][i]["runner"], "executable changed between modes")
            entry = {k: r[k] for k in ("mode", "runner", "started", "seconds", "user", "system",
                                        "cpu_pct", "peak_working_set_kib", "cps", "artifacts",
                                        "artifact_hash")}
            entry.update(kernel=("scalar", "avx2")[i], speedup=base["seconds"] / r["seconds"])
            out["runs"].append(entry)
    return out


def report(root, groups, reference):
    inputs = fixture(root)
    pairs = {}
    for mode, paths in groups.items():
        records = []
        for i, path in enumerate(paths):
            record, data = verify(path.resolve(), mode, not i, inputs)
            reference_match(reference, record)
            if not i:
                control = data
            require(control == data, "raw output bit mismatch")
            records.append(record)
        pairs[mode] = records
    return assemble(pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rows", type=Path, help="cold sequence reference (rows.json)")
    parser.add_argument("destination", type=Path)
    for option in ("full", "off"):
        parser.add_argument("--" + option, required=True, type=Path, nargs=2,
                            metavar=("SCALAR_DIR", "AVX2_DIR"))
    args = parser.parse_args()
    result = report(Path.cwd(), {"full": args.full, "off": args.off}, json.loads(args.rows.read_bytes()))
    args.destination.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for item in result["runs"]:
        print(item["kernel"], item["mode"], item["seconds"], item["cps"], item["speedup"])
