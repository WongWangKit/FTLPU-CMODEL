"""Offline verification of wall time, actual launch and device windows.

The evidence ZIPs exclude the input model. Run after the solver has checked
the input and output tensors. No simulator or network connection is needed.
"""
import argparse
import json
from pathlib import Path
import re
import shlex
import zipfile

import archive
import row_archive
from collect import file_hash, measure, require, sha, summation, timings
from row_report import digest


def verify_timer(source, record, argv):
    actual = timings(source)
    for key, value in actual.items():
        require(record[key] == value, f"{source}: timer mismatch in {key}")
    first = source.read_text().splitlines()[0]
    match = re.fullmatch(r'\s*Command being timed: "(.*)"', first)
    require(match and shlex.split(match[1]) == argv, f"{source}: timer command")


def verify_cycles(path, record, *, row_request=False):
    text = path.read_text(encoding="utf-8")
    pages = [line for line in text.splitlines() if "executable page complete:" in line]
    # The row manifest hashes a JSON array. The image bench hashes lines.
    history = digest(pages) if row_request else sha(("\n".join(pages) + "\n").encode())
    require(record["pages"] == len(pages) and record["page_log"] == history,
            f"{path}: weight-page history")
    events = [tuple(map(int, item)) for item in re.findall(
        r"FTLPU package=(\d+) begin=(\d+) end=(\d+) wall_ns=(\d+)", text)]
    require(events and len(events) == len(re.findall(r"host_operations=0\b", text)),
            f"{path}: package coverage")
    cursor = 0
    for index, (ordinal, begin, end, wall) in enumerate(events):
        require(ordinal == index and begin == cursor and end > begin and wall > 0,
                f"{path}: package interval {index}")
        cursor = end
    require(cursor == record["cycles"], f"{path}: missing elapsed cycles")
    return events


def verify_signals(cache, path, digest, cycles, expected):
    # Both ZIP verifiers have already validated every stored file digest.
    key = (digest, cycles)
    if key not in cache:
        cache[key] = measure(path, cycles)
    require(cache[key] == expected, f"{path}: pipeline statistics")


def image_evidence(filename, cache):
    archive.verify(filename)
    with zipfile.ZipFile(filename) as z:
        data = json.loads(z.read("records.json"))
        runs = data["runs"]
        for tag, run in runs.items():
            root = zipfile.Path(z, at=tag + "/")
            control = (root/"control").read_text(encoding="utf-8").splitlines()
            argv = shlex.split(control[6])
            require(control[0].split() == [run["runner"], argv[0]] and
                    control[2] == run["host"] and control[1] == run["started"] and
                    argv[1] == "--package", f"{tag}: control")
            require(argv[0].endswith(f'/build/{run["stage"]}/runtime/resident_stage_pair_runner'),
                    f"{tag}: stage")
            verify_timer(root/"time.txt", run, ["taskset", "-c", run["affinity"], *argv])
            context = root/"context.txt"
            if context.is_file():
                fields = context.read_text().splitlines()
                require(fields[:4] == [run["stage"], run["mode"], run["affinity"], tag]
                        and int(fields[5]) == run["threads"], f"{tag}: launcher")
            else:
                require(run["threads"] == 1, f"{tag}: unrecorded thread count")
            events = verify_cycles(root/"run.log", run)
            require(len(events) == len(run["packages"]) and len(argv) == 2 + 3*len(events),
                    f"{tag}: entry count")
            macs = 0
            for i, job in enumerate(run["packages"]):
                key = job["key"]
                program, inputs, out = argv[2+3*i:5+3*i]
                kind = key.rsplit("/", 1)[1]
                separate = len(events) == 1 and kind in ("attention", "ffn")
                require(program == key + "/model.ftlpum" and out.endswith(f"/runs/{tag}/{key}")
                        and (inputs.endswith(f"/fixtures/standalone/{kind}.txt")
                             if separate else inputs == key + "/launch.txt"), f"{tag}: package {i}")
                require(events[i] == (i, job["begin"], job["end"], job["wall_ns"]),
                        f"{tag}: package metric {i}")
                if run["mode"] == "full":
                    verify_signals(cache, root/key/"runtime.pipeline.csv", job["trace"],
                                   job["end"]-job["begin"], job["signals"])
                if kind == "attention":
                    macs += 320*4*5376*(56*128) + 2*320*320*(56*128)
                elif kind == "ffn":
                    macs += 320*3*5376*14336
            if run["mode"] == "full":
                require(summation([j["signals"] for j in run["packages"]], macs) == run["windows"],
                        f"{tag}: utilization")
            require(round(run["cycles"]/run["seconds"], 3) == run["cps"], f"{tag}: speed")
            if "speedup" in run:
                control_run = runs[run["baseline"]]
                require(run["speedup"] == round(control_run["seconds"]/run["seconds"], 4),
                        f"{tag}: speedup")
    return len(runs)


def row_evidence(filename, cache):
    row_archive.verify(filename)
    count = 0
    with zipfile.ZipFile(filename) as z:
        runs = json.loads(z.read("records.json"))
        for run in runs:
            for j, step in enumerate(run["requests"]):
                def source(name):
                    return zipfile.Path(z, at="sha256/" + run["files"][f"r{j:02d}/" + name])
                ctrl = json.loads(source("control.json").read_bytes())
                for key in ("host", "platform", "cfg", "fixture", "runner", "stage",
                            "threads", "mode", "plan"):
                    require(run[key] == ctrl[key], f"row {j}: control mismatch {key}")
                require(ctrl["index"] == j and ctrl["affinity"] == step["affinity"]
                        and source("exit").read_bytes().strip() == b"0", f"row {j}: execution")
                verify_timer(source("time.txt"), step, ctrl["argv"][4:])
                require(len(verify_cycles(source("run.log"), step, row_request=True)) == 1, f"row {j}: invocation")
                if run["mode"] == "full":
                    digest = step["traces"]["runtime.pipeline.csv"]
                    verify_signals(cache, zipfile.Path(z, at="sha256/"+digest), digest, step["cycles"],
                                   step["signals"])
                count += 1
            steps = run["requests"]
            require(round(100*sum(s["user"]+s["system"] for s in steps)/run["seconds"], 2)
                    == run["cpu_pct"] and max(s["rss_kib"] for s in steps) == run["rss_kib"]
                    and round(run["cycles"]/run["seconds"], 3) == run["cps"],
                    "long sequence totals")
            if run["mode"] == "full":
                require(run["windows"] == summation([s["signals"] for s in steps],
                                                     run["rows"]*3*5376*14336), "row utilization")
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("rows", type=Path)
    parser.add_argument("--receipt", type=Path)
    args = parser.parse_args()
    cache = {}
    result = dict(image_runs=image_evidence(args.image, cache),
                  row_requests=row_evidence(args.rows, cache),
                  distinct_pipelines=len(cache), image_sha256=file_hash(args.image),
                  rows_sha256=file_hash(args.rows))
    text = json.dumps(result, indent=2) + "\n"
    if args.receipt:
        args.receipt.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
