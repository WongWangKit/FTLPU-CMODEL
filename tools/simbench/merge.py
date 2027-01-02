"""Join collect.py reports without changing a measurement or choosing a new control.

Inputs must be collected with --verify-sources. This checks the consistency of
the reported data. The raw traces themselves are checked by check_receipts.py.
"""
import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from archive import check_control
from collect import require, summation


def verify_runs(runs):
    controls, execution, traces, edge_logs, endpoints = {}, {}, {}, {}, {}
    index = {r["name"]: r for r in runs}
    require(runs and len(index) == len(runs), "missing or repeated run")
    for name, r in index.items():
        case = (r["cfg"], r["case"])
        trace = (*case, r["mode"])
        require(r["mode"] in ("full", "off") and r["packages"], name + ": incomplete")
        require(r["seconds"] > 0 and r["rss_kib"] > 0 and r["threads"] > 0 and
                round(r["cycles"]/r["seconds"], 3) == r["cps"] and
                round(100*(r["user"]+r["system"])/r["seconds"], 2) == r["cpu_pct"],
                name + ": inconsistent timing")
        edge, parts, output = 0, [], []
        for p in r["packages"]:
            require(p["begin"] == edge and p["end"] > edge and p["wall_ns"] > 0, name + ": gap")
            edge = p["end"]
            output.append((p["key"], edge, p["output"]))
            if r["mode"] == "full":
                parts.append(p["signals"])
                require(p["trace"], name + ": no trace")
            else:
                require("signals" not in p and "trace" not in p, name + ": unexpected trace")
        require(edge == r["cycles"], name + ": wrong cycle count")
        if parts:
            w = r["windows"]
            require(w == summation(parts, w["logical_mac"]) and
                    w["total"]["cycles"] + w["diagnostic"] == edge, name + ": windows")
        else:
            require("windows" not in r, name + ": mixed trace modes")
        result = (r["pages"], r["page_log"], output)
        require(execution.setdefault(case, result) == result, name + ": different execution")
        files = (r["artifacts"], r["artifact_hash"], r.get("windows"),
                 [p.get("trace") for p in r["packages"]])
        require(traces.setdefault(trace, files) == files, name + ": different trace")

        audit = "edges" in r
        require(audit == r["stage"].startswith("audit"), name + ": wrong audit class")
        if audit:
            require("speedup" not in r and edge_logs.setdefault(case, r["edges"]) == r["edges"],
                    name + ": audit timing or edge mismatch")
            if r["stage"].startswith("auditio-"):
                issues = r["endpoints"]
                signature = (issues["sha256"], issues["counts"], issues["total"])
                require(sum(issues["counts"].values()) == issues["total"] and
                        endpoints.setdefault(case, signature) == signature, name + ": issues")
        require(audit or "endpoints" not in r, name + ": unexpected audit")
        if not r.get("baseline"):
            require(audit and "speedup" not in r, name + ": missing control")
            continue
        baseline = index.get(r["baseline"])
        expected = "auditio-base" if r["stage"].startswith("auditio-") else "auditbase" if audit else "base"
        require(baseline and baseline["stage"] == expected and
                baseline.get("baseline") == baseline["name"], name + ": unmatched control")
        check_control(r, baseline)
        group = (*trace, r["host"], expected)
        require(controls.setdefault(group, baseline["name"]) == baseline["name"],
                name + ": ambiguous control")
        if not audit:
            require(r.get("speedup") == round(baseline["seconds"]/r["seconds"], 4),
                    name + ": wrong speedup")


def combine(snapshots):
    runs = {}
    chain = evidence = None
    for data in snapshots:
        require(data.get("chain") and data.get("evidence"), "collect with --verify-sources")
        if chain is None:
            chain, evidence = data["chain"], data["evidence"]
        require((chain, evidence) == (data["chain"], data["evidence"]), "different fixtures")
        require(data.get("runs"), "empty batch")
        for r in data["runs"]:
            require(runs.setdefault(r["name"], r) == r, "changed record " + r["name"])
    ordered = [runs[k] for k in sorted(runs)]
    verify_runs(ordered)
    return dict(chain=chain, runs=ordered, evidence=evidence)


def update(destination, sources):
    paths = ([destination] if destination.exists() else []) + list(sources)
    data = combine(json.loads(p.read_bytes()) for p in paths)
    payload = (json.dumps(data, indent=2, allow_nan=False) + "\n").encode()
    file = NamedTemporaryFile(dir=destination.parent, delete=False)
    tmp = Path(file.name)
    try:
        with file:
            file.write(payload)
        if destination.exists():
            tmp.chmod(destination.stat().st_mode & 0o777)
        tmp.replace(destination)
    finally:
        tmp.unlink(missing_ok=True)
    return len(data["runs"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("sources", type=Path, nargs="+")
    args = parser.parse_args()
    print(update(args.destination, args.sources), "validated runs")
