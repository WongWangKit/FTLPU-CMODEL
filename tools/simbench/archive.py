"""Recheck timed runs or instrumented controls and bundle their real traces."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from collect import file_hash, read_run, require, trace_files


def check_control(run, base):
    for key in ("case", "mode", "host", "cpu", "cycles", "cfg", "artifact_hash",
                "page_log", "edges", "windows"):
        require(run.get(key) == base.get(key), f"invalid control for {run['name']}: {key}")
    def packages(record):
        return [{k: v for k, v in p.items() if k != "wall_ns"} for p in record["packages"]]
    require(packages(run) == packages(base), f"package mismatch: {run['name']}")
    def counts(record):
        return {k: v for k, v in record.get("endpoints", {}).items() if k != "path"}
    require(counts(run) == counts(base), f"endpoint mismatch: {run['name']}")


def observed(run):
    if "edges" in run:
        yield "edge.bin", run["edges"], 128 * run["cycles"]
    if "endpoints" in run:
        yield "edge.bin.issues.tsv", run["endpoints"]["sha256"], run["endpoints"]["bytes"]


def bundle(root, timing, output, names):
    snapshot = json.loads(timing.read_bytes())
    selected = {r["name"]: r for r in snapshot["runs"] if r["name"] in names}
    require(len(selected) == len(names), "unknown or duplicate timing tag")
    chain = root / "fixtures/image/chain.json"
    require(file_hash(chain) == snapshot["chain"], "fixture manifest changed")
    manifest = json.loads(chain.read_bytes())
    hashes = {}
    sources = {}
    for tag, r in selected.items():
        require(r.get("baseline") in selected,
                "include a matched baseline for each requested run")
        path = root / "runs" / tag
        require((path / "exit").read_text().strip() == "0", f"missing completion {tag}")
        # Re-read the complete traces, including signal intervals. A cached
        # timing file alone must never serve as the validation evidence.
        actual = read_run(root, path, manifest, {})
        for k, value in json.loads(json.dumps(actual, allow_nan=False)).items():
            require(r.get(k) == value, f"changed run {tag}: {k}")
        check_control(r, selected[r["baseline"]])
        # Each observer stream was hashed afresh above. Identical full/off
        # and reference/candidate streams need only one copy in the ZIP.
        for key, digest, size in observed(r):
            require((path/key).stat().st_size == size, f"partial capture {tag}/{key}")
            sources.setdefault(f"captures/{digest}/{key}", path / key)
        for key in ("control", "run.log", "time.txt", "exit", "context.txt"):
            if (path / key).exists():
                sources[f"{tag}/{key}"] = path / key
        sources[f"{tag}/hardware_config.hpp"] = (
            root / "build" / r["stage"] / "generated/include/ftlpu/core/hardware_config.hpp")
        for i, job in enumerate(r["packages"]):
            location = path / job["key"]
            count = len(r["packages"])
            for item in trace_files(location, r["mode"], count, i == count - 1):
                name = item.relative_to(path).as_posix()
                sources[f"{tag}/{name}"] = item
            # Log the numerical hash, without including tensor values.
            require(file_hash(location / "output0.bin") == job["output"], f"changed output {tag}")
    with ZipFile(output, "x", compression=ZIP_DEFLATED, compresslevel=4) as archive:
        for name, path in sorted(sources.items()):
            require(path.is_file() and not path.is_symlink(), f"invalid file {path}")
            hashes[name] = file_hash(path)
            archive.write(path, name)
        archive.writestr("records.json", json.dumps(dict(chain=snapshot["chain"],
            runs=selected, files=hashes), indent=2, allow_nan=False))
    verify(output)


def verify(path):
    with ZipFile(path) as archive:
        info = json.loads(archive.read("records.json"))
        expected = info["files"]
        require(sorted(archive.namelist()) == sorted([*expected, "records.json"]),
                "unexpected file list")
        for name, digest in expected.items():
            actual = sha256()
            with archive.open(name) as part:
                for block in iter(lambda: part.read(1 << 20), b""):
                    actual.update(block)
            require(actual.hexdigest() == digest, f"corrupt file {name}")
        # Compare by relative filename as well as by digest. No normalization
        # of image, pre-execution, pipeline or transport records is permitted.
        # Cross-check the complete relative-name manifest even on the
        # original side so omitting the same file twice cannot pass.
        packages = {tag: {} for tag in info["runs"]}
        for name, digest in expected.items():
            tag, _, relative = name.partition("/")
            if tag in packages and "/" in relative:
                packages[tag][relative] = digest
        for tag, r in info["runs"].items():
            base = r["baseline"]
            require(tag == r["name"] and base in info["runs"], f"invalid tag {tag}")
            control = info["runs"][base]
            require(control["baseline"] == base, f"indirect control {base}")
            check_control(r, control)
            for key, digest, size in observed(r):
                name = f"captures/{digest}/{key}"
                require(expected.get(name) == digest and archive.getinfo(name).file_size == size,
                        f"invalid observer file for {tag}/{key}")
            require(archive.read(tag+"/exit").strip() == b"0", f"failed run {tag}")
            require(expected[tag+"/hardware_config.hpp"] == r["cfg"], f"hardware changed {tag}")
            traces = packages[tag]
            fingerprint = sha256(json.dumps(traces, sort_keys=True).encode()).hexdigest()
            require(len(traces) == r["artifacts"] and fingerprint == r["artifact_hash"],
                    f"capture manifest changed {tag}")
            require(traces == packages[base], f"trace differs {tag}")
            if r["mode"] == "full":
                for p in r["packages"]:
                    require(traces.get(p["key"]+"/runtime.pipeline.csv") == p["trace"],
                            f"missing or modified pipeline {tag}/{p['key']}")
    print(f"verified {len(expected)} files, {len(info['runs'])} runs, SHA256 {file_hash(path)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("tags", nargs="*")
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--timing", type=Path, default=Path("logs/timing.json"))
    args = parser.parse_args()
    if args.tags:
        bundle(args.root.resolve(), args.timing, args.output, args.tags)
    else:
        verify(args.output)
