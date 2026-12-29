"""Recheck selected timings and bundle real runtime evidence without model inputs."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from collect import file_hash, read_run, require, trace_files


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
        require(not r.get("edges") and r.get("baseline") in selected,
                "include a matched timed baseline for each requested run")
        path = root / "runs" / tag
        require((path / "exit").read_text().strip() == "0", f"missing completion {tag}")
        # Re-read the complete traces, including signal intervals. A cached
        # timing file alone must never serve as the validation evidence.
        actual = read_run(root, path, manifest, {})
        for k, value in json.loads(json.dumps(actual, allow_nan=False)).items():
            require(r.get(k) == value, f"changed run {tag}: {k}")
        base = selected[r["baseline"]]
        for key in ("case", "mode", "host", "cpu", "cycles", "cfg", "artifact_hash", "page_log"):
            require(r[key] == base[key], f"invalid control for {tag}: {key}")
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
            data = path.read_bytes()
            hashes[name] = sha256(data).hexdigest()
            archive.writestr(name, data)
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
            require(sha256(archive.read(name)).hexdigest() == digest, f"corrupt file {name}")
        # Compare by relative filename as well as by digest. No normalization
        # of image, pre-execution, pipeline or transport records is permitted.
        for tag, r in info["runs"].items():
            base = r["baseline"]
            for p in r["packages"]:
                prefix = tag + "/" + p["key"] + "/"
                for name, digest in expected.items():
                    if name.startswith(prefix):
                        require(expected.get(base + name[len(tag):]) == digest,
                                f"trace differs: {name}")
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
