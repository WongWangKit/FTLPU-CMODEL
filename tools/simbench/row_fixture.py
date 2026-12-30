"""Freeze C++ row-program artifacts against a previously executed device run.

Only path relocation is allowed, and the archive never needs the source model.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import tarfile

from collect import file_hash, require, sha, trace_files


def pack(folder, verified, archive):
    metadata = folder / "rows.json"
    plan = json.loads(metadata.read_bytes())
    evidence = json.loads(verified.read_bytes())
    require(file_hash(metadata) == evidence["manifest"], "unverified C++ row program")
    require(plan["format"] == "ftlpu.row_program.v1" and plan["dtype"] == "bf16", "row program format")
    require(len(plan["requests"]) == len(evidence["requests"]), "wrong request count")
    root, reference = folder / "rows.json.d", folder / "device/actual"
    sources = {}
    results = []
    oracle = hashlib.sha256()
    offset = 0

    def register(rel, digest):
        name = rel.as_posix()
        if name not in sources:
            f = root / name
            require(f.is_file() and file_hash(f) == digest, f"stale {name}")
            sources[name] = digest
        require(sources[name] == digest, f"conflicting object {name}")
        return name

    for i, (item, check) in enumerate(zip(plan["requests"], evidence["requests"])):
        live, physical = item["live_rows"], item["physical_rows"]
        expected_bytes = live * plan["width"] * 2
        require(0 < live <= physical and item["index"] == i == check["index"]
                and item["byte_offset"] == offset and item["byte_count"] == expected_bytes
                and item["row"] * plan["width"] * 2 == offset
                and item["inputs"] == f"request{i}/inputs.txt"
                and item["package"] == f"m{physical}/model.ftlpum", f"invalid row descriptor {i}")
        prior = reference / f"request{i}"
        program = Path(item["package"])
        program_hashes = {Path(line.split()[-1]).name: line.split()[0]
                          for line in (prior / "program.sha256").read_text().splitlines()}
        package = register(program, program_hashes["model.ftlpum"])
        register(program.with_name("task0.ftlpu"), program_hashes["task0.ftlpu"])
        listed = (root / item["inputs"]).read_text().splitlines()
        fingerprints = (prior / "inputs.sha256").read_text().splitlines()
        require(len(listed) == len(fingerprints) == check["bindings"], f"binding count {i}")
        names = []
        for src, signature in zip(listed, fingerprints):
            digest, old = signature.split(maxsplit=1)
            key = "/".join(src.replace("\\", "/").split("/")[-2:])
            require(re.fullmatch(rf"(?:m{physical}|request{i})/input[0-9]+\.bin", key) and
                    old.endswith("/"+key), f"binding order mismatch {i}")
            names.append(register(Path(key), digest))
        expected = (prior / "output0.bin").read_bytes()
        require(len(expected) == physical * plan["width"] * 2
                and sha(expected[:expected_bytes]) == check["sha256"]
                and sha(expected) == (prior / "output.sha256").read_text().split()[0],
                f"output oracle mismatch {i}")
        oracle.update(expected[:expected_bytes])
        offset += expected_bytes
        traces = {path.relative_to(prior).as_posix(): file_hash(path)
                  for path in trace_files(prior, "full", 1, True)
                  if path.is_relative_to(prior / "task0") or path.name == "runtime.pipeline.csv"}
        require("task0/actual.runtime.ftlpu" in traces and "runtime.pipeline.csv" in traces, "missing historical trace")
        results.append(dict(package=package, bindings=names, output=sha(expected), traces=traces))
    require(offset == 2 * evidence["values"] == 2 * plan["rows"] * plan["width"]
            and oracle.hexdigest() == evidence["output_sha256"], "output chain")
    records = dict(plan=evidence["manifest"], output=oracle.hexdigest(), sources=sources, requests=results)
    with tarfile.open(archive, "x:gz", compresslevel=1) as tar:
        for name in sources:
            tar.add(root / name, arcname=name, recursive=False)
        tar.add(metadata, arcname="rows.json", recursive=False)
        raw = json.dumps(records, sort_keys=True, indent=1).encode()
        info = tarfile.TarInfo("proof.json")
        info.size = len(raw)
        tar.addfile(info, io.BytesIO(raw))
    print(len(sources), len(results), offset // 2, oracle.hexdigest(), file_hash(archive))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("verified", type=Path)
    ap.add_argument("archive", type=Path)
    args = ap.parse_args()
    pack(args.folder, args.verified, args.archive)
