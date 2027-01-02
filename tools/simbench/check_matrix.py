"""Archive CTest, per-edge and randomized DDR differentials from isolated builds.

Run from the benchmark scratch directory. Inputs are immutable logs from
the same build recipes. A pre-existing failure remains a failure, and even
that failure must reproduce its original diagnostic.
"""
from collections import Counter
import argparse
import json
from pathlib import Path
import re
import shutil
import tempfile
from hashlib import sha256

from collect import compare_edges, compare_endpoints, endpoint_coverage, file_hash, require


def ctest(path):
    log = path.read_text(errors="replace")
    summary = re.findall(r'(\d+) tests failed out of (\d+)', log)
    require(len(summary) == 1, f"missing or multiple summaries in {path}")
    cases = re.findall(r'Test\s+#\d+:\s+(\S+)\s+\.{2,}\s*(?:\*+ *)?(\w+)', log)
    require(len(cases) == len(dict(cases)) == int(summary[0][1]), f"incomplete names in {path}")
    failed = sorted(k for k, result in cases if result != "Passed")
    require(len(failed) == int(summary[0][0]), f"mismatched failure count in {path}")
    errors = re.findall(r'VXM combine mismatch[^\r\n]+', log)
    return dict(source=str(path), sha256=file_hash(path), total=len(cases),
                passed=len(cases)-len(failed), failures=failed, messages=errors,
                results=dict(sorted(cases)))


def compare_tests(before, now):
    old, new = ctest(before), ctest(now)
    for case, result in old['results'].items():
        require(new['results'].get(case) == result, f"new outcome for {case}")
    require(old['failures'] == new['failures'] and old['messages'] == new['messages'],
            f"failure delta for {now}")
    if old['failures']:
        require(old['failures'] == ['subsystem.routing.control'] and
                old['messages'] == ['VXM combine mismatch token=0 column=8 observed=16268 expected=16267'],
                f"unknown baseline failure in {before}")
    return dict(original=old, candidate=new, added=sorted(set(new['results'])-set(old['results'])))


def ddr(first, second):
    require(first.stat().st_size > 0 and file_hash(first) == file_hash(second),
            f"DDR history differs in {second}")
    with first.open('rb') as file:
        counts = Counter()
        trials = []
        for line in file:
            key, value = line.split(maxsplit=1)
            counts[key.decode()] += 1
            if key == b"T":
                trials.append(int(value.split(maxsplit=1)[0]))
    require(trials == list(range(32)) and min(counts[k] for k in "AEGCRWX") > 0,
            f"missing coverage in {first}")
    labels = dict(T="trials", A="accepted", E="edges", G="grants", C="completed",
                  R="reads", W="writes", X="resets")
    return dict(paths=[str(first), str(second)], bytes=first.stat().st_size, sha256=file_hash(first),
                **{k: counts[c] for c, k in labels.items()})


def audit(stage, endpoints=False):
    prefix = "auditio-" if endpoints else "audit"
    directory = Path("runs")
    def pair(tag, mode):
        path = directory / f'{prefix}{tag}-{mode}'
        require((path/'exit').read_text().strip() == '0', f'{path} did not finish')
        context = (path/'context.txt')
        if context.is_file():
            run = context.read_text().splitlines()
            require(run[:2] == [prefix+tag, mode] and run[3:5] == [path.name, '12'],
                    f'unmatched measurement case in {context}')
        return path/'edge.bin'
    source = pair("base", "full")
    answer = dict(baseline=str(source), sha256=file_hash(source), bytes=source.stat().st_size)
    require(answer["bytes"] > 0 and answer["bytes"] % 128 == 0, "partial audit")
    answer['cycles'] = answer["bytes"]//128
    variants = []
    controls = []
    for mode in ("full", "off"):
        reference = pair("base", mode)
        require(file_hash(reference) == answer['sha256'], "full and off physical traces differ")
        controls.append(str(reference))
        target = pair(stage, mode)
        compare_edges(reference, target)
        require(file_hash(target) == answer['sha256'], f"audit {mode} digest mismatch")
        variants.append(str(target))
    answer["controls"] = controls
    answer["matched"] = variants
    if endpoints:
        primary = Path(controls[0]+'.issues.tsv')
        details = endpoint_coverage(primary, answer['cycles'])
        details['matched'] = []
        for candidate in controls[1:] + variants:
            path = Path(candidate+'.issues.tsv')
            require(compare_endpoints(primary, path) == details['total'],
                    f'issue count in {path}')
            details['matched'].append(str(path))
        answer['endpoints'] = details
    return answer


def verify_probe(stage, tag):
    """Rebuild the source-only instrumentation and check an aliased trial."""
    from instrument import instrument

    def digest(root):
        h = sha256()
        for path in sorted(root.rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts:
                h.update(path.relative_to(root).as_posix().encode() + b"\0")
                h.update(bytes.fromhex(file_hash(path)))
        return h.hexdigest()

    source = Path("src") / stage
    target = Path("src") / tag
    for root in (source, target):
        for subdir in ("cm/include", "rt/runtime"):
            require((root/subdir).is_dir(), f"missing source {root/subdir}")
    with tempfile.TemporaryDirectory() as temp:
        copied = Path(temp) / "source"
        shutil.copytree(source, copied)
        instrument(copied / "cm")
        require(digest(copied) == digest(target), "observer sources do not match candidate")
    return dict(source=stage, instrumented=tag, original_sha256=digest(source),
                instrumented_sha256=digest(target))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage")
    ap.add_argument("output", type=Path)
    ap.add_argument("--endpoints", action="store_true",
                    help="require auditio- runs with actual SXM and C2C issues on both sides")
    ap.add_argument("--replay-dir", type=Path, default=Path("logs/replay"),
                    help="directory of paired original and candidate DDR logs")
    ap.add_argument("--audit-stage", help="another audit suffix, with verified probe sources")
    ap.add_argument("--baseline", type=Path, nargs=4, default=[
        Path("logs/test-ref32-32v1-ref.log"), Path("logs/test-ref32-32v2-ref.log"),
        Path("logs/test-oldfit-max-fifo32v1-original.log"), Path("logs/oldfitc.log")])
    args = ap.parse_args()
    require(re.fullmatch(r"[A-Za-z0-9_-]+", args.stage), "bad build name")
    configs = ["32v1","32v2","max-fifo32v1","max-fifo32v2"]
    reports = {}
    for config, original in zip(configs, args.baseline):
        log = Path(f"logs/test-{args.stage}-{config}-final.log")
        reports[config] = compare_tests(original, log)
        now = reports[config]["candidate"]
        print(config, now['passed'], '/', now['total'], now['failures'])
    memory = {}
    for machine, label in (("32","test-credit-32v1"), ("max-fifo32","base")):
        prefix = f"{args.replay_dir}/{args.stage}-{label}-"
        memory[machine] = ddr(Path(prefix+'baseline.txt'), Path(prefix+args.stage+'.txt'))
        print(machine, memory[machine]['edges'], 'DDR edges')
    tag = args.audit_stage or args.stage
    require(re.fullmatch(r"[A-Za-z0-9_-]+", tag), "bad audit suffix")
    result = dict(stage=args.stage, ctest=reports, ddr=memory)
    if args.audit_stage:
        require(args.endpoints, "separate audit names require the full issue observer")
        result["probe"] = verify_probe(args.stage, "auditio-" + tag)
    result["audit"] = audit(tag, args.endpoints)
    print(result['audit']['cycles'], 'instrumented device cycles')
    args.output.write_text(json.dumps(result, indent=2)+'\n')


if __name__ == "__main__":
    main()
