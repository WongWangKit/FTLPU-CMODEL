"""Compare runtime CTest logs by test name, including actual failure text.

The baseline uses the original tests, plus a separate retest for every binary
that GCC 11 could not build with the original nested default initializer. The
MAX MEM trace assertion is also rechecked with *identical* old test code on
both runners, changing only the duration of the capture. Preserve the raw
outcomes. A changed rejection, a missing test or an unrun candidate fails.
"""
import argparse
from collections import Counter
from pathlib import Path
import json
import re

from collect import file_hash, require


def read_ctest(path):
    log = path.read_text(errors="replace")
    found = re.findall(r"(\d+) tests failed out of (\d+)", log)
    require(len(found) == 1, f"Incomplete log {path}")
    failed, count = map(int, found[0])
    results = {}
    case = re.compile(r"(?m)^\s*\d+/(\d+) Test\s+#\d+:\s+(\S+)\s+\.{2,}\s*"
                      r"(?:\*+\s*)?(Passed|Not Run|Timeout|Failed)\s+[\d.]+ sec[ \t]*$")
    for match in case.finditer(log):
        length, name, status = match.groups()
        require(name not in results and int(length) == count, f"{name} duplicate in {path}")
        item = {"status": status}
        if status == "Failed":
            # Use the complete lines printed by the executable, not the
            # CTest footer or status fields containing wall clock times.
            output = re.split(r"\n +Start +\d+:|\n\d+% tests passed",
                              log[match.end():], maxsplit=1)[0].strip()
            require(bool(output), f"No diagnostic for {name} in {path}")
            item["diagnostic"] = output
        results[name] = item
    require(count == len(results) and failed == sum(v["status"] != "Passed"
            for v in results.values()), f"Missed cases in {path}")
    return results


def counts(rows):
    return dict(Counter(v["status"] for v in rows.values()))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("logs", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--candidate", default="porthotq")
    ap.add_argument("--candidate-window", action="store_true",
                    help="also require a byte-matched widened MEM capture from this build")
    args = ap.parse_args()
    by_hw = {}
    files = {}

    def archive(name):
        path = args.logs / (name + ".log")
        files[path.name] = file_hash(path)
        return path

    for hw in ("lpu32-off", "max-fifo32-on"):
        original = read_ctest(archive("rtall-baseline-" + hw))
        gcc = read_ctest(archive("rtall-portbaseline-" + hw))
        new = read_ctest(archive("rtall-" + args.candidate + "-" + hw + "-all"))
        unbuilt = {k for k, v in original.items() if v["status"] == "Not Run"}
        if hw == "max-fifo32-on":
            name = "gdn_vector32_solve_test"
            diagnostic = "static assertion failed: this mapping uses 32 lanes across all tiles"
            for prefix in ("rtall-baseline-" + hw, "rtall-" + args.candidate + "-" + hw + "-all"):
                require(diagnostic in archive(prefix).read_text(errors="replace"),
                        f"Unexpected GDN build result in {prefix}")
            require(name in unbuilt and new[name]["status"] == "Not Run",
                    "mismatched LPU32-only GDN target")
            unbuilt.remove(name)
        require(gcc.keys() == unbuilt and all(v["status"] in ("Passed", "Failed")
                                             for v in gcc.values()),
                f"GCC 11 retest set mismatch {hw}")
        controls = {**original, **gcc}
        supplemental = {}
        if hw == "max-fifo32-on":
            retry = read_ctest(archive("rt-max-c2c-original"))
            key = "model_session_c2c_io_test"
            require(controls[key]["status"] == "Timeout" and
                    retry == {key: {"status": "Passed"}}, "C2C retry failed")
            supplemental["longer_timeout"] = retry
            controls.update(retry)
            key = "mem_execution_trace_test"
            log = archive("fixedwindow").read_text()
            hashes = re.findall(r"(?m)^([a-f0-9]{64})  [^\n]*?([^/]+)-tagcheck.csv$", log)
            require(len(hashes) == 3 and len({h for h, _ in hashes}) == 1 and
                    set(n for _, n in hashes) == {"rtall-baseline-max-fifo32-on",
                                                   "rtall-limbs2-max-fifo32-on", "hotq"},
                    "MEM trace replay mismatch")
            require(controls[key]["status"] == "Failed" and
                    "traced MEM write did not commit" in controls[key]["diagnostic"],
                    "unexpected old MEM trace result")
            supplemental["extended_capture"] = dict(name=key, sha256=hashes[0][0],
                                                       stages=[n for _, n in hashes])
            if args.candidate_window:
                tag = "rtall-" + args.candidate + "-" + hw + "-all"
                probe = args.logs / (tag + "-tagcheck.csv")
                digest = file_hash(probe)
                require(digest == hashes[0][0], f"MEM window mismatch for {tag}")
                supplemental["extended_capture"]["stages"].append(tag)
                files[probe.name] = digest
            controls[key] = {"status": "Passed"}
        for k, v in controls.items():
            require(new.get(k) == v,
                    f"{hw} {k} changed {v} => {new.get(k)}")
        additions = sorted(set(new) - set(controls))
        require(additions == ["planar_ddr_word_order"] and all(new[k]["status"] == "Passed" for k in additions),
                "new test did not pass")
        by_hw[hw] = dict(original=counts(original), gcc_retest=counts(gcc),
                         supplemental=supplemental, controls=counts(controls),
                         candidate=counts(new), added=additions, compared=len(controls),
                         original_results=original, gcc_results=gcc, results=new)
        print(hw, "raw", counts(original), "matched", counts(controls),
              "candidate", counts(new), additions)
    args.output.write_text(json.dumps(dict(stage=args.candidate, logs=files, targets=by_hw),
                                      indent=2) + "\n")


if __name__ == "__main__":
    main()
