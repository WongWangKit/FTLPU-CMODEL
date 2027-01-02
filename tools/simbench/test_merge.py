"""Reject misleading performance updates before they replace the old reports."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from merge import combine, update


def report():
    control = dict(stage="base", name="base-off", baseline="base-off", case="block1", host="a",
                   cpu="x", mode="off", cycles=10, cfg="chip", seconds=10, threads=1, user=9,
                   system=1, cps=1, speedup=1, rss_kib=100, cpu_pct=100, pages=1, page_log="a",
                   artifacts=1, artifact_hash="tree",
                   packages=[dict(key="q", output="hash", begin=0, end=10, wall_ns=10)])
    run = dict(deepcopy(control), name="test-off", stage="test", seconds=5, cps=2, speedup=2, cpu_pct=200)
    return dict(chain="source", evidence={"source_files": 1}, runs=[control, run])


class MergeTest(unittest.TestCase):
    def test_repeated_control(self):
        data = report()
        joined = combine([data, deepcopy(data)])
        self.assertEqual(data, joined)
        self.assertEqual(len(joined["runs"]), 2)

    def test_controls_are_local(self):
        data = report()
        other = deepcopy(data)
        for r in other["runs"]:
            r["name"] = "second-" + r["name"]
            r["host"] = "b"
            r["baseline"] = "second-" + r["baseline"]
        self.assertEqual(len(combine([data, other])["runs"]), 4)
        other["runs"][1]["baseline"] = "base-off"
        with self.assertRaisesRegex(ValueError, "host"):
            combine([data, other])

    def test_invalid_sample(self):
        for key, value in (("speedup", 3), ("cpu_pct", 2), ("case", "block2"), ("host", "b"),
                           ("page_log", "bad"), ("cfg", "b"), ("mode", "full"),
                           ("artifact_hash", "wrong"), ("baseline", "test-off")):
            data = report()
            data["runs"][1][key] = value
            with self.subTest(key=key), self.assertRaises((ValueError, KeyError)):
                combine([data])
        data = report()
        data["runs"][1]["packages"][0]["output"] = "different"
        with self.assertRaisesRegex(ValueError, "different execution"):
            combine([data])

    def test_audit_is_not_a_benchmark(self):
        data = report()
        audit = dict(deepcopy(data["runs"][0]), name="audit-off", stage="audit-test", edges="1")
        data["runs"].append(audit)
        audit.pop("baseline")
        with self.assertRaisesRegex(ValueError, "audit"):
            combine([data])
        audit.pop("speedup")
        self.assertEqual(len(combine([data])["runs"]), 3)
        data["runs"].append(dict(audit, name="audit2", edges="2"))
        with self.assertRaisesRegex(ValueError, "edge mismatch"):
            combine([data])

    def test_conflicting_update_keeps_report(self):
        with TemporaryDirectory() as temp:
            target, source = (Path(temp)/n for n in ("report.json", "part.json"))
            data = report()
            source.write_text(json.dumps(data))
            self.assertEqual(update(target, [source]), 2)
            old = target.read_bytes()
            for mutation in ("chain", "name", "evidence"):
                changed = deepcopy(data)
                if mutation == "name":
                    changed["runs"][1]["rss_kib"] += 1
                else:
                    changed[mutation] = "other"
                source.write_text(json.dumps(changed))
                with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                    update(target, [source])
                self.assertEqual(target.read_bytes(), old)


if __name__ == "__main__":
    unittest.main()
