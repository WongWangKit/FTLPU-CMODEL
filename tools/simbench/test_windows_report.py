import copy
import unittest
from windows_report import assemble, reference_match


class MsvcComparisons(unittest.TestCase):
    def setUp(self):
        self.pairs = {}
        for mode in ("full", "off"):
            self.pairs[mode] = []
            for i in range(2):
                r = dict(mode=mode, runner="exe" + str(i), seconds=10 / (i+1), user=4,
                         system=0.5, cpu_pct=45*(i+1), peak_working_set_kib=8192,
                         cps=10*(i+1), host="private-name", priority="below_normal",
                         affinity="inherited", threads=1, platform="Windows", cpu="x64",
                         cfg="hardware", index=2, program="model", plan="graph", fixture="set",
                         rows=32, physical_rows=32, pages=20, page_log="ordered", cycles=100,
                         output="sha", artifacts=4 if mode=="full" else 0,
                         artifact_hash=mode, options={"flags": []}, started="UTC")
                if mode == "full":
                    r.update(windows={"net": 80}, signals={"ready": 93})
                self.pairs[mode].append(r)

    def test_local_speed(self):
        data = assemble(self.pairs)
        self.assertEqual([r["speedup"] for r in data["runs"]], [1,2,1,2])
        self.assertNotIn("private-name", str(data))

    def test_incompatible_controls(self):
        for key in ("runner", "host", "cpu", "artifact_hash", "page_log", "cycles", "windows",
                    "output", "threads", "options", "priority", "mode", "cfg", "program"):
            with self.subTest(key=key):
                mutated = copy.deepcopy(self.pairs)
                mutated["full"][1][key] = "changed"
                with self.assertRaises(ValueError):
                    assemble(mutated)

    def test_other_host_is_only_a_device_check(self):
        row = self.pairs["full"][0]
        control = {**row, "host": "gpu02", "seconds": 0.1, "name": "base"}
        source = {"runs": [{**control, "requests": [{}, {}, control]}]}
        reference_match(source, row)
        for key in ("cycles", "page_log", "pages", "signals", "output"):
            with self.assertRaises(ValueError):
                reference_match(source, {**row, key: "other"})
