"""Fault injection for the offline evidence verifier. No simulator dependency."""
from contextlib import redirect_stdout
import copy
from hashlib import sha256
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from archive import verify


def digest(data):
    return sha256(data).hexdigest()


class EvidenceTest(unittest.TestCase):
    def setUp(self):
        self.files = {}
        for tag in ("old", "new"):
            self.files.update({tag + "/exit": b"0\n", tag + "/hardware_config.hpp": b"cfg",
                               tag + "/test/runtime.pipeline.csv": b"runtime"})
        capture = bytes(256)
        self.edge = "captures/" + digest(capture) + "/edge.bin"
        self.files[self.edge] = capture
        trace = {"test/runtime.pipeline.csv": digest(b"runtime")}
        ref = dict(name="old", baseline="old", mode="full", host="one", case="test",
                   cycles=2, cfg=digest(b"cfg"), edges=digest(capture),
                   artifacts=1, artifact_hash=digest(json.dumps(trace).encode()),
                   packages=[dict(key="test", trace=digest(b"runtime"), output="oracle", wall_ns=1)])
        self.runs = dict(old=ref, new=copy.deepcopy(ref))
        self.runs["new"]["name"] = "new"
        self.runs["new"]["packages"][0]["wall_ns"] = 2

    def check(self):
        with TemporaryDirectory() as directory:
            output = Path(directory) / "evidence.zip"
            with ZipFile(output, "x") as z:
                for k, data in self.files.items():
                    z.writestr(k, data)
                z.writestr("records.json", json.dumps(dict(
                    runs=self.runs, files={k: digest(data) for k, data in self.files.items()})))
            with redirect_stdout(io.StringIO()):
                verify(output)

    def test_shared_stream(self):
        self.check()

    def test_wrong_scope(self):
        for key, value in (("edges", "other"), ("cycles", 3), ("mode", "off"), ("host", "two")):
            with self.subTest(key=key):
                self.runs["new"][key] = value
                with self.assertRaisesRegex(ValueError, key):
                    self.check()
                self.runs["new"][key] = self.runs["old"][key]

    def test_missing_issues(self):
        for run in self.runs.values():
            run["endpoints"] = dict(bytes=1, sha256=digest(b"x"))
        with self.assertRaisesRegex(ValueError, "invalid observer file"):
            self.check()

    def test_wrong_output(self):
        self.runs["new"]["packages"][0]["output"] = "bad"
        with self.assertRaisesRegex(ValueError, "package mismatch"):
            self.check()

    def test_incomplete_edges(self):
        self.files[self.edge] = bytes(128)
        with self.assertRaisesRegex(ValueError, "invalid observer file"):
            self.check()

    def test_incomplete_traces(self):
        for tag in self.runs:
            del self.files[tag + "/test/runtime.pipeline.csv"]
        with self.assertRaisesRegex(ValueError, "capture manifest changed"):
            self.check()


if __name__ == "__main__":
    unittest.main()
