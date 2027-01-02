"""The profile-generating runner is a correctness probe, not a timer."""
from pathlib import Path
import tempfile
import unittest

from collect import collect


class ProfileTest(unittest.TestCase):
    def test_exclude_training_before_reading_any_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture = root / "fixtures/image"
            fixture.mkdir(parents=True)
            (fixture / "chain.json").write_text("{}")
            target = root / "report.json"
            with self.assertRaisesRegex(ValueError, "profile collection"):
                collect(root, target, ["train-clockpgo-ffn-full"])
            self.assertFalse(target.exists())
