"""Tamper cases for the independent ZIP receipt checker."""
from pathlib import Path
import tempfile
import unittest

from check_receipts import verify_cycles, verify_timer
from collect import sha, timings
from row_report import digest


class ReceiptTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.file = Path(temp.name)/"log"

    def test_timed_command_and_usage(self):
        self.file.write_text("""Command being timed: "taskset -c 4 runner --package"
User time (seconds): 56.11
System time (seconds): 3.42
Elapsed (wall clock) time (h:mm:ss or m:ss): 1:02.35
Voluntary context switches: 11
Involuntary context switches: 21
Maximum resident set size (kbytes): 2048
Exit status: 0
""")
        argv = "taskset -c 4 runner --package".split()
        reference = timings(self.file)
        self.assertEqual(reference["seconds"], 62.35)
        verify_timer(self.file, reference, argv)
        for field in reference:
            changed = {**reference, field: 0}
            with self.assertRaisesRegex(ValueError, field):
                verify_timer(self.file, changed, argv)
        with self.assertRaisesRegex(ValueError, "timer command"):
            verify_timer(self.file, reference, argv[:-1])

    def test_elapsed_edges_and_pages(self):
        page = "executable page complete: 12"
        log = page + "\nhost_operations=0\nFTLPU package=0 begin=0 end=13 wall_ns=101\n"
        self.file.write_text(log)
        ref = dict(cycles=13, pages=1, page_log=sha((page+"\n").encode()))
        self.assertEqual(verify_cycles(self.file, ref), [(0, 0, 13, 101)])
        verify_cycles(self.file, {**ref, "page_log": digest([page])}, row_request=True)
        for key, wrong in (("host_operations=0", "host_operations=2"), ("begin=0", "begin=1"),
                           ("package=0", "package=1"), ("end=13", "end=14"),
                           ("complete: 12", "complete: 13")):
            self.file.write_text(log.replace(key, wrong))
            with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                verify_cycles(self.file, ref)
