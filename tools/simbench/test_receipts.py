"""Tamper cases for the independent ZIP receipt checker."""
from pathlib import Path
import tempfile
import unittest

from check_receipts import verify_cycles, verify_timer
from collect import measure, sha, summation, timings
from row_report import digest


class ReceiptTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.file = Path(temp.name)/"log"

    def test_nvx3_slot_and_wait_accounting(self):
        base = """start,end,resource,detail,inner_count,inner_interval,outer_count,outer_interval,skip_first
0,2,C2C.HostInput,,1,0,1,0,0
2,10,Session.Invocation,,1,0,1,0,0
10,11,C2C.HostOutput,,1,0,1,0,0
4,7,ICU.PageReadyWait,,1,0,1,0,0
2,3,VXM.C0,native arithmetic SL0,1,0,1,0,0
"""
        self.file.write_text(base)
        legacy = measure(self.file, 11)
        self.assertNotIn("vxm_units", legacy)
        self.assertEqual(summation([legacy], 0)["net"]["vxm"], 1 / (5 * 16))
        base += "2,3,VXM.Command,NVX3_COMMAND stage=accept,1,0,1,0,0\n"
        self.file.write_text(base)
        idle_sfu = measure(self.file, 11)
        self.assertEqual(summation([idle_sfu], 0)["net"]["vxm"], 1 / (5 * 24))
        self.file.write_text(base.replace("NVX3_COMMAND", "NVX3_LOCAL_COMMAND"))
        self.assertEqual(measure(self.file, 11), idle_sfu)
        self.file.write_text(base + "4,6,VXM.SFU7,native arithmetic SL0,1,0,1,0,0\n")
        active = measure(self.file, 11)
        self.assertEqual((active["vxm"], active["pure_wait"], active["net"]), (3, 1, 7))
        self.assertEqual(summation([active], 0)["net"]["vxm"], 3 / (7 * 24))
        with self.assertRaisesRegex(ValueError, "mixed VXM"):
            summation([legacy, active], 0)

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
