"""Local, CPU-only negative tests for the two passive edge-log formats."""
import struct
import tempfile
import unittest
from pathlib import Path

from check_matrix import ddr
from collect import compare_edges, compare_endpoints, endpoint_coverage


class EdgeLogTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.a = Path(directory.name) / 'before'
        self.b = Path(directory.name) / 'after'

    def test_replay_covers_all_wheel_boundaries(self):
        def write(ids):
            data = ''.join(f'T {i} 0 320 1 7\n' for i in ids)
            data += ''.join(f'{key} 1\n' for key in 'AEGCRWX')
            self.a.write_text(data, encoding='ascii')
            self.b.write_bytes(self.a.read_bytes())

        write(range(32))
        self.assertEqual(ddr(self.a, self.b)['trials'], 32)
        self.b.write_bytes(self.b.read_bytes().replace(b'E 1', b'E 2'))
        with self.assertRaisesRegex(ValueError, 'history differs'):
            ddr(self.a, self.b)
        for ids in (range(24), (*range(31), 30), reversed(range(32))):
            write(ids)
            with self.assertRaisesRegex(ValueError, 'missing coverage'):
                ddr(self.a, self.b)

    def test_each_edge_domain(self):
        data = list(range(16))
        prefix = struct.pack('<16Q', *data) * 8193
        self.a.write_bytes(prefix)
        self.b.write_bytes(prefix)
        self.assertEqual(compare_edges(self.a, self.b), 8193)
        for i, field in enumerate(['DDR', 'MEM', 'MXM', 'VXM', 'system']):
            copy = data.copy()
            copy[3*i + 1] ^= 1
            self.b.write_bytes(prefix[:-128] + struct.pack('<16Q', *copy))
            with self.assertRaisesRegex(ValueError, f'edge 8192.*{field}'):
                compare_edges(self.a, self.b)
        self.b.write_bytes(prefix[:-1])
        with self.assertRaisesRegex(ValueError, 'length mismatch'):
            compare_edges(self.a, self.b)

    def test_endpoint_physical_time(self):
        # The queue clock can pause, and PC zero is valid again at the
        # next invocation. The physical counter never goes backwards.
        rows = [
            '0\tc2c_dma\t0\t0\t0\t0\t200\t32\n',
            '1\tc2c_rx\t0\t1\t1\t7\t0\t5\t0\n',
            '1\tc2c_rx\t1\t1\t1\t7\t1\t5\t0\n',
            '4\tsxm_transpose\t1\t2\t0\t3\t0\n',
            '5\tc2c_tx\t1\t0\t0\t7\n',
        ]
        self.a.write_text(''.join(rows), encoding='ascii')
        self.b.write_bytes(self.a.read_bytes())
        result = endpoint_coverage(self.a, 6)
        self.assertEqual(result['total'], 5)
        self.assertEqual(result['counts']['c2c_rx'], 2)
        self.assertEqual(compare_endpoints(self.a, self.b), 5)
        for case in (
            rows + rows[-1:], rows[::-1], rows[:3] + rows[4:],
            rows[:-1] + ['6\tc2c_tx\t1\t0\t0\t7\n'],
            rows[:-1] + ['5\tc2c_tx\t1\t0\t18446744073709551615\t7\n'],
            rows[:-1] + [rows[-1].rstrip()],
        ):
            self.b.write_text(''.join(case), encoding='ascii')
            with self.assertRaises(ValueError):
                endpoint_coverage(self.b, 6)
        for pos in [0, 2, 3, 4, 5, 6]:
            parts = rows[3].strip().split('\t')
            parts[pos] = str(int(parts[pos]) ^ 1)
            self.b.write_text(''.join(rows[:3] + ['\t'.join(parts) + '\n'] + rows[4:]), encoding='ascii')
            with self.assertRaisesRegex(ValueError, 'differs at 4'):
                compare_endpoints(self.a, self.b)
        self.b.write_bytes(self.a.read_bytes()[:-2])
        with self.assertRaisesRegex(ValueError, 'differs at 5'):
            compare_endpoints(self.a, self.b)


if __name__ == '__main__':
    unittest.main()
