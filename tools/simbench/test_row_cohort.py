"""A host pool comparison must keep the CPU, process and device baselines fixed."""
from copy import deepcopy
import unittest

from collect import sha
from row_cohort import derive, measure_group


def example():
    data = dict(format='ftlpu.simbench.cold.v1', complete=True, runs=[])
    entries = []
    for tag, elapsed in [('control', 8), ('test', 2)]:
        for mode in ('full', 'off'):
            run = dict(name=tag, host='cpu', mode=mode, threads=1, runner=tag, cfg='max',
                       platform='linux', fixture='f', plan='p', cycles=32, output='sha',
                       rows=10, values=10, requests=[])
            logs = []
            for i in range(2):
                timing = dict(seconds=elapsed, user=1, system=0, cpu_pct=100/elapsed,
                              voluntary=0, involuntary=0, rss_kib=100+i)
                start = '2027-01-01T00:00:00+00:00'
                end = f'2027-01-01T00:00:0{elapsed}+00:00'
                run['requests'].append(dict(index=i, affinity=str(i), started=start, cycles=16,
                                            output=str(i), pages=1, page_log='p',
                                            artifacts=int(mode=='full'), artifact_hash=mode, **timing))
                text = f'{start} {i} {mode} begin\n{end} {i} pass {timing}\n'
                logs.append(dict(sha256=sha(text.encode()), text=text))
            data['runs'].append(run)
            entries.append(dict(name=tag, mode=mode, logs=logs))
    return data, entries


class TestCohort(unittest.TestCase):
    def test_elapsed_is_the_union_span(self):
        data, entries = example()
        out = derive(data, entries)
        self.assertEqual([r['wall_sec'] for r in out], [8,8,2,2])
        self.assertEqual([r['speedup'] for r in out], [1,1,4,4])
        self.assertEqual(out[-1]['aggregate_cps'], 16)
        self.assertEqual(out[-1]['max_process_rss_kib'], 101)

    def test_bad_coverage_timing_and_trace(self):
        data, entries = example()
        for field, value in [('affinity','0'), ('started','2027-01-01T00:00:01+00:00'),
                             ('page_log','other'), ('output','wrong'), ('rss_kib',8)]:
            altered = deepcopy(data)
            altered['runs'][-1]['requests'][1][field] = value
            with self.assertRaises(ValueError, msg=field):
                derive(altered, entries)
        for i in (0, 1):
            altered = deepcopy(entries)
            altered[-1]['logs'][i] = altered[-1]['logs'][1-i]
            with self.assertRaises(ValueError):
                derive(data, altered)

    def test_worker_overlap_and_clock(self):
        data, entries = example()
        logs = entries[-1]['logs']
        run = data['runs'][-1]
        for start, end in [('03','05'), ('01','02')]:
            changed = deepcopy(logs)
            stamp = f'2027-01-01T00:00:{start}+00:00'
            run['requests'][1]['started'] = stamp
            line = logs[1]['text'].replace('00:00:00', f'00:00:{start}').replace('00:00:02', f'00:00:{end}')
            changed[1] = dict(text=line,sha256=sha(line.encode()))
            with self.assertRaises(ValueError):
                measure_group(run, changed)
