"""Verify matched pools of independent, cold row requests.

Use the wall interval from the first logged begin through the last checked
output. Never add rates from different tracing modes or use this host
interval in a device utilization calculation.
"""
import argparse
import ast
from datetime import datetime, timedelta
import json
from pathlib import Path
import re

from collect import require, sha

FORMAT = 'ftlpu.simbench.row-workers.v1'
COUNTERS = ('seconds', 'user', 'system', 'cpu_pct', 'voluntary', 'involuntary', 'rss_kib')


def timestamp(value):
    t = datetime.fromisoformat(value)
    require(t.utcoffset() == timedelta(), 'expected UTC launch timestamps')
    return t


def measure_group(run, logs):
    steps = run['requests']
    require(run['threads'] == 1 and len(logs) > 1, 'expected multiple single-thread workers')
    require([s['index'] for s in steps] == list(range(len(steps))), 'request order')
    seen, cores, spans = set(), set(), []
    assignment = []
    for log in logs:
        lines = log['text'].splitlines()
        require(sha(log['text'].encode()) == log['sha256'], 'changed launch log')
        require(lines and len(lines) % 2 == 0, 'incomplete worker log')
        cpu, previous, tasks = None, None, []
        for start, end in zip(lines[::2], lines[1::2]):
            begin, index, mode, event = start.split()
            stop, done, status, info = end.split(maxsplit=3)
            require(mode == run['mode'] and event == 'begin' and status == 'pass' and index == done,
                    'worker launch order')
            i = int(index)
            require(0 <= i < len(steps) and i not in seen, 'duplicate or unknown request')
            seen.add(i)
            tasks.append(i)
            step = steps[i]
            t0, t1 = timestamp(begin), timestamp(stop)
            require(step['started'] == begin and t0 < t1 and (not previous or previous <= t0),
                    'worker timestamps')
            previous = t1
            # GNU time records hundredths, or whole seconds on runs over an hour.
            require((t1 - t0).total_seconds() + 0.01 >= step['seconds'] > 0, 'process exceeds wall span')
            require(ast.literal_eval(info) == {k: step[k] for k in COUNTERS}, 'worker counters')
            if cpu is None:
                cpu = step['affinity']
                require(cpu.isdecimal() and int(cpu) not in cores, 'overlapping CPU assignments')
                cores.add(int(cpu))
            require(cpu == step['affinity'], 'changed CPU assignment')
            spans.append((t0, t1))
        assignment.append(dict(cpu=cpu, jobs=tasks))
    require(len(seen) == len(steps), 'missing requests')
    require(sum(s['cycles'] for s in steps) == run['cycles'], 'cycle count')
    start, end = min(a for a, _ in spans), max(b for _, b in spans)
    sec = (end - start).total_seconds()
    peak = active = 0
    for _, change in sorted([(a, 1) for a, _ in spans] + [(b, -1) for _, b in spans]):
        active += change
        peak = max(peak, active)
    require(peak == len(logs), 'not all workers overlapped')
    return dict(name=run['name'], mode=run['mode'], host=run['host'], runner=run['runner'],
                workers=assignment, peak=peak, begin=start.isoformat(), end=end.isoformat(),
                wall_sec=sec, aggregate_cps=run['cycles']/sec,
                cpu_pct=100*sum(s['user']+s['system'] for s in steps)/sec,
                max_process_rss_kib=max(s['rss_kib'] for s in steps))


def derive(data, manifests):
    require(data.get('complete') and data['format'] == 'ftlpu.simbench.cold.v1', 'incomplete sequence')
    require(len(manifests) == 4, 'need two matching versions in both modes')
    measured, refs = [], {}
    for idx, manifest in enumerate(manifests):
        tag, mode = manifest['name'], manifest['mode']
        require(mode == ('full', 'off')[idx % 2], 'trace pairing')
        run, = (r for r in data['runs'] if r['name'] == tag and r['mode'] == mode)
        control = refs.setdefault(mode, run)
        for k in ('cfg','host','platform','fixture','plan','cycles','output','rows','values'):
            require(run[k] == control[k] == refs['full'][k], 'group mismatch: ' + k)
        require(len(run['requests']) == len(control['requests']), 'unequal coverage')
        for a, b in zip(run['requests'], control['requests']):
            for k in ('index','affinity','cycles','output','page_log','pages','artifacts','artifact_hash'):
                require(a[k] == b[k], f'request mismatch: {k}')
        stat = measure_group(run, manifest['logs'])
        if idx % 2:
            previous = measured[-1]
            require(tag == previous['name'] and stat['runner'] == previous['runner'],
                    'different build across modes')
        if idx >= 2:
            require(control['name'] != tag and control['runner'] != stat['runner'], 'same executable')
            require(stat['workers'] == measured[idx % 2]['workers'], 'worker assignment changed')
        stat['speedup'] = measured[idx % 2]['wall_sec']/stat['wall_sec'] if idx >= 2 else 1.0
        measured.append(stat)
    return measured


def verify(data, result):
    require(result['format'] == FORMAT, 'worker schema')
    require(derive(data, result['sources']) == result['groups'], 'worker report mismatch')


def build(data, names, folder):
    manifests = []
    for tag in names:
        require(re.fullmatch('[0-9a-zA-Z_-]+', tag), 'bad worker label')
        for mode in ('full', 'off'):
            logs = []
            for path in sorted(folder.glob(f'rows-{tag}-{mode}-[0-9]*.log')):
                content = path.read_bytes()
                logs.append(dict(file=path.name, sha256=sha(content), text=content.decode()))
            manifests.append(dict(name=tag, mode=mode, logs=logs))
    return dict(format=FORMAT, groups=derive(data, manifests), sources=manifests)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('rows', type=Path)
    p.add_argument('destination', type=Path)
    p.add_argument('labels', nargs=2, metavar='TAG')
    p.add_argument('--logs', type=Path, default=Path('logs'))
    args = p.parse_args()
    result = build(json.loads(args.rows.read_bytes()), args.labels, args.logs)
    args.destination.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    for r in result['groups']:
        print(r['name'], r['mode'], r['peak'], r['wall_sec'], round(r['aggregate_cps'], 2),
              round(r['cpu_pct'], 2), r['max_process_rss_kib'], round(r['speedup'], 2))
