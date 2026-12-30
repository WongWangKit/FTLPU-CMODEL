"""Verify and summarize exclusive wall phases in separately instrumented runs.

The time of each physical edge is partitioned into exclusive regions on the
driving thread. The side dispatch block in a threaded build includes the join.
Do not add worker CPU seconds to its interval or use these rows as speedups.
"""
from pathlib import Path
import argparse
import csv
import json
import re

from collect import file_hash, read_run, require


def read_profile(path):
    rows = {}
    with path.open(newline='') as stream:
        for r in csv.DictReader(stream):
            clock = r.pop('clock')
            require(clock not in rows, f'duplicate clock {clock}')
            rows[clock] = {k: int(v) for k, v in r.items()}
            require(min(rows[clock].values()) >= 0, 'negative timer')
    require(set(rows) == {'transport', 'compute', 'hold'}, 'bad mode partition')
    data = {k: sum(r[k] for r in rows.values()) for k in rows['compute'] if k != 'edges'}
    groups = {
        'dispatch': ('pre_mem_icu', 'mem_icu', 'dispatch'),
        'mxm': ('mxm_total', 'mxm_input', 'mxm_compute_sync', 'mxm_output'),
        'vxm': ('vxm_total', 'vxm_in', 'vxm1', 'vxm2', 'vxm_out', 'quant', 'bridge'),
        'sides': ('mem_prepare', 'mem_ops', 'mem', 'sxm', 'c2c', 'links', 'commit'),
        'io': ('dma', 'ddr', 'paging'),
        'trace': ('trace',),
        'other': ('before', 'loader', 'routing', 'after'),
    }
    require(set(data) <= {k for keys in groups.values() for k in keys}, 'unknown phase')
    for k1, k2 in (('mxm_output', 'mxm_total'), ('bridge', 'vxm_total')):
        require((k1 in data) != (k2 in data), f'missing or duplicate {k1}')
    times = {k: sum(data.get(i, 0) for i in keys) for k, keys in groups.items()}
    require(sum(times.values()) == sum(data.values()) > 0, 'phase coverage')
    return dict(file=path.name, sha256=file_hash(path), raw=rows, totals_ns=times,
                total_ns=sum(times.values()), edges=sum(r['edges'] for r in rows.values()))


def series(root, baseline, names):
    chain = json.loads((root/'fixtures/image/chain.json').read_bytes())

    def verify(tag):
        require(re.fullmatch(r'[a-zA-Z0-9_-]+', tag), f'bad tag {tag}')
        folder = root/'runs'/tag
        require((folder/'exit').read_text().strip() == '0', f'{tag} incomplete')
        record = read_run(root, folder, chain, {})
        require(record['mode'] == 'full', 'need full captures')
        return record

    control = verify(baseline)
    runs = []
    for name in names:
        stage = verify(name + '-full')
        for field in ('host', 'cpu', 'cfg', 'cycles', 'case', 'page_log', 'artifacts',
                      'artifact_hash', 'windows'):
            require(stage[field] == control[field], f'{name} differs in {field}')
        report = read_profile(root/'logs/profiles'/(name + '.csv'))
        require(report['edges'] == stage['cycles'], f'{name} edge count')
        for field in ('host', 'runner', 'threads', 'affinity', 'stage', 'seconds'):
            report[field] = stage[field]
        require(report['total_ns'] <= (stage['seconds'] + 0.02) * 1e9, 'overlapping host timers')
        report['name'] = name
        runs.append(report)
    require(runs, 'no profile')
    clocks = [{k: v['edges'] for k, v in r['raw'].items()} for r in runs]
    require(all(v == clocks[0] for v in clocks), 'different clock partitions')
    return dict(format='ftlpu.simbench.phases.v1', baseline=baseline,
                captures=control['artifact_hash'], cfg=control['cfg'], runs=runs)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('output', type=Path)
    cli.add_argument('names', nargs='+')
    cli.add_argument('--root', type=Path, default=Path.cwd())
    cli.add_argument('--baseline', default='base-full')
    args = cli.parse_args()
    report = series(args.root.resolve(), args.baseline, args.names)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    for r in report['runs']:
        print(r['name'], r['edges'], {k: round(v/1e9, 2) for k, v in r['totals_ns'].items()})
