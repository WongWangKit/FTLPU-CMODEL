"""Inspect matching cold invocations; keep mixed tracing and hosts out of ratios."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shlex

from collect import file_hash, measure, require, sha, summation, timings, trace_files
from row_bench import fixture, files, paths


def digest(obj):
    return sha(json.dumps(obj, sort_keys=True).encode())


def inspect(root, directory, mode, index, folder, proof, expected):
    require((directory / 'exit').read_text().strip() == '0', directory)
    ctrl = json.loads((directory / 'control.json').read_bytes())
    require(ctrl['index'] == index and ctrl['mode'] == mode and ctrl['plan'] == proof['plan']
            and ctrl['fixture'] == file_hash(folder / 'proof.json'), f'context {directory}')
    binary, cfg = paths(root, ctrl['stage'])
    require(file_hash(binary) == ctrl['runner'] and file_hash(cfg) == ctrl['cfg'], 'build changed')
    package, text = files(folder, proof, index)
    inputs = directory / 'inputs.txt'
    require(inputs.read_text() == text, f'bindings {directory}')
    timer = directory / 'time.txt'
    cmd = ['taskset', '-c', ctrl['affinity'], str(binary), '--package', str(package),
           str(inputs), str(directory)]
    actual = re.search(r'Command being timed: "(.*)"', timer.read_text()).group(1)
    require(ctrl['argv'] == ['/usr/bin/time','-v','-o',str(timer),*cmd]
            and shlex.split(actual) == cmd, f'command {directory}')
    row, actual = inspect_payload(directory, mode, index, proof, ctrl, timings(timer), expected)
    return ctrl, row, actual


def inspect_payload(directory, mode, index, proof, ctrl, resources, expected=None):
    """Check the device artifacts independently of the host timer and launcher."""
    logs = (directory / 'run.log').read_text()
    jobs = re.findall(r'FTLPU package=(\d+) begin=(\d+) end=(\d+) wall_ns=(\d+)',logs)
    require(len(jobs) == 1 and jobs[0][:2] == ('0','0') and
            len(re.findall(r'host_operations=0\b', logs)) == 1, f'runner contract {directory}')
    pages = [s for s in logs.splitlines() if 'executable page complete:' in s]
    require(len(pages) > 0, f'no physical page records {directory}')
    actual = (directory / 'output0.bin').read_bytes()
    spec = proof['requests'][index]
    require(sha(actual) == spec['output'], f'output {directory}')
    traces = {f.relative_to(directory).as_posix(): file_hash(f)
              for f in trace_files(directory, mode, 1, True)
              if f.is_relative_to(directory / 'task0') or f.name == 'runtime.pipeline.csv'}
    cycles = int(jobs[0][2])
    row = dict(index=index, affinity=ctrl['affinity'], started=ctrl['started'], load=ctrl['load'],
               cycles=cycles, output=sha(actual), pages=len(pages), page_log=digest(pages),
               artifacts=len(traces), artifact_hash=digest(traces), **resources)
    if mode == 'full':
        require('runtime.pipeline.csv' in traces and 'task0/actual.runtime.ftlpu' in traces,
                f'incomplete trace {directory}')
        if expected and row['artifact_hash'] == expected['artifact_hash'] and cycles == expected['cycles']:
            row['signals'] = expected['signals']
        else:
            row['signals'] = measure(directory / 'runtime.pipeline.csv', cycles)
        row['identical_to_archive'] = traces == spec['traces']
    else:
        require(not traces, f'diagnostic files in off mode {directory}')
    return row, actual


def read_runs(root, tag, mode, fixture_data, compare, limit):
    require(re.fullmatch(r'[0-9a-zA-Z_-]+', tag), 'invalid label')
    folder, plan, proof = fixture_data
    chain = hashlib.sha256()
    steps = []
    infos = set()
    attrs = 'host platform stage threads cfg runner fixture'.split()
    items = plan['requests'][:limit]
    require(items, 'no requests selected')
    for i, request in enumerate(items):
        where = root / 'rows' / (tag+'-'+mode) / f'r{i:02d}'
        ref = compare['requests'][i] if compare else None
        ctrl, step, data = inspect(root, where, mode, i, folder, proof, ref)
        infos.add(tuple(ctrl[a] for a in attrs))
        require(len(data) == request['physical_rows'] * plan['width'] * 2 and
                request['byte_count'] == request['live_rows'] * plan['width'] * 2, where)
        chain.update(data[:request['byte_count']])
        if ref:
            for key in ['cycles','output','pages','page_log','artifacts','artifact_hash']:
                require(step[key] == ref[key], f'per-request {key} mismatch {where}')
        steps.append(step)
    require(len(infos) == 1, 'inconsistent machine or executable')
    record = dict(zip(attrs, infos.pop()))
    if compare:
        for key in ['host','platform','cfg','fixture','mode']:
            require(compare[key] == (mode if key == 'mode' else record[key]), f'{key} mismatch')
    size = sum(i['live_rows'] for i in items)
    if len(items) == len(plan['requests']):
        require(size == plan['rows'] and chain.hexdigest() == proof['output'], 'concatenated output')
    cycles = sum(p['cycles'] for p in steps)
    user = sum(p['user']+p['system'] for p in steps)
    sec = round(sum(p['seconds'] for p in steps), 3)
    record.update(name=tag, mode=mode, rows=size, plan=proof['plan'], requests=steps,
                  values=size*plan['width'], output=chain.hexdigest(), cycles=cycles,
                  cpu_pct=round(user*100/sec, 2), seconds=sec, cps=round(cycles/sec, 3),
                  pages=sum(p['pages'] for p in steps), rss_kib=max(p['rss_kib'] for p in steps),
                  involuntary=sum(p['involuntary'] for p in steps))
    if compare:
        record.update(speedup=compare['seconds']/sec)
    if mode == 'full':
        record['windows'] = summation([p['signals'] for p in steps], size*3*5376*14336)
        require(record['windows']['total']['cycles']+record['windows']['diagnostic'] == cycles, tag)
    return record


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('output', type=Path)
    ap.add_argument('tags', nargs='+', help='first label is the speed reference')
    ap.add_argument('--count', type=int, help='prefix only; never reports the whole case')
    args = ap.parse_args()
    root = Path.cwd()
    dataset = fixture(root)
    n = len(dataset[1]['requests'])
    require(args.count is None or 1 <= args.count <= n, 'bad prefix')
    runs = []
    reference = {}
    for tag in args.tags:
        for mode in ('full', 'off'):
            result = read_runs(root, tag, mode, dataset, reference.get(mode), args.count)
            reference.setdefault(mode, result)
            if mode == 'off':
                for a,b in zip(result['requests'], runs[-1]['requests']):
                    for key in ['cycles', 'pages', 'page_log', 'output']:
                        require(a[key] == b[key], f'{tag} off difference in {key}')
                for key in 'host platform cfg runner threads'.split():
                    require(result[key] == runs[-1][key], f'{tag} off control {key}')
            print(tag,mode,result['cycles'],result['seconds'],result['cps'],
                  result['cpu_pct'],result['rss_kib'],result.get('speedup',1),
                  sum(p.get('identical_to_archive',0) for p in result['requests']), flush=True)
            runs.append(result)
    data = dict(format='ftlpu.simbench.cold.v1', complete=(args.count or n) == n, runs=runs)
    args.output.write_text(json.dumps(data,indent=1)+'\n')


if __name__ == '__main__':
    main()
