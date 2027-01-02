"""Pack a pair of complete FFN runs and verify the actual ICU and timeline files.

A byte-identical pair shares one copy of each diagnostic file. Both file
inventories are checked independently, by relative path and by content.
Model inputs, weights, and output tensor data are deliberately left out.
"""
from argparse import ArgumentParser
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from collect import file_hash, require, sha, trace_files
from row_bench import fixture, paths
from row_report import digest, read_runs


def inspect_runs(root, names):
    dataset = fixture(root)
    source = {}
    records = []
    refs = {}
    require(len(names) == 2 and len(set(names)) == 2, 'use a baseline and a distinct candidate')
    for tag in names:
        for mode in ('full', 'off'):
            data = read_runs(root, tag, mode, dataset, refs.get(mode), None)
            refs.setdefault(mode, data)
            if mode == 'off':
                full = records[-1]
                for k in ('output', 'host', 'platform', 'cfg', 'threads', 'runner', 'cycles'):
                    require(data[k] == full[k], f'{tag} mode mismatch {k}')
            files = {}
            for step in data['requests']:
                index = step['index']
                path = root / 'rows' / (tag+'-'+mode) / f'r{index:02d}'
                traces = {}
                for f in trace_files(path, mode, 1, True):
                    if not (f.is_relative_to(path/'task0') or f.name == 'runtime.pipeline.csv'):
                        continue
                    require(f.is_file() and not f.is_symlink(), f'invalid diagnostic {f}')
                    name = f.relative_to(path).as_posix()
                    traces[name] = file_hash(f)
                    source.setdefault(traces[name], f)
                require(digest(traces) == step['artifact_hash'], 'trace changed during collection')
                if mode == 'off':
                    for k in ('output', 'page_log', 'cycles', 'pages'):
                        require(step[k] == full['requests'][index][k], f'{tag} mode mismatch {k}')
                prefix = f'r{index:02d}/'
                for k in ('control.json','exit','run.log','time.txt'):
                    files[prefix+k] = file_hash(path/k)
                    source.setdefault(files[prefix+k], path/k)
                step['traces'] = traces
            _, hw = paths(root, data['stage'])
            files['hardware_config.hpp'] = data['cfg']
            source.setdefault(data['cfg'], hw)
            data['files'] = files
            records.append(data)
    return records, source


def build(path, names):
    runs, files = inspect_runs(Path.cwd(), names)
    with ZipFile(path, 'x', compression=ZIP_DEFLATED, compresslevel=4) as z:
        for key, f in sorted(files.items()):
            require(f.is_file() and not f.is_symlink(), f'invalid file {f}')
            data = f.read_bytes()
            require(sha(data) == key, f'file changed during collection {f}')
            z.writestr('sha256/'+key, data)
        z.writestr('records.json', json.dumps(runs, indent=1, allow_nan=False))


def verify(path):
    references = set()
    with ZipFile(path) as z:
        runs = json.loads(z.read('records.json'))
        require(len(runs) == 4 and runs[0]['name'] != runs[2]['name'], 'missing paired runs')
        for i, run in enumerate(runs):
            mode = ('full','off')[i % 2]
            baseline = runs[i % 2]
            traced = runs[i-i % 2]
            require(run['mode'] == mode, 'wrong trace mode')
            for key in ('host','platform','cfg','output','fixture','plan','cycles','rows','values'):
                require(run[key] == runs[0][key], f'control mismatch {key}')
            for key in ('name','runner','threads'):
                require(run[key] == traced[key], f'cross-mode mismatch {key}')
            require(run['cfg'] == run['files']['hardware_config.hpp'], 'hardware mismatch')
            references.update(run['files'].values())
            steps = run['requests']
            require(len(steps) == len(runs[0]['requests']) and steps, 'incomplete run')
            require(sum(p['cycles'] for p in steps) == run['cycles'], 'cycle total')
            require(round(sum(p['seconds'] for p in steps),3) == run['seconds'], 'time total')
            for j, step in enumerate(steps):
                prefix = f'r{j:02d}/'
                require(step['index'] == j, 'request order')
                for key in ('control.json','exit','run.log','time.txt'):
                    require(prefix+key in run['files'], 'missing '+prefix+key)
                for key in ('cycles','output','pages','page_log'):
                    require(step[key] == runs[0]['requests'][j][key], f'different {key} request {j}')
                traces = step['traces']
                require(traces == baseline['requests'][j]['traces'], f'different traces {j}')
                require(digest(traces) == step['artifact_hash'] and
                        len(traces) == step['artifacts'], f'bad trace manifest {j}')
                if mode == 'full':
                    require({'runtime.pipeline.csv','task0/actual.runtime.ftlpu'} <= traces.keys(),
                            f'missing full diagnostics {j}')
                    require(step['signals'] == baseline['requests'][j]['signals'], 'signals')
                else:
                    require(not traces, 'unexpected diagnostics')
                references.update(traces.values())
        expected = ['sha256/'+key for key in references]
        require(sorted(z.namelist()) == sorted(expected+['records.json']), 'archive member mismatch')
        for name in expected:
            require(sha(z.read(name)) == name.split('/')[1], f'bad digest {name}')
    print(len(references), 'distinct files,', len(runs[0]['requests']),
          'requests x 4 runs, SHA256', file_hash(path))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('tags', nargs='*')
    args = parser.parse_args()
    if args.tags:
        build(args.output, args.tags)
    verify(args.output)
