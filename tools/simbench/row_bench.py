"""Time independent cold row-program invocations, keeping real ICU and DDR behavior."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import re
import socket
import subprocess

from collect import file_hash, require, sha, timings, measure, summation, trace_files


def fixture(root):
    folder = root / 'fixtures' / 'rows'
    proof = json.loads((folder / 'proof.json').read_bytes())
    plan = json.loads((folder / 'rows.json').read_bytes())
    require(file_hash(folder / 'rows.json') == proof['plan'], 'plan digest')
    require(plan['width'] == 5376 and plan['dtype'] == 'bf16' and plan['matrix_word'] == 320,
            'unexpected FFN geometry')
    require(len(proof['requests']) == len(plan['requests']), 'fixture coverage')
    for rel, digest in proof['sources'].items():
        f = (folder / rel).resolve()
        require(f.is_relative_to(folder) and file_hash(f) == digest, 'input mismatch ' + rel)
    return folder, plan, proof


def files(folder, proof, index):
    case = proof['requests'][index]
    names = [case['package'], *case['bindings']]
    require(all(f in proof['sources'] for f in names), 'undeclared input')
    return folder / names[0], ''.join(str(folder / f)+'\n' for f in names[1:])


def paths(root, stage):
    require(re.fullmatch('[0-9a-zA-Z_-]+', stage), 'invalid stage name')
    build = root / 'build' / stage
    return build / 'runtime/resident_stage_pair_runner', build / 'generated/include/ftlpu/core/hardware_config.hpp'


def execute(root, opts):
    folder, plan, proof = fixture(root)
    stage, mode = opts.stage, opts.mode
    program, hw = paths(root, stage)
    require(re.fullmatch('[0-9a-zA-Z_-]+', opts.tag) and re.fullmatch('[0-9,-]+', opts.cores), 'invalid tag or cpu')
    require(opts.threads in range(1,5), 'thread count')
    env = dict(os.environ, LC_ALL='C', FTLPU_SIM_MXM_THREADS=str(opts.threads),
               FTLPU_SESSION_PROGRESS='1', FTLPU_FILE_RUNNER_SXM_ARCHITECTURE='fifo',
               FTLPU_WEIGHT_DDR_LAYOUT='AUTO', FTLPU_PACKAGE_TRACE=mode, FTLPU_PACKAGE_TIMING='1')
    common = dict(stage=stage, mode=mode, threads=opts.threads, host=socket.gethostname(),
                  platform=platform.platform(), affinity=opts.cores, plan=proof['plan'],
                  fixture=file_hash(folder / 'proof.json'), runner=file_hash(program), cfg=file_hash(hw))
    for i in opts.requests:
        require(0 <= i < len(proof['requests']), 'unknown request')
        package, text = files(folder, proof, i)
        out = root / 'rows' / (opts.tag+'-'+mode) / f'r{i:02d}'
        out.mkdir(parents=True)
        inputs = out / 'inputs.txt'
        inputs.write_text(text)
        cmd = ['/usr/bin/time','-v','-o',str(out/'time.txt'),'taskset','-c',opts.cores,
               str(program),'--package',str(package),str(inputs),str(out)]
        begin = datetime.now(timezone.utc).isoformat()
        control = dict(common, index=i, argv=cmd, started=begin, load=os.getloadavg())
        (out / 'control.json').write_text(json.dumps(control, indent=2))
        print(begin, i, mode, 'begin', flush=True)
        with (out/'run.log').open('xb') as log:
            code = subprocess.call(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
        (out/'exit').write_text(str(code)+'\n')
        require(code == 0, f'runner failed for {out}')
        require(file_hash(out/'output0.bin') == proof['requests'][i]['output'], f'divergence at {out}')
        print(datetime.now(timezone.utc).isoformat(), i, 'pass', timings(out/'time.txt'), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage')
    ap.add_argument('mode', choices=['full','off'])
    ap.add_argument('tag')
    ap.add_argument('cores')
    ap.add_argument('threads', type=int)
    ap.add_argument('requests', type=int, nargs='+')
    execute(Path.cwd().resolve(), ap.parse_args())


if __name__ == '__main__':
    main()
