"""Compare four alternating cold invocations of a single FFN request."""
from argparse import ArgumentParser
import json
from pathlib import Path

from row_report import read_runs, fixture, require


def compare(dataset, key, mode):
    runs = []
    for i in range(4):
        data = read_runs(Path.cwd(), key+str(i), mode, dataset, runs[0] if i else None, 1)
        runs.append(data)
    for field in ('runner','stage'):
        a,b,c,d = [r[field] for r in runs]
        require(a == d and b == c and a != b, f'not ABBA order for {field}')
    require(len({(r['threads'], r['requests'][0]['affinity']) for r in runs}) == 1,
            'different thread counts or CPU sets')
    a,b,c,d = [r['seconds'] for r in runs]
    speed = (a+d)/(b+c)
    print(key, runs[0]['stage'], runs[1]['stage'], mode, [a,b,c,d], round(speed, 4))
    return dict(key=key, mode=mode, runs=runs, speedup=speed)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('pairs', nargs='+', help='group name and mode, e.g. oct-full')
    args = parser.parse_args()
    dataset = fixture(Path.cwd())
    pairs = [compare(dataset, *label.rsplit('-', 1)) for label in args.pairs]
    args.output.write_text(json.dumps(pairs, indent=1, allow_nan=False)+'\n')
