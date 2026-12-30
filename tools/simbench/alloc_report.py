"""Attribute the --wrap allocation histogram to linked code."""
from collections import Counter, defaultdict
import argparse
import bisect
import csv
from pathlib import Path
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("program", type=Path)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--lines", action="store_true")
    parser.add_argument("--limit", type=int, default=24)
    parser.add_argument("--stacks", type=Path, help="optional SIMBENCH_ALLOC_STACKS sample")
    args = parser.parse_args()
    records = list(csv.DictReader(args.csv.read_text().splitlines()))
    syms = subprocess.check_output(["nm", "-SC", args.program], text=True)
    entries = sorted((int(a[0],16), int(a[1],16), a[3])
                     for line in syms.splitlines()
                     if len(a:=line.split(None,3)) == 4 and a[2] in 'TtWwiI')
    starts = [x[0] for x in entries]
    by_func = defaultdict(lambda:[0,0])
    counts = size = 0
    for row in records:
        pc = int(row['pc'],16)
        calls = int(row['calls'])
        volume = int(row['bytes'])
        counts += calls
        size += volume
        i = bisect.bisect_right(starts, pc) - 1
        label = entries[i][2] if i >= 0 and pc < starts[i]+entries[i][1] else '?'
        key = (label, row['pc'] if args.lines else '')
        by_func[key][0] += calls
        by_func[key][1] += volume
    print(f'{counts} allocation calls, {size} requested bytes, {len(records)} sites')
    for (name, pc), (calls, volume) in sorted(by_func.items(), key=lambda row:-row[1][0])[:args.limit]:
        print(f'{calls:10d} {volume:13d} {pc:10s} {name[:124]}')

    if args.stacks:
        grouped = Counter()
        for stack in args.stacks.read_text().splitlines():
            for ip in stack.split():
                if not ip.startswith('0x'):
                    continue
                pc = int(ip,16) - 1
                i = bisect.bisect_right(starts, pc) - 1
                if i < 0 or pc >= starts[i]+entries[i][1]:
                    continue
                name = entries[i][2]
                if name.startswith('ftlpu::'):
                    grouped[pc if args.lines else starts[i],name] += 1
                    break
            else:
                grouped[0,'no FTLPU caller in stack'] += 1
        print('Sampled allocations (1 in 1021 per thread, first 65536 stacks)')
        for (pc,name),n in grouped.most_common(args.limit):
            print(f'{n:10d} {pc:#10x} {name[:150]}')


if __name__ == "__main__":
    main()
