"""Build a standalone viewer from one validated collect.py snapshot."""
from pathlib import Path
import argparse
import json


def write(source, output, rows=None):
    content = json.loads(source.read_bytes())
    template = Path(__file__).with_name("dashboard.in.html").read_text(encoding="utf-8")
    for name in ("runs", "chain"):
        if not content.get(name):
            raise ValueError(name)
    if rows:
        cold = json.loads(rows.read_bytes())
        if cold.get('format') != 'ftlpu.simbench.cold.v1' or not cold.get('runs'):
            raise ValueError('need a validated row_report.py result')
        for mode in ('full', 'off'):
            runs = [r for r in cold['runs'] if r['mode'] == mode]
            if not runs or runs[0]['name'] != 'base':
                raise ValueError('need matched original run')
            for run in runs:
                for name in ('plan', 'host', 'cfg', 'cycles', 'rows', 'output', 'fixture'):
                    if run[name] != runs[0][name]:
                        raise ValueError('different ' + name)
                if (len(run['requests']) != len(runs[0]['requests']) or
                        (cold['complete'] and run['rows'] != 14896)):
                    raise ValueError('incomplete long-sequence group')
        content['cold'] = cold
    snapshot = json.dumps(content, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(template.replace("__SIMBENCH_JSON__", snapshot.replace("<", r"\u003c")), encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("source", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument('--rows', type=Path, help='validated row_report.py cold invocation measurements')
    args = cli.parse_args()
    write(args.source, args.output, args.rows)
