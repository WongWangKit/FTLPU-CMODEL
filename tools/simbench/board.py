"""Build a standalone viewer from one validated collect.py snapshot."""
from pathlib import Path
import argparse
import json


def write(source, output, rows=None, phases=None, msvc=None, workers=None):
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
    if workers:
        from row_cohort import verify
        if not rows:
            raise ValueError('worker comparison needs the cold sequence reference')
        pool = json.loads(workers.read_bytes())
        verify(cold, pool)
        content['workers'] = pool['groups']
    if msvc:
        import math
        from windows_report import FORMAT
        from collect import summation
        local = json.loads(msvc.read_bytes())
        if not rows or local.get("format") != FORMAT:
            raise ValueError("Windows results need the cold sequence reference")
        for mode in ("full", "off"):
            base, = (r for r in cold["runs"] if r["mode"] == mode and r["name"] == "base")
            i = local["index"]
            if not 0 <= i < len(base["requests"]):
                raise ValueError("Windows request index")
            fragment = base["requests"][i]
            for k in ("cycles", "pages", "page_log", "output"):
                if local[k] != fragment[k]:
                    raise ValueError("different local " + k)
            for k in ("fixture", "plan"):
                if local[k] != base[k]:
                    raise ValueError("different local " + k)
            if mode == "full":
                expected = summation([fragment["signals"]], local["rows"] * 3 * 5376 * 14336)
                if local["windows"] != expected:
                    raise ValueError("different Windows device counters")
            control, candidate = (r for r in local["runs"] if r["mode"] == mode)
            if (control["kernel"] != "scalar" or candidate["kernel"] != "avx2"
                    or control["artifact_hash"] != candidate["artifact_hash"]
                    or control["artifacts"] != candidate["artifacts"]
                    or (control["artifacts"] > 0) != (mode == "full")
                    or not math.isclose(candidate["speedup"], control["seconds"]/candidate["seconds"])):
                raise ValueError("unmatched MSVC pair")
            for r in (control, candidate):
                if r["seconds"] <= 0 or not math.isclose(r["cps"] * r["seconds"], local["cycles"]):
                    raise ValueError("invalid Windows counter")
        content["msvc"] = local
    if phases:
        profile = json.loads(phases.read_bytes())
        if profile.get('format') != 'ftlpu.simbench.phases.v1' or not profile.get('runs'):
            raise ValueError('need a verified phase_report.py result')
        reference, = [r for r in content['runs'] if r['name'] == profile['baseline']]
        if (reference['stage'] != 'base' or reference['case'] != 'block2' or
                reference['mode'] != 'full' or profile['cfg'] != reference['cfg'] or
                profile['captures'] != reference['artifact_hash']):
            raise ValueError('profile control mismatch')
        for r in profile['runs']:
            if (r['edges'] != reference['cycles'] or r['host'] != reference['host'] or
                    r['total_ns'] <= 0 or sum(r['totals_ns'].values()) != r['total_ns']):
                raise ValueError('incomparable phases')
        content['profile'] = profile
    snapshot = json.dumps(content, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(template.replace("__SIMBENCH_JSON__", snapshot.replace("<", r"\u003c")), encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("source", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument('--rows', type=Path, help='validated row_report.py cold invocation measurements')
    cli.add_argument('--phases', type=Path, help='verified full-mode phase summary')
    cli.add_argument('--msvc', type=Path, help='verified MSVC single request pair')
    cli.add_argument('--workers', type=Path, help='matching row_cohort.py comparison')
    args = cli.parse_args()
    write(args.source, args.output, args.rows, args.phases, args.msvc, args.workers)
