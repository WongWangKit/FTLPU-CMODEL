"""Build a standalone viewer from one validated collect.py snapshot."""
from pathlib import Path
import argparse
import json


def write(source, output):
    content = json.loads(source.read_bytes())
    template = Path(__file__).with_name("dashboard.in.html").read_text(encoding="utf-8")
    for name in ("runs", "chain"):
        if not content.get(name):
            raise ValueError(name)
    snapshot = json.dumps(content, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(template.replace("__SIMBENCH_JSON__", snapshot.replace("<", r"\u003c")), encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("source", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    write(args.source, args.output)
