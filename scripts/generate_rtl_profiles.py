"""Generate or verify RTL targets from the corresponding complete MEM profiles."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def make_profile(width):
    source = ROOT / "config/mem-profiles" / f"ftlpu-lpu{width}.json"
    d = json.loads(source.read_text(encoding="utf-8"))
    rows = d["topology"]["tiles_per_slice"]
    lanes = d["topology"]["lanes_per_tile"]
    if rows * lanes != width or lanes != d["vxm"]["lanes"]:
        raise ValueError(f"{source} has incompatible topology")
    d["target"]["name"] = f"ftlpu-rtl-lpu{width}"
    # Keep the source profile's four module implementations and SR bindings.
    d["mxm"].update(
        accum_contexts=1024 // width,
        sc_rows=rows, sc_columns=rows, cell_k=lanes, cell_n=lanes,
        accumulator_result_length=width, accumulator_depth=1024,
    )
    # Retain in-range software layout hints for this SRAM depth.
    depth = d["mem"]["rows_per_bank"]
    d["memory"]["attention_mask_base_row"] = depth - 256
    d["memory"]["matmul_result_base_row"] = min(1600, depth // 2)
    return d


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="report stale profiles without writing")
    args = parser.parse_args()
    for width in (16, 32, 64):
        path = ROOT / "config" / f"ftlpu-rtl-lpu{width}.json"
        profile = make_profile(width)
        if args.check:
            if json.loads(path.read_text(encoding="utf-8")) != profile:
                raise SystemExit(f"Stale hardware profile: {path}")
        else:
            path.write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
