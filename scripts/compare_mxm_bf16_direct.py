"""Compare DIRECT rows emitted by the product RTL bench and CModel port test."""
import argparse
from pathlib import Path


def records(path):
    return [line.split() for line in path.read_text().splitlines()
            if line.startswith("DIRECT ")]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rtl", type=Path)
    parser.add_argument("cmodel", type=Path)
    args = parser.parse_args()
    rtl, model = records(args.rtl), records(args.cmodel)
    expected = (32 + 1) * 2 * 8  # Matrix/Column, both buffers, all lanes
    if len(rtl) != expected or len(model) != expected:
        raise SystemExit(f"incomplete traces: RTL {len(rtl)}, CModel {len(model)}")
    for i, (a, b) in enumerate(zip(rtl, model)):
        if a != b:
            raise SystemExit(f"first mismatch at row {i}: RTL {a}, CModel {b}")
    print(f"PASS: {len(rtl)} matching mode/buffer/beat/write-edge/lane/BF16 records")
