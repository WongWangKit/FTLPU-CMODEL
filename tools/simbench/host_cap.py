"""Make a separate Linux/GCC benchmark source tree with fewer host CPU features.

Exercise the existing portable paths on a VNNI-capable machine. This is a
dispatch test, not a performance estimate for a different CPU. Neither the
runtime nor any simulated hardware parameter is modified. Run from the
bench root, on an extracted, uninstrumented copy of the current sources.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil


# These are host feature *tests*, not compiler target attributes. Leave all
# function bodies and all remaining CPUID conditions intact. Fail if another
# dispatch site is added, rather than silently measuring the native version.
SITES = {
    "core/batch_dot.hpp": 3,
    "core/narrow_dot.hpp": 5,
    "mxm/native_core.hpp": 1,
    "vxm/column_vector.hpp": 2,
}
TEST = re.compile(rb'__builtin_cpu_supports\("(avx512[a-z0-9]+)"\)')


def mask_headers(root, mode):
    changes = {}
    counts = {}
    for path in sorted(root.rglob("*.hpp")):
        name = path.relative_to(root).as_posix()
        before = path.read_bytes()
        matches = TEST.findall(before)
        if not matches:
            continue
        counts[name] = len(matches)
        disable = (b"avx512vnni",) if mode == "novnni" else matches
        after = TEST.sub(lambda m: b"false" if m[1] in disable else m[0], before)
        if before == after:
            continue
        changes[name] = dict(original=hashlib.sha256(before).hexdigest(),
                             masked=hashlib.sha256(after).hexdigest(),
                             removed=[k.decode() for k in matches if k in disable])
        path.write_bytes(after)
    if counts != SITES:
        raise ValueError(f"review host CPUID dispatch sites: {counts}")
    return changes


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source")
    ap.add_argument("destination")
    ap.add_argument("mode", choices=("novnni", "avx2", "scalar"))
    args = ap.parse_args()
    for name in (args.source, args.destination):
        if not re.fullmatch("[a-zA-Z0-9_-]+", name) or name.startswith("audit"):
            ap.error("expected a plain, uninstrumented stage name")
    src = Path("src") / args.source
    dst = Path("src") / args.destination
    if (Path("build") / args.destination).exists():
        ap.error("destination build exists")
    if not (src / "cm/include/ftlpu/core/host_vector.hpp").is_file():
        ap.error("expected a current extracted source tree")
    dst.mkdir()
    for project in ("cm", "rt"):
        if (src / project / ".git").exists():
            ap.error("use extracted benchmark sources")
        shutil.copytree(src / project, dst / project)
    root = dst / "cm/include/ftlpu"
    if args.mode == "scalar":
        # Use the existing compile-time switch so packet types and intrinsics
        # are excluded, as on a host without the x86 GNU extensions.
        changes = {}
        path = root / "core/host_vector.hpp"
        before = path.read_bytes()
        if b"!defined(FTLPU_SCALAR_DOT)" not in before:
            raise ValueError("missing scalar dispatch guard")
        after = b"#define FTLPU_SCALAR_DOT 1\n" + before
        path.write_bytes(after)
        changes[path.name] = dict(original=hashlib.sha256(before).hexdigest(),
                                  masked=hashlib.sha256(after).hexdigest())
    else:
        changes = mask_headers(root, args.mode)
    report = dict(parent=args.source, name=args.destination, mask=args.mode, changes=changes)
    (dst / "host-mask.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
