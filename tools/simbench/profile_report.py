"""Summarize self samples captured by profile_pc.cpp."""
import argparse
import bisect
import collections
import pathlib
import struct
import subprocess

parser = argparse.ArgumentParser()
parser.add_argument("runner")
parser.add_argument("samples", type=pathlib.Path)
parser.add_argument("--maps", type=pathlib.Path)
parser.add_argument("--start", type=int, default=0)
parser.add_argument("--limit", type=int, default=22)
args = parser.parse_args()
raw = args.samples.read_bytes()
samples = collections.Counter(addr for (addr,) in struct.iter_unpack("<Q", raw[args.start*8:len(raw)//8*8]))
names = subprocess.check_output(["addr2line", "-Cf", "-e", args.runner],
                                input="".join(f"{x:x}\n" for x in samples), text=True)
lines = names.splitlines()
# System libraries are normally stripped. Attribute to the enclosing
# dynamic symbol, retaining the DSO+offset for unlabelled regions.
maps = args.maps or args.samples.with_name(args.samples.name + ".maps")
if maps.is_file():
    pcs = list(samples)
    for mapping in maps.read_text().splitlines():
        parts = mapping.split(maxsplit=5)
        if len(parts)!=6 or not parts[-1].startswith("/") or "x" not in parts[1]:
            continue
        lo, hi = (int(addr,16) for addr in parts[0].split("-"))
        indices = [i for i,pc in enumerate(pcs) if lo <= pc < hi and lines[2*i] == "??"]
        dso = pathlib.Path(parts[-1])
        if not indices or not dso.is_file():
            continue
        base = lo-int(parts[2],16)
        symbols = []
        for record in subprocess.check_output(
                ["nm", "-CDS", "--defined-only", str(dso)], text=True).splitlines():
            fields = record.split(maxsplit=3)
            if len(fields)==4 and fields[2] in "TtWwiI":
                symbols.append((int(fields[0],16), int(fields[1],16), fields[3]))
        symbols.sort()
        offsets = [s[0] for s in symbols]
        for i in indices:
            off = pcs[i] - base
            pos = bisect.bisect_right(offsets,off)-1
            symbol = dso.name
            if pos >= 0 and off < offsets[pos]+symbols[pos][1]:
                symbol += "!" + symbols[pos][2].split("@")[0]
            lines[2*i:2*i+2] = [symbol, f"{dso.name}:0x{off:x}"]
count = sum(samples.values())
print(f"Total samples: {count}, end: {args.start+count}")
methods, files, sites = (collections.Counter() for _ in range(3))
for i, n in enumerate(samples.values()):
    name, src = lines[2*i:2*i+2]
    name = name.split("(")[0].replace("ftlpu::","")
    loc = src.rsplit("/", 1)[-1].split(" (discriminator")[0]
    methods[name] += n
    files[loc.split(":")[0]] += n
    sites[loc] += n
for key, groups in [("function",methods), ("source",files), ("line",sites)]:
    print(key)
    for k, v in groups.most_common(args.limit):
        print(f"{v*100/count:5.1f}% {v:8} {k[:140].rstrip()}")
