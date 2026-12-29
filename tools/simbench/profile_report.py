"""Summarize self samples captured by profile_pc.cpp."""
import argparse
import collections
import pathlib
import struct
import subprocess

parser = argparse.ArgumentParser()
parser.add_argument("runner")
parser.add_argument("samples", type=pathlib.Path)
parser.add_argument("--start", type=int, default=0)
parser.add_argument("--limit", type=int, default=22)
args = parser.parse_args()
raw = args.samples.read_bytes()
samples = collections.Counter(addr for (addr,) in struct.iter_unpack("<Q", raw[args.start*8:len(raw)//8*8]))
names = subprocess.check_output(["addr2line", "-Cf", "-e", args.runner],
                                input="".join(f"{x:x}\n" for x in samples), text=True)
lines = names.splitlines()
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
        print(f"{v*100/count:5.1f}% {v:8} {k[:140]}")
