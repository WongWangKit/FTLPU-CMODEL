"""Materialize the existing DDR column views as standalone package inputs."""
from pathlib import Path
import hashlib
import json
import sys

root = Path(sys.argv[1]).resolve()
chain = json.loads((root/"chain.json").read_text())
dest = Path(sys.argv[2]).resolve()
dest.mkdir(parents=True,exist_ok=True)
def original(path):
    data = (root/path).read_bytes()
    if chain["sources"][path] != hashlib.sha256(data).hexdigest():
        raise ValueError(path)
    return data

for i in (1, 4):
    p = chain["parts"][i]
    key = p["key"]
    names = original(f"{key}/launch.txt").decode().splitlines()
    for link in p["bindings"]:
        view = link["view"]
        packet, out = link["source"]["package"],link["source"]["output"]
        index = view["binding_index"]
        ref = names[index].split(":")
        if ref[:3]!=["@ddr-columns", str(packet), str(out)] or out!=0: raise ValueError(ref)
        cols = int(ref[3])
        source = chain["parts"][packet]
        rows, width = view["shape"]
        if source["output_type"] != "bf16" or view["dtype"] != "bf16": raise ValueError(link)
        raw = original("oracle/L00/native-"+source["name"]+".bin")
        stride = len(raw)//rows
        if len(raw) != rows * stride or stride%2 or cols>=stride//2 or (cols+width)*2>stride+638: raise ValueError(link)
        path = dest / f"{p['name']}-{index}.bin"
        data = b''.join(raw[row*stride+2*cols:row*stride+min(stride,2*(cols+width))].ljust(width*2,b'\0') for row in range(rows))
        path.write_bytes(data)
        print(key, index, cols, width, hashlib.sha256(data).hexdigest()[:16])
        names[index] = str(path)
    if any(n.startswith("@ddr") for n in names): raise ValueError(key)
    (dest/(p["name"]+".txt")).write_text("\n".join(names)+"\n")
