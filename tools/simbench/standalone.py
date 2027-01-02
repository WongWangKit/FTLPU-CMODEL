"""Materialize the existing DDR column views as standalone package inputs."""
from pathlib import Path
import hashlib
import json
import argparse


def project(root, dest, verify=False):
    root, dest = root.resolve(), dest.resolve()
    chain = json.loads((root/"chain.json").read_text())
    if not verify:
        dest.mkdir(parents=True, exist_ok=True)
    hashes = {}

    def artifact(path, data):
        hashes[path.name] = hashlib.sha256(data).hexdigest()
        if verify:
            if path.read_bytes() != data:
                raise ValueError(f"standalone input differs from the source DDR view: {path}")
        else:
            path.write_bytes(data)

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
            artifact(path, data)
            names[index] = str(path)
        if any(n.startswith("@ddr") for n in names): raise ValueError(key)
        artifact(dest/(p["name"]+".txt"), ("\n".join(names)+"\n").encode())
    return hashes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    print(json.dumps(project(args.root, args.dest, args.verify), indent=2))
