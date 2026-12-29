"""Collect completed paired simulator runs. No hardware or model execution."""
import argparse
import csv
import hashlib
import json
import re
import struct
from collections import defaultdict
from pathlib import Path

MXM = ["MXM." + name + ".Compute" for name in ("E0", "E1", "W0", "W1")]
VXM = ["VXM.C" + str(i) for i in range(16)]
WAIT = "ICU.PageReadyWait"
HOLD = "ICU.ComputeHold"
SX = ["SXM.E.Transpose", "SXM.W.Transpose"]
SIGNALS = set(MXM+VXM+SX+[WAIT, HOLD, "VXM.CommandBusy"])
PHASES = {"C2C.HostInput", "C2C.StatePageIn", "C2C.HostOutput", "Session.Invocation"}


def require(condition, why):
    if not condition:
        raise ValueError(why)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def bypass(s):
    if s.startswith("native arithmetic "):
        return False
    tags, marker, _ = s.partition(" chain_depth=")
    require(marker and tags, f"unknown VXM detail {s}")
    return tags.split()[-1].lower() in ("bypass", "nop", "noop")


def intervals(row):
    lo, hi, n, ii, groups, period, skip = map(int, (row[k] for k in
        "start end inner_count inner_interval outer_count outer_interval skip_first".split()))
    require(0 <= lo < hi and n > 0 and groups > 0 and skip in (0, 1), "bad run")
    for g in range(groups):
        off = period*g
        first = skip if not g else 0
        if n == first:
            continue
        if ii <= hi-lo:
            yield lo + off + first*ii, hi + off + (n-1)*ii
        else:
            for i in range(first, n):
                yield lo + off + i*ii, hi + off + i*ii


def measure(path, duration):
    # int bitsets are exact unions, including overlaid and repeated runs.
    bits = {x: bytearray(duration) for x in SIGNALS}
    bounds = defaultdict(list)
    rows = 0
    with path.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            rows += 1
            k = r["resource"]
            if k in PHASES:
                bounds[k].extend(intervals(r))
            if k not in SIGNALS or (k in VXM and bypass(r["detail"])):
                continue
            for a,b in intervals(r):
                require(a < b <= duration, f"{path}: out-of-range pulse")
                bits[k][a:b] = b"\1"*(b-a)
    ((lo,hi),) = bounds["Session.Invocation"]
    require(bounds["C2C.HostOutput"] == [(hi, duration)], f"readback {path}")
    q = 0
    for a,b in sorted(bounds["C2C.HostInput"]+bounds["C2C.StatePageIn"]):
        require(a == q, f"input gap {path}")
        q = b
    require(lo == q, f"invocation {path}")
    for k,v in bits.items():
        require(not any(v[:lo]) and not any(v[hi:]), f"pulse outside invocation {k}")
    signals = {k: int.from_bytes(v, "little") for k,v in bits.items()}
    def union(keys):
        m = 0
        for k in keys:
            m |= signals[k]
        return m
    m,v = union(MXM),union(VXM)
    pure = (signals[WAIT] & ~(m|v)).bit_count()
    return dict(rows=rows,input=lo,ready=hi,store=duration-hi,net=hi-lo-pure,pure_wait=pure,
                holds=signals[HOLD].bit_count(),overlap=(m&v).bit_count(),
                mxm=sum(signals[k].bit_count() for k in MXM),
                vxm=sum(signals[k].bit_count() for k in VXM),
                sxm=union(SX).bit_count(),net_idle=hi-lo-pure-(m|v).bit_count())


def summation(parts, macs):
    def total(key):
        return sum(p[key] for p in parts)
    mxm,vxm=total("mxm"),total("vxm")
    def window(n):
        require(0 < n and 0 <= macs <= mxm * 320*320 and
                mxm <= 4*n and vxm <= 16*n, "slot count")
        return dict(cycles=n,mxm=mxm/(4*n),vxm=vxm/(16*n),logical_mac=macs/(4*320*320*n))
    wall = total("ready")+total("store")-parts[-1]["store"]
    return dict(total=window(wall),net=window(total("net")),diagnostic=parts[-1]["store"],
                mxm_slots=mxm,vxm_slots=vxm,logical_mac=macs,wait=total("pure_wait"),
                overlap=total("overlap"),sxm=total("sxm"),net_idle=total("net_idle"),
                page_holds=total("holds"),input=total("input"),first_load=parts[0]["input"],
                stores=total("store")-parts[-1]["store"],trace_rows=total("rows"))


def timings(path):
    def field(regex):
        return re.search(regex, data, re.MULTILINE).group(1)
    data = path.read_text()
    seconds=0
    for t in field(r"Elapsed .*:\s+([0-9:.]+)$").split(":"):
        seconds = seconds*60+float(t)
    user=float(field(r"User time \(seconds\): ([0-9.]+)"))
    sys=float(field(r"System time \(seconds\): ([0-9.]+)"))
    require(seconds > 0 and int(field(r"Exit status: (\d+)")) == 0, path)
    return dict(seconds=round(seconds,3),user=user,system=sys,
                cpu_pct=round((user+sys)/seconds*100,2),
                voluntary=int(field(r"Voluntary context switches: (\d+)")),
                involuntary=int(field(r"Involuntary context switches: (\d+)")),
                rss_kib=int(field(r"Maximum resident set size \(kbytes\): (\d+)")))


def compare_edges(before, after):
    fmt = struct.Struct("<16Q")
    names = ["DDR", "MEM", "MXM", "VXM", "system"]
    index = 0
    with before.open("rb") as a,after.open("rb") as b:
        while True:
            x,y = a.read(8192*fmt.size),b.read(8192*fmt.size)
            require(len(x)==len(y) and len(x)%fmt.size==0, "audit length mismatch")
            if not x:
                break
            if x != y:
                for p,q in zip(fmt.iter_unpack(x),fmt.iter_unpack(y)):
                    changed = [k for i,k in enumerate(names) if p[1+3*i:4+3*i]!=q[1+3*i:4+3*i]]
                    require(p==q, f"first divergence at edge {index} in {changed}")
                    index += 1
            else:
                index += len(x)//fmt.size
    return index

def read_run(root, run, chain, old):
    logs = (run/"run.log").read_text()
    control = (run/"control").read_text().splitlines()
    mode = run.name.rsplit("-", 1)[-1]
    require(mode in ("full","off"), run.name)
    program = control[0].split()[1]
    stage = Path(program).parents[1].name
    host = control[2]
    cfg = root/"build"/stage/"generated/include/ftlpu/core/hardware_config.hpp"
    require(file_hash(Path(program)) == control[0].split()[0], "runner changed")
    jobs = re.findall(r"FTLPU package=(\d+) begin=(\d+) end=(\d+) wall_ns=(\d+)",logs)
    require(len(jobs) in (1,6,12), f"missing package timing {run}")
    solo = len(jobs)==1
    key = next((p["key"] for p in chain["parts"] if (run/p["key"]).is_dir()), None)
    require(key, f"missing output {run}")
    test = key.split("/")[-1] if solo else f"block{len(jobs)//6}"
    cases = [p for p in chain["parts"] if p["key"]==key] if solo else chain["parts"][:len(jobs)]
    require(len(cases)==len(jobs) and len(re.findall(r"host_operations=0\b",logs))==len(jobs),
            f"unexpected host operations or missing packages in {run}")
    pages = [line for line in logs.splitlines() if "executable page complete:" in line]
    require(len(pages)==sum(p["pages"] for p in cases), f"page mismatch {run}")
    info = dict(stage=stage, case=test, mode=mode, host=host, cpu=control[5].split(":")[-1].strip(),
                load=control[4].split("load average:")[-1].strip(), started=control[1],
                cfg=file_hash(cfg),runner=control[0].split()[0], pages=len(pages),
                page_log=sha(("\n".join(pages)+"\n").encode()),packages=[],**timings(run/"time.txt"))
    if (run/"context.txt").exists():
        s,m,info["affinity"],tag,case,threads=(run/"context.txt").read_text().splitlines()
        require(s==stage and m==mode and run.name==tag, "run context")
        info["threads"]=int(threads)
    else:
        info["threads"]=1
    prev = next((d for d in old.get("runs",[]) if d["name"]==run.name and
                 d["runner"]==info["runner"] and d["started"]==info["started"]), None)
    parts = []
    edge = 0
    captures = {}
    h,w,n,d,inner = 5376,320,320,56*128,14336
    macs = {"attention": n*4*h*d+2*n*n*d,"ffn": n*3*h*inner}
    for i,(job,p) in enumerate(zip(jobs,cases)):
        number,a,b,wall = map(int,job)
        require(number==i and a==edge and b>a,"package continuity")
        edge=b
        name=p["key"]
        path=run/name
        output=file_hash(path/"output0.bin")
        gold="oracle/"+name.split('/')[0]+"/native-"+p["name"]+".bin"
        require(output==chain["sources"][gold], f"oracle mismatch {path}")
        step=dict(key=name, begin=a, end=b, wall_ns=wall, output=output)
        info["packages"].append(step)
        cap=path/"runtime.pipeline.csv"
        require(cap.exists()==(mode=="full"), f"mode {path}")
        for f in path.rglob("*"):
            if not f.is_file() or f.name=="output0.bin":
                continue
            captures[f.relative_to(run).as_posix()] = file_hash(f)
        if mode=="full":
            require((path/"task0/actual.runtime.ftlpu").is_file(), f"missing ICU image {path}")
            timing=None
            if prev and prev["packages"][i].get("trace")==captures[name+"/runtime.pipeline.csv"]:
                timing=prev["packages"][i]["signals"]
            step.update(trace=captures[name+"/runtime.pipeline.csv"],signals=timing or measure(cap,b-a))
            parts.append(step["signals"])
    info.update(name=run.name,cycles=edge,cps=round(edge/info["seconds"],3),
                artifacts=len(captures),artifact_hash=sha(json.dumps(captures,sort_keys=True).encode()))
    if mode=="full":
        info["windows"] = summation(parts,sum(macs.get(p["name"],0) for p in cases))
        require(info["windows"]["total"]["cycles"]+info["windows"]["diagnostic"]==edge,run)
    if (run/"edge.bin").exists():
        require((run/"edge.bin").stat().st_size==128*edge,"audit incomplete")
        info["edges"]=file_hash(run/"edge.bin")
    return info


def collect(root, path, tags):
    manifest=root/"fixtures/image/chain.json"
    chain=json.loads(manifest.read_bytes())
    old=json.loads(path.read_bytes()) if path.exists() else {}
    records=[]
    for run in sorted((root/"runs").iterdir()):
        if not run.is_dir() or run.name not in tags:
            continue
        if not (run/"exit").exists():
            continue
        require((run/"exit").read_text().strip()=="0", f"failed {run}")
        records.append(read_run(root,run,chain,old))
    for r in records:
        controls=[q for q in records if q["case"]==r["case"] and q["mode"]==r["mode"]
                  and q["stage"]==("auditbase" if "edges" in r else "base") and q["host"]==r["host"]]
        require(len(controls)<=1, "duplicate controls")
        if not controls:
            continue
        before=controls[0]
        for key in ["cpu","cycles","cfg","page_log","artifacts","artifact_hash"]:
            require(r[key]==before[key],f"{r['name']} divergence in {key}")
        for p,q in zip(r["packages"],before["packages"]):
            require({k:v for k,v in p.items() if k!="wall_ns"}==
                    {k:v for k,v in q.items() if k!="wall_ns"},f"Divergent package: {p['key']}")
        if "edges" in r:
            if r["edges"] != before["edges"]:
                compare_edges(root/"runs"/before["name"]/"edge.bin",root/"runs"/r["name"]/"edge.bin")
                raise ValueError("different digests")
        else:
            r["speedup"]=round(before["seconds"]/r["seconds"],4)
        r["baseline"]=before["name"]
    data=dict(chain=file_hash(manifest),runs=records)
    tmp=path.with_suffix(".partial")
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)
    for r in records:
        print(r["name"],r["cycles"],r["seconds"],r["cps"],r["cpu_pct"],r["rss_kib"],
              r.get("speedup","-"),r["artifact_hash"][:10],r["page_log"][:10])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path",type=Path)
    parser.add_argument("tags",nargs="+")
    parser.add_argument("--root",type=Path,default=Path("."))
    args=parser.parse_args()
    collect(args.root.resolve(),args.path,args.tags)
