"""Collect completed paired simulator runs. No hardware or model execution."""
import argparse
import csv
import hashlib
import json
import re
import struct
import shlex
from standalone import project
from collections import Counter, defaultdict
from pathlib import Path

MXM = ["MXM." + name + ".Compute" for name in ("E0", "E1", "W0", "W1")]
VXM = ["VXM.C" + str(i) for i in range(16)]
SFU = ["VXM.SFU" + str(i) for i in range(8)]
ARITHMETIC = VXM + SFU
WAIT = "ICU.PageReadyWait"
HOLD = "ICU.ComputeHold"
SX = ["SXM.E.Transpose", "SXM.W.Transpose"]
SIGNALS = set(MXM+ARITHMETIC+SX+[WAIT, HOLD, "VXM.CommandBusy"])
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
    nvx3 = False
    with path.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            rows += 1
            k = r["resource"]
            # Count all physical slots even if this wave never uses an SFU.
            if k in SFU or (k == "VXM.Command" and r["detail"].startswith("NVX3_")):
                nvx3 = True
            if k in PHASES:
                bounds[k].extend(intervals(r))
            if k not in SIGNALS or (k in ARITHMETIC and bypass(r["detail"])):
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
    m,v = union(MXM),union(ARITHMETIC)
    pure = (signals[WAIT] & ~(m|v)).bit_count()
    sample = dict(rows=rows,input=lo,ready=hi,store=duration-hi,net=hi-lo-pure,pure_wait=pure,
                holds=signals[HOLD].bit_count(),overlap=(m&v).bit_count(),
                mxm=sum(signals[k].bit_count() for k in MXM),
                vxm=sum(signals[k].bit_count() for k in ARITHMETIC),
                sxm=union(SX).bit_count(),net_idle=hi-lo-pure-(m|v).bit_count())
    # Preserve the receipt format for earlier sixteen-slot traces.
    if nvx3:
        sample["vxm_units"] = len(ARITHMETIC)
    return sample


def summation(parts, macs):
    def total(key):
        return sum(p[key] for p in parts)
    mxm,vxm=total("mxm"),total("vxm")
    widths = {p.get("vxm_units", len(VXM)) for p in parts if p["vxm"] or "vxm_units" in p}
    require(len(widths) <= 1, "mixed VXM architectures")
    units = next(iter(widths), len(VXM))
    require(units in (len(VXM), len(ARITHMETIC)), "invalid VXM width")
    def window(n):
        require(0 < n and 0 <= macs <= mxm * 320*320 and
                mxm <= 4*n and vxm <= units*n, "slot count")
        return dict(cycles=n,mxm=mxm/(4*n),vxm=vxm/(units*n),logical_mac=macs/(4*320*320*n))
    wall = total("ready")+total("store")-parts[-1]["store"]
    summary = dict(total=window(wall),net=window(total("net")),diagnostic=parts[-1]["store"],
                mxm_slots=mxm,vxm_slots=vxm,logical_mac=macs,wait=total("pure_wait"),
                overlap=total("overlap"),sxm=total("sxm"),net_idle=total("net_idle"),
                page_holds=total("holds"),input=total("input"),first_load=parts[0]["input"],
                stores=total("store")-parts[-1]["store"],trace_rows=total("rows"))
    if units != len(VXM):
        summary["vxm_units"] = units
    return summary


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

def endpoint_coverage(path, edges, *, require_all=True):
    """Read sidecar v2. Issue edges are physical, queue clocks can restart."""
    fields = {'c2c_tx': 1, 'c2c_rx': 4, 'c2c_dma': 3, 'sxm_permute': 2, 'sxm_transpose': 2}
    counts, switches = Counter(), Counter()
    unknown_pc = (1 << 64) - 1
    last = -1
    busy = set()
    with path.open('r', encoding='ascii') as file:
        for i, row in enumerate(file, 1):
            parts = row.rstrip('\n').split('\t')
            key = f'{path}:{i}'
            require(row.endswith('\n') and len(parts) >= 6, f'truncated issue at {key}')
            edge, kind, side, clock, pc, *attrs = parts
            require(kind in fields and len(attrs) == fields[kind], f'bad endpoint at {key}')
            edge, side, clock, pc = (int(x) for x in (edge, side, clock, pc))
            require(last <= edge < edges and 0 <= edge and side in (0, 1),
                    f'bad edge or side at {key}')
            require(0 <= pc < unknown_pc and 0 <= clock and all(int(a) >= 0 for a in attrs),
                    f'bad payload or missing PC at {key}')
            if edge != last:
                last = edge
                busy.clear()
            require((side, kind) not in busy, f'duplicate issue at {key}')
            busy.add((side, kind))
            counts[kind] += 1
            switches[f'{kind}.{side}'] += 1
    if require_all:
        require(counts['c2c_dma'] and counts['c2c_rx'] and counts['c2c_tx']
                and (counts['sxm_permute'] or counts['sxm_transpose']), 'missing SXM or C2C coverage')
    return dict(path=str(path), sha256=file_hash(path), bytes=path.stat().st_size,
                counts=dict(counts), by_port=dict(switches), total=sum(counts.values()))


def compare_endpoints(a, b):
    with a.open('rb') as left, b.open('rb') as right:
        line = 0
        while True:
            x, y = left.readline(), right.readline()
            line += 1
            require(x == y, f'endpoint issue differs at {line} in {b}: {x[:100]} vs {y[:100]}')
            if not x:
                return line - 1


def verify_fixture(root):
    image = root/"fixtures/image"
    chain = json.loads((image/"chain.json").read_bytes())
    for name, digest in chain["sources"].items():
        path = (image/name).resolve()
        require(path.is_relative_to(image) and file_hash(path) == digest, f"changed fixture {path}")
    # Check each bound model file against the per-package digest as well.
    for p in chain["parts"]:
        require(chain["sources"][p["key"]+"/model.ftlpum"] == p["package"], p["key"])
    standalone = root/"fixtures/standalone"
    views = project(image, standalone, verify=True) if standalone.is_dir() else {}
    return dict(source_files=len(chain["sources"]), standalone=views)


def invocation(root, run, program, control, cases):
    # Match both the command recorded by the launcher and the command
    # actually timed by GNU time. Preserve the early runs without context.txt.
    arg = [program, "--package"]
    clip = len(cases)==1 and cases[0]["name"] in ("attention","ffn")
    for p in cases:
        k = p["key"]
        inputs = str(root/"fixtures/standalone"/(p["name"]+".txt")) if clip else k+"/launch.txt"
        arg.extend([k+"/model.ftlpum", inputs, str(run/k)])
    require(shlex.split(control[6])==arg, f"launcher arguments {run}")
    line = (run/"time.txt").read_text().splitlines()[0]
    cmd = re.fullmatch(r'\s*Command being timed: "(.*)"', line)
    require(cmd, f"missing command {run}")
    argv = cmd[1].split()
    require(argv[:2]==["taskset","-c"] and argv[3:]==arg, f"timer arguments {run}")
    return argv[2]


def trace_files(path, mode, packages, final):
    # Also enumerate by *name*. Some shared NFS mounts served stale
    # readdir results after creating these subdirectories. Read the
    # expected files directly and keep all extra files in the digest.
    files = {f for f in path.rglob("*") if f.is_file() and f.name != "output0.bin"}
    if packages > 1:
        files.add(path/"actual.ddr_handoff.tsv")
        if mode == "full" and not final:
            files.add(path/"actual.ddr_store_icu.tsv")
    if mode == "full":
        files.update((path/"runtime.pipeline.csv", path/"task0/actual.runtime.ftlpu"))
        pre = path/"task0/actual.pre_execution"
        n = 0
        while (pre/f"pre_execution_{n}.ftlpu").is_file():
            files.add(pre/f"pre_execution_{n}.ftlpu")
            n += 1
        if pre.is_dir():
            require(n and sum(f.parent == pre for f in files) == n, f"pre-execution images {path}")
    else:
        require(not (path/"task0/actual.runtime.ftlpu").exists(), f"unexpected ICU file {path}")
    return files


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
    cpu_set = invocation(root, run, program, control, cases)
    info["affinity"] = cpu_set
    if (run/"context.txt").exists():
        s,m,info["affinity"],tag,case,threads=(run/"context.txt").read_text().splitlines()
        expected = test if solo and test in ("attention","ffn") else str(len(jobs))
        require((s,m,tag,case,info["affinity"]) == (stage,mode,run.name,expected,cpu_set),
                f"run context {run}")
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
        for f in trace_files(path, mode, len(jobs), i+1 == len(jobs)):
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
        sidecar = run/"edge.bin.issues.tsv"
        if stage.startswith('auditio-'):
            require(sidecar.is_file(), f"missing issue record in {run}")
        if sidecar.is_file():
            info['endpoints'] = endpoint_coverage(sidecar, edge, require_all=test == "block2")
    return info


def collect(root, path, tags, verify_sources=False, repeat_controls=()):
    manifest=root/"fixtures/image/chain.json"
    chain=json.loads(manifest.read_bytes())
    evidence=verify_fixture(root) if verify_sources else None
    old=json.loads(path.read_bytes()) if path.exists() else {}
    if old.get("chain") != file_hash(manifest): old={}
    records=[]
    for tag in sorted(set(tags)):
        require(re.fullmatch(r"[a-zA-Z0-9_-]+", tag), tag)
        require(not tag.startswith("train-"), "profile collection is not a timed run")
        run = root/"runs"/tag
        if not (run/"exit").exists():
            continue
        require((run/"exit").read_text().strip()=="0", f"failed {run}")
        records.append(read_run(root,run,chain,old))
    require(set(repeat_controls) <= set(tags), "unknown repeat control tag")
    for r in records:
        reference = ("auditio-base" if r["stage"].startswith("auditio-") else
                     "auditbase" if "edges" in r else "base")
        controls=[q for q in records if q["case"]==r["case"] and q["mode"]==r["mode"]
                  and q["name"] not in repeat_controls
                  and q["stage"]==reference and q["host"]==r["host"]]
        require(len(controls)<=1, "duplicate controls")
        if r["name"] in repeat_controls:
            require(len(controls) == 1 and r["stage"] == "base" and
                    r["runner"] == controls[0]["runner"] and r["threads"] == controls[0]["threads"],
                    "repeat must use the original measured executable and thread count")
            r["repeat_control"] = True
        if not controls:
            continue
        before=controls[0]
        for key in ["cpu","cycles","cfg","page_log","artifacts","artifact_hash"]:
            require(r[key]==before[key],f"{r['name']} divergence in {key}")
        for p,q in zip(r["packages"],before["packages"]):
            require({k:v for k,v in p.items() if k!="wall_ns"}==
                    {k:v for k,v in q.items() if k!="wall_ns"},f"Divergent package: {p['key']}")
        if "edges" in r:
            if 'endpoints' in r:
                require('endpoints' in before, 'missing endpoint reference')
                a, b = before['endpoints'], r['endpoints']
                n = compare_endpoints(root/a['path'], root/b['path'])
                require(n == a['total'] == b['total'] and a['sha256'] == b['sha256'],
                        f"endpoint issue mismatch in {r['name']}")
            if r["edges"] != before["edges"]:
                compare_edges(root/"runs"/before["name"]/"edge.bin",root/"runs"/r["name"]/"edge.bin")
                raise ValueError("different digests")
        else:
            r["speedup"]=round(before["seconds"]/r["seconds"],4)
        r["baseline"]=before["name"]
    # Disabling diagnostics may only affect host work and exported files.
    # Keep independent timing denominators while cross-checking the run itself.
    by_work = {}
    observed_edges, observed_issues = {}, {}
    for r in records:
        key = (r['case'], r['cfg'])
        if 'edges' in r:
            require(observed_edges.setdefault(key, r['edges']) == r['edges'],
                    f"physical trace changed in {r['name']}")
        if 'endpoints' in r:
            value = r['endpoints']['sha256']
            require(observed_issues.setdefault(key, value) == value,
                    f"endpoint trace changed in {r['name']}")
        signature = (r['cycles'], r['page_log'],
                     [(p['key'],p['begin'],p['end'],p['output']) for p in r['packages']])
        require(by_work.setdefault(key, signature) == signature,
                f"cross-run issue timing or output changed in {r['name']}")
    data=dict(chain=file_hash(manifest),runs=records)
    if evidence: data["evidence"]=evidence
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
    parser.add_argument("--verify-sources",action="store_true",
                        help="verify every frozen file and reconstruct the independent DDR inputs")
    parser.add_argument("--repeat-control", action="append", default=[],
                        help="verify an additional original run without replacing the fixed reference")
    args=parser.parse_args()
    collect(args.root.resolve(),args.path,args.tags,args.verify_sources,args.repeat_control)
