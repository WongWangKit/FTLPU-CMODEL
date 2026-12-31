"""Create an offline comparison from one or more study output directories."""

import csv
import json
import sys
from pathlib import Path


def decode_frame(row):
    fields = ("sl", "lanes", "length", "items", "ii", "count", "waves",
              "cycles", "reduce", "lhs_bf16", "rhs_bf16", "out_bf16",
              "input_beats", "output_beats", "k", "element_base", "path_start",
              "reduced_input")
    frame = {k: int(row[k]) for k in fields}
    frame.update({k: row[k] for k in ("path", "src", "aux", "workload")})
    frame["lut"] = 4 if row["arch"].endswith("4") else 8
    if "block" in row:
        frame.update(block=row["block"], logical_rows=int(row["logical_rows"]),
                     span=int(row["span"]), copies=int(row["copies"]))
        width = frame["sl"] * frame["lanes"]
        groups = (frame["logical_rows"] + width - 1) // width
        if (frame["waves"] != 1 or frame["copies"] < 1 or not 1 <= frame["count"] <= 1023 or
                groups * frame["span"] != frame["items"]):
            raise ValueError("Invalid resident video pass")
        if row["workload"].startswith("Decode-H3") and (row["io"] != "bf16" or any(
                frame[k] != 1 for k in ("input_beats", "output_beats", "ii",
                                         "lhs_bf16", "rhs_bf16", "out_bf16"))):
            raise ValueError("Regenerate H3 results with single-beat BF16 SR transfers")
    frame["heads"] = list(map(int, row["heads"].split()))
    frame["runs"] = []
    for run in row["issue_runs"].split():
        unit, op, arg, first, tag, count, latency = run.split(":")
        frame["runs"].append([unit, op, arg, int(first), int(tag),
                              int(count), int(latency)])
    return frame


SPECIAL = {'EXP', 'RCP', 'RSQRT', 'LOG'}
CAPACITY = {"basic": 16, "special": 8}


def validate_trace(frames, stats):
    """Check the compact per-stage records before publishing the viewer."""
    counts = dict(basic=0, special=0, bypass=0, pad=0, cycles=0, commands=0)
    shared = dict(shared_basic=0, shared_special=0)
    busy = dict(sl0_basic_cycles=0, sl0_special_cycles=0)
    next_base = {}
    for f in frames:
        if "block" in f:
            key = f["block"], f["path"], f["path_start"]
            if f["element_base"] != next_base.get(key, 0):
                raise ValueError(f"Missing or overlapping tensor chunk in {key}")
            next_base[key] = f["element_base"] + f["logical_rows"] * f["span"] * f["copies"]
        width, waves = len(f["heads"]), f["waves"]
        if any(h % f["length"] for h in f["heads"]):
            raise ValueError("Unexpected odd chain head")
        copies = f.get("copies", 1)
        counts["commands"] += waves * copies
        counts["cycles"] += f["cycles"] * copies
        units = set()
        post = False
        edge = f.get("startup", 4) + f["input_beats"]
        for unit, op, arg, first, tag, n, latency in f["runs"]:
            if (unit in units or first != edge or tag + n != f["count"]
                    or n != (1 if post else f["count"])):
                raise ValueError(f"Invalid launch sequence at {unit} in {f['path']}")
            inserted = stats["positions"] == 24 and op in SPECIAL
            if ((unit.startswith("S") != inserted) or
                    (not inserted and op in SPECIAL and int(unit[1:]) % 2 != 1)):
                raise ValueError(f"Invalid execution unit {unit} for {op}")
            units.add(unit)
            live = f["items"] // f["count"] if post else f["items"]
            counts["pad"] += (n * width * waves - live) * copies
            kind = "bypass" if op == "BYP" else "special" if op in SPECIAL else "basic"
            counts[kind] += live * copies
            if kind in CAPACITY:
                # On SL0 every real vector has data. The first input on each
                # active chain occupies the full latency, consecutive inputs
                # add at most one launch interval to the occupied time.
                # A reduction dedicates a whole chain to each real row.
                # Other chain heads can be entirely padding.
                first_inputs = f["items"] // f["count"] if f["reduce"] else min(live, width)
                busy[f"sl0_{kind}_cycles"] += copies * (first_inputs * latency
                    + (live - first_inputs) * min(latency, f["ii"]))
            # Even chain heads preserve relative column parity. Split the
            # shared subset for inspection without adding it to totals again.
            if kind != "bypass" and stats["positions"] == 16 and int(unit[1:]) % 2:
                shared["shared_" + kind] += live * copies
            edge += latency + 1
            if arg == "@":
                post = True
                edge += (f["count"] - 1) * f["ii"]
        if (not (f["length"] == 1 and units == {"S0"}) and
                {u for u in units if u.startswith("C")} != {f"C{i}" for i in range(f["length"])}):
            raise ValueError("Incomplete physical chain")
        if not post:
            edge += (f["count"] - 1) * f["ii"]
        if (edge - 1 + f["output_beats"] + f["sl"]) * waves != f["cycles"]:
            raise ValueError("Unexpected drain cycle")
    if any(stats[k] != v for k, v in counts.items()):
        raise ValueError(f"Trace counts disagree with summary {counts}")
    if "block" in frames[0]:
        if stats["positions"] == 16 and shared["shared_special"] != counts["special"]:
            raise ValueError("A special function outside a shared column")
        stats.update(shared)
        stats.update(busy)


def write_decode_resources(path, profiles):
    records = []
    for target, data in profiles.items():
        for key, stats in data.items():
            if "shared_basic" not in stats:
                continue
            context, io, goal, workload, arch = key.split("/")
            row = dict(target=target, context=context, goal=goal, workload=workload,
                       arch=arch[0], lut_copies=4 if arch.endswith("4") else 8, io=io)
            row.update({k: stats[k] for k in ("commands", "cycles", "rounds",
                                             "positions", "slots", "bypass")})
            is_a = arch[0] == "A"
            for kind, units in CAPACITY.items():
                row[kind + "_issues"] = stats[kind]
                row[kind + "_capacity"] = units * stats["rounds"]
                row[kind + "_alu_rate"] = stats[kind] / row[kind + "_capacity"]
                row["shared_" + kind + "_issues"] = stats["shared_" + kind] if is_a else ""
                busy = stats[f"sl0_{kind}_cycles"]
                row[f"sl0_{kind}_cycles"] = busy
                row[f"sl0_{kind}_occupancy"] = busy / (units * stats["cycles"])
            row["mapping_rate"] = (stats["basic"] + stats["special"]) / stats["slots"]
            row["bubble_rate"] = 1 - row["mapping_rate"]
            row["arithmetic_mapping_rate"] = (stats["basic"] + stats["special"]) / (24 * stats["rounds"])
            row["arithmetic_bubble_rate"] = 1 - row["arithmetic_mapping_rate"]
            records.append(row)
    if records:
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=records[0].keys())
            writer.writeheader()
            writer.writerows(records)


def write_h3_search(path, traces):
    output = []
    for hardware, runs in traces.items():
        for key, frames in runs.items():
            size, _, goal, workload, arch = key.split("/")
            if not workload.startswith("Decode-H3"):
                continue
            items = {f["block"]: f["search"] for f in frames if "search" in f}
            samples = {f["block"]: f for f in frames if "sample" in f}
            if len(items) != 8 or items.keys() != samples.keys():
                raise ValueError(f"Incomplete H3 search or numeric checks for {key}")
            prefix = [hardware, workload, size, goal, arch[0], 4 if arch.endswith("4") else 8]
            for label in ["总计", *items]:
                group = list(items.values()) if label == "总计" else [items[label]]
                prior, current, old_pass, passes = (sum(s[k] for s in group)
                                                   for k in ("before", "cycles", "old_pass", "bypass"))
                fixed = sum(s["candidates"].get("chunk-1023", s)["cycles"] for s in group)
                errors = [samples[label][k]["relative_l2"] for k in ("prior_sample", "sample")] if label in samples else ["", ""]
                output.append(prefix + [label, items[label]["chosen"] if label in items else "",
                                        prior, fixed, current, prior-current, 1-current/prior, old_pass, passes, *errors])
    if output:
        with path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["目标", "工作负载", "规模", "策略", "方案", "LUT", "算子", "选中映射",
                             "原周期", "固定Q输入优化周期", "独立优化周期", "减少周期", "减少比例",
                             "原直通", "优化直通", "原相对L2误差", "优化相对L2误差"])
            writer.writerows(output)


def read_profile(path, traces=None):
    def rows(file):
        for prefix in ("", "decode_"):
            table = path / (prefix + file)
            if prefix and not table.exists():
                continue
            with table.open(encoding="utf-8", newline="") as stream:
                yield from csv.DictReader(stream)

    def key(row):
        return "/".join(row[k] for k in ("k", "io", "goal", "workload", "arch"))

    data = {}
    for row in rows("summary.csv"):
        stats = {k: int(v) for k, v in row.items() if v.isdecimal()}
        if row["workload"].startswith("SwiGLU-H3") and row["io"] != "bf16":
            raise ValueError("Regenerate H3 results with BF16 Gate and Up")
        width = 24 if row["arch"].startswith("B") else 16
        if stats.get("positions") != width:
            raise ValueError("Regenerate study CSVs with per-architecture execution positions")
        stats["slots"] = width * stats["rounds"]
        used = sum(stats[k] for k in ("basic", "special", "bypass", "masked",
                                      "disabled_sfu", "post_idle", "pad"))
        if used != stats["slots"] or (width == 16 and stats["disabled_sfu"]):
            raise ValueError("Incorrect execution slot accounting")
        if any(stats[k] > units * stats["rounds"] for k, units in CAPACITY.items()):
            raise ValueError("ALU use exceeds physical capacity")
        stats["frames"] = []
        data[key(row)] = stats
    for row in rows("mapping.csv"):
        frame = [row[k] for k in ("path", "src", "aux", "head_count", "cycles", "placement")]
        frame[4] = str(int(frame[4]) * int(row.get("copies", 1)))
        data[key(row)]["frames"].append(frame)
        if traces is not None and row["arch"] != "native" and row.get("issue_runs"):
            traces.setdefault(key(row), []).append(decode_frame(row))
    if traces and any("/Decode-H3" in name for name in traces):
        with (path / "h3_accuracy.csv").open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                frames = traces[key(row)]
                target = next(f for f in frames if f["block"] == row["block"] and f["path"] == row["path"])
                sample_key = "sample" if row["variant"] == "selected" else "prior_sample"
                target[sample_key] = {k: float(row[k]) for k in
                                    ("sample_rows", "width", "relative_l2", "max_abs", "max_mass_error") if row[k]}
        search = {}
        with (path / "h3_search.csv").open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                entry = search.setdefault((key(row), row["block"]), {})
                entry[row["variant"]] = {k: int(row[k]) for k in ("cycles", "bypass", "sr_pairs")}
        for (program, block), costs in search.items():
            frames = [f for f in traces[program] if f["block"] == block]
            selected, = (k for k in costs if k.startswith("selected-"))
            base, chosen = costs["baseline"], costs[selected]
            if (chosen["cycles"] > base["cycles"] or costs[selected[9:]] != chosen or
                    sum(f["copies"] * f["cycles"] for f in frames) != chosen["cycles"]):
                raise ValueError(f"Invalid H3 optimization record {program} {block}")
            frames[0]["search"] = dict(chosen, before=base["cycles"], old_pass=base["bypass"],
                                       chosen=selected[9:], candidates=costs)
    for name, s in data.items():
        if s["cycles"] != sum(int(f[4]) for f in s["frames"]):
            raise ValueError("Frame totals disagree with summary")
        if traces and not name.endswith("/native"):
            validate_trace(traces[name], s)
    return data


PAGE = r"""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>VXM · ALU 组织与算子映射</title>
<style>
*{box-sizing:border-box}body{background:#f3f6f8;color:#15283c;margin:0;font:14px/1.55 "Segoe UI","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1250px;margin:auto;padding:28px 3vw}h1{font-size:28px;letter-spacing:-.5px;margin:4px 0}
h2{font-size:18px;margin:0 0 8px}p{color:#526678;margin:7px 0}small{font-weight:700;letter-spacing:2px;color:#04685e}
nav,section{background:white;padding:18px 22px;border:1px solid #d9e1e7;border-radius:12px;margin:16px 0;overflow:auto}
nav{display:flex;gap:18px;flex-wrap:wrap;background:#132f42;color:white}
label{display:grid;gap:5px;font-size:12px}select{font:inherit;font-size:14px;padding:6px 10px;border-radius:6px;background:#26485d;border:1px solid #557588;color:white}
table{width:100%;border-collapse:collapse}td,th{border-bottom:1px solid #e8edf0;padding:8px;text-align:right;white-space:nowrap}
th{font-size:13px;color:#506477;background:#f4f7f9}td:first-child,th:first-child{text-align:left}
.bar{min-width:160px;display:flex;height:17px;border-radius:4px;overflow:hidden}.bar i{display:block}
.legend{display:flex;gap:15px;flex-wrap:wrap;font-size:12px;margin:12px 0}.legend i{display:inline-block;height:10px;width:10px;border-radius:2px;margin-right:5px}
button{cursor:pointer;font:inherit;background:none;border:0;padding:0;color:#03655f;font-weight:600;text-decoration:underline;text-underline-offset:3px}
tr.focus{background:#e7f5f2}tr.probe td:first-child{border-left:3px solid #efa749}tr:hover{background:#f1f7fb}
.win{color:#086a5b;font-weight:bold}.loss{color:#a54220;font-weight:bold}code{display:inline-block;background:#e2effb;color:#174d7c;padding:3px 5px;border-radius:4px;margin:2px}
code.special{background:#c9f2e8;color:#095449}code.pass{background:#ffedcb;color:#8b4b08}.note{font-size:13px}#detail td:last-child{text-align:left;white-space:normal;min-width:280px}
</style>
<main>
<small>FTLPU CMODEL &nbsp; / &nbsp; VXM</small>
<h1>ALU 组织与算子映射</h1>
<a id="cycles" hidden style="float:right;color:#03655f;font-weight:600"></a>
<a id="video" hidden style="color:#03655f;font-weight:600">H3 DiT 层 · 配置总览与流水线 ↗</a>
<p>A、B 在立即数选择前保留第二路 SR，供后级使用。现有结构和 A 各有 16 个 ALU。A 由奇数列 ALU 直接执行四种特殊函数。B 每对基本 ALU 配一个独立 SFU，共 24 个执行位置。数字 4 和 8 表示每个 SL 每个 lane 的 LUT 副本数。</p>
<nav>
<label>硬件目标<select id="target"></select></label>
<label>独立向量组 × K<select id="size"><option value="8">1 × 8</option><option value="16" selected>8 × 16</option><option value="128">8 × 128</option></select></label>
<label>普通算子输入与最终输出<select id="io"><option value="fp32">FP32</option><option value="bf16">BF16</option></select></label>
<label>优化顺序<select id="goal"><option value="slots">资源优先</option><option value="time">周期优先</option></select></label>
<label>统计范围<select id="mix"><option value="all">12 个算子各一次</option><option value="std">组合 · 普通 SwiGLU</option><option value="h3">组合 · H3</option><option value="fused">组合 · H3 融合</option><option value="single">下方选中算子</option></select></label>
</nav>
<section>
<h2 id="title"></h2>
<p id="scope"></p>
<div id="legend" class="legend"></div>
<table id="summary"></table>
<p class="note">按轮统计时，基本占用率按 16 个 ALU 计算，特殊占用率按 8 个支持特殊函数的单元计算。A 的多功能列按实际运算分类。两项占用率不能相加。映射率按全部位置统计，现有结构和 A 每轮 16 个，B 每轮 24 个。每拍有效运算数按总周期计算。Bypass 率以有效向量经过的运算级和直通级为分母。全程利用率另计 SR 间隔、启动和排空。所有拍数只覆盖 VXM。</p>
</section>
<section>
<h2>各算子的执行周期与映射率</h2>
<p>点击名称查看单个算子的资源分布和链内顺序。橙色标记为补充实验，不计入 12 项合计。</p>
<table id="ops"></table>
</section>
<section>
<h2 id="selected"></h2>
<p>每行是一种配置。C 为链内 ALU 列号，S 仅表示 B 独立的 SFU。绿色为特殊函数操作。$ 表示上一段的输出，@ 表示累加器。链数包含镜像。H3 的 Gate 和 Up 输入固定为 BF16，内部采用 FP32，s 和 y 写回时舍入到 BF16。</p>
<table id="detail"></table>
<p class="note">假定 SR 按时供数，各链同步启动，完成排空后才能换配置。4 副本按每四列每函数一个读口筛选。8 副本允许同组并发同函数。未包含 MEM 搬运、跨算子重叠、布线时序或面积测量。</p>
</section>
</main>
<script>
const data=__DATA__;
const $=id=>document.getElementById(id), select=id=>$(id).value;
const architectures=['native','A4','B4','A','B'], labels=['现有','A4','B4','A8','B8'];
const names=[...new Set(Object.keys(Object.values(data)[0]).map(k=>k.split('/')[3]))].filter(n=>!n.startsWith('Decode'));
const fields=['basic','special','bypass','disabled_sfu','masked','post_idle','pad'];
const colors=['#387fbd','#00977e','#efa749','#9cacbf','#ccd5e0','#946bad','#bd786c'];
const legend=['基本运算','特殊函数','Bypass','B 未启用的 SFU','未启用链','归约等待','补齐'];
let chosen='SwiGLU';
const pct=x=>(x*100).toFixed(2)+'%';
const delta=(a,b)=>'<span class="'+(b<a?'win':b>a?'loss':'')+'">'+(b>a?'+':'')+((b-a)/a*100).toFixed(1)+'%</span>';
const row=(a,cls='',tag='td')=>'<tr class="'+cls+'">'+a.map(x=>'<'+tag+'>'+x+'</'+tag+'>').join('')+'</tr>';
const head=a=>row(a,'','th');
const fill=s=>(s.basic+s.special)/s.slots;
const ioFor=name=>name.startsWith('SwiGLU-H3')?'bf16':select('io');
const get=(name,arch)=>data[select('target')][[select('size'),ioFor(name),select('goal'),name,arch].join('/')];
function draw(){
 const link=$('cycles'), viewer=__VIEWER__;
 if(viewer){
  $('video').hidden=!Object.keys(data[select('target')]).some(k=>k.includes('/Decode/'));
  $('video').href=viewer+'#'+new URLSearchParams({target:select('target'),goal:select('goal'),op:'Decode-H3'});
  link.hidden=false;
  link.href=viewer+'#'+new URLSearchParams({target:select('target'),size:select('size'),io:ioFor(chosen),goal:select('goal'),op:chosen});
  link.textContent='查看 '+chosen+' 逐拍对照 ↗';
 }
 const mode=select('mix');
 const mix=mode==='all'?names.filter(n=>!get(n,'A').probe):mode==='single'?[chosen]:
  ['RMSNorm','RMSNorm','Residual','Residual','RoPE','Softmax',({std:'SwiGLU',h3:'SwiGLU-H3',fused:'SwiGLU-H3-fused'})[mode]];
 $('title').textContent=mode==='single'?chosen+' · 资源分布':'资源分布与执行周期';
 $('scope').textContent=mode==='all'?'相同规模下各运行一次，按实际操作数和总槽位汇总。':mode==='single'?'单算子独立运行。':'示例组合，按顺序累加各项的独立开销。'+mix.join(' + ');
 const stats=architectures.map(a=>{
  const out={};
  for(const n of mix) for(const [k,v] of Object.entries(get(n,a))) if(typeof v==='number')out[k]=(out[k]||0)+v;
  return out;
 });
 $('summary').innerHTML=head(['组织','全部槽位分布','基本占用率','特殊占用率','映射率','Bypass 率','全程利用率','有效运算/拍','命令','周期','相对现有'])+
  stats.map((s,i)=>row([labels[i],'<div class="bar">'+fields.map((f,j)=>{
    let v=pct(s[f]/s.slots);
    return '<i title="'+legend[j]+' '+s[f]+' · '+v+'" style="background:'+colors[j]+';width:'+v+'"></i>';
  }).join('')+'</div>',pct(s.basic/(16*s.rounds)),pct(s.special/(8*s.rounds)),pct(fill(s)),pct(s.bypass/(s.bypass+s.basic+s.special)),pct(fill(s)*s.rounds/s.cycles),((s.basic+s.special)/s.cycles).toFixed(2),s.commands,s.cycles,delta(stats[0].cycles,s.cycles)])).join('');
 $('ops').innerHTML=head(['算子',...labels,'B4 相对 A4','B8 相对 A8'])+names.map((n,i)=>{
   const a=architectures.map(k=>get(n,k));
   return row(['<button data-index="'+i+'">'+n+'</button>',...a.map(s=>s.cycles+' · '+pct(fill(s))),
    delta(a[1].cycles,a[2].cycles),delta(a[3].cycles,a[4].cycles)],(chosen===n?'focus ':'')+(a[0].probe?'probe':''));
 }).join('');
 $('selected').textContent=chosen+' · '+ioFor(chosen).toUpperCase()+' 输入 · 固定 SR 下的链映射';
 $('detail').innerHTML=head(['组织','目标','输入','链数','拍数','链长 / 链头列 / 波次 × 重复 / 发射间隔 / 执行顺序'])+
   architectures.map((a,i)=>get(chosen,a).frames.map(([dst,x,y,count,cycles,layout])=>{
    const words=layout.trim().split(' ');
    const cells=words.slice(4).map(w=>'<code class="'+(/^(EXP|RCP|RSQRT|LOG)\./.test(w)?'special':w.startsWith('BYP')?'pass':'')+'">'+w+'</code>').join('');
    return row([labels[i],dst,x+(y?' + '+y:''),count,cycles,words.slice(0,4).join(' ')+'<br>'+cells]);
   }).join('')).join('');
}
$('target').innerHTML=Object.keys(data).map(k=>'<option>'+k+'</option>').join('');
$('legend').innerHTML=legend.map((x,i)=>'<span><i style="background:'+colors[i]+'"></i>'+x+'</span>').join('');
$('ops').onclick=e=>{if(e.target.tagName==='BUTTON'){chosen=names[+e.target.dataset.index];$('mix').value='single';draw();}};
document.querySelectorAll('select').forEach(e=>e.onchange=draw);
draw();
</script></html>"""


def embed(obj):
    return json.dumps(obj, separators=(",", ":")).replace("<", r"\u003c")


def broadcast_report(folder):
    """Reuse the cycle viewer and validate both H3 configurations before export."""
    import subprocess

    def rows(name):
        with (folder / name).open(encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream))

    def key(r):
        return "/".join(r[k] for k in ("k", "io", "goal", "workload", "arch"))

    traces = {}
    routes = {(key(r), int(r["start"])): r for r in rows("routing.csv")}
    offsets = {}
    next_fetch = {}
    for r in rows("decode_mapping.csv"):
        name = key(r)
        f = decode_frame(r)
        f.update(variant=r["arch"], startup=4)
        t = offsets.get(name, 0)
        if f["variant"] == "B+":
            cfg = routes.pop((name, t))
            length = f["length"]
            header = int(cfg["config_hex"].split()[0], 16)
            if (length not in (1, 2, 4) or int(cfg["locals"]) != length or
                    1 << (header & 3) != length):
                raise ValueError(f"Invalid B+ chain length in {name} at T{t}")
            ports = [p.split(":") for p in cfg["ports"].split()]
            assert (cfg["block"], cfg["path"]) == (f["block"], f["path"])
            assert [int(p[0]) for p in ports] == f["heads"]
            assert len(set(p[-1] for p in ports)) == len(ports)
            assert int(cfg["copies"]) == f["copies"]
            fetch, ready, issue = (int(cfg[k]) for k in ("fetch", "decode_ready", "exec"))
            assert fetch == next_fetch.get(name, 0) and ready == fetch + 3
            assert issue == max(t, ready) == t + int(cfg["startup"]) - 1
            assert int(cfg["first_end_exclusive"]) == t + f["cycles"]
            assert int(cfg["end_exclusive"]) == t + f["cycles"] * f["copies"]
            next_fetch[name] = issue + (f["copies"] - 1) * f["cycles"] + 1
            f.update(startup=int(cfg["startup"]), ports={p[0]: p[1:] for p in ports})
        traces.setdefault(name, []).append(f)
        offsets[name] = t + f["cycles"] * f["copies"]
    if routes:
        raise ValueError("unused routing records")
    for r in rows("h3_accuracy.csv"):
        f = next(f for f in traces[key(r)] if r["block"] == f["block"])
        f["sample"] = {k: float(r[k]) for k in ("sample_rows", "width", "relative_l2", "max_abs")}
    for r in rows("decode_summary.csv"):
        stats = {k: int(r[k]) for k in list(r)[7:]}
        validate_trace(traces[key(r)], stats)
        traces[key(r)][0]["checks"] = stats
    src = Path(__file__).parent
    html = (src / "cycles.html").read_text(encoding="utf-8")
    for part, file in (("MODEL", "timeline.js"), ("OVERVIEW", "overview.js")):
        html = html.replace("__" + part + "__", (src / file).read_text(encoding="utf-8"))
    frame = next(iter(traces.values()))[0]
    data = {"vxm-rtl-lpu" + str(frame["sl"] * frame["lanes"]): traces}
    page = folder / "H3-B-vs-Bplus.html"
    page.write_text(html.replace("__TRACES__", embed(data)).replace(
        "__REPORT__", embed("comparison.csv")), encoding="utf-8")
    subprocess.run(["node", str(src / "broadcast_report.cjs"), str(page)], check=True)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--broadcast":
        broadcast_report(Path(sys.argv[2]))
        sys.exit(0)
    if len(sys.argv) < 3:
        raise SystemExit("usage: report.py OUTPUT.html RESULT_DIR [RESULT_DIR...]")
    target = Path(sys.argv[1])
    profiles, traces = {}, {}
    for path in map(Path, sys.argv[2:]):
        runs = {}
        profiles[path.name] = read_profile(path, runs)
        if runs:
            traces[path.name] = runs
    viewer = target.with_name(target.stem + "-cycles.html")
    write_decode_resources(target.with_name(target.stem + "-resources.csv"), profiles)
    if traces:
        write_h3_search(target.with_name(target.stem + "-h3-optimization.csv"), traces)
        html = Path(__file__).with_name("cycles.html").read_text(encoding="utf-8")
        model = Path(__file__).with_name("timeline.js").read_text(encoding="utf-8")
        overview = Path(__file__).with_name("overview.js").read_text(encoding="utf-8")
        html = html.replace("__OVERVIEW__", overview)
        html = html.replace("__MODEL__", model).replace("__REPORT__", embed(target.name))
        viewer.write_text(html.replace("__TRACES__", embed(traces)), encoding="utf-8")
    page = PAGE.replace("__VIEWER__", embed(viewer.name if traces else ""))
    target.write_text(page.replace("__DATA__", embed(profiles)), encoding="utf-8")
