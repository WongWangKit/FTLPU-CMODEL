// Usage: node tools/vxm/check_timeline.cjs results/vxm-study.html [--bubbles]
// Add --bubbles to export SL0 counts after all validation passes.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const VXM = require('./timeline.js');

const report = process.argv[2] || 'results/vxm-study.html';
const main = fs.readFileSync(report,'utf8');
const viewer = fs.readFileSync(report.replace(/\.html$/, '-cycles.html'),'utf8');
const stats = JSON.parse(main.match(/const data=(\{[^\r\n]*\});/)[1]);
const traces = JSON.parse(viewer.match(/id="traces">([^<]+)<\/script>/)[1]);
const exportCounts=process.argv.includes('--bubbles');
const csv=[['目标','工作负载','规模','输入输出','策略','方案','LUT','SL','口径','层次','算子','配置','步骤',
  '周期数','总单元拍','有效单元拍','空泡单元拍','空泡率',...Object.values(VXM.reasons)]];
const byKeys=Object.keys(VXM.bypassReasons);
const byPass=[['目标','工作负载','规模','策略','方案','LUT','SL','配置段','算子','步骤','链内顺序',
  '链长','并行链数','重复块数','BYP 单元拍',...Object.values(VXM.bypassReasons)]];
const operators=[['目标','工作负载','规模','策略','方案','LUT','SL','算子','配置段','链长×并行链数',
  '周期数','按轮基本占用率','按轮特殊占用率','按轮算术映射率','逐拍基本占用率','逐拍特殊占用率',
  '直通单元拍','空泡单元拍','统一算术资源空泡率','SR 双拍间隔单元拍']];
function record(target,key,commands,level,block='',c=null) {
  const [size,io,goal,workload,arch]=key.split('/');
  for(const equal of [true,false]) {
    const b=VXM.bubbles(commands,0,equal);
    if(equal && workload.startsWith('Decode-H3')) {
      const prefix=[target,workload,size,goal,arch[0],arch.endsWith('4')?4:8,0];
      const by=byKeys.map(k=>b.counts[k]),passes=by.reduce((a,b)=>a+b,0);
      if(c && passes)byPass.push([...prefix,c.index+1,block,c.path,
        c.runs.map(r=>r[2]==='@'&&r[1]==='ADD'?'SUM':r[1]).join(' → '),
        c.length,c.heads.length,c.copies,passes,...by]);
      if(!c) {
        const u=VXM.resources(commands,arch[0]),cycles=b.total/24;
        const patterns=[...new Set(commands.map(x=>'L'+x.length+'×'+x.heads.length))];
        operators.push([...prefix,block||'总计',commands.length,patterns.join(' / '),cycles,u.basicRate,
          u.specialRate,(u.basic+u.special)/(24*u.rounds),b.counts.basic/(16*cycles),
          b.counts.special/(8*cycles),passes,b.idle,b.idle/b.total,
          b.counts.spacing+b.counts.inputGap+b.counts.outputGap]);
      }
    }
    csv.push([target,workload,size,io,goal,arch[0],arch.endsWith('4')?4:8,0,equal?'统一算术资源':'执行位置',
      level,block,c?c.index+1:'',c?.path||'',commands.reduce((n,x)=>n+x.end-x.start,0),
      b.total,b.busy,b.idle,b.idle/b.total,...VXM.causeKeys.map(k=>b.counts[k])]);
  }
}
function validateLocations(c,lastSL) {
  const isH3=c.workload.startsWith('Decode-H3');
  if(!isH3)return;
  const r=c.layout[c.chains[0].ids[0]];
  for(const tile of new Set([0,c.copies-1])) {
    const begin=c.element_base+tile*c.logical_rows*c.span;
    assert.equal(VXM.elementIndex(c,tile,0,0,0),begin);
    const last=(c.logical_rows-1)%(c.sl*c.lanes),endSL=Math.floor(last/c.lanes),endLane=last%c.lanes;
    assert.equal(VXM.elementIndex(c,tile,c.items-1,endSL,endLane),begin+c.logical_rows*c.span-1);
    for(const index of [0,c.items-1]) {
      const loc=VXM.coordinates(c,r,tile,index,endSL,endLane);
      if(c.path==='coeff') {
        assert(loc.modality && loc.channel>=0 && loc.channel<5376);
        if(endSL<lastSL)assert.equal(VXM.coordinates(c,r,tile,c.items-1,lastSL,0),null);
        continue;
      }
      assert.ok(loc.token>=0 && loc.token<c.k);
      if(c.path==='scaleQ')assert.ok(loc.tensor==='Q'&&loc.head<56&&loc.dim<128);
      else if(c.block==='Softmax') {
        if(c.path.endsWith('Tail'))assert.ok(loc.key>=Math.floor(c.k/c.chunk)*c.chunk);
        if(c.path==='partMax'||c.path==='partSum')assert.ok(loc.key<Math.floor(c.k/c.chunk)*c.chunk);
        assert.ok(loc.head>=0 && loc.head<56 && loc.key>=0 && loc.keyEnd<c.k);
        if(c.path==='exp'){
          const flat=(loc.head*c.k+loc.token)*c.k+loc.key;
          assert.equal(flat,begin+(index+1)*c.sl*c.lanes-1);
        }
      } else if(c.block==='SwiGLU-H3')assert.ok(loc.ffn>=0 && loc.ffn<14336);
      else if(c.block==='QK-Norm'||c.block==='RoPE'){
        assert.ok(loc.head>=0&&loc.head<56);
        if(c.block==='RoPE'){
          assert.ok(loc.dim>=0 && loc.dim<96);
          if(loc.trig==='sin')assert.equal(Math.abs(loc.paired-loc.dim),48);
        }
      }
      else assert.ok(loc.channel>=0 && loc.channelEnd<5376);
    }
  }
}
let programs=0, modeledTicks=0, ticks=0, transactions=0, videoLayers=0, residentCommands=0;
for (const [target, map] of Object.entries(traces)) {
  const cases = Object.keys(stats[target]).filter(key=>!key.endsWith('/native'));
  assert.deepEqual(Object.keys(map).sort(), cases.sort());
  for (const [key, frames] of Object.entries(map)) {
    const p=VXM.build(frames,key.split('/').at(-1)[0]);
    const goal=stats[target][key], lastSL=frames[0].sl-1;
    const counts={basic:0,special:0,bypass:0,pad:0};
    let basicCycles=0, specialCycles=0;
    let issued=0, returned=0, sharedBasic=0, sharedSpecial=0, previousEnd=0;
    assert.equal(p.cycles,goal.cycles);
    assert.equal(p.loads,goal.commands);
    assert.equal(p.units.length,goal.positions);
    assert.equal(p.fill,(goal.basic+goal.special)/(goal.rounds*goal.positions));
    if (p.arch==='A') {
      assert.deepEqual(p.units,Array.from({length:16},(_,i)=>'C'+i));
      assert.equal(goal.disabled_sfu,0);
    }
    if (key.includes('/Decode')) {
      const groups=p.commands.map(c=>c.block).filter((b,i,all)=>!i || b!==all[i-1]);
      assert.deepEqual(groups,['RMS-Attn',...(key.includes('Decode-H3')?['QK-Norm']:[]),'RoPE','Softmax','Residual-Attn','RMS-FFN',
        key.includes('Decode-H3')?'SwiGLU-H3':'SwiGLU','Residual-FFN']);
      const exp=p.commands.filter(c=>c.block==='Softmax'&&c.path==='exp');
      if(p.arch==='B') {
        for(const c of exp) {
          assert.deepEqual(c.chains[0].ids,['C0','C1','S0']);
          assert.deepEqual(c.runs.map(r=>r[1]),['MUL','SUB','EXP']);
          assert.equal(c.aux,'max');
          assert.equal(c.usage.passes,0);
        }
        assert.equal(exp[0].heads.length,key.endsWith('/B4')?4:8);
      }
      if(key.includes('Decode-H3')){
        const n=Number(key.split('/')[0]);
        const volume=(b,path)=>p.commands.filter(c=>c.block===b&&c.path===path&&c.src!=='$')
          .reduce((s,c)=>s+c.logical_rows*c.span*c.copies,0);
        assert.equal(volume('Softmax','exp'),56*n*n);
        assert.equal(volume('Softmax','partMax')+volume('Softmax','partMaxTail'),56*n*n);
        const scaled=volume('Softmax','scaleQ');
        if(scaled) {
          assert.equal(scaled,56*n*128);
          assert.ok(exp.every(c=>c.src==='scaledScores' && c.runs.some(r=>r[1]==='EXP')));
        }
        assert.equal(volume('Softmax','prob'),56*n*n);
        assert.equal(volume('SwiGLU-H3','y'),14336*n);
        assert.equal(volume('RMS-Attn','sum2'),5376*n);
        assert.equal(volume('QK-Norm','sum2'),2*56*128*n);
        assert.equal(volume('RoPE','prod'),2*2*56*96*n);
        assert.equal(volume('RoPE','rot'),2*56*96*n);
        assert.equal(volume('RMS-FFN','sum2'),5376*n);
        assert.equal(volume('Residual-FFN','add'),5376*n);
        assert.equal(volume('Residual-Attn','add'),5376*n);
        assert.equal(volume('Softmax','partSum')+volume('Softmax','partSumTail'),56*n*n);
        for(const block of ['RMS-Attn','RMS-FFN']){
          assert.equal(volume(block,'coeff'),3*5376);
          assert.equal(volume(block,'shifted'),5376*n);
        }
        const selected=p.commands.filter(c=>c.search);
        assert.equal(selected.length,8);
        for(const c of selected) {
          const cfg=p.commands.filter(x=>x.block===c.block);
          const sum=cfg.reduce((n,x)=>n+x.end-x.start,0);
          assert.equal(sum,c.search.cycles);
          assert(sum<=c.search.before);
          assert.equal(cfg.reduce((n,x)=>n+x.usage.passes,0),c.search.bypass);
        }
        assert.equal(key.split('/')[1],'bf16');
        for(const c of p.commands) {
          for(const field of ['lhs_bf16','rhs_bf16','out_bf16','input_beats','output_beats','ii'])
            assert.equal(c[field],1,key+' '+c.block+' '+c.path+' '+field);
        }
        assert.equal(goal.beat_gap_slots,0);
      }
      videoLayers++;
    }
    if(key.includes('/SwiGLU-H3'))assert.equal(key.split('/')[1],'bf16');
    const h3=p.commands.filter(c=>c.block==='SwiGLU-H3'||key.includes('/SwiGLU-H3'));
    if(key.includes('H3')) {
      assert.ok(h3.some(c=>c.src==='x') && h3.some(c=>c.aux==='z'));
      for(const c of h3) {
        if(c.src==='x'||c.src==='s')assert.equal(c.lhs_bf16,1);
        if(c.aux==='x'||c.aux==='z')assert.equal(c.rhs_bf16,1);
        if(c.path==='h' && c.src==='x')assert.equal(c.input_beats,1);
        assert.equal(c.out_bf16,Number(key.includes('Decode-H3')||c.path==='s'||c.path==='y'));
      }
    }
    for (const c of p.commands) {
      assert.equal(c.start,previousEnd);
      previousEnd=c.end;
      if (c.block) {
        validateLocations(c,lastSL);
        assert.equal(c.waves,1);
        assert.ok(c.count>0 && c.count<=1023);
        let scalars=0;
        for (let i=0;i<c.items;i++) for (let sl=0;sl<c.sl;sl++)
          scalars+=VXM.validLanes(c,i,sl);
        assert.equal(scalars,c.logical_rows*c.span);
        assert.equal(VXM.validLanes(c,c.items,0),0);
        const last=VXM.snapshot(p,c.end-2,lastSL);
        assert.equal(last.write.i,c.count-1);
        assert.equal(last.write.part,c.output_beats-1);
        assert.equal(VXM.snapshot(p,c.end-1,lastSL).phase,'本 SL 排空');
        assert.equal(last.tile,c.copies-1);
        if(c.copies>1) {
          assert.equal(VXM.snapshot(p,c.start+c.duration,0).t,0);
          assert.equal(VXM.snapshot(p,c.start+c.duration,0).tile,1);
        }
        residentCommands+=c.copies;
      }
      assert.deepEqual(Object.keys(c.layout),p.units);
      assert.deepEqual(c.chains.map(g=>g.head),c.heads);
      const connected=c.chains.flatMap(g=>g.ids);
      assert.deepEqual([...connected,...p.units.filter(id=>c.layout[id].disabled)].sort(),
                       [...p.units].sort());
      for(const g of c.chains){
        assert.deepEqual(g.ids.map(id=>c.layout[id].op),c.runs.map(r=>r[1]));
        assert.deepEqual(g.ids.filter(id=>id.startsWith('C')),
                         Array.from({length:c.length},(_,i)=>'C'+(g.head+i)));
      }
      for (const r of Object.values(c.layout)) {
        if (r.disabled) continue;
        if (p.arch==='A' && r.special) assert.equal(+r.id.slice(1)%2,1);
        assert.equal(r.id.startsWith('S'),p.arch==='B' && r.special);
      }
      const arrivals=Array.from({length:c.done+1},()=>[]);
      // Independently union the inclusive time intervals of all data
      // entering each unit. A new input is not required to keep it busy.
      const lastValid={},lastAny={};
      let read=0, write=0, exec=0, basic=0, special=0, oddBasic=0, oddSpecial=0;
      for (let local=0;local<=c.done;local++) {
        const t=c.start+local, s=VXM.snapshot(p,t,0);
        assert.equal(s.c.index,c.index);
        if(s.read) read++;
        if(s.write) write++;
        if(s.exec) exec++;
        let tickBasic=0, tickSpecial=0;
        let busy=0;
        for(const [id,u] of Object.entries(s.units)) {
          if(u.issue) {
            lastAny[id]=local+u.run.latency-1;
            if(u.issue.valid)lastValid[id]=lastAny[id];
          }
          const usingData=lastValid[id]>=local;
          const expected=u.run.disabled?'off':!usingData?(lastAny[id]>=local?'pad':'idle'):
            u.run.op==='BYP'?'byp':u.run.special?'special':'alu';
          assert.equal(u.occupancy,expected);
          const why=VXM.reason(c,u.run,local,0);
          if(expected==='alu')assert.equal(why,'basic');
          else if(expected==='special')assert.equal(why,'special');
          else if(expected==='byp')assert.ok(why in VXM.bypassReasons);
          else if(expected==='pad')assert.equal(why,'padding');
          else assert.ok(VXM.reasons[why]);
          if(usingData && u.run.op!=='BYP')busy++;
          if (u.returned) returned++;
          if (!u.issue) continue;
          const op=u.run.op;
          const type=u.issue.pad?'pad':op==='BYP'?'bypass':
            ['EXP','RCP','RSQRT','LOG'].includes(op)?'special':'basic';
          counts[type]+=c.copies;
          const shared=p.arch==='A' && Number(id.slice(1))%2;
          if(type==='basic') {tickBasic++; if(shared)oddBasic++;}
          if(type==='special') {tickSpecial++; if(shared)oddSpecial++;}
          issued++;
          arrivals[local+u.run.latency-1].push([id,u.issue.tag]);
        }
        assert.equal(s.occupied.alu+s.occupied.special,busy);
        assert.ok(s.occupied.alu<=16 && s.occupied.special<=8);
        basicCycles+=s.occupied.alu*c.copies;
        specialCycles+=s.occupied.special*c.copies;
        const chains=new Set(Object.values(s.units).filter(u=>['alu','special'].includes(u.occupancy)).map(u=>u.run.head));
        assert.equal(s.active,chains.size);
        assert.equal(Object.values(s.occupied).reduce((a,b)=>a+b,0),p.units.length);
        assert.equal(s.counts.basic,tickBasic);
        assert.equal(s.counts.special,tickSpecial);
        assert.equal(s.counts.issue,tickBasic+tickSpecial);
        basic+=tickBasic;
        special+=tickSpecial;
        for(const [id,tag] of arrivals[local])
          assert.equal(s.units[id].returned.tag,tag);
        if(local===1 || local===c.done || local===4+c.input_beats || s.write) {
          const delayed=VXM.snapshot(p,t+lastSL,lastSL);
          for(const u of Object.values(delayed.units)) {
            if(u.pipe.length && u.pipe.every(x=>x.valid===0))assert.equal(u.occupancy,'pad');
          }
          assert.deepEqual(delayed.counts,s.counts);
          assert.equal(delayed.phase,s.phase);
          assert.deepEqual(delayed.write,s.write);
        }
      }
      assert.equal(exec,c.count);
      assert.equal(c.usage.basic,basic*c.copies);
      assert.equal(c.usage.special,special*c.copies);
      assert.equal(c.usage.sharedBasic,oddBasic*c.copies);
      assert.equal(c.usage.sharedSpecial,oddSpecial*c.copies);
      assert.equal(c.usage.basicRate,basic/(16*c.count));
      assert.equal(c.usage.specialRate,special/(8*c.count));
      assert.equal(c.usage.rate,(basic+special)/(c.count*goal.positions));
      sharedBasic+=oddBasic*c.copies;
      sharedSpecial+=oddSpecial*c.copies;
      assert.equal(read,c.input_beats*c.count);
      assert.equal(write,c.output_beats*(c.reduce?1:c.count));
      assert.equal(VXM.snapshot(p,c.end-1,lastSL).t,c.done);
    }
    assert.equal(issued,returned);
    for(const equal of [true,false]){
      const b=VXM.bubbles(p.commands,0,equal);
      assert.equal(b.total,(equal?24:p.units.length)*p.cycles);
      assert.equal(b.busy,basicCycles+specialCycles);
      assert.equal(b.idle,b.total-b.busy);
      if(key.includes('Decode-H3')){
        assert.equal(b.counts.spacing+b.counts.inputGap+b.counts.outputGap,0);
        const passes=Object.keys(VXM.bypassReasons).reduce((n,k)=>n+b.counts[k],0);
        assert.equal(passes,goal.bypass);
      }
      for(const k of VXM.causeKeys)if(b.counts[k]){
        const {c,id,clock}=b.examples[k];
        const s=VXM.snapshot(p,clock,0), r=c.layout[id];
        assert.equal(c,s.c);
        assert.ok(VXM.reason(c,r,s.t,0)===k || (equal && VXM.otherSide(c,r)===k));
      }
    }
    if(exportCounts){
      record(target,key,p.commands,'总计');
      if(key.includes('/Decode')){
        for(const block of new Set(p.commands.map(c=>c.block)))
          record(target,key,p.commands.filter(c=>c.block===block),'算子',block);
        for(const c of p.commands)record(target,key,[c],'配置',c.block,c);
      }
    }
    assert.equal(p.usage.slots,goal.positions*goal.rounds);
    assert.equal(p.usage.basicRate,goal.basic/(16*goal.rounds));
    assert.equal(p.usage.specialRate,goal.special/(8*goal.rounds));
    assert.deepEqual(VXM.occupancy(p,0),{basic:basicCycles,special:specialCycles,
      basicRate:basicCycles/(16*p.cycles),specialRate:specialCycles/(8*p.cycles)});
    assert.equal(p.usage.sharedBasic,sharedBasic);
    assert.equal(p.usage.sharedSpecial,sharedSpecial);
    assert.equal(sharedSpecial,p.arch==='A'?goal.special:0);
    if (key.includes('/Decode')) {
      assert.equal(goal.sl0_basic_cycles,basicCycles);
      assert.equal(goal.sl0_special_cycles,specialCycles);
      // Check the last SL independently, including partially padded tiles.
      let basic=0,special=0;
      for(const c of p.commands)for(let t=c.start;t<c.start+c.duration;t++){
        const {occupied}=VXM.snapshot(p,t,lastSL);
        basic+=occupied.alu*c.copies;
        special+=occupied.special*c.copies;
      }
      const avg=VXM.occupancy(p,lastSL);
      assert.equal(avg.basic,basic);
      assert.equal(avg.special,special);
      assert.equal(VXM.bubbles(p.commands,lastSL).busy,basic+special);
      assert.equal(sharedBasic,goal.shared_basic);
      assert.equal(sharedSpecial,goal.shared_special);
    }
    for(const k of Object.keys(counts)) assert.equal(counts[k],goal[k],key+' '+k);
    assert.equal(VXM.snapshot(p,p.cycles,0).live,false);
    transactions+=issued;
    programs++;
    ticks+=p.commands.reduce((n,c)=>n+c.duration,0);
    modeledTicks+=p.cycles;
  }
}
assert.ok(programs>0);
if(exportCounts) {
  const write=(file,rows)=>fs.writeFileSync(file,
    '\uFEFF'+rows.map(row=>row.join(',')).join('\r\n')+'\r\n','utf8');
  write(report.replace(/\.html$/, '-bubbles.csv'),csv);
  write(report.replace(/\.html$/, '-h3-operators.csv'),operators);
  write(require('node:path').join(require('node:path').dirname(report),'vxm-h3-bypass-breakdown.csv'),byPass);
}
console.log({programs,uniqueTileTicks:ticks,modeledTicks,transactions,videoLayers,residentCommands});
