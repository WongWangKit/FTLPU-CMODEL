// The browser and offline CSVs share one per-cycle classification model.
const fs = require('node:fs');
const path = require('node:path');
const assert = require('node:assert/strict');
const V = require('./timeline.js');
const file = process.argv[2], dir = path.dirname(file);
const page = fs.readFileSync(file,'utf8');
const data = Object.values(JSON.parse(page.match(/id="traces">([^<]+)<\/script>/)[1]))[0];
const prefix = ['序列长度','算子版本','方案','Superlane','层次','算子','步骤','配置编号'];
const causes = V.causeKeys.filter(k=>!k.startsWith('unselected') && k!=='bySpecial');
const byKeys = Object.keys(V.bypassReasons).filter(k=>causes.includes(k));
const reasons = [[...prefix,'总周期','总单元拍','有效单元拍','空泡单元拍','空泡率',...causes.map(k=>V.reasons[k])]];
const operators = [[...prefix,'周期','统一启动周期','命令数','轮数','有效基本运算','有效特殊运算','直通','基本映射率','特殊映射率','总体映射率','基本逐拍占用率','特殊逐拍占用率','空泡率']];
const bypass = [[...prefix,'链长','链数','链内运算','直通单元拍',...byKeys.map(k=>V.bypassReasons[k])]];
const comparison=[['序列长度','算子版本','算子','B 拍数','B+ 同启动拍数','B+ 提前译码拍数','数据路径节省拍数','预译码节省拍数','总节省比例','B 直通数','B+ 直通数','B 基本映射率','B+ 基本映射率','B 特殊映射率','B+ 特殊映射率']];
const seen=new Map();
for(const [key,frames] of Object.entries(data)){
  const [n,,,op,variant]=key.split('/');
  const prog=V.build(frames,'B'),stats=frames[0].checks;
  const variantName=op.endsWith('-NR')?'Newton':'SiLU';
  for(const k of ['cycles','rounds','bypass','basic','special'])assert.equal(k==='rounds'?prog.usage.rounds:prog[k],stats[k],key+' '+k);
  assert.equal(prog.loads,stats.commands);
  const groups=[['整层',prog.commands],...Array.from(new Set(frames.map(f=>f.block)),g=>[g,prog.commands.filter(c=>c.block===g)])];
  for(const [block,list] of groups) {
    const row=[n,variantName,block],id=row.join('/');
    const u=V.resources(list,'B');
    const t=list.reduce((s,c)=>s+c.duration*c.copies,0);
    const warm=list.reduce((s,c)=>s+(4-c.startup)*c.copies,0);
    if(variant==='B')seen.set(id,{t,u});
    else {
      const ref=seen.get(id);
      assert.equal(ref.u.basic,u.basic);
      assert.equal(ref.u.special,u.special);
      comparison.push([...row,ref.t,t+warm,t,ref.t-t-warm,warm,1-t/ref.t,ref.u.passes,u.passes,
        ref.u.basicRate,u.basicRate,ref.u.specialRate,u.specialRate]);
    }
  }
  for(let sl=0;sl<frames[0].sl;sl++){
    function record(block,list,stage){
      const id=[n,variantName,variant,sl,stage?'配置':block==='整层'?'整层':'算子',block,stage?.path??'',stage?.index+1||''];
      const b=V.bubbles(list,sl),u=V.resources(list,'B');
      const t=b.total/24,cold=t+list.reduce((s,c)=>s+(4-c.startup)*c.copies,0);
      assert.equal(b.idle+b.busy,t*24);
      assert.equal(b.idle,causes.reduce((s,k)=>s+b.counts[k],0));
      const pass=byKeys.reduce((s,k)=>s+b.counts[k],0);
      if(!sl)assert.equal(u.passes,pass);
      reasons.push([...id,t,b.total,b.busy,b.idle,b.idle/b.total,...causes.map(k=>b.counts[k])]);
      if(stage){
        bypass.push([...id,stage.length,stage.heads.length,stage.runs.map(r=>r[1]).join(' → '),pass,...byKeys.map(k=>b.counts[k])]);
      }else{
        operators.push([...id,t,cold,list.reduce((s,c)=>s+c.copies,0),u.rounds,u.basic,u.special,u.passes,
          u.basicRate,u.specialRate,u.rate,b.counts.basic/(16*t),b.counts.special/(8*t),b.idle/b.total]);
      }
      if(block==='整层' && !sl) {
        assert.equal(stats.sl0_basic_cycles,b.counts.basic);
        assert.equal(stats.sl0_special_cycles,b.counts.special);
      }
    }
    for(const [g,cs] of groups)record(g,cs);
    for(const c of prog.commands){
      if (variant==='B+' && c.block==='Softmax' && ['partSum','max','inv'].includes(c.path)) {
        assert.equal(c.length,1);
        assert.equal(c.ii,1);
        const width=c.path==='inv'?8:16;
        assert.equal(c.heads.length,width);
        const first=c.start+c.runs[0][3]+sl;
        const last=first+c.count-1;
        for(const t of [first,last]){
          const sn=V.snapshot(prog,t,sl);
          assert.equal(sn.occupied.alu,width);
          assert.equal(sn.write,null);
          for(const h of c.heads)assert.equal(sn.units['C'+h].run.arg,'@');
        }
        if(width===16) {
          assert.equal(V.snapshot(prog,last+1,sl).write.i,c.count-1);
          assert.equal(new Set(Object.values(c.ports).map(p=>p[3])).size,16);
        } else {
          assert.equal(V.reason(c,c.layout.C0,first-c.start-sl,sl),'singleSfu');
        }
      }
      for(const chain of c.chains)for(const id of chain.ids){
        const r=c.layout[id];
        for(const j of [0,r.n-1]){
          const index=c.reduce?r.chain*c.count+r.tag+j:(r.tag+j)*c.heads.length+r.chain;
          for(const tile of [0,c.copies-1]){
            const loc=V.coordinates(c,r,tile,index,sl,0);
            if(!loc){ assert(!V.validLanes(c,index,sl));continue; }
            assert(loc.token>=0 && loc.token<+n);
            if(c.block==='Softmax')assert(loc.head>=0 && loc.head<56 && loc.key>=0 && loc.keyEnd<+n);
            if(c.block==='SwiGLU-H3')assert(loc.ffn>=0 && loc.ffn<14336);
          }
        }
      }
      record(c.block,[c],c);
      const {examples}=V.bubbles([c],sl);
      for(const [reason,ex] of Object.entries(examples)){
        const sn=V.snapshot(prog,ex.clock,sl),r=c.layout[ex.id];
        assert.equal(V.reason(c,r,sn.t,sl),reason);
        if(reason==='basic'||reason==='special'){
          const token=sn.units[ex.id].pipe.find(p=>p.valid);
          assert(V.coordinates(c,r,sn.tile,token.index,sl,0));
        }
      }
      assert.equal(V.snapshot(prog,c.end-1,sl).c,c);
    }
  }
}
for(const [name,table] of Object.entries({operators,comparison,bubbles:reasons,bypass})){
  const csv=table.map(row=>row.map(s=>'"'+String(s).replaceAll('"','""')+'"').join(',')).join('\r\n');
  fs.writeFileSync(path.join(dir,name+'.csv'),'\uFEFF'+csv+'\r\n');
}
console.log('Trace, occupancy, bubble and per-SL checks PASS:',Object.keys(data).length,'schedules');
