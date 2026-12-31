// A launch record is verified by the C++ replay on every physical chain.
// Expand it separately for each command wave, superlane and physical unit.
const VXM = (() => {
  const units = {
    A: Array.from({length:16}, (_,i) => 'C'+i),
    B: Array.from({length:8}, (_,g) => ['C'+(2*g),'C'+(2*g+1),'S'+g]).flat()
  };
  const specialOp = op => ['EXP','RCP','RSQRT','LOG'].includes(op);
  const groupOf = id => id[0] === 'S' ? +id.slice(1) : Math.floor(+id.slice(1)/2);
  const pair = s => 'SR'+s+'/'+(s+1);

  // A's 8 special-capable ALUs also belong to its 16 basic-capable ALUs.
  // Only the combined mapping rate uses the number of distinct positions.
  const capacity={basic:16,special:8};
  function rates(basic,special,periods) {
    return {basicRate:basic/(capacity.basic*periods),
            specialRate:special/(capacity.special*periods)};
  }
  function resources(commands,arch) {
    let basic=0, special=0, sharedBasic=0, sharedSpecial=0, passes=0, rounds=0;
    for(const c of commands) {
      rounds+=c.count*c.copies;
      for(const r of Object.values(c.layout)){
        if(r.disabled)continue;
        let live=r.n;
        if(c.reduce) {
          if(vector(c,r,0)>=c.items)live=0;
        } else {
          live=Math.min(r.n,Math.max(0,Math.ceil((c.items-r.chain)/c.heads.length)));
        }
        live*=c.copies;
        if(r.op==='BYP'){passes+=live;continue;}
        const shared=arch==='A' && +r.id.slice(1)%2===1;
        if(r.special){
          special+=live;
          if(shared)sharedSpecial+=live;
        } else {
          basic+=live;
          if(shared)sharedBasic+=live;
        }
      }
    }
    const slots=rounds*units[arch].length;
    return {basic,special,sharedBasic,sharedSpecial,passes,rounds,slots,
      ...rates(basic,special,rounds),rate:(basic+special)/slots};
  }

  function build(frames, arch) {
    let cycles=0, basic=0, special=0, bypass=0, rounds=0;
    const commands=[];
    const chunks={};
    for(const f of frames)
      if(f.block && ['partMax','max8','sum2'].includes(f.path) && f.reduce)
        chunks[f.block]=f.span;
    for (const [i,f] of frames.entries()) {
      const duration=f.cycles/f.waves, copies=f.copies||1;
      const next=frames.slice(i+1).find(x=>x.path!==f.path || x.block!==f.block ||
        x.path_start!==f.path_start);
      const continuation=next?.src==='$' && next.path===f.path && next.block===f.block;
      const name=f.path+(continuation?'·'+(i+1):'');
      const source = f.src==='$' ? commands.at(-1).name : f.src;
      const layout = {}, groups = [], chains = [];
      for (const id of units[arch]) layout[id]={id,disabled:'未启用链'};
      const reduceAt=f.runs.findIndex(s=>s[2]==='@');
      const last=f.runs.at(-1);
      const outputFirst=last[3]+last[6]+(f.reduce?(last[5]-1)*f.ii:0);
      for (const [chain,head] of f.heads.entries()) {
        const ordered=f.runs.map(([unit,op,arg,first,tag,n,latency],order)=>{
          const inserted=unit[0]==='S', special=specialOp(op);
          const id=unit[0]+(+unit.slice(1)+(inserted?Math.floor(head/2):head));
          if(!layout[id]?.disabled || inserted!==(arch==='B' && special) ||
             (special && arch==='A' && +id.slice(1)%2!==1))
            throw Error('Invalid '+arch+' mapping: '+op+' on '+id);
          const run={id,op,arg,first,tag,n,latency,special,inserted,order,head,chain,
                     post:reduceAt>=0 && order>reduceAt,
                     last:first+(n-1)*f.ii+latency-1};
          layout[id]=run;
          return run;
        });
        // Follow the data path, including B's SFU at its configured point.
        // A disabled SFU is outside the active path.
        chains.push({head,ids:ordered.map(r=>r.id)});
        if(f.length===1){
          const g=groupOf('C'+head),s='S'+g;
          const pos=ordered.findIndex(r=>r.inserted);
          if(pos<0 && layout[s].disabled)layout[s]={id:s,head,chain,disabled:'关闭'};
          if(pos>=0 || !groups[g])groups[g]={head,chain,mode:pos<0?'关闭':pos===0?'前置':'后置'};
          continue;
        }
        for(let g=head/2; g<(head+f.length)/2; g++) {
          if(layout['C'+(2*g)].disabled || layout['C'+(2*g+1)].disabled)
            throw Error('Missing ALU in '+arch+' group '+g);
          groups[g]={head,chain};
          if(arch==='B') {
            const pos=ordered.filter(s=>groupOf(s.id)===g).findIndex(s=>s.inserted);
            groups[g].mode=pos<0?'关闭':['组前','组中','组后'][pos];
            if(pos<0)layout['S'+g]={id:'S'+g,head,chain,disabled:'关闭'};
          }
        }
      }
      let reduced=false;
      for (const [unit,op,arg] of f.runs) {
        const actual=(reduced?f.items/f.count:f.items)*copies;
        if(op==='BYP') bypass+=actual;
        else if(specialOp(op)) special+=actual;
        else basic+=actual;
        if(arg==='@') reduced=true;
      }
      rounds+=f.count*f.waves*copies;
      for(let wave=0;wave<f.waves;wave++) {
        commands.push({startup:4,...f, arch, chunk:chunks[f.block], name, continuation, source, wave, index:commands.length, layout, groups, chains,
                       copies,duration,outputFirst,start:cycles,end:cycles+duration*copies,done:duration-f.sl});
        cycles+=duration*copies;
      }
    }
    const usage=resources(commands,arch);
    if(usage.basic!==basic || usage.special!==special || usage.passes!==bypass || usage.rounds!==rounds)
      throw Error('ALU issue counts disagree with mapped operations');
    for(const c of commands)c.usage=resources([c],arch);
    const loads=commands.reduce((n,c)=>n+c.copies,0);
    return {commands,loads,cycles,arch,bypass,basic,special,usage,units:units[arch],fill:usage.rate};
  }

  function vector(c,r,tag) {
    const width=c.heads.length;
    return c.reduce ? (c.wave*width+r.chain)*c.count+tag : tag*width+r.chain;
  }

  function validLanes(c,index,sl) {
    if(index>=c.items)return 0;
    if(!c.logical_rows)return c.lanes;
    const base=Math.floor(index/c.span)*c.sl*c.lanes+sl*c.lanes;
    return Math.max(0,Math.min(c.lanes,c.logical_rows-base));
  }
  // Count the union of valid intervals on each physical ALU, including
  // the return stage. Padded rows can leave gaps on later superlanes.
  function occupancy(program,sl) {
    let basic=0,special=0;
    for(const c of program.commands) for(const r of Object.values(c.layout)) {
      if(r.disabled || r.op==='BYP')continue;
      let lastEnd=-Infinity;
      for(let i=0;i<r.n;i++) {
        if(!validLanes(c,vector(c,r,r.tag+i),sl))continue;
        const start=r.first+i*c.ii, end=start+r.latency;
        const busy=(end-Math.max(start,lastEnd))*c.copies;
        if(r.special)special+=busy;
        else basic+=busy;
        lastEnd=end;
      }
    }
    return {basic,special,...rates(basic,special,program.cycles)};
  }

  // Invert DecodeRun's row packing. Adjacent lanes hold independent rows
  // during a reduction, not adjacent elements in that reduction's K axis.
  function elementIndex(c,tile,index,sl,lane) {
    if(lane<0 || lane>=validLanes(c,index,sl))return null;
    if(!c.block)return index;
    const row=Math.floor(index/c.span)*c.sl*c.lanes+sl*c.lanes+lane;
    return c.element_base+(tile*c.logical_rows+row)*c.span+index%c.span;
  }
  function coordinates(c,r,tile,index,sl,lane) {
    const i=elementIndex(c,tile,index,sl,lane);
    if(i===null)return null;
    const post=c.reduced_input||r.post;
    const result=r.post?Math.floor(i/c.count):i;
    if(!c.block)return {sample:post?result:Math.floor(i/c.k),k:post?null:i%c.k};
    const h3=c.workload.startsWith('Decode-H3'),n=c.k,q=h3?n:1;
    const hidden=h3?5376:3584,ffn=h3?14336:18944;
    const token=x=>h3?x:n-1;
    if(c.path==='scaleQ') {
      const row=Math.floor(i/128);
      return {token:row%n,tensor:'Q',head:Math.floor(row/n),dim:i%128};
    }
    if(c.block==='Softmax') {
      // [head, query token, key token]. During a merge K indexes a
      // partial result. After the merge only [head, query] remains.
      const merging=c.path==='max'||c.path==='inv';
      const parts=Math.ceil(n/c.chunk);
      const partial=c.path.startsWith('part'),tail=c.path.endsWith('Tail');
      const main=Math.floor(n/c.chunk)*c.chunk;
      const width=merging?parts:partial?(tail?n-main:main):n;
      const row=post?result:Math.floor(i/width);
      const begin=post?0:merging?(i%parts)*c.chunk:(tail?main:0)+i%width;
      return {head:Math.floor(row/q),token:token(row%q),key:begin,
              keyEnd:post?n-1:merging?Math.min(n,begin+c.chunk)-1:begin};
    }
    if(c.block==='QK-Norm'||c.block==='RoPE') {
      const qHeads=h3?56:28, heads=h3?112:32;
      const norm=c.path==='inv';
      const product=c.path==='prod';
      const width=h3 && c.block==='RoPE'?96:128;
      const sin=product && i>=q*heads*width;
      const vector=norm?i:Math.floor(i/width)%(q*heads);
      const dim=i%width;
      const paired=(dim+width/2)%width;
      const head=Math.floor(vector/q);
      return {token:token(vector%q),tensor:head<qHeads?'Q':'K',
              head:head<qHeads?head:head-qHeads,dim:norm?null:dim,paired:sin?paired:null,
              trig:product?(sin?'sin':'cos'):null};
    }
    if(c.path==='coeff')return {modality:['视频','音频','文本'][Math.floor(i/hidden)],channel:i%hidden};
    if(c.block.startsWith('SwiGLU'))
      return {token:token(Math.floor(i/ffn)),ffn:i%ffn};
    if(c.path==='inv') {
      const parts=hidden/c.chunk, part=i%parts;
      return {token:token(post?result:Math.floor(i/parts)),channel:post?0:part*c.chunk,
              channelEnd:post?hidden-1:(part+1)*c.chunk-1};
    }
    return {token:token(Math.floor(i/hidden)),channel:i%hidden,channelEnd:i%hidden};
  }

  // Each displayed cell has exactly one primary state. In the equal
  // arithmetic budget view an odd A column has a second, unselected side.
  // Classify the mapped pass-through first by its wiring constraint,
  // then by the dataflow boundary that left the tail unused. One cause
  // per unit-cycle. This describes the chosen plan, not a lower bound.
  const bypassReasons = {
    byAcc:'直通 · 归约限奇数列',
    bySpecial:'直通 · A 特殊函数限奇数列',
    byRow:'直通 · 等整行结果后仅剩乘法',
    byInputs:'直通 · 下一步需要第三路输入',
    byRound:'直通 · BF16 舍入边界',
    byReuse:'直通 · 中间结果需复用',
    byWidth:'直通 · 链长或运算数限制'
  };
  function bypassReason(c,r) {
    const next=c.chains[r.chain].ids.slice(r.order+1)
                .map(id=>c.layout[id]).find(x=>x.op!=='BYP');
    if(next?.arg==='@' && c.variant!=='B+')return 'byAcc';
    if(c.arch==='A' && next?.special)return 'bySpecial';
    if(!next && c.block==='Softmax' && c.path==='prob')return 'byRow';
    if(!next && (c.path==='gated'||c.path==='norm'||c.path==='mod') && c.aux)
      return 'byInputs';
    if(!next && !c.continuation && c.block==='SwiGLU-H3' && c.path==='s')return 'byRound';
    if(!next && c.workload==='Decode-H3-NR' && c.block==='SwiGLU-H3' &&
       ['t','d','r'].includes(c.path))return 'byReuse';
    return 'byWidth';
  }
  const reasons = {
    unselectedBasic:'A 多功能列未选基本侧',unselectedSpecial:'A 多功能列未选特殊侧',
    singleSfu:'每组仅有一个 SFU',directSfu:'特殊函数直接输出',sfuOff:'独立 SFU 未接入',lut:'共享 LUT 限制开链',masked:'并行任务不足',
    ...bypassReasons,padding:'仅有补齐数据',
    reduction:'等待归约结果',spacing:'SR 双拍读写间隔',inputGap:'SR 双拍读入间隔',
    outputGap:'SR 双拍写出间隔',fill:'等待前级首个结果',
    startup:'命令与配置准备',read:'首轮 SR 读入',store:'最后一轮写回',
    drain:'流水排空',propagation:'SL 间传播与收尾'
  };
  const causeKeys=Object.keys(reasons);
  const emptyCounts=()=>Object.fromEntries(['basic','special',...causeKeys].map(k=>[k,0]));
  function maskedReason(c,r) {
    if(r.disabled==='关闭')return 'sfuOff';
    if(c.length===1 && r.id.startsWith('C')){
      const i=+r.id.slice(1);
      if(c.heads.includes(i))return 'directSfu';
      if(c.heads.includes(i^1) && !c.layout['S'+groupOf(r.id)].disabled)
        return 'singleSfu';
    }
    if(c.lut===4 && c.length===2 && c.runs.some(x=>specialOp(x[1]))) {
      // With one read port per four columns, the second head in a pair
      // of L2 chains cannot read the same function bank on the same clock.
      const jobs=c.reduce?c.items/c.count:c.items;
      const lost=Math.min(8,2*Math.ceil(jobs/2))-c.heads.length;
      const g=groupOf(r.id);
      if(g%2 && g%4<lost)return 'lut';
    }
    return 'masked';
  }
  function reason(c,r,t,sl) {
    if(r.disabled)return maskedReason(c,r);
    if(t<0||t>c.done)return 'propagation';
    if(t<c.startup)return 'startup';
    if(t<c.startup+c.input_beats)return 'read';
    if(t<r.first) {
      if(r.tag>0 && t>=r.first-r.tag*c.ii)return 'reduction';
      return 'fill';
    }
    if(t>r.last) {
      const last=c.outputFirst+(c.reduce?0:(c.count-1)*c.ii);
      return t>=last && t<last+c.output_beats?'store':'drain';
    }
    const lo=Math.max(0,Math.ceil((t-r.first-r.latency+1)/c.ii));
    const hi=Math.min(r.n-1,Math.floor((t-r.first)/c.ii));
    if(hi<lo) {
      if(c.reduce||c.output_beats===1)return 'inputGap';
      return c.input_beats===1?'outputGap':'spacing';
    }
    for(let i=hi;i>=lo;i--) {
      if(validLanes(c,vector(c,r,r.tag+i),sl))
        return r.op==='BYP'?bypassReason(c,r):r.special?'special':'basic';
    }
    return 'padding';
  }
  function otherSide(c,r) {
    if(c.arch!=='A'||+r.id.slice(1)%2!==1)return null;
    if(r.disabled)return maskedReason(c,r);
    return r.special?'unselectedBasic':'unselectedSpecial';
  }
  const cachedCounts=new WeakMap();
  function tally(c,sl) {
    let cache=cachedCounts.get(c);
    if(!cache)cachedCounts.set(c,cache=new Map());
    if(cache.has(sl))return cache.get(sl);
    const visible=emptyCounts(),extra=emptyCounts(),examples={},extraExamples={};
    for(const r of Object.values(c.layout)) {
      const secondary=otherSide(c,r);
      if(secondary) {
        extra[secondary]+=c.duration*c.copies;
        extraExamples[secondary]??={c,id:r.id,clock:c.start+sl+(r.first||0)};
      }
      if(r.disabled) {
        const why=maskedReason(c,r);
        visible[why]+=c.duration*c.copies;
        examples[why]??={c,id:r.id,clock:c.start+sl+c.startup+c.input_beats};
        continue;
      }
      // Only count one representative tile. Its complete receive, compute,
      // output and drain sequence repeats on every identical resident load.
      for(let i=0;i<c.duration;i++) {
        const why=reason(c,r,i-sl,sl);
        visible[why]+=c.copies;
        examples[why]??={c,id:r.id,clock:c.start+i};
      }
    }
    const out={visible,extra,examples,extraExamples};
    cache.set(sl,out);
    return out;
  }
  function bubbles(commands,sl,equal=true) {
    const counts=emptyCounts(),examples={};
    let total=0;
    for(const c of commands) {
      const {visible,extra,examples:sample,extraExamples}=tally(c,sl);
      total+=(c.end-c.start)*(equal||c.arch==='B'?24:16);
      for(const k of Object.keys(counts)) {
        counts[k]+=visible[k]+(equal?extra[k]:0);
        if(sample[k])examples[k]??=sample[k];
        else if(equal && extraExamples[k])examples[k]??=extraExamples[k];
      }
    }
    const busy=counts.basic+counts.special;
    const idle=causeKeys.reduce((n,k)=>n+counts[k],0);
    if(total!==busy+idle)throw Error('Unclassified VXM unit cycles');
    return {counts,examples,total,busy,idle};
  }

  function lane(c,r,t,sl) {
    if(r.disabled) return {run:r,kind:'off',occupancy:'off',pipe:[]};
    const pipe=[];
    const hi=Math.min(r.n-1,Math.floor((t-r.first)/c.ii));
    const lo=Math.max(0,Math.ceil((t-r.first-r.latency+1)/c.ii));
    for(let i=hi;i>=lo;i--) {
      const tag=r.tag+i, index=vector(c,r,tag), age=t-r.first-i*c.ii;
      pipe.push({age,tag,index,pad:index>=c.items,valid:validLanes(c,index,sl),
                 output:age===r.latency-1});
    }
    const issue=pipe[0]?.age===0 ? pipe[0] : null;
    const returned=pipe.at(-1)?.output ? pipe.at(-1) : null;
    const mode=r.op==='BYP'?'byp':r.special?'special':'alu';
    // Issue counts are vector-wide. Occupancy is local to the selected SL,
    // from entry through the last pipeline stage, once per physical unit.
    const kind=issue?(issue.pad?'pad':mode):'wait';
    const occupancy=!pipe.length?'idle':pipe.some(p=>p.valid)?mode:'pad';
    return {run:r,kind,occupancy,issue,returned,pipe};
  }

  function beat(t,first,n,ii,width) {
    const d=t-first, i=Math.floor(d/ii);
    if(d<0 || i>=n || d%ii>=width) return null;
    return {i,part:d%ii,suffix:width===1?'':d%ii?'H':'L'};
  }

  function snapshot(program,clock,sl) {
    const c=program.commands.find(x=>clock>=x.start && clock<x.end);
    const occupied={alu:0,special:0,byp:0,pad:0,off:0,idle:0};
    if(!c) return {phase:'执行完成',clock,units:{},live:false,occupied};
    const tile=Math.floor((clock-c.start)/c.duration);
    const t=clock-c.start-tile*c.duration-sl, live=t>=(c.startup===1?0:1) && t<=c.done;
    const unitsNow={};
    const counts={issue:0,basic:0,special:0,pass:0,flight:0,pad:0};
    if(live) for(const id of program.units) {
      const u=lane(c,c.layout[id],t,sl);
      unitsNow[id]=u;
      occupied[u.occupancy]++;
      if(u.kind==='byp') counts.pass++;
      if(u.kind==='alu') counts.basic++;
      if(u.kind==='special') counts.special++;
      if(u.issue?.pad) counts.pad++;
      counts.flight+=u.pipe.filter(p=>!p.output).length;
    }
    if(!live)for(const r of Object.values(c.layout))occupied[r.disabled?'off':'idle']++;
    counts.issue=counts.basic+counts.special;
    const exec=beat(t,c.startup-1,c.count,c.ii,1);
    const read=beat(t,c.startup,c.count,c.ii,c.input_beats);
    // A BF16 reduction can accept a new input every cycle, yet its sole
    // FP32 output still occupies the stream pair for two consecutive beats.
    const write=beat(t,c.outputFirst,c.reduce?1:c.count,
                     c.reduce?c.output_beats:c.ii,c.output_beats);
    if(write && c.reduce) write.i=c.count-1;
    let phase=t<0?'配置传播中':t===0?(c.startup===1?'切换并执行':'接收命令'):c.startup===4 && t===1?'载入配置':c.startup===4 && t===2?'执行准备':
      t===c.done?'本 SL 排空':t>c.done?'等待其他 SL':exec?'发出 EXEC':
      t>c.startup-1+(c.count-1)*c.ii?'流水排空中':'执行中';
    const active=new Set();
    for(const u of Object.values(unitsNow))
      if(u.occupancy==='alu'||u.occupancy==='special')active.add(u.run.chain);
    return {c,t,tile,clock,live,phase,counts,occupied,exec,read,write,units:unitsNow,active:active.size};
  }
  return {units,capacity,rates,resources,groupOf,pair,specialOp,build,snapshot,validLanes,occupancy,
          reasons,bypassReasons,causeKeys,reason,otherSide,bubbles,elementIndex,coordinates};
})();

if(typeof module!=='undefined' && module.exports) module.exports=VXM;
