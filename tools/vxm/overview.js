
// The long view uses command boundaries, not arbitrary time bins.
// A/B always use the same absolute time scale, including the shorter tail.
const num=n=>n.toLocaleString('en-US');
const precise=n=>(n*100).toFixed(2)+'%';
const video=()=>value('op').startsWith('Decode');
const dit=()=>value('op').startsWith('Decode-H3');
const ioKey=()=>dit()?'bf16':video()?'mixed':value('io');
let view='overview', driver='A';
const pathLabel={
  scaleQ:'MXM 前缩放 Q',coeff:'合并模态增益',partMaxTail:'尾段最大值',partSumTail:'尾段求和',
  partMax:'分块最大值',partSum:'分块求和',mod:'调制乘法',shifted:'调制加法',gated:'门控乘法',
  sum2:'平方和分块',norm:'归一化',out:'仿射缩放',prod:'旋转乘积',rot:'旋转合并',
  max8:'分块最大值',max:'全行最大值',exp:'指数',sum8:'分块求和',prob:'归一化',
  add:'残差相加',y:'输出',h:'指数',d:'分母',r:'倒数',v:'倒数修正',n:'分子',s:'BF16 舍入'
};
const blockOf=c=>c.block||value('op');
const blockLabel=b=>({
  'QK-Norm':'QK 归一化','RMS-Attn':dit()?'注意力前归一化与调制':'RMSNorm · 注意力','RMS-FFN':dit()?'FFN 前归一化与调制':'RMSNorm · FFN','Residual-Attn':'注意力残差',
  'Residual-FFN':'FFN 残差','RoPE':'RoPE','Softmax':'Softmax'
})[b]||b;
function stageName(c){
  if(!c.block)return c.name;
  if(c.continuation && c.path==='inv')return c.block==='Softmax'?'先求全行和':'先合并平方和';
  if(c.src==='$' && c.path==='inv' && c.block==='Softmax')return '全行和的倒数';
  if(c.continuation && c.path==='exp')return '指数前的缩放';
  if(c.workload==='Decode-H3-NR' && c.path==='s')
    return c.src==='n'?'分子乘修正倒数':c.continuation?'计算分子':'加零与修正值相乘';
  if(c.workload==='Decode-H3' && c.block==='SwiGLU-H3')
    return c.path==='y'?'乘 Up':c.src==='$'?'SiLU · 接续计算':c.continuation?'SiLU · 前半段':'SiLU 门控';
  const label=c.path==='inv'?(c.block==='Softmax'?'求和与倒数':'均方根倒数'):
    c.path==='t'?'平方':pathLabel[c.path]||c.name;
  return c.src==='$'?'接续计算 · '+label:label;
}
const titleOf=c=>blockLabel(blockOf(c))+(c.block?' / '+stageName(c):' / '+nameOf(c));
function chainText(c){
  const inserted=c.runs.length-c.length;
  return `${c.heads.length} 条链 · 每条 L${c.length}`+(inserted?' + '+inserted+' 个 SFU':'');
}
const ordinal=c=>String(c.index+1).padStart(2,'0');
const rhythm=c=>c.count===1?'1 轮':`${num(c.count)} 轮 · ${c.ii===1?'每拍':'每 '+c.ii+' 拍'}一轮`;
const shortOp=(op,arg)=>op==='BYP'?'直通':arg==='@' && op==='ADD'?'SUM':op;
function routeText(c){
  return c.runs.map(([,op,arg])=>shortOp(op,arg)).join(' → ');
}
function formula(c) {
  const name=s=>s==='$'?'上段结果':s==='#'?'':s.startsWith('#')?
    (c.block==='Softmax' && s.startsWith('#0.088388')?'1/√128':Number((+s.slice(1)).toPrecision(5)).toString()):
    c.block==='SwiGLU-H3' && s==='x'?'Gate':c.block==='SwiGLU-H3' && s==='z'?'Up':s;
  let expr=name(c.src);
  for(const [,op,arg] of c.runs){
    if(op==='BYP')continue;
    if(arg==='@')expr=shortOp(op,arg)+'('+expr+')';
    else if(op==='NEG')expr='−'+expr;
    else if(op==='MAX')expr='max('+expr+', '+name(arg)+')';
    else if(!arg)expr=op+'('+expr+')';
    else expr='('+expr+({ADD:' + ',MUL:' × ',SUB:' − '}[op]||op)+name(arg)+')';
  }
  return (c.continuation?'中间值':c.path)+' = '+expr;
}
function spanText(c) {
  if(!c.logical_rows)return num(c.items)+' 向量';
  return (c.span===1?num(c.logical_rows*c.copies):num(c.logical_rows*c.copies)+' × '+c.span)+' 元素';
}
function hoverText(c){
  return `配置 ${ordinal(c)}　${titleOf(c)}\nT${c.start} – T${c.end-1}　${num(c.end-c.start)} 拍　${chainText(c)}\n${spanText(c)}　${num(c.copies)} 块 × ${rhythm(c)}\n${routeText(c)}\n${formula(c)}　·　${format(c.lhs_bf16)} → FP32 → ${format(c.out_bf16)}\n按轮占用　基本 ALU ${precise(c.usage.basicRate)} · 特殊 ALU ${precise(c.usage.specialRate)}`;
}
function score(p){
  const a=p.side,n=p.commands.length,ops=uniq(p.commands.map(blockOf)).length;
  const avg=VXM.occupancy(p,sl);
  return `<section class="score ${a.toLowerCase()}">
    <div class="row"><b class="badge">${labelOf(a)}</b><h3>${paired?(a==='A'?'原方案 · 8 个累加器':'双向 SR + L1 · 16 个累加器') : a==='A'?'16 个 ALU，奇数列可算特殊函数':'16 个基本 ALU + 8 个独立 SFU'}</h3></div>
    <div class="numbers"><strong>${num(p.cycles)}</strong> 拍
    <span>· ${ops} 个算子</span><span>· ${n} 段配置</span><span>· ${num(p.loads)} 条命令</span>
    <span class="spacer">算术映射率 <b>${precise((p.basic+p.special)/(24*p.usage.rounds))}</b></span></div>
    <div class="rateGrid">
      <span>占用率</span><b>基本 ALU · 16</b><b>${!paired && a==='A'?'特殊运算 · 8 个多功能 ALU':'特殊运算 · 8 个独立 SFU'}</b>
      <span>按轮统计</span><strong>${precise(p.usage.basicRate)}</strong><strong>${precise(p.usage.specialRate)}</strong>
      <span>SL${sl} 逐拍平均</span><strong>${precise(avg.basicRate)}</strong><strong>${precise(avg.specialRate)}</strong>
    </div>
    </section>`;
}
function breakdown(p){
  const a=p.side,u=p.usage;
  const meter=(label,kind,count,capacity,share)=>`<div class="mstat"><span>${label}</span>
    <div><i class="${kind}" style="width:${100*share}%"></i></div>
    <span class="fraction">${num(count)} / ${num(u.rounds*capacity)}</span><b>${precise(share)}</b></div>`;
  return `<div class="breakdown ${a.toLowerCase()}"><strong>方案 ${labelOf(a)} · ${num(u.rounds)} 轮</strong>
    ${meter('基本运算','alu',u.basic,VXM.capacity.basic,u.basicRate)}
    ${meter('特殊函数','special',u.special,VXM.capacity.special,u.specialRate)}
    <div class="mcaption">${!paired && a==='A'?
      '其中，多功能列执行基本运算 '+num(u.sharedBasic)+' 次、特殊函数 '+num(u.sharedSpecial)+' 次。':
      '基本 ALU 和独立 SFU 分开计数。未接入链的 SFU 仍计入总容量。'}</div>
    <div class="mcaption">执行位置映射率 ${precise(p.fill)}　按轮位置空泡率 ${precise(1-p.fill)}　有效运算 ${num(p.basic+p.special)} 次　Bypass ${num(p.bypass)} 次　每拍 ${((p.basic+p.special)/p.cycles).toFixed(2)} 次有效运算</div>
  </div>`;
}
function broadcastComparison(){
  const {A,B}=programs;
  const cold=p=>p.commands.reduce((s,c)=>s+(4-c.startup)*c.copies,0);
  const saved=cold(B), delta=A.cycles-B.cycles;
  $('optSummary').textContent='周期节省拆分　数据路径 '+num(delta-saved)+' 拍　·　提前译码 '+num(saved)+' 拍';
  const groups=uniq(A.commands.map(blockOf));
  const part=(p,g)=>p.commands.filter(c=>blockOf(c)===g);
  const count=(cs,fn)=>cs.reduce((s,c)=>s+fn(c),0);
  const content=groups.map(g=>{
    const left=part(A,g),right=part(B,g);
    const x=count(left,c=>c.end-c.start),y=count(right,c=>c.end-c.start);
    const s=count(right,c=>(4-c.startup)*c.copies);
    const p=c=>c.usage.passes;
    const work=count(right,c=>c.length===1?c.end-c.start:0);
    return '<tr><th><button data-block="'+g+'">'+esc(blockLabel(g))+' ↗</button></th>'+
      [num(x),num(y+s),num(y),precise((x-y)/x),precise(work/y),num(count(left,p)),num(count(right,p))].map(x=>'<td>'+x+'</td>').join('')+'</tr>';
  }).join('');
  $('optResult').innerHTML='<table><thead><tr><th>算子</th><th>B 周期</th><th>B+ 同启动</th><th>B+ 当前周期</th><th>节省</th><th>L1 耗时占比</th><th>B 直通</th><th>B+ 直通</th></tr></thead><tbody>'+content+'</tbody></table>'+
    '<p class="mcaption">B 与 B+ 均为 16 个基本 ALU、8 个独立 SFU、8 份 LUT。B 只在奇数列支持归约。B+ 每列都有独立 FP32 累加器，单独的 SUM 或 MAX 可开 16 条 L1 链。SUM 接倒数时，每组共用一个 SFU，最多开 8 条链。B+ 同启动保留每条命令的 4 拍准备时间。提前译码假设下一条已就绪，整层首条仍需 4 拍，其余命令在排空后直接执行，首轮读入提前 3 拍。直通按有效向量次数计算。</p>';
}
function renderSearch(){
  const box=$('optReport');
  box.hidden=!dit();
  if(paired)return broadcastComparison();
  if(!dit())return;
  const rows=p=>p.commands.filter(c=>c.search);
  const method=c=>{
    const s=c.search.chosen;
    if(s.startsWith('prescale'))return '先缩放 Q · 尾段归约';
    if(s.startsWith('chunk-'))return '分数缩放 · 尾段归约';
    if(s==='fold-gamma-gain')return '按模态合并增益';
    if(s==='dag')return '重排分子与乘法';
    return '保留原排布';
  };
  const cost=s=>num(s.before)+' → <b>'+num(s.cycles)+'</b>';
  const diff=s=>s.before===s.cycles?'持平':precise(1-s.cycles/s.before);
  const table=rows(programs.A).map(c=>{
    const d=rows(programs.B).find(x=>x.block===c.block);
    const cells=x=>'<td>'+cost(x.search)+'</td><td>'+diff(x.search)+'</td><td>'+method(x)+'</td>';
    return '<tr><th>'+esc(blockLabel(c.block))+'</th>'+cells(c)+cells(d)+'</tr>';
  });
  const detail=programNames.map(a=>{
    const p=programs[a], list=rows(p);
    const before=list.reduce((n,c)=>n+c.search.before,0);
    const oldPass=list.reduce((n,c)=>n+c.search.old_pass,0);
    const soft=list.find(c=>c.block==='Softmax')?.search;
    const fixed=soft?p.cycles-soft.cycles+soft.candidates['chunk-1023'].cycles:p.cycles;
    return '<section class="'+a.toLowerCase()+'"><b class="badge">'+labelOf(a)+'</b> 原方案 '+num(before)+' 拍　节省 '+precise(1-p.cycles/before)+
      '　直通 '+num(oldPass)+' → '+num(p.bypass)+(soft?'<br>固定原 Q 输入，归约分块优化后合计 <b>'+num(fixed)+' 拍</b>':'')+'</section>';
  });
  const scaled=programNames.filter(a=>programs[a].commands.some(c=>c.path==='scaleQ'));
  const note=scaled.length?'方案 '+scaled.join('、')+' 在 MXM 之前缩放 Q，计入全部 Q 读写与乘法。该方案改变 BF16 舍入位置。':'保持原有 Q 输入。';
  const tip=rows(programs.A).some(c=>c.block==='Softmax')?note:'';
  $('optSummary').textContent='映射优化前后 · '+(tip||'按相同张量规模比较');
  $('optResult').innerHTML='<div class="mstats">'+detail.join('')+'</div><table><thead><tr><th>算子</th>'+
    programNames.map(a=>'<th>'+a+' 原周期 → 优化后</th><th>节省</th><th>映射</th>').join('')+'</tr></thead><tbody>'+
    table.join('')+'</tbody></table><div class="mcaption">保留原排布表示本次搜索没有找到代价更低的候选。两种架构独立搜索，数值抽样见下方。比较时计入尾块、重算及调制表的准备周期。</div>';
}
function renderOverview(){
  const {A,B}=programs;
  $('macroTitle').textContent=dit()?'MiniMax-H3 · 视频生成 / 1 层 DiT 的 VXM 运算':video()?'视频理解 · 单 token Decode / 1 层 VXM':value('op')+' · 算子配置';
  if(video() && value('scope')!=='all')
    $('macroTitle').textContent=(dit()?'MiniMax-H3':'Qwen2.5-VL')+' · '+blockLabel(value('scope'))+' / 算子内周期';
  const c=A.commands[0];
  $('shape').textContent=dit()?
    `768 × 1,280 · ${value('context')==='16640'?56:39} 帧　共 ${num(+value('context'))} token　56 头 × 128　RoPE 96　隐藏维 5,376　FFN 14,336　SR 单拍 BF16 · 链内 FP32`:video()?
    `Qwen2.5-VL-7B 规模　Batch 1　上下文 ${num(+value('context'))}　Q / KV 头 28 / 4　隐藏维 3,584　FFN 18,944　SwiGLU`:
    `${value('size')==='8'?1:8} 组 × ${value('size')} 向量　${c.sl} SL × ${c.lanes} lanes`;
  $('gain').textContent=A.cycles===B.cycles?'两种方案周期相同':
    `${labelOf(B.cycles<A.cycles?'B':'A')} 少用 ${num(Math.abs(A.cycles-B.cycles))} 拍 · 节省 ${precise(Math.abs(A.cycles-B.cycles)/total)}`;
  $('mstats').innerHTML=score(A)+score(B);
  $('counts').innerHTML=breakdown(A)+breakdown(B);
  $('measure').textContent='按轮统计时，每个有效运算计一次。逐拍平均包含启动和排空，同一单元每拍最多记一次。A 的多功能列按当拍运算归类。基本和特殊占用率不能相加。算术映射率统一按每轮 24 套电路计算。执行位置映射率按每轮 A 16 个、B 24 个位置计算。逐拍原因见“空泡分析”。';
  $('sumLink').hidden=!paired || !programs.B.commands.some(c=>c.block==='Softmax'&&c.path==='partSum');
  if(paired)$('measure').textContent='基本和特殊映射率分别按每轮 16 个 ALU 和 8 个 SFU 计算。逐拍平均计入启动与排空，流水线上同时有多笔数据也只计一次。直通和关闭的 SFU 均列为空泡。';
  renderSearch();
  const samples=A.commands.filter(c=>c.sample);
  $('statsTitle').textContent='查看按轮占用与执行位置映射率'+(samples.length?'、BF16 数值抽样':'');
  $('accuracy').innerHTML=!paired && samples.length?'<div class="mcaption">优化前 → 优化后，使用相同 BF16 合成输入与双精度公式比较相对 L2 误差。Softmax 从相同的 Q、K 计算分数。含查表和配置切分产生的舍入，未测模型生成质量。</div>'+
    samples.map(c=>{
      const other=B.commands.find(x=>x.block===c.block&&x.sample);
      const a=c.sample,b=other.sample;
      const err=x=>(x*100).toFixed(3)+'%';
      const extra=a.max_mass_error==null?'':'　最大行和偏差　A '+err(a.max_mass_error)+'　B '+err(b.max_mass_error);
      const label=blockLabel(c.block);
      return '<div class="mcaption"><b>'+esc(label)+'</b>　'+a.sample_rows+' × '+num(a.width)+'　A '+err(c.prior_sample.relative_l2)+' → '+err(a.relative_l2)+'　B '+err(other.prior_sample.relative_l2)+' → '+err(b.relative_l2)+extra+'</div>';
    }).join(''):'';
  if(paired) $('accuracy').innerHTML='<div class="mcaption">各阶段使用相同运算顺序和 BF16 舍入位置。两种映射逐阶段抽样逐位一致。以下为合成输入相对双精度公式的 L2 误差。</div>'+
    samples.map(c=>'<div class="mcaption">'+esc(blockLabel(c.block))+'　'+c.sample.sample_rows+' × '+num(c.sample.width)+'　'+(c.sample.relative_l2*100).toFixed(4)+'%</div>').join('');
  const lengths=uniq([...A.commands,...B.commands].map(c=>c.length)).sort((a,b)=>a-b);
  $('chainKey').innerHTML='链长 '+lengths.map(l=>`<span class="len len${l}">L${l}</span>`).join('')+'　斜纹表示已完成';
  const tickCount=window.innerWidth<620?4:8;
  const axis=Array.from({length:tickCount+1},(_,i)=>'<span>'+num(Math.round((total-1)*i/tickCount))+'</span>').join('');
  $('macRail').innerHTML='<div class="macTime">'+axis+'</div>'+programNames.map(a=>{
    const spans=programs[a].commands.map(c=>{
      const fraction=(c.end-c.start)/total;
      const desc=fraction>.132?blockLabel(blockOf(c))+' · '+stageName(c)+' · L'+c.length:
                 fraction>.064?stageName(c)+' L'+c.length:fraction>.025?'L'+c.length:'';
      return `<button data-arch="${a}" data-cmd="${c.index}" class="len${c.length}" style="width:${100*fraction}%"
        data-tip="${esc(hoverText(c))}" aria-label="${esc(labelOf(a)+' '+ordinal(c)+' '+titleOf(c))}">${esc(desc)}</button>`;
    }).join('');
    return `<div class="macLane ${a.toLowerCase()}"><b class="badge">${labelOf(a)}</b>${spans}</div>`;
  }).join('');
  const blocks=uniq(A.commands.map(blockOf));
  $('ops').hidden=blocks.length<2;
  $('ops').innerHTML=blocks.map((b,i)=>{
    const cost=a=>programs[a].commands.filter(c=>blockOf(c)===b).reduce((n,c)=>n+c.end-c.start,0);
    return `<button data-block="${esc(b)}"><small>${i+1}</small> ${esc(blockLabel(b))}
      <span><b>${labelOf('A')}</b> ${num(cost('A'))} 拍<br><b>${labelOf('B')}</b> ${num(cost('B'))} 拍</span>
      ${paired?'<small class="diff '+(cost('A')===cost('B')?'same':'')+'">节省 '+precise(1-cost('B')/cost('A'))+'</small>':''}</button>`;
  }).join('');
  const previous=value('bubbleScope');
  $('bubbleScope').innerHTML=opt('all','全部配置')+opt('current','逐拍页当前配置')+
    (video()?blocks.map(n=>opt(n,blockLabel(n))).join(''):'');
  $('bubbleScope').value=video()&&blocks.includes(previous)?previous:'all';
  const filter=value('section');
  $('section').innerHTML=opt('all','全部配置')+blocks.map(n=>opt(n,blockLabel(n))).join('');
  $('section').value=blocks.includes(filter)?filter:'all';
  $('sourceNote').innerHTML=dit()?
    '尺寸取自 <a href="https://github.com/MiniMax-AI/MiniMax-H3/blob/main/transformer/config.json" target="_blank" rel="noopener">MiniMax-H3 配置 ↗</a>。设 batch 1，'+(value('context')==='16640'?'16,320 视频 + 186 音频 + 134 文本':'11,520 视频 + 130 音频 + 190 文本')+' token。注意力有 '+num(56*(+value('context'))**2)+' 个分数。SR 含分块和、中间写回及广播均用 BF16，链内 FP32。不同切分会改变舍入位置。每块最多 1,023 轮，同配置批量显示，逐块计入重载和排空。按尺寸统计全量，数值抽样回放。A、B 在链头选择立即数前保留第二路 SR。时间只包含 VXM，未计 MXM、MEM、重排和外部搬运。':video()?
    '尺寸来自 <a href="https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct/blob/main/config.json" target="_blank" rel="noopener">Qwen 官方配置 ↗</a>。假设 448 × 448 视频抽帧 '+(value('context')==='4096'?'30':'16')+' 帧，另有 256 个文本及特殊 token（含当前 token）。各算子使用确定性合成输入，跨归约段重排和广播在 SR 边界准备。仅计算 VXM 活跃及排空时间，不含视频编码、MXM、MEM 和数据搬运。':
    '单算子回放。每个标签代表一次驻留命令，镜像链和未启用位置均计入总容量。';
  if(paired)$('sourceNote').textContent='批量 1，固定 Q 输入，沿用同一 H3 计算图和归约顺序。每条命令至多 1,023 轮。每个形状回放后按重复次数统计全部向量，逐拍视图可切换 SL 与 lane。仅统计 VXM，假设双向 SR 按时供数、写回无阻塞，不计 MXM、MEM 或跨组重排。';
  renderRows();
}
function renderRows(){
  const filter=value('section');
  $('schedule').innerHTML=programNames.map(a=>{
    const list=programs[a].commands.filter(c=>filter==='all'||blockOf(c)===filter);
    const cost=list.reduce((s,c)=>s+c.end-c.start,0);
    const rows=list.map((c,i)=>{
      const group=!i||blockOf(c)!==blockOf(list[i-1]);
      const label=c.block?stageName(c):c.name+(c.waves>1?' · '+(c.wave+1)+'/'+c.waves:'');
      return (group?`<h3 class="groupName">${esc(blockLabel(blockOf(c)))}</h3>`:'')+
        `<button class="schedRow" data-arch="${a}" data-cmd="${c.index}" data-tip="${esc(hoverText(c))}">
        <span class="rowid">${ordinal(c)}</span><strong>${esc(label)}${dit()?'<small class="route">'+esc(routeText(c))+'</small><small class="route">'+esc(formula(c))+'</small>':''}</strong>
        <span>${dit()?num(c.copies)+' 块<small>起点 '+c.start+'</small>':c.start+'–'+(c.end-1)}</span>
        <span><i class="len len${c.length}">L${c.length} × ${c.heads.length}</i></span>
        <span>${num(c.count)}</span><span>${c.count===1?'—':c.ii+' 拍'}</span>
        <b>${num(c.end-c.start)}</b><span class="arrow">›</span></button>`;
    }).join('');
    return `<div class="sch ${dit()?'h3 ':''}${a.toLowerCase()}"><div class="row"><span class="badge">${labelOf(a)}</span><b>${list.length} 段配置</b>
      <span class="spacer">${num(cost)} 拍</span></div><div class="headrow">
      <span>编号</span><span>计算步骤</span><span>${dit()?'块数 / 起点':'起止周期'}</span><span>链长 × 条数</span><span>${dit()?'轮/块':'轮数'}</span><span>间隔</span><span>用时 / 拍</span><span></span></div>${rows}</div>`;
  }).join('');
}
function marked(){
  for(const b of $('macro').querySelectorAll('[data-cmd]')){
    const c=programs[b.dataset.arch].commands[+b.dataset.cmd];
    b.classList.toggle('picked',time>=c.start && time<c.end);
  }
}
let breakdownRows={};
function renderBubbles(){
  const scope=value('bubbleScope'), equal=value('basis')!=='visible';
  const cards=programNames.map(a=>{
    const p=programs[a];
    const commands=scope==='current'?[sample(a,time).c].filter(Boolean):
      p.commands.filter(c=>scope==='all'||blockOf(c)===scope);
    const b=VXM.bubbles(commands,sl,equal);
    const c=commands[0],n=equal?24:p.units.length;
    const name=scope==='current'?(c?'配置 '+ordinal(c)+' · '+titleOf(c):'已完成'):
      scope==='all'?(video()&&value('scope')!=='all'?blockLabel(value('scope')):'全部配置'):blockLabel(scope);
    breakdownRows[a]={...b,name,n};
    const total=b.total?num(b.idle)+' / '+num(b.total)+' 单元拍':'该时刻无配置';
    const passes=Object.keys(VXM.bypassReasons).reduce((n,k)=>n+b.counts[k],0);
    return '<section class="score '+a.toLowerCase()+'"><div class="row"><span class="badge">'+labelOf(a)+
      '</span><h3>'+esc(name)+'</h3><b class="spacer">'+(b.total?precise(b.idle/b.total):'—')+
      '</b></div><small>空泡 '+total+'　·　有效计算 '+num(b.busy)+' 单元拍　·　含直通空泡 '+num(passes)+' 单元拍</small></section>';
  });
  $('bubbleTotals').innerHTML=cards.join('');
  const {A,B}=breakdownRows;
  const sorted=[...VXM.causeKeys].filter(k=>paired ? A.counts[k]+B.counts[k]>0 : (equal||!k.startsWith('unselected')))
    .sort((x,y)=>B.counts[y]+A.counts[y]-B.counts[x]-A.counts[x]);
  const amount=(a,k)=>{
    const b=breakdownRows[a],n=b.counts[k],frac=b.idle?n/b.idle:0;
    const parts='<i><b style="width:'+100*frac+'%"></b></i>'+num(n)+'<span>'+
      (n&&frac<.0001?'&lt;0.01%':precise(frac))+'</span>';
    if(!n)return '<div class="reasonAmount zero">'+parts+'</div>';
    const ex=b.examples[k];
    return '<button class="reasonAmount" data-side="'+a+'" data-reason="'+k+'" data-tip="查看方案 '+
      labelOf(a)+' · T'+ex.clock+' · '+ex.id+'">'+parts+'</button>';
  };
  const rows=sorted.map(k=>'<tr><th scope="row" data-tip="'+esc(reasonNotes[k])+'">'+
    VXM.reasons[k]+'</th><td class="a">'+amount('A',k)+'</td><td class="b">'+amount('B',k)+'</td></tr>');
  $('bubbleList').innerHTML='<table><thead><tr><th>原因 · 悬停看说明</th><th>'+labelOf('A')+' · 数量 / 占比</th>'+
    '<th>'+labelOf('B')+' · 数量 / 占比</th></tr></thead><tbody>'+rows.join('')+'</tbody></table>';
  $('bubbleNote').textContent=(paired?'每个 SL 有 16 个基本 ALU 和 8 个独立 SFU。':equal?
    '按每个 SL 的 16 套基本电路和 8 套特殊函数电路计数。A 的多功能列按配置区分两侧，未选的一侧整段计为空泡，包括另一侧在计算的周期。':
    '按逐拍图每行一个执行位置计数，A 每拍 16 格，B 每拍 24 格。')+
    ' 每个单元每拍只归入一个原因。直通先按归约或特殊列的位置限制归类，再区分依赖、输入数量、舍入、复用和链长。先计未启用的链和未接入的单元，再计已启用单元的直通、补齐和等待。任一 lane 有数据在计算就记为有效。重复块包含在统计中。';
}
$('bubbleScope').onchange=$('basis').onchange=renderBubbles;
$('bubbleList').onclick=e=>{
  const link=e.target.closest('[data-reason]');
  if(!link)return;
  const {side,reason}=link.dataset;
  const {c,id,clock}=breakdownRows[side].examples[reason];
  driver=side;time=clock;focus={[side]:{c,id}};pageStart=null;
  if(value('panes')!=='both')$('panes').value=side;
  switchView('detail');
  $('wave'+side).querySelector?.('td.chosen')?.scrollIntoView({block:'center'});
};
$('saveBubbles').onclick=()=>{
  const lines=[['工作负载','目标','规模','输入输出','策略','LUT','方案','范围','SL','口径','单元数','总单元拍','有效单元拍','空泡单元拍','空泡率',...Object.values(VXM.reasons)]];
  for(const a of programNames){
    const b=breakdownRows[a];
    lines.push([value('op'),value('target'),video()?value('context'):value('size'),ioKey(),value('goal'),value('lut'),
      labelOf(a),b.name,sl,value('basis')==='visible'?'执行位置':'统一算术资源',b.n,b.total,b.busy,b.idle,b.total?b.idle/b.total:0,...VXM.causeKeys.map(k=>b.counts[k])]);
  }
  const csv=lines.map(row=>row.map(s=>'"'+String(s).replaceAll('"','""')+'"').join(',')).join('\r\n');
  const url=URL.createObjectURL(new Blob(['\uFEFF',csv],{type:'text/csv;charset=utf-8'}));
  const link=document.createElement('a');
  link.href=url;link.download='VXM-'+value('op')+'-SL'+sl+'-bubbles.csv';link.click();
  setTimeout(()=>URL.revokeObjectURL(url),1000);
};
let overviewScroll=0;
function switchView(mode){
  stop();
  if(view==='overview'&&mode==='detail')overviewScroll=window.scrollY||0;
  view=mode;
  const macro=mode==='overview';
  $('overview').classList.toggle('active',macro);
  $('drill').classList.toggle('active',mode==='detail');
  $('bubbleTab').classList.toggle('active',mode==='bubbles');
  $('settings').hidden=mode==='detail';
  $('macro').hidden=!macro;
  $('bubblePanel').hidden=mode!=='bubbles';
  $('player').hidden=$('detail').hidden=mode!=='detail';
  if(macro)marked();else draw();
  $('tip').style.display='none';
  window.scrollTo(0,macro?overviewScroll:0);
}
function toCommand(a,c,clock){
  driver=a;
  if(value('panes')!=='both')$('panes').value=a;
  time=clock??milestones(c).issue;
  focus={}; pageStart=null;
  switchView('detail');
}
function milestones(c){
  const first=c.runs[0][3], last=first+(c.count-1)*c.ii;
  const mid=c.start+Math.floor((c.copies-1)/2)*c.duration;
  const tail=c.end-c.duration;
  return {start:c.start,load:c.start+sl+(c.startup===1?0:1),issue:c.start+sl+first,
    steady:mid+sl+first+Math.floor(c.count/2)*c.ii,last:tail+sl+last,
    write:tail+sl+c.outputFirst,drain:c.end-1};
}
$('macro').onclick=e=>{
  const b=e.target.closest('[data-cmd]');
  if(!b){
    const op=e.target.closest('[data-block]');
    if(op){
      const side=value('panes')==='B'?'B':'A';
      const c=programs[side].commands.find(c=>blockOf(c)===op.dataset.block);
      if(c)toCommand(side,c);
    }
    return;
  }

  const a=b.dataset.arch,c=programs[a].commands[+b.dataset.cmd];
  const rect=b.getBoundingClientRect();
  const at=b.closest('.macLane') && e.detail ? c.start+Math.max(0,Math.min(c.end-c.start-1,
    Math.floor((e.clientX-rect.left)/rect.width*(c.end-c.start)))):undefined;
  toCommand(a,c,at);
};
function showSoftmax(path){
  const [a,b]=programNames.map(side=>programs[side].commands.find(c=>c.block==='Softmax'&&c.path===path));
  if(!a||!b)return;
  $('panes').value='both';
  if(path==='max'||path==='inv') {
    toCommand('B',b,b.start+sl+b.runs[0][3]);
    return;
  }
  let t=Math.max(a.start,b.start)+sl+24;
  const end=Math.min(a.end,b.end);
  const bound=Math.min(end,t+a.duration+b.duration);
  while(t<bound && (sample('A',t).active<a.heads.length || sample('B',t).active<b.heads.length))t++;
  toCommand('B',b,t<bound?t:milestones(b).steady);
}
$('expLink').onclick=()=>showSoftmax('exp');
$('sumLink').onclick=()=>showSoftmax('partSum');
$('overview').onclick=()=>switchView('overview');
$('drill').onclick=()=>switchView('detail');
$('bubbleTab').onclick=()=>{
  if(view==='detail')$('bubbleScope').value='current';
  switchView('bubbles');
};
$('section').onchange=()=>{renderRows();marked();};
