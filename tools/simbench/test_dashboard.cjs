// Offline smoke check. Exercise all filter combinations, including missing pairs.
const fs = require('node:fs'), vm = require('node:vm'), assert = require('node:assert/strict');
const page = fs.readFileSync(process.argv[2], 'utf8');
const data = JSON.parse(page.match(/id="data">([\s\S]*?)<\/script>/)[1]);
const nodes = {};
function make() {
  return {items:[],set textContent(t){this.txt=t;this.items=[]},get textContent(){return this.txt},
    setAttribute(k,v){this[k]=v},addEventListener(k,f){this[k]=f},appendChild(child){this.items.push(child)}};
}
const document = {
  getElementById(key) {return nodes[key] ||= make()},
  createElement() {return make()},
  querySelector(key) {assert.equal(key,'#data');return {textContent:JSON.stringify(data)}}
};
vm.runInNewContext(page.match(/<script>([\s\S]*?)<\/script>/)[1], {document});
let done = 0;
for (const tab of Array.from(nodes.cases.items)) {
  tab.click();
  for (const sub of Array.from(nodes.modes.items)) {
    sub.click();
    for (const host of Array.from(nodes.hosts.items)) {
      host.click();
      assert(nodes.context.textContent);
      if (nodes.context.textContent.includes('当前组合')) continue;
      for (const k of ['cards','measure','windows','packages','detail']) {
        assert(nodes[k].innerHTML && !/NaN|undefined|Infinity/.test(nodes[k].innerHTML),k);
      }
      const profileVisible=tab.textContent==='两层连续执行' && sub.textContent==='完整追踪' &&
          data.profile?.runs.some(r=>host.textContent==='全部主机'||r.host===host.textContent);
      assert.equal(nodes.phases.hidden,!profileVisible);
      if (profileVisible) {
        assert(nodes['phase-table'].innerHTML.includes('ICU 发令'));
        assert(nodes['phase-table'].innerHTML.includes('插桩区间合计'));
        assert(!/NaN|undefined|Infinity/.test(nodes['phase-table'].innerHTML));
      }
      if (nodes.audit.hidden===false) {
        assert(nodes['audit-table'].innerHTML.includes('逐拍一致'));
        assert(!/NaN|undefined|Infinity/.test(nodes['audit-table'].innerHTML));
        if (tab.textContent==='两层连续执行') {
          const mode = sub.textContent==='完整追踪'?'full':'off';
          for (const r of data.runs.filter(r=>r.endpoints&&r.mode===mode&&r.case==='block2'&&
              r.baseline&&r.baseline!==r.name&&(host.textContent==='全部主机'||r.host===host.textContent))) {
            assert(nodes['audit-table'].innerHTML.includes(r.endpoints.total.toLocaleString('en-US')));
            assert(nodes.detail.innerHTML.includes(r.endpoints.sha256));
          }
        }
      }
      const caps = data.runs.filter(r=>['capavx2','p256avx2','capnovnni','capscalar'].includes(r.stage)&&r.baseline&&
          tab.textContent==='两层连续执行' && r.mode===(sub.textContent==='完整追踪'?'full':'off') &&
          (host.textContent==='全部主机'||r.host===host.textContent));
      assert.equal(nodes.dispatch.hidden,!caps.length);
      if(caps.length) {
        assert(!/NaN|undefined|Infinity/.test(nodes['dispatch-table'].innerHTML));
        assert.equal(nodes['dispatch-table'].innerHTML.match(/<tr/g).length,caps.length+1);
      }
      if (nodes.crossed.hidden===false) {
        assert.equal(tab.textContent,'两层连续执行');
        assert(nodes['crossed-table'].innerHTML.includes('CModel'));
        assert(nodes['crossed-table'].innerHTML.includes('运行时'));
        assert(!/NaN|undefined|Infinity/.test(nodes['crossed-table'].innerHTML));
      }
      if (tab.textContent==='长序列 FFN') {
        assert(data.cold);
        assert(nodes.note.textContent.includes('耗时累加'));
        assert(nodes.measure.innerHTML.includes('累计秒数'));
        assert(nodes.subcase.textContent.includes('合成输入'));
        assert(nodes.detail.innerHTML.includes(data.cold.runs[0].output));
      }
      if (tab.textContent==='长序列 FFN' && data.workers) {
        const mode=sub.textContent==='完整追踪'?'full':'off';
        const pool=data.workers.filter(r=>r.mode===mode);
        assert.equal(nodes.workers.hidden,false);
        assert.equal(pool.length,2);
        for (const record of pool) {
          const table = nodes['worker-table'].innerHTML.replaceAll(',','');
          assert(table.includes(record.speedup.toFixed(2)+'×'));
          assert(table.includes(record.wall_sec.toFixed(2)));
          assert(table.includes(record.aggregate_cps.toFixed(2)));
        }
      } else {
        assert(nodes.workers.hidden);
      }
      if (!nodes.consistency.hidden) {
        assert(nodes.stable.innerHTML.includes('中位加速'));
        assert(nodes.cards.innerHTML.includes('中位仿真速度'));
        assert(nodes.packages.innerHTML.includes('中位附近样本'));
        const first = nodes.stable.innerHTML.match(/<tbody><tr[^>]*>(.*?)<\/tr>/)[1];
        const cells = Array.from(first.matchAll(/<td>(.*?)<\/td>/g),m=>m[1]);
        assert(Number(cells[4])>=3);
        const paired = data.runs.filter(r=>r.case==='block2' && r.stage==='portavx' &&
            r.mode===(sub.textContent==='完整追踪'?'full':'off') &&
            (host.textContent==='全部主机'||r.host===host.textContent) && r.name.startsWith('paired-g1port'));
        if(tab.textContent==='两层连续执行' && paired.length>=3) {
          assert(cells[0].includes('g1port'));
          assert(cells[0].includes('d6ca3f0'));
          assert.equal(Number(cells[4]),paired.length);
          assert.equal(Number(cells[5]),paired.map(r=>r.seconds).sort((a,b)=>a-b)[1]);
        }
        for (const value of [cells[5]+' s',cells[6],cells[7]]) assert(nodes.cards.innerHTML.includes(value),value);
        assert(!/NaN|undefined|Infinity/.test(nodes.stable.innerHTML));
      }
      if (!nodes.repeats.hidden) {
        assert(nodes.repeated.innerHTML.includes('均值'));
        assert(!/NaN|undefined|Infinity/.test(nodes.repeated.innerHTML));
      }
      if (tab.textContent==='Windows 单请求') {
        assert.equal(host.textContent,'Windows 本机');
        assert(nodes.measure.innerHTML.includes('标量对照'));
        assert(nodes.measure.innerHTML.includes('AVX2'));
        assert(nodes.detail.innerHTML.includes(data.msvc.output));
        assert(nodes.note.textContent.includes('独立'));
      } else if (host.textContent !== '全部主机') {
        assert(nodes.context.textContent.startsWith(host.textContent+'　'));
        for (const other of new Set(data.runs.map(r=>r.host))) {
          if (other !== host.textContent)
            assert(!nodes.measure.innerHTML.includes('>'+other+'<'));
        }
      }
      ++done;
    }
    nodes.hosts.items[0].click();
  }
}
assert(done);
console.log('Rendered '+done+' populated filters, '+data.runs.length+' measured runs.');
