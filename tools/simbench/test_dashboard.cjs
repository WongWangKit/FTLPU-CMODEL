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
      if (tab.textContent==='长序列 FFN') {
        assert(data.cold);
        assert(nodes.note.textContent.includes('耗时累加'));
        assert(nodes.measure.innerHTML.includes('累计秒数'));
        assert(nodes.subcase.textContent.includes('合成输入'));
        assert(nodes.detail.innerHTML.includes(data.cold.runs[0].output));
      }
      if (!nodes.consistency.hidden) {
        assert(nodes.stable.innerHTML.includes('中位加速'));
        assert(nodes.cards.innerHTML.includes('中位仿真速度'));
        assert(nodes.packages.innerHTML.includes('中位附近样本'));
        const first = nodes.stable.innerHTML.match(/<tbody><tr[^>]*>(.*?)<\/tr>/)[1];
        const cells = Array.from(first.matchAll(/<td>(.*?)<\/td>/g),m=>m[1]);
        assert(Number(cells[4])>=3);
        for (const value of [cells[5]+' s',cells[6],cells[7]]) assert(nodes.cards.innerHTML.includes(value),value);
        assert(!/NaN|undefined|Infinity/.test(nodes.stable.innerHTML));
      }
      if (!nodes.repeats.hidden) {
        assert(nodes.repeated.innerHTML.includes('均值'));
        assert(!/NaN|undefined|Infinity/.test(nodes.repeated.innerHTML));
      }
      if (host.textContent !== '全部主机') {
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
