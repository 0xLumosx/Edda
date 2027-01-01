// Offline integration with the installed official Qwen tokenizer. The editor is deterministic.
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import assert from 'node:assert/strict';
import {buildStyleRewriteMessages} from '../src/lib/writingFlow.ts';
import {buildWorkCorpus} from '../server/workCorpus.mjs';

const tmp = fs.mkdtempSync(path.join(os.tmpdir(),'DELETABLE-edda-budget-'));
process.env.EDDA_DATA_DIR = tmp;
const {synthesizeMemoryAlignedSft} = await import('../server/memory.mjs');
const {createBudget,fitMessages} = await import('../server/sftBudget.mjs');
const compact = x=>x.replace(/\s/g,'');
const letters = (start,n)=>Array.from({length:n},(_,i)=>String.fromCharCode(start+i)).join('');
const books = Array.from({length:4},(_,i)=>({
  name:'独立作品'+i,id:'book'+i,format:'text_cpt',rows:[
    {chapterStart:true,text:'延迟十四秒。'+Array.from({length:20},(_,j)=>letters(0x5400+i*1900+j*50,49)+'。').join('')},
    {text:Array.from({length:8},(_,j)=>letters(0x5400+i*1900+1000+j*50,49)+'。').join('')},
  ],
}));
const split = buildWorkCorpus(books).works;
const selected = books.find(b=>split.find(w=>w.id===b.id).split==='train');
const file = path.join(tmp,'source.jsonl');
const save = rows=>fs.writeFileSync(file,rows.map(r=>JSON.stringify(r)).join('\n'));
save(selected.rows);
const datasetRow = {file_path:file,id:'raw',name:'示例'};
let calls = 0;
let omitted = false;
const draftFor = text => (text.includes('十四秒')?'迟到14秒。':'')+letters(0x8000+(text.charCodeAt(0)%2500),Math.round(text.length*0.40));
const runWorkerCompletion = async messages => {
  const prose = messages[1].content.split('】\n').at(-1);
  calls++;
  if (!omitted && prose.includes('十四秒')) {
    omitted = true;
    return JSON.stringify({qualityScore:4,plainDraft:draftFor(prose).slice(6)});
  }
  return JSON.stringify({qualityScore:4,narrativePov:'第三人称',plainDraft:draftFor(prose)});
};
const run = (cutoffLen,options={})=>synthesizeMemoryAlignedSft({datasetRow,cutoffLen,userId:'tester',
  targetModel:'Qwen/Qwen3-14B',mixGeneralReplay:false,styleHint:'克制',runWorkerCompletion,...options});
const load = result=>fs.readFileSync(result.saved.filePath,'utf8').trim().split('\n').map(s=>JSON.parse(s));
const pause = async limit=>{
  const ctrl = new AbortController();
  const r=await run(limit,{signal:ctrl.signal,onProgress:p=>{
    if (p.stage==='saved_chunk') ctrl.abort();
  }});
  assert.equal(r.paused,true);
  assert.equal(r.completedCount,1);
};
await pause(1800);
assert.ok(omitted && calls>=2,'must reject the omitted quantity before saving the first part');
let resumed = 0;
const small = await run(1800,{onProgress:p=>{if(p.stage==='resumed') resumed=p.resumedFrom;}});
assert.equal(resumed,1);
const a = load(small);
assert.ok(small.synthStats.splitCount>0);
assert.ok(a.length>2);
assert.ok(a[0].messages[0].content.includes('不要替下一段收尾'));
assert.ok(!a[0].messages[1].content.includes('上一段已定稿'));
assert.ok(a.at(-1).messages[0].content.includes('停在本幕指定动作'));
assert.ok(a.at(-1).messages[1].content.includes('上一段已定稿'));
assert.equal(compact(a.map(r=>r.messages[2].content).join('')),compact(selected.rows.map(r=>r.text).join('')));
await pause(1800);
let stale = false;
const big = await run(4096,{onProgress:p=>{if(p.stage==='resumed') stale=true;}});
assert.ok(!stale);
const b = load(big);
assert.equal(b.length,2);
assert.ok(b[0].sftBudget.tokens>1800);
for (const [rows,limit] of [[a,1800],[b,4096]]) {
  const grouped = buildWorkCorpus([...books,{format:'messages',rows}]);
  const got = grouped.buckets.sft.filter(r=>r.sftBudget);
  assert.deepEqual(got.map(({edda,...r})=>r),rows);
  for (const [i,r] of rows.entries()) {
    const y = r.messages[2].content;
    const prev = i ? rows[i-1].messages[2].content : '';
    const tail = r.messages[1].content.match(/末尾[^】]+】\n([^\n]+)\n\n/)?.[1] || '';
    assert.ok(prev.endsWith(tail));
    const messages = buildStyleRewriteMessages({plainDraft:draftFor(y),narrativePov:'第三人称',
      prevStyledTail:tail,styleNote:'克制',targetChars:compact(y).length,sceneEnd:i===rows.length-1});
    assert.deepEqual(r.messages.slice(0,2),messages);
    assert.ok(r.sftBudget.tokens<=limit && r.sftBudget.promptTokens>0);
  }
  const out = path.join(tmp,'grouped-'+limit+'.jsonl');
  fs.writeFileSync(out,got.map(r=>JSON.stringify(r)).join('\n'));
  console.log('PASS',limit,rows.map(r=>r.sftBudget.tokens).join(','),out);
}
const budget = await createBudget({cutoffLen:1800});
try {
  const short = a.at(-1).messages;
  const long = short.map(m=>({...m}));
  long[1].content = letters(0x8000,900)+long[1].content;
  const fitted = await fitMessages(budget,[long,short]);
  assert.deepEqual(fitted.messages,short);
  const variants = [long,short,...a.map(r=>r.messages),...b.map(r=>r.messages)];
  const concurrent = await Promise.all(variants.map(m=>budget.measure(m)));
  for(const [i,m] of variants.entries())assert.deepEqual(concurrent[i],await budget.measure(m));
} finally {budget.close();}
// A manual extraction can split a long early item while the GPU is already
// answering later ones. That must not change supervision or previous tails.
const batchRows = [selected.rows[0],...books.flatMap(x=>x.rows.slice(1))];
save(batchRows);
let inflight=0,high=0;
const extract=async width=>run(1800,{datasetRow:{...datasetRow,id:'budget_'+width},plotWindow:width,
  runWorkerCompletion:async m=>{
    high=Math.max(high,++inflight);
    await new Promise(resolve=>setTimeout(resolve,m[1].content.includes('十四秒')?65:7));
    inflight--;
    return runWorkerCompletion(m);
  }});
const reference=await extract(1);
assert.equal(high,1);
const parallel=await extract(4);
assert.ok(high>1 && high<=4);
assert.ok(parallel.synthStats.splitCount>0);
const inspect=r=>load(r).map(({messages,sftBudget:{tokens}})=>({messages,tokens}));
assert.deepEqual(inspect(parallel),inspect(reference));
assert.equal(compact(load(parallel).map(r=>r.messages.at(-1).content).join('')),compact(batchRows.map(r=>r.text).join('')));
console.log('PASS concurrent official tokenizer, manual split, ordered messages, peak',high);
save([{text:letters(0x6100,970)+'。'}]);
await assert.rejects(run(1800),/自然分界/);
await assert.rejects(run(1800,{targetModel:'Qwen/Qwen3-missing'}),/未安装/);
console.log('PASS quantity check, exact prefix, tail fitting, source coverage, regrouping, resume and rejection');
