// Synthetic dataset. No model weights, inference workers or network access.
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import assert from 'node:assert/strict';
import {setTimeout as delay} from 'node:timers/promises';
import {buildStyleRewriteMessages} from '../src/lib/writingFlow.ts';
process.env.EDDA_DATA_DIR=fs.mkdtempSync(path.join(os.tmpdir(),'DELETABLE-edda-reframe-'));
const {db}=await import('../server/db.mjs');
const {registerUser}=await import('../server/auth.mjs');
const {rememberPlot,getPlot}=await import('../server/plotStore.mjs');
const {reframeRow,reframeSft}=await import('../server/reframeSft.mjs');
const {createBudget}=await import('../server/sftBudget.mjs');
const {activeSynthJobs,submitSft,queueView}=await import('../server/sftJobs.mjs');
const user=registerUser({username:'localtest',password:'test-password'});
let calls=0;
globalThis.fetch=async()=>{calls++;throw Error('no network');};
const source=(x,i=1)=>({id:'original',index:i,offset:0,prose:x,prev:'',sceneEnd:true});
const prev='码头上有一只木箱。验货人已经离开仓库。';
const answer='整座仓库静悄悄的。阿岚把手指按在封条上，纸边有一道新折痕。'+
  Array.from({length:350},(_,i)=>String.fromCharCode(0x5d00+i)).join('')+'。';
const fields={plainDraft:'验货人离开之后才能进仓。阿岚进去后检查封条。',narrativePov:'第三人称'};
function row(text,i,tail='',sceneEnd=true){
  const src=source(text,i);
  src.sceneEnd=sceneEnd;
  const plotId=rememberPlot(src,'rewrite',fields,{source:'test'});
  return {messages:[...buildStyleRewriteMessages({...fields,prevStyledTail:tail,sceneEnd}),
    {role:'assistant',content:text}],sftBudget:{task:'rewrite',plotId,sceneEnd,templateVersion:4},
    edda:{plan:'example',work:'a',stage:'sft',split:'train',task:'rewrite'}};
}
const a=row(prev,0,'',false),b=row(answer,1,prev),c=row('另一部作品的尾声。',2,answer.slice(-100));
a.edda.works=[{key:'a',split:'train'},{key:'b',split:'validation'}];
c.edda.work='b';c.edda.split='validation';
const file=path.join(process.env.EDDA_DATA_DIR,'sft.jsonl');
const raw=[a,b,c].map(x=>JSON.stringify(x)).join('\n')+'\n';
fs.writeFileSync(file,raw);
db.prepare("INSERT INTO datasets VALUES(?,?,?,?,?,?,?,?,?,?,?,?)").run('old',user.id,'旧版','old','messages',file,3,800,270,JSON.stringify([a]),'["old"]',Date.now());
const model='Qwen/Qwen3-14B';
const params={provider:'worker',migrate:true,reframe:true,repair:false,targetModel:model,cutoffLen:1800};
const submit=options=>submitSft({items:[{id:'old',outputName:'核对副本'}],user,params:{...params,...options},
  workerHub:{broadcastToAll(){},runPlotCompletion(){calls++;throw Error('no worker');}}});
assert.throws(()=>submit({repair:true}),/不能/);
assert.throws(()=>submit({provider:'editor_api'}),/不能/);
assert.equal(submit().accepted,1);
assert.equal(queueView(user.id).items[0].reframe,true);
assert.throws(()=>submit(),/重复提交/);
for(let i=0;i<400 && activeSynthJobs.size;i++)await delay(50);
const receipt=queueView(user.id).recent[0];
assert.equal(receipt.status,'done',receipt.error);
assert.equal(receipt.stats.reused,3);
assert.equal(receipt.stats.omittedTails,1);
assert.equal(receipt.stats.apiCalls,0);
assert.equal(receipt.reframe,true);
assert.equal(fs.readFileSync(file,'utf8'),raw);
const next=db.prepare("select * from datasets where id!='old'").get();
assert.deepEqual(JSON.parse(next.tags_json),['本地重建 SFT']);
const rows=fs.readFileSync(next.file_path,'utf8').trim().split('\n').map(x=>JSON.parse(x));
assert.equal(rows[0].edda.measured.count,3);
assert.deepEqual(rows[0].edda.works,a.edda.works);
assert.equal(rows[1].messages.at(-1).content,answer);
assert.ok(rows[1].messages[1].content.startsWith('【上一段'));
assert.ok(!rows[2].messages[1].content.includes(answer.slice(-30)));
assert.equal(rows[2].edda.split,'validation');
assert.equal(rows[1].sftBudget.plotId,b.sftBudget.plotId);
const budget=await createBudget({targetModel:model,cutoffLen:2560});
try{
  const again=await reframeRow(rows[1],{...budget,measure:()=>{throw Error('cache miss');}},getPlot,
    {work:'a',split:'train',source:getPlot(a.sftBudget.plotId).source,ending:false});
  assert.deepEqual(again.messages,rows[1].messages);
  assert.ok(!('frameId' in again.sftBudget));
  assert.deepEqual(again.messages.slice(0,2),buildStyleRewriteMessages({
    ...fields,prevStyledTail:prev,sceneEnd:true,targetChars:answer.length
  }));
  assert.equal(again.sftBudget.cutoffLen,2560);
  const exact=await budget.measure(again.messages);
  assert.equal(exact.tokenHash,again.sftBudget.tokenHash);
  assert.equal(exact.tokens,again.sftBudget.tokens);
  const bad=structuredClone(b);
  bad.messages.at(-1).content+='多加一段。';
  await assert.rejects(reframeRow(bad,budget),/对应/);
  await assert.rejects(reframeRow({...b,edda:{...b.edda,split:'test'}},budget),/分区/);
  await assert.rejects(reframeRow({...b,sftBudget:{...b.sftBudget,proofReview:'待核'}},budget),/待校对/);
}finally{budget.close();}
const opts={datasetRow:next,userId:user.id,targetModel:model,cutoffLen:256,signal:new AbortController().signal};
await assert.rejects(reframeSft(opts),/完整副本/);
const ctrl=new AbortController();
ctrl.abort();
await assert.rejects(reframeSft({...opts,signal:ctrl.signal}),{name:'AbortError'});
assert.equal(db.prepare("SELECT count(*) n FROM datasets").get().n,2);
assert.equal(calls,0);
console.log('local queue OK, no AI, old and grouped rows preserved, aligned prompts, cache, gaps, 1800/2560, cancellation and overflow');
