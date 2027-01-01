import test from 'node:test';
import assert from 'node:assert/strict';
import {setImmediate as turn,setTimeout as delay} from 'node:timers/promises';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

process.env.EDDA_DATA_DIR=fs.mkdtempSync(path.join(os.tmpdir(),'DELETABLE-dual-plot-'));
const {workerHub:hub}=await import('../server/workerHub.mjs');
const {buildBookSamples}=await import('../server/sceneTraining.mjs');
const {changePlotPair,selectPlotPair,plotBatchSettings}=await import('../server/plotBatchSettings.mjs');
const {registerUser}=await import('../server/auth.mjs');
const {saveQueueEntry}=await import('../server/datasetQueueState.mjs');
const {db}=await import('../server/db.mjs');
const {sftQueue}=await import('../server/sftQueue.mjs');
const {getPlot}=await import('../server/plotStore.mjs');
const {connect,primary,partner}=await import('./plot_nodes.fixture.mjs');
const model='Qwen/Qwen3-14B';
const pair=()=>({batchId:'team',...selectPlotPair(hub,primary,partner)});

test('two different speeds share one book, with unique drafts, matching reviews and ordered answers',async t=>{
  const n=80;
  const text=(base,i,len)=>Array.from({length:len},(_,j)=>String.fromCodePoint(base+i*3+j)).join('')+'。';
  const rows=Array.from({length:n},(_,i)=>({text:text(0x5100,i,172),bookWork:{index:0},bookScene:{position:'middle'}}));
  const drafted=[],checked=[],max=[0,0],running=[0,0];
  const handle=card=>(msg,done)=>{
    const i=Number(msg.messages[1].content.match(/第 (\d+) 段/)[1])-1;
    drafted.push(i);
    max[card]=Math.max(max[card],++running[card]);
    setTimeout(()=>{
      running[card]--;
      done(msg.requestId,JSON.stringify({qualityScore:5,plainDraft:text(0x7600,i,80)}));
    },card?1:45);
  };
  const slow=connect(t,primary,handle(0)),fast=connect(t,partner,handle(1)),other=connect(t,'spare');
  const schedule=pair(),signal=new AbortController().signal;
  const reviewer={ask:async(s,p,parse)=>{
    const i=rows.findIndex(row=>row.text===p.answer[0][1]);
    assert.equal(p.draft[0][1],text(0x7600,i,80));
    checked.push(i);
    return parse(JSON.stringify({verdict:'accept',reason:'核对',answerEnd:0,draftEnd:0,newScene:false}));
  }};
  const budget={config:{cutoffLen:1800},measure:async m=>({tokens:JSON.stringify(m).length,cutoffLen:1800})};
  const args={rows,signal,reviewer,budget,sourceId:'test',options:{provider:'worker',minQualityScore:3},
    width:hub.plotWindow(primary,schedule),complete:(messages,opts)=>hub.runPlotCompletion({...opts,messages,schedule,signal})};
  const {records,synthStats}=await buildBookSamples(args);
  assert.deepEqual(synthStats.coverage,{sourceRows:n,accepted:n,excluded:0});
  assert.deepEqual(records.map(r=>r.messages.at(-1).content),rows.map(r=>r.text));
  assert.deepEqual(records.map(r=>getPlot(r.sftBudget.plotId).source.index),rows.map((_,i)=>i));
  for(const set of [drafted,checked])assert.deepEqual(set.sort((a,b)=>a-b),rows.map((_,i)=>i));
  assert.ok(fast.sent.length>slow.sent.length && slow.sent.length>0);
  assert.deepEqual(max,[8,8]);
  assert.equal(other.sent.length,0);
  const replay=await buildBookSamples({...args,complete:()=>assert.fail('redraft'),reviewer:{ask:()=>assert.fail('rebill')}});
  assert.deepEqual(replay.records,records);
});

test('socket replacement, spoofed IDs, partial responses, offline wait and one-card recovery',async t=>{
  const a=connect(t,primary),b=connect(t,partner),other=connect(t,'spare');
  const schedule=pair();
  const run=signal=>hub.runPlotCompletion({messages:[],schedule,signal});
  const result=run(),old=a.sent[0].requestId;
  a.send({type:'infer_chunk',requestId:old,content:'incomplete'});
  b.done(old,'wrong worker');
  a.ws.terminate();
  await turn();
  assert.equal(b.sent.length,1);
  assert.notEqual(b.sent[0].requestId,old);
  const b2=connect(t,partner);
  await turn();
  assert.equal(b2.sent.length,1);
  b.done(b2.sent[0].requestId,'stale socket');
  b2.done(old,'stale attempt');
  b2.done(b2.sent[0].requestId,'final');
  assert.equal(await result,'final');
  b2.ws.terminate();
  const abort=new AbortController(),wait=run(abort.signal);
  abort.abort();
  await assert.rejects(wait,/abort/i);
  const pending=run();
  const wrong=connect(t,partner,null,{baseModel:'other'});
  await delay(8);
  assert.deepEqual([wrong.sent.length,other.sent.length],[0,0]);
  const back=connect(t,primary);
  await turn();
  back.done(back.sent[0].requestId,'restored');
  assert.equal(await pending,'restored');
  assert.equal(hub.activeInferences.size,0);
  assert.equal(hub.plotSlots.pending.size,0);
});

test('admin binding is transactional, scoped to the running batch and preserves deadlines and FIFO',async t=>{
  const admin=registerUser({username:'adminpair',password:'test-password'});
  const a=connect(t,primary),b=connect(t,partner);
  connect(t,'wrong',null,{role:'train'});
  assert.throws(()=>selectPlotPair(hub,primary,'wrong'));
  const reviewBreaks=[[100,200],[300,400]];
  const {promise,resolve}=Promise.withResolvers();
  t.after(async()=>{resolve();await turn();await turn();await turn();});
  const entries=['team','team','separate'].map((batchId,i)=>{
    const key='book:'+i,schedule={workerId:primary,batchId,reviewBreaks};
    saveQueueEntry(key,admin.id,{op:'confirm',schedule});
    sftQueue.enqueue({key,batchId,schedule,userId:admin.id,controller:new AbortController(),run:()=>promise});
    return schedule;
  });
  const read=()=>db.prepare('SELECT seq,request FROM dataset_queue ORDER BY seq').all()
    .map(r=>[r.seq,JSON.parse(r.request).schedule]);
  const before=read();
  const body={batchId:'team',workerId:primary,partnerId:partner,previousPartnerId:null};
  assert.throws(()=>changePlotPair({role:'member'},body,hub),{status:403});
  assert.throws(()=>changePlotPair(admin,{...body,batchId:'separate'},hub),{status:409});
  db.prepare('UPDATE dataset_queue SET parked=1 WHERE task=?').run('book:1');
  assert.throws(()=>changePlotPair(admin,body,hub),{status:409});
  assert.deepEqual(read(),before);
  assert.equal(entries[0].partnerId,undefined);
  db.prepare('UPDATE dataset_queue SET parked=0 WHERE task=?').run('book:1');
  assert.equal(changePlotPair(admin,body,hub).active.count,2);
  assert.throws(()=>changePlotPair(admin,body,hub),{status:409});
  assert.deepEqual(read(),before.map(([seq,s],i)=>[seq,i===2?s:{...s,partnerId:partner,plotModel:model}]));
  assert.deepEqual(entries,read().map(r=>r[1]));
  const run=()=>hub.runPlotCompletion({messages:[],schedule:entries[0]});
  const calls=[run(),run()];
  assert.equal(b.sent.length,1);
  changePlotPair(admin,{...body,partnerId:null,previousPartnerId:partner},hub);
  calls.push(run());
  assert.equal(plotBatchSettings(hub).active.ready.length,1);
  assert.equal(a.sent.length,2);
  a.done(a.sent[0].requestId,'a');
  b.done(b.sent[0].requestId,'b');
  a.done(a.sent[1].requestId,'c');
  assert.deepEqual(await Promise.all(calls),['a','b','c']);
  const a100=connect(t,'wk_colab_a100_a',null,{gpuName:'NVIDIA A100-SXM4-40GB'});
  const h100=connect(t,'wk_colab_h100_b',null,{gpuName:'NVIDIA H100 80GB HBM3'});
  const wrong=connect(t,'wk_colab_a100_wrong',null,{gpuName:'NVIDIA T4'});
  const apply=(previousNodeIds,nodeIds)=>changePlotPair(admin,{batchId:'team',workerId:previousNodeIds[0],previousNodeIds,nodeIds},hub);
  const ids=[primary,partner,'wk_colab_a100_a','wk_colab_h100_b'];
  for(const bad of [[primary,primary],[primary,'wk_colab_a100_wrong'],[],[...ids,'other']])
    assert.throws(()=>apply([primary],bad),{status:409});
  const state=apply([primary],ids).active;
  assert.deepEqual(state.selected.map(n=>n.label),['Colab L4','RTX 4090','Colab A100','Colab H100']);
  assert.throws(()=>apply([primary],[partner]),{status:409});
  assert.throws(()=>changePlotPair(admin,{...body,partnerId:null,previousPartnerId:partner},hub),{status:409});
  const all=Array.from({length:32},run);
  const cards=[a,b,a100,h100];
  assert.equal(wrong.sent.length,0);
  for(const [i,node] of cards.entries()){
    const requests=node.sent.slice([2,1,0,0][i]);
    assert.equal(requests.length,8);
    for(const req of requests.reverse())node.done(req.requestId,'slot'+i);
  }
  assert.deepEqual(await Promise.all(all),Array.from({length:32},(_,i)=>'slot'+(i%4)));
  a.ws.terminate();
  assert.deepEqual(apply(ids,ids.slice(1)).active.ready.map(n=>n.id),ids.slice(1));
  assert.deepEqual(read()[0][1],entries[0]);
  assert.deepEqual(read()[1][1].reviewBreaks,reviewBreaks);
  assert.deepEqual(read()[2],before[2]);
  assert.deepEqual(apply(ids.slice(1),[partner]).active.ready.map(n=>n.id),[partner]);
  const solo=run();
  b.done(b.sent.at(-1).requestId,'solo');
  assert.equal(await solo,'solo');
});

test('three GPUs prioritize early retries on the next free slot without preempting a running draft',async t=>{
  const started=[];
  const ids=[partner,'wk_4090_b','wk_4090_c'];
  const cards=ids.map(id=>connect(t,id,msg=>started.push(msg.messages[0].content)));
  const schedule={workerId:ids[0],partnerId:ids[1],additionalIds:[ids[2]],plotModel:model};
  const signal=new AbortController().signal;
  const idsByCall=[...Array.from({length:26},(_,i)=>i+10),4,2];
  const requests=idsByCall.map(plotIndex=>hub.runPlotCompletion({messages:[{role:'user',content:String(plotIndex)}],
    bulk:true,signal,plotIndex,schedule}));
  assert.deepEqual(cards.map(c=>c.sent.length),[8,8,8]);
  for(let i=0;i<4;i++){
    const msg=cards[1].sent[i];
    cards[1].done(msg.requestId,msg.messages[0].content);
    await turn();
  }
  assert.deepEqual(started.slice(-4),['2','4','34','35']);
  for(const card of cards){
    for(const msg of card.sent.slice(card===cards[1]?4:0)){
      assert.equal(msg.plotIndex,undefined);
      card.done(msg.requestId,msg.messages[0].content);
    }
  }
  assert.deepEqual(await Promise.all(requests),idsByCall.map(String));
  assert.equal(hub.plotSlots.pending.size,0);
});
