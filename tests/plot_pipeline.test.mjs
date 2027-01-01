import test from 'node:test';
import assert from 'node:assert/strict';
import os from 'node:os';
import fs from 'node:fs';
import path from 'node:path';
import {setTimeout as delay} from 'node:timers/promises';
import {EventEmitter} from 'node:events';
import {draftBounds, orderedPlots, limitCalls, useBulkPlots} from '../server/plotPipeline.mjs';

process.env.EDDA_DATA_DIR=fs.mkdtempSync(path.join(os.tmpdir(),'DELETABLE-plot-pipeline-'));
const {buildBookSamples,trainingPairIssue}=await import('../server/sceneTraining.mjs');
const {makeSceneReviewer}=await import('../server/scenePlanner.mjs');
const {workerHub}=await import('../server/workerHub.mjs');
const {getPlot}=await import('../server/plotStore.mjs');
const options={provider:'worker',minQualityScore:3};
const budget={config:{cutoffLen:1800},measure:async m=>({tokens:JSON.stringify(m).length,cutoffLen:1800})};
const value=(n,length=200,from=0x5500)=>Array.from({length:length-1},(_,i)=>String.fromCodePoint(from+n*250+i)).join('')+'。';
const draft=(n,length=90)=>JSON.stringify({qualityScore:5,plainDraft:value(n,length,0x8200),narrativePov:'第三人称'});
const row=(n,ix=0,flags={})=>({text:value(n),bookScene:{position:'middle'},bookWork:{index:ix},
  edda:{work:String(ix),split:ix?'validation':'train',plan:'pair'},...flags});
const verdict=(t='accept')=>({verdict:t,reason:'核对',answerEnd:0,draftEnd:0,newScene:false});
const reviewer={ask:async(s,p,parse)=>parse(JSON.stringify(verdict()))};
const sample={options,budget,reviewer,signal:new AbortController().signal};
const index=messages=>Number(messages[1].content.match(/第 (\d+) 段/)[1])-1;

test('engine switching considers only outstanding drafts',()=>{
  const rows=Array.from({length:200},(_,i)=>i);
  assert.equal(useBulkPlots(rows,i=>i<79),false);
  assert.equal(useBulkPlots(rows,i=>i>=120),true);
  assert.equal(useBulkPlots(rows.slice(0,16),()=>true),false);
});

test('out-of-order extraction keeps serial answers, context, group boundaries and budget metadata',async()=>{
  const rows=[row(0),row(1),row(2,0,{bookScene:{position:'middle',skip:'仅 CPT'}}),row(3),
    row(4,1),row(5,1,{gapBefore:true}),row(6,1,{bookScene:{position:'ending'}}),row(7,1),row(7,1)];
  const run=async(width,id)=>{
    let live=0,peak=0;
    const calls=[],progress=[],completed=[];
    const result=await buildBookSamples({...sample,rows,width,sourceId:id,group:{plan:'pair',works:[]},
      progress:n=>progress.push(n),complete:async(msg,params)=>{
        const n=index(msg);
        live++;peak=Math.max(peak,live);calls.push(n);
        assert.ok(msg.at(-1).content.endsWith(rows[n].text));
        assert.ok(!msg[1].content.includes('上一段'));
        await delay(n===0?35:2);
        params.onPlot({engine:'transformers',batch:width});
        live--;completed.push(n);return draft(n);
      }});
    assert.deepEqual(progress,rows.map((_,i)=>i+1));
    assert.deepEqual(calls,[0,1,3,4,5,6,7]);
    assert.equal(peak,width);
    if(width>1)assert.notEqual(completed[0],0);
    assert.equal(result.synthStats.peakBatch,width);
    assert.equal(result.records.length,7);
    for(const r of result.records) {
      const plot=getPlot(r.sftBudget.plotId), src=plot.source;
      assert.equal(src.prose,r.messages[2].content);
      assert.equal(plot.fields.plainDraft,JSON.parse(draft(src.index)).plainDraft);
      assert.equal(src.prev,[1,6].includes(src.index)?rows[src.index-1].text.slice(-160):'');
      assert.equal(r.edda.split,rows[src.index].edda.split);
    }
    return result.records.map(({messages,edda,sftBudget:{tokens,position}})=>({messages,edda,tokens,position}));
  };
  const original=await run(1,'serial'),batched=await run(4,'batch');
  assert.deepEqual(batched,original);
  const again=await buildBookSamples({...sample,rows,width:4,sourceId:'batch',complete:()=>assert.fail('repaid draft'),
    reviewer:{ask:()=>assert.fail('repaid review')}});
  assert.equal(again.synthStats.reused,7);
  let calls=0;
  await assert.rejects(buildBookSamples({...sample,rows:[row(1),row(2),row(3,1,{edda:{split:'test'}})],
    width:4,sourceId:'test-leak',complete:()=>calls++}),/测试作品/);
  assert.equal(calls,0);
});

test('length, copy and factual retries keep independent feedback and do not lower gates',async()=>{
  for(const n of [100,103,119,155,200,300,700,1100]) {
    const sizes=[draftBounds(n),draftBounds(n,40,1),draftBounds(n,n,1)];
    assert.ok(sizes[1].target>sizes[0].target && sizes[2].target<sizes[0].target);
    for(const {target,floor,ceiling} of sizes)assert.ok(floor>=60&&target>=floor&&target<=ceiling&&ceiling<=n*(n<300?.74:.68));
  }
  const retries=[draft(0,47),draft(1,175),JSON.stringify({qualityScore:4,plainDraft:value(2).slice(0,77)})];
  const messages=[[],[],[],[]],calls=new Map();
  const result=await buildBookSamples({...sample,rows:[row(0),row(1),row(2),row(3)],width:4,sourceId:'directions',
    complete:async m=>{
      const i=index(m);
      messages[i].push(m);
      return messages[i].length===1&&i<3?retries[i]:draft(i);
    },reviewer:{ask:async(_,p,parse)=>{
      const k=p.answer[0][1], count=calls.get(k)||0;
      calls.set(k,count+1);
      return parse(JSON.stringify(k===value(3)&&!count?{...verdict('retry'),reason:'行动主体有误'}:verdict()));
    }}});
  assert.equal(result.synthStats.retries,4);
  assert.ok(messages.every(m=>m.length===2));
  const targets=messages.map(pair=>pair.map(m=>Number(m[1].content.match(/目标约 (\d+) 字/)[1])));
  assert.ok(targets[0][1]>targets[0][0] && targets[1][1]<targets[1][0]);
  assert.equal(targets[3][0],targets[3][1]);
  for(const [i,key] of ['太短','太长','照抄','行动主体'].entries())assert.ok(messages[i][1][0].content.includes(key));
  assert.ok(trainingPairIssue(value(8,47),value(1)));
  assert.ok(trainingPairIssue(value(8,175),value(1)));
  assert.equal(result.records.length,4);
});

test('in-flight decisions share one paid result, review concurrency is bounded, failures are resumable',async()=>{
  const orig=globalThis.fetch;
  let live=0,maximum=0,calls=0;
  try{
    const cfg={baseUrl:'https://editor.invalid/v1',apiKey:'offline',model:'deepseek-chat',ready:true};
    globalThis.fetch=async()=>{
      calls++;live++;maximum=Math.max(maximum,live);
      await delay(10);
      live--;
      return Response.json({model:'deepseek-chat',choices:[{finish_reason:'stop',message:{content:JSON.stringify(verdict())}}]});
    };
    const review=makeSceneReviewer({folder:process.env.EDDA_DATA_DIR,cfg,signal:sample.signal});
    await Promise.all([0,0,1,2,3,4,5].map(n=>review.ask('test',{n},JSON.parse)));
    assert.equal(calls,6);assert.equal(maximum,2);
    await review.ask('test',{n:0},JSON.parse);
    assert.equal(calls,6);
  }finally{globalThis.fetch=orig;}
  const rows=[row(0),row(1),row(2),row(3),row(4)];
  const generated=[];
  let fail=true;
  const args={...sample,rows,sourceId:'resume',width:4,complete:async m=>{generated.push(index(m));return draft(index(m));},
    reviewer:{ask:async(s,p,parse)=>{
      if(fail&&p.answer[0][1]===rows[1].text)throw Error('限流');
      return parse(JSON.stringify(verdict()));
    }}};
  await assert.rejects(buildBookSamples(args),/限流/);
  fail=false;
  const again=await buildBookSamples(args);
  assert.deepEqual(generated.sort(),[0,1,2,3,4]);
  assert.equal(again.records.length,5);
});

test('cancel drains started work without new admissions, ordered writes or detached rejections',async()=>{
  const ctrl=new AbortController();
  let count=0,settled=0;
  await assert.rejects(orderedPlots([0,1,2,3,4,5],{width:3,eligible:()=>true,signal:ctrl.signal,
    prepare:async(_,i)=>{count++;await delay(i===1?4:10);if(i===1)ctrl.abort();settled++;},
    commit:()=>assert.fail('wrote aborted item')}),/abort/i);
  assert.equal(count,3);assert.equal(settled,count);
  const slot=limitCalls(1);
  await assert.rejects(slot(()=>Promise.reject(Error('test'))),/test/);
  assert.equal(await slot(()=>42),42);
});

test('worker hub routes only plot requests to batching, correlates IDs and cancels one row',async()=>{
  const ws=new EventEmitter(), sent=[];
  ws.readyState=1;ws.send=s=>sent.push(JSON.parse(s));ws.ping=()=>{};
  const send=msg=>ws.emit('message',Buffer.from(JSON.stringify(msg)));
  workerHub.handleWorkerSocket(ws);
  send({type:'register',workerId:'batch',name:'test-plot-node',role:'infer',engine:'transformers',
    status:'idle',plotBatch:4,plotEngine:'transformers',bootId:'test'});
  const done=(id,t,finishReason='stop')=>{
    send({type:'infer_chunk',requestId:id,content:t});
    send({type:'infer_done',requestId:id,finishReason,plotEngine:'transformers',plotBatch:3});
  };
  try{
    assert.equal(workerHub.plotWindow(),8);
    const c=new AbortController();
    const promises=[0,1,2].map(i=>workerHub.runPlotCompletion({messages:[],signal:i===0?c.signal:null}));
    const list=sent.filter(m=>m.type==='infer_start');
    assert.equal(list.length,3);
    assert.ok(list.every(m=>m.purpose==='sft_plot'&&!m.enableThinking&&!m.dryMultiplier));
    c.abort();
    done(list[2].requestId,'c');done(list[0].requestId,'a');done(list[1].requestId,'b');
    await assert.rejects(promises[0],/中止/);
    assert.deepEqual(await Promise.all(promises.slice(1)),['b','c']);
    assert.ok(sent.some(m=>m.type==='infer_abort'&&m.requestId===list[0].requestId));
    const bad=workerHub.runPlotCompletion({messages:[]});
    done(sent.at(-1).requestId,'{}','length');
    await assert.rejects(bad,/未完整/);
    const plain=workerHub.runCompletionOnce({messages:[]});
    assert.equal(sent.at(-1).purpose,undefined);
    done(sent.at(-1).requestId,'plain');
    assert.equal(await plain,'plain');
    assert.equal(workerHub.activeInferences.size,0);
  }finally{ws.readyState=3;ws.emit('close');}
});

test('one invalid worker response is retried alone and a persistent schema error pauses the book',async()=>{
  const calls=[0,0,0];
  const result=await buildBookSamples({...sample,rows:[row(0),row(1),row(2)],width:4,sourceId:'malformed',
    complete:async m=>{
      const i=index(m);
      calls[i]++;
      if(i===1 && calls[i]===1)return 'partial';
      if(i===1)assert.match(m[0].content,/整数评分/);
      return draft(i);
    }});
  assert.equal(result.synthStats.keptNovelSamples,3);
  assert.deepEqual(calls,[1,2,1]);
  await assert.rejects(buildBookSamples({...sample,rows:[row(0)],sourceId:'all-bad',
    complete:async()=>'{"qualityScore":18}'}),/暂停/);
});

test('concurrent books share the node limit and old workers retain serial mode',async()=>{
  const ws=new EventEmitter(),sent=[];
  ws.readyState=1;ws.send=s=>sent.push(JSON.parse(s));ws.ping=()=>{};
  const send=msg=>ws.emit('message',Buffer.from(JSON.stringify(msg)));
  workerHub.handleWorkerSocket(ws);
  const register={type:'register',workerId:'overlap',name:'overlap',role:'infer',engine:'transformers',status:'idle',bootId:'test'};
  const starts=()=>sent.filter(m=>m.type==='infer_start');
  send({...register,plotBatch:4,plotEngine:'vllm'});
  try {
    assert.equal(workerHub.plotWindow(),16);
    const tasks=Array.from({length:workerHub.plotWindow()},()=>workerHub.runPlotCompletion({messages:[],bulk:true}));
    assert.equal(starts().length,8);
    // Keep the first item busy until every other request has recycled a slot.
    for(const i of [...tasks.keys()].slice(1).concat(0)) {
      const {requestId,purpose,bulk}=starts()[i];
      assert.equal(purpose,'sft_plot');assert.equal(bulk,true);
      send({type:'infer_chunk',requestId,content:String(i)});
      send({type:'infer_done',requestId,finishReason:'stop'});
      await tasks[i];
      await delay(0);
      assert.ok(workerHub.activeInferences.size<=8);
    }
    assert.deepEqual(await Promise.all(tasks),tasks.map((_,i)=>String(i)));
  } finally {ws.readyState=3;ws.emit('close');}
  const old=new EventEmitter();
  old.readyState=1;old.send=ws.send;old.ping=ws.ping;
  workerHub.handleWorkerSocket(old);
  const receive=m=>old.emit('message',Buffer.from(JSON.stringify(m)));
  try {
    receive({...register,workerId:'legacy',name:'legacy'});
    assert.equal(workerHub.plotWindow(),1);
    const task=workerHub.runPlotCompletion({messages:[],bulk:true});
    const {requestId,purpose}=starts().at(-1);
    assert.equal(purpose,undefined);
    receive({type:'infer_chunk',requestId,content:'ok'});
    receive({type:'infer_done',requestId,finishReason:'stop'});
    assert.equal(await task,'ok');
  } finally {old.readyState=3;old.emit('close');}
});

test('a registered worker loading its model accepts plots only once ready, and waits can be cancelled',async()=>{
  const ws=new EventEmitter(),sent=[];
  ws.readyState=1;ws.send=s=>sent.push(JSON.parse(s));ws.ping=()=>{};
  const send=msg=>ws.emit('message',Buffer.from(JSON.stringify(msg)));
  workerHub.handleWorkerSocket(ws);
  send({type:'register',workerId:'warming',name:'warming',role:'infer',engine:'transformers',status:'loading_model',plotBatch:4,bootId:'test'});
  try {
    assert.equal(workerHub.plotWindow(),8);
    const c=new AbortController();
    const aborted=workerHub.runPlotCompletion({messages:[],signal:c.signal});
    c.abort();
    await assert.rejects(aborted,{name:'AbortError'});
    const task=workerHub.runPlotCompletion({messages:[]});
    assert.ok(!sent.some(m=>m.type==='infer_start'));
    send({type:'telemetry',status:'idle'});
    await delay(560);
    const [first,...rest]=sent.filter(m=>m.type==='infer_start');
    assert.ok(first && !rest.length);
    send({type:'infer_chunk',requestId:first.requestId,content:'only once'});
    send({type:'infer_done',requestId:first.requestId,finishReason:'stop'});
    assert.equal(await task,'only once');
  } finally {ws.readyState=3;ws.emit('close');}
});

test('buffered drafts refill while the head waits, with bounded residency and ordered commits',async()=>{
  const rows=Array.from({length:310},(_,i)=>i);
  const started=[],written=[];
  let release,active=0,peak=0;
  const gate=new Promise(resolve=>{release=resolve;});
  const task=orderedPlots(rows,{width:16,buffered:true,eligible:()=>true,signal:new AbortController().signal,
    prepare:async n=>{
      started.push(n);
      peak=Math.max(peak,++active);
      if(!n)await gate;
      else await Promise.resolve();
      active--;
      return n;
    },
    commit:async(n,i,out)=>{assert.equal(n,out);written.push(i);}});
  await new Promise(resolve=>setImmediate(resolve));
  assert.equal(peak,64);
  assert.equal(started.length,192);
  assert.deepEqual(written,[]);
  release();
  await task;
  assert.deepEqual(started,rows);
  assert.deepEqual(written,rows);
});

test('a live producer can refill a stalled window and an abort drains without advancing the cursor',async()=>{
  const rows=[0],started=[];
  const ctrl=new AbortController();
  let release;
  const gate=new Promise(resolve=>{release=resolve;});
  const task=orderedPlots(rows,{width:16,buffered:true,eligible:()=>true,signal:ctrl.signal,
    produce:async wake=>{
      await new Promise(resolve=>setImmediate(resolve));
      rows.push(1,2,3);
      wake();
      await new Promise(resolve=>setImmediate(resolve));
      ctrl.abort();
      rows.push(4,5);
      wake();
      release();
    },
    prepare:async n=>{started.push(n);if(!n)await gate;},
    commit:()=>assert.fail('advanced after abort')});
  await assert.rejects(task,/abort/i);
  assert.deepEqual(started,[0,1,2,3]);
});
