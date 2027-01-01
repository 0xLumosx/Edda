import test from 'node:test';
import assert from 'node:assert/strict';
import {setTimeout as delay} from 'node:timers/promises';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {reviewPhase,runReviewSchedule} from '../server/reviewSchedule.mjs';

test('Beijing schedule uses absolute endpoints, including restarts and the next day',()=>{
  const at=hour=>Date.parse('2026-12-31T'+String(hour).padStart(2,'0')+':00:00+08:00');
  const windows=[[at(9),at(12)],[at(14),at(18)]];
  for(const [hour,paused] of [[8,false],[9,true],[11,true],[12,false],[13,false],[14,true],[17,true],[18,false]]) {
    assert.equal(reviewPhase(windows,at(hour)).draftOnly,paused);
  }
  for(const hour of [9,12,14,18])
    assert.notEqual(reviewPhase(windows,at(hour)-1).draftOnly,reviewPhase(windows,at(hour)).draftOnly);
  assert.deepEqual(reviewPhase(windows,at(9)+86400000),{draftOnly:false});
});

test('both review pauses drain their own calls, keep the parent alive, and resume automatically',async()=>{
  const t=Date.now(),ctrl=new AbortController(),steps=[];
  await runReviewSchedule([[t+70,t+140],[t+210,t+280]],ctrl.signal,async(signal,deadline)=>{
    steps.push('review');
    if(deadline)await delay(2000,undefined,{signal});
  },async signal=>{
    steps.push('draft');
    if(steps.length===2)await delay(2000,undefined,{signal});
  });
  assert.deepEqual(steps,['review','draft','review','draft','review']);
  assert.equal(ctrl.signal.aborted,false);
});

test('stopping a GPU-only window never wakes the paid stage',async()=>{
  const ctrl=new AbortController();
  await assert.rejects(runReviewSchedule([[0,Date.now()+10000]],ctrl.signal,
    ()=>assert.fail('paid call'),async()=>ctrl.abort()),/abort/i);
});

test('partly planned head replays only cached stable rows without a paid request',async()=>{
  const folder=fs.mkdtempSync(path.join(os.tmpdir(),'DELETABLE-edda-prefix-'));
  process.env.EDDA_DATA_DIR=folder;
  const {makeSceneReviewer,planBookScenes,sceneInput}=await import('../server/scenePlanner.mjs');
  const cfg={ready:true,baseUrl:'https://test.invalid/v1',model:'deepseek-chat',apiKey:'offline'};
  const signal=new AbortController().signal;
  const retained=Array.from({length:3},(_,i)=>({chapterStart:true,bookWork:{index:0},text:'测试样本'+i+'。'}));
  const rows=sceneInput(retained).cleaned,original=globalThis.fetch;
  let calls=0;
  try {
    globalThis.fetch=async()=>{
      calls++;
      if(calls>2)return new Response('',{status:429});
      const segments=[{end:1,position:'single',reason:'测试'}];
      return Response.json({model:cfg.model,choices:[{finish_reason:'stop',message:{content:JSON.stringify({segments})}}]});
    };
    const run=(cacheOnly,output)=>planBookScenes({rows,retained,reviewer:makeSceneReviewer({folder,cfg,signal,cacheOnly}),
      onRows:batch=>output.push(...batch)});
    await assert.rejects(run(false,[]),/429/);
    const prefix=[];
    await assert.rejects(run(true,prefix),err=>err.code==='SCENE_CACHE_MISS');
    assert.equal(calls,3);
    assert.deepEqual(prefix.map(r=>r.text),[retained[0].text]);
  } finally {globalThis.fetch=original;}
});

test('a request waiting on both GPUs cannot start past the review boundary or after cancellation',async()=>{
  const {requestReviewJson}=await import('../server/deepseekReview.mjs');
  const ctrl=new AbortController();
  const cfg={ready:true,baseUrl:'https://test.invalid/v1',model:'deepseek-chat',reviewUntil:Date.now()+5000,
    waitForNode:async()=>{cfg.reviewUntil=Date.now();}};
  const old=globalThis.fetch;
  let calls=0;
  try {
    globalThis.fetch=async()=>{calls++;throw Error('unexpected review');};
    await assert.rejects(requestReviewJson(cfg,'audit',{},ctrl.signal),/暂停时段/);
    cfg.waitForNode=async()=>ctrl.abort();
    await assert.rejects(requestReviewJson(cfg,'audit',{},ctrl.signal),/abort/i);
    assert.equal(calls,0);
  } finally {globalThis.fetch=old;}
});

test('temporary errors use offline draft time and restart only outside review breaks',async()=>{
  const ctrl=new AbortController(),step=[],start=Date.now();
  const stop=start+80,resume=start+180;
  const err=Object.assign(Error('offline'),{code:'REVIEW_TRANSPORT'});
  await runReviewSchedule([[stop,resume]],ctrl.signal,async()=>{
    step.push('review');
    if(step.length===1)throw err;
    assert.ok(Date.now()>=resume);
  },async(s,t,recovering)=>{
    assert.equal(s.aborted,false);
    step.push(recovering?'outage':'break');
  },[120]);
  assert.deepEqual(step,['review','outage','break','review']);
});

test('permanent errors, explicit stops and exhausted attempts do not cause a paid retry loop',async()=>{
  const transient=Object.assign(Error('offline'),{code:'REVIEW_TRANSPORT'});
  let calls=0,final=0;
  await assert.rejects(runReviewSchedule([],new AbortController().signal,
    async()=>{calls++;throw transient;},async(_,until)=>{if(!until)final++;},[15,30]),/offline/);
  assert.equal(calls,3);
  assert.equal(final,1);
  for(const err of [Error('invalid decision'),Error('credential changed')]){
    await assert.rejects(runReviewSchedule([],new AbortController().signal,
      async()=>{throw err;},()=>assert.fail('unexpected recovery'),[20]),err);
  }
  const ctrl=new AbortController();
  await assert.rejects(runReviewSchedule([],ctrl.signal,async()=>{throw transient;},
    async()=>ctrl.abort(),[50]),/abort/i);
});

test('only transport errors and selected HTTP statuses permit scheduled fallback',async()=>{
  const {requestReviewJson}=await import('../server/deepseekReview.mjs');
  const cfg={ready:true,baseUrl:'https://test.invalid/v1',model:'deepseek-chat',apiKey:'offline'};
  const original=globalThis.fetch;
  try {
    for(const [reply,expected] of [[()=>{throw Error('network');},true],[()=>new Response('{'),true],
      [()=>new Response('',{status:503}),true],[()=>new Response('',{status:429,headers:{'Retry-After':'5'}}),true],
      [()=>new Response('',{status:401}),false],[()=>new Response('',{status:403}),false],
      [()=>Response.json({model:'wrong'}),false],[()=>new Response('',{status:429,headers:{'Retry-After':'1800'}}),false]]) {
      globalThis.fetch=reply;
      await assert.rejects(requestReviewJson(cfg,'test',{},new AbortController().signal),e=>
        (e.code==='REVIEW_TRANSPORT')===expected);
    }
  } finally {globalThis.fetch=original;}
});

test('review failures separate HTTP, network, incomplete body and JSON without logging private text',async()=>{
  const {requestReviewJson}=await import('../server/deepseekReview.mjs');
  const original=globalThis.fetch,warn=console.warn,events=[];
  const secret='sensitive-text-never-log';
  const cfg={ready:true,baseUrl:'https://test.invalid/v1',model:'deepseek-chat',apiKey:secret};
  try {
    console.warn=(...args)=>events.push(args);
    for(const [reply,phase,status,code] of [
      [()=>{throw Error(secret,{cause:{code:'ECONNRESET'}});},'request',undefined,'ECONNRESET'],
      [()=>new Response(secret,{status:503}),'http',503],
      [()=>({ok:true,status:200,json:()=>{throw Object.assign(Error(secret),{code:secret});}}),'body',200],
      [()=>new Response(secret),'json',200],
    ]) {
      globalThis.fetch=reply;
      await assert.rejects(requestReviewJson(cfg,secret,{task:'plot_alignment',text:secret},
        new AbortController().signal),e=>e.code==='REVIEW_TRANSPORT'&&!e.message.includes(secret));
      assert.doesNotMatch(JSON.stringify(events),new RegExp(secret));
      const event=JSON.parse(events.at(-1)[1]);
      assert.deepEqual([event.phase,event.status,event.code,event.task],[phase,status,code,'plot_alignment']);
      assert.ok(event.elapsedMs>=0);
    }
    assert.equal(events.length,4);
  } finally {globalThis.fetch=original;console.warn=warn;}
});

test('peak schedule permits only the scene endpoint including on retry',async()=>{
  const {requestReviewJson}=await import('../server/deepseekReview.mjs');
  const cfg={ready:true,baseUrl:'https://test.invalid/v1',model:'deepseek-chat',cutsOnly:true};
  const f=globalThis.fetch;let calls=0;
  try {
    globalThis.fetch=async()=>{calls++;return Response.json({model:cfg.model,
      choices:[{finish_reason:'stop',message:{content:'ok'}}]});};
    const signal=new AbortController().signal;
    for(const body of [{task:'plot_alignment',forceCut:true},{task:'plot_alignment'},{excerpts:[]},{task:'works'},'draft'])
      await assert.rejects(requestReviewJson(cfg,'test',body,signal),/仅允许/);
    await requestReviewJson(cfg,'test',{task:'scene_boundaries',sentences:[[1,'甲。']]},signal);
    assert.equal(calls,1);
  } finally {globalThis.fetch=f;}
});
