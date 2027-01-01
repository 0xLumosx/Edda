import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {setTimeout as wait} from 'node:timers/promises';
process.env.EDDA_DATA_DIR=fs.mkdtempSync(path.join(os.tmpdir(),'DELETABLE-edda-capacity-'));
const {demandAt,decideCapacity,countDrafts}=await import('../server/sceneCapacity.mjs');
const {reserveCuts}=await import('../server/sceneWindow.mjs');
const {limitCalls}=await import('../server/plotPipeline.mjs');
const {applyOnce,minuteRate}=await import('../scripts/scene_window_check.mjs');
const {previewDrafts}=await import('../server/sceneTraining.mjs');
const {hash,norm}=await import('../server/plotStore.mjs');

test('busy-minute demand uses completed first drafts, excludes degraded and changed connections',()=>{
  const sample=(time,n)=>({time,good:true,signature:'same',cards:[1,2,3].map(id=>({id,n:29,util:92,since:1,completed:n}))});
  const a=sample(0,80),b=sample(60000,124);
  assert.equal(minuteRate(a,b,130),130);
  b.cards[2].util=42;assert.equal(minuteRate(a,b,130),undefined);
  b.cards[2].util=90;b.cards[0].since=2;
  assert.equal(minuteRate(a,b,130),undefined);
  const d=demandAt({rates:[120,120,125,129,135],at:0,until:180*60000,stable:true});
  assert.equal(d.required,27993);
  const decide=n=>decideCapacity({demand:d,books:[{queued:9800,cachedScenes:n}],stable:true});
  assert.equal(decide(18192).sufficient,false);
  assert.equal(decide(18193).sufficient,true);
  assert.equal(demandAt({rates:[130],at:1,until:1000,stable:true}).reliable,false);
});

test('one owner per position, excludes existing, held, partial, repeated, previewed and over-budget drafts',async()=>{
  const rows=Array.from({length:10},(_,index)=>({text:'一段独立的小说正文'.repeat(17)+index+'。',
    bookWork:{index:0},bookSpan:{index},bookScene:{position:'single',sources:[{index,from:0,to:170}]}}));
  rows[2].bookScene.sources[0].index=1;
  rows[3].bookScene.skip='hold';
  rows[4].text=rows[4].text.slice(0,-1);
  rows[8].text=rows[0].text;
  const dir=path.join(process.env.EDDA_DATA_DIR,'preview');
  const input={rows,options:{provider:'worker'},previewDir:dir};
  previewDrafts(dir,rows).write({index:6,offset:0,prose:rows[6].text},{keep:true,plainDraft:'按原稿提炼。',qualityScore:4});
  const queued=new Map([[0,{attempt:0,digest:hash(rows[0].text),offset:0}],[7,{attempt:1}]]);
  const existing=new Set([hash(norm(rows[5].text))]);
  const r=await countDrafts({input,queued,existing,measure:async p=>p!==rows[9].text});
  assert.deepEqual(r,{queued:1,cachedScenes:1,stored:3,duplicates:2,overBudget:1,ineligible:2});
  rows[0].edda={split:'test'};
  await assert.rejects(countDrafts({input,queued,existing}));
});

test('a positive decision is bounded by time, batch stability and evidence',async()=>{
  let activated=0,action;
  const attempt=(now,stable,sufficient)=>applyOnce({at:1000,until:200000,now,stable,
    report:{sufficient},save:r=>{action=r.action;},activate:async()=>{activated++;}});
  await attempt(900,true,true);
  await attempt(1000,false,true);
  await attempt(1000,true,false);
  await attempt(92000,true,true);
  assert.equal(activated,0);assert.equal(action,'continue');
  await attempt(1000,true,true);
  assert.equal(activated,1);assert.equal(action,'reserved');
});

test('let the paid call finish, reserve planning alone, automatically release on deadline or cancellation',async()=>{
  for(const cancel of [false,true]){
    const slot=limitCalls(1);
    const until=Date.now()+(cancel?10000:150);
    const head={schedule:{batchId:'x',independent:true,cutsDuringBreaks:true,reviewBreaks:[[Date.now()-1,until]]},
      controller:new AbortController()};
    const events=[];
    const entries=()=>[head];
    const params={entries,slot,until,batch:'x',onHold:()=>events.push('held'),onRelease:()=>events.push('release')};
    assert.equal(await reserveCuts({...params,batch:'other'}),false);
    const first=slot(async()=>{await wait(10);events.push('receipt');});
    const hold=reserveCuts(params);
    const later=slot(()=>events.push('next'));
    await first;
    await wait(10);
    events.push('gpu');
    assert.deepEqual(events,['receipt','held','gpu']);
    if(cancel)head.controller.abort();
    await Promise.all([hold,later]);
    assert.deepEqual(events,['receipt','held','gpu','release','next']);
    assert.equal(await reserveCuts(params),false);
  }
});
