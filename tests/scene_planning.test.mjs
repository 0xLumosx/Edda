import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
process.env.EDDA_DATA_DIR=fs.mkdtempSync(path.join(os.tmpdir(),'DELETABLE-scene-plan-'));
const {sceneInput,sceneScope,planBookScenes,validateSegments,recoverText,
  makeSceneReviewer,sentenceUnits}=await import('../server/scenePlanner.mjs');
const {pairedDecision,alignPieces,buildBookSamples,renderApprovedSamples,trainingPairIssue}=await import('../server/sceneTraining.mjs');
const {getPlot}=await import('../server/plotStore.mjs');
const {sectionRows}=await import('../server/anthology.mjs');
const {reviewChannel,requestReviewJson}=await import('../server/deepseekReview.mjs');
const {buildStyleRewriteMessages}=await import('../src/lib/writingFlow.ts');
const prose=(start,len=170)=>Array.from({length:len},(_,i)=>String.fromCodePoint(start+i)).join('')+'。';
const A=prose(0x5700),B=prose(0x5b00),C=prose(0x6300),D=prose(0x6900);
const a=prose(0x7400,80),b=prose(0x7600,80),c=prose(0x7800,80);
const source=(text,index=0,other={})=>({text,bookWork:{index,name:'样本'+index},...other});
const decision=(verdict='accept',answerEnd=0,draftEnd=0,newScene=false)=>({verdict,reason:'核对',answerEnd,draftEnd,newScene});
const pack=segments=>JSON.stringify({segments:segments.map(([end,position])=>({end,position,reason:'对照正文'}))});
const signal=new AbortController().signal;
const opts={minQualityScore:3,provider:'worker'};
const mockBudget=(cutoffLen=1800)=>({config:{cutoffLen},measure:async m=>({cutoffLen,tokens:Math.round(JSON.stringify(m).length)})});
const draft=plainDraft=>JSON.stringify({keep:true,qualityScore:4,plainDraft,narrativePov:'第三人称'});

test('a model supplies ordered sentence identifiers, never replacement text or offsets',()=>{
  const good={end:3,position:'single',reason:'收尾'};
  for(const sequence of [[],[{...good,end:0}],[{...good,end:4}],[{...good,end:'3'}],
    [{...good,end:2}],[good,good],[{...good,text:'润色'}],[{...good,position:'last'}]]) {
    assert.throws(()=>validateSegments(JSON.stringify({segments:sequence}),3),/场景标注/);
  }
  assert.equal(validateSegments(pack([[1,'opening'],[2,'middle'],[3,'ending']]),3)[2].from,2);
  assert.throws(()=>validateSegments('{"segments":[]',3));
  for(const d of [decision('accept',1),decision('split',0,1),decision('split',1,2),decision('split',2,1),
    {...decision(),answer:'新增'},decision('hold',0,0,true),{...decision(),verdict:'approve'}]) {
    assert.throws(()=>pairedDecision(JSON.stringify(d),[A,B],[a,b]),/剧情核对/);
  }
  const y=A+'\n\n'+B;
  const pair=alignPieces(y,a+'\n'+b,decision('split',1,1,true));
  assert.deepEqual(pair,[{answer:A,draft:a,offset:0},{answer:B,draft:b,offset:A.length+2}]);
  assert.equal(alignPieces(y,'太短。'+b,decision('split',1,1)),null);
  assert.ok(trainingPairIssue(a+'耗时五秒。',A+'耗时八秒。'));
  assert.ok(trainingPairIssue(A.slice(0,77),A));
});

test('title, adjacent overlap and residual OCR placeholder are limited to the affected span',()=>{
  const {cleaned,removed}=sceneInput([source('第一章 场景\n'+A+B),source(B+C+'坏\uE3AA字。'+D)]);
  assert.deepEqual(cleaned.map(r=>r.text),[A+B,C,D]);
  assert.deepEqual(cleaned.map(r=>r.gapBefore),[true,false,true]);
  assert.equal(removed.length,3);
  const {rows}=sectionRows([A,'***',B],[{line:1,name:'一部'}]);
  assert.equal(sceneScope(sceneInput(rows).cleaned).batches,2);
  assert.equal(sentenceUnits('😀前话。”\n后话。')[1].from,'😀前话。”\n'.length);
});

test('plans read neighbouring text from the same contiguous source only and recover every span',async()=>{
  const retained=[source('第一章 场景\n'+A+B),source(C),source(D,0,{gapBefore:true}),source(a+b,1)];
  const {cleaned:rows}=sceneInput(retained);
  const seen=[];
  const reviewer={ask:async(_,p,parse)=>{
    seen.push(p);
    return parse(seen.length===1?pack([[1,'opening'],[2,'middle'],[3,'ending']]):pack([[p.sentences.length,'middle']]));
  }};
  const result=await planBookScenes({rows,retained,reviewer});
  assert.equal(seen.length,3);
  assert.ok(seen.every(p=>!p.before&&!p.after));
  assert.ok(!JSON.stringify(seen[0]).includes(D));
  assert.deepEqual(result.map(x=>x.bookScene.position),['opening','middle','ending','single','single']);
  assert.deepEqual(result.map(x=>x.gapBefore),[true,false,false,true,true]);
  for(const r of result)assert.equal(r.text,recoverText(retained,r.bookScene.sources));
  await assert.rejects(planBookScenes({retained,rows:[{...rows[0],edda:{split:'test'}}],reviewer}),/测试作品/);
  assert.equal(seen.length,3);
  const dirty=[source(A+B+C)];
  const hold=await planBookScenes({rows:sceneInput(dirty).cleaned,retained:dirty,reviewer:{
    ask:async(_,p,parse)=>parse(pack([[1,'opening'],[2,'hold'],[3,'ending']]))}});
  assert.ok(hold.every(r=>r.gapBefore));
  assert.ok(hold[1].bookScene.skip);
});

test('approved outlines survive retries, changed budgets and changes of the extraction provider',async()=>{
  const rows=[source(A+B,0,{bookScene:{position:'single'}})];
  let extracts=0,checks=0;
  const audit=[];
  const spec={rows,sourceId:'new',options:opts,budget:mockBudget(),signal,audit,
    complete:async()=>{extracts++;return draft(a+b);},
    reviewer:{ask:async(_,payload,parse)=>{
      assert.equal(payload.task,'plot_alignment');
      if (++checks===1)throw Error('模拟接口中断');
      return parse(JSON.stringify(decision('split',1,1)));
    }}};
  await assert.rejects(buildBookSamples(spec),/接口中断/);
  const first=await buildBookSamples(spec);
  assert.equal(extracts,1);assert.equal(checks,2);
  assert.equal(first.synthStats.splitCount,1);
  assert.deepEqual(first.records.map(r=>r.sftBudget.position),['opening','ending']);
  for (const [i,r] of first.records.entries()) {
    const item=getPlot(r.sftBudget.plotId);
    assert.equal(item.source.prose,[A,B][i]);
    assert.equal(item.fields.plainDraft,[a,b][i]);
    assert.deepEqual(r.messages.slice(0,2),buildStyleRewriteMessages({plainDraft:[a,b][i],prevStyledTail:i?A.slice(-160):'',
      sceneEnd:!!i,narrativePov:'第三人称',targetChars:[A,B][i].length}));
  }
  const rerender={rows,sourceId:spec.sourceId,items:audit.slice(),count:2,options:opts,budget:mockBudget(2560)};
  const rebuilt=await renderApprovedSamples(rerender);
  assert.deepEqual(rebuilt.records.map(r=>r.messages),first.records.map(r=>r.messages));
  const accepted=rerender.items.filter(i=>i.kind==='accepted');
  await assert.rejects(renderApprovedSamples({...rerender,items:[accepted[0],{kind:'skip'},accepted[1]]}),/缺口/);
  await assert.rejects(renderApprovedSamples({...rerender,rows:[{...rows[0],text:'换'+rows[0].text.slice(1)}]}),/对齐/);
  await assert.rejects(renderApprovedSamples({...rerender,sourceId:'another-work'}),/对齐/);
  await assert.rejects(renderApprovedSamples({...rerender,count:3}),/条数/);
  const second=await buildBookSamples({...spec,options:{...opts,provider:'editor_api'},budget:mockBudget(2560)});
  assert.equal(extracts,1);assert.equal(checks,2);
  assert.deepEqual(first.records.map(r=>r.messages),second.records.map(r=>r.messages));
  assert.deepEqual(first.records.map(r=>r.sftBudget.plotId),second.records.map(r=>r.sftBudget.plotId));
  assert.ok(second.records.every(r=>r.sftBudget.cutoffLen===2560));
});

test('a forced split uses paired sentence offsets, a cross-scene cut resets the tail, and no half answer is padded',async()=>{
  const budget={config:{cutoffLen:660},measure:async m=>({cutoffLen:660,tokens:m.length===2?350:m.at(-1).content.length*2})};
  const rows=[source(A+B,0,{bookScene:{position:'single'}})];
  const spec={rows,sourceId:'tight',options:opts,budget,signal,complete:async()=>draft(a+b),
    reviewer:{ask:async(_,p,parse)=>parse(JSON.stringify(p.forceCut?decision('split',1,1,true):decision()))}};
  const r=await buildBookSamples(spec);
  assert.deepEqual(r.records.map(x=>x.messages[2].content),[A,B]);
  assert.ok(r.records.every(x=>!x.messages[1].content.includes('上一段')&&x.sftBudget.tokens<=660&&x.sftBudget.position==='single'));
  const neverFits={config:{cutoffLen:256},measure:async()=>({tokens:300,cutoffLen:256})};
  await assert.rejects(buildBookSamples({...spec,rows:[source(A,0,{bookScene:{position:'single'}})],
    sourceId:'tiny',budget:neverFits}),/预算|超出/);
});

test('stale or malformed reviews cannot be charged against a completed cache entry',async()=>{
  const orig=globalThis.fetch;
  const cfg={baseUrl:'https://editor.invalid/v1',apiKey:'dummy',model:'deepseek-chat',ready:true};
  const folder=process.env.EDDA_DATA_DIR;
  let calls=0;
  const reply=(model,content)=>Response.json({model,choices:[{finish_reason:'stop',message:{content}}]});
  try {
    const run=()=>makeSceneReviewer({cfg,folder,signal}).ask('check',{task:'scene_boundaries'},r=>validateSegments(r,1));
    globalThis.fetch=async()=>{calls++;return reply(cfg.model,calls===1?'{}':pack([[1,'single']]))};
    await assert.rejects(run(),/场景标注/);
    assert.deepEqual(await run(),await run());
    assert.equal(calls,2);
    globalThis.fetch=async()=>reply('deepseek-flash','{}');
    await assert.rejects(requestReviewJson(cfg,'校验',{},signal),/模型/);
    const official={...cfg,baseUrl:'https://api.deepseek.com/v1'};
    assert.equal(reviewChannel(official).canonical,'deepseek-flash');
    assert.equal(await requestReviewJson(official,'校验',{},signal),'{}');
    globalThis.fetch=async()=>reply(undefined,'{}');
    await assert.rejects(requestReviewJson(cfg,'校验',{},signal),/模型/);
    globalThis.fetch=async()=>reply('deepseek-other','{}');
    await assert.rejects(requestReviewJson(official,'校验',{},signal),/模型/);
  } finally{globalThis.fetch=orig;}
});

test('format failures retry once then bisect by sentence; cached routing and accepted siblings survive 429',async()=>{
  const cfg={baseUrl:'https://editor.invalid/v1',apiKey:'dummy',model:'deepseek-chat',ready:true};
  const folder=process.env.EDDA_DATA_DIR;
  const retained=[source(A+B+C+D)];
  const rows=sceneInput(retained).cleaned;
  const request=()=>makeSceneReviewer({cfg,folder,signal});
  const plan=reviewer=>planBookScenes({rows,retained,reviewer});
  const orig=globalThis.fetch;
  let blocked=true;
  const sizes=[];
  try {
    globalThis.fetch=async(_,opts)=>{
      const body=JSON.parse(opts.body);
      const p=JSON.parse(body.messages[1].content),n=p.sentences.length;
      sizes.push(n);
      if(sizes.length===2) assert.match(body.messages[0].content,/只覆盖到第 3 句/);
      if(n===2 && p.before && blocked){blocked=false;return new Response('',{status:429});}
      if(n===2) {
        assert.deepEqual(p.sentences.map(([i])=>i),[1,2]);
        if(p.before) assert.ok(p.before.endsWith(B)); else assert.ok(p.after.startsWith(C));
      }
      const content=pack([[n===4?3:2,p.before?'ending':'opening']]);
      return Response.json({model:cfg.model,choices:[{finish_reason:'stop',message:{content}}]});
    };
    const one=request();
    await assert.rejects(plan(one),/第 1\/1 批（原批第 3～4 句）.*429/);
    assert.equal(one.stats.formatRetries,1);
    assert.equal(one.stats.splitBatches,1);
    const two=request();
    const result=await plan(two);
    assert.deepEqual(sizes,[4,4,2,2,2]);
    assert.equal(two.stats.cached,1);
    assert.deepEqual(result.map(r=>r.text),[A+B,C+D]);
    assert.deepEqual(result.map(r=>r.bookScene.position),['opening','ending']);
    assert.deepEqual(await plan(request()),result);
    assert.equal(sizes.length,5);
  }finally{globalThis.fetch=orig;}
});

test('terminal failure names original sentence range and cannot skip a sentence or trust a rewrite',async()=>{
  const retained=[source(A+B+C+D)];
  const rows=sceneInput(retained).cleaned;
  let calls=0;
  await assert.rejects(planBookScenes({rows,retained,reviewer:{
    ask:async(_,p,parse)=>{calls++;return parse(pack([[p.sentences.length+1,'single']]));},
  }}),/原批第 1～1 句.*结束于第 2 句.*断点/);
  assert.equal(calls,6);
  let n=0;
  const fresh=await planBookScenes({rows,retained,reviewer:{
    ask:async(_,p,parse)=>parse(n++?pack([[4,'single']]):'{"segments":[{"end":4,"position":"single","reason":"对照","text":"改写"}]}'),
  }});
  assert.equal(n,2);
  assert.equal(fresh[0].text,A+B+C+D);
});

test('reused plots bind to the new CPT and re-check alignment only when the ending changes',async()=>{
  let calls=0,checks=0;
  const rows=[source(A,0,{bookScene:{position:'single'}})];
  const spec={rows,sourceId:'original-source',options:opts,budget:mockBudget(),signal,
    complete:async()=>{calls++;return draft(a);},
    reviewer:{ask:async(_,p,parse)=>{checks++;return parse(JSON.stringify(decision()));}}};
  const first=await buildBookSamples(spec);
  const moved=await buildBookSamples({...spec,sourceId:'revision',legacyIds:['other','original-source']});
  const p=getPlot(moved.records[0].sftBudget.plotId);
  assert.equal(calls,1);assert.equal(checks,1);
  assert.equal(p.source.id,'revision');
  assert.equal(p.origin.reusedPlotId,first.records[0].sftBudget.plotId);
  const changed=[source(A,0,{bookScene:{position:'opening'}})];
  await buildBookSamples({...spec,rows:changed,sourceId:'revision-2',legacyIds:['revision']});
  assert.equal(calls,1);assert.equal(checks,2);
});

test('a split must account for every source character, with one corresponding record per accepted span',async()=>{
  const {verifyCoverage}=await import('../server/sceneTraining.mjs');
  const rows=[source(A+'\n'+B),source(C)];
  const left={index:0,offset:0,chars:A.length,kind:'accepted',plotId:'a'};
  const right={index:0,offset:A.length+1,chars:B.length,kind:'low',reason:'too short'};
  const last={index:1,offset:0,chars:C.length,kind:'accepted',plotId:'c'};
  const audit=[left,right,last];
  const records=[A,C].map((content,i)=>({sftBudget:{plotId:i?'c':'a'},messages:[{role:'assistant',content}]}));
  assert.deepEqual(verifyCoverage(rows,audit,records),{sourceRows:2,accepted:2,excluded:1});
  for(const bad of [[left,last],[right,last],[left,left,last],[left,right],
    [left,{...right,offset:A.length-1},last],[left,{...right,reason:''},last],[left,right,last,last]]) {
    assert.throws(()=>verifyCoverage(rows,bad,records),/未发布/);
  }
  assert.throws(()=>verifyCoverage(rows,audit,[...records].reverse()),/未发布/);
  assert.throws(()=>verifyCoverage(rows,audit,records.slice(1)),/未发布/);
  assert.throws(()=>verifyCoverage([source(A+'漏'+B),source(C)],audit,records),/未发布/);
});

test('a stale review count cannot conceal a missing ID, duplicate or original-location mismatch',async()=>{
  const {reviewedIds}=await import('../server/deepseekReview.mjs');
  const rows=[source('借位，兵蚁。')];
  const edits=[{id:'a',index:0,offset:0,before:'借',after:'进'},{id:'b',index:0,offset:3,before:'兵',after:'蚂'}];
  const [x,y]=edits.map(e=>({...e,decision:'keep',reason:'专名'}));
  assert.deepEqual([...reviewedIds(rows,edits,[y])],['b']);
  for(const results of [[x,x],[x,{...y,id:'c'}],[x,{...y,offset:1}],[x,{...y,decision:'unknown'}]]) {
    assert.throws(()=>reviewedIds(rows,edits,results),/复核断点/);
  }
  assert.throws(()=>reviewedIds([source('借位，蚂蚁。')],edits,[x,y]),/复核断点/);
});

test('non-contiguous child scene IDs never reach the stream even for repeated identical sentences',async()=>{
  const retained=[source(A+A)],rows=sceneInput(retained).cleaned;
  const unit={position:'single',reason:'核定',from:0,end:1};
  for(const list of [[unit],[unit,unit],[{...unit,from:1,end:2}]]) {
    const reviewer={ask:async()=>list};
    await assert.rejects(planBookScenes({rows,retained,reviewer,onRows:()=>assert.fail('emitted invalid batch')}),/句序|未覆盖/);
  }
});
