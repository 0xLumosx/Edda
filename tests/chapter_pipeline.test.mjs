import { trainingProbe } from '../src/lib/trainingProbe.ts';
import test from 'node:test';
import assert from 'node:assert/strict';
import { inspectProse, proseChars } from '../src/lib/proseQuality.ts';
import { remainingBudget, runChapter } from '../src/lib/chapterFlow.ts';
import { recommendBeatCount } from '../src/lib/writingFlow.ts';
import { buildWorkCorpus } from '../server/workCorpus.mjs';

const coldLake = '凌晨三点的冷湖深空测控站，雷达天线在夜色中微微转动，发出轻微的嗡鸣。陈默盯着面前的频谱瀑布图，雷达发射的脉冲信号已消失在深空，他盯着屏幕，直到回波的信号以两百秒的间隔准时返回，但瀑布图上的信号却与预期不同。他仔细辨认着瀑布图中信号的走势，发现回波信号的伪随机编码被精确倒序重发了一遍，就象是有人在空谷中喊出一段话，又在回音中倒着重复一遍。陈默反复核对原子钟和在轨目标数据库，确认没有设备漂移和人造飞行器干扰后，决定封存原始数据并立刻上报北京。他拿起电话，拨通了林启的号码，林启很快赶到值班室，两人核对数据后，林启看了看陈默，沉声说：“立刻上报北京，封存数据。”陈默点点头，拿起电话，拨通了北京的电话，林启拿起话筒，说：“这里是冷湖深空测控站，我们发现了一个异常现象。”陈默放下电话，说：“北京已接到电话，正在处理。”林启点点头，说：“我们要尽快找到问题的根源，这可能是一个重大的发现。”陈默点点头，说：“我们会尽快找到问题的根源，这可能是一个重大的发现。”';
test('Step 40 dialogue echo and omitted facts', () => {
  const q = inspectProse('三千万公里，预计两百秒，晚到十四秒', coldLake);
  assert.equal(q.repeat,20);
  assert.equal(q.dialogue,96);
  assert.deepEqual(q.missing,['三千万公里','十四秒']);
  assert.equal(q.alerts.length,2);
  assert.deepEqual(inspectProse('三千万公里，预计两百秒，晚到十四秒','3000万千米，200秒后又等了14秒。').missing,[]);
  assert.ok(inspectProse('',coldLake.slice(-80),coldLake).seam >= 24);
});

function letters(index,n) {
  return Array.from({length:n},(_,i) => String.fromCodePoint(0x5400+index+i)).join('');
}
function harness(target) {
  let n = 0, scenes = 0, saves = 0;
  const count = recommendBeatCount(target);
  const controller = new AbortController();
  const job = {
    target, signal:controller.signal, prompt:'第三人称，林启在核对之后决定封存。', existing:'', previous:'',
    multi:true,short:false,chapter:'冷湖',title:'回波',memory:'',style:'',
    edit:async (msgs,temp) => {
      if (temp===0.12) return '{"changes":[]}';
      if (temp===0.09) return '{"issues":[],"resolved":[]}';
      if (temp===0.2) return JSON.stringify({beats:Array.from({length:count},(_,i)=>({
        summary:'林启仔细核对原始接收记录与时钟读数' + i, endHook:'停在本幕动作完成时',
      }))});
      if (temp===0.1) return JSON.stringify({state:'现场记录' + (++scenes), issues:[]});
      if (scenes) assert.ok(msgs[0].content.includes('现场记录'+scenes));
      return target < 1000 ? '林启核对记录，然后封存。' : letters(12000,349)+'。\n\n'+letters(12400,349)+'。';
    },
    write:async (msgs,max,delta) => {
      const planned = Number(msgs[0].content.match(/当前段约 (\d+) 字/)[1]);
      const content = letters(n,planned-1)+'。';
      n+=planned;
      delta(content);
      return {content,finishReason:'stop'};
    },
    publish:(prose,trace,save)=>{ if (save) saves++; },
    progress:()=>{},
  };
  return {job,controller,saves:()=>saves};
}
test('fixed probe matches the first writing request, including previous tail and finish boundary', async()=>{
  const {job} = harness(450);
  const previous = letters(300,200);
  job.existing = previous;
  job.style = '硬科幻';
  const captured = [];
  const write = job.write;
  job.write = async (messages,maxTokens,delta)=>{
    captured.push({messages,maxTokens});
    return write(messages,maxTokens,delta);
  };
  await runChapter(job);
  const samplePrompt = '林启核对记录，然后封存。';
  const cfg = {trainMethod:'sft_lora',samplePrompt,probeStyle:job.style,probeTail:previous};
  const preview = [{sftBudget:{task:'replay'}},{sftBudget:{task:'rewrite'}}];
  const probe = trainingProbe(cfg,preview,false);
  assert.equal(probe.mode,'rewrite');
  assert.deepEqual(probe.request,captured[0]);
  const old = trainingProbe({trainMethod:'sft_lora',probeStyle:job.style,
    samplePrompt:'请将本段改写为约450字。\n'+captured[0].messages[1].content},[],false);
  assert.deepEqual(old.request,captured[0]);
  const mid = trainingProbe({...cfg,probeMode:'rewrite',probeTarget:820,probePov:'第一人称',probeSceneEnd:false},[],false);
  assert.match(mid.request.messages[0].content,/第一人称[\s\S]*820 字。不要替下一段收尾。/);
  assert.equal(mid.request.maxTokens,1470);
  assert.equal(trainingProbe({...cfg,probeMode:'creative'},preview,false).mode,'creative');
  assert.equal(trainingProbe({...cfg,trainMethod:'cpt_lora'},preview,true).mode,'legacy');
  assert.equal(trainingProbe({...cfg,trainMethod:'full_ft',trainMode:'auto'},preview,true).mode,'legacy');
  assert.equal(trainingProbe({...cfg,samplePrompt:'【剧情细纲】夜色'},preview,false).mode,'legacy');
  assert.ok(trainingProbe({...cfg,samplePrompt:'【待改写初稿】'},preview,false).error);
});

for (const target of [4000,5000,6000,8000]) {
  test('plan and rewrite a '+target+' character chapter with continuity state',async()=>{
    const {job,saves} = harness(target);
    const r = await runChapter(job);
    assert.equal(r.sceneReports.length,({4000:4,5000:4,6000:5,8000:7})[target]);
    assert.ok(Math.abs(target-proseChars(r.text))<=2);
    assert.equal(saves(),r.sceneReports.length*3);
    assert.deepEqual(r.warnings,[]);
    assert.equal(r.stopped,'');
    assert.equal(remainingBudget(Array(4).fill({targetChars:1500}),1,6000,1350),1550);
  });
}
test('unmatched numbers remain flagged even if editor overlooks them',async()=>{
  const {job} = harness(430);
  job.prompt='雷达回波晚了十四秒。';
  assert.ok((await runChapter(job)).warnings.some(w=>w.includes('十四秒')));
});
test('retry a repeated ending once, keep a clean alternative',async()=>{
  const {job} = harness(430);
  const write = job.write;
  let n = 0;
  job.write = (...args)=> ++n===1 ? {content:coldLake,finishReason:'stop'} : write(...args);
  const r = await runChapter(job);
  assert.equal(n,2);
  assert.equal(r.warnings.length,0);
  assert.ok(!r.text.includes('点点头'));
});
test('editor targets the wrong actor, verifies the revision and does not write another scene',async()=>{
  const {job} = harness(430);
  const edit = job.edit;
  let checks = 0;
  job.edit = (msgs,temp) => temp===0.1 && checks++===0 ?
    JSON.stringify({state:'陈默决定封存',issues:['应由林启决定封存'],fixIndex:1}) : edit(msgs,temp);
  const r = await runChapter(job);
  assert.equal(r.sceneReports[0].attempts,2);
  assert.equal(checks,2);
  assert.equal(r.warnings.length,0);
  assert.match(r.trace,/已修订/);
});
test('invalid review remains visible and no partial stream advances the story', async()=>{
  const {job} = harness(6000);
  job.write = async()=>({content:'电波忽然',finishReason:'incomplete'});
  const r = await runChapter(job);
  assert.equal(r.stopped,'incomplete');
  assert.equal(r.text,'电波忽然');
  const h = harness(430);
  h.job.edit = async()=> '缺少状态';
  assert.ok((await runChapter(h.job)).warnings.length);
  h.controller.abort();
  await assert.rejects(runChapter(h.job),{name:'AbortError'});
});
export function fixtures() {
  return Array.from({length:4},(_,id) => ({
    id:String(id),name:'作品'+id,format:'text_cpt',rows:Array.from({length:7},(_,i)=>({
      text:Array.from({length:20},(_,j)=>letters(id*3000+i*400+j*20,19)+'。').join(''),
      chapterStart:i===0 || i===4,
    })),
  }));
}
test('a book review gap cuts packed and long-context histories even after grouping',()=>{
  const inputs=fixtures();
  for (const book of inputs) {
    book.rows[5].gapBefore=true;
    book.rows[5].chapterStart=true;
  }
  const {buckets}=buildWorkCorpus(inputs);
  const grouped=Map.groupBy(buckets.cpt,r=>r.edda.work);
  assert.equal(grouped.size,3);
  for (const rows of grouped.values()) {
    assert.deepEqual(rows.flatMap((r,i)=>r.gapBefore?[i]:[]),[0,5]);
  }
  assert.equal(buckets.long,undefined);
  for (const r of buckets.sft.filter(e=>e.edda.work!=='general')) {
    for (const book of inputs) {
      if (book.rows[5].text.includes(r.messages.at(-1).content) || book.rows[6].text===r.messages.at(-1).content)
        assert.ok(!r.messages[1].content.includes(book.rows[4].text.slice(-18)));
    }
  }
});

test('work assignment is stable across all phases, with explicit held-out books and negatives',()=>{
  const inputs = fixtures();
  const {works, plan} = buildWorkCorpus(inputs);
  const pairs = inputs.map(s=>({messages:[
    {role:'system',content:'改写'}, {role:'user',content:'丢弃未经验证的前文【叙事人称】第三人称【待文风改写的剧情逻辑初稿】林启核对数据'},
    {role:'assistant',content:s.rows[1].text},
  ]}));
  const result = buildWorkCorpus([...inputs.reverse(),{format:'messages',rows:pairs}]);
  assert.equal(result.plan,plan);
  assert.equal(result.skipped,1);
  assert.deepEqual(Object.keys(result.buckets),['cpt','sft','long','dpo']);
  for (const [stage,rows] of Object.entries(result.buckets)) {
    assert.deepEqual(new Set(rows.map(r=>r.edda.split)),new Set(['train','validation']));
    for (const r of rows) {
      if (r.edda.work==='general') { assert.equal(r.edda.split,'train'); continue; }
      assert.equal(r.edda.stage,stage);
      assert.equal(works.find(w=>w.key===r.edda.work).split,r.edda.split);
      if (stage==='dpo') assert.notEqual(r.chosen,r.rejected);
      if (r.edda.task==='rewrite') {
        assert.ok(!r.messages[1].content.includes('未经验证'));
        assert.match(r.messages[0].content,/只展开当前段约 400 字/);
      }
    }
  }
  assert.ok(result.buckets.sft.some(r=>r.edda.task==='ending'));
  assert.ok(result.buckets.sft.some(r=>r.edda.task==='continuation'));
  assert.ok(result.buckets.long.every(r=>r.messages[1].content.length>1800));
  assert.throws(()=>buildWorkCorpus(inputs.slice(0,2)),/至少/);
  inputs[1].rows[2].text = '插入'+ inputs[0].rows[1].text.slice(3,183);
  assert.throws(()=>buildWorkCorpus(inputs),/跨作品重复/);
});

import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import net from 'node:net';
import { once } from 'node:events';
import { spawn } from 'node:child_process';
import { setTimeout as delay } from 'node:timers/promises';
import { WebSocket } from 'ws';
import { compare } from '../scripts/compare_chapters.mjs';

test('chapter comparison uses the same plans and seeds across models, verifies SSE scale and saves reports',async()=>{
  const output = path.join(fs.mkdtempSync(path.join(os.tmpdir(),'DELETABLE-edda-bench-')),'trial');
  const {job} = harness(4000);
  const seeds = [];
  let plans = 0;
  const request = async (route,params) => {
    if (route==='/api/models') return Response.json({connected:true, activeWorker:{engine:'mock'},onlineBases:['base'],
      adapters:[{adapterKey:'adapter',artifactType:'lora',compatibleOnline:true}]});
    if (route==='/api/editor/status') return Response.json({editorBrain:{ready:true}});
    const p = JSON.parse(params.body);
    if (route==='/api/editor/complete') {
      if (p.temperature===0.2) plans++;
      return Response.json({content:await job.edit(p.messages,p.temperature)});
    }
    assert.equal(route,'/api/chat/stream');
    seeds.push(p.seed);
    const {content} = await job.write(p.messages,p.max_tokens,()=>{});
    const chunk = {edda_meta:{effectiveLoraScale:p.lora_scale},choices:[{delta:{content},finish_reason:'stop'}]};
    return new Response('data: '+JSON.stringify(chunk)+'\n\ndata: [DONE]\n\n');
  };
  const r = await compare({models:['base','adapter'],cases:[{prompt:'冷湖',target:4000}],seeds:[42],request,output});
  assert.equal(plans,1);
  assert.deepEqual(seeds.slice(0,8),seeds.slice(8));
  assert.equal(r.length,2);
  assert.equal(r[0].attainment,100);
  assert.equal(fs.readdirSync(output).length,3);
});

test('isolated controller builds, persists and dispatches a grouped dataset, keeps both probes', {timeout:20000},async()=>{
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(),'DELETABLE-edda-corpus-'));
  const srv = net.createServer().listen(0,'127.0.0.1');
  await once(srv,'listening');
  const {port} = srv.address();
  srv.close();
  const base = 'http://127.0.0.1:'+port;
  const token = 'test-only-'+port;
  const child = spawn(process.execPath,['server/index.mjs'],{env:{...process.env,EDDA_HOST:'127.0.0.1',
    EDDA_PORT:String(port),EDDA_DATA_DIR:tmp,EDDA_WORKER_TOKEN:token},stdio:['ignore','ignore','inherit']});
  let cookie = '', ws, old;
  const api = async (route,body,expected=200)=>{
    const result = await fetch(base+route,{method:body?'POST':'GET',headers:{cookie,'content-type':'application/json'},
      body:body && JSON.stringify(body)});
    if (!cookie) cookie = result.headers.get('set-cookie')?.split(';')[0];
    const data = await result.json();
    assert.equal(result.status,expected,route+' '+data.error);
    return data;
  };
  const register = async (workerId,workCorpus,rewriteProbe=0)=>{
    const socket = new WebSocket(`ws://127.0.0.1:${port}/ws/worker?token=${token}`);
    await once(socket,'open');
    socket.send(JSON.stringify({type:'register',workerId,workCorpus,rewriteProbe,role:'train',status:'idle',bootId:workerId}));
    return socket;
  };
  try {
    for (let i=0;i<80;i++) {
      if (await fetch(base+'/api/ping').then(r=>r.ok).catch(()=>false)) break;
      await delay(80);
    }
    await api('/api/auth/register',{username:'testuser',displayName:'Tester',password:'unit-test-only'});
    const ids = [];
    for (const f of fixtures()) {
      const {dataset} = await api('/api/datasets',{name:f.name,filename:f.id+'.jsonl',content:f.rows.map(r=>JSON.stringify(r)).join('\n')});
      ids.push(dataset.id);
    }
    const built = await api('/api/datasets/work-corpus',{ids});
    assert.equal(built.datasetIds.length,4);
    const [cpt,sft,long] = built.datasetIds;
    const saved = (await api('/api/datasets')).datasets.find(d=>d.id===cpt);
    assert.equal(saved.preview[0].edda.works.length,4);
    await api('/api/datasets/'+cpt+'/synthesize-sft',{},400);
    await api('/api/runs',{datasetIds:[sft,long],trainMethod:'sft_lora'},400);
    await api('/api/runs',{datasetIds:[ids[0],cpt],trainMethod:'cpt_lora'},400);
    await api('/api/runs',{datasetId:cpt,trainMethod:'sft_lora'},400);
    old = await register('old',1);
    await api('/api/runs',{datasetId:sft,trainMethod:'sft_lora',config:{samplePrompt:'【待改写初稿】'}},400);
    const config = {pairedProbe:true,samplePrompt:'【叙事人称】第三人称\n【待改写初稿】林启封存原始记录。',
      probeTarget:620,probeSceneEnd:false,_probe:{mode:'creative'}};
    const {run} = await api('/api/runs',{datasetId:sft,trainMethod:'sft_lora',config});
    assert.equal(run.status,'queued');
    ws = await register('new',1,1);
    let started;
    for await (const raw of (await import('node:events')).on(ws,'message',{signal:AbortSignal.timeout(5000)})) {
      const m = JSON.parse(raw[0]);
      if (m.type==='train_start') {started=m;break;}
    }
    assert.equal(started.config._workPlan.plan,built.plan);
    const probe = trainingProbe({...config,trainMethod:'sft_lora'},[],false);
    assert.deepEqual(started.config._probe,{mode:'rewrite',...probe.request});
    assert.equal(started.config.samplePrompt,config.samplePrompt);
    assert.equal(started.runId,run.id);
    for (const variant of ['原始采样','写作参数']) ws.send(JSON.stringify({
      type:'train_sample',runId:run.id,step:40,variant,prompt:'测试',output:'相同的内容',
    }));
    let samples;
    for (let i=0;i<20;i++) {
      samples = (await api('/api/runs/'+run.id)).samples;
      if (samples.length===2) break;
      await delay(50);
    }
    assert.deepEqual(samples.map(s=>s.variant),['原始采样','写作参数']);
  } finally {
    ws?.terminate();
    old?.terminate();
    child.kill('SIGTERM');
    if (child.exitCode===null && child.signalCode===null) await once(child,'exit');
  }
});

test('structured editor state keeps the actual facts and its warnings', async()=>{
  const {job}=harness(430);
  job.edit=async(_m,temp)=>temp===0.1?JSON.stringify({
    state:{events:['实测迟到十四秒'],pending:['尚未封存']},issues:['提前写了封存'],fixIndex:0,
  }):'林启核对原子钟。';
  const result=await runChapter(job);
  assert.match(result.trace,/实测迟到十四秒/);
  assert.match(result.warnings.join(''),/提前写了封存/);
});
test('retry cannot discard most of the existing scene to reduce a surface warning', async()=>{
  const {job}=harness(430);
  let n=0;
  job.write=async()=>({content:n++?'陈默关上门。':coldLake,finishReason:'stop'});
  await assert.rejects(runChapter(job),/替代稿过短/);
  assert.equal(n,3);
});
