import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {setTimeout as delay} from 'node:timers/promises';

process.env.EDDA_DATA_DIR=fs.mkdtempSync(path.join(os.tmpdir(),'DELETABLE-edda-stream-'));
const {db,setSetting,DATA_DIR}=await import('../server/db.mjs');
const {registerUser}=await import('../server/auth.mjs');
const {getJob,restoreBook}=await import('../server/bookJobs.mjs');
const {getPlot,hash}=await import('../server/plotStore.mjs');
const {parkBooks,pausedSnapshot,queueEntries}=await import('../server/datasetQueueState.mjs');
const {resumePausedQueue}=await import('../server/restoreDatasetQueue.mjs');
const {sftQueue}=await import('../server/sftQueue.mjs');
const {sceneInput,planBookScenes}=await import('../server/scenePlanner.mjs');
const admin=registerUser({username:'streamtester',password:'test-password'});
const gpu={id:'wk_colab_l4_fixture',gpuName:'NVIDIA L4',status:'idle'};
const hub={listOnlineInferenceWorkers:()=>[gpu],broadcastToAll(){},pickInferenceWorker:()=>gpu,plotWindow:()=>16};
for(const [key,value] of Object.entries({enabled:'1',base_url:'https://test.invalid/v1',model:'deepseek-chat',key:'offline'}))
  setSetting('editor_api_'+key,value);
globalThis.fetch=async()=>{throw Error('unexpected network access');};

function book(c,count) {
  const id=c.repeat(64),folder=path.join(DATA_DIR,'book-jobs',id);
  const rows=Array.from({length:count},(_,i)=>({chapterStart:true,bookWork:{index:0,name:'合成'},
    text:Array.from({length:168},(_,j)=>String.fromCodePoint(0x5700+i*4+j)).join('')+'。'}));
  const body=rows.map(r=>JSON.stringify(r)).join('\n')+'\n';
  fs.mkdirSync(folder,{recursive:true});
  fs.writeFileSync(path.join(folder,'original.txt'),body);
  fs.writeFileSync(path.join(folder,'cleaned.jsonl'),body);
  const job={id,userId:admin.id,name:'测试'+c,status:'paused',sha256:hash(body),cleanHash:hash(body),
    bounds:[{line:1,name:c}],boundaryHash:'bound'+c,edits:[],results:[],params:{provider:'worker',
      targetModel:'Qwen/Qwen3-14B',cutoffLen:1800,minQualityScore:3,mixGeneralReplay:false}};
  db.prepare('INSERT INTO book_jobs VALUES (?,?,?,?)').run(id,admin.id,JSON.stringify(job),Date.now());
  return {id,rows};
}
function resume(until,worker=hub) {
  const {revision,channel}=pausedSnapshot();
  return resumePausedQueue(admin,{scope:'team',revision,channelVersion:channel.version,consent:true,colabUntil:until},worker);
}
async function drain() {
  for(let i=0;sftQueue.size && i<600;i++)await delay(25);
  assert.equal(sftQueue.size,0);
}

test('the last segment waits for its neighbour and a held row breaks both links',async()=>{
  const retained=book('c',4).rows.map(r=>({...r,chapterStart:false,text:r.text.repeat(18)}));
  let seen=0;
  const streamed=[];
  const planned=await planBookScenes({retained,rows:sceneInput(retained).cleaned,onRows:batch=>streamed.push(...batch),
    reviewer:{ask:async(_,payload,parse)=>{
      assert.equal(streamed.length,Math.max(0,seen-1));
      return parse(JSON.stringify({segments:[{end:payload.sentences.length,position:++seen===2?'hold':'middle',reason:'测试'}]}));
    }}});
  assert.deepEqual(streamed,planned);
  assert.equal(streamed[0].bookScene.position,'single');
  assert.equal(streamed[2].gapBefore,true);
  assert.equal(streamed.at(-1).bookScene.position,'ending');
});

test('real tokenizer, mock L4 and reviewer overlap before planning ends and preserve source order',
  {skip:!process.env.EDDA_TOKENIZER_DIR,timeout:20000},async()=>{
  const {id,rows}=book('a',100);
  parkBooks([id]);
  let drafts=0,plans=0,checks=0;
  const unblock=Promise.withResolvers();
  const draft=Array.from({length:75},(_,j)=>String.fromCodePoint(0x8200+j)).join('')+'。';
  globalThis.fetch=async(url,opts)=>{
    assert.equal(url,'https://test.invalid/v1/chat/completions');
    const input=JSON.parse(JSON.parse(opts.body).messages[1].content);
    let result;
    if(input.task==='scene_boundaries') {
      if(++plans===90)await unblock.promise;
      result={segments:[{end:input.sentences.length,position:'single',reason:'测试'}]};
    } else {
      assert.equal(input.task,'plot_alignment');
      if(++checks===1)await unblock.promise;
      result={verdict:'accept',answerEnd:0,draftEnd:0,newScene:false,reason:'测试'};
    }
    return Response.json({model:'deepseek-chat',usage:{prompt_tokens:100,completion_tokens:10},
      choices:[{finish_reason:'stop',message:{content:JSON.stringify(result)}}]});
  };
  const node={...hub,runPlotCompletion:async args=>{
    assert.equal(args.workerId,gpu.id);
    assert.equal(args.bulk,true);
    if(++drafts===20) {assert.ok(plans<100);unblock.resolve();}
    return JSON.stringify({qualityScore:4,plainDraft:draft,narrativePov:'第三人称'});
  }};
  assert.equal(resume(Date.now()+12000,node).accepted,1);
  await drain();
  const job=getJob(admin.id,id);
  assert.equal(job.status,'done',job.error);
  assert.deepEqual([drafts,plans,checks],[100,100,100]);
  assert.equal(job.sceneStats.usage.alignment.output,1000);
  const file=db.prepare('SELECT file_path FROM datasets WHERE id=?').get(job.sftId).file_path;
  const records=fs.readFileSync(file,'utf8').trim().split('\n').map(r=>JSON.parse(r));
  assert.deepEqual(records.map(r=>r.messages.at(-1).content),rows.map(r=>r.text));
  for(const [i,r] of records.entries()) {
    const plot=getPlot(r.sftBudget.plotId);
    assert.equal(plot.source.id,job.cptId);
    assert.equal(plot.source.index,i);
  }
});

for(const draftAhead of [false,true])test('GPU-only recovery preserves FIFO and reuses drafts, draftAhead='+draftAhead,
  {skip:!process.env.EDDA_TOKENIZER_DIR,timeout:32000},async t=>{
  const {saveDatasetRecords}=await import('../server/datasets.mjs');
  const {getEditorBrainConfigForServer}=await import('../server/db.mjs');
  const {reviewChannel,requestReviewJson}=await import('../server/deepseekReview.mjs');
  const cfg=getEditorBrainConfigForServer(),channel=reviewChannel(cfg);
  const jobs=draftAhead?[book('3',3),book('4',2)]:[book('b',3),book('f',2)];
  // Each book opens its own tokenizer, which can take seconds on a cold start.
  const until=Date.now()-300,restore=Date.now()+(draftAhead?9500:5500);
  const {workerHub:node}=await import('../server/workerHub.mjs');
  const {connect,primary,partner}=await import('./plot_nodes.fixture.mjs');
  const schedule={batchId:'day',draftAhead,workerId:primary,partnerId:partner,plotModel:'Qwen/Qwen3-14B',until,reviewBreaks:[[until,restore]]};
  const draft=Array.from({length:75},(_,i)=>String.fromCodePoint(0x8200+i)).join('')+'。';
  const calls=[],drafts=[];
  const cards=[primary,partner].map(id=>connect(t,id,(msg,done)=>{
    drafts.push(Date.now());
    setTimeout(()=>done(msg.requestId,JSON.stringify({qualityScore:4,plainDraft:draft,narrativePov:'第三人称'})),15);
  }));
  globalThis.fetch=async(_url,opts)=>{
    calls.push(Date.now());
    const input=JSON.parse(JSON.parse(opts.body).messages[1].content);
    assert.equal(input.task,'plot_alignment');
    const choice={verdict:'accept',answerEnd:0,draftEnd:0,newScene:false,reason:'测试'};
    return Response.json({model:cfg.model,choices:[{finish_reason:'stop',message:{content:JSON.stringify(choice)}}]});
  };
  await assert.rejects(requestReviewJson({...cfg,reviewUntil:until},'test',{},new AbortController().signal),/暂停时段/);
  for(const item of jobs) {
    const job=getJob(admin.id,item.id);
    const source=saveDatasetRecords({userId:admin.id,name:job.name,format:'text_cpt',
      records:item.rows.map(r=>({...r,bookScene:{position:'single',decision:'single',skip:''}}))});
    source.sha=hash(fs.readFileSync(source.filePath));
    Object.assign(job,{source,sceneVersion:1,sceneChannel:channel.version,status:'queued'});
    db.prepare('UPDATE book_jobs SET data=? WHERE id=?').run(JSON.stringify(job),job.id);
    restoreBook(job.id,admin,{op:'confirm',sha256:job.sha256,boundaryHash:job.boundaryHash,consent:true,
      sceneConsent:true,channelVersion:channel.version,schedule},node);
  }
  for(let i=0;i<(draftAhead?350:195) && !getJob(admin.id,jobs[0].id).progress?.draftWindow?.waiting;i++)await delay(25);
  assert.ok(Date.now()<restore);
  assert.equal(drafts.length,draftAhead?5:3,JSON.stringify(getJob(admin.id,jobs[0].id).progress));
  const next=getJob(admin.id,jobs[1].id);
  const display=getJob(admin.id,jobs[0].id).progress.draftWindow;
  assert.equal(display.bookName,draftAhead?next.name:getJob(admin.id,jobs[0].id).name);
  assert.equal(display.drafted,draftAhead?5:3);
  assert.equal(db.prepare("SELECT count(*) n FROM plot_artifacts WHERE source_id=? AND kind LIKE 'scene_candidate_%'").get(next.source.id).n,draftAhead?2:0);
  assert.equal(db.prepare("SELECT count(*) n FROM plot_artifacts WHERE source_id=? AND kind='rewrite'").get(next.source.id).n,0);
  assert.ok(cards.every(card=>card.sent.length>0));
  assert.equal(calls.length,0);
  assert.equal(getJob(admin.id,jobs[1].id).status,'queued');
  assert.deepEqual(queueEntries().map(r=>r.task),jobs.map(j=>'book:'+j.id));
  const first=getJob(admin.id,jobs[0].id);
  assert.equal(db.prepare('SELECT COUNT(*) n FROM datasets WHERE id=?').get(first.source.id).n,0);
  assert.equal(db.prepare("SELECT COUNT(*) n FROM plot_artifacts WHERE source_id=? AND kind='rewrite'").get(first.source.id).n,0);
  await drain();
  assert.equal(drafts.length,5);
  assert.equal(calls.length,5);
  assert.ok(calls.every(t=>t>=restore));
  assert.ok(draftAhead?drafts[3]<calls[0]:drafts[3]>=calls[2]);
  for(const item of jobs)assert.equal(getJob(admin.id,item.id).status,'done');
});

test('local proposals mask unresolved text, preserve held-out works and bind drafts to the original block',async()=>{
  const {provisionalInput}=await import('../server/bookJobs.mjs');
  const {previewDrafts}=await import('../server/sceneTraining.mjs');
  const {groupBook}=await import('../server/anthology.mjs');
  const rows=Array.from({length:5},(_,i)=>({chapterStart:true,bookWork:{index:i,name:'合成'+i},
    text:String.fromCharCode(0x5820+i).repeat(193)+'。待核句子。'+String.fromCharCode(0x6810+i).repeat(181)+'。'}));
  const edit={id:'z',index:0,start:194,end:199,offset:194,before:'待',after:'代',size:5};
  const job={id:'test',edits:[edit],results:[]};
  const provisional=provisionalInput(job,rows);
  const {prepareCopy}=await import('../server/bookProof.mjs');
  for(const z of ['skip','keep','correct']) {
    const retained=prepareCopy(rows,[edit],{z}).rows;
    const final=groupBook(sceneInput(retained).cleaned,job.id).rows;
    for(const r of provisional.rows)assert.ok(final.some(v=>v.bookWork.index===r.bookWork.index));
  }
  const single=provisionalInput(job,rows.slice(0,1));
  assert.equal(single.rows.length,2);
  assert.ok(single.rows.every(r=>r.gapBefore && !r.text.includes('待核句子')));
  const dir=fs.mkdtempSync(path.join(os.tmpdir(),'DELETABLE-edda-proposals-'));
  const cuts=single.rows.map(r=>({...r,bookScene:{position:'single'}}));
  const local=previewDrafts(dir,cuts);
  const s={prose:cuts[0].text,index:0,offset:0};
  local.write(s,{qualityScore:4,plainDraft:'已核的原创草稿。'});
  assert.equal(local.read(s).qualityScore,4);
  for(const r of [{...cuts[0],text:s.prose+'改。'},{...cuts[0],bookWork:{index:3}},
    {...cuts[0],bookSpan:{index:3}},{...cuts[0],bookScene:{position:'middle'}},{...cuts[0],edda:{split:'test'}}]) {
    assert.equal(previewDrafts(dir,[r]).read({...s,prose:r.text}),undefined);
  }
});

test('approved batch previews the next unplanned book in isolation, reuses exact drafts only after paid checks',
  {skip:!process.env.EDDA_TOKENIZER_DIR,timeout:42000},async t=>{
  const {workerHub:node}=await import('../server/workerHub.mjs');
  const {connect,primary,partner}=await import('./plot_nodes.fixture.mjs');
  const {reviewChannel}=await import('../server/deepseekReview.mjs');
  const {getEditorBrainConfigForServer}=await import('../server/db.mjs');
  const channel=reviewChannel(getEditorBrainConfigForServer());
  const jobs=[book('6',3),book('7',2)];
  const end=Date.now()+12900;
  const schedule={batchId:'local',independent:true,cutsDuringBreaks:true,draftAhead:true,previewAhead:true,workerId:primary,partnerId:partner,
    plotModel:'Qwen/Qwen3-14B',reviewBreaks:[[Date.now()-10,end]]};
  const draft=Array.from({length:75},(_,i)=>String.fromCodePoint(0x8200+i)).join('')+'。';
  const calls=[],gpuRuns=[],stages=[];
  const seg={segments:[{end:1,position:'single',reason:'测试'}]};
  for(const worker of [primary,partner])connect(t,worker,(msg,done)=>{
    const input=msg.messages[1].content;
    const cut=input.includes('scene_boundaries');
    stages.push(cut?'cut':'plot');
    gpuRuns.push(input);
    const result=cut?seg:{qualityScore:4,plainDraft:draft,narrativePov:'第三人称'};
    setTimeout(()=>done(msg.requestId,JSON.stringify(result)),5);
  });
  globalThis.fetch=async(url,opts)=>{
    const m=JSON.parse(opts.body).messages,input=JSON.parse(m[1].content);
    if(Date.now()<end)assert.equal(input.task,'scene_boundaries');
    calls.push(input.task||'proof');
    let choice;
    if(input.excerpts)choice={results:input.excerpts.flatMap(e=>e.items.map(v=>({...v,decision:'uncertain',reason:'待核'})))};
    else if(input.task==='scene_boundaries'){
      assert.doesNotMatch(m[0].content,/预估|预切分|本批共/);
      choice=seg;
    }else{
      assert.equal(input.task,'plot_alignment');
      choice={verdict:'accept',answerEnd:0,draftEnd:0,newScene:false,reason:'测试'};
    }
    return Response.json({model:'deepseek-chat',choices:[{finish_reason:'stop',message:{content:JSON.stringify(choice)}}]});
  };
  const before=db.prepare("SELECT count(*) n FROM plot_artifacts").get().n;
  for(const [index,item] of jobs.entries()){
    const job=getJob(admin.id,item.id);
    job.status='queued';
    if(!index) {
      const text=item.rows[2].text;
      job.edits=[{id:'unclear',index:2,start:0,end:text.length,offset:0,before:text[0],after:'正',size:text.length}];
    }
    db.prepare('UPDATE book_jobs SET data=? WHERE id=?').run(JSON.stringify(job),job.id);
    restoreBook(job.id,admin,{op:'confirm',sha256:job.sha256,boundaryHash:job.boundaryHash,consent:true,
      sceneConsent:true,channelVersion:channel.version,schedule},node);
  }
  for(let i=0;i<455 && (stages.length<4 || !getJob(admin.id,jobs[0].id).progress?.draftWindow?.waiting);i++)await delay(25);
  const active=getJob(admin.id,jobs[0].id);
  assert.equal(active.progress.draftWindow?.waiting,true,JSON.stringify(active.progress));
  assert.equal(active.progress.draftWindow.skipped,0);
  assert.deepEqual(stages,['plot','plot','plot','plot']);
  assert.ok(!gpuRuns.join('').includes(jobs[0].rows[2].text));
  assert.deepEqual(calls,['scene_boundaries','scene_boundaries','scene_boundaries','scene_boundaries']);
  assert.equal(getJob(admin.id,jobs[1].id).status,'queued');
  assert.equal(db.prepare("SELECT count(*) n FROM plot_artifacts").get().n,before);
  await drain();
  assert.deepEqual([gpuRuns.length,calls.filter(r=>r==='proof').length,calls.filter(r=>r==='scene_boundaries').length,
    calls.filter(r=>r==='plot_alignment').length],[4,1,4,4]);
  for(const item of jobs) {
    const job=getJob(admin.id,item.id);
    assert.equal(job.status,'done',job.error);
    const file=db.prepare('SELECT file_path FROM datasets WHERE id=?').get(job.sftId).file_path;
    const saved=fs.readFileSync(file,'utf8').trim().split('\n').map(r=>JSON.parse(r));
    assert.deepEqual(saved.map(r=>r.messages.at(-1).content),item.rows.slice(0,2).map(r=>r.text));
  }
});

test('zero GPU reviews across books, retains retry causes through restart, consumes in order and publishes only after alignment',
  {skip:!process.env.EDDA_TOKENIZER_DIR,timeout:80000},async t=>{
  const {reviewChannel}=await import('../server/deepseekReview.mjs');
  const {getEditorBrainConfigForServer}=await import('../server/db.mjs');
  const channel=reviewChannel(getEditorBrainConfigForServer());
  const {saveDatasetRecords}=await import('../server/datasets.mjs');
  const {rememberPlot}=await import('../server/plotStore.mjs');
  const {workerHub:node}=await import('../server/workerHub.mjs');
  const {primary,partner,connect}=await import('./plot_nodes.fixture.mjs');
  const jobs=[book('8',3),book('9',2)];
  const schedule={batchId:'lanes',independent:true,draftAhead:true,retryReview:true,workerId:primary,
    partnerId:partner,plotModel:'Qwen/Qwen3-14B',reviewBreaks:[]};
  const draft=i=>Array.from({length:75},(_,j)=>String.fromCodePoint(0x8200+180*i+j)).join('')+'。';
  const reply=i=>({qualityScore:4,plainDraft:draft(i),narrativePov:'第三人称'});
  const paid=[],gpu=[],published=[];
  const original=node.broadcastToAll;
  node.broadcastToAll=(topic,msg)=>{if(msg?.action==='created')published.push(msg.datasetIds);};
  t.after(()=>{node.broadcastToAll=original;});
  globalThis.fetch=async(url,opts)=>{
    assert.equal(url,'https://test.invalid/v1/chat/completions');
    const input=JSON.parse(JSON.parse(opts.body).messages[1].content);
    assert.ok(['scene_boundaries','plot_alignment'].includes(input.task));
    paid.push(input);
    const retry=input.draft?.map(([,s])=>s).join('')===draft(0);
    const choice=input.task==='scene_boundaries'?{segments:[{end:1,position:'single',reason:'测试'}]}:
      {verdict:retry?'retry':'accept',answerEnd:0,draftEnd:0,newScene:false,reason:retry?'遗漏动作':'测试'};
    return Response.json({model:'deepseek-chat',choices:[{finish_reason:'stop',message:{content:JSON.stringify(choice)}}]});
  };
  for(const [k,item] of jobs.entries()) {
    const job=getJob(admin.id,item.id);
    if(k===0) {
      const source=saveDatasetRecords({userId:admin.id,name:job.name,format:'text_cpt',
        records:item.rows.map(r=>({...r,bookScene:{position:'single',decision:'single',skip:''}}))});
      source.sha=hash(fs.readFileSync(source.filePath));
      Object.assign(job,{source,sceneVersion:1,sceneChannel:channel.version});
      for(const i of [1,2])rememberPlot({id:source.id,index:i,offset:0,prose:item.rows[i].text,sceneEnd:true},
        'scene_candidate_v1_compact4_worker_0',reply(i===1?0:1),{sceneVersion:1});
    }
    job.status='queued';
    db.prepare('UPDATE book_jobs SET data=? WHERE id=?').run(JSON.stringify(job),job.id);
    restoreBook(job.id,admin,{op:'confirm',sha256:job.sha256,boundaryHash:job.boundaryHash,consent:true,
      sceneConsent:true,channelVersion:channel.version,schedule},node);
  }
  const query=()=>db.prepare('SELECT book_id,row_index,attempt,reason FROM book_plot_queue ORDER BY book_id,row_index').all();
  const waitUntil=async(fn,limit=20000)=>{
    for(let i=0;i<limit/40;++i) {if(fn())return;await delay(40);}
    assert.fail(JSON.stringify([jobs.map(b=>getJob(admin.id,b.id).error),query(),paid.map(x=>x.task)]));
  };
  await waitUntil(()=>query().length===4 && getJob(admin.id,jobs[1].id).status==='queued' && paid.length===4);
  assert.deepEqual(query().map(r=>[r.row_index,r.attempt]),[[0,0],[1,1],[0,0],[1,0]]);
  assert.equal(query()[1].reason,'遗漏动作');
  assert.deepEqual(paid.map(x=>x.task),['plot_alignment','plot_alignment','scene_boundaries','scene_boundaries']);
  assert.equal(published.length,0);
  const status=sftQueue.forUser(admin.id).items[0].progress.lanes;
  assert.deepEqual([status.initial,status.retry,status.gpuOnline],[3,1,false]);
  sftQueue.pauseBatch('lanes','停机恢复');
  await waitUntil(()=>sftQueue.size===0);
  assert.equal(query().length,4);
  const {revision}=pausedSnapshot();
  assert.equal(resumePausedQueue(admin,{scope:'team',revision,channelVersion:channel.version,consent:true},node).accepted,2);
  let drop;
  drop=connect(t,primary,()=>{setTimeout(()=>drop.ws.terminate(),2);});
  await waitUntil(()=>drop.sent.length>0 && !node.pickInferenceWorker({schedule}));
  const live=connect(t,partner,(msg,done)=>{
    gpu.push(msg);
    setTimeout(()=>done(msg.requestId,JSON.stringify(reply(2+gpu.length))),12);
  });
  await waitUntil(()=>!sftQueue.size,40000);
  assert.equal(live.sent.length,4);
  assert.equal(query().length,0);
  assert.equal(paid.length,8);
  assert.equal(paid.filter(x=>x.task==='scene_boundaries').length,2);
  assert.equal(published.length,2);
  for(const [i,item] of jobs.entries()){
    const job=getJob(admin.id,item.id);
    assert.equal(job.status,'done',job.error);
    assert.ok(published[i].includes(job.sftId));
    const file=db.prepare('SELECT file_path FROM datasets WHERE id=?').get(job.sftId).file_path;
    const records=fs.readFileSync(file,'utf8').trim().split('\n').map(r=>JSON.parse(r));
    assert.deepEqual(records.map(r=>r.messages.at(-1).content),item.rows.map(r=>r.text));
  }
});

test('deadline parks running and waiting books in order, expired restart never dispatches',async()=>{
  const ids=[book('d',1).id,book('e',1).id];
  parkBooks(ids);
  assert.throws(()=>resume(Date.now()-1),/暂停时间/);
  assert.throws(()=>resume(Date.now()+5000,{...hub,listOnlineInferenceWorkers:()=>[]}),/Colab/);
  const until=Date.now()+150;
  assert.equal(resume(until,{...hub,pickInferenceWorker:()=>null}).accepted,2);
  const saved=JSON.parse(queueEntries()[0].request);
  assert.equal(saved.schedule.until,until);
  await drain();
  assert.equal(queueEntries().length,0);
  assert.deepEqual(pausedSnapshot().rows.map(r=>r.id),ids);
  for(const id of ids)assert.equal(getJob(admin.id,id).status,'paused');
  db.prepare("UPDATE book_jobs SET data=json_set(data,'$.status','planning') WHERE id=?").run(ids[0]);
  db.prepare('UPDATE dataset_queue SET parked=0 WHERE task=?').run('book:'+ids[0]);
  restoreBook(ids[0],admin,{...saved,schedule:{...saved.schedule,until:Date.now()-1}},hub);
  assert.equal(sftQueue.size,0);
  assert.deepEqual(pausedSnapshot().rows.map(r=>r.id),ids);
  assert.match(getJob(admin.id,ids[0]).error,/设定时间/);
});

test('scheduled restart parks a broken head and retains subsequent books and deadlines',async()=>{
  const {restoreDatasetQueue}=await import('../server/restoreDatasetQueue.mjs');
  const {saveQueueEntry}=await import('../server/datasetQueueState.mjs');
  const schedule={batchId:'blocked',workerId:gpu.id,reviewBreaks:[[11,22]]};
  const ids=[book('1',1).id,book('2',1).id];
  for(const [i,id] of ids.entries()){
    const job=getJob(admin.id,id);
    job.status='queued';
    db.prepare('UPDATE book_jobs SET data=? WHERE id=?').run(JSON.stringify(job),id);
    saveQueueEntry('book:'+id,admin.id,{schedule,op:'confirm',sha256:i?job.sha256:'mismatch',
      boundaryHash:job.boundaryHash,sceneConsent:true,consent:true,channelVersion:pausedSnapshot().channel.version});
  }
  restoreDatasetQueue(hub);
  assert.equal(sftQueue.size,0);
  const saved=pausedSnapshot().rows.filter(r=>ids.includes(r.id));
  assert.deepEqual(saved.map(r=>r.id),ids);
  for(const row of saved)assert.deepEqual(JSON.parse(row.request).schedule,schedule);
  assert.match(getJob(admin.id,ids[1]).error,/前面的书/);
});

test('during live alignment three bound cards fill spare slots from the next sealed book, without extra reviews or duplicate dispatch',
  {skip:!process.env.EDDA_TOKENIZER_DIR,timeout:45000},async t=>{
  const {reviewChannel}=await import('../server/deepseekReview.mjs');
  const {getEditorBrainConfigForServer}=await import('../server/db.mjs');
  const channel=reviewChannel(getEditorBrainConfigForServer());
  const {saveDatasetRecords}=await import('../server/datasets.mjs');
  const {rememberPlot}=await import('../server/plotStore.mjs');
  const {workerHub:node}=await import('../server/workerHub.mjs');
  const {connect}=await import('./plot_nodes.fixture.mjs');
  const jobs=[book('5',1),book('0',32)];
  const nodes=['wk_01','wk_02','wk_03'];
  const schedule={batchId:'buffer',independent:true,draftAhead:true,previewAhead:true,
    workerId:nodes[0],partnerId:nodes[1],additionalIds:[nodes[2]],plotModel:'Qwen/Qwen3-14B',reviewBreaks:[]};
  const draft=i=>({qualityScore:5,narrativePov:'第三人称',
    plainDraft:Array.from({length:75},(_,j)=>String.fromCodePoint(0x8100+i*4+j)).join('')+'。'});
  let calls=0,peak=0,active=0;
  const held=[],picked=[],publication=[];
  const release=Promise.withResolvers();
  const original=node.broadcastToAll;
  node.broadcastToAll=(topic,msg)=>{if(msg?.action==='created')publication.push(msg.datasetIds);};
  t.after(()=>{release.resolve();node.broadcastToAll=original;});
  globalThis.fetch=async(url,opts)=>{
    assert.equal(url,'https://test.invalid/v1/chat/completions');
    const input=JSON.parse(JSON.parse(opts.body).messages[1].content);
    assert.equal(input.task,'plot_alignment');
    if(++calls===1)await release.promise;
    return Response.json({model:'deepseek-chat',choices:[{finish_reason:'stop',message:{content:JSON.stringify(
      {verdict:'accept',answerEnd:0,draftEnd:0,newScene:false,reason:'测试'})}}]});
  };
  const workers=nodes.map((id,k)=>connect(t,id,(msg,done)=>{
    const i=Number(msg.messages[1].content.match(/第 (\d+) 段/)[1])-1;
    picked.push(i);peak=Math.max(peak,++active);
    const answer=()=>{active--;done(msg.requestId,JSON.stringify(draft(i)));};
    if(picked.length<=24)held.push(answer);
    else setTimeout(answer,3+k*12);
  }));
  const unbound=connect(t,'wk_not_selected');
  for(const [k,item] of jobs.entries()) {
    const job=getJob(admin.id,item.id);
    const source=saveDatasetRecords({userId:admin.id,name:job.name,format:'text_cpt',
      records:item.rows.map(r=>({...r,bookScene:{position:'single',decision:'single',skip:''}}))});
    source.sha=hash(fs.readFileSync(source.filePath));
    Object.assign(job,{source,sceneVersion:1,sceneChannel:channel.version,status:'queued'});
    if(!k)rememberPlot({id:source.id,index:0,offset:0,prose:item.rows[0].text,sceneEnd:true},
      'scene_candidate_v1_compact4_worker_0',draft(33),{sceneVersion:1});
    db.prepare('UPDATE book_jobs SET data=? WHERE id=?').run(JSON.stringify(job),job.id);
    restoreBook(job.id,admin,{op:'confirm',sha256:job.sha256,boundaryHash:job.boundaryHash,
      consent:true,sceneConsent:true,channelVersion:channel.version,schedule},node);
  }
  for(let i=0;i<500 && (held.length<24 || !calls);i++)await delay(25);
  assert.equal(calls,1);
  assert.deepEqual(workers.map(w=>w.sent.length),[8,8,8]);
  assert.equal(publication.length,0);
  release.resolve();
  await delay(80);
  held.reverse().forEach(fn=>fn());
  await drain();
  assert.equal(peak,24);
  assert.equal(unbound.sent.length,0);
  assert.deepEqual(picked.sort((a,b)=>a-b),Array.from({length:32},(_,i)=>i));
  assert.equal(calls,33);
  assert.equal(publication.length,2);
  for(const [i,item] of jobs.entries()){
    const job=getJob(admin.id,item.id);
    assert.ok(publication[i].includes(job.sftId));
    const file=db.prepare('SELECT file_path FROM datasets WHERE id=?').get(job.sftId).file_path;
    const records=fs.readFileSync(file,'utf8').trim().split('\n').map(r=>JSON.parse(r));
    assert.deepEqual(records.map(r=>r.messages.at(-1).content),item.rows.map(r=>r.text));
  }
});
