import {randomUUID} from 'node:crypto';
import {remapReviews} from './bookRevision.mjs';
import {workCandidates,reviewWorks} from './workReview.mjs';
import fs from 'node:fs';
import path from 'node:path';
import {db,DATA_DIR,DEFAULT_BASE_MODEL,getEditorBrainConfigForServer} from './db.mjs';
import {cleanRawNovelText,newDatasetId,saveDatasetRecords} from './datasets.mjs';
import {scanBook,prepareCopy,size} from './bookProof.mjs';
import {reviewBatch,reviewBatches,reviewChannel,reviewedIds} from './deepseekReview.mjs';
import {hash} from './plotStore.mjs';
import {reviewSummary} from '../src/lib/bookReview.ts';
import {createBudget} from './sftBudget.mjs';
import {SCENE_VERSION,sceneInput,sceneScope,makeSceneReviewer,planBookScenes} from './scenePlanner.mjs';
import {buildBookSamples,bufferedDrafts,prepareGpuDrafts,renderApprovedSamples} from './sceneTraining.mjs';
import {boundIds,plotLabel,plotCapacity,scheduledWorkers} from './plotRouting.mjs';
import {runReviewSchedule} from './reviewSchedule.mjs';
import {bookLane,laneView,offlineWork,reviewBatchBooks,peakWork} from './bookLanes.mjs';

import {paragraphs,sectionRows,groupBook} from './anthology.mjs';
import {forgetQueueEntry,saveQueueEntry,pauseQueueEntry,waitForInference} from './datasetQueueState.mjs';
import {scanQueue,sftQueue} from './sftQueue.mjs';

const running=new Map();
const ahead=id=>scanQueue.ahead('book:'+id) || sftQueue.ahead('book:'+id);
const folder=id=>path.join(DATA_DIR,'book-jobs',id);
const original=id=>path.join(folder(id),'original.txt');
const revisionDir=job=>job.revision?path.join(folder(job.id),'revisions',job.revision):folder(job.id);
const cleaned=job=>path.join(revisionDir(job),'cleaned.jsonl');
const readRows=job=>fs.readFileSync(cleaned(job),'utf8').trim().split('\n').map(s=>JSON.parse(s));
const active=new Set(['scanning','queued','reviewing','planning','extracting']);
const channel=()=>reviewChannel(getEditorBrainConfigForServer());

function save(job) {
  db.prepare('INSERT INTO book_jobs VALUES (?,?,?,?) ON CONFLICT(id) DO UPDATE SET data=excluded.data,updated_at=excluded.updated_at')
    .run(job.id,job.userId,JSON.stringify(job),Date.now());
}

function readOwnedJob(userId,id) {
  const row=db.prepare('SELECT data FROM book_jobs WHERE id=? AND user_id=?').get(id,userId);
  if (!row) return null;
  const job=JSON.parse(row.data);
  if (!running.has(id) && active.has(job.status)) {
    job.status='paused';
    job.error='服务已重新启动，可从已完成步骤继续。';
  }
  return job;
}

export function getJob(userId,id) {
  const job=readOwnedJob(userId,id);
  return job?.deletedAt ? null : job;
}

function view(job,detail=false) {
  const {edits,results,summary,source,legacySource,legacySources,heldScenes, ...publicJob}=job;
  return {...publicJob,heldSceneCount:heldScenes?.length||0,candidates:edits?.length||0,reviewed:results?.length||0,
    summary:summary && {...summary,excluded:undefined,excludedCount:summary.excluded.length},
    ...(job.status==='queued'?{ahead:ahead(job.id)}:{}),
    ...(detail?{edits,results,summary}:{}),channel:channel()};
}

function launch(job,stage,request,run,draft,laneConfig) {
  const ctrl=new AbortController();
  const {signal}=ctrl;
  const id=job.id;
  const queue=stage==='scanning'?scanQueue:sftQueue;
  const {reviewBreaks,batchId}=request.schedule||{};
  const until=reviewBreaks?undefined:request.schedule?.until;
  const expire=()=>queue.pauseBatch(batchId,'已到设定时间，保留处理断点和排队顺序。');
  const previous=job.progress;
  job.status=queue.size?'queued':stage;
  job.error='';job.progress=request.resume && previous ? {current:previous.current,total:previous.total} : {current:0,total:0};
  const key='book:'+id;
  db.exec('BEGIN IMMEDIATE');
  try {
    save(job);
    saveQueueEntry(key,job.userId,{...request,boundaryHash:job.boundaryHash,sha256:job.sha256});
    db.exec('COMMIT');
  } catch(err) {db.exec('ROLLBACK');throw err;}
  const timer=until && setTimeout(expire,Math.max(0,until-Date.now()));
  signal.addEventListener('abort',()=>{
    clearTimeout(timer);
    pauseQueueEntry(key,queue,signal.reason?.park);
  },{once:true});
  running.set(id,ctrl);
  let last=0;
  const progress=(current,total,detail)=>{
    job.progress={current,total,...detail};
    if (Date.now()-last>1100) {last=Date.now();save(job);}
  };
  const state={};
  const lane=laneConfig && bookLane(job,request,{...laneConfig,review:async(active,deadline,head)=>{
    try {
      const out=await run(active,progress,deadline,{head,lane});
      active.throwIfAborted();
      if(job.status==='paused')throw Error('作品边界需要人工确认，后续任务已保留');
      return out;
    } finally {
      if(!head && !ctrl.signal.aborted) {job.status='queued';save(job);}
    }
  }});
  const work=async()=>{
    try {
      if(until && Date.now()>=until)expire();
      signal.throwIfAborted();
      if (job.status==='queued') {job.status=stage;save(job);}
      await runReviewSchedule(reviewBreaks,signal,
        (active,deadline,peak)=>lane && peak?
          peakWork(active,deadline,state,local=>draftWindow(job,request,local,deadline,progress,false)):
          lane?reviewBatchBooks(active,deadline,state):run(active,progress,deadline),
        (active,resumeAt,recovering)=>{
          const drafts=()=>draftWindow(job,request,active,resumeAt,progress,recovering);
          return lane?offlineWork(active,state,resumeAt,drafts):drafts();
        },
        batchId && request.schedule?.retryReview ? [60000,180000] : [],!!(lane && request.schedule.cutsDuringBreaks));
    } catch (err) {
      if(batchId && !signal.aborted)queue.pauseBatch(batchId,'本批次已暂停。'+String(err.message||'请检查处理渠道').slice(0,180));
      job.status=signal.aborted?'paused':'failed';
      job.error=signal.aborted?(signal.reason?.park?signal.reason.message:'已暂停，可继续处理。'):String(err.message||'处理失败').slice(0,350);
      save(job);
    } finally {
      clearTimeout(timer);
      running.delete(id);
      if(!signal.aborted || job.status!=='paused') forgetQueueEntry(key);
    }
  };
  queue.enqueue({
    key,batchId,schedule:request.schedule,userId:job.userId,controller:ctrl,run:work,
    draft,lane,bookName:job.name,
    cut:(active,until,progress)=>cutWithoutAlignment(job,request,active,until,progress),
    canPreview:()=>!job.source && !job.pendingSourceId && request.op==='confirm' &&
      request.sceneConsent && request.consent && !request.reviewOnly && job.params?.provider==='worker' &&
      (!job.workCheck?.conflict || job.workCheck.confirmed) &&
      (!job.boundaryScope?.count || job.workCheck || job.manualBounds),
    hasScenes:()=>!!(job.source||job.pendingSourceId) && job.results?.length===job.edits?.length &&
      (!job.workCheck?.conflict || job.workCheck.confirmed),
    describe:()=>({kind:'book',id,name:job.name,until,reviewBreaks,dual:!!request.schedule?.partnerId,
      plotLabels:request.schedule?boundIds(request.schedule).map(plotLabel):undefined,
      stage:job.progress?.waitingForWorker?'waiting':job.status,provider:job.params?.provider,
      progress:lane && queue.ahead(key)===0?{...job.progress,lanes:laneView(state)}:job.progress}),
    cancelled:()=>{
      clearTimeout(timer);
      running.delete(id);
      job.status='paused';job.error=signal.reason?.park?signal.reason.message:'已取消排队，保留原有处理进度。';save(job);
    },
  });
  return view(job);
}

function sourceText(job) {
  const bytes=fs.readFileSync(original(job.id));
  if(hash(bytes)!==job.sha256) throw Error('TXT 文件指纹已变化');
  try {return new TextDecoder(job.encoding,{fatal:true}).decode(bytes);}
  catch {throw Error('请检查原件的字符编码');}
}
const paragraphsFile=job=>path.join(folder(job.id),'paragraphs.json');

function scan(job,adjusted) {
  // Keep the active revision readable until the new local scan is complete.
  const previous={...job};
  return launch(job,'scanning',{op:'scan',starts:adjusted?.map(({line,name,heading})=>({line,name,heading}))},async(signal,progress)=>{
    const text=sourceText(job);
    const next={...job};
    let lines;
    if(adjusted) {
      lines=JSON.parse(fs.readFileSync(paragraphsFile(job),'utf8'));
      if(hash(fs.readFileSync(cleaned(previous)))!==previous.cleanHash) throw Error('旧校对底稿已改变，未调整边界');
      next.revision=randomUUID();
      next.manualBounds=true;
      next.legacySources=[...new Set([previous.source?.id,previous.legacySource?.id,...(previous.legacySources||[])].filter(Boolean))];
      fs.mkdirSync(revisionDir(next),{recursive:true,mode:0o700});
      fs.writeFileSync(path.join(revisionDir(next),'previous.json'),JSON.stringify(previous),{mode:0o600,flag:'wx'});
      for(const key of ['source','pendingSourceId','legacySource','summary','heldScenes','group','hasArchive','sceneVersion','sceneModel',
        'sceneChannel','sceneStats','cptOnly','trainable','sceneEstimate','workCount','shortWorks','workCheck','boundaryScope'])
        delete next[key];
    } else {
      const result=cleanRawNovelText(text,{enabled:true,reviewOCR:true});
      lines=paragraphs(result.text);
      next.cleaning=result.stats;
      fs.writeFileSync(paragraphsFile(job),JSON.stringify(lines),{mode:0o600});
    }
    const plan=adjusted?null:workCandidates(lines,text,job.name);
    if(plan) next.boundaryScope=plan.scope;
    const {rows,bounds}=sectionRows(lines,adjusted||plan.starts);
    next.bounds=bounds;
    next.paragraphCount=lines.length;
    next.boundaryHash=hash(JSON.stringify([next.revision,bounds]));
    if (!rows.length) throw Error('清洗后没有可用正文，原始 TXT 仍可下载');
    next.chunks=rows.length;
    next.chars=rows.reduce((n,r)=>n+size(r.text),0);
    if(!bounds.some(b=>b.duplicate)) {
      try {
        const planned=groupBook(sceneInput(rows).cleaned,job.id);
        next.sceneEstimate=sceneScope(planned.rows);
      } catch {next.sceneEstimate=null;}
    }
    const body=rows.map(r=>JSON.stringify(r)).join('\n')+'\n';
    fs.writeFileSync(cleaned(next),body,{mode:0o600});
    next.cleanHash=hash(body);
    progress(0,rows.length);
    const report=await scanBook(cleaned(next),rows,progress,signal);
    signal.throwIfAborted();
    const results=adjusted?remapReviews(previous,readRows(previous),rows,report.edits):[];
    const reviewed=new Set(results.map(r=>r.id));
    const batches=reviewBatches(rows,report.edits.filter(e=>!reviewed.has(e.id)));
    const worst=reviewSummary(report.edits,Object.fromEntries(report.edits.map(e=>[e.id,'skip'])),next.chars);
    Object.assign(next,report,{status:'ready',results,reusedReviews:results.length,batches:batches.length,
      worstCase:{sentences:worst.excluded.length,removed:worst.removed},
      contextChars:batches.flat().reduce((n,e)=>n+size(e.text),0),
      progress:{current:rows.length,total:rows.length}});
    save(next);
    for(const k of Object.keys(job)) if(!(k in next)) delete job[k];
    Object.assign(job,next);
  });
}

// A boundary review proposes edits only. The owner must explicitly apply
// changes before they can affect the text or train/validation/test partitions.
async function checkWorks(job,cfg,signal) {
  const lines=JSON.parse(fs.readFileSync(paragraphsFile(job),'utf8'));
  const plan=workCandidates(lines,sourceText(job),job.name,job.bounds);
  const reviewer=makeSceneReviewer({folder:folder(job.id),cfg,signal});
  const checked=await reviewWorks(plan,reviewer);
  signal.throwIfAborted();
  const key=list=>JSON.stringify(list.map(s=>[s.line,s.heading]));
  const conflict=checked.decisions.some(d=>d.decision==='uncertain') || key(checked.starts)!==key(job.bounds);
  job.workCheck={...checked,conflict,model:reviewer.stats.models};
  return conflict;
}

function reviewBoundaries(job,body) {
  const review=channel();
  if(!review || body.consent!==true || body.channelVersion!==review.version) throw Error('请确认边界复核渠道、费用和外发范围');
  return launch(job,'reviewing',{op:'review',channelVersion:review.version},async signal=>{
    const cfg=getEditorBrainConfigForServer();
    if(reviewChannel(cfg)?.version!==review.version) throw Error('复核渠道已变更，请重新确认');
    await checkWorks(job,cfg,signal);
    job.status='paused';
    save(job);
  });
}

export function startBook(userId,body) {
  const filename=path.basename(String(body.filename||''));
  const encoding=body.encoding || 'utf-8';
  if (!/\.txt$/i.test(filename) || !['utf-8','utf-16le','utf-16be','gb18030'].includes(encoding) ||
      typeof body.base64!=='string' || !body.base64) throw Error('请选择 TXT 原件');
  const bytes=Buffer.from(body.base64,'base64');
  if (bytes.toString('base64')!==body.base64) throw Error('TXT 上传不完整');
  const sha256=hash(bytes);
  const id=hash(JSON.stringify([userId,sha256,encoding]));
  const prev=readOwnedJob(userId,id);
  if (prev) {
    // Only an upload with the same owner, bytes and encoding can recover a
    // removed task. Keep its review decisions and dataset IDs intact.
    if (prev.deletedAt) {
      delete prev.deletedAt;
      save(prev);
    }
    return view(prev);
  }
  fs.mkdirSync(folder(id),{recursive:true,mode:0o700});
  if (!fs.existsSync(original(id))) fs.writeFileSync(original(id),bytes,{flag:'wx',mode:0o600});
  const job={id,userId,filename,encoding,sha256,version:2,
    name:String(body.name||filename.replace(/\.txt$/i,'')).trim().slice(0,150),
    tags:Array.isArray(body.tags)?body.tags.filter(t=>typeof t==='string').slice(0,16):[]};
  return scan(job);
}

function params(body) {
  const cutoffLen=Number(body.cutoffLen??1800);
  const targetModel=String(body.targetModel||DEFAULT_BASE_MODEL).trim();
  const minQualityScore=Number(body.minQualityScore??3);
  if (!Number.isInteger(cutoffLen)||cutoffLen<256||cutoffLen>16384||
      !/^Qwen\/Qwen3-[\w.-]+$/.test(targetModel) || ![1,2,3,4,5].includes(minQualityScore))
    throw Error('请检查 Qwen3 型号、长度上限和质量分数');
  if (!['worker','editor_api'].includes(body.provider)) throw Error('请选择剧情提炼渠道');
  return {provider:body.provider,cutoffLen,targetModel,minQualityScore,
    styleHint:String(body.styleHint||'').trim().slice(0,500),bookTheme:String(body.bookTheme||'').trim().slice(0,500),
    mixGeneralReplay:body.mixGeneralReplay===true};
}

function insertDataset(job,d,tags,now) {
  const labels=[...new Set([d.format==='text_cpt'?'CPT':'SFT','校订',...tags,...(job.group?['作品隔离',job.group.plan.slice(0,8)]:[])])];
  db.prepare('INSERT INTO datasets (id,user_id,name,filename,format,file_path,sample_count,total_chars,avg_chars,preview_json,tags_json,created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)')
    .run(d.id,job.userId,d.name,d.filename,d.format,d.filePath,d.sampleCount,d.totalChars,d.avgChars,
      JSON.stringify(d.preview),JSON.stringify(labels),now);
}

const renderedVersion=(sft,stats,digest)=>({id:sft.id,count:sft.sampleCount,maxTokens:stats.maxTokens,
  replay:stats.mixedReplayCount,...stats.budget,digest});

function publish(job,cpt,sft,synthStats) {
  const first=renderedVersion(sft,synthStats,hash(fs.readFileSync(sft.filePath)));
  const now=Date.now();
  db.exec('BEGIN IMMEDIATE');
  try {
    for (const d of [cpt,sft]) insertDataset(job,d,cpt.tags,now);
    const committed={...job,status:'done',synthStats,cptId:cpt.id,sftId:sft.id,cptCount:cpt.sampleCount,sftCount:sft.sampleCount,
      renderings:[first]};
    save(committed);
    db.exec('COMMIT');
    Object.assign(job,committed);
  } catch(err) {db.exec('ROLLBACK');throw err;}
}

// A local rerender is never a second extraction. Preserve the original pair
// and record the exact tokenizer, template and digest for every derivative.
const rendering=new Set();
async function rerenderBook(job,body) {
  if(job.status!=='done'||!job.sceneVersion||!job.source||job.source.id!==job.cptId)
    throw Error('只有已完成场景审核的整本任务才能另存 SFT');
  if(rendering.has(job.id)) throw Error('正在按新预算构建，请稍后查看结果');
  const options=params({...job.params,targetModel:body.targetModel,cutoffLen:body.cutoffLen});
  const raw=fs.readFileSync(job.source.filePath);
  if(hash(raw)!==job.source.sha) throw Error('校订 CPT 已变化，无法核对原文位置');
  const rows=raw.toString('utf8').trim().split('\n').map(s=>JSON.parse(s));
  const {items}=JSON.parse(fs.readFileSync(path.join(revisionDir(job),'scene-log.json'),'utf8'));
  rendering.add(job.id);
  let budget;
  try {
    budget=await createBudget(options);
    const {records,synthStats}=await renderApprovedSamples({rows,sourceId:job.cptId,items,
      count:job.synthStats.keptNovelSamples,options,budget,group:job.group});
    const digest=hash(records.map(r=>JSON.stringify(r)).join('\n')+'\n');
    const versions=job.renderings||[];
    const exists=db.prepare('SELECT file_path FROM datasets WHERE id=? AND user_id=?');
    const prior=versions.find(r=>{
      if(r.digest!==digest) return false;
      const file=exists.get(r.id,job.userId)?.file_path;
      return file && fs.existsSync(file) && hash(fs.readFileSync(file))===digest;
    });
    if(prior) return {job:view(job),version:prior,reused:true};
    const label=job.name+' · SFT · '+options.targetModel.split('/').at(-1)+' · '+options.cutoffLen+
      (job.group?' · '+job.group.plan.slice(0,8):'');
    const saved=saveDatasetRecords({userId:job.userId,name:label,filename:label+'.jsonl',format:'messages',records});
    const version=renderedVersion(saved,synthStats,digest);
    db.exec('BEGIN IMMEDIATE');
    try {
      insertDataset(job,saved,job.source.tags,Date.now());
      job.renderings=[...versions,version];
      save(job);
      db.exec('COMMIT');
    } catch(err) {db.exec('ROLLBACK');throw err;}
    return {job:view(job),version,reused:false};
  } finally {
    budget?.close();
    rendering.delete(job.id);
  }
}

// A partially planned book can only contribute its sealed, cached prefix.
// The final unsealed scene is left for the next real boundary decision.
async function readyScenes(job,cfg,signal) {
  if(job.source) {
    if(job.sceneVersion!==SCENE_VERSION||job.sceneChannel!==reviewChannel(cfg)?.version)return [];
    const bytes=fs.readFileSync(job.source.filePath);
    if(hash(bytes)!==job.source.sha)throw Error('已保存的场景副本有变更');
    return bytes.toString('utf8').trim().split('\n').map(line=>JSON.parse(line));
  }
  if(!job.pendingSourceId || !job.hasArchive)return [];
  const choices=Object.fromEntries(job.results.map(r=>[r.id,r.decision==='uncertain'?'skip':r.decision]));
  const retained=prepareCopy(readRows(job),job.edits,choices).rows;
  const archive=path.join(revisionDir(job),'retained.jsonl');
  if(hash(retained.map(r=>JSON.stringify(r)).join('\n')+'\n')!==hash(fs.readFileSync(archive)))
    throw Error('校订原文与断点不符');
  const {rows}=groupBook(sceneInput(retained).cleaned,job.id);
  const reviewer=makeSceneReviewer({folder:folder(job.id),cfg,signal,cacheOnly:true});
  const prefix=[];
  try {
    await planBookScenes({rows,retained,reviewer,onRows:batch=>{
      for(const r of batch)if(r.bookScene.decision!=='hold')prefix.push(r);
    }});
  } catch(err) {
    if(err.code!=='SCENE_CACHE_MISS')throw err;
  }
  return prefix;
}

function previewRoot(job,schedule,options) {
  if(!schedule?.previewAhead || options.provider!=='worker')return;
  const key=hash(JSON.stringify(['preview-v1',SCENE_VERSION,job.cleanHash,job.boundaryHash,
    schedule.plotModel,options.styleHint,options.bookTheme]));
  return path.join(revisionDir(job),'gpu-preview',key);
}

// Pending corrections may affect the work hash and therefore the held-out
// split. For small sets check all outcomes. Defer ambiguous larger sets.
export function provisionalInput(job,rows) {
  const done=reviewedIds(rows,job.edits,job.results);
  const pending=job.edits.filter(e=>!done.has(e.id));
  const choices=Object.fromEntries(job.results.map(r=>[r.id,r.decision==='uncertain'?'skip':r.decision]));
  for(const e of pending)choices[e.id]='skip';
  const copy=()=>{
    const retained=prepareCopy(rows,job.edits,choices).rows;
    return {retained,rows:groupBook(sceneInput(retained).cleaned,job.id).rows};
  };
  const result=copy();
  if(!pending.length || new Set(rows.map(r=>r.bookWork?.index)).size<3)return result;
  if(pending.length>3)return {retained:[],rows:[]};
  const safe=new Set(result.rows.map(r=>r.bookWork.index));
  function examine(i) {
    if(!safe.size)return;
    if(i===pending.length) {
      const eligible=new Set(copy().rows.map(r=>r.bookWork.index));
      for(const index of safe)if(!eligible.has(index))safe.delete(index);
      return;
    }
    const e=pending[i];
    for(const action of e.after?['skip','keep','correct']:['skip','keep']){
      choices[e.id]=action;
      examine(i+1);
    }
  }
  examine(0);
  result.rows=result.rows.filter(r=>safe.has(r.bookWork.index));
  return result;
}

async function cutWithoutAlignment(job,request,signal,reviewUntil,progress) {
  if(job.source)return;
  if(!request.sceneConsent || !request.consent || request.reviewOnly || job.params.provider!=='worker')
    throw Error('未授权场景切分');
  const cfg={...getEditorBrainConfigForServer(),reviewUntil,cutsOnly:true};
  if(reviewChannel(cfg)?.version!==request.channelVersion)throw Error('切分渠道已变化');
  const {rows,retained}=provisionalInput(job,readRows(job));
  if(!rows.length)return;
  const reviewer=makeSceneReviewer({folder:folder(job.id),cfg,signal});
  await planBookScenes({rows,retained,reviewer,progress});
}

// The head keeps its FIFO slot. Finish sealed scenes first, then visit
// authorised local preview jobs in the same order, one book at a time.
async function draftWindow(job,request,signal,resumeAt,progress,recovering) {
  const schedule=request.schedule;
  const before={...job.progress};
  delete before.draftWindow;
  const entries=sftQueue.scheduledBooks();
  const head=entries[0];
  if(!head || head.key!=='book:'+job.id)throw Error('预提炼队首已变化');
  const eligible=entry=>{
    const s=entry.schedule;
    const preview=schedule?.previewAhead===true && s?.previewAhead===true && entry.canPreview?.();
    return !entry.controller.signal.aborted && entry.draft && (entry.hasScenes() || preview) &&
      (entry===head || (schedule.draftAhead===true && s?.draftAhead===true &&
        s.batchId===schedule.batchId && s.plotModel===schedule.plotModel &&
        JSON.stringify(s.reviewBreaks)===JSON.stringify(schedule.reviewBreaks) &&
        JSON.stringify(boundIds(s))===JSON.stringify(boundIds(schedule))));
  };
  const books=entries.filter(eligible).sort((a,b)=>Number(!!b.hasScenes())-Number(!!a.hasScenes()));
  let prior=0,skipped=0;
  const show=(bookName,current,total,drafted,remainingBooks,operation)=>progress(before.current,before.total,
    {...before,draftWindow:{bookName,resumeAt,current,total,drafted:prior+drafted,remainingBooks,
      operation,recovering,skipped,waiting:false}});
  show(job.name,0,0,0,books.length);
  save(job);
  for(const [index,entry] of books.entries()) {
    signal.throwIfAborted();
    if(!eligible(entry))continue;
    const local=AbortSignal.any([signal,entry.controller.signal]);
    let count=0;
    try {
      await entry.draft(local,(current,total,drafted,operation)=>{
        count=drafted;
        if(total>0)show(entry.bookName,current,total,drafted,books.length-index-1,operation);
      });
    } catch(err) {
      signal.throwIfAborted();
      if(entry===head && entry.hasScenes())throw err;
      if(!entry.controller.signal.aborted)console.warn('[Edda Preview] deferred book at batch position',entries.indexOf(entry)+1);
      // A cancelled or stale later book cannot block the reviewed FIFO
      // head. Its original request will still have to pass normal checks.
      if(!entry.controller.signal.aborted)skipped++;
    }
    prior+=count;
  }
  signal.throwIfAborted();
  Object.assign(job.progress.draftWindow,{waiting:true,remainingBooks:0,skipped});
  save(job);
}

// Count and run exactly the same sealed scenes. This path can only read
// existing scene receipts. A missing right neighbour stays unsealed.
export async function cachedDraftInput(job,request,cfg,signal) {
  const {schedule}=request;
  const provisional=!job.source && !job.pendingSourceId;
  if(provisional && (!schedule?.previewAhead || !request.sceneConsent || !request.consent || request.reviewOnly))return;
  if(!provisional && job.results.length!==job.edits.length)return;
  if(job.workCheck?.conflict&&!job.workCheck.confirmed)return;
  if(request.channelVersion!==reviewChannel(cfg)?.version || hash(fs.readFileSync(original(job.id)))!==job.sha256 ||
      hash(fs.readFileSync(cleaned(job)))!==job.cleanHash)throw Error('预提炼前检测到渠道、原文或底稿变更');
  const options=params(job.params);
  const root=previewRoot(job,schedule,options);
  let rows;
  if(provisional) {
    if(!root)return;
    const input=provisionalInput(job,readRows(job));
    if(!input.rows.length)return;
    // Only sealed DeepSeek boundaries. Unavailable or unconfirmed spans
    // remain gaps until a later pass, never locally classified.
    rows=[];
    const reviewer=makeSceneReviewer({folder:folder(job.id),cfg,signal,cacheOnly:true});
    try {
      await planBookScenes({...input,reviewer,onRows:batch=>{
        for(const r of batch)if(!r.bookScene.skip)rows.push(r);
      }});
    } catch(e){if(e.code!=='SCENE_CACHE_MISS')throw e;}
  } else {
    reviewedIds(readRows(job),job.edits,job.results);
    rows=await readyScenes(job,cfg,signal);
  }
  if(!rows.length)return;
  return {rows,sourceId:job.source?.id||job.pendingSourceId,
    previewDir:root && path.join(root,'plots'),provisional,options,
    legacyIds:[job.legacySource?.id,...(job.legacySources||[])].filter(Boolean)};
}

async function draftDuringBreak(job,request,workerHub,signal,show) {
  const {schedule}=request;
  const cfg=getEditorBrainConfigForServer();
  let budget;
  try {
    const input=await cachedDraftInput(job,request,cfg,signal);
    if(!input)return;
    const {provisional,options}=input;
    const {complete,plotWindow}=bookServices(workerHub,{id:job.userId},true,schedule);
    await waitForInference(workerHub,signal,schedule.workerId,schedule);
    budget=await createBudget(options);
    await prepareGpuDrafts({...input,
      budget,complete,signal,width:plotWindow(),progress:(i,n,k)=>show(i,n,k,provisional?'preview':'sealed')});
  } finally {
    budget?.close();
  }
}

export function confirmBook(job,body,{complete,notify,plotWindow=()=>1,recoveryHub,schedule}) {
  if (job.status==='done'||running.has(job.id)) return view(job);
  if (!job.edits) return scan(job);
  if (job.status==='excluded') return view(job);
  if (hash(fs.readFileSync(cleaned(job)))!==job.cleanHash) throw Error('校对底稿已改变，未开始复核');
  if (job.bounds?.some(b=>b.duplicate)) throw Error('检测到重复作品，请检查边界或上传去重的副本');
  if ((job.bounds?.length>1 || body.boundaryHash) && body.boundaryHash!==job.boundaryHash)
    throw Error('请核对最新作品边界后确认');
  const options=params(body);
  const review=channel();
  const pending=job.results.length<job.edits.length;
  if (job.workCheck?.conflict && !job.workCheck.confirmed && body.keepBounds!==true)
    throw Error('请应用边界建议，或明确选择沿用当前边界');
  const check=body.workConsent===true && !job.workCheck && !!job.boundaryScope?.count && !job.manualBounds;
  const external=check || pending || body.reviewOnly!==true;
  if (external && !review) throw Error('请管理员启用 DeepSeek 编辑脑并检查 HTTPS 地址和模型名。未外发正文。');
  if (external && (body.channelVersion!==review.version || body.consent!==true))
    throw Error('请核对 DeepSeek 渠道、外发范围和费用提示后确认');
  if (body.reviewOnly!==true && body.sceneConsent!==true)
    throw Error('请确认场景切分和剧情核对的 DeepSeek 外发范围后再继续');
  const rows=readRows(job);
  if (job.bounds?.length>=3) groupBook(sceneInput(rows).cleaned,job.id);
  job.params=options;
  if(schedule && (options.provider!=='worker'||body.reviewOnly))throw Error('请核对提炼渠道');
  const request={op:'confirm',schedule,resume:!!recoveryHub,channelVersion:review?.version,consent:body.consent===true,
    reviewOnly:body.reviewOnly===true,sceneConsent:body.sceneConsent===true,
    workConsent:body.workConsent===true,keepBounds:body.keepBounds===true};
  return launch(job,pending||check?'reviewing':'extracting',request,async(signal,progress,reviewUntil,pass)=>{
    if(job.progress.draftWindow) {
      delete job.progress.draftWindow;
      save(job);
    }
    const cfg={...getEditorBrainConfigForServer(),reviewUntil};
    if (external && reviewChannel(cfg)?.version!==review.version) throw Error('排队期间 DeepSeek 渠道已变更，请重新确认外发范围。');
    if (hash(fs.readFileSync(cleaned(job)))!==job.cleanHash) throw Error('排队期间校对底稿已改变，请重新检查');
    const waitForNode=async(active=signal)=>{
      if(!pass && recoveryHub && options.provider==='worker' && !recoveryHub.pickInferenceWorker({workerId:schedule?.workerId,schedule})) {
        job.progress.waitingForWorker=true;save(job);
        await waitForInference(recoveryHub,active,schedule?.workerId,schedule);
        delete job.progress.waitingForWorker;save(job);
      }
    };
    if(schedule && !pass) {
      cfg.waitForNode=waitForNode;
      await waitForNode();
    }
    if (body.keepBounds===true && job.workCheck) job.workCheck.confirmed=true;
    if(check && !job.workCheck) {
      if(await checkWorks(job,cfg,signal)) {
        job.status='paused';save(job);return;
      }
      save(job);
    }
    const rows=readRows(job);
    const done=reviewedIds(rows,job.edits,job.results);
    const batches=reviewBatches(rows,job.edits.filter(e=>!done.has(e.id)));
    for (const batch of batches) {
      const items=batch.flatMap(e=>e.items);
      if (items.every(e=>done.has(e.id))) continue;
      if (items.some(e=>done.has(e.id))) throw Error('复核批次冲突，已停止处理');
      signal.throwIfAborted();
      let model;
      const results=await reviewBatch(cfg,batch,signal,value=>{model=value;});
      for (const r of results) done.add(r.id);
      job.results.push(...results.map(r=>({...r,model,channelVersion:review.version})));
      job.progress={current:job.results.length,total:job.edits.length};
      save(job);
    }
    signal.throwIfAborted();
    if (done.size!==job.edits.length || job.results.length!==job.edits.length) throw Error('复核条目不完整，未开始提炼');
    const choices=Object.fromEntries(job.results.map(r=>[r.id,r.decision==='uncertain'?'skip':r.decision]));
    const copy=prepareCopy(rows,job.edits,choices);
    job.summary=copy.summary;
    const archive=path.join(revisionDir(job),'retained.jsonl');
    fs.writeFileSync(archive,copy.rows.map(r=>JSON.stringify(r)).join('\n')+'\n',{mode:0o600});
    job.hasArchive=true;
    const {cleaned:input,removed}=sceneInput(copy.rows);
    const {rows:eligible,group,shortWorks}=groupBook(input,job.id);
    if(job.source && !job.sceneVersion) {
      // Pre-upgrade partial jobs retain their original dataset and plot IDs.
      // Match those artifacts by exact source before any new extraction.
      job.legacySource=job.source;
      delete job.source;
    }
    if (job.source && job.group?.plan!==group?.plan) throw Error('作品分组与断点不一致，未继续提炼');
    job.shortWorks=shortWorks;
    job.group=group;
    job.sceneEstimate=sceneScope(eligible);
    job.workCount=new Set(input.map(r=>r.bookWork?.index)).size-(shortWorks?.length||0);
    job.trainable=eligible.length;
    job.cptOnly=eligible.filter(r=>r.text.length<100).length;
    if (!input.length || !eligible.length) {
      job.status='excluded';
      job.error='全部片段已排除。原件保留，未调用提炼服务。';
      save(job);return;
    }
    if (body.reviewOnly===true) {job.status='reviewed';save(job);return;}
    const suffix=group?' · 作品隔离 '+group.plan.slice(0,8):'';
    const auditFile=path.join(revisionDir(job),'scene-log.json');
    const reviewLog={version:SCENE_VERSION,model:review.model,canonical:review.canonical,removed,segments:[],items:[]};
    const persistLog=()=>{
      fs.writeFileSync(auditFile+'.partial',JSON.stringify(reviewLog),{mode:0o600});
      fs.renameSync(auditFile+'.partial',auditFile);
    };
    const stopPipeline=new AbortController();
    const pipelineSignal=AbortSignal.any([signal,stopPipeline.signal]);
    const preview=previewRoot(job,schedule,options);
    const reviewer=makeSceneReviewer({folder:folder(job.id),cfg,signal:pipelineSignal});
    reviewLog.review=reviewer.stats;
    job.sceneStats=reviewer.stats;
    // Check tokenizer availability before any paid scene classification.
    const budget=await createBudget(options);
    try {
      let trainingRows,prepared={};
      signal.throwIfAborted();
      const stream=!job.source && options.provider==='worker' && (pass || plotWindow()>1);
      const loadRows=async append=>{
        if(!job.source) {
          job.status='planning';
          job.progress={current:0,total:job.sceneEstimate.batches};save(job);
          const planned=await planBookScenes({rows:eligible,retained:copy.rows,reviewer,
            progress:(n,total)=>progress(n,total,prepared),
            onRows:append && (batch=>append(batch.filter(r=>r.bookScene.decision!=='hold')))});
          pipelineSignal.throwIfAborted();
          // Keep rejected source spans in the audit trail and original only.
          // The planner already resets both neighbours around every held span.
          job.heldScenes=planned.filter(r=>r.bookScene.decision==='hold')
            .map(r=>({work:r.bookWork.index,split:r.edda?.split,...r.bookScene}));
          reviewLog.held=job.heldScenes;
          trainingRows=planned.filter(r=>r.bookScene.decision!=='hold');
          if(!trainingRows.length) {
            job.status='excluded';job.error='全部场景均待核，未发布副本。可下载校对记录查看原因。';
            save(job);return;
          }
          if(group) trainingRows[0].edda.works=group.works;
          const label=job.name+' · 校订 CPT'+suffix;
          const saved=saveDatasetRecords({userId:job.userId,name:label,filename:label+'.jsonl',tags:job.tags,
            records:trainingRows,format:'text_cpt'},job.pendingSourceId);
          const dir=saved.filePath+'.originals';
          fs.mkdirSync(dir,{mode:0o700});
          fs.linkSync(original(job.id),path.join(dir,'0'));
          fs.writeFileSync(path.join(dir,'manifest.json'),JSON.stringify([{name:job.filename,sha256:job.sha256}]),{mode:0o600});
          job.source={...saved,sha:hash(fs.readFileSync(saved.filePath))};
          delete job.pendingSourceId;
          job.sceneVersion=SCENE_VERSION;
          job.sceneChannel=review.version;
          job.sceneModel=review.model;
        } else {
          if(job.sceneVersion!==SCENE_VERSION || hash(fs.readFileSync(job.source.filePath))!==job.source.sha)
            throw Error('场景版本或训练副本已变化，未继续提炼');
          trainingRows=fs.readFileSync(job.source.filePath,'utf8').trim().split('\n').map(r=>JSON.parse(r));
        }
        reviewLog.held=job.heldScenes;
        job.trainable=trainingRows.length;
        job.cptOnly=trainingRows.filter(r=>r.bookScene.skip).length;
        reviewLog.segments=trainingRows.map(({edda,bookScene,bookWork},index)=>({
          index,work:bookWork.index,split:edda?.split,...bookScene}));
        if(job.cptOnly===trainingRows.length) {
          job.status='excluded'; job.error='没有完整且合格的场景，未发布训练副本。原件和排除原因已保留。';
          save(job);return;
        }
        job.status='extracting';job.progress={current:prepared.processed||0,total:job.trainable,...prepared};
        save(job);
      };
      if(!job.source)job.pendingSourceId??=newDatasetId();
      if(!stream) {
        await loadRows();
        if(job.status==='excluded')return;
        await waitForNode();
      }
      const inputRows=stream?[]:trainingRows;
      const result=await buildBookSamples({rows:inputRows,previewDir:preview && path.join(preview,'plots'),sourceId:job.source?.id||job.pendingSourceId,
        legacyIds:[job.legacySource?.id,...(job.legacySources||[])].filter(Boolean),options,budget,
        reviewer,complete,signal:pipelineSignal,group,audit:reviewLog.items,width:pass?16:plotWindow(),
        defer:pass?.lane.enqueue,
        produce:stream?loadRows:null,cancel:err=>stopPipeline.abort(err),
        progress:(n,total,detail)=>{
          prepared={...detail,processed:n};
          if(job.status==='planning')progress(job.progress.current,job.progress.total,prepared);
          else progress(n,job.trainable,prepared);
        }});
      signal.throwIfAborted();
      if(job.status==='excluded')return;
      if(pass) {
        if(result?.pending || pass.lane.counts().n)return {pending:true};
        if(!pass.head)return {ready:true};
      }
      // Streaming must deliver every sealed non-held row exactly once,
      // including the last row released by the planner's final flush.
      if(!result || inputRows.length!==trainingRows.length || inputRows.some((r,i)=>r!==trainingRows[i]))
        throw Error('场景流与校订副本的条目或顺序不符，未发布');
      reviewLog.coverage=result.synthStats.coverage;
      if(reviewUntil && Date.now()>=reviewUntil)throw Error('已进入 DeepSeek 暂停时段');
      if(schedule?.until && !schedule.reviewBreaks && Date.now()>=schedule.until)throw Error('已到设定时间');
      const label=job.name+' · 校订 SFT'+suffix;
      const saved=saveDatasetRecords({userId:job.userId,name:label,filename:label+'.jsonl',records:result.records,format:'messages'});
      persistLog();
      publish(job,job.source,saved,{...result.synthStats,review:reviewer.stats});
    } finally {
      budget.close();
      if (job.status!=='done') persistLog();
    }
    notify([job.cptId,job.sftId]);
  },(signal,show)=>draftDuringBreak(job,request,recoveryHub,signal,show),
    schedule?.independent && schedule.batchId && request.consent && request.sceneConsent && recoveryHub && {
      async *spares(signal) {
        const input=await cachedDraftInput(job,request,getEditorBrainConfigForServer(),signal);
        if(input)yield* bufferedDrafts(input,signal,complete,createBudget);
      },
      capacity:()=>scheduledWorkers(recoveryHub.listOnlineInferenceWorkers(),schedule)
        .reduce((n,w)=>n+plotCapacity(w),0),
      complete,available:()=>!!recoveryHub.pickInferenceWorker({workerId:schedule.workerId,schedule}),
      check:()=>{
        if(hash(fs.readFileSync(original(job.id)))!==job.sha256 || hash(fs.readFileSync(cleaned(job)))!==job.cleanHash ||
          (job.source && hash(fs.readFileSync(job.source.filePath))!==job.source.sha) ||
          reviewChannel(getEditorBrainConfigForServer())?.version!==request.channelVersion)
          throw Error('原件、训练副本或已授权渠道变化，已暂停');
      }
    });
}

function bookServices(workerHub,user,recovering=false,schedule) {
  return {
    schedule,
    recoveryHub:recovering?workerHub:undefined,
    plotWindow:()=>workerHub.plotWindow(schedule?.workerId,schedule),
    complete:(messages,opts,signal)=>workerHub.runPlotCompletion({messages,...opts,signal,workerId:schedule?.workerId,schedule}),
    notify:datasetIds=>workerHub.broadcastToAll('datasets_changed',{action:'created',datasetIds,ownerName:user.displayName,ts:Date.now()}),
  };
}

function replayBook(job,user,request,workerHub) {
  if(job.sha256!==request.sha256 || job.boundaryHash!==request.boundaryHash)
    throw Error('原文或作品边界已变化，请重新核对');
  if(request.op==='scan') return scan(job,request.starts);
  if(request.op==='review') return reviewBoundaries(job,{channelVersion:request.channelVersion,consent:true});
  if(request.op!=='confirm' || !job.params || !job.edits) throw Error('缺少已确认的处理参数，请核对后继续');
  if(hash(fs.readFileSync(original(job.id)))!==job.sha256) throw Error('TXT 文件指纹已变化，请核对原件');
  if(job.source && job.sceneVersion && (job.sceneVersion!==SCENE_VERSION ||
     hash(fs.readFileSync(job.source.filePath))!==job.source.sha)) throw Error('已保存的场景或训练副本有变化，请单独核对');
  return confirmBook(job,{...job.params,...request},bookServices(workerHub,user,true,request.schedule));
}

// Keep the original node and unexpired clock boundaries on an explicit
// resume. Only an administrator's new selection can expand the recipient set.
function continuedSchedule(previous,selection) {
  if(!previous)return selection;
  const next={...previous,...selection};
  if(selection || !(previous.draftAhead || previous.retryReview)) {
    if(!selection?.partnerId)delete next.partnerId;
    delete next.additionalIds;
    delete next.draftAhead;
    delete next.retryReview;
    delete next.previewAhead;
    delete next.independent;
    delete next.cutsDuringBreaks;
  }
  if(previous.reviewBreaks)next.reviewBreaks=previous.reviewBreaks;
  if(!selection?.until && previous.until>Date.now())next.until=previous.until;
  if(next.until<=Date.now())delete next.until;
  return next;
}

export function resumePausedBook(id,user,request,workerHub,approval,schedule) {
  const job=getJob(user.id,id);
  if(!job || job.status!=='paused' || running.has(id) || rendering.has(id))
    throw Error('任务状态已变化，请刷新列表');
  // The pre-2.3.4 maintenance list has no executable requests. Only this
  // explicit batch action can authorize the displayed channel for those jobs.
  if(!Object.keys(request).length) {
    if(!approval?.consent || !approval.channelVersion) throw Error('请先确认本次复核渠道和费用');
    if(job.sceneChannel && job.sceneChannel!==approval.channelVersion) throw Error('复核渠道已更改，请单独核对');
    request={op:'confirm',sha256:job.sha256,boundaryHash:job.boundaryHash,channelVersion:approval.channelVersion,
      consent:true,sceneConsent:true,workConsent:!!job.boundaryScope?.count,reviewOnly:false};
  }
  return replayBook(job,user,{...request,schedule:continuedSchedule(request.schedule,schedule)},workerHub);
}

export function restoreBook(id,user,request,workerHub,blocked=false) {
  const row=db.prepare('SELECT data FROM book_jobs WHERE id=? AND user_id=?').get(id,user.id);
  const job=row && JSON.parse(row.data);
  const key='book:'+id;
  if(!job || job.deletedAt || !active.has(job.status)) {forgetQueueEntry(key);return;}
  if(running.has(id)) return;
  if(blocked) {
    job.status='paused';job.error='本批前面的书未能恢复，已保留原排位和断点。';
    pauseQueueEntry(key,sftQueue,true);save(job);return false;
  }
  if(request.schedule && !request.schedule.reviewBreaks && Date.now()>=request.schedule.until) {
    job.status='paused';job.error='已到设定时间，未自动恢复。';
    pauseQueueEntry(key,sftQueue,true);save(job);return;
  }
  try {
    return replayBook(job,user,request,workerHub);
  } catch(err) {
    job.status='paused';
    job.error='未自动继续。'+err.message;
    if(request.schedule?.batchId)pauseQueueEntry(key,sftQueue,true);
    else forgetQueueEntry(key);
    save(job);
    return false;
  }
}

// Keep the source, audit files, extracted plots and published datasets intact.
export function deleteBookJob(userId,id) {
  const job=getJob(userId,id);
  if (!job) return {status:404,error:'未找到任务'};
  if (job.status==='queued' && ahead(id)>0) {
    running.get(id)?.abort();
    job.status='paused';
  }
  if (running.has(id)) return {status:409,error:'任务正在处理，请先暂停，等状态变为已暂停后再删除。'};
  if (rendering.has(id)) return {status:409,error:'正在另存 SFT，请等保存完成后再删除。'};
  save({...job,deletedAt:Date.now()});
  forgetQueueEntry('book:'+id);
  return {status:200,ok:true};
}

export async function bookEndpoint({pathname,method,req,res,user,readJsonBody,sendJson,workerHub}) {
  const match=pathname.match(/^\/api\/book-jobs(?:\/([a-f0-9]{64})(?:\/(confirm|stop|original|report|paragraphs|boundaries|retained|render))?)?$/);
  if (!match) return sendJson(res,404,{error:'未找到任务'});
  const [,id,action]=match;
  const reply=(status,body)=>{
    if(method==='POST' && status===200 && (active.has(body.status) || action==='stop')) {
      workerHub?.broadcastToAll('datasets_changed',{action:'updated',datasetIds:[],ts:Date.now()});
    }
    return sendJson(res,status,body);
  };
  try {
    if (!id && method==='POST') return reply(200,startBook(user.id,await readJsonBody(req,125*1024*1024)));
    if (!id && method==='GET') {
      const ids=db.prepare("SELECT id FROM book_jobs WHERE user_id=? AND json_extract(data,'$.deletedAt') IS NULL ORDER BY updated_at DESC").all(user.id);
      return reply(200,{jobs:ids.map(r=>view(getJob(user.id,r.id)))});
    }
    if(!id) return reply(405,{error:'不支持的操作'});
    if (method==='DELETE' && !action) {
      const {status,...result}=deleteBookJob(user.id,id);
      return reply(status,result);
    }
    const job=getJob(user.id,id);
    if (!job) return reply(404,{error:'未找到任务'});
    if (method==='GET' && action==='paragraphs' && job.bounds) {
      const lines=JSON.parse(fs.readFileSync(path.join(folder(id),'paragraphs.json'),'utf8'));
      return reply(200,{lines:lines.map(t=>t.slice(0,65))});
    }
    if (method==='GET' && action==='retained' && job.hasArchive) {
      res.writeHead(200,{'Content-Type':'application/octet-stream','Cache-Control':'private,no-store',
        'Content-Disposition':'attachment; filename=retained.jsonl'});
      return fs.createReadStream(path.join(revisionDir(job),'retained.jsonl')).pipe(res);
    }
    if (method==='POST' && action==='boundaries') {
      const body=await readJsonBody(req,256000);
      const current=getJob(user.id,id);
      if (!current) return reply(404,{error:'未找到任务'});
      if (running.has(id)||rendering.has(id)||!current.bounds||!current.edits||current.status==='done'||
          body.boundaryHash!==current.boundaryHash) throw Error('边界已更新或任务正在处理、已入库，请刷新后查看');
      if(body.review===true) return reply(200,reviewBoundaries(current,body));
      const lines=JSON.parse(fs.readFileSync(path.join(folder(id),'paragraphs.json'),'utf8'));
      if (!Array.isArray(body.starts)) throw Error('请确认篇名和起始段号');
      const starts=body.starts.map(({line,name,heading})=>({line,name,heading:heading===true}));
      const {bounds}=sectionRows(lines,starts);
      return reply(200,scan(current,bounds));
    }
    if (method==='GET' && action==='original') {
      const bytes=fs.readFileSync(original(id));
      if (hash(bytes)!==job.sha256) throw Error('原件指纹校验失败');
      res.writeHead(200,{'Content-Type':'application/octet-stream','Cache-Control':'private,no-store',
        'Content-Disposition':"attachment; filename=original.txt; filename*=UTF-8''"+encodeURIComponent(job.filename)});
      return res.end(bytes);
    }
    if (method==='GET' && action==='report') {
      const report=view(job,true);
      const log=path.join(revisionDir(job),'scene-log.json');
      if (fs.existsSync(log)) {
        report.sceneLog=JSON.parse(fs.readFileSync(log,'utf8'));
        report.sceneCoordinates='sources 指向 retained.jsonl 的零基行与 UTF-16 区间 [from,to)。items 指向场景 CPT 的行号及该行内偏移。';
      }
      if (job.cleanHash) {
        const rows=readRows(job);
        report.exclusions=job.summary?.excluded.map(e=>({...e,text:rows[e.index].text.slice(e.start,e.end)}));
        report.coordinates='清洗后原文块序号与 UTF-16 偏移，均从零开始。end 为不包含的右边界。';
      }
      return reply(200,report);
    }
    if (method==='GET' && !action) return reply(200,view(job));
    if (method==='POST' && action==='render') {
      const body=await readJsonBody(req);
      const current=getJob(user.id,id);
      if (!current) return reply(404,{error:'未找到任务'});
      const result=await rerenderBook(current,body);
      if(!result.reused) workerHub.broadcastToAll('datasets_changed',{action:'created',
        datasetIds:[result.version.id],ownerName:user.displayName,ts:Date.now()});
      return reply(200,result);
    }
    if (method==='POST' && action==='stop') {
      running.get(id)?.abort();
      return reply(200,view(getJob(user.id,id)));
    }
    if (method==='POST' && action==='confirm') {
      const body=await readJsonBody(req);
      // Re-read after the async body read so a concurrent retry cannot publish twice.
      const current=getJob(user.id,id);
      if (!current) return reply(404,{error:'未找到任务'});
      const held=db.prepare('SELECT request FROM dataset_queue WHERE task=? AND owner=? AND parked=1').get('book:'+id,user.id);
      const schedule=held && !body.reviewOnly && body.provider==='worker'?
        continuedSchedule(JSON.parse(held.request).schedule):undefined;
      const submitted=confirmBook(current,body,bookServices(workerHub,user,!!schedule,schedule));
      return reply(200,submitted);
    }
    return reply(405,{error:'不支持的操作'});
  } catch(err){return reply(400,{error:err.message});}
}
