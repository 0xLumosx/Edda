import fs from 'node:fs';
import path from 'node:path';
import {db,DATA_DIR,DEFAULT_BASE_MODEL,getEditorBrainConfigForServer} from './db.mjs';
import {cleanRawNovelText,saveDatasetRecords} from './datasets.mjs';
import {scanBook,prepareCopy,size} from './bookProof.mjs';
import {reviewBatch,reviewBatches,reviewChannel} from './deepseekReview.mjs';
import {hash} from './plotStore.mjs';
import {reviewSummary} from '../src/lib/bookReview.ts';
import {createBudget} from './sftBudget.mjs';
import {SCENE_VERSION,sceneInput,sceneScope,makeSceneReviewer,planBookScenes} from './scenePlanner.mjs';
import {buildBookSamples,renderApprovedSamples} from './sceneTraining.mjs';

import {paragraphs,detectWorks,sectionRows,groupBook} from './anthology.mjs';

const running=new Map();
let scanQueue=Promise.resolve();
const folder=id=>path.join(DATA_DIR,'book-jobs',id);
const original=id=>path.join(folder(id),'original.txt');
const cleaned=id=>path.join(folder(id),'cleaned.jsonl');
const readRows=id=>fs.readFileSync(cleaned(id),'utf8').trim().split('\n').map(s=>JSON.parse(s));
const active=new Set(['scanning','reviewing','planning','extracting']);
const channel=()=>reviewChannel(getEditorBrainConfigForServer());

function save(job) {
  db.prepare('INSERT INTO book_jobs VALUES (?,?,?,?) ON CONFLICT(id) DO UPDATE SET data=excluded.data,updated_at=excluded.updated_at')
    .run(job.id,job.userId,JSON.stringify(job),Date.now());
}

export function getJob(userId,id) {
  const row=db.prepare('SELECT data FROM book_jobs WHERE id=? AND user_id=?').get(id,userId);
  if (!row) return null;
  const job=JSON.parse(row.data);
  if (!running.has(id) && active.has(job.status)) {
    job.status='paused';
    job.error='服务已重新启动，可从已完成步骤继续。';
  }
  return job;
}

function view(job,detail=false) {
  const {edits,results,summary,source,legacySource,heldScenes, ...publicJob}=job;
  return {...publicJob,heldSceneCount:heldScenes?.length||0,candidates:edits?.length||0,reviewed:results?.length||0,
    summary:summary && {...summary,excluded:undefined,excludedCount:summary.excluded.length},
    ...(detail?{edits,results,summary}:{}),channel:channel()};
}

function launch(job,stage,run) {
  const ctrl=new AbortController();
  const {signal}=ctrl;
  const id=job.id;
  job.status=stage;job.error='';job.progress={current:0,total:0};
  save(job);
  running.set(id,ctrl);
  let last=0;
  const progress=(current,total)=>{
    job.progress={current,total};
    if (Date.now()-last>1100) {last=Date.now();save(job);}
  };
  const work=async()=>{
    try {
      signal.throwIfAborted();
      await run(signal,progress);
    } catch (err) {
      job.status=signal.aborted?'paused':'failed';
      job.error=signal.aborted?'已暂停，可继续处理。':String(err.message||'处理失败').slice(0,350);
      save(job);
    } finally {running.delete(id);}
  };
  if (stage==='scanning') scanQueue=scanQueue.then(work,work);
  else setImmediate(work);
  return view(job);
}

function scan(job,adjusted) {
  return launch(job,'scanning',async(signal,progress)=>{
    const bytes=fs.readFileSync(original(job.id));
    if (hash(bytes)!==job.sha256) throw Error('TXT 文件指纹已变化');
    let text;
    try {text=new TextDecoder(job.encoding,{fatal:true}).decode(bytes);} catch {throw Error('请检查原件的字符编码');}
    const result=cleanRawNovelText(text,{enabled:true,reviewOCR:true});
    const lines=paragraphs(result.text);
    const starts=adjusted||job.bounds||detectWorks(lines,text,job.name);
    const {rows,bounds}=sectionRows(lines,starts);
    fs.writeFileSync(path.join(folder(job.id),'paragraphs.json'),JSON.stringify(lines),{mode:0o600});
    job.bounds=bounds;
    job.paragraphCount=lines.length;
    job.boundaryHash=hash(JSON.stringify(bounds));
    if (!rows.length) throw Error('清洗后没有可用正文，原始 TXT 仍可下载');
    job.cleaning=result.stats;
    job.chunks=rows.length;
    job.chars=rows.reduce((n,r)=>n+size(r.text),0);
    if(!bounds.some(b=>b.duplicate)) {
      try {
        const planned=groupBook(sceneInput(rows).cleaned,job.id);
        job.sceneEstimate=sceneScope(planned.rows);
      } catch { job.sceneEstimate=null; } // Allow the author to fix an ambiguous boundary.
    }
    const body=rows.map(r=>JSON.stringify(r)).join('\n')+'\n';
    fs.writeFileSync(cleaned(job.id),body,{mode:0o600});
    job.cleanHash=hash(body);
    progress(0,rows.length);
    const report=await scanBook(cleaned(job.id),rows,progress,signal);
    signal.throwIfAborted();
    const batches=reviewBatches(rows,report.edits);
    const worst=reviewSummary(report.edits,Object.fromEntries(report.edits.map(e=>[e.id,'skip'])),job.chars);
    Object.assign(job,report,{status:'ready',results:[],batches:batches.length,
      worstCase:{sentences:worst.excluded.length,removed:worst.removed},
      contextChars:batches.flat().reduce((n,e)=>n+size(e.text),0),
      progress:{current:rows.length,total:rows.length}});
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
  const prev=getJob(userId,id);
  if (prev) return view(prev);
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
  const {items}=JSON.parse(fs.readFileSync(path.join(folder(job.id),'scene-log.json'),'utf8'));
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

export function confirmBook(job,body,{complete,notify}) {
  if (job.status==='done'||running.has(job.id)) return view(job);
  if (!job.edits) return scan(job);
  if (job.status==='excluded') return view(job);
  if (hash(fs.readFileSync(cleaned(job.id)))!==job.cleanHash) throw Error('校对底稿已改变，未开始复核');
  if (job.bounds?.some(b=>b.duplicate)) throw Error('检测到重复作品，请检查边界或上传去重的副本');
  if ((job.bounds?.length>1 || body.boundaryHash) && body.boundaryHash!==job.boundaryHash)
    throw Error('请核对最新作品边界后确认');
  const options=params(body);
  const cfg=getEditorBrainConfigForServer();
  const review=reviewChannel(cfg);
  const pending=job.results.length<job.edits.length;
  const external=pending || body.reviewOnly!==true;
  if (external && !review) throw Error('请管理员启用 DeepSeek 编辑脑并检查 HTTPS 地址和模型名。未外发正文。');
  if (external && (body.channelVersion!==review.version || body.consent!==true))
    throw Error('请核对 DeepSeek 渠道、外发范围和费用提示后确认');
  if (body.reviewOnly!==true && body.sceneConsent!==true)
    throw Error('请确认场景切分和剧情核对的 DeepSeek 外发范围后再继续');
  const rows=readRows(job.id);
  if (job.bounds?.length>=3) groupBook(sceneInput(rows).cleaned,job.id);
  const batches=reviewBatches(rows,job.edits);
  job.params=options;
  return launch(job,pending?'reviewing':'extracting',async(signal,progress)=>{
    const done=new Set(job.results.map(r=>r.id));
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
    if (done.size!==job.edits.length) throw Error('复核条目不完整，未开始提炼');
    const choices=Object.fromEntries(job.results.map(r=>[r.id,r.decision==='uncertain'?'skip':r.decision]));
    const copy=prepareCopy(rows,job.edits,choices);
    job.summary=copy.summary;
    const archive=path.join(folder(job.id),'retained.jsonl');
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
    const auditFile=path.join(folder(job.id),'scene-log.json');
    const reviewLog={version:SCENE_VERSION,model:review.model,canonical:review.canonical,removed,segments:[],items:[]};
    const persistLog=()=>fs.writeFileSync(auditFile,JSON.stringify(reviewLog),{mode:0o600});
    const reviewer=makeSceneReviewer({folder:folder(job.id),cfg,signal});
    reviewLog.review=reviewer.stats;
    // Check tokenizer availability before any paid scene classification.
    const budget=await createBudget(options);
    try {
      let trainingRows;
      if(!job.source) {
        job.status='planning';
        job.progress={current:0,total:job.sceneEstimate.batches};save(job);
        const planned=await planBookScenes({rows:eligible,retained:copy.rows,reviewer,progress});
        signal.throwIfAborted();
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
          records:trainingRows,format:'text_cpt'});
        const dir=saved.filePath+'.originals';
        fs.mkdirSync(dir,{mode:0o700});
        fs.linkSync(original(job.id),path.join(dir,'0'));
        fs.writeFileSync(path.join(dir,'manifest.json'),JSON.stringify([{name:job.filename,sha256:job.sha256}]),{mode:0o600});
        job.source={...saved,sha:hash(fs.readFileSync(saved.filePath))};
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
      job.status='extracting';job.progress={current:0,total:job.trainable};
      save(job);
      const result=await buildBookSamples({rows:trainingRows,sourceId:job.source.id,legacyId:job.legacySource?.id,options,budget,
        reviewer,complete,signal,group,progress,audit:reviewLog.items});
      signal.throwIfAborted();
      const label=job.name+' · 校订 SFT'+suffix;
      const saved=saveDatasetRecords({userId:job.userId,name:label,filename:label+'.jsonl',records:result.records,format:'messages'});
      persistLog();
      publish(job,job.source,saved,{...result.synthStats,review:reviewer.stats});
    } finally {
      budget.close();
      if (job.status!=='done') persistLog();
    }
    notify([job.cptId,job.sftId]);
  });
}

export async function bookEndpoint({pathname,method,req,res,user,readJsonBody,sendJson,workerHub}) {
  const match=pathname.match(/^\/api\/book-jobs(?:\/([a-f0-9]{64})(?:\/(confirm|stop|original|report|paragraphs|boundaries|retained|render))?)?$/);
  const reply=(status,body)=>sendJson(res,status,body);
  if (!match) return reply(404,{error:'未找到任务'});
  const [,id,action]=match;
  try {
    if (!id && method==='POST') return reply(200,startBook(user.id,await readJsonBody(req,125*1024*1024)));
    if (!id && method==='GET') {
      const ids=db.prepare('SELECT id FROM book_jobs WHERE user_id=? ORDER BY updated_at DESC').all(user.id);
      return reply(200,{jobs:ids.map(r=>view(getJob(user.id,r.id)))});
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
      return fs.createReadStream(path.join(folder(id),'retained.jsonl')).pipe(res);
    }
    if (method==='POST' && action==='boundaries') {
      const body=await readJsonBody(req,256000);
      const current=getJob(user.id,id);
      if (running.has(id)||!current?.bounds||current.source||current.results?.length||current.summary||
          body.boundaryHash!==current.boundaryHash) throw Error('边界已更新或任务已确认，请刷新后查看');
      const lines=JSON.parse(fs.readFileSync(path.join(folder(id),'paragraphs.json'),'utf8'));
      if (!Array.isArray(body.starts)) throw Error('请确认篇名和起始段号');
      const starts=body.starts.map(({line,name,heading})=>({line,name,heading:heading===true}));
      const {bounds}=sectionRows(lines,starts);
      current.bounds=bounds;
      delete current.device; delete current.edits; delete current.cleanHash;
      current.results=[];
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
      const log=path.join(folder(id),'scene-log.json');
      if (fs.existsSync(log)) {
        report.sceneLog=JSON.parse(fs.readFileSync(log,'utf8'));
        report.sceneCoordinates='sources 指向 retained.jsonl 的零基行与 UTF-16 区间 [from,to)。items 指向场景 CPT 的行号及该行内偏移。';
      }
      if (job.cleanHash) {
        const rows=readRows(id);
        report.exclusions=job.summary?.excluded.map(e=>({...e,text:rows[e.index].text.slice(e.start,e.end)}));
        report.coordinates='清洗后原文块序号与 UTF-16 偏移，均从零开始。end 为不包含的右边界。';
      }
      return reply(200,report);
    }
    if (method==='GET' && !action) return reply(200,view(job));
    if (method==='POST' && action==='render') {
      const body=await readJsonBody(req);
      const result=await rerenderBook(getJob(user.id,id),body);
      if(!result.reused) workerHub.broadcastToAll('datasets_changed',{action:'created',
        datasetIds:[result.version.id],ownerName:user.displayName,ts:Date.now()});
      return reply(200,result);
    }
    if (method==='POST' && action==='stop') {
      running.get(id)?.abort();
      return reply(200,view(job));
    }
    if (method==='POST' && action==='confirm') {
      const body=await readJsonBody(req);
      // Re-read after the async body read so a concurrent retry cannot publish twice.
      return reply(200,confirmBook(getJob(user.id,id),body,{
        complete:(messages,opts,signal)=>workerHub.runCompletionOnce({messages,...opts,signal,enableThinking:false}),
        notify:datasetIds=>workerHub.broadcastToAll('datasets_changed',{action:'created',datasetIds,ownerName:user.displayName,ts:Date.now()}),
      }));
    }
    return reply(405,{error:'不支持的操作'});
  } catch(err){return reply(400,{error:err.message});}
}
