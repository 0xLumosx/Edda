import {statSync} from 'node:fs';
import { db, DEFAULT_BASE_MODEL, getEditorBrainConfigForServer } from './db.mjs';
import {hash} from './plotStore.mjs';
import {saveQueueEntry,forgetQueueEntry,pauseQueueEntry,clearHeldEntry,parkedBooks,waitForInference} from './datasetQueueState.mjs';
import { synthesizeMemoryAlignedSft, clearSynthCheckpoint } from './memory.mjs';
import { scanQueue, sftQueue } from './sftQueue.mjs';
import {withBookProgress} from './bookProgress.mjs';
import {reframeSft} from './reframeSft.mjs';

export const activeSynthJobs = new Map();

export function queueView(userId) {
  const recent=db.prepare('SELECT data FROM sft_receipts WHERE owner_id=? ORDER BY updated_at DESC,rowid DESC LIMIT 30').all(userId)
    .map(r=>JSON.parse(r.data)).filter(r=>activeSynthJobs.get(r.id)?.userId!==userId);
  return {...withBookProgress(sftQueue.forUser(userId),sftQueue,db),scans:scanQueue.forUser(userId),parked:parkedBooks(userId),recent};
}

// Copy only declared inputs. In particular, never serialize custom endpoints,
// temporary API keys, stream handles or the whole request body.
function savedRequest(body,provider,editor,row) {
  const source=statSync(row.file_path,{throwIfNoEntry:false});
  if(!source?.isFile()) throw Error('源数据集文件缺失，请重新检查');
  const params={provider};
  for(const field of ['targetModel','cutoffLen','bookTheme','styleHint','synthMode','minQualityScore',
    'mixGeneralReplay','replayRatio','maxSamples','resume','repair','migrate','reframe']) {
    if(['boolean','string','number'].includes(typeof body[field])) params[field]=body[field];
  }
  if(Array.isArray(body.extraTags)) params.extraTags=body.extraTags.filter(t=>typeof t==='string');
  return {op:'dataset',params,source:hash(JSON.stringify([row.id,row.created_at,source.size,source.mtimeMs])),outputName:String(body.outputName||''),
    editor:editor?hash(JSON.stringify([editor.baseUrl,editor.model])):null};
}

export function submitSft({items,params,user,workerHub,stream,recovery}) {
  if (!Array.isArray(items) || !items.length || !params || typeof params!=='object') throw Error('请选择要提炼的源数据集');
  const ids=new Set();
  const migrate=params.migrate===true, repair=params.repair===true;
  if(params.reframe && (params.reframe!==true || !migrate || repair || params.provider!=='worker'))
    throw Error('本地重建不能调用提炼或补提渠道');
  const provider=['editor_api','external'].includes(params.provider)?params.provider:'worker';
  const useEditor=provider==='editor_api' && (!migrate || repair);
  const config=useEditor ? getEditorBrainConfigForServer() : null;
  if (useEditor && !config.ready) throw Error('请先在「节点与权限」启用编辑脑 API');
  if (provider==='external' && (!migrate || repair) &&
      !['baseUrl','model'].every(k=>String(params.externalConfig?.[k]||'').trim())) throw Error('请填写完整的外部模型配置');
  // Validate the whole selection before accepting any job. No await between
  // checking a source and reserving it, including for legacy streaming clients.
  const jobs=items.map(({id,outputName})=>{
    if (typeof id!=='string' || ids.has(id)) throw Error('同一份数据集只能加入一次');
    ids.add(id);
    const row=db.prepare('SELECT * FROM datasets WHERE id=?').get(id);
    if (!row) throw Object.assign(Error('源数据集不存在'),{status:404});
    if (!params.reframe && JSON.parse(row.preview_json || '[]')[0]?.edda) throw Error('请从未分组的原始作品提炼，再与原文一起按作品构建训练集');
    if (migrate!==(row.format==='messages') || !['messages','text_cpt'].includes(row.format)) throw Error('原文用于提炼，Messages 用于迁移与重建');
    if (activeSynthJobs.has(id)) throw Object.assign(Error('「'+row.name+'」已在队列中，本次未重复提交'),{status:409});
    return {row,body:{...params,outputName}};
  });
  // The endpoint and model must still match when a waiting job starts.
  const editor=config && {baseUrl:config.baseUrl,model:config.model};
  {
    db.exec('BEGIN IMMEDIATE');
    try {
      for (const job of jobs) {
        if(provider==='external') {
          clearHeldEntry('dataset:'+job.row.id,user.id);
          continue;
        }
        const request=savedRequest(job.body,provider,editor,job.row);
        if(recovery && request.source!==recovery.source) throw Error('源数据集已变更，请核对后重新提炼');
        if(recovery && request.editor!==recovery.editor) throw Error('编辑脑渠道已变更，请重新确认后提炼');
        saveQueueEntry('dataset:'+job.row.id,user.id,request);
      }
      db.exec('COMMIT');
    } catch(err) {db.exec('ROLLBACK');throw err;}
  }
  stream?.open();
  for(const job of jobs) schedule({...job,user,workerHub,stream,editor,reqProvider:provider,migrate,repair,recovery});
  return {accepted:jobs.length,queue:queueView(user.id)};
}

function schedule({row,body,user,workerHub,stream,editor,reqProvider,migrate,repair,recovery}) {
  const key='dataset:'+row.id;
  const abortCtrl=new AbortController();
  abortCtrl.signal.addEventListener('abort',()=>pauseQueueEntry(key,sftQueue),{once:true});
  const sendEvt=event=>stream?.send(event);
  const jobState={
    abortCtrl,userId:user.id,datasetId:row.id,datasetName:row.name,outputName:String(body.outputName||'').trim(),
    queued:()=>sftQueue.ahead(key)>0,
    maxSamples:Number(body.maxSamples)||0,current:0,total:Math.min(Number(body.maxSamples)||row.sample_count,row.sample_count),
  };
  const meta={kind:'dataset',id:row.id,name:row.name,outputName:jobState.outputName,provider:reqProvider,migrate,...(body.reframe?{reframe:true}:{})};
  const receipt=db.prepare('INSERT OR REPLACE INTO sft_receipts (owner_id,dataset_id,data,updated_at) VALUES(?,?,?,?)');
  const record=(status,extra)=>receipt.run(user.id,row.id,JSON.stringify({...meta,status,...extra}),Date.now());
  const notify=()=>workerHub.broadcastToAll('datasets_changed',{action:'updated',datasetIds:[row.id],ownerName:user.displayName,ts:Date.now()});
  const finish=(status,extra={})=>record(status,{current:jobState.current,total:jobState.total,...extra});
  const close=()=>{
    if(!abortCtrl.signal.aborted) forgetQueueEntry(key);
    activeSynthJobs.delete(row.id);
    stream?.close();
    notify();
  };
  const pause=(waiting=false)=>{
    finish(waiting?'cancelled':'paused');
    sendEvt({type:'paused',completedCount:jobState.current,totalTarget:jobState.total});
  };
  record('interrupted');
  activeSynthJobs.set(row.id,jobState);
  sftQueue.enqueue({
    key,userId:user.id,controller:abortCtrl,
    describe:position=>({...meta,stage:position?'queued':jobState.waiting?'waiting':'extracting',progress:{
      current:jobState.current,total:jobState.total,kept:jobState.kept,reused:jobState.reused,extracted:jobState.extracted,
    }}),
    cancelled:()=>{try {pause(true);} finally {close();}},
    run:execute,
  });
  if (sftQueue.ahead(key)) sendEvt({type:'queued',ahead:sftQueue.ahead(key)});
  notify();

  async function execute() {
    let secret=body.externalConfig?.apiKey;
    try {
      if(recovery && reqProvider==='worker' && (!migrate || repair) && !workerHub.pickInferenceWorker()) {
        jobState.waiting=true;notify();
        await waitForInference(workerHub,abortCtrl.signal);
        jobState.waiting=false;
      }
      let effectiveExternal=reqProvider==='external'?body.externalConfig:null;
      if (editor) {
        const cfg=getEditorBrainConfigForServer();
        if (!cfg.ready || cfg.baseUrl!==editor.baseUrl || cfg.model!==editor.model) throw Error('排队期间编辑脑配置已变更，请重新确认渠道');
        secret=cfg.apiKey;
        effectiveExternal={...editor,apiKey:secret};
      }
      let lastBroadcastAt = 0;
      const runCompletion=body.reframe ? ()=>{throw Error('本地重建不可调用模型');} : body.synthMode==='outline_prose' && !migrate
        ? workerHub.runCompletionOnce.bind(workerHub)
        : workerHub.runPlotCompletion.bind(workerHub);
      const result = await (body.reframe ? reframeSft : synthesizeMemoryAlignedSft)({
        datasetRow: row, migrate, repair,
        userId: user.id,
        outputName: body.outputName,
        targetModel: body.targetModel || DEFAULT_BASE_MODEL,
        cutoffLen: body.cutoffLen ?? 1800,
        bookTheme: body.bookTheme,
        styleHint: body.styleHint,
        synthMode: body.synthMode === 'outline_prose' ? 'outline_prose' : 'style_rewrite',
        minQualityScore: body.minQualityScore !== undefined ? Number(body.minQualityScore) : 3,
        mixGeneralReplay: body.mixGeneralReplay !== false,
        replayRatio: body.replayRatio !== undefined ? Number(body.replayRatio) : 0.2,
        maxSamples: body.maxSamples,
        provider: reqProvider,
        externalConfig: effectiveExternal,
        resume: body.resume !== false,
        retainUntilPublished:true,
        onFreshStart:()=>{
          if(reqProvider!=='external' && !abortCtrl.signal.aborted)
            saveQueueEntry(key,user.id,savedRequest({...body,resume:true},reqProvider,editor,row));
        },
        signal: abortCtrl.signal,
        plotWindow:body.reframe ? 1 : workerHub.plotWindow(),
        runWorkerCompletion: (messages, opts = {}) => runCompletion({
            messages,
            bulk:opts.bulk,
            temperature: opts.temperature ?? 0.3,
            maxTokens: opts.maxTokens ?? 2200,
            enableThinking: false,
            signal: abortCtrl.signal,
          }),
        onProgress: (p) => {
          jobState.current = Number(p.completed ?? p.current ?? jobState.current);
          jobState.kept = p.keptCount ?? jobState.kept;
          jobState.extracted = p.extracted ?? jobState.extracted;
          jobState.reused = p.reused ?? jobState.reused;
          jobState.total = Number(p.total ?? jobState.total);
          sendEvt({ type: 'progress', ...p });
          const nowTs = Date.now();
          if (nowTs - lastBroadcastAt >= 4000) {
            lastBroadcastAt = nowTs;
            workerHub.broadcastToAll('datasets_changed', {
              action: 'updated',
              datasetIds: [row.id],
              ownerName: user.displayName,
              ts: nowTs,
            });
          }
        },
      });

      if (result.paused) {
        jobState.current=result.completedCount;
        jobState.total=result.totalTarget;
        pause();return;
      }
      const saved = result.saved;
      const now = Date.now();
      // A rebuilt copy must not double a tag-based run's training data.
      const inheritedTags = body.reframe ? ['本地重建 SFT'] : JSON.parse(row.tags_json || '[]');
      const extraTags = Array.isArray(body.extraTags)
        ? body.extraTags.map((t) => String(t || '').trim().slice(0, 24)).filter(Boolean)
        : [];
      const mergedTags = [];
      const seenTag = new Set();
      for (const t of [...inheritedTags, ...extraTags]) {
        const k = t.toLowerCase();
        if (!seenTag.has(k)) {
          seenTag.add(k);
          mergedTags.push(t);
        }
      }
      // Insertion, completion receipt and dequeue must survive a crash together.
      db.exec('BEGIN IMMEDIATE');
      try {
        db.prepare(
          `INSERT INTO datasets
           (id, user_id, name, filename, format, file_path, sample_count, total_chars, avg_chars, preview_json, tags_json, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
        ).run(
          saved.id,
          user.id,
          saved.name,
          saved.filename,
          saved.format,
          saved.filePath,
          saved.sampleCount,
          saved.totalChars,
          saved.avgChars,
          JSON.stringify(saved.preview),
          JSON.stringify(mergedTags),
          now
        );
        const stats=result.synthStats;
        finish('done',{outputName:saved.name,count:saved.sampleCount,stats:stats && {...stats,cutoffLen:body.cutoffLen??1800,failures:stats.failures?.slice(0,4),budgetErrors:undefined,budget:undefined}});
        forgetQueueEntry(key);
        db.exec('COMMIT');
      } catch(err) {db.exec('ROLLBACK');throw err;}
      if (!body.reframe) clearSynthCheckpoint(row.id);
      workerHub.broadcastToAll('datasets_changed', {
        action: 'created',
        datasetIds: [saved.id],
        ownerName: user.displayName,
        ts: now,
      });

      sendEvt({
        type: 'done',
        synthStats: result.synthStats || null,
        dataset: {
          id: saved.id,
          ownerId: user.id,
          ownerName: user.displayName,
          isOwner: true,
          name: saved.name,
          filename: saved.filename,
          format: saved.format,
          sampleCount: saved.sampleCount,
          totalChars: saved.totalChars,
          avgChars: saved.avgChars,
          preview: saved.preview,
          tags: mergedTags,
          createdAt: now,
        },
      });
    } catch (err) {
      if (abortCtrl.signal.aborted) pause();
      else {
        let error=String(err?.message || '反向提炼失败');
        if(secret) error=error.replaceAll(String(secret),'***');
        error=error.slice(0,360);
        finish('failed',{error});
        sendEvt({type:'error',error});
      }
    } finally {close();}
  }
}
