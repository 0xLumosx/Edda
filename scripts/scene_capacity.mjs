// Run on the controller. The application's helper modules use an isolated
// EDDA_DATA_DIR. Only this read-only handle sees the production database.
import fs from 'node:fs';
import path from 'node:path';
import {DatabaseSync} from 'node:sqlite';
import {cachedDraftInput} from '../server/bookJobs.mjs';
import {boundIds} from '../server/plotRouting.mjs';
import {createBudget} from '../server/sftBudget.mjs';
import {countDrafts} from '../server/sceneCapacity.mjs';
import {hash} from '../server/plotStore.mjs';

const groups = (v)=>JSON.stringify(v);
export function capacityReader({data,batch,at,until,cards}) {
  const db=new DatabaseSync(path.join(data,'edda.db'),{readOnly:true});
  db.exec('PRAGMA busy_timeout=5000');
  const get=key=>db.prepare('SELECT value FROM settings WHERE key=?').get(key)?.value;
  const cfg={baseUrl:get('editor_api_base_url')||'https://api.deepseek.com/v1',
    model:get('editor_api_model')||'deepseek-chat',ready:get('editor_api_enabled')==='1'};
  const books=()=>{
    const list=db.prepare(`SELECT q.seq,q.request,q.parked,j.data
      FROM dataset_queue q LEFT JOIN book_jobs j ON q.task='book:'||j.id AND j.user_id=q.owner
      WHERE q.seq>=(SELECT MIN(seq) FROM dataset_queue WHERE json_extract(request,'$.schedule.batchId')=?) ORDER BY q.seq`).all(batch);
    const out=[];
    for(const {seq,request,parked,data} of list) {
      const r=JSON.parse(request),s=r.schedule;
      if(!data||parked||s?.batchId!==batch)break;
      const j=JSON.parse(data);
      if(j.deletedAt || !['queued','extracting','reviewing','planning'].includes(j.status) ||
         !s.independent || !s.cutsDuringBreaks || !s.draftAhead || !s.previewAhead ||
         !s.reviewBreaks?.some(([start,end])=>start<=at && end===until) ||
         groups(boundIds(s))!==groups(cards) || j.params?.targetModel!==s.plotModel ||
         r.op!=='confirm' || !r.sceneConsent || !r.consent || r.reviewOnly ||
         r.sha256!==j.sha256 || r.boundaryHash!==j.boundaryHash || j.params?.provider!=='worker' ||
         (j.workCheck?.conflict && !j.workCheck.confirmed) ||
         (!j.source&&!j.pendingSourceId&&j.boundaryScope?.count&&!j.workCheck&&!j.manualBounds))break;
      out.push({seq,j,r});
    }
    return out;
  };
  const budgets=new Map(),lengths=new Map();
  async function measure(prose,opts) {
    if(!budgets.has(opts.targetModel))budgets.set(opts.targetModel,await createBudget(opts));
    const b=budgets.get(opts.targetModel);
    const key=b.config.fingerprint+hash(prose);
    if(!lengths.has(key)){
      const result=await b.measure([{role:'user',content:'续写'},{role:'assistant',content:prose}]);
      lengths.set(key,result.tokens);
    }
    return lengths.get(key)<=opts.cutoffLen;
  }
  const recent=(from,to)=>{
    const jobs=books().map(({j})=>j.source?.id||j.pendingSourceId).filter(Boolean);
    return db.prepare(`SELECT count(*) n FROM (SELECT DISTINCT source_id,source_index,
      coalesce(json_extract(payload,'$.source.offset'),0) FROM plot_artifacts
      WHERE created_at>=? AND created_at<? AND kind='scene_candidate_v1_compact4_worker_0'
      AND source_id IN (SELECT value FROM json_each(?))
      AND coalesce(json_extract(payload,'$.origin.localPreview'),0)=0)`).get(from,to,groups(jobs)).n;
  };
  async function supply() {
    const signal=AbortSignal.timeout(120000);
    const list=books();
    const result=[];
    // Count receipts by replaying the same cache-only input builder used by the GPUs.
    for (const {seq,j,r} of list) {
      signal.throwIfAborted();
      if(!j.source && !fs.existsSync(path.join(data,'book-jobs',j.id,'scene-review')))continue;
      const input=await cachedDraftInput(j,r,cfg,signal);
      if(!input)continue;
      const {sourceId,legacyIds}=input;
      const scope=hash(groups([j.userId,j.sha256,j.boundaryHash,j.cleanHash,j.params,
        r.channelVersion,r.schedule.plotModel,'compact4']));
      const queued=new Map();
      for(const v of db.prepare(`SELECT id,row_index,start,attempt,failures,payload FROM book_plot_queue
        WHERE book_id=? AND scope=? AND source_id=?`).iterate(j.id,scope,sourceId||'')) {
        const {source,kind}=JSON.parse(v.payload);
        if(!sourceId || source.id!==sourceId || source.index!==v.row_index || (source.offset||0)!==v.start ||
           v.id!==hash(groups([j.id,scope,sourceId,source.index,source.offset,source.prose,kind])))throw Error('stale pending row');
        if(v.attempt || v.start || queued.has(v.row_index))queued.set(v.row_index,{attempt:1});
        else queued.set(v.row_index,{attempt:0,failures:v.failures,offset:v.start,digest:hash(source.prose)});
      }
      const ids=[sourceId,...legacyIds].filter(Boolean);
      const existing=new Set();
      for(const id of ids)for(const v of db.prepare(`SELECT prose_hash FROM plot_artifacts
         WHERE source_id=? AND (kind='rewrite' OR kind GLOB 'scene_candidate*')`).iterate(id))existing.add(v.prose_hash);
      const item=await countDrafts({input,queued,existing,measure});
      result.push({seq,...item});
    }
    if(signature(list)!==signature(books()))throw Error('batch changed');
    return result;
  }
  const signature=list=>hash(groups(list.map(({seq,j,r})=>[seq,j.sha256,j.cleanHash,j.boundaryHash,j.params,r])));
  return {supply,recent,books,signature:()=>signature(books()),close(){for(const b of budgets.values())b.close();db.close();}};
}
