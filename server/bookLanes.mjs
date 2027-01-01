import {setTimeout as delay} from 'node:timers/promises';
import {db} from './db.mjs';
import {hash,rememberPlot} from './plotStore.mjs';
import {dispatchPlots,plotAdded} from './plotBuffer.mjs';
import {parseDraft} from './sceneTraining.mjs';
import {boundIds} from './plotRouting.mjs';
import {sftQueue} from './sftQueue.mjs';
import {reviewPhase} from './reviewSchedule.mjs';

// A row stays pending while leased to this process. Both the candidate and
// the deletion commit together. A reconnect or process restart needs no lease
// timeout. The original authenticated book queue is the only dispatch authority.
let initialized=false;
function initialize() {
  if(initialized)return;
  db.exec(`CREATE TABLE IF NOT EXISTS book_plot_queue(
    id TEXT PRIMARY KEY, book_id TEXT NOT NULL, scope TEXT NOT NULL, source_id TEXT NOT NULL,
    row_index INTEGER NOT NULL, start INTEGER NOT NULL, attempt INTEGER NOT NULL,
    reason TEXT NOT NULL, payload TEXT NOT NULL, failures INTEGER NOT NULL DEFAULT 0
  );
  CREATE INDEX IF NOT EXISTS book_plot_order ON book_plot_queue(book_id,scope,source_id,row_index,start,attempt)`);
  initialized=true;
}

export function bookLane(job,request,{complete,available,capacity,check,review,spares}) {
  initialize();
  const scope=hash(JSON.stringify([job.userId,job.sha256,job.boundaryHash,job.cleanHash,job.params,
    request.channelVersion,request.schedule.plotModel,'compact4']));
  const identity=()=>[job.id,scope,job.source?.id||job.pendingSourceId||''];
  const where='book_id=? AND scope=? AND source_id=?';
  let changed=0;
  const drafting=new Set();
  const counts=()=>db.prepare('SELECT count(*) n, count(*) FILTER(WHERE attempt>0) retries FROM book_plot_queue WHERE '+where).get(...identity());
  const enqueue=item=>{
    const {source,kind,attempt,reason}=item;
    if(!source.id || source.id!==identity()[2])throw Error('提炼任务来源已变化');
    // A future book may enter review while a matching preview is on the GPU.
    // Leave a gap for the next pass, without blocking any paid requests.
    if(!attempt && !source.offset && drafting.has(source.prose))return;
    const id=hash(JSON.stringify([...identity(),source.index,source.offset,source.prose,kind]));
    const result=db.prepare('INSERT OR IGNORE INTO book_plot_queue(id,book_id,scope,source_id,row_index,start,attempt,reason,payload) VALUES (?,?,?,?,?,?,?,?,?)')
      .run(id,...identity(),source.index,source.offset||0,attempt,reason.slice(0,500),JSON.stringify(item));
    if(result.changes)plotAdded();
  };
  const take=(limit,retry)=>db.prepare('SELECT id,payload,failures FROM book_plot_queue WHERE '+where+
    (retry?' AND attempt>0':' AND attempt=0')+
    ' ORDER BY row_index,start,attempt LIMIT ?').all(...identity(),limit);
  async function consume(task,signal) {
    const {source,origin,messages,opts,kind}=JSON.parse(task.payload);
    if(source.id!==identity()[2] || task.id!==hash(JSON.stringify([...identity(),source.index,source.offset,source.prose,kind])))
      throw Error('待提炼片段与原断点不符');
    for(let i=task.failures;i<3;i++){
      signal.throwIfAborted();
      let fields;
      try {
        const raw=await complete(messages,{...opts,bulk:true,temperature:i?0.45:opts.temperature},signal);
        signal.throwIfAborted();
        try {fields=parseDraft(raw);} catch(e){e.code='PLOT_INCOMPLETE';throw e;}
      } catch(e) {
        signal.throwIfAborted();
        if(e.code==='PLOT_DISCONNECTED')return;
        if(e.code!=='PLOT_INCOMPLETE')throw e;
        db.prepare('UPDATE book_plot_queue SET failures=failures+1 WHERE id=?').run(task.id);
        continue;
      }
      db.exec('BEGIN IMMEDIATE');
      try {
        if(db.prepare('DELETE FROM book_plot_queue WHERE id=?').run(task.id).changes)
          rememberPlot(source,kind,fields,origin);
        db.exec('COMMIT');
      } catch(e) {db.exec('ROLLBACK');throw e;}
      changed++;
      return;
    }
    throw Error('初稿多次不完整，已保存待提炼位置和次数');
  }
  return {enqueue,take,consume,counts,check,available,capacity,review,drafting,
    async *spares(signal) {
      for await(const {source,run} of spares(signal))yield {run:async active=>{
        drafting.add(source.prose);
        try {await run(active);} finally {drafting.delete(source.prose);}
      }};
    },get changed(){return changed;}};
}

// Do not step over a different batch, changed destination or manual pause.
function prefix() {
  const entries=sftQueue.scheduledBooks(),root=entries[0]?.schedule;
  if(!root?.independent || !entries[0].lane)return [];
  const out=[];
  const saved=db.prepare('SELECT task,parked FROM dataset_queue WHERE seq>=(SELECT seq FROM dataset_queue WHERE task=?) ORDER BY seq LIMIT ?')
    .all(entries[0].key,entries.length);
  for(const [i,e] of entries.entries()) {
    if(!e.lane||!e.schedule.independent||e.controller.signal.aborted||saved[i]?.parked||saved[i]?.task!==e.key||
       e.schedule.plotModel!==root.plotModel||JSON.stringify(boundIds(e.schedule))!==JSON.stringify(boundIds(root))||
       JSON.stringify(e.schedule.reviewBreaks)!==JSON.stringify(root.reviewBreaks))break;
    out.push(e);
  }
  return out;
}

export function laneView(state) {
  const entries=prefix();
  let initial=0,retry=0;
  for(const e of entries) {
    const {n,retries}=e.lane.counts();
    initial+=n-retries;
    retry+=retries;
  }
  return {...state,initial,retry,gpuOnline:!!entries[0]?.lane.available(),
    paused:reviewPhase(entries[0]?.schedule.reviewBreaks).draftOnly};
}

export async function peakWork(signal,until,state,work) {
  const stop=new AbortController();
  const active=AbortSignal.any([signal,stop.signal]);
  let revision=0;
  async function cuts(){
    for(const e of prefix()) {
      active.throwIfAborted();
      if(!prefix().includes(e))throw Error('队列或授权发生变化');
      if(!e.hasScenes() && !e.canPreview())break;
      e.lane.check();
      state.review='cutting';state.reviewBook=e.bookName;
      await e.cut(AbortSignal.any([active,e.controller.signal]),until,(current,total)=>{
        state.cutCurrent=current;state.cutTotal=total;
        if(current%16===0)revision++;
      });
      revision++;
    }
    state.review='waiting';delete state.reviewBook;
    await delay(Math.max(0,until-Date.now()),undefined,{signal:active});
  }
  async function gpu() {
    await dispatchPlots({entries:prefix,signal:active,state,stopWhenEmpty:true});
    let seen=-1;
    while(!active.aborted) {
      if(seen!==revision && prefix()[0]?.lane.available()) {
        seen=revision;
        await work(active);
      }
      await delay(1500,undefined,{signal:active});
    }
  }
  const tasks=[cuts(),gpu()];
  try {await Promise.race(tasks);}
  finally {stop.abort();await Promise.allSettled(tasks);}
}

export async function offlineWork(signal,state,until,work) {
  state.review='paused';
  delete state.reviewBook;
  if(!until && !prefix()[0]?.lane.available())return;
  await dispatchPlots({entries:prefix,signal,state,stopWhenEmpty:true});
  await work();
}

export async function reviewBatchBooks(signal,until,state) {
  const stop=new AbortController(),active=AbortSignal.any([signal,stop.signal]);
  const visited=new Map(),reviewed=new Set();
  let finished=false;
  async function advance() {
    for(;;){
      active.throwIfAborted();
      const entries=prefix();
      if(!entries.length)throw Error('处理队首或授权已变化，请核对');
      // Revisit on a completed GPU pass, or once after an outage. Paid work
      // is replayed from verified receipts. Never spin on unresolved rows.
      const e=entries.find(x=>{
        const v=visited.get(x);
        if(!v)return true;
        return v.deferred && !x.lane.drafting.size && (!x.lane.counts().n || (!x.lane.available() && v.changed!==x.lane.changed));
      });
      if(!e) {
        state.review='waiting';
        delete state.reviewBook;
        await delay(500,undefined,{signal:active});continue;
      }
      const head=e===entries[0];
      state.review='active';state.reviewBook=e.bookName;
      reviewed.add(e);
      const changed=e.lane.changed;
      e.lane.check();
      const local=AbortSignal.any([active,e.controller.signal]);
      const outcome=await e.lane.review(local,until,head);
      local.throwIfAborted();
      if(head && !outcome?.pending)return;
      visited.set(e,{deferred:!!outcome?.pending,changed});
    }
  }
  const gpu=dispatchPlots({entries:prefix,signal:active,state,background:reviewed,finished:()=>finished});
  const paid=advance().then(()=>{finished=true;plotAdded();});
  try {
    // Let already dispatched previews finish on a normal handoff. Errors and
    // explicit aborts still cancel both sides, leaving all gaps recoverable.
    await Promise.all([paid,gpu]);
  } finally {
    stop.abort();
    await Promise.allSettled([paid,gpu]);
    delete state.gpuBook;
  }
}
