import {setTimeout as delay} from 'node:timers/promises';
import {db,getEditorBrainConfigForServer} from './db.mjs';
import {hash} from './plotStore.mjs';
import {reviewChannel} from './deepseekReview.mjs';
import {scanQueue,sftQueue} from './sftQueue.mjs';

// Receipts are history. Only a pending queue entry can trigger recovery.
db.exec('CREATE TABLE IF NOT EXISTS sft_receipts (owner_id TEXT NOT NULL, dataset_id TEXT NOT NULL REFERENCES datasets(id) ON DELETE CASCADE, data TEXT NOT NULL, updated_at INTEGER NOT NULL, PRIMARY KEY(owner_id,dataset_id))');

// The sequence number records admission order across books and standalone
// datasets, independent of progress updates. No tokens or API keys go here.
db.exec(`CREATE TABLE IF NOT EXISTS dataset_queue (
  seq INTEGER PRIMARY KEY AUTOINCREMENT,
  task TEXT NOT NULL UNIQUE,
  owner TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  request TEXT NOT NULL,
  parked INTEGER NOT NULL DEFAULT 0
)`);

export function saveQueueEntry(task,owner,request) {
  clearHeldEntry(task,owner);
  db.prepare(`INSERT INTO dataset_queue(task,owner,request) VALUES(?,?,?)
    ON CONFLICT(task) DO UPDATE SET request=excluded.request`).run(task,owner,JSON.stringify(request));
}

export function clearHeldEntry(task,owner) {
  const held=db.prepare('SELECT owner FROM dataset_queue WHERE task=? AND parked=1').get(task);
  if(!held) return;
  if(held.owner!==owner) throw Error('该数据集已有其他成员暂停的任务，请由提交人继续处理');
  forgetQueueEntry(task);
}

// "取消排队" removes a waiting request. "暂停处理" keeps the original
// admission sequence and the saved request, even if shutdown follows the click.
export function pauseQueueEntry(task,queue,keepWaiting=false) {
  if (!keepWaiting && queue.ahead(task)>0) forgetQueueEntry(task);
  else db.prepare('UPDATE dataset_queue SET parked=1 WHERE task=?').run(task);
}

export function forgetQueueEntry(task) {
  db.prepare('DELETE FROM dataset_queue WHERE task=?').run(task);
}

export function queueEntries() {
  return db.prepare('SELECT task,owner,request FROM dataset_queue WHERE parked=0 ORDER BY seq').all();
}

// Maintenance snapshots from versions without a durable queue cannot prove
// exactly which review steps were approved. Keep their positions for the
// owners, but never put them in the dispatchable list on startup.
export function parkBooks(ids) {
  db.exec('BEGIN IMMEDIATE');
  try {
    const add=db.prepare(`INSERT INTO dataset_queue(task,owner,request,parked)
      SELECT 'book:' || id,user_id,'{}',1 FROM book_jobs
      WHERE id=? AND json_extract(data,'$.status')='paused' AND json_extract(data,'$.deletedAt') IS NULL`);
    for(const id of ids) {
      if(add.run(id).changes!==1) throw Error('任务已变更，未导入暂停顺序');
    }
    db.exec('COMMIT');
  } catch(err) { db.exec('ROLLBACK');throw err; }
}

export function pausedSnapshot() {
  const rows=db.prepare(`SELECT q.seq,q.task,q.owner,q.request,b.id,b.updated_at AS stamp,
      json_extract(b.data,'$.name') name,json_extract(b.data,'$.progress') progress
    FROM dataset_queue q JOIN book_jobs b ON q.task='book:'||b.id AND b.user_id=q.owner
    WHERE q.parked=1 AND json_extract(b.data,'$.deletedAt') IS NULL
    UNION ALL
    SELECT q.seq,q.task,q.owner,q.request,d.id,r.updated_at AS stamp,d.name,
      json_object('current',coalesce(json_extract(r.data,'$.current'),0),
        'total',coalesce(json_extract(r.data,'$.total'),0)) AS progress
    FROM dataset_queue q JOIN datasets d ON q.task='dataset:'||d.id
    LEFT JOIN sft_receipts r ON r.owner_id=q.owner AND r.dataset_id=d.id
    WHERE q.parked=1 ORDER BY seq`).all()
    .filter(row=>!scanQueue.has(row.task) && !sftQueue.has(row.task));
  const channel=rows.some(r=>r.task.startsWith('book:')) ? reviewChannel(getEditorBrainConfigForServer()) : null;
  const revision=hash(JSON.stringify([channel?.version,rows.map(r=>[r.seq,r.owner,r.task,r.stamp,r.name,r.request])]));
  return {rows,revision,channel};
}

export function parkedBooks(userId) {
  const items=[],others=[];
  const {rows,revision,channel}=pausedSnapshot();
  for(const [position,row] of rows.entries()) {
    const progress=JSON.parse(row.progress||'{}');
    const kind=row.task.startsWith('book:')?'book':'dataset';
    if(row.owner===userId) items.push({position,kind,id:row.id,name:row.name,progress,
      ...(kind==='dataset' && JSON.parse(row.request||'{}').params?.reframe?{reframe:true}:{})});
    else others.push({position,kind,other:true,name:row.name,
      progress:{current:progress.current??0,total:progress.total??0}});
  }
  return {total:rows.length,items,others,revision,channel,maintenance:rows.some(r=>r.request==='{}')};
}

// The server starts before inference nodes reconnect. A recovered request
// keeps its slot and is cancellable without sending an inference request.
export async function waitForInference(workerHub,signal,workerId,schedule) {
  while(!workerHub.pickInferenceWorker({workerId,schedule})) await delay(1000,undefined,{signal});
  signal.throwIfAborted();
}
