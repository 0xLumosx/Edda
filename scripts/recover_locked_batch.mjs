// One controller-side watcher per explicitly authorized batch. Arm it while
// that batch is running. Polling never imports the writable app database.
import {DatabaseSync} from 'node:sqlite';
import {createHash} from 'node:crypto';
import {readFileSync,writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
import {setTimeout as wait} from 'node:timers/promises';

const lockMessage='本批次已暂停。database is locked';
const digest=value=>createHash('sha256').update(JSON.stringify(value)).digest('hex');
const rows=db=>db.prepare('SELECT task,owner,request,parked FROM dataset_queue ORDER BY seq').all();
const belongs=(r,batch)=>JSON.parse(r.request).schedule?.batchId===batch;

function fingerprint(r) {
  const request=JSON.parse(r.request);
  const s=request.schedule;
  if(!r.task.startsWith('book:') || request.op!=='confirm' || !request.consent || !request.sceneConsent ||
      request.reviewOnly || !request.sha256 || !request.channelVersion || !s?.independent) return null;
  // The authorized Colab slot may join or leave. Never select a node here.
  const extra=s.additionalIds||[];
  const fixed=extra.filter(id=>!/^wk_colab_(l4|a100|h100)_/.test(id));
  if(extra.length-fixed.length>1)return null;
  s.additionalIds=fixed;
  return digest([r.task,r.owner,request]);
}

export function arm(db,batch) {
  const list=rows(db);
  const keys=list.map(fingerprint);
  if(!batch || !list.length || keys.some(k=>!k) ||
    list.some(r=>r.parked || !belongs(r,batch) || r.owner!==list[0].owner))
    throw Error('Expected one active, authorized batch with a single owner');
  return {batch,keys};
}

export function inspect(db,scope) {
  const list=rows(db);
  const current=list.filter(r=>belongs(r,scope.batch));
  if(!current.length)return {state:'finished'};
  if(!current.some(r=>r.parked))return {state:'active'};
  const expected=scope.keys.slice(-current.length);
  if(current.length!==list.length || current.some((r,i)=>!r.parked || fingerprint(r)!==expected[i]))
    return {state:'held'};
  const job=db.prepare(`SELECT updated_at FROM book_jobs WHERE id=? AND user_id=?
    AND json_extract(data,'$.status')='paused' AND json_extract(data,'$.error')=?
    AND json_extract(data,'$.deletedAt') IS NULL`);
  const stamps=current.map(r=>job.get(r.task.slice(5),r.owner,lockMessage)?.updated_at);
  if(stamps.some(t=>!t))return {state:'held'};
  return {state:'locked',owner:current[0].owner,count:current.length,key:digest([expected,stamps])};
}

export async function recover(db,scope,before,call) {
  if(before.state!=='locked' || inspect(db,scope).key!==before.key)return {state:'changed'};
  const {queue}=await call('datasets/synth-checkpoints');
  const p=queue.parked;
  if(queue.total!==0 || !p?.revision || p.maintenance || p.total!==before.count ||
     p.items?.length!==before.count || inspect(db,scope).key!==before.key)return {state:'changed'};
  // The controller revalidates the revision, consent, source and saved route.
  const result=await call('datasets/resume-paused',{scope:'mine',revision:p.revision,consent:false});
  const ok=result.accepted===before.count && !result.skipped.length;
  return {state:ok?'resumed':'incomplete',accepted:result.accepted,skipped:result.skipped.length};
}

async function withLocalSession(owner,action) {
  // Only reached after the queue is parked and the exact lock has been seen twice.
  const {createSession,deleteSession,makeSessionCookie}=await import(pathToFileURL(resolve('server/auth.mjs')));
  const {db}=await import(pathToFileURL(resolve('server/db.mjs')));
  db.exec('PRAGMA busy_timeout=3000');
  const {token}=createSession(owner);
  try {
    db.prepare('UPDATE sessions SET expires_at=? WHERE token=?').run(Date.now()+60000,token);
    return await action(async(route,body)=>{
      const r=await fetch('http://127.0.0.1:3880/api/'+route,{
        headers:{cookie:makeSessionCookie(token).split(';')[0],'content-type':'application/json'},
        method:body?'POST':'GET',body:body?JSON.stringify(body):undefined,
        signal:AbortSignal.timeout(15000),redirect:'error'
      });
      if(!r.ok)throw Object.assign(Error(),{code:'HTTP_'+r.status});
      return r.json();
    });
  } finally {deleteSession(token);}
}

const log=detail=>console.log(JSON.stringify({at:new Date().toISOString(),...detail}));
async function watch(db,scope) {
  let previous,reported,failures=0;
  for(;;) {
    try {
      const check=inspect(db,scope);
      if(reported!==check.state)log({state:check.state});
      reported=check.state;
      if(check.state==='finished')return;
      if(check.state==='locked' && check.key===previous) {
        const result=await withLocalSession(check.owner,call=>recover(db,scope,check,call));
        log(result);
        if(result.state==='incomplete')return;
        failures=result.state==='changed'?failures+1:0;
      }
      previous=check.key;
      if(check.state!=='locked')failures=0;
    } catch(err) {
      log({state:'retry',code:err.code||'UNAVAILABLE'});
      failures++;
    }
    await wait(Math.min(60000,5000*2**Math.min(failures,4)));
  }
}

if(import.meta.main) {
  const [, ,mode,file,batch]=process.argv;
  const db=new DatabaseSync(resolve(process.env.EDDA_DATA_DIR||'data','edda.db'),{readOnly:true});
  db.exec('PRAGMA busy_timeout=3000');
  try {
    if(mode==='arm')writeFileSync(file,JSON.stringify(arm(db,batch)),{flag:'wx',mode:0o600});
    else if(mode==='watch')await watch(db,JSON.parse(readFileSync(file,'utf8')));
    else throw Error('Expected arm <file> <batch-id> or watch <file>');
  } finally {db.close();}
}
