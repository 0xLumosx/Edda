// Controller side of the Colab helper. Run via authenticated SSH, on the
// machine that owns Edda. Only report scheduling metadata, never manuscript
// contents or cookies. The live controller owns all queue mutations.
import {createSession,deleteSession,makeSessionCookie} from '../server/auth.mjs';
import {db} from '../server/db.mjs';
import {colabType} from '../server/plotRouting.mjs';

async function inspect({batch,anchor,add=[],retired=[]}) {
  if(!batch || !anchor || ![...add,...retired].every(colabType))throw Error('invalid selection');
  const items=db.prepare(`SELECT q.owner,u.role,q.parked FROM dataset_queue q
    JOIN users u ON u.id=q.owner WHERE json_extract(q.request,'$.schedule.batchId')=? ORDER BY q.seq`).all(batch);
  if(!items.length)return {phase:'finished'};
  if(items[0].parked)return {phase:'paused'};
  const actor=items.find(x=>x.role==='admin');
  if(!actor)throw Error('batch administrator unavailable');
  const {token}=createSession(actor.owner);
  try {
    db.prepare('UPDATE sessions SET expires_at=? WHERE token=?').run(Date.now()+60000,token);
    async function api(route,body) {
      const res=await fetch('http://127.0.0.1:3880/api/'+route,{
        headers:{cookie:makeSessionCookie(token).split(';')[0],'content-type':'application/json'},
        method:body?'POST':'GET',body:body?JSON.stringify(body):undefined,
        signal:AbortSignal.timeout(10000),redirect:'error',
      });
      if(!res.ok)throw Error('controller HTTP '+res.status);
      return res.json();
    }
    const {queue}=await api('datasets/synth-checkpoints');
    const routing=queue.plotRouting;
    let active=routing?.active;
    if(active?.batchId!==batch)return {phase:'waiting'};
    const head=[...queue.items,...queue.others].find(item=>item.position===0);
    const previousNodeIds=active.selected.map(n=>n.id);
    if(!previousNodeIds.includes(anchor) || active.model!=='Qwen/Qwen3-14B' ||
       head?.kind!=='book'||head.stopping)return {phase:'changed'};
    const {workers}=await api('workers');
    const online=workers.map(w=>w.id);
    const available=routing.primary.filter(w=>w.model===active.model).map(w=>w.id);
    if(add.length || retired.length) {
      if(add.some(id=>!available.includes(id)) || retired.some(id=>online.includes(id)))
        throw Error('node state changed');
      const nodeIds=[...new Set([...previousNodeIds.filter(id=>!retired.includes(id)),...add])];
      if(add.length && nodeIds.filter(colabType).length>1)throw Error('Colab slot occupied');
      if(!nodeIds.includes(anchor) || nodeIds.length>4)throw Error('keep existing nodes');
      if(JSON.stringify(nodeIds)!==JSON.stringify(previousNodeIds)) {
        ({active}=await api('datasets/plot-workers',{
          batchId:batch,workerId:active.workerId,previousNodeIds,nodeIds,
        }));
        if(JSON.stringify(active.selected.map(n=>n.id))!==JSON.stringify(nodeIds))throw Error('binding not confirmed');
      }
    }
    const p=head.progress||{};
    return {phase:'active',head:head.id,count:active.count,stage:head.stage,
      progress:p.current,total:p.total,kept:p.kept,draft:p.draftWindow,
      selected:active.selected.map(n=>n.id),ready:active.ready,available,online};
  } finally {deleteSession(token);}
}

try {
  console.log(JSON.stringify(await inspect(JSON.parse(process.argv[2]))));
} catch {
  console.error('Controller state unavailable or selection changed');
  process.exitCode=1;
} finally {db.close();}
