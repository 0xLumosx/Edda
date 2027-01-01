// Single future checkpoint. Run from a private controller-side release.
// Only a positive, fresh, reproducible decision may call the release hook.
import fs from 'node:fs';
import path from 'node:path';
import {setTimeout as sleep} from 'node:timers/promises';
import {fileURLToPath,pathToFileURL} from 'node:url';
import {capacityReader} from './scene_capacity.mjs';
import {demandAt,decideCapacity} from '../server/sceneCapacity.mjs';

export function minuteRate(previous,next,committed) {
  if(!previous || !next || !previous.good || !next.good || previous.signature!==next.signature)return;
  const seconds=(next.time-previous.time)/1000;
  if(seconds<55||seconds>65 || !Number.isInteger(committed) || committed<=0)return;
  let returned=0;
  for(const [i,w] of next.cards.entries()){
    const p=previous.cards[i];
    if(!p||p.id!==w.id||p.since!==w.since||w.completed<=p.completed||w.n<18||w.util<80)return;
    returned+=w.completed-p.completed;
  }
  // Allow for a return at the sample boundary. Excess returned work can
  // include retries. Neither it nor reuse should inflate the committed rate.
  if(committed>returned+6 || committed<returned*.85)return;
  return Math.round(committed*60/seconds);
}

export async function applyOnce({at,until,now,report,stable,save,activate}) {
  if(now<at || now>=until || now>at+90000 || !stable || !report.sufficient) {
    save({...report,action:'continue',stable});
    return;
  }
  save({...report,action:'arming',stable});
  try {
    const activation=await activate();
    save({...report,action:'reserved',stable,activation});
  } catch {
    save({...report,action:'activation_failed',stable});
  }
}

const root=path.dirname(fileURLToPath(new URL('../config.json',import.meta.url)));
async function scheduled() {
  const read=(name,fallback)=>fs.existsSync(name)?JSON.parse(fs.readFileSync(name,'utf8')):fallback;
  const save=(name,v)=>{
    fs.writeFileSync(name+'.new',JSON.stringify(v)+'\n',{mode:0o600});
    fs.renameSync(name+'.new',name);
  };
  const cfg=read('config.json');
  const {batch,at,until,cards}=cfg;
  if(!batch || !Array.isArray(cards)||cards.length!==3 || new Set(cards).size!==3 ||
     !Number.isSafeInteger(at)||!Number.isSafeInteger(until)||until<=at || process.cwd()!==root)throw Error('bad configuration');
  if(fs.existsSync('result.json') || Date.now()>=until)return;
  if(Date.now()>at+90000){save('result.json',{action:'missed',time:Date.now()});return;}
  const {snapshot}=await import(pathToFileURL(path.join(root,'snapshot.mjs')));
  const app=capacityReader({...cfg,data:path.join(process.env.HOME,'Edda','data')});
  const observations=read('minutes.json',[]);
  const sample=async()=>{
    let live;
    try {live=await snapshot(cfg);}
    catch {await sleep(900);live=await snapshot(cfg);}
    return {...live,signature:app.signature(),good:live.good && app.books().length===live.count};
  };
  const waitUntil=async target=>{while(Date.now()<target)await sleep(Math.min(60000,target-Date.now()));};
  async function observe(){
    try {
      const m=await sample();
      const last=observations.at(-1);
      if(last && m.time-last.time<50000)return;
      const committed=last?app.recent(last.time,m.time):0;
      observations.push({...m,committed,rate:minuteRate(last,m,committed)});
      save('minutes.json',observations);
    } catch {save('last-sample-error.json',{time:Date.now()});}
  }
  try {
    save('started.json',{batch,at,until,pid:process.pid,time:Date.now()});
    await observe();
    for(let minute=19;minute>=1;minute--) {
      const tick=at-minute*60000;
      if(Date.now()>tick+2500)continue;
      await waitUntil(tick);
      await observe();
      if(minute===3) {
        try {save('warm.json',{time:Date.now(),books:await app.supply()});}
        catch {save('warm.json',{time:Date.now(),unavailable:true});}
      }
    }
    await waitUntil(at);
    const started=Date.now();
    save('triggered.json',{time:started});
    await observe();
    const last=observations.at(-1);
    const stable=!!(last?.good && Math.abs(last.time-at)<15000);
    const rates=observations.filter(x=>x.time>=at-15*60000 && x.signature===last?.signature).map(x=>x.rate);
    const demand=demandAt({rates,at,until,stable});
    const books=await app.supply();
    const fresh=await sample();
    const end=Date.now();
    const safe=stable && fresh.good && fresh.review==='cutting' &&
      fresh.signature===last.signature && end-started<90000;
    const decision=decideCapacity({demand,books,stable:safe});
    const report={batch,at,until,started,end,books,...decision};
    await applyOnce({at,until,now:end,report,stable:safe,save:r=>save('result.json',r),
      activate:async()=>{const {activate}=await import(pathToFileURL(path.join(root,'activate.mjs')));return activate();}});
  } catch {
    if(Date.now()<at)throw Error('readiness failed');
    if(!fs.existsSync('result.json'))save('result.json',{action:'uncertain',time:Date.now()});
  } finally {app.close();}
}
if(process.argv[1]===fileURLToPath(import.meta.url))scheduled().catch(()=>{
  console.error(new Date().toISOString(),'capacity check unavailable');
  process.exitCode=1;
});
