// Count only dispatchable first drafts. Outstanding reviews and repeat
// attempts must never extend the apparent lifetime of the GPU queue.
import {complete} from './sceneCorpus.mjs';
import {hash, norm} from './plotStore.mjs';
import {previewDrafts} from './sceneTraining.mjs';

export function demandAt({rates,at,until,stable,reserve=0.15,leased=48}) {
  const busy=rates.filter(n=>Number.isSafeInteger(n)&&n>0).sort((a,b)=>a-b);
  const rate=busy[Math.ceil(.90*busy.length)-1];
  if (!stable || busy.length<5 || !(until>at) || !(reserve>=0) || !(leased>=0))
    return {reliable:false,minutes:busy.length};
  return {reliable:true,minutes:busy.length,rate,reserve,leased,
    required:Math.ceil(rate*(until-at)/60000*(1+reserve))+leased};
}

export function decideCapacity({demand,books,stable}) {
  const queued=books.reduce((n,b)=>n+b.queued,0);
  const cachedScenes=books.reduce((n,b)=>n+b.cachedScenes,0);
  const supply=queued+cachedScenes;
  const sufficient=!!(stable && demand.reliable && supply>=demand.required);
  return {queued,cachedScenes,supply,demand,sufficient};
}

export async function countDrafts({input,queued,existing,measure,filter=()=>true}) {
  const {rows,options,previewDir,provisional}=input;
  if(options.provider!=='worker' || (provisional&&!previewDir) || rows.some(r=>r.edda?.split==='test'))
    throw Error('ineligible book');
  const preview=previewDir && previewDrafts(previewDir,rows);
  const counts={queued:0,cachedScenes:0,stored:0,duplicates:0,ineligible:0,overBudget:0};
  const seen=new Set(),positions=new Set();
  for(const [index,row] of rows.entries()) {
    const prose=row.text;
    if(!row.bookScene || row.bookScene.skip || row.bookScene.decision==='hold' ||
       prose.length<100 || prose.length>2200 || !complete(prose) || !filter(row)) {
      counts.ineligible++; continue;
    }
    const key=hash(norm(prose));
    const spans=row.bookScene.sources;
    if(!spans?.length)throw Error('missing source spans');
    const where=JSON.stringify([row.bookWork?.index,spans[0].index,spans[0].from]);
    if(seen.has(key)||positions.has(where)){counts.duplicates++;continue;}
    seen.add(key);positions.add(where);
    const entry=queued.get(index);
    if(existing.has(key) || entry?.attempt || entry?.failures || preview?.read({index,prose,offset:0})) {
      counts.stored++;continue;
    }
    if(entry && (entry.offset!==0 || entry.digest!==hash(prose)))throw Error('queue position mismatch');
    if(!await measure(prose,options)){counts.overBudget++;continue;}
    if(entry)counts.queued++;
    else counts.cachedScenes++;
  }
  return counts;
}
