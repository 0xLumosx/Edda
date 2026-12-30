// Evaluate saved generations through the actual writing guard. A rejected or
// truncated sample is never counted as a clean result. Use the emitted retry
// requests with repetition_probe.py, then pass the new JSONL as another input.
import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { writeSegment, RejectedProseError } from '../src/lib/proseGuard.ts';
import { inspectProse, proseChars } from '../src/lib/proseQuality.ts';
import { stripSeamOverlap } from '../src/lib/writingFlow.ts';

function context(item) {
  const user=item.messages.at(-1).content;
  const tag='【待文风改写的剧情逻辑初稿】';
  const draft=user.includes(tag) ? user.split(tag).at(-1) : '';
  const previous=item.previous ?? user.match(/【上一段已定稿末尾[^】]*】\s*([\s\S]*?)\n\s*【/)?.[1] ?? '';
  const target=item.targetChars || Number(item.messages[0].content.match(/当前段约 (\d+)/)?.[1]);
  if (!target) throw Error('Missing target: '+item.name);
  return {draft,previous,target};
}

export async function evaluate(cases, initial, retries=[]) {
  const pending = [], rows=[];
  const index = new Map(cases.map(c=>[c.name,c]));
  if (index.size !== cases.length) throw Error('Each case must have a unique name');
  const followups = retries.map(arr=>{
    const map = new Map(arr.map(r=>[r.name,r]));
    if (map.size!==arr.length) throw Error('Run one seed per retry file');
    return map;
  });
  for(const [id,r] of initial.entries()) {
    const item=index.get(r.name);
    if(!item) throw Error('Unknown case: '+r.name);
    const {draft,previous,target}=context(item);
    const raw=inspectProse(draft,r.out,previous);
    const trimmed=stripSeamOverlap(previous,r.out);
    const key=id+'-'+r.name+'-'+r.mode+'-'+r.seed;
    const record={key,mode:r.mode,name:r.name,seed:r.seed,model:r.model,target,attempts:0,
      chars:raw.chars,repeat:raw.repeat,loop:raw.loop,copy:raw.copy,copied:raw.copied,
      seam:raw.seam,trimmed:proseChars(r.out)-proseChars(trimmed),alerts:raw.alerts,
      capped:r.reason==='limit',errors:[],status:'pending'};
    const missing=new Error('no recorded candidate');
    try{
      const result=await writeSegment({messages:item.messages,signal:new AbortController().signal,
        previous,target,draft,rejected:reason=>record.errors.push(reason),
        request:async messages=>{
          const n=record.attempts;
          const candidate=n===0 ? r : followups[n-1]?.get(key);
          if (!candidate) {
            pending.push({...item,name:key,messages});
            throw missing;
          }
          if(n && (candidate.mode!==r.mode || r.model!==candidate.model || candidate.scale!==r.scale)) throw Error('Mismatched retry model or mode');
          record.attempts++;
          record.chosenSeed=candidate.seed;
          return {content:candidate.out,finishReason:candidate.reason==='limit'?'length':candidate.reason};
        }});
      record.status = result.completion.finishReason==='stop'?'accepted':'incomplete';
      record.finalChars=result.score.chars;
      record.finalAlerts=result.score.alerts;
      record.text=result.completion.content;
    }catch(err){
      if (err instanceof RejectedProseError) record.status='rejected';
      else if(err!==missing) throw err;
    }
    rows.push(record);
  }
  return {rows,pending};
}

export function summarize(rows){
  const count=predicate=>rows.filter(predicate).length;
  return {n:rows.length,internal20:count(x=>x.repeat>=20),seam24:count(x=>x.seam>=24),
    rawAlerts:count(x=>x.alerts.length),copy:count(x=>x.copied),capped:count(x=>x.capped),
    trimmed:count(x=>x.trimmed>0),retryNeeded:count(x=>x.errors.length),
    accepted:count(x=>x.status==='accepted'),pending:count(x=>x.status==='pending'),
    rejected:count(x=>x.status==='rejected'),incomplete:count(x=>x.status==='incomplete'),
    remaining:count(x=>x.status==='accepted' && x.finalAlerts?.length)};
}

if(process.argv[1] && import.meta.url===pathToFileURL(path.resolve(process.argv[1])).href){
  const [casesPath,output,initial,...retries]=process.argv.slice(2);
  if(!initial) throw Error('node scripts/evaluate_repetition.mjs CASES.json OUTPUT_PREFIX RAW.jsonl [RETRY1.jsonl] [RETRY2.jsonl]');
  const cases=JSON.parse(fs.readFileSync(casesPath,'utf8'));
  const load=p=>fs.readFileSync(p,'utf8').trim().split(/\r?\n/).filter(Boolean).map(JSON.parse);
  const {rows,pending}=await evaluate(cases,load(initial),retries.map(load));
  for(const mode of new Set(rows.map(x=>x.mode))){
    const results=rows.filter(r=>r.mode===mode);
    console.log(mode,JSON.stringify(summarize(results)));
    const requests=pending.filter(x=>results.some(r=>r.key===x.name));
    if(requests.length)fs.writeFileSync(output+'.'+mode+'.retry.json',JSON.stringify(requests),{flag:'wx',mode:0o600});
  }
  fs.writeFileSync(output+'.report.json',JSON.stringify(rows),{flag:'wx',mode:0o600});
}
