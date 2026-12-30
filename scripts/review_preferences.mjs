// Offline only. Never promote unreviewed model completions to chosen answers.
import fs from 'node:fs';
import {createHash} from 'node:crypto';
import {pathToFileURL} from 'node:url';
import {checkProbe} from '../src/lib/trainingProbe.ts';
import {missingQuantities} from '../src/lib/proseQuality.ts';

export function reviewedPairs(rows) {
  const partition=new Map(),seen=new Set();
  return rows.map(row=>{
    const {messages,chosen,rejected,source,split,reason}=row;
    if (!['train','validation'].includes(split)||!reason||!source||!chosen?.trim()||!rejected?.trim()||
        !Array.isArray(messages)||messages.length!==2 || messages[0].role!=='system'||messages[1].role!=='user'||
        !messages[1].content.trim()||chosen.trim()===rejected.trim()) throw Error('偏好记录缺少成对正文、复核理由或来源');
    const system=messages[0].content,prompt=messages[1].content;
    const key=prompt.split('初稿】').at(-1).normalize('NFKC').replace(/\s/gu,'');
    const hash=createHash('sha256').update(rejected).digest('hex');
    if (partition.has(key)&&partition.get(key)!==split) throw Error('同一道题不能跨区');
    if (seen.has(hash)) throw Error('重复负例');
    seen.add(hash);partition.set(key,split);
    const check=checkProbe(prompt,chosen);
    const missing=missingQuantities(prompt.split('初稿】').at(-1),chosen);
    if (check.alerts.length || missing.length) throw Error('正例需复核 '+source+' '+[...check.alerts,...missing]);
    return {system,prompt,chosen,rejected,source,reason,split,negativeSha256:hash};
  }).sort((a,b)=>a.split.localeCompare(b.split));
}
if (process.argv[1] && import.meta.url===pathToFileURL(process.argv[1]).href) {
  const input=JSON.parse(fs.readFileSync(process.argv[2],'utf8'));
  const pairs=reviewedPairs(input);
  if (new Set(pairs.map(p=>p.split)).size!==2) throw Error('需要独立验证题');
  fs.writeFileSync(process.argv[3],pairs.map(r=>JSON.stringify(r)).join('\n')+'\n',{flag:'wx',mode:0o600});
}
