import fs from 'node:fs';
import {db} from './db.mjs';
import {measureDraftCopyOverlap,stripFootnoteAnnotations} from './memory.mjs';
import {GENERAL_CHINESE_REPLAY_ANCHORS} from './replayAnchors.mjs';
import {missingQuantities} from '../src/lib/proseQuality.ts';
import {findPlot,getPlot,hash,norm,plotVersion,rememberPlot,saveImport} from './plotStore.mjs';

const replay = new Set(GENERAL_CHINESE_REPLAY_ANCHORS.map(r => hash(JSON.stringify(r.messages))));
const readRows = file => fs.readFileSync(file,'utf8').split(/\r?\n/).filter(x=>x.trim()).map(x=>{
  try {return JSON.parse(x);} catch {return {};}
});

// Index sparse spans and verify the entire answer. No title guessing or fuzzy reassignment.
export function sourceIndex(raw) {
  const spans = new Map();
  const books = raw.map(d=>{
    const rows = [];
    let offset = 0, start = 0;
    for (const [i,r] of (d.rows || readRows(d.file_path)).entries()) {
      if (!r.text) continue;
      const raw = r.bookSpan ? r.text : stripFootnoteAnnotations(r.text);
      const body = norm(raw);
      if (r.chapterStart) start = offset;
      rows.push({i,offset,start,body,raw,gap:r.gapBefore});
      offset += body.length;
    }
    const text = rows.map(r=>r.body).join('');
    for (let j=0;j+24<=text.length;j+=32) {
      const k = text.slice(j,j+24);
      const old = spans.get(k);
      if (!old) spans.set(k,[d.id]);
      else if (!old.includes(d.id)) old.push(d.id);
    }
    return {id:d.id,text,rows};
  });
  return prose=>{
    const y = norm(prose);
    if (y.length<60) return {error:'正文过短，无法可靠定位'};
    const ids = new Set();
    for (let j=0;j<32;j++) for (const id of spans.get(y.slice(j,j+24)) || []) ids.add(id);
    const matches = [];
    for (const book of books) {
      if (!ids.has(book.id)) continue;
      const at = book.text.indexOf(y);
      if (at<0) continue;
      if (book.text.indexOf(y,at+1)>=0) return {error:'同一作品内多处命中'};
      const pos = book.rows.findLastIndex(r=>r.offset<=at);
      const row = book.rows[pos];
      const end = at+y.length;
      if (book.rows.some(r=>r.gap && r.offset>at && r.offset<end)) continue;
      const next = book.rows.find(r=>r.offset>=end);
      let prev;
      {
        // Project the comparison coordinate back onto the author's actual punctuation.
        let units=0,cut=0;
        for (const c of row.raw) {
          if (units>=at-row.offset) break;
          units+=norm(c).length;cut+=c.length;
        }
        let tail=row.raw.slice(0,cut).trimEnd();
        for (let j=pos-1;j>=0 && book.rows[j].offset>=row.start && tail.length<160;j--)
          tail=[book.rows[j].raw,tail].filter(Boolean).join('\n\n');
        prev=tail.slice(-160).replace(/^[\uDC00-\uDFFF]/u,'');
      }
      matches.push({id:book.id,index:row.i,offset:at,prose,prev,
        sceneEnd:end===book.text.length || next?.start===end});
    }
    if (matches.length!==1) return {error:matches.length?'命中多份原文':'未找到完整原文'};
    return matches[0];
  };
}

export function draftIssue(draft,prose) {
  const ratio = draft.length/Math.max(1,prose.length);
  if (draft.length<60 || ratio<0.28 || ratio>(prose.length<300?0.74:0.68)) return '草稿缺失或压缩比例异常';
  const q = measureDraftCopyOverlap(draft,prose);
  if (q.overlap4>0.32 || q.overlap6>0.18 || q.prefixMatch>=16 || q.longestMatch>=20) return '草稿照抄正文';
  const quantities = [...missingQuantities(prose,draft), ...missingQuantities(draft,prose)];
  // Narrative time expressions such as 有一天 and 第二天 are not hard measurement constraints.
  if (quantities.some(x=>!x.endsWith('天') && !/^[一两二三四五六七八九]{2}/.test(x))) return '量值不一致';
  if (/<\|im_(start|end)\|>|<\/?think>/u.test(draft)) return '草稿混入保留标记';
  return '';
}

export function scanLegacy({ids, dry=false, sourceId}={}) {
  const rows = db.prepare("SELECT id,format,file_path,preview_json FROM datasets WHERE format IN ('messages','text_cpt')").all()
    .filter(r=>fs.existsSync(r.file_path) && !JSON.parse(r.preview_json || '[]')[0]?.edda);
  const editions = new Set(db.prepare('SELECT cpt_id FROM proof_editions UNION SELECT clean_cpt_id FROM proof_editions').all().map(r=>r.cpt_id));
  const raw = rows.filter(r=>r.format==='text_cpt' && (sourceId ? r.id===sourceId : !editions.has(r.id)));
  let lookup;
  const selected = rows.filter(r=>r.format==='messages' && (!ids || ids.includes(r.id)));
  const results = [];
  for (const d of selected) {
    const entries = [];
    const counts = {reuse:0,repair:0,replay:0,creative:0,outline:0,unmatched:0,invalid:0};
    const reasons = {};
    const seen = new Set();
    function add(status,index,plotId,reason='') {
      counts[status]++;
      if (reason) reasons[reason]=(reasons[reason]||0)+1;
      entries.push({status,index,plotId,reason});
    }
    const input = readRows(d.file_path);
    for (const [i,r] of input.entries()) {
      const messages=r.messages;
      const out=messages?.at(-1), u=messages?.at(-2);
      if (out?.role!=='assistant'||!out.content?.trim()||u?.role!=='user'||!u.content) {
        add('invalid',i,null,'消息角色或答案异常'); continue;
      }
      if (replay.has(hash(JSON.stringify(messages))) || r.sftBudget?.task==='replay' ||
          (messages[0]?.role==='system' && /^你是一个严谨清晰的中文助手，/.test(messages[0].content) && !u.content.includes('【叙事人称】'))) {
        add('replay',i,null); continue;
      }
      const prose=out.content.trim();
      const known=getPlot(r.sftBudget?.plotId);
      if (r.sftBudget?.proofReview && !sourceId) {
        add('invalid',i,known?.id,r.sftBudget.proofReview);continue;
      }
      if (known && (!sourceId || known.source.id===sourceId) && norm(known.source.prose)===norm(prose)) {
        if (known.kind==='rejected') {
          const fixed=findPlot(known.source.id, prose);
          if (fixed?.fields.plainDraft && fixed.fields.keep!==false) add('reuse',i,fixed.id);
          else add('repair',i,known.id,known.origin.reason);
          continue;
        }
        add(known.kind==='rewrite'?'reuse':known.kind,i,known.id);
        continue;
      }
      const user=u.content;
      const kind=user.includes('【本场创作指令】')?'creative':user.includes('【本场剧情细纲与指令】')?'outline':
        /【待文风改写的剧情逻辑初稿】|【叙事人称】/.test(user)?'rewrite':'';
      if (!kind) {add('invalid',i,null,'非已知提炼格式或回放');continue;}
      lookup ||= sourceIndex(raw);
      const source=lookup(prose);
      if (source.error) {add('unmatched',i,null,source.error);continue;}
      const sys=messages[0].role==='system'?messages[0].content:'';
      const fields={
        narrativePov:user.match(/【叙事人称(?:要求)?】\s*([^\n【]+)/u)?.[1]?.trim() || sys.match(/叙事人称锁定：([^\n]+)/u)?.[1]?.trim() || '',
        styleNote:sys.match(/目标文风：([^\n]+)/u)?.[1]?.trim() || '',
        plainDraft:user.match(/【待文风改写的剧情逻辑初稿】\s*([\s\S]*)$/u)?.[1]?.trim() || '',
        sceneGoal:user.match(/【本场创作指令】\s*([\s\S]*)$/u)?.[1]?.trim() || '',
        sceneOutline:user.match(/【本场剧情细纲与指令】\s*([\s\S]*)$/u)?.[1]?.trim() || '',
      };
      const key = hash(kind+norm(prose));
      if (seen.has(key)) {add('invalid',i,null,'同任务重复答案');continue;}
      seen.add(key);
      const reason=kind==='rewrite'?draftIssue(fields.plainDraft,prose):'';
      const prior=reason ? findPlot(source.id,prose) : null;
      if (prior?.fields.plainDraft && prior.fields.keep!==false) {add('reuse',i,prior.id);continue;}
      const plotId=dry?null:rememberPlot(source,reason?'rejected':kind,fields,{datasetId:d.id,index:i,reason});
      add(reason?'repair':kind==='rewrite'?'reuse':kind,i,plotId,reason);
    }
    const summary={...counts,total:input.length,reasons};
    const revision=hash(JSON.stringify([plotVersion,entries]));
    if (!dry && !sourceId) saveImport(d.id,revision,summary,entries);
    results.push({id:d.id,summary,...sourceId?{entries}:{}});
  }
  return results;
}
