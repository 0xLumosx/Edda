import { buildStyleRewriteMessages } from '../src/lib/writingFlow.ts';
import { createHash } from 'node:crypto';
import { GENERAL_CHINESE_REPLAY_ANCHORS } from './replayAnchors.mjs';

const norm = s => s.normalize('NFKC').replace(/\s+/gu, '');
const digest = s => createHash('sha256').update(s).digest('hex');
const system = '根据前文续写中文小说，保持人称、时间和人物认知一致。只输出新正文，不复述已经发生的事。';

function continuation(history, chosen, ending) {
  const request = ending
    ? '紧接上文完成本场最后的动作或对白，在自然停笔处结束，不补总结。'
    : '从前文最后一句往下写，推进一个尚未完成的动作，保持叙述口吻。';
  return [
    {role:'system',content:system},
    {role:'user',content:'【已写正文】\n' + history + '\n\n' + request},
    {role:'assistant',content:chosen},
  ];
}

// Replace the final sentence with a similar-length earlier sentence. Keep context,
// voice and the preceding answer identical; never use the actual held-out prose as a negative.
function preference(messages) {
  const [sys, user, answer] = messages;
  const parts = answer.content.match(/[^。！？]+[。！？]+[”’」』]*/gu);
  if (!parts || parts.length < 3 || parts.join('') !== answer.content) return null;
  const end = parts.pop().trim();
  if (end.length < 14) return null;
  const echo = parts.slice(-5).reverse().map(x => x.trim()).find(x =>
    x !== end && x.length >= 14 && Math.abs(x.length - end.length) <= end.length * 0.3 &&
    x.endsWith('”') === end.endsWith('”'));
  if (!echo) return null;
  return {system:sys.content, prompt:user.content, chosen:answer.content, rejected:parts.join('') + echo};
}

// Input files are independent works or disjoint collections. Never guess book
// boundaries from chapter numbers. Work assignment is shared by every stage.
function disjointRows(rows) {
  const out = [];
  for (const row of rows) {
    const prior = out.at(-1)?.text || '';
    let body = row.text?.trim();
    if (!body) continue;
    if (prior && !row.chapterStart && !row.bookSpan) {
      for (let n = Math.min(body.length, prior.length); n >= 16; n--) {
        if (prior.endsWith(body.slice(0,n))) {
          body = body.slice(n).trimStart();
          break;
        }
      }
    }
    if (body) out.push({...row,text:body});
  }
  return out;
}

export function partitionWorks(sources) {
  const works = sources.filter(s => s.format === 'text_cpt').flatMap(s => {
    if (!s.rows[0]?.bookWork) return [s];
    const books=Map.groupBy(s.rows,r=>r.bookWork?.index);
    if (books.has(undefined)) throw Error('作品边界标记不完整');
    return [...books].map(([index,rows])=>({...s,id:s.id+'#'+index,name:rows[0].bookWork.name,rows}));
  }).map(s => {
    const rows = disjointRows(s.rows);
    const text = rows.map(x => (x.gapBefore?'\0':'')+norm(x.text)).join('');
    if (text.length < 160) throw new Error('作品过短，无法构造上下文　' + s.name);
    return {...s, rows, text, key:digest(text)};
  }).sort((a,b) => a.key.localeCompare(b.key));
  if (works.length < 3) throw new Error('至少选择三份相互独立的原文，分别留给训练、验证和测试');
  const testN = Math.max(1, Math.round(works.length * 0.05));
  const valN = Math.max(1, Math.round(works.length * 0.10));
  const seen = new Map();
  for (const [i,w] of works.entries()) {
    w.split = i < testN ? 'test' : i < testN + valN ? 'validation' : 'train';
    for (const {text} of w.rows) {
      const k = digest(norm(text));
      if (seen.has(k) && seen.get(k) !== w.id) throw new Error('原文跨作品重复，请先合并同一作品或移除重复文件');
      seen.set(k,w.id);
    }
  }
  if (new Set(works.map(w => w.key)).size !== works.length) throw new Error('同一作品不能重复分组');
  // Index non-overlapping spans, then scan at every offset to catch shifted chunk boundaries.
  // Any shared passage of 95 normalized characters contains at least one aligned 48-character span.
  const spans = new Map();
  for (const w of works) {
    for (let i = 0; i + 48 <= w.text.length; i += 48) spans.set(w.text.slice(i, i+48),w.id);
  }
  for (const w of works) {
    for (let i = 0; i + 48 <= w.text.length; i++) {
      const other = spans.get(w.text.slice(i,i+48));
      if (other !== undefined && other !== w.id) throw new Error('发现跨作品重复长段，请检查不同版本或重复收录的作品　' + w.name);
    }
  }
  const plan = digest(works.map(w => w.key + w.split).join('|'));
  return {plan,works};
}

export function buildWorkCorpus(sources) {
  const {plan,works}=partitionWorks(sources);
  const buckets = {cpt:[], sft:[], long:[], dpo:[]};
  const counts = {};
  function push(stage,w,task,data) {
    const key = [stage,w.split,task].join('/');
    counts[key] = (counts[key] || 0) + 1;
    buckets[stage].push({...data, edda:{plan,stage,work:w.key,split:w.split,task}});
  }
  for (const w of works) {
    if (w.split === 'test') continue;
    let history = '';
    for (const [i,r] of w.rows.entries()) {
      const body = r.text.trim();
      if (r.gapBefore) history = '';
      push('cpt',w,'prose',{text:body,...(i===0||r.gapBefore?{gapBefore:true,chapterStart:true}:{})});
      // Context must start inside this work, even for the first segment.
      const ending = i === w.rows.length - 1 || w.rows[i+1].chapterStart === true;
      const boundary = [...body.matchAll(/[。！？][”’」』]*/gu)].map(m => m.index + m[0].length)
        .filter(pos => pos >= 100 && pos <= body.length - 100)
        .sort((x,y) => Math.abs(x-body.length*0.45) - Math.abs(y-body.length*0.45))[0];
      const useHistory = history.length > 0 && !r.chapterStart;
      const prefix = useHistory ? history : body.slice(0,boundary || 0);
      const answer = useHistory ? body : body.slice(boundary || 0).trim();
      if (prefix && answer.length >= 60 && /[。！？…][”’」』）]*$/u.test(answer) && !norm(prefix).includes(norm(answer))) {
        const messages = continuation(prefix.slice(-600), answer, ending);
        push('sft',w,ending ? 'ending' : 'continuation',{messages});
        const pair = preference(messages);
        if (pair) push('dpo',w,'sentence_echo',pair);
      }
      if (history.length >= 1800 && body.length >= 100 && !norm(history).includes(norm(body)) && /[。！？…][”’」』）]*$/u.test(body)) {
        push('long',w,'long_context',{messages:continuation(history.slice(-6000),body,ending)});
      }
      history = (history + '\n\n' + body).trim().slice(-6000);
    }
  }
  // Existing rewrite pairs are optional. Only accept a unique exact source
  // match. Preserve the exact measured message if its tail comes from the same source.
  let skipped = 0;
  const known = new Set();
  const messageRows = sources.filter(x => x.format === 'messages').flatMap(s=>s.rows);
  // Prefer the measured pair if the same answer was also in a legacy dataset.
  for (const r of messageRows.sort((a,b)=>Number(!!b.sftBudget)-Number(!!a.sftBudget))) {
    const msg = r.messages || [];
    const out = msg.at(-1);
    const u = msg.at(-2);
    const at = u?.content.indexOf('【叙事人称】') ?? -1;
    if (out?.role !== 'assistant' || u?.role !== 'user' || at < 0 || msg[0]?.role !== 'system' ||
        !/【待文风改写的剧情逻辑初稿】|【本场创作指令】/.test(u.content)) { skipped++; continue; }
    const y = norm(out.content);
    const matched = works.filter(w => w.text.includes(y));
    if (y.length < 60 || known.has(y) || matched.length !== 1 || matched[0].split === 'test') { skipped++; continue; }
    const tail = u.content.slice(0,at).trim();
    const past = tail ? tail.match(/^【(?:上一段已定稿末尾|前文衔接末尾)[^】]*】\s*([\s\S]+)$/u)?.[1] : '';
    const verified = past !== undefined && matched[0].text.includes(norm(past)+y);
    if (r.sftBudget) {
      const task = u.content.includes('【本场创作指令】') ? 'creative' : 'rewrite';
      if (r.sftBudget.task !== task || msg.length !== 3 || !verified) { skipped++; continue; }
      push('sft',matched[0],task,{messages:msg,sftBudget:r.sftBudget});
    } else if (u.content.includes('【本场创作指令】')) {
      push('sft',matched[0],'creative',{messages:[msg[0],{role:'user',content:u.content.slice(at)},out]});
    } else {
      const plainDraft = u.content.split('【待文风改写的剧情逻辑初稿】').at(-1).trim();
      const narrativePov = u.content.slice(at).match(/^【叙事人称】([^\n【]+)/u)?.[1] || '第三人称';
      const styleNote = msg[0].content.match(/目标文风：([^\n]+)/u)?.[1] || '';
      const sceneEnd = matched[0].rows.some((row,i,rows) =>
        (i === rows.length-1 || rows[i+1].chapterStart) && norm(row.text).endsWith(y));
      const input = buildStyleRewriteMessages({plainDraft,narrativePov,styleNote,
        prevStyledTail:verified ? past : '',sceneEnd,targetChars:out.content.replace(/\s+/gu,'').length});
      push('sft',matched[0],'rewrite',{messages:[...input,out]});
    }
    known.add(y);
  }
  // A human-corrected preference pair inherits the split of its verified chosen prose.
  for (const s of sources.filter(x => x.format === 'dpo_preference')) {
    for (const r of s.rows) {
      const y = norm(r.chosen || '');
      const matched = works.filter(w => w.text.includes(y));
      if (y.length < 60 || !r.prompt || !r.rejected || norm(r.rejected) === y ||
          matched.length !== 1 || matched[0].split === 'test' ||
          works.some(w => w.split !== matched[0].split && w.text.includes(norm(r.rejected)))) {
        skipped++;
        continue;
      }
      push('dpo',matched[0],'reviewed',{system:r.system || '',prompt:r.prompt,chosen:r.chosen,rejected:r.rejected});
    }
  }
  const available = rows => ['train','validation'].every(split => rows.some(r => r.edda.split === split));
  if (!available(buckets.sft)) throw new Error('无法为训练和验证同时生成完整续写，请检查原文分段及句末标点');
  const replayN = Math.round(buckets.sft.filter(r => r.edda.split === 'train').length * 0.1);
  for (const r of GENERAL_CHINESE_REPLAY_ANCHORS.slice(0,replayN)) {
    push('sft',{key:'general',split:'train'},'replay',r);
  }
  for (const key of ['long','dpo']) if (!available(buckets[key])) delete buckets[key];
  return {plan,counts,skipped,buckets,works:works.map(({id,name,key,split}) => ({id,name,key,split}))};
}
