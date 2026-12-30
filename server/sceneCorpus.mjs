import {createHash} from 'node:crypto';
import {buildStyleRewriteMessages} from '../src/lib/writingFlow.ts';
import {inspectProse} from '../src/lib/proseQuality.ts';
import {fitMessages} from './sftBudget.mjs';
import {draftIssue} from './plotMigration.mjs';

const digest = x => createHash('sha256').update(JSON.stringify(x)).digest('hex');
const norm = x => x.normalize('NFKC').replace(/\s+/gu,'');
const length = x => x.replace(/\s+/gu,'').length;
export const complete = x => /[。？！…!?．.][”’"」』）]*$/u.test(x);
export const heading = /^(?:第[一二三四五六七八九十百〇零\d]+[章节部回卷](?:\s+.{0,32})?|《[^》]{1,25}》|尾声(?:：.*)?|序章|引子|【完】|（全文完）)$/u;

// A reviewed manifest carries offsets into immutable inputs, never inferred book splits.
// Reconcile sliding-window overlaps before applying each title boundary.
export function collectWorks(raw, manifest) {
  const {starts,omit=[]}=manifest;
  const groups=starts.map(({name,split})=>({name,split,rows:[]}));
  if (starts[0]?.index!==0 || !['train','validation','test'].every(s=>groups.some(w=>w.split===s)))
    throw Error('需要明确给出三组作品的起点');
  let current=-1, gap=true;
  for (const [index,{text}] of raw.entries()) {
    if (omit.includes(index)) {gap=true; continue;}
    if (!text || /[\uE000-\uF8FF\uFFFD]/u.test(text)) throw Error('缺字或空行 '+index);
    let start=0;
    if (index && !gap) {
      const before=raw[index-1].text;
      for (let n=Math.min(before.length,text.length);n>=8;n--) {
        if (before.endsWith(text.slice(0,n))) {start=n;break;}
      }
    }
    function emit(end) {
      const body=text.slice(start,end).trim();
      if (!body) return;
      if (current<0) throw Error('首行未归组');
      groups[current].rows.push({text:body,index,start,end,gapBefore:gap});
      gap=false;
    }
    while (starts[current+1]?.index===index) {
      const key=starts[current+1].marker;
      const pos=key?text.indexOf(key,start):start;
      if (pos<start || (key && text.indexOf(key,pos+1)>=0)) throw Error('作品边界不唯一 '+index);
      emit(pos);
      current++;
      gap=true;
      start=pos+(key?.length||0);
    }
    emit(text.length);
  }
  if (current+1!==groups.length) throw Error('原文与作品清单不一致');
  const spans=new Map();
  for (const w of groups) {
    w.text=w.rows.map(r=>(r.gapBefore?'\0':'')+norm(r.text)).join('');
    if (w.text.length<100) throw Error('空作品 '+w.name);
    w.key=digest(w.text);
    for (let i=0;i+48<=w.text.length;i+=48) {
      const k=w.text.slice(i,i+48);
      if (spans.has(k) && spans.get(k)!==w.split) throw Error('分区重复 '+w.name);
      spans.set(k,w.split);
    }
  }
  for (const w of groups) for (let i=0;i+48<=w.text.length;i++) {
    const hit=spans.get(w.text.slice(i,i+48));
    if (hit && hit!==w.split) throw Error('分区有重复长段 '+w.name+' '+i);
  }
  return groups;
}

export async function renderScene(budget,{draft,tail,answer,pov,style,ending,plotId},allowOverflow=false) {
  const targetChars=length(answer);
  const variants=[...new Set([tail,tail.slice(-80),''])].map(prevStyledTail=>[
    ...buildStyleRewriteMessages({plainDraft:draft,prevStyledTail,narrativePov:pov,
      styleNote:style,targetChars,sceneEnd:ending}),{role:'assistant',content:answer}]);
  const result=await fitMessages(budget,variants,{task:'rewrite',targetChars,sceneEnd:ending,...(plotId?{plotId}:{})});
  if (!allowOverflow && result.overflow) throw Error('样本需重新对齐切分，完整长度 '+result.overflow);
  return result;
}

export async function buildScenes({raw,old,manifest,budget}) {
  if (digest(raw)!==manifest.raw || digest(old.map(r=>r.messages))!==manifest.messages)
    throw Error('校订数据已变更，不能套用旧位置');
  const groups=collectWorks(raw,manifest);
  const works=groups.map(({name,key,split})=>({name,key,split,sceneVersion:1}));
  const plan=digest(works);
  const buckets={cpt:[],sft:[]},counts={},held=[],used=new Set(),cutIssues=[];
  function add(stage,w,task,row,extra={}) {
    if(w.split==='test') throw Error('测试集禁止入库');
    const k=stage+'/'+w.split+'/'+task;
    counts[k]=(counts[k]||0)+1;
    buckets[stage].push({...row,edda:{plan,work:w.key,stage,split:w.split,task,...extra}});
  }
  for (const w of groups) {
    if (w.split==='test') continue;
    for (const r of w.rows) {
      const text=r.text.split('\n').filter(l=>!heading.test(l.trim())).join('\n').trim();
      if(text) add('cpt',w,'prose',{text,...(r.gapBefore?{gapBefore:true,chapterStart:true}:{})},
        {source:r.index,start:r.start,end:r.end});
    }
    w.cpt=buckets.cpt.filter(r=>r.edda.work===w.key).map(r=>(r.gapBefore?'\0':'')+norm(r.text)).join('');
  }
  for (const [i,r] of old.entries()) {
    const hold=reason=>held.push({i,reason});
    const {messages:m}=r;
    if (r.sftBudget?.task==='replay') {
      const row=await fitMessages(budget,[m],{task:'replay'});
      if (row.overflow) throw Error('回放超过预算 '+i);
      add('sft',{key:'general',split:'train'},'replay',row,{parentIndex:i});
      continue;
    }
    if (manifest.hold?.includes(i)) {hold('人工复核或跨场景');continue;}
    const y=m.at(-1).content;
    const [header,draft]=m.at(-2).content.split('【待文风改写的剧情逻辑初稿】');
    if (!draft || !complete(y)) {hold('非完整改写');continue;}
    const text=norm(y);
    const hits=groups.filter(w=>w.text.includes(text));
    if (hits.length!==1 || hits[0].text.indexOf(text)!==hits[0].text.lastIndexOf(text)) {hold('跨界或多处命中');continue;}
    const w=hits[0];
    if (w.split==='test') {hold('测试作品');continue;}
    if (!w.cpt.includes(text)) {hold('含标题或跨缺口');continue;}
    if (used.has(text)) {hold('重复答案');continue;}
    const style=m[0].content.match(/目标文风：([^\n]+)/)?.[1]||'';
    const pov=header.match(/【叙事人称】([^\n]+)/)?.[1]||'第三人称';
    const prev=(header.match(/【上一段[^】]*】\s*([\s\S]*?)\n\s*【/)?.[1]||'').trim();
    const pos=w.cpt.indexOf(text);
    let tail=manifest.open.includes(i)?'':prev;
    // Never let old context cross a work, a removed chunk or a heading.
    if (tail && !w.cpt.slice(0,pos).endsWith(norm(tail))) {
      const prefix=w.cpt.slice(0,pos).split('\0').at(-1);
      while(tail.length && !prefix.endsWith(norm(tail))) tail=tail.slice(1);
      if(length(tail)<32) tail='';
    }
    let pieces=[{answer:y,draft:draft.trim(),tail,ending:manifest.end.includes(i)}];
    const cut=manifest.cuts[i];
    if (cut) {
      const [a,b]=cut;
      const pair=[{answer:y.slice(0,a).trim(),draft:draft.trim().slice(0,b).trim(),tail,ending:!!cut[2]},
        {answer:y.slice(a).trim(),draft:draft.trim().slice(b).trim(),tail:cut[2]?'':y.slice(0,a).trim().slice(-160),ending:manifest.end.includes(i)}];
      const fail=pair.map(p=>!complete(p.answer)?'断句':draftIssue(p.draft,p.answer)).find(Boolean);
      if (!fail && pair.map(p=>norm(p.answer)).join('')===text) pieces=pair;
      else cutIssues.push({i,reason:fail||'内容未对齐'});
    }
    const rows=[];
    for (const [part,piece] of pieces.entries()) {
      const {answer,draft}=piece;
      if (!complete(answer)||draftIssue(draft,answer)||inspectProse(draft,answer).dialogueRun>=3) break;
      const row=await renderScene(budget,{...piece,pov,style});
      rows.push({row,part});
    }
    if (rows.length!==pieces.length) {hold('复检未通过');continue;}
    used.add(text);
    for (const {row,part} of rows) add('sft',w,row.sftBudget.position,row,{parentIndex:i,part});
  }
  for (const [stage,bucket] of Object.entries(buckets)) {
    if (!['train','validation'].every(k=>bucket.some(r=>r.edda.split===k))) throw Error('缺少分区 '+stage);
    bucket[0].edda.works=works;
    if(stage==='sft') bucket[0].edda.measured={targetModel:budget.config.targetModel,
      maxTokens:Math.max(...bucket.map(r=>r.sftBudget.tokens)),count:bucket.length};
  }
  return {plan,works,counts,held,cutIssues,used:used.size,buckets};
}
