import {chunkRawNovelText} from './datasets.mjs';
import {partitionWorks} from './workCorpus.mjs';
import {getPlot,norm,hash} from './plotStore.mjs';

const chapter=/^(?:第[零一二三四五六七八九十百千万两〇\d]+[章节卷部回集]|chapter\s*\d+|序章|序幕|楔子|引子|尾声|终章|前言|后记|正文|附录|目\s*录|[一二三四五六七八九十百\d]+[、.．\s]|[一二三四五六七八九十百\d]+$)/iu;
const first=/^(?:第[一1１][章回节]|chapter\s*(?:1|I)\b|[一1１](?:[、.．\s]|$))/iu;
const numbered=/^(?:第[零一二三四五六七八九十百千万两〇\d０-９]+[章回节]|chapter\s*(?:\d+|[IVX]+)\b|[一二三四五六七八九十百\d０-９]+(?:[、.．\s]|$))/iu;
const startsBook=s=>first.test(s) || /^(?:序章|序幕|楔子|引子|第一[部卷篇])/u.test(s);
const separator=/^(?:[-—=*＊_·◆◇★☆]{3,}|[（(【]?(?:全书完|全文完|完)[)）】]?)$/u;
const bookTitle=/^(?:《[^》]{1,48}》|【[^】]{1,48}】|第[一二三四五六七八九十百\d]+篇[：:、\s]+.{1,40}|篇名[：:].{1,40})$/u;
const title=s=>s.replace(/^(?:[《【]|#{1,3}\s*|第[一二三四五六七八九十百\d]+篇[：:、\s]+|篇名[：:]\s*)|[》】]$/gu,'').trim();
// Dates signed at the end of a preface often sit on a line by themselves
// immediately before chapter one. Explicitly marked titles remain eligible.
const dateline=/^[一二三四五六七八九〇○零ＯO\d０-９]{2,4}\s*年(?:\s*[一二三四五六七八九十\d０-９]{1,3}\s*月(?:\s*[一二三四五六七八九十廿\d０-９]{1,3}\s*[日号])?|[春夏秋冬])?$/u;
const short=s=>s.length>0 && !dateline.test(s) && s.length<=26 && !chapter.test(title(s)) && !numbered.test(title(s)) && !separator.test(s) &&
  !/[。？！…，、：“”‘’；!?；]/u.test(s) && !/^(?:作者|著者|译者|版权|编者|出版|序言|内容简介)/u.test(s);
export const paragraphs=text=>text.trim().split(/\n+/u).map(t=>t.trim()).filter(Boolean);

// Use the distant chapter order as a structural signal without forwarding
// text or names from outside the disclosed review window.
export function chapterCues(lines) {
  const cues=new Map();
  let previous='未见编号';
  for(const [i,s] of lines.entries()) {
    if(separator.test(s) || bookTitle.test(s)) previous='分隔或篇名';
    else if(/^(?:序章|序幕|楔子|引子)(?:\s|$)/u.test(s)) previous='序章';
    else if(numbered.test(s)) {
      if(first.test(s)) cues.set(i+1,previous);
      previous='已有编号章节';
    }
  }
  return cues;
}

// Guesses only. Numbered chapters stay together unless numbering restarts.
export function detectWorks(lines,original,name) {
  const raw=paragraphs(original);
  const tocAt=raw.findIndex(s=>/^目\s*录[:：]?$/u.test(s));
  const toc=new Set();
  if (tocAt>=0) for (let s of raw.slice(tocAt+1,tocAt+501)) {
    s=s.replace(/(?:\.{2,}|…+|\s+)\s*\d+$/u,'').trim();
    if (s.length>55 || /[。！？]/u.test(s)) break;
    if (short(s)) toc.add(title(s));
  }
  const strong=s=>!chapter.test(title(s)) && (bookTitle.test(s)||toc.has(title(s)));
  const starts=[];
  let seenChapter=false, seenNumber=false, prose=0;
  const add=(i,label,heading,reason)=>{
    starts.push({line:i+1,name:label.slice(0,100),heading,reason});
    seenChapter=false;seenNumber=false;prose=0;
  };
  const firstTitle=lines[0]||'';
  const head=strong(firstTitle) || short(firstTitle) && (lines[1]?.length>=32 || startsBook(lines[1]||''));
  // A clean-up pass may have stripped the title but retained the prologue.
  const originalTitle=raw.length>1 && raw[1]===firstTitle && short(raw[0]) && startsBook(firstTitle) ? title(raw[0]) : '';
  const fallback=originalTitle||[...toc][0]||name;
  add(0,head?title(firstTitle):fallback,head,head?'篇首短标题':'正文起点');
  for (let i=0;i<lines.length;i++) {
    const s=lines[i];
    if (i===0 && head) continue;
    const sep=separator.test(lines[i-1]||'');
    // A prologue followed by chapter one is not a numbering restart.
    const reset=seenNumber && first.test(s);
    const heading=short(s) && (strong(s)||sep||startsBook(lines[i+1]||'')||
      (lines[i-1]?.length>=40 && lines[i+1]?.length>=40 && !seenChapter));
    if (i && prose>=80 && (heading||reset||sep && s.length>=40)) {
      add(i,heading?title(s):'作品 '+(starts.length+1),heading,
        reset?'存疑 · 章节编号重新开始':sep?'存疑 · 分隔符后':toc.has(title(s))?'与目录篇名相符':
        bookTitle.test(s)?'独立篇名':'存疑 · 独立短行');
    }
    if (numbered.test(s)) seenNumber=true;
    if (chapter.test(s) || numbered.test(s)) seenChapter=true;
    else if (!separator.test(s)&&!heading) prose+=s.length;
  }
  return starts;
}

export function sectionRows(lines,starts) {
  if (!Array.isArray(starts)||!starts.length||starts.length>500||starts[0]?.line!==1)
    throw Error('首篇必须从清洗后的第 1 段开始，最多确认 500 部作品');
  const rows=[],bounds=[],keys=new Set();
  for (const [index,s] of starts.entries()) {
    const name=String(s.name||'').trim().slice(0,100);
    const at=s.line-1, end=(starts[index+1]?.line??lines.length+1)-1;
    if (!Number.isSafeInteger(s.line)||at<0||at>=lines.length||end<=at||!name) throw Error('请按顺序填写篇名和互不重复的起始段号');
    if (s.heading && lines[at].length>60) throw Error('长段正文不能标成标题');
    // A confirmed work can still contain explicit scene dividers. Removing
    // their typography must not also remove their context boundary.
    const blocks=[[]];
    for(const line of lines.slice(at+Number(!!s.heading),end)) {
      if(separator.test(line)) {
        if(blocks.at(-1).length)blocks.push([]);
      } else blocks.at(-1).push(line);
    }
    if (!blocks[0].length) throw Error('边界之间没有正文，请合并或调整作品');
    const items=blocks.flatMap(b=>chunkRawNovelText(b.join('\n\n'),{
      splitMode:'chapter',chunkChars:1000,overlapChars:0,preserveText:true}));
    if (!items.length) throw Error('作品没有可用正文，请调整边界');
    const key=hash(norm(items.map(r=>r.text).join('')));
    const duplicate=keys.has(key);keys.add(key);
    bounds.push({line:s.line,name,heading:!!s.heading,reason:s.reason||'手动确认',duplicate,
      first:items[0].text.slice(0,55),last:items.at(-1).text.slice(-55),chars:items.reduce((n,r)=>n+norm(r.text).length,0)});
    for (const [n,item] of items.entries()) rows.push({...item,bookWork:{index,name},
      ...(n===0?{chapterStart:true,gapBefore:true}:{})});
  }
  return {rows,bounds};
}

// Assign the split once for the retained source. A held-out work never enters extraction.
export function groupBook(rows,id) {
  const candidates=Map.groupBy(rows,r=>r.bookWork?.index);
  if (candidates.has(undefined)||candidates.size<3) return {rows};
  const eligible=new Set([...candidates].filter(([,parts])=>parts.some(r=>r.text.length>=100) &&
    parts.reduce((n,r)=>n+norm(r.text).length,0)>=160).map(([i])=>i));
  const shortWorks=[...candidates].filter(([i])=>!eligible.has(i)).map(([,parts])=>parts[0].bookWork.name);
  if (eligible.size<3) return {rows,shortWorks};
  rows=rows.filter(r=>eligible.has(r.bookWork.index));
  const {works,plan}=partitionWorks([{id,format:'text_cpt',rows}]);
  const list=works.map(({key,name,split})=>({key,name,split}));
  const assignments=new Map(works.map(w=>[w.rows[0].bookWork.index,w]));
  const records=[];
  for (const r of rows) {
    const w=assignments.get(r.bookWork.index);
    if (w.split==='test') continue;
    const start=records.at(-1)?.edda.work!==w.key;
    records.push({...r,...(start?{chapterStart:true,gapBefore:true}:{}),edda:{plan,stage:'cpt',work:w.key,split:w.split,task:'prose'}});
  }
  records[0].edda.works=list;
  return {rows:records,shortWorks,group:{plan,works:list}};
}

export function groupAnswers(records,source,group) {
  if (!group) return records;
  const splits=new Set();
  for(const r of records) {
    const meta=r.sftBudget;
    if(meta.task==='replay'){
      r.edda={plan:group.plan,stage:'sft',work:'general',split:'train',task:'replay'};
      continue;
    }
    const plot=getPlot(meta.plotId);
    const row=source[plot?.source?.index];
    const answer=r.messages.at(-1).content;
    if (!row?.edda || row.edda.plan!==group.plan || row.edda.split==='test' || plot.source.prose!==answer ||
      !norm(row.text).includes(norm(answer))) throw Error('提炼答案与作品来源不一致，已停止入库');
    r.edda={plan:group.plan,stage:'sft',work:row.edda.work,split:row.edda.split,task:meta.position||meta.task};
    splits.add(r.edda.split);
  }
  if (!splits.has('train')||!splits.has('validation')) throw Error('有分区没有通过质检的改写。原文和剧情已保存，请复核质量设置后继续。');
  records[0].edda.works=group.works;
  records[0].edda.measured={targetModel:records[0].sftBudget.targetModel,count:records.length,
    maxTokens:records.reduce((n,r)=>Math.max(n,r.sftBudget.tokens),0)};
  return records;
}
