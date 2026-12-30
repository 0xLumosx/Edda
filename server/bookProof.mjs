import fs from 'node:fs';
import path from 'node:path';
import {spawn} from 'node:child_process';
import {createInterface} from 'node:readline';
import {fileURLToPath} from 'node:url';
import {DATA_DIR} from './db.mjs';
import {ruleCandidates} from './proofreading.mjs';
import {reviewSummary} from '../src/lib/bookReview.ts';

export const size = text => [...text.replace(/\s/gu,'')].length;
// A model suggestion must restore a known expression at this position. The gap alone
// cannot resolve proper nouns, scientific terms, historical spellings or a quoted name.
const expressions = [
  '已经','自己','应该','相信','时候','时间','眼睛','回头','回答','开始','离开','刹那间','睁开','抬起头',
  '突然','清晰','清楚','似乎','仿佛','意识到','不知不觉','不可思议','难以置信','恍然大悟','毫不犹豫',
  '竟然','仍然','居然','立即','毫无','仔细','准备','发生','抬头','屏幕','空气','声音','沉默','微笑',
  '倒吸一口','目瞪口呆','一动不动','不由自主','自言自语','不知所措','低下头','转过身','大吃一惊',
];
const confusions = ['己已巳以','因应','自白','时吋','侯候','晴睛','睛晴精','睁挣','回冋囬','开幵','离高',
  '失头','然燃','清请情','晰淅','乎呼','佛拂','意竟','识织','思恩','议仪','置直','晃恍',
  '悟误','豪毫','由犹','豫预','仍扔','即既','细组','备各','生声','抬台','幕暮','汽气','沉沈',
  '笑笶','吸汲','瞪登','动功','低底','转传','惊凉','主住','言岩'];

function supported(text,offset,before,after) {
  if (!confusions.some(group=>group.includes(before)&&group.includes(after))) return false;
  if (/[〇零一二三四五六七八九十百千万亿两点负秒年月日]/u.test(before+after)) return false;
  const around = text.slice(Math.max(0,offset-4),offset+5);
  if (/[0-9a-zA-Z《》]/u.test(around) || /(?:叫作|叫做|名叫|姓|代号|型号|星系|博士|教授|先生|女士)/u.test(around)) return false;
  return expressions.some(word=>[...word].some((c,i)=>{
    const start=offset-i;
    return c===after && start>=0 && text.slice(start,offset)===word.slice(0,i) &&
      text.slice(offset+1,start+word.length)===word.slice(i+1);
  }));
}

function ranges(text) {
  const out=[];
  let start=0, closing='';
  for (let i=0; i<text.length; i++) {
    const c=text[i];
    if (!closing && '“「『‘'.includes(c)) closing='”」』’'['“「『‘'.indexOf(c)];
    if (c===closing) closing='';
    if (c==='\n') closing='';
    if (closing || !(/[。！？!?\n]/u.test(c) || (/[”」』’]/u.test(c)&&/[。！？!?]/u.test(text[i-1])))) continue;
    while (i+1<text.length && /[。！？!?」』”’）]/u.test(text[i+1])) i++;
    out.push([start,i+1]);start=i+1;
  }
  if (start<text.length) out.push([start,text.length]);
  return out;
}

export function candidates(rows, predictions) {
  const edits=ruleCandidates(rows).filter(e=>{
    if (!e.after) return true;
    const text=rows[e.index].text;
    const left=text.slice(Math.max(0,e.offset-8),e.offset);
    const right=text.slice(e.offset+e.before.length,e.offset+e.before.length+4);
    return !/(?:姓|名叫|叫做|人称|代号|型号|绰号|取名|命名为|书名|《)[“「『]?$/u.test(left)
      && !/^(?:博士|教授|先生|女士|星系|舰长|》)/u.test(right);
  });
  const rules=Map.groupBy(edits,x=>x.index);
  for (const [index,offset,before,after,score] of predictions) {
    const text=rows[index]?.text;
    if (!text || text[offset]!==before) throw Error('MacBERT 字符位置与原文不符，已停止');
    const match=rules.get(index)?.find(e=>e.offset<=offset && offset<e.offset+e.before.length);
    if (match) {
      if (match.after && match.after[offset-match.offset]===after) match.score=score;
      continue;
    }
    if (score<5 || !supported(text,offset,before,after)) continue;
    edits.push({index,offset,before,after,score,reason:'MacBERT 形近字建议，匹配常用词，待核对'});
  }
  const boundaries=new Map();
  for (const e of edits) {
    const {index,offset,before}=e;
    const text=rows[index].text;
    if (!boundaries.has(index)) boundaries.set(index,ranges(text));
    const [start,end]=boundaries.get(index).find(([a,b])=>a<=offset && b>=offset+before.length);
    Object.assign(e,{start,end,size:size(text.slice(start,end)),id:index+'-'+offset,
      context:text.slice(Math.max(0,offset-24),offset+before.length+24)});
  }
  return edits.sort((a,b)=>a.index-b.index||a.offset-b.offset);
}

export async function scanBook(file, rows, progress, signal) {
  const root=process.env.EDDA_MACBERT_DIR || path.join(DATA_DIR,'macbert');
  const python=process.env.EDDA_MACBERT_PYTHON || path.join(DATA_DIR,'macbert-env','bin','python');
  if (![python,...['vocab.txt','config.json','model.safetensors'].map(f=>path.join(root,f))].every(f=>fs.existsSync(f)))
    throw Error('本地 MacBERT 模型或 Python 环境未安装，原件已保存。请联系管理员配置后重试。');
  const child=spawn(python,['-I','-B',fileURLToPath(new URL('./macbert_scan.py',import.meta.url)),root,file],
    {stdio:['ignore','pipe','pipe'],signal,env:{...process.env,HF_HUB_OFFLINE:'1',HF_HUB_DISABLE_TELEMETRY:'1',
      TOKENIZERS_PARALLELISM:'false',HF_HUB_DISABLE_PROGRESS_BARS:'1'}});
  const exit=new Promise(resolve=>{
    child.on('error',()=>resolve(-1));
    child.on('close',resolve);
  });
  child.stderr.resume();
  let device,done=false;
  const predictions=[];
  const timer=setTimeout(()=>child.kill(),180000);
  try {
    for await (const line of createInterface({input:child.stdout})) {
      timer.refresh();
      const event=JSON.parse(line);
      if (event.device) device=event.device;
      if (event.done) done=true;
      if (event.candidates) {
        predictions.push(...event.candidates);
        progress(event.through,rows.length);
      }
    }
    if (await exit !== 0 || !done || !device) throw Error('本地 MacBERT 离线校对未完成。请检查模型、词表与运行环境后重试。');
    return {edits:candidates(rows,predictions),device,modelCandidates:predictions.length};
  } finally {clearTimeout(timer);if(child.exitCode===null) child.kill();}
}

export function prepareCopy(source,edits,choices) {
  const ids=new Set(edits.map(e=>e.id));
  for (const key of Object.keys(choices)) if (!ids.has(key)) throw Error('校对位置已变化，请刷新后再确认');
  const decisions=edits.map(e=>{
    const action=choices[e.id];
    if (!['keep','skip','correct'].includes(action) || (action==='correct' && !e.after)) throw Error('请检查改字选项');
    return {...e,action};
  });
  const summary=reviewSummary(edits,choices,source.reduce((n,r)=>n+size(r.text),0));
  const cuts=Map.groupBy(summary.excluded,c=>c.index);
  const fixes=Map.groupBy(decisions.filter(e=>e.action==='correct'),e=>e.index);
  const rows=[];
  let gap=false;
  for (const [index,row] of source.entries()) {
    let from=0;
    for (const cut of [...cuts.get(index)||[],{start:row.text.length}]) {
      let text=row.text.slice(from,cut.start);
      for (const e of (fixes.get(index)||[]).toReversed()) {
        if (e.offset<from || e.offset>=cut.start) continue;
        const at=e.offset-from;
        if (text.slice(at,at+e.before.length)!==e.before) throw Error('校订位置与原文不符');
        text=text.slice(0,at)+e.after+text.slice(at+e.before.length);
      }
      if (text.trim()) rows.push({...row,text:text.trim(),bookSpan:{index,from,to:cut.start},
        ...(gap?{chapterStart:true,gapBefore:true}:{})});
      gap=cut.end!==undefined || (gap && !text.trim());
      from=cut.end;
    }
  }
  return {rows,summary,decisions};
}
