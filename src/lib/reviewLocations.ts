import { proseChars, proseMatches, runLocations } from './proseQuality.ts';

export type Location = {start:number; end:number; label:string};
export type ReviewItem = {reason:string; locations:Location[]; hint?:string};
type Paragraph = {start:number; text:string};

export function proseParagraphs(text:string):Paragraph[] {
  const result:Paragraph[] = [];
  for (const m of text.matchAll(/[^\n]+/gu)) {
    const value = m[0].trim();
    if (value) result.push({start:m.index + m[0].indexOf(value),text:value});
  }
  return result;
}

// Offsets index the original UTF-16 string. Counts shown to readers skip
// blank lines and count a surrogate pair as one character.
function location(paras:Paragraph[],start:number,end:number):Location {
  let i = 0;
  while (i+1 < paras.length && paras[i+1].start <= start) i++;
  const p = paras[i];
  const column = Array.from(p.text.slice(0, start-p.start)).length + 1;
  return {start,end,label:'第 '+(i+1)+' 段 · 第 '+column+' 字'};
}

export function quoteLocations(text:string,quotes:string[],normalized=false):Location[] {
  const paras = proseParagraphs(text);
  if (!paras.length || !quotes.length) return [];
  const offsets:number[] = [];
  let source = text;
  if (normalized) {
    source = '';
    for (const m of text.matchAll(/[\p{L}\p{N}]/gu)) {
      source += m[0];
      for (let i=0; i<m[0].length; i++) offsets.push(m.index+i);
    }
  }
  const found = new Map<number,Location>();
  for (const quote of new Set(quotes)) {
    if (!quote.trim()) continue;
    let pos = 0;
    while ((pos=source.indexOf(quote,pos)) !== -1) {
      const start = normalized ? offsets[pos] : pos;
      const end = normalized ? offsets[pos+quote.length-1]+1 : pos+quote.length;
      found.set(start,location(paras,start,end));
      pos += quote.length;
    }
  }
  return [...found.values()].sort((a,b)=>a.start-b.start);
}

function quoted(reason:string) {
  // Full chapter reviews enclose even dialogue in an outer pair of quotes.
  const issue = reason.match(/^“(.+)”　/u);
  const snippets = issue ? issue[1].split('”与“')
    : Array.from(reason.matchAll(/“([^”]{2,})”|「([^」]{2,})」|‘([^’]{2,})’|"([^"]{2,})"/gu),m=>m[1]||m[2]||m[3]||m[4]);
  return snippets.map(s=>s.length>=72 ? s.replace(/…$/u,'') : s);
}

export function reviewAlerts(text:string, alerts:string[], prompt:string, externalPrevious='', offset=0):ReviewItem[] {
  // A chapter's previous paragraphs include the exact separator at the seam.
  // Probe context, in contrast, lives outside the displayed output.
  const previous = offset ? text.slice(0,offset) : externalPrevious;
  const paras = proseParagraphs(text);
  return alerts.map(reason=>{
    if (/^(达到生成上限|检测到循环，已提前停止)/u.test(reason) && paras.length) {
      const last = paras[paras.length-1];
      const end = last.start+last.text.length;
      const start = end-Array.from(last.text).slice(-12).join('').length;
      return {reason,locations:[{start,end,label:'查看结尾 · 第 '+paras.length+' 段'}]};
    }
    if (/^(新增|本次写出) \d+ 字/u.test(reason)) return {reason,locations:[],hint:'核对本次生成的总字数'};
    if (reason.startsWith('未直接匹配')) return {reason,locations:[],hint:'请对照写作要求核对数值和单位'};
    const quotes = quoted(reason);
    let locations:Location[];
    if (/^(相同引语|连续 \d+ 句)/u.test(reason)) {
      locations = runLocations(reason,text.slice(offset),previous,offset).map(p=>location(paras,p.start,p.end));
    } else if (quotes.length) {
      locations = quoteLocations(text,quotes);
    } else {
      const keys = proseMatches(reason,prompt,text.slice(offset),previous);
      locations = quoteLocations(text,keys,true);
    }
    const unmatched = quotes.some(s=>!text.includes(s));
    const hint = unmatched ? '当前正文中找不到部分原句' : locations.length ? undefined : '未定位到具体原句，请通读核对';
    return {reason,locations,hint};
  });
}

function reviewLines(trace:string) {
  const reasons = new Set<string>();
  for (const m of trace.replace(/\r\n/g,'\n').matchAll(/(?:^|\n)【待复核】[ \t]*\n?([\s\S]*?)(?=\n\s*\n|\n【|$)/gu)) {
    for (const line of m[1].split('\n')) if (line.trim()) reasons.add(line.trim());
  }
  return [...reasons];
}

export function chapterReview(text:string, trace:string, prompt:string):ReviewItem[] {
  const reasons = reviewLines(trace);
  if (!reasons.length) return [{reason:'本章待复核',locations:[],hint:'未保存具体原因，请通读正文后再归档'}];
  const paras = proseParagraphs(text);
  const counts = [0];
  for (const p of paras) counts.push(counts[counts.length-1]+proseChars(p.text));
  const total = counts[counts.length-1];
  // Older continuations include only the new word count in the length alert.
  // Use it only if it maps exactly to a paragraph boundary. Never guess by percentage.
  const recorded = trace.match(/【续写范围】前文 (\d+) 字，新增 (\d+) 字/u);
  const added = Number(recorded?.[2] ?? reasons.join('\n').match(/^(?:新增|本次写出) (\d+) 字/mu)?.[1] ?? total);
  const before = total-added;
  const valid = (!recorded || Number(recorded[1])===before) && counts.includes(before);
  const offset = valid && before>0 ? paras[counts.indexOf(before)]?.start || 0 : 0;
  const items = reviewAlerts(text,reasons,prompt,'',offset);
  const scenes = [...trace.matchAll(/^【已写 (\d+) 字】第 (\d+) 幕/gmu)];
  if (!valid || trace.includes('【编辑脑校订全章】') || scenes.reduce((n,m)=>n+Number(m[1]),0)!==added) return items;
  let cursor = before;
  for (const [,size,id] of scenes) {
    const from = counts.indexOf(cursor);
    cursor += Number(size);
    const to = counts.indexOf(cursor);
    if (from<0 || to<=from) continue;
    for (const item of items) {
      if (!item.reason.startsWith('第 '+id+' 幕　') || item.locations.length) continue;
      const p = paras[from];
      const label = '幕首 · 第 '+(from+1)+(to===from+1?'':'～'+to)+' 段';
      item.locations = [{start:p.start,end:p.start+Array.from(p.text).slice(0,16).join('').length,label}];
      item.hint = '仅定位到本幕范围';
    }
  }
  return items;
}
