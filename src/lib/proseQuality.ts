// Word counts match WriteView. Similarity checks ignore spacing and punctuation.
export const proseChars = (s: string) => s.replace(/\s+/gu, '').length;
const clean = (s: string) => s.replace(/[^\p{L}\p{N}]/gu, '');

function longest(a: string, b?: string) {
  let lo = 0, hi = b === undefined ? Math.floor(a.length / 2) : Math.min(a.length, b.length);
  const matches = (n: number) => {
    const positions = new Map<string, number>();
    for (let i = 0; i <= a.length - n; i++) {
      const part = a.slice(i, i + n);
      const prev = positions.get(part);
      if (prev === undefined) positions.set(part, i);
      else if (b === undefined && i - prev >= n) return true;
    }
    if (b !== undefined) {
      for (let i = 0; i <= b.length - n; i++) if (positions.has(b.slice(i, i + n))) return true;
    }
    return false;
  };
  // Starting small keeps common non-repetitive passages cheap.
  let step = 4;
  while (step < hi && matches(step)) { lo = step; step *= 2; }
  hi = Math.min(hi, step);
  while (lo < hi) {
    const mid = Math.ceil((lo + hi) / 2);
    if (matches(mid)) lo = mid;
    else hi = mid - 1;
  }
  return lo;
}

// Compare local turns only. A recurring name in quotes isn't a new utterance,
// and two lines already in the saved chapter must not condemn the next block.
function similarity(a: string, b: string) {
  if (a === b) return 1;
  const length = Math.max(a.length, b.length);
  if (!length || Math.min(a.length, b.length) < length * 0.65) return 0;
  const row = Array.from({length: b.length + 1}, (_, i) => i);
  for (let i = 1; i <= a.length; i++) {
    let diagonal = row[0];
    row[0] = i;
    for (let j = 1; j <= b.length; j++) {
      const old = row[j];
      row[j] = Math.min(old + 1, row[j - 1] + 1, diagonal + Number(a[i - 1] !== b[j - 1]));
      diagonal = old;
    }
  }
  return 1 - row[b.length] / length;
}

function dialogueSimilarity(text: string, start: number) {
  let prev = '', end = 0, max = 0, echo = false;
  let example = '';
  let pair: string[] = [], best = 0;
  function record(a: string, b: string, score: number) {
    echo = true;
    example ||= b.slice(0,48);
    if (score > best) { pair = [a,b]; best = score; }
  }
  const recent: {line:string; end:number}[] = [];
  for (const m of text.matchAll(/[“「"]([^”」"\n]{1,500})(?:[”」"]|$)/gu)) {
    const value = clean(m[1]);
    const gap = clean(text.slice(end, m.index)).length;
    if (m.index >= start && gap <= 30) {
      const n = Math.min(prev.length, value.length);
      const score = n >= 12 || (gap <= 12 && n >= 3 && prev === value) ? similarity(prev, value) : 0;
      max = Math.max(max, score);
      if (n >= 8 && score >= 0.85) record(prev,value,score);
    }
    if (m.index >= start && value.length >= 8) {
      // Speakers sometimes alternate, inserting a vocative or a short answer
      // between two copies of the same question. Compare within the exchange.
      let variants = 0;
      for (const turn of recent) {
        if (m.index - turn.end > 300) continue;
        const score = similarity(turn.line,value);
        if (score >= 0.85 || (score >= 0.72 && ++variants >= 2)) {
          record(turn.line,value,score);
          max = Math.max(max,score);
        }
      }
    }
    prev = value;
    end = m.index + m[0].length;
    if (value.length>=8 && value.length<=160) {
      recent.push({line:value,end});
      if (recent.length>8) recent.shift();
    }
  }
  return {dialogue: Math.round(max * 100), echo, example, pair};
}

// Exact copies nearby, including ABA exchanges and repeats straddling the seam.
// Ignore matches wholly in the old text.
function localEcho(text: string, start: number) {
  const seen = new Map<string, number>();
  for (let i = 0; i <= text.length - 16; i++) {
    const key = text.slice(i, i + 16);
    const prior = seen.get(key);
    if (prior === undefined || i - prior > 160) seen.set(key, i);
    else if (i - prior >= 16) {
      if (i + 16 > start) return key;
      seen.set(key, i);
    }
  }
  return false;
}

// A changed subject can hide an otherwise identical pair of clauses. Require
// words on *both* sides of a punctuation break. A recurring name or long
// technical term on its own should not trip this wider window.
function repeatedClauses(previous: string, next: string) {
  const back = previous.slice(-900).replace(/\s+/gu,'');
  const text = back + next.replace(/\s+/gu,'');
  const seen = new Map<string,number>();
  const width = 16;
  for (const mark of text.matchAll(/[，。；！？,;!?]/gu)) {
    const i = mark.index;
    for (let left=6;left<=width-6;left++) {
      const end = i+1+width-left;
      if (i<left || end>text.length) continue;
      const a = text.slice(i-left,i), b = text.slice(i+1,end);
      if (!/^\p{L}+$/u.test(a) || !/^\p{L}+$/u.test(b)) continue;
      const key = a+'|'+b;
      const last = seen.get(key);
      if (last!==undefined && i-last>width && i-last<=520 && end>back.length) return a+b;
      seen.set(key,i);
    }
  }
  return false;
}

// A paragraph can be replayed with small edits between its sentences. Look
// for distinct islands of matching text in the same order in both passages.
// One repeated term, a refrain or a single long match is insufficient.
function repeatedPassage(text: string, start: number) {
  const seen = new Map<string, number>();
  const matches: {a: number; b: number; size: number}[] = [];
  const width = 8;
  for (let b = 0; b + width <= text.length; b++) {
    const key = text.slice(b, b + width);
    const a = seen.get(key);
    seen.set(key, b);
    if (a === undefined || b - a < 24 || b - a > 520 ||
        (a && text[a - 1] === text[b - 1])) continue;
    let size = width;
    while (size < 20 && b + size < text.length && text[a + size] === text[b + size]) size++;
    while (matches.length && b - matches[0].b > 125) matches.shift();
    if (b + size > start) {
      let left = a, right = b, count = 1, total = size;
      for (let n = matches.length - 1; n >= 0; n--) {
        const m = matches[n];
        if (m.a + m.size >= left || m.b + m.size >= right ||
            Math.abs((b - a) - (m.b - m.a)) > 36 || m.b < a + size) continue;
        count++;
        total += m.size;
        if ((count >= 3 && total >= 27) ||
            (count === 2 && Math.min(m.size, size) >= 14 && total >= 32 && b - m.b < 66)) return text.slice(b,b+size);
        left = m.a;
        right = m.b;
      }
    }
    matches.push({a,b,size});
  }
  return false;
}

// A repeated sentence with a changed object or speaker often avoids exact
// matching. Require three closely spaced variants or adjacent identical lines.
function alternatingLines(text: string, start: number) {
  const lines: string[] = [];
  for (const m of text.matchAll(/[^。！？!?；;\n]+/gu)) {
    const s = clean(m[0]);
    if (!s) continue;
    if (m.index + m[0].length > start && s.length >= 8 && s.length <= 120) {
      if (lines.at(-1) === s) return [s];
      if (s.length >= 10) {
        const hits: string[] = [];
        for (const prev of lines) {
          if (prev.length >= 10 && prev.length <= 120 && similarity(prev, s) >= 0.76) {
            hits.push(prev);
            if (hits.length >= 2) return [...hits,s];
          }
        }
      }
    }
    lines.push(s);
    if (lines.length > 5) lines.shift();
  }
  return false;
}

// Do not count repeated quoted terms separated by whole paragraphs as a dialogue loop.
type Span = {start:number; end:number};
function runMatches(text: string, start = 0, capture?:'dialogue'|'lead') {
  let last = '', end = 0, count = 0, dialogueRun = 0;
  const spans:Span[] = [];
  let bestEnd = 0;
  for (const m of text.matchAll(/[“「"]([^”」"\n]{1,100})[”」"]/gu)) {
    const value = clean(m[1]);
    count = value && value === last && clean(text.slice(end, m.index)).length <= 12 ? count + 1 : 1;
    if (capture==='dialogue') spans.push({start:m.index+1,end:m.index+1+m[1].length});
    if (m.index >= start && count > dialogueRun) { dialogueRun = count; bestEnd = spans.length; }
    last = value;
    end = m.index + m[0].length;
  }
  let prefix = '', run = 0, phraseRun = 0;
  for (const line of text.matchAll(/[^。！？!?；;\n]+/gu)) {
    const words = clean(line[0]);
    if (!words) continue;
    const lead = words.length >= 10 ? words.slice(0, 6) : '';
    run = lead && lead === prefix ? run + 1 : 1;
    prefix = lead;
    if (capture==='lead') {
      const prefix = line[0].match(/^(?:[^\p{L}\p{N}]*[\p{L}\p{N}]){6}/u)?.[0] || line[0];
      spans.push({start:line.index+prefix.search(/[\p{L}\p{N}]/u),end:line.index+prefix.length});
    }
    if (line.index + line[0].length > start && run > phraseRun) {
      phraseRun = run;
      if (capture==='lead') bestEnd = spans.length;
    }
  }
  return {dialogueRun, phraseRun, spans, bestEnd};
}

export function repetitionRuns(text: string, start = 0) {
  const {dialogueRun, phraseRun} = runMatches(text,start);
  return {dialogueRun, phraseRun};
}

// Anchor only the reported run. A one-word reply may also occur many times
// in the surrounding narration or in other, unrelated conversations.
export function runLocations(alert:string, prose:string, previous:string, offset:number):Span[] {
  const kind = alert.startsWith('相同引语') ? 'dialogue' : 'lead';
  const tail = previous.slice(-350);
  const match = runMatches(tail+'\n'+prose,tail.length+1,kind);
  const count = kind==='dialogue' ? match.dialogueRun : match.phraseRun;
  if (!count || count!==Number(alert.match(/\d+/u)?.[0])) return [];
  return match.spans.slice(match.bestEnd-count,match.bestEnd).flatMap(span=>{
    const delta = offset-tail.length-Number(span.start>tail.length);
    return span.start+delta<0 ? [] : [{start:span.start+delta,end:span.end+delta}];
  });
}

function numeral(s: string) {
  const digits = '零一二三四五六七八九';
  const units: Record<string, number> = { 十: 10, 百: 100, 千: 1000, 万: 10000, 亿: 100000000 };
  let total = 0, section = 0, n = 0;
  for (const c of s.replace(/两/g, '二').replace(/〇/g, '零')) {
    const unit = units[c];
    if (!unit) n = n * 10 + (digits.includes(c) ? digits.indexOf(c) : Number(c));
    else {
      if (unit < 10000) section += (n || 1) * unit;
      else { total += (section + n || 1) * unit; section = 0; }
      n = 0;
    }
  }
  return total + section + n;
}

// Only flag missing literal quantities. Causality and unit conversions require the editor.
function quantities(s: string) {
  const result = new Map<string, string>();
  for (const m of s.normalize('NFKC').matchAll(/([0-9零〇一二三四五六七八九两十百千万亿]+?(?:\.\d+)?)(?:个)?\s*(公里|千米|毫米|厘米|米|毫秒|微秒|纳秒|秒|分钟|小时|天|公斤|千克|赫兹|兆赫|光年|km|ms|Hz|%)/gu)) {
    const value = m[1].includes('.') ? Number(m[1]) : numeral(m[1]);
    if (Number.isFinite(value)) result.set(String(value) + m[2].replace(/^(千米|km)$/, '公里').replace(/^ms$/, '毫秒'), m[0]);
  }
  return result;
}

export function missingQuantities(prompt: string, prose: string) {
  const facts = quantities(prose);
  return [...quantities(prompt)].filter(([k]) => !facts.has(k)).map(([, v]) => v);
}

function crossesBoundary(previous:string, next:string) {
  // A match can start in a saved paragraph and finish in the new one, so
  // comparing two separate strings misses it. Require a non-overlapping copy.
  const tail = previous.slice(-19);
  const combined = tail + next;
  for (let i=0; i<tail.length && i+20<=combined.length; i++) {
    const window = combined.slice(i,i+20);
    const hit = previous.indexOf(window);
    if (hit >= 0 && hit+20 <= previous.length-tail.length+i) return window;
    if (combined.indexOf(window,i+20)>=0) return window;
  }
  return false;
}

// Reuse the checks above to find verbatim evidence in a saved draft. A prior
// section can be external (training probe) or part of the chapter (continuation).
export function proseMatches(alert: string, prompt: string, prose: string, previous = ''): string[] {
  const y = clean(prose), tail = previous.slice(-350) + '\n', joined = tail + prose;
  const n = Number(alert.match(/(\d+) 字$/u)?.[1]);
  if (n && /^(照搬输入|与题干连续重合|内部重复|重复前文) /u.test(alert)) {
    const source = /^(照搬输入|与题干)/u.test(alert) ? clean(prompt) : alert.startsWith('重复前文') ? clean(previous) : y;
    for (let i = 0; i + n <= source.length; i++) {
      const part = source.slice(i,i+n);
      if (y.includes(part, alert.startsWith('内部重复') ? i+n : 0)) return [part];
    }
  }
  if (alert.startsWith('近邻对白')) return dialogueSimilarity(joined,tail.length).pair;
  if (alert === '近邻语句反复出现') {
    const key = localEcho(clean(tail)+y,clean(tail).length);
    return key ? [key] : alternatingLines(joined,tail.length) || [];
  }
  const back = clean(previous.slice(-900));
  const key = alert === '相邻段落多处措辞按相同顺序重复' ? repeatedPassage(back+y,back.length)
    : alert === '邻近段落重复了相同的两个分句' ? repeatedClauses(previous,prose)
    : alert === '跨段重复同一长句' ? crossesBoundary(clean(previous),y) : '';
  return key ? [key] : [];
}

export function inspectProse(prompt: string, prose: string, previous = '') {
  const y = clean(prose), p = clean(prompt);
  const repeat = longest(y);
  const copy = longest(p, y);
  const tail = previous.slice(-350) + '\n';
  const joined = tail + prose;
  const {dialogue, echo, example} = dialogueSimilarity(joined, tail.length);
  const runs = repetitionRuns(joined, tail.length);
  const seam = previous ? longest(clean(previous), y) : 0;
  const missing = missingQuantities(prompt, prose);
  const alerts: string[] = [];
  if (runs.dialogueRun >= 3) alerts.push('相同引语连续出现 ' + runs.dialogueRun + ' 次');
  if (runs.phraseRun >= 4) alerts.push('连续 ' + runs.phraseRun + ' 句以相同措辞开头');
  if (repeat >= 20) alerts.push('内部重复 ' + repeat + ' 字');
  if (seam >= 20) alerts.push('重复前文 ' + seam + ' 字');
  if (echo) alerts.push('近邻对白相似度 ' + dialogue + '%');
  if (!alerts.length && (localEcho(clean(tail) + y, clean(tail).length) || alternatingLines(joined, tail.length))) {
    alerts.push('近邻语句反复出现');
  }
  if (!alerts.length) {
    const back = clean(previous.slice(-900));
    if (repeatedPassage(back + y, back.length)) alerts.push('相邻段落多处措辞按相同顺序重复');
  }
  if (!alerts.length && repeatedClauses(previous,prose)) alerts.push('邻近段落重复了相同的两个分句');
  if (!alerts.length && previous && crossesBoundary(clean(previous),y)) alerts.push('跨段重复同一长句');
  const loop = alerts.length > 0;
  const copied = copy >= 48 || (p.length >= 40 && copy / p.length >= 0.55);
  if (!y) alerts.push('正文为空');
  if (copied) alerts.push('照搬输入 ' + copy + ' 字');
  let overlap = '';
  if (copy >= 12) {
    for (let i = 0; i <= p.length - copy; i++) {
      const part = p.slice(i, i + copy);
      if (y.includes(part)) { overlap = part; break; }
    }
  }
  return { chars: proseChars(prose), copy, repeat, dialogue, example, seam, missing, alerts, loop, copied, overlap, ...runs };
}
