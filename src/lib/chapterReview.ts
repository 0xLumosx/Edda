import { narrativeRule } from './writingFlow.ts';
import type { ChatMsg, SceneBeat } from './writingFlow.ts';
import { assertProseResponse } from './proseGuard.ts';
import { inspectProse, proseChars } from './proseQuality.ts';

type ReviewContext = {
  prompt: string;
  memory: string;
  previous: string;
  pov: string;
  signal: AbortSignal;
  edit: (messages: ChatMsg[], temperature: number, maxTokens: number) => Promise<string>;
};

const object = (raw: string) => JSON.parse(raw.slice(raw.indexOf('{'),raw.lastIndexOf('}')+1));
const contextText = (ctx: ReviewContext) => [
  '作者要求\n'+ctx.prompt,
  ctx.memory && '上章结束时已知的事实和人物处境\n'+ctx.memory,
  ctx.previous && '上章结尾\n'+ctx.previous.slice(-600),
].filter(Boolean).join('\n\n');

// Review the order before the prose writer can amplify a planning error. No
// story-specific concepts or model IDs are needed to enforce the interface.
export async function checkBeatOrder(ctx: ReviewContext, beats: SceneBeat[]) {
  const answer = await ctx.edit([
    {role:'system',content:[
      narrativeRule(ctx.pov),'你是小说分幕校订。只校验计划，没有任何事件已经因为写入计划就发生。',
      '以作者原文中的时序、行动者、知情边界与停笔画面为准。逐幕查找提前的决定、同一事件预演两次、漏掉的因果环节、把猜测当事实，以及与前文冲突的状态。检查每幕停笔动作不能提前写入下一幕或本章的终点。',
      '只改有矛盾的幕。shared 只写全程适用的人物身份、文体和行为约束，不含未来发生的事、停笔或秘密。返回 JSON {"shared":"100字内","changes":[{"index":1,"reason":"简短说明错序","summary":"纠正后的连续行动，120字内","mustNotReveal":"本幕不能发生什么","endHook":"本幕最后动作"}]}。不改变幕数、目标字数、人称和题材。不要新增人物、刻意的悬念和后续剧情。没有冲突时保留 shared，changes 为空数组。',
    ].join('\n')},
    {role:'user',content:contextText(ctx)+'\n\n待校对的分幕\n'+JSON.stringify(beats)},
  ],0.12,Math.min(4096,700+beats.length*420));
  const {changes,shared} = object(answer);
  if (!Array.isArray(changes)) throw new Error('分幕核对没有返回有效的修改列表');
  const out = beats.slice();
  const notes: string[] = [];
  for (const c of changes) {
    const index = c?.index;
    if (!Number.isInteger(index) || index<1 || index>beats.length || out[index-1]!==beats[index-1] ||
        ![c.reason,c.summary,c.endHook].every(v=>typeof v==='string' && v.trim()) ||
        typeof c.mustNotReveal!=='string') throw new Error('分幕核对的编号或内容无效');
    out[index-1] = {...beats[index-1],summary:c.summary.trim(),mustNotReveal:c.mustNotReveal.trim(),endHook:c.endHook.trim()};
    notes.push('第 '+index+' 幕　'+c.reason.trim());
  }
  return {beats:out,notes,shared:typeof shared==='string' ? shared.trim().slice(0,400) : ''};
}

export function applySceneChanges(paragraphs: string[], raw: string) {
  const changes = object(raw)?.changes;
  if (!Array.isArray(changes) || !changes.length) throw new Error('没有可用的修订段落');
  const out: string[] = [];
  let cursor = 0;
  for (const c of changes) {
    // 1-based and inclusive. Never reinterpret invalid ranges as append.
    if (!Number.isInteger(c?.from) || !Number.isInteger(c?.to) || c.from <= cursor ||
        c.to < c.from || c.to > paragraphs.length || typeof c.text !== 'string') {
      throw new Error('修订段落越界、重叠或格式错误');
    }
    const replacement = c.text.trim();
    out.push(...paragraphs.slice(cursor,c.from-1), replacement && assertProseResponse(replacement));
    cursor = c.to;
  }
  return [...out,...paragraphs.slice(cursor)].filter(Boolean).join('\n\n');
}

type FinalContext = ReviewContext & {
  text: string;
  warnings: string[];
  drafts: string[];
  range: {min:number; max:number};
  progress: (label:string)=>void;
};

// Add detail inside a scene that ended too early. The editor can neither
// rewrite accepted paragraphs nor append anything beyond the stop point.
export function applySceneInserts(paragraphs: string[], raw: string, range?: {min:number; max:number}) {
  const inserts = JSON.parse(raw.slice(raw.indexOf('{'), raw.lastIndexOf('}')+1))?.inserts;
  if (!Array.isArray(inserts) || !inserts.length) throw new Error('编辑未提供可用的补写段落');
  const byAnchor = new Map<number,string>();
  for (const row of inserts) {
    if (!Number.isInteger(row?.after) || row.after < 1 || row.after >= paragraphs.length ||
        byAnchor.has(row.after) || typeof row.text !== 'string') throw new Error('补写位置无效或超出场景');
    byAnchor.set(row.after,assertProseResponse(row.text.trim()));
  }
  // The editor may overshoot by several hundred characters. Keep only
  // complete, independent inserts. Never clip the accepted prose or its end.
  if (range) {
    const base = proseChars(paragraphs.join(''));
    let total = base;
    for (const extra of byAnchor.values()) total += proseChars(extra);
    if (total>range.max) {
      const goal = (range.min+range.max)/2;
      const byDistance = (n:number)=>Math.max(0,range.min-n,n-range.max);
      while (total>goal && byAnchor.size>1) {
        const best = [...byAnchor].map(([key,extra])=>({key,n:total-proseChars(extra)}))
          .sort((a,b)=>byDistance(a.n)-byDistance(b.n)||Math.abs(a.n-goal)-Math.abs(b.n-goal))[0];
        if (byDistance(best.n)>byDistance(total) || (byDistance(best.n)===byDistance(total)
            && Math.abs(best.n-goal)>=Math.abs(total-goal))) break;
        byAnchor.delete(best.key);
        total=best.n;
      }
    }
  }
  return paragraphs.flatMap((p,i)=>[p,byAnchor.get(i+1)]).filter(Boolean).join('\n\n');
}

function omitDisputedInserts(paras:string[], raw:string, candidate:string, issues:string[], range:{min:number; max:number}) {
  const old=paras.join('\n\n');
  const anchors=issues.flatMap(issue=>Array.from(issue.split('　').at(0)!.matchAll(/“([^”]{4,})”/gu),
    m=>m[1].replace(/…$/u,''))).filter(q=>q.length>=4 && !old.includes(q) && candidate.includes(q));
  if (!anchors.length) return candidate;
  const additions=object(raw).inserts as {after:number;text:string}[];
  const inserts=additions.filter(x=>candidate.includes(x.text.trim()) && !anchors.some(q=>x.text.includes(q)));
  return inserts.length ? applySceneInserts(paras,JSON.stringify({inserts}),range) : old;
}

// Anchor the edit in one numbered paragraph. Identical words elsewhere (names,
// repeated motifs, earlier dialogue) must not be edited by a global replace.
export function patchChapter(paragraphs: string[], raw: string) {
  const rows = object(raw)?.changes;
  if (!Array.isArray(rows) || !rows.length) throw new Error('没有可用的原文修改');
  const spans = new Map<number,{start:number;end:number;value:string}[]>();
  let touched = 0;
  for (const row of rows) {
    const {id,before,after} = row || {};
    if (!Number.isInteger(id) || id<1 || id>paragraphs.length || typeof before!=='string' ||
        !before.trim() || typeof after!=='string') throw new Error('校订位置或原文不完整');
    const p = paragraphs[id-1];
    const start = p.indexOf(before);
    if (start<0 || p.lastIndexOf(before)!==start) throw new Error('无法唯一定位第 '+id+' 段的原文');
    if (before===after) continue;
    const edits = spans.get(id) || [];
    const end = start + before.length;
    if (edits.some(e=>start<e.end && end>e.start)) throw new Error('校订原文有重叠');
    edits.push({start,end,value:after ? assertProseResponse(after) : ''});
    spans.set(id,edits);
    touched += Math.max(before.length, after.length);
  }
  if (!touched) throw new Error('未提交实际修改');
  if (touched>Math.max(160,paragraphs.join('').length*0.35)) throw new Error('全章修改范围过大');
  return assertProseResponse(paragraphs.map((p,i)=>{
    const edits = spans.get(i+1) || [];
    for (const e of edits.sort((a,b)=>b.start-a.start)) p=p.slice(0,e.start)+e.value+p.slice(e.end);
    return p.trim();
  }).filter(Boolean).join('\n\n'));
}

// Range edits are a fallback for an unlocatable sentence or an event
// repeated across paragraphs. Bound both removed and added prose.
export function patchParagraphs(paragraphs:string[], raw:string) {
  const next=applySceneChanges(paragraphs,raw);
  const changes=object(raw).changes;
  const size=changes.reduce((total:number,c:{from:number;to:number;text:string})=>
    total+Math.max(proseChars(paragraphs.slice(c.from-1,c.to).join('')),proseChars(c.text)),0);
  if (size>Math.max(160,proseChars(paragraphs.join(''))*0.35) ||
      next===paragraphs.join('\n\n')) throw new Error('没有有效修订或全章改动范围过大');
  return assertProseResponse(next);
}

export function readChapterIssues(raw: string, text: string) {
  const issues = object(raw)?.issues;
  if (!Array.isArray(issues)) throw new Error('整章核对未给出有效列表');
  const out = new Set<string>();
  for (const i of issues) {
    if (typeof i?.reason!=='string' || !i.reason.trim() || typeof i.quote!=='string' ||
        i.quote.trim().length<4 || !text.includes(i.quote.trim())) throw new Error('全章核对的引文不在成稿中');
    if (i.second) {
      const a = i.quote.trim(), b = typeof i.second==='string' ? i.second.trim() : '';
      if (b.length<4 || !text.includes(b) ||
          (text.indexOf(a)+a.length>text.lastIndexOf(b) && text.indexOf(b)+b.length>text.lastIndexOf(a))) {
        throw new Error('无法在文中定位两处独立的引文');
      }
    }
    out.add('“'+i.quote.trim()+'”'+(i.second ? '与“'+i.second.trim()+'”' : '')+'　'+i.reason.trim());
  }
  return Array.from(out);
}

// When the model paraphrases a quote, let it identify sentences by number.
// Render all anchors from the current draft rather than trusting another
// generated quotation. IDs are local to this exact read of the document.
export function reviewLines(text:string) {
  return text.split(/\n+/u).flatMap(p=>p.split(/(?<=[。！？!?][”’」』]?)(?=[^\s”’」』])/u))
    .map(s=>s.trim()).filter(Boolean);
}
export function indexedIssues(raw:string,lines:string[]) {
  const issues=object(raw)?.issues;
  if (!Array.isArray(issues)) throw new Error('全章核查没有有效的索引');
  const anchor=(n:number)=>{
    if (!Number.isInteger(n) || n<1 || n>lines.length) throw new Error('核查位置不在本章内');
    const s=lines[n-1];
    return '“'+(s.length>75 ? s.slice(0,72)+'…' : s)+'”';
  };
  return [...new Set<string>(issues.map((v:{at:number;other?:number;reason:string})=>{
    if (typeof v?.reason!=='string' || !v.reason.trim() || v.at===v.other) throw new Error('复核原因或位置无效');
    const a=anchor(v.at);
    const b=v.other===undefined || v.other===0 ? '' : '与'+anchor(v.other);
    return a+b+'　'+v.reason.trim();
  }))];
}

// The quotes in a two-location finding must be checked separately. A single
// occurrence cannot prove that the time, actor or object changed in between.
function separateEvidence(text:string, a:string, b:string) {
  return a!==b && a.length>=4 && b.length>=4 && text.includes(a) && text.includes(b) &&
    (text.indexOf(a)+a.length<=text.lastIndexOf(b) || text.indexOf(b)+b.length<=text.lastIndexOf(a));
}

// Resolve concerns separately, after the independent read. Any missing
// verdict, invalid evidence or repeated ID keeps the concern open.
export function unresolvedSceneIssues(raw:string, text:string, concerns:string[]) {
  const verdicts = object(raw)?.verdicts;
  if (!Array.isArray(verdicts)) throw new Error('缺少逐项复核结果');
  const seen = new Set<number>(), resolved = new Set<number>();
  for (const v of verdicts) {
    const id = v?.id;
    if (!Number.isInteger(id) || id < 1 || id > concerns.length) throw new Error('复核编号越界');
    if (seen.has(id)) { resolved.delete(id); continue; }
    seen.add(id);
    const quote = typeof v.quote === 'string' ? v.quote.trim() : '';
    const second = typeof v.second === 'string' ? v.second.trim() : '';
    const pair=concerns[id-1].split('　')[0].includes('”与“');
    if ((pair || second) && !separateEvidence(text,quote,second)) continue;
    if (v.status === 'clear' && quote.length >= 4 && quote.length <= 60 && second.length<=60 && text.includes(quote) &&
        typeof v.reason === 'string' && v.reason.trim().length >= 4) resolved.add(id);
  }
  return concerns.filter((_,i)=>!resolved.has(i+1));
}

async function confirmScenes(ctx:FinalContext,text:string,concerns:string[]) {
  ctx.progress('逐项核对原文证据');
  const answer = await ctx.edit([
    {role:'system',content:[
      narrativeRule(ctx.pov),
      '你在做最后的审稿。逐项核实疑问，先按作者原话确认限制针对的是哪个人、何时生效，再查当前成稿。疑问可能是误报或已在修订时消除。不要把它当作事实，也不要为无关人物增添限制。只对照当前成稿，不改写正文。',
      '按成稿的先后顺序读。先发生一件事，后来状态改变，未必矛盾。核实动作是否真的完成、是否有中间的转换、本人是否已知、引述与现实是否被混为一谈。只有同一条件下互不相容的事实才算冲突。动作重演要核对是否同一人对同一对象做完同一步，且没有重做的理由。重复用词不等于重复行动。',
      '每个编号只回答一次。有原文依据排除疑问才填 clear。确有问题或无法确认填 review。quote 必须逐字摘录当前成稿中支持判断的 5 到 16 字。疑问列了两处引文时，second 还要从另一处摘录不同的连续原字，指出两处为何能或不能共存。勿用情理推测替代原文。',
      '只返回 JSON {"verdicts":[{"id":1,"status":"clear","quote":"成稿原文","second":"另一处成稿原文或空串","reason":"判断依据，40字内"}]}。',
    ].join('\n')},
    {role:'user',content:contextText(ctx)+'\n\n当前成稿\n'+text+'\n\n待核实的疑问\n'+concerns.map((s,i)=>'['+(i+1)+'] '+s).join('\n')},
  ],0.08,Math.min(4096,600+concerns.length*190));
  ctx.signal.throwIfAborted();
  return unresolvedSceneIssues(answer,text,concerns);
}

// Always present a fresh copy of the actual text to the proofreader. Seeing
// an old list can make an editor report a sentence that no longer exists.
export async function reconcileChapter(ctx: FinalContext) {
  const trace: string[] = [];
  const distance = (n:number) => Math.max(ctx.range.min-n,n-ctx.range.max,0);
  const check = async (text:string) => {
    const lines=reviewLines(text);
    const numbered = text.split(/\n+/u).map((p,i)=>'['+(i+1)+'] '+p).join('\n');
    for (let n=0;n<2;n++) {
      ctx.signal.throwIfAborted();
      const answer = await ctx.edit([
        {role:'system',content:[
          narrativeRule(ctx.pov),'你负责判定一章小说是否能交稿。先核实文中发生的事实，再和作者要求逐项对照。允许正常的文学省略和反复，只有读者能确切指出的硬伤才需要修改。',
          '先核实每条要求的主语和生效时间，不给其他人套用某个角色的个人限制。重点是有没有把同一场戏演了两次，是否违反了行动先后、物件位置、人物身份、知情范围、数值和明确指定的结尾。向不同的人解释同一事实、回忆、对话承接、复测及合理的动作细节不算重演。不要挑文风或臆测未交代的事情。作者指定的收尾如果是末句，不得称它之后还有正文。',
          n ? '只返回 JSON {"issues":[{"at":1,"other":0,"reason":"硬伤在哪里，50字内"}]}。正文已按句编号。at 必须填出错的原句编号，重演或两处矛盾时 other 必须填另一处不同的句号编号，只有一处时填 0。不要摘录句子。正确时返回 {"issues":[]}。只报明确的硬伤，少于五项。同词复现、同一动作的不同阶段不算重演。' :
          '没有硬伤就返回 {"issues":[]}。有硬伤只报最重要的，每个事件只提一次。JSON 格式 {"issues":[{"quote":"成稿中的短原文","second":"","reason":"错误在哪里，50字内"}]}。quote 精确摘录连续 5 到 12 个字，不要附标点。重演或两处矛盾时 second 从另一处摘取不同短句，5 到 12 个原字。两个引文必须能在成稿中分别找到，不能填同一句凑够两次。不要摘录段号。不要列出符合要求之处，也不要把猜测列为问题。',
        ].join('\n')},
        {role:'user',content:contextText(ctx)+'\n\n本章成稿，严格按下文顺序，末句为实际停笔\n'+(n?lines.map((s,i)=>'['+(i+1)+'] '+s).join('\n'):numbered)},
      ],0.09,n?2600:2100);
      ctx.signal.throwIfAborted();
      try { return n ? indexedIssues(answer,lines) : readChapterIssues(answer,text); }
      catch (err) { if (n) throw err; }
    }
    throw new Error('全章核对未完成');
  };
  const assess = async (current:string) => {
    const found = await check(current);
    // A new finding must not hide earlier scene issues. Also verify any new
    // accusation against the unchanged text *before* we start rewriting it.
    const concerns=[...new Set([...ctx.warnings,...found])];
    if (!concerns.length) return [];
    try {
      const open=await confirmScenes(ctx,current,concerns);
      trace.push('【逐项复核】'+concerns.length+' 项初审疑问，已核实排除 '+(concerns.length-open.length)+' 项。');
      return open;
    } catch (err) {
      ctx.signal.throwIfAborted();
      trace.push('逐项复核未完成，保留原有疑问。'+String(err).slice(0,120));
      return concerns;
    }
  };
  let text = ctx.text;
  let issues = ctx.warnings.slice();
  const pending = issues.filter(s=>s.includes('核查未完成'));
  if (issues.length) trace.push('【逐幕初审，供对照】\n'+issues.join('\n'));
  try {
    ctx.progress('核对全章顺序与停笔');
    issues = await assess(text);
    let fixes = 0, sizes = 0;
    for (let pass=0;pass<4;pass++) {
      const chars = proseChars(text);
      const content = issues.length>0 && fixes<2;
      if (content) fixes++;
      else if (!distance(chars) || ++sizes>2) break;
      ctx.progress(content ? '校订全章衔接' : '核对并调整篇幅');
      const paras = text.split(/\n+/u).map(t=>t.trim()).filter(Boolean);
      // A small deficit calls for a small addition, not several new paragraphs
      // to reach the midpoint. Leave room for the editor to undershoot.
      const midpoint = Math.round((ctx.range.min+ctx.range.max)/2);
      const delta = Math.sign(midpoint-chars)*Math.min(Math.abs(midpoint-chars),
        distance(chars)+Math.min(130,Math.ceil(chars*.04)));
      const insert = !content && delta>0 && paras.length>1;
      const count = Math.min(paras.length-1,Math.max(1,Math.ceil(delta/130)));
      const useRanges = content && fixes>1 && trace.at(-1)?.startsWith('全章修订未采用');
      const task = useRanges ?
        '上次逐句校订未能解决问题。本次只替换确有冲突的自然段。去掉早已执行的动作，保留其后的新动作。以原文为基础，禁止无关润色，保持主体、知情范围和作者指定的收尾。返回 JSON {"changes":[{"from":1,"to":1,"text":"修正后的完整自然段"}]}。from 和 to 是原段编号，按升序，不重叠。删除某一段时 text 留空。未改的段落不要返回。' :
        content ?
        '只处理明确的冲突，保留原有语气和全部无误句段。若收尾动作提前出现，先定位最后一次，保留在作者指定的位置，删除每次提前发生的动作或改成尚未完成的铺垫，别在停笔处后添加解释。每项只改必要的原句。返回 JSON {"changes":[{"id":1,"before":"该段内唯一的连续原文","after":"更正后的原句"}]}。删除时 after 为空串，勿跨段、重叠或改动无关段落。未改的原句一定不要返回。' :
        insert ?
        '每段必须能独立插入，不依赖其他新增段落。只补充原有场景内可观察的环境和过程细节。先看插入点两边的人物、持物与朝向，避免安排人物拿放物件或再做一次已做完的动作。不得增添事件、台词、推断或改变知情范围。返回 JSON {"inserts":[{"after":1,"text":"新增完整段落"}]}。在不同段落后分散插入 '+count+' 段，每段约 '+Math.ceil(delta/count*1.1)+' 字。after 是原段号，不能是最后一段。只返回新增段落。' :
        '仅压缩冗余描述或补足细节，保留行动次序、认知、数值和停笔。返回 JSON {"changes":[{"id":1,"before":"该段内唯一的连续原文","after":"更正后的原句"}]}。删除时 after 为空串，勿跨段、重叠或改动无关段落。未改的原句一定不要返回。';
      try {
        ctx.signal.throwIfAborted();
        const raw = await ctx.edit([
          {role:'system',content:[narrativeRule(ctx.pov),'你是中文小说终审编辑。段号从1开始，仅输出指定结构的合法 JSON，勿在小说中保留段号。',task].join('\n')},
          {role:'user',content:[
            contextText(ctx),'本章正文\n'+paras.map((p,i)=>'['+(i+1)+'] '+p).join('\n'),
            content ? '待修正的问题\n'+issues.join('\n') : '',
            '现有 '+chars+' 字。'+(content ? '本次尽量保持字数。' :
              ((delta>0?'补写':'压缩')+Math.abs(delta)+' 字，最终为 '+ctx.range.min+'～'+ctx.range.max+' 字。')),
            trace.at(-1)?.startsWith('全章修订未采用') ? trace.at(-1) : '',
          ].filter(Boolean).join('\n\n')},
        ],pass ? 0.36 : 0.22,4096);
        ctx.signal.throwIfAborted();
        let candidate = insert ? applySceneInserts(paras,raw,ctx.range) :
          useRanges ? patchParagraphs(paras,raw) : patchChapter(paras,raw);
        const validate = (prose:string) => {
          const q = inspectProse(ctx.prompt,prose,ctx.previous.slice(-1000));
          if (q.alerts.length || q.chars<0.8*Math.min(ctx.range.max,chars) ||
              (!content && distance(q.chars)>=distance(chars)) ||
              ctx.drafts.some(d=>inspectProse(d,prose).copied)) {
            throw new Error(q.alerts.join('，') || '复制了提纲或篇幅未改善');
          }
          return q;
        };
        let q = validate(candidate);
        ctx.progress('复核全章修订');
        let updated = await assess(candidate);
        if (insert && updated.length>issues.length) {
          // Drop only newly added paragraphs implicated by exact, new
          // evidence. Never splice a sentence from the original, or clear
          // the warning without another independent reading.
          const reduced=omitDisputedInserts(paras,raw,candidate,updated,ctx.range);
          if (reduced!==candidate && reduced!==text) {
            candidate=reduced;
            q=validate(candidate);
            updated=await assess(candidate);
          }
        }
        if (updated.length>issues.length || (content && updated.length===issues.length)) {
          throw new Error(updated.join('，').slice(0,260)||'修订没有改善衔接');
        }
        trace.push('【编辑脑校订全章】'+chars+' → '+q.chars+' 字，待核项 '+issues.length+' → '+updated.length);
        text=candidate;
        issues=updated;
      } catch (err) {
        ctx.signal.throwIfAborted();
        trace.push('全章修订未采用，保留原段。'+String(err).slice(0,300));
      }
    }
    issues.push(...pending);
  } catch(err) {
    ctx.signal.throwIfAborted();
    issues.push('全章核查未完成，'+String(err).slice(0,120));
  }
  if (!issues.length) trace.push('【全章核对】编辑脑独立复核本章，未报告其他冲突。');
  return {text,issues:[...new Set(issues)],trace};
}
