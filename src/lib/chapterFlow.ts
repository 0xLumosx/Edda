import {
  buildLogicDraftMessages, styleRewriteRequest, inferNarrativePovFromText, narrativeRule,
  recommendBeatCount, splitDraftForStyleRewrite,
} from './writingFlow.ts';
import { planWritingBeats, reviseDraftParts, alignNextDraft } from './chapterOutline.ts';
import type { ChatMsg, SceneBeat } from './writingFlow.ts';
import { writeSegment, withRevision, assertProseResponse } from './proseGuard.ts';
import { applySceneChanges, applySceneInserts, checkBeatOrder, reconcileChapter } from './chapterReview.ts';
export { applySceneChanges, applySceneInserts } from './chapterReview.ts';
import { inspectProse, proseChars } from './proseQuality.ts';

export interface ChapterJob {
  prompt: string;
  target: number;
  multi: boolean;
  short: boolean;
  title: string;
  chapter: string;
  memory: string;
  style: string;
  previous: string;
  existing: string;
  signal: AbortSignal;
  edit: (messages: ChatMsg[], temperature: number, maxTokens: number) => Promise<string>;
  write: (messages: ChatMsg[], maxTokens: number, delta: (text: string) => void) =>
    Promise<{content: string; finishReason: string}>;
  progress: (index: number, total: number, title: string) => void;
  publish: (prose: string, trace: string, save: boolean) => void;
}

export function remainingBudget(beats: SceneBeat[], idx: number, target: number, written: number) {
  const left = beats.slice(idx);
  const weight = left.reduce((s, b) => s + b.targetChars, 0);
  // Never skip a required event or inflate the ending to compensate for a short middle.
  const ideal = (target - written) * left[0].targetChars / weight;
  const baseline = target / beats.length;
  if (left.length === 1 && left[0].targetChars <= baseline * 0.5) return left[0].targetChars;
  return Math.round(Math.max(baseline * 0.55, Math.min(ideal, baseline * 1.35)));
}

// Prefer a cut between existing paragraphs. If the draft is lopsided, balance
// groups at complete sentence ends rather than asking a tiny fragment to fill a scene.
export function rewriteParts(draft: string, budget: number) {
  const initial = splitDraftForStyleRewrite(draft, 500);
  const size = proseChars(draft);
  const n = Math.max(1, Math.min(Math.floor(size / 150), Math.round(budget / 650)));
  if (n === 1 || budget < 960 || size < 145 * n || (initial.length === n &&
      initial.every(p => Math.abs(proseChars(p) * n / size - 1) <= 0.18))) return initial;
  const cuts = [...draft.matchAll(/[。！？!?…]+[”」’』）)]*\s*|\n+/gu)].map(m => m.index + m[0].length);
  const parts: string[] = [];
  let from = 0;
  for (let i = 1; i < n; i++) {
    const aim = from + (draft.length - from) / (n - i + 1);
    const order = cuts.filter(k=>k >= from + 100 && k <= draft.length - (n - i) * 100)
      .sort((a,b)=>Math.abs(a-aim) - Math.abs(b-aim));
    if (!order.length) return initial;
    parts.push(draft.slice(from, order[0]).trim());
    from = order[0];
  }
  parts.push(draft.slice(from).trim());
  return parts;
}

export function chapterRange(target: number, prompt = '') {
  // Honor an explicit length interval when the selected target lies inside it.
  // A count of bytes, dates or numbers in a story is not a prose budget.
  const ranges = Array.from(prompt.normalize('NFKC').matchAll(/(\d{2,6})\s*(?:~|～|-|—|–|至|到)\s*(\d{2,6})\s*(?:个?汉)?字(?!节)/gu));
  for (const [,a,b] of ranges) {
    if (+a <= target && target <= +b) return {min:+a, max:+b};
  }
  return {min: Math.ceil(target * 0.9), max: Math.floor(target * 1.1)};
}

function draftGroups(raw: string, target: number, count: number) {
  const fenced = raw.replace(/^\s*\x60{3}(?:json)?/i, '').replace(/\x60{3}\s*$/u, '').trim();
  if (/^[\[{]/.test(fenced)) {
    const result = JSON.parse(fenced);
    const groups = Array.isArray(result) ? result : result?.parts;
    if (!Array.isArray(groups) || !groups.length || !groups.every(t=>typeof t === 'string' && t.trim())) {
      throw new Error('分段提纲格式无效，已保留此前正文');
    }
    const items = groups.map(s=>s.trim());
    if (items.length === count && items.every(s=>proseChars(s) <= 580)) return items;
    return rewriteParts(items.join('\n\n'),target);
  }
  return rewriteParts(raw, target);
}

export function parseRevisionParagraphs(raw: string) {
  if (!/^\s*(?:\x60{3}|\{)/u.test(raw)) return assertProseResponse(raw);
  const items = JSON.parse(raw.slice(raw.indexOf('{'),raw.lastIndexOf('}')+1))?.paragraphs;
  if (!Array.isArray(items) || items.length===0 || items.some(t=>typeof t!=='string')) {
    throw new Error('编辑未返回修订后的正文段落');
  }
  return items.map(s=>assertProseResponse(s.trim())).join('\n\n');
}

// A verified end is an exact, unique quote ending a complete sentence in
// this scene. Never apply a guessed offset or touch an earlier scene.
export function endOfScene(text: string, quote?: string) {
  if (typeof quote!=='string') return '';
  const anchor = quote.trim();
  if (anchor.length<5 || !/[。？！?!…][”’」』）)]*$/u.test(anchor)) return '';
  const i = text.indexOf(anchor), end = i+anchor.length;
  if (i<0 || text.lastIndexOf(anchor)!==i || end<text.length*0.45 || end>=text.trimEnd().length ||
      /^[”’」』）)]/u.test(text.slice(end))) return '';
  return text.slice(0,end);
}

interface Review { state: string; issues: string[]; fixIndex?: number; endQuote?: string }
function parseReview(raw: string): Review {
  const obj = JSON.parse(raw.slice(raw.indexOf('{'), raw.lastIndexOf('}') + 1));
  // Some editors return the requested facts as named fields rather than a sentence.
  const state = typeof obj.state === 'string' ? obj.state.trim() :
    obj.state && !Array.isArray(obj.state) && typeof obj.state === 'object' && Object.values(obj.state)
      .some(value=>value && JSON.stringify(value).length>2) ? JSON.stringify(obj.state) : '';
  if (!state || !Array.isArray(obj.issues) ||
      obj.issues.some((s: unknown) => typeof s !== 'string')) throw new Error('编辑脑没有返回有效的场景状态');
  return {state: state.slice(0, 1200), issues: obj.issues.filter(Boolean).slice(0, 6), fixIndex: Number(obj.fixIndex), endQuote: obj.endQuote};
}

const join = (a: string, b: string) => [a, b].filter(Boolean).join('\n\n');

export async function runChapter(job: ChapterJob) {
  const { signal, prompt } = job;
  const check = () => signal.throwIfAborted();
  const continuing = !!job.existing.trim();
  const range = chapterRange(job.target, continuing ? '' : prompt);
  const total = job.multi && !continuing ? recommendBeatCount(job.target) : 1;
  // When the slider sits on a requested limit, the very first undershoot or
  // overshoot breaks the contract. Leave headroom while respecting that limit.
  const target = total>1 && (job.target===range.min || job.target===range.max)
    ? Math.round((range.min+range.max)/2) : job.target;
  const trace: string[] = [];
  const warnings: string[] = [];
  const ledger: string[] = [];
  const drafts: string[] = [];
  const sceneWarnings: string[] = [];
  let writtenParts = 0;
  let text = job.existing.trimEnd();
  const start = proseChars(text);
  const publish = (save: boolean) => job.publish(text, trace.join('\n\n'), save);
  const edit = async (msgs: ChatMsg[], temp: number, max: number) => {
    check();
    const out = (await job.edit(msgs, temp, max)).trim();
    check();
    if (!out) throw new Error('编辑脑未返回有效内容');
    return out;
  };
  let beats: SceneBeat[];
  let shared = '';
  let scoped = false;
  let assigned = false;
  const explicitPov = /第[一二三]人称/.test(prompt);
  const prior = job.existing || job.previous;
  let pov = inferNarrativePovFromText(explicitPov ? prompt : prior || prompt);
  if (total > 1) {
    job.progress(0, total, '规划本章');
    const plan = await planWritingBeats({
      promptText: prompt, beatCount: total, targetWords: target, title: job.chapter || job.title,
      isShort: job.short, theme: '', worldSetting: join(job.memory, job.previous.slice(-800)), charactersSummary: '',
    },edit,signal,prior);
    assigned = plan.assigned;
    pov = plan.narrativePov;
    beats = plan.beats;
    if (plan.usedFallback) warnings.push('编辑脑分幕不完整，已用默认节奏补齐，请复核事件顺序');
    if (assigned) {
      scoped = true;
      shared = plan.shared;
      trace.push('【按原细纲分幕】全程要求\n'+shared);
    } else try {
      job.progress(0,total,'核对分幕顺序与人物认知');
      const ordered = await checkBeatOrder({prompt,signal,pov,previous:job.previous,memory:job.memory,edit},beats);
      beats = ordered.beats;
      shared = ordered.shared;
      scoped = !plan.usedFallback;
      if (ordered.notes.length) trace.push('【已调整分幕】\n'+ordered.notes.join('\n'));
    } catch (err) {
      check();
      warnings.push('分幕顺序核对未完成，'+String(err).slice(0,120));
    }
    trace.push('【本章计划】\n' + beats.map(b => `${b.index}. ${b.title}　${b.summary}　停在${b.endHook}`).join('\n'));
  } else {
    beats = [{ index: 1, title: '本场', targetChars: target, summary: prompt, mustNotReveal: '', endHook: '' }];
  }
  const sceneReports: Array<{chars: number; budget: number; attempts: number; issues: string[]}> = [];
  for (const [idx, beat] of beats.entries()) {
    check();
    const last = idx === total - 1;
    const previous = text;
    const done = proseChars(previous) - start;
    const budget = remainingBudget(beats, idx, target, done);
    const status = (label: string) => job.progress(idx + 1, total, label);
    const context = ledger.join('\n');
    // Keep the previous chapter's actual handoff available in later scenes.
    // Compiled memory can omit objects only mentioned in the final paragraph.
    const priorChapter = total>1 && job.previous ? '上章最后的正文（已发生，不复写）\n'+job.previous.slice(-650) : '';
    // Adjust the number of independent events to the observed output. A writer
    // that routinely stops at 400 characters needs more material per scene.
    const average = writtenParts ? Math.max(380, Math.min(700, done/writtenParts)) : 580;
    const closingOnly = assigned && last && beat.targetChars <= target / total * 0.5;
    const groups = closingOnly ? 1 : Math.max(1, Math.min(5, Math.round(budget / average)));
    // Keep later actions out of every generation and revision of an earlier
    // scene. In particular, a story-wide ending is not a scene's own hook.
    const scope = assigned || (scoped && !last) ? shared : prompt;
    const stage = assigned ? {author:beat.summary,opening:beat.opening,endHook:beat.endHook} :
      scoped && !last ? {summary:beat.summary,endHook:beat.endHook} : beat;
    const instruction = total > 1 ? [
      `全程约束（不作为本幕要写的动作）\n${scope}`,
      `第 ${idx + 1} 幕的原始要求\n${beat.summary}`,
      assigned && beat.opening ? '入场时的状态（仅供参考，若与前文或本幕原要求冲突，以正文和作者原要求为准）　'+beat.opening :
        !scoped || last ? '不得提前揭示或重演　'+beat.mustNotReveal : '',
      `本幕停在　${beat.endHook}`,
      last ? '结束本章最后的动作，禁止追加总结和重复汇报。' : '保留下一幕尚未发生的动作。',
      '涉及个人能力、伤病、信息、物件时明确主语，不得把限制移给旁人。叙述用代词时保持一致。遇到时间差和量值不得无依据增加其他数据。',
      priorChapter && '本幕提及前情中的人或物时，先从上章末尾找出所指，在提纲里明确写出原名、归属和所在位置，不凭空替换。上章末尾没有的事实不要猜。',
      '没有分给本幕的情节都留给后文。围绕已有的动机和障碍展开细节，不得扩编新线索、新秘密或事后经过。决定或准备要做的事只能停在打算去做，不可直接写成已经办完。',
      '仅在本幕最后一段的最后发生一次指定停笔动作。前几段不写同样的动作，停笔动作后不要继续写。',
      '每个事件段用简短的动作短语列清人物、动机、所知、对白意图和现场根据，按因果衔接。不要写成能直接用作正文的完整叙事段落。不可在两个段里重复同一行动或对话信息。不要推翻前文事实，逐项核算时间和量值，非必要不要另造数字。',
      closingOnly ? '本幕只是一个短暂的收尾。只写到达这一瞬间所需的准备，不另编交谈、决定、回忆或线索。' : '',
      '只返回合法 JSON 对象 {"parts":["第一个事件段","下一个事件段"]}。把本幕拆成 ' + groups + ' 个衔接的事件段。每段约 75～120 字，不必填满。写成由箭头分隔的提纲，不准直接对白。每段推进一个新变化，不回顾上个事件段。末段最后一个短语必须是该幕实际停笔的动作。',
    ].join('\n') : prompt;
    status('编排场景 · ' + beat.title);
    // The single-scene prompt requests an expansion and a new conflict. A
    // bounded scene needs an action list, especially when only a stop remains.
    const logic: ChatMsg[] = total>1 ? [
      {role:'system',content:[
        narrativeRule(pov),'你把作者分配给本幕的事件按时间顺序拆给几名写手，每名写手只看一个事件段。每段标明具体是谁，看见什么、不能做什么、如何行动和结果。只写事实提纲。',
        '从最后一段倒推准备过程。同一物件每次转移必须有上一步依据，人物未获告知就不知情。禁止在前段写出后段的结果或让人物再次做已经做过的动作。开头不要回放前文。',
        job.memory && '上章存档\n'+job.memory,
        context && '已写完的各幕，仅供衔接\n'+context,
      ].filter(Boolean).join('\n\n')},
      {role:'user',content:[
        priorChapter,previous && '本章已发生的正文末尾\n'+previous.slice(-650),
        instruction,
      ].filter(Boolean).join('\n\n')},
    ] : buildLogicDraftMessages({
      narrativePov: pov, compiledMemoryText: join(job.memory, context && '【已写正文中的事实与人物认知】\n' + context),
      userPrompt: instruction, targetWords: budget, isShort: job.short,
      mode: previous ? 'continue' : 'write', title: job.title, chapterTitle: job.chapter,
      prevEnding: job.previous, existingContent: previous,
    });
    const raw = await edit(logic, total>1 ? 0.3 : 0.45, Math.min(4096, Math.round(budget * 1.55) + 400));
    let parts = total > 1 ? draftGroups(raw,budget,groups) : rewriteParts(raw,budget);
    if (assigned && (shared || beat.opening || parts.length>1)) {
      status('核对提纲里的主语和事件');
      try {
        const checked = await edit([
          {role:'system',content:[
            narrativeRule(pov),'你是小说提纲校对员。提纲中可能有主语移位、动作重演、提前得知秘密、数值改变、擅自增加线索或跨越停笔。先找出原要求每一条限制所指向的人，不得赋予其他人同样的限制。检查不同段之间同一个结果是否执行了两次，最后动作只留在末段，未指明的后续行动不能提前演出。',
            '每个写手只能看到自己的事件段。需要纠正时用明确的人名或规定的人称替换歧义代词。只修正有错误的段。保持事实、信息差和数量。只返回 JSON {"changes":[{"id":1,"reason":"具体错误","draft":"替代该段的简短动作提纲"}]}。段号从 1 开始，未改的不返回，无误则 changes 为空数组。',
          ].join('\n')},
          {role:'user',content:[
            '作者的全程约束\n'+shared, '本幕原要求\n'+JSON.stringify(stage),
            priorChapter,job.memory && '既有记忆\n'+job.memory,context && '已发生的事\n'+context,
            '待核提纲\n'+parts.map((p,j)=>'['+(j+1)+'] '+p).join('\n'),
          ].filter(Boolean).join('\n\n')},
        ],0.14,Math.min(3000,500+parts.length*440));
        const revised=reviseDraftParts(parts,checked);
        if (revised.some((p,i)=>p!==parts[i])) trace.push('【第 '+(idx+1)+' 幕提纲】已按本幕原要求修订。');
        parts=revised;
      } catch (err) {
        check();
        trace.push('提纲预审未完成，保留原提纲，成稿后再逐幕核对。'+String(err).slice(0,120));
      }
    }
    const draft = parts.join('\n\n');
    if (total === 1 && !explicitPov && !prior) pov = inferNarrativePovFromText(prompt + '\n' + draft);
    trace.push(`【第 ${idx + 1} 幕草稿 · 目标 ${budget} 字】\n${draft}`);
    drafts.push(...parts);
    const chunks: string[] = [];
    let attempts = 0;
    let stopped = '';
    const revisions = new Map<number, (feedback: string) => Promise<{result:string;finish:string}>>();
    for (const [i, original] of parts.entries()) {
      const prefix = text;
      let part = original;
      // The preceding writer can change the entrance to this segment. Resolve
      // that against actual prose before another writer acts on a stale plan.
      if (total>1 && assigned && i>0) {
        const written=chunks.join('\n').slice(-1350);
        status('核对下一段的起点');
        try {
          const answer=await edit([
            {role:'system',content:[
              narrativeRule(pov),'你负责同一场戏内的衔接。对照刚完成的正文，检查下一段提纲是否又做一遍已执行的动作、重复问答、让已知者再次得知，或让物件位置和人物能力突然改变。',
              '提纲没有以上问题时只返回 {"changes":[]}。确需修改时，从正文当前状态继续，删除提纲中已经发生的部分，保留未发生的部分和原定停笔，交代明确主语。不得再给前情做摘要。不要提前编写本幕后续。只改提纲不写正文。',
              '只返回 JSON {"changes":[{"id":1,"quote":"证明冲突的前文6到20个连续原字","reason":"原因","draft":"从当前状态出发的简短事件提纲"}]}。不要为润色而改动。'
            ].join('\n')},
            {role:'user',content:['全程约束\n'+shared,priorChapter,job.memory && '相关归档\n'+job.memory,
              '刚完成的正文\n'+written,'仅核对这一段提纲\n'+part].filter(Boolean).join('\n\n')},
          ],0.15,800);
          part=alignNextDraft(original,written,answer);
          if(part!==original) {
            parts[i]=part;
            drafts.push(part);
            trace.push('【第 '+(idx+1)+' 幕第 '+(i+1)+' 段】已对照实际停笔更新提纲。');
          }
        } catch (err) {
          check();
          trace.push('衔接提纲未改动，留到逐幕核对。'+String(err).slice(0,120));
        }
      }
      const history = join(job.previous.slice(-1000), prefix);
      const left = parts.length-i;
      const available = budget - proseChars(chunks.join(''));
      const typical = budget / parts.length;
      const share = available * proseChars(part) / Math.max(1,proseChars(parts.slice(i).join('')));
      const planned = Math.max(1,Math.round(Math.min(typical*1.3,Math.max(typical*0.65, (share + available/left)/2))));
      const requestFor = (plainDraft: string, withTail = true) => styleRewriteRequest({plainDraft, prevStyledTail: withTail ? history.slice(-160) : '',
        narrativePov: pov, styleNote: job.style, targetChars:planned, sceneEnd:i===parts.length-1});
      const {messages, maxTokens} = requestFor(part);
      const compose = async (feedback: string) => {
        const {completion, score, repaired} = await writeSegment({
          messages: withRevision(messages, feedback), signal, previous: history, target: planned, draft: part,
          maxAttempts: feedback ? 1 : 3,
          withoutTail: outline => requestFor(outline, false).messages,
          redraft: feedback ? undefined : async () => {
            status('压缩本段提纲');
            const summary = await edit([
              {role:'system',content:narrativeRule(pov)+'把本段压成极简的行动提纲。用短语与箭头标示人物、依据、动作、因果、最终停笔动作。保留人称、数值、先后与知情范围。间接概括对白，不复用原句，不增加内容。篇幅不超过原文三分之一。'},
              {role:'user',content:part},
            ],0.18,900);
            return {messages:requestFor(summary).messages, draft:summary};
          },
          repair: feedback || total === 1 ? undefined : async (prose, reason) => {
            status('编辑修订重复段落');
            return edit([
              {role:'system',content:[
                '你是小说校订编辑。修订这一小段写手正文，保留有效细节、文风、事件次序、数值和停止位置。消除重复的情节和台词，整段对照前文，已说过的话和已发生的动作须从当前段删掉。若照搬了提纲，打散并重写整处，改为场景内动作和对话。禁止复述前文、点评或扩展后续。',
                narrativeRule(pov), '只输出修订后的本段小说正文，按自然段分行。不写标题或说明。',
              ].join('\n')},
              {role:'user',content:[
                '本幕梗概（仅用于校正，停在原段结尾，不能写后续情节）\n'+beat.summary,
                history && '前文结尾（不要再写）\n'+history.slice(-420),
                '修订原因　'+reason+'。本段目标约 '+planned+' 字。',
                job.style && '行文要求\n'+job.style, '本段正文\n'+prose,
              ].filter(Boolean).join('\n\n')},
            ],0.28,Math.min(4096,Math.ceil(Math.max(proseChars(prose),planned)*1.8)+350));
          },
          request: (calls, preview) => {
            status((feedback || calls !== messages ? '修订' : '正文') + ' ' + (i + 1) + '/' + parts.length + ' · ' + beat.title);
            attempts++;
            return job.write(calls, maxTokens, preview);
          },
          preview: feedback ? undefined : seg => job.publish(join(prefix, seg), trace.join('\n\n'), false),
          rejected: reason => {
            trace.push('【第 ' + (idx+1) + ' 幕第 ' + (i+1) + ' 段未采用】' + reason);
            if (!feedback) publish(false);
          },
        });
        if (repaired) trace.push('【编辑脑去重】第 ' + (idx+1) + ' 幕第 ' + (i+1) + ' 段，已重新检查。');
        return {result:completion.content, finish:completion.finishReason, score};
      };
      let best = await compose('');
      // Length and factual edits on a long chapter belong together, after all
      // blocks of the scene are available. Keep the cheaper single-block retry.
      if (total === 1 && best.finish === 'stop' && (best.score.missing.length || best.score.chars < planned * 0.65)) {
        const feedback = [...best.score.missing.map(v=>'核对数值 ' + v),
          ...(best.score.chars < planned * 0.85 ? ['用现场动作和对话展开到约 ' + planned + ' 字'] : [])].join('，');
        try {
          const retry = await compose('只修订当前段，' + feedback + '。保留原事件，不改变结局。');
          const penalty = (s: typeof best.score) => 4 * s.missing.length + Math.abs(s.chars - planned) / Math.max(planned,1);
          if (retry.finish === 'stop' && retry.score.chars >= 0.8 * Math.min(planned, best.score.chars)
              && penalty(retry.score) < penalty(best.score)) best = retry;
        } catch (err) {
          check();
          trace.push('保留初稿，修订未通过 ' + String(err).slice(0,120));
        }
      }
      revisions.set(i + 1, compose);
      text = join(prefix, best.result);
      chunks.push(best.result);
      if (best.finish !== 'stop') stopped = best.finish || 'incomplete';
      publish(true);
      if (stopped) break;
    }

    if (stopped) return { text, trace: trace.join('\n\n'), warnings, stopped, sceneReports };
    let scene = chunks.join('\n\n');
    const audit = async (blocks: string[]) => {
      const actual = blocks.join('\n\n');
      const summary = last && !continuing ? inspectProse(prompt, join(previous, actual)) : inspectProse(beat.summary, actual);
      const reviewMsgs: ChatMsg[] = [
        {role:'system',content:narrativeRule(pov)+'你是连续性编辑。仅根据实际正文更新剧情状态。只返回 JSON {"state":"本幕实际完成的事件、人物分别知道什么、关键数字、当前物件和位置、未决事项","issues":["具体错误"],"fixIndex":0,"endQuote":""}。计划里的 opening 只是入场时的状态，author 是本幕必须发生的原始事件。个人约束仅对作者指定的那个人生效，不得加给其他角色。没说某人有障碍，不要要求此人也受到同样限制。不要把猜测、修订意见或未来计划写进 state。state 包含本幕已完成事实和下一幕必须记住的状态，不超过240字。issues 至多6条，每条不超过55字，只列错误与应有事实，不大段引用。核实事件是否真的发生，查事件重演、提前泄底、越过停笔点、遗漏或篡改数值、人物认知错位。核算时间、因果和行动顺序。以原始要求和前文为准，计划仅供参考，不把非必要的措辞或可选细节差异判为错误。检查相邻段落是否重复同一次动作或换了说法反复问答。只报告有直接证据的事实矛盾、视角错位、情节重复、硬性要求缺失或无法衔接的错误。同一问题合并为一句，指明冲突的原句和应有状态。不得报告文风偏好、仅有可能的猜测、与可选计划的差异或正常复测。等价数值和合理省略不算错。若已经写到本幕要求的最后动作，后面又续写了多余的反应、决定或同一次动作，须在 issues 中列出，并把该动作首次完成的句子末尾 8 到 30 个原字连同句末标点填入 endQuote，不得编造或改字。未越过或无法定位时留空。无错误时 issues 为空数组。能通过重写一段纠正时，fixIndex 填本幕该段序号（从1开始），否则填0。'},
        {role:'user',content: [
          (last || total===1 || !scoped ? '原要求\n'+prompt : '贯穿本章的约束。只判断本幕范围内的事实\n'+scope), '此前事实\n' + (context || previous.slice(-1200) || job.previous.slice(-800)),
          priorChapter,job.memory && '记忆与人物认知边界\n' + job.memory,
          '本幕计划\n' + JSON.stringify(stage),
          assigned && !last ? '下幕才允许写的内容（用于识别提前的动作、告知或决定）。若本幕已经发生下列关键事件，必须提出从本幕去除，不得要求在本幕补齐。\n'+beats[idx+1].summary : '',
          !assigned && !last && scoped && beat.mustNotReveal ? '留给后续的情节。若尚未发生就符合要求，绝不能把未写到以下内容当成缺漏\n'+beat.mustNotReveal : '',
          '本幕实际正文\n' + blocks.map((s,i) => '【段 ' + (i + 1) + '】\n' + s).join('\n\n'),
          last && !continuing ? '本章已结束，结合此前事实检查全章事件覆盖、因果和自然收束。' : '只看本幕与前情是否连贯；后续未发生的情节不得当作缺漏。本幕只应写到本幕计划的 endHook。',
          summary.missing.length ? '请复核未直接匹配的量值 ' + summary.missing.join('、') : '',
        ].filter(Boolean).join('\n\n')},
      ];
      const response = await edit(reviewMsgs,0.1,1800);
      try {
        return parseReview(response);
      } catch {
        status('核查回复格式异常，重新核对');
        const compact = withRevision(reviewMsgs,'上次核查结果结构不完整。state 和 issues 用短句，不抄录原文。必须给出完整 JSON。');
        return parseReview(await edit(compact,0.1,2600));
      }
    };
    status('核对事件与人物认知');
    let review: Review;
    let reviewed = true;
    try {
      review = await audit(chunks);
    } catch (err) {
      check();
      reviewed = false;
      review = {state: '未核实，引用本幕末尾\n' + scene.slice(-600), issues: ['编辑核查未完成，' + String(err).slice(0,120)]};
    }
    // If a scene crossed an explicit stopping point, test the completed
    // prefix before asking for a second pass. A shortened passage still
    // needs to pass an independent continuity review and the length check.
    const cut = review.issues.length && total>1 ? endOfScene(scene, review.endQuote) : '';
    if (cut) {
      try {
        const verified=await audit([cut]);
        if (verified.issues.length < review.issues.length &&
            !inspectProse(draft,cut,join(job.previous.slice(-1000),previous)).alerts.length) {
          trace.push('【本幕停笔】复核原句后移去停笔之后的 '+(proseChars(scene)-proseChars(cut))+' 字。');
          scene=cut;
          review=verified;
          text=join(previous,scene);
        }
      } catch (err) {
        check();
        trace.push('停笔位置未核实，保留原段。'+String(err).slice(0,120));
      }
    }
    const n = review.fixIndex || 0;
    const fix = revisions.get(n);
    if (total === 1 && fix && review.issues.length) {
      // At most one semantic retry per scene. A failed candidate never replaces the saved text.
      try {
        const candidate = await fix('\n遵守本幕事实约束，只修正当前段中的错误。' + review.issues.join('。').slice(0,500));
        const revised = chunks.slice();
        revised[n - 1] = candidate.result;
        const proposed = revised.join('\n\n');
        const score = inspectProse(beat.summary, proposed, previous);
        const old = inspectProse(beat.summary, scene, previous);
        if (candidate.finish === 'stop' && !score.alerts.length && score.missing.length <= old.missing.length &&
            score.chars >= Math.min(budget, old.chars) * 0.8) {
          const verified = await audit(revised);
          if (verified.issues.length < review.issues.length) {
            trace.push('【已修订第 ' + n + ' 段】' + review.issues.join('、'));
            review = verified;
            scene = proposed;
            text = join(previous, scene);
          }
        }
      } catch (err) {
        check();
        trace.push('保留原文，修订核查未通过 ' + String(err).slice(0,120));
      }
    }
    // The editor already sees this scene for the continuity check. Request
    // bounded changes only, then independently re-read the actual merged scene.
    if (total > 1 && reviewed) {
      const low = closingOnly ? Math.min(Math.round(budget * 0.55), Math.max(1,range.min-done)) : last ? Math.max(1, range.min - done) : Math.round(budget * 0.95);
      const high = closingOnly ? Math.max(low,Math.min(Math.round(budget * 1.3),range.max-done)) : last ? Math.max(low, range.max - done) : Math.round(budget * 1.08);
      const distance = (n:number) => Math.max(0, low-n, n-high);
      const expected = Math.round((low + high) / 2);
      const history = join(job.previous.slice(-1000), previous);
      const sceneContext = [
        '创作约束\n' + scope, '本幕计划\n' + JSON.stringify(stage),
        priorChapter,job.memory && '既有记忆\n' + job.memory, context && '前面已发生\n' + context,
        history && '前文停笔处（不可重复）\n' + history.slice(-500),
      ].filter(Boolean).join('\n\n');
      let feedback = '';
      let contentPasses = 0, sizePasses = 0;
      // Finish any needed continuity repairs before asking for an expansion.
      // Bound both paths and recheck all changes against the actual text.
      for (let pass=0; pass<4; pass++) {
        const before = proseChars(scene);
        if (!review.issues.length && !distance(before)) break;
        const substantive = review.issues.length > 0 && contentPasses < 2;
        if (substantive) contentPasses++;
        else if (!distance(before) || ++sizePasses > 2) break;
        const blocks = scene.split(/\n+/u).map(p=>p.trim()).filter(Boolean);
        if (!substantive && before < low && blocks.length < 2) {
          const sentences = scene.split(/(?<=[。！？][”」]?)(?=[^\s”」])/u);
          if (sentences.length > 2) blocks.splice(0,1,...sentences);
        }
        const restructure = substantive && (review.issues.length >= 2 || contentPasses > 1);
        const delta = expected - before;
        const insert = !substantive && before < low && blocks.length > 1 && sizePasses === 1;
        const insertCount = Math.min(blocks.length-1, Math.max(1,Math.ceil(delta/145)));
        const perInsert = insert ? Math.ceil(delta/insertCount*1.15) : 0;
        const sizeRequest = distance(before)
          ? '请在本幕已有的动作和对话内部' + (delta>0?'补写':'压缩') + '约 ' + Math.abs(delta) + ' 字。'
          : '无需明显增删篇幅。';
        status((insert ? '补充现场细节 · ' : '修订本幕 · ') + beat.title);
        try {
          const raw = await edit([
            {role:'system',content:[
              narrativeRule(pov),
              restructure ?
                '你是小说的连续性编辑。本幕草稿包含开头、发展和指定停笔动作。停笔动作和台词只能在最后出现一次，不得开头、结尾各写一遍。写手分段写了本幕，出现了相互冲突的版本。请把它们校订成一场连贯的戏，保留有用的原句、可信的具体细节与作者语气。冲突的部分必须删改彻底，不能补一句解释又原样接回错误版本。如果提前执行了下一步，请整段删除该动作及全部后果，写边界之前的合理过程。' :
                '你是小说的校订编辑。仅修订本幕正文存在的问题。保留没有错误的句段、具体细节和行文风格。',
              '服从用户原要求和前文真实状态。计划里的 opening 只是入场时的参考，author 是本幕必须发生的原始事件。计划或草稿中若有冲突、计算错误，以原要求为准。确保真实行动、先后顺序、时间差、人物所知和停笔画面正确。不能将尚未发生的事写成事实。',
              '补充细节必须推进当前事件，写出验证过程、障碍、人物真实反应，避免相邻人物复述、套话、比喻堆砌、原样粘贴提纲或前文。绝不在指定终点后续写。即便有整段需要改，请分成若干自然段，以空行分开。',
              restructure ? '只输出 JSON {"paragraphs":["第一自然段正文","第二自然段正文"]}。返回修订后的全幕约 '+Math.max(3,Math.round(expected/105))+' 个自然段，每段平均约110字，长短相间，不附段号。把走错的岔路换成现场有用的细节，不要重演入场、重复相同的问答、决定或动作。每人只说自己有途径知道的话。' :
              substantive ? '返回修订后的本幕完整小说正文。无误之处原样保留，前后矛盾的行动只留一次。不要标题、段落编号、解释、JSON 或 Markdown。' :
              insert ? '不重写已有正文。每段独立可用，不依赖其他补写段落。只返回合法 JSON {"inserts":[{"after":1,"text":"新增的自然段"}]}。在本幕不同的原段落之后插入 '+insertCount+' 段新内容，每段约 '+perInsert+' 字。after 是原段号，不能是最后一段。只返回新增的文字，严禁复述左右两段已经写出的动作。避免改变物件持有人、时间、因果、认知和地点。' :
              '只调整编号段落。需要增补时，将细节写进两三个原有段落内部，补充实际障碍、克服的过程或有效观察，不要另起事件。不得把动作写成重复执行。只返回合法 JSON {"changes":[{"from":1,"to":2,"text":"修改后的完整段落"}]}。编号从1开始，含两端，按原编号升序，不重叠。保留不变的段落不要返回。增补内容请连同所在段整段返回，可用\\n\\n分段。删除整段时 text 是空串。',
            ].join('\n')},
            {role:'user',content:[
              sceneContext, substantive && assigned && !last ? '下幕专属，不能写进本幕，更不要提及下幕的安排\n'+beats[idx+1].summary : '', substantive ? '待校订的本幕正文（含有错误）\n'+scene : '只调整篇幅，保持现有事件及先后顺序。',
              substantive ? '请逐条修正以下问题，并检查文中是否还有同一错误的其他说法\n'+review.issues.join('\n') : '',
              '本幕已有 ' + before + ' 字，修订后全幕须为 ' + low + '～' + high + ' 字（计标点，不计空白）。' + sizeRequest,
              feedback, substantive ? '本幕终点仅发生一次。'+beat.endHook+'。不要照抄梗概、提前下一步或在结尾重复同一动作、台词。' : '本幕原编号正文\n' + blocks.map((b,j)=>'['+(j+1)+'] '+b).join('\n'),
            ].filter(Boolean).join('\n\n')},
          ], pass ? 0.46 : 0.32, Math.min(4096, Math.ceil(Math.max(expected, before)*1.8)+800));
          const candidate = substantive ? parseRevisionParagraphs(raw) :
            assertProseResponse(insert ? applySceneInserts(blocks,raw,{min:low,max:high}) : applySceneChanges(blocks,raw));
          const q = inspectProse(draft, candidate, history);
          if (q.alerts.length || q.chars < Math.min(before, expected) * (restructure ? 0.7 : 0.8) || q.chars > Math.max(before,expected)*1.4) {
            const detail = q.example ? '（重复的台词为“'+q.example+'”，只保留一次）' : '';
            throw new Error(q.alerts.length ? q.alerts.join('，')+detail : '修订篇幅变化过大，实际 ' + q.chars + ' 字');
          }
          status('复核修订 · ' + beat.title);
          const verified = await audit([candidate]);
          if ((!substantive && distance(q.chars) >= distance(before)) ||
              verified.issues.length > review.issues.length ||
              (verified.issues.length === review.issues.length && distance(q.chars) >= distance(before))) {
            throw new Error(verified.issues.join('，') || '篇幅没有改善，实际 ' + q.chars + ' 字');
          }
          trace.push('【编辑脑校订第 ' + (idx+1) + ' 幕】' + before + ' → ' + q.chars + ' 字。' + review.issues.join('、'));
          review = verified;
          scene = candidate;
          text = join(previous, scene);
          feedback = '';
        } catch (err) {
          check();
          feedback = '上次修改未采用。请按原文重新修订。' + String(err).slice(0,220);
          trace.push(feedback);
        }
      }
    }

    check();
    writtenParts += chunks.length;
    const issues = [...new Set(review.issues)];
    const record = `第 ${idx + 1} 幕　${review.state}`;
    ledger.push(record);
    trace.push(`【已写 ${proseChars(scene)} 字】${record}`);
    sceneWarnings.push(...issues.map(s => `第 ${idx + 1} 幕　${s}`));
    sceneReports.push({chars: proseChars(scene), budget, attempts, issues});
    publish(true);
  }
  if (total>1) {
    const revised=await reconcileChapter({text,signal,edit,pov,prompt,drafts,range,previous:job.previous,memory:job.memory,
      warnings:sceneWarnings,progress:label=>job.progress(total,total,label)});
    check();
    const changed = revised.text !== text;
    text=revised.text;
    trace.push(...revised.trace);
    warnings.push(...revised.issues);
    if (changed) publish(true);
  } else warnings.push(...sceneWarnings);
  const actual = proseChars(text) - start;
  if (actual < range.min || actual > range.max) warnings.push(`新增 ${actual} 字，目标范围为 ${range.min}～${range.max} 字`);
  const final = inspectProse(prompt, continuing ? text.slice(job.existing.trimEnd().length) : text, job.existing);
  warnings.push(...final.alerts, ...final.missing.map(v => '未直接匹配要求中的量值 ' + v + '，请检查换算或遗漏'));
  if (warnings.length) {
    if (start) trace.push('【续写范围】前文 ' + start + ' 字，新增 ' + actual + ' 字');
    trace.push('【待复核】\n' + [...new Set(warnings)].join('\n'));
  }
  return {text, trace: trace.join('\n\n'), warnings, stopped: '', sceneReports};
}
