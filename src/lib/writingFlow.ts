export interface ChatMsg {
  role: 'system' | 'user' | 'assistant';
  content: string;
}

export interface SceneBeat {
  index: number;
  title: string;
  targetChars: number;
  summary: string;
  mustNotReveal: string;
  opening?: string;
  endHook: string;
}

export interface ScenePlan {
  narrativePov: string;
  beats: SceneBeat[];
  usedFallback: boolean;
}

export function countProseCharsFlow(text: string): number {
  return String(text || '').replace(/\s+/g, '').length;
}

export function recommendBeatCount(targetWords: number): number {
  const n = Number(targetWords) || 0;
  // Leave room for roughly two independent, 640-character passages per scene.
  return n < 2500 ? 1 : Math.ceil(n / 1280);
}

/**
 * Formats already-written prose for the `assistant` turn during multi-turn continuation.
 * Keeps a clean contiguous trailing window on paragraph/sentence boundaries and NEVER injects
 * meta ellipsis placeholders inside `assistant` (which caused LoRA models to echo ellipsis text
 * or repeat omitted middle scenes).
 */
export function buildContinueAssistantContext(fullText: string, maxChars = 2800): string {
  const cleaned = String(fullText || '').trim();
  if (!cleaned || cleaned.length <= maxChars) return cleaned;

  const rawTailStart = Math.max(0, cleaned.length - maxChars);
  let tail = cleaned.slice(rawTailStart);
  if (rawTailStart > 0 && cleaned[rawTailStart - 1] !== '\n') {
    const paraIdx = tail.indexOf('\n\n');
    if (paraIdx !== -1 && tail.length - paraIdx >= Math.round(maxChars * 0.45)) {
      tail = tail.slice(paraIdx + 2).trim();
    } else {
      const nlIdx = tail.indexOf('\n');
      if (nlIdx !== -1 && tail.length - nlIdx >= Math.round(maxChars * 0.45)) {
        tail = tail.slice(nlIdx + 1).trim();
      } else {
        const m = tail.match(/[。！？!?…][”’」』）)]*/);
        if (m && m.index !== undefined && tail.length - (m.index + m[0].length) >= Math.round(maxChars * 0.45)) {
          tail = tail.slice(m.index + m[0].length).trim();
        }
      }
    }
  } else {
    tail = tail.trim();
  }
  return tail || cleaned.slice(-maxChars).trim();
}

/**
 * Removes accidental verbatim sentence echo at the start of a newly streamed continuation.
 */
export function stripSeamOverlap(existingText: string, continuationText: string): string {
  const prev = String(existingText || '').trimEnd();
  let next = String(continuationText || '').replace(/^\s+/, '');
  if (!prev || !next) return next;

  const tailWindow = prev.slice(-160);
  const maxCheck = Math.min(tailWindow.length, next.length);
  for (let len = maxCheck; len >= 8; len--) {
    const suffix = tailWindow.slice(-len);
    if (next.startsWith(suffix)) {
      next = next.slice(len).replace(/^\s+/, '');
      break;
    }
  }
  return next;
}

export function looksLikeFullOutline(prompt: string, isSameAsOriginalPrompt = false): boolean {
  const p = String(prompt || '').trim();
  if (!p) return false;
  if (isSameAsOriginalPrompt) return true;
  if (p.length >= 180) {
    if (/(?:第?[一二三四五1-5]幕|第\s*[1一]\s*章|尾声|背景与人物|硬性要求)/.test(p)) {
      return true;
    }
    const numberedLines = p.match(/(?:^|\n)\s*[1-6][.、)]\s+/g);
    if (numberedLines && numberedLines.length >= 2) {
      return true;
    }
  }
  return false;
}

export function buildManualContinueMessages(opts: {
  systemContent: string;
  userPrompt: string;
  existingContent: string;
  isShort: boolean;
  title?: string;
  chapterTitle?: string;
  prevChapterEnding?: string;
  isSameAsOriginalPrompt?: boolean;
  targetWords: number;
}): ChatMsg[] {
  const trimmedPrompt = String(opts.userPrompt || '').trim();
  const writtenChars = countProseCharsFlow(opts.existingContent);
  const assistantContext = buildContinueAssistantContext(opts.existingContent);
  const isOutline = looksLikeFullOutline(trimmedPrompt, Boolean(opts.isSameAsOriginalPrompt));
  const headingLabel = opts.isShort
    ? opts.title && !/^短篇新稿\s*\d+$/.test(opts.title) && opts.title !== '未命名短篇'
      ? `短篇标题：${opts.title}`
      : '短篇小说正文创作'
    : `章节标题：${opts.chapterTitle || '当前章节'}`;

  const firstUserLines: string[] = [headingLabel];
  if (!opts.isShort && opts.prevChapterEnding?.trim()) {
    firstUserLines.push(`【上一章末尾衔接参考】\n${opts.prevChapterEnding.trim().slice(-1200)}`);
  }
  if (isOutline && trimmedPrompt) {
    firstUserLines.push(`【全篇总纲与原始要求（仅供对照尚未写到的后续情节）】\n${trimmedPrompt}`);
  } else {
    firstUserLines.push('请按设定与文风开始正文创作。');
  }

  let continueInstruction: string;
  if (isOutline) {
    continueInstruction =
      `以上正文已写约 ${writtenChars} 字（目标约 ${opts.targetWords} 字）。` +
      `请严格延续前文的叙事人称、人物口吻与当下场景，直接从最后一句之后无缝顺接往下写，` +
      `对照上方总纲只推进尚未写到的后续情节${opts.isShort ? '并逐步走向完整收束' : ''}。` +
      `严禁重讲设定、倒回开头或重复已写句子，不要输出小标题或任何说明。`;
  } else if (trimmedPrompt) {
    continueInstruction =
      `以上正文已写约 ${writtenChars} 字。请严格延续前文的叙事人称、语气与场景，直接从最后一句之后无缝顺接往下写。\n\n` +
      `【接下来的情节与写作要求】\n${trimmedPrompt}\n\n` +
      `注意：严禁重复已写句子或重讲前文设定，不要输出小标题或任何说明。`;
  } else {
    continueInstruction =
      `以上正文已写约 ${writtenChars} 字（目标约 ${opts.targetWords} 字）。` +
      `请严格延续前文的叙事人称、人物状态与文风，直接从最后一句之后无缝顺接往下写，` +
      `${opts.isShort ? '自然推进冲突并走向完整收束' : '自然推进下一场冲突与细节'}。` +
      `严禁重复已写句子，不要输出小标题或任何说明。`;
  }

  return [
    { role: 'system', content: opts.systemContent },
    { role: 'user', content: firstUserLines.join('\n\n') },
    { role: 'assistant', content: assistantContext },
    { role: 'user', content: continueInstruction },
  ];
}

export function buildBeatPlannerMessages(opts: {
  promptText: string;
  beatCount: number;
  targetWords: number;
  isShort: boolean;
  title?: string;
  theme?: string;
  worldSetting?: string;
  charactersSummary?: string;
}): ChatMsg[] {
  const perBeat = Math.round(opts.targetWords / Math.max(1, opts.beatCount));
  const loreLines = [
    opts.title ? `作品/章节名：${opts.title}` : '',
    opts.theme ? `核心主旨：${opts.theme}` : '',
    opts.worldSetting ? `世界观背景：${opts.worldSetting}` : '',
    opts.charactersSummary ? `主要人物：\n${opts.charactersSummary}` : '',
  ].filter(Boolean);

  return [
    {
      role: 'system',
      content:
        '你是中文小说结构总编。请把用户给的故事梗概/细纲严格拆分为若干连续、互不重叠的写作场次（幕），供正文写作模型逐幕无缝接写，以稳稳达到目标字数。\n' +
        '要求：\n' +
        '1. 严格只输出一个合法 JSON 对象，不要附加任何解释或 Markdown 外壳。\n' +
        '2. 识别要求中的叙事人称并保持一致。未指定时延续前文，没有前文则默认第三人称。第一人称提纲用我指代叙述者，不得另起姓名将其写成两人。第二人称同理。\n' +
        '3. 先按作者给定的次序列出动作和告知关系，再将它们按原顺序分给各幕。不得为凑字数把同一发现、通知、决定或结尾提前预演或安排两遍。各幕在时间线上严格衔接、互不重复：前几幕的 mustNotReveal 必须明确禁止提前写到后续幕的核心揭晓或提前结局；最后一幕必须完成自然收束。若题目指定停笔动作，只能在最后一幕写到该动作，禁止在前面写决定、在末幕重复决定或继续执行。逐幕检查 endHook 不得与 mustNotReveal 相冲突。\n' +
        '4. 每幕 summary 要给出具体的场景动作、人物交锋和物理细节落点，确保写作模型有足够内容写满对应字数，不注水、不概括跳步。先核算时间、距离、单位与事件发生顺序。不要生造无关数字或人物，给人物获知每条信息安排可见的来源。\n' +
        'JSON 格式：\n' +
        '{\n' +
        '  "narrativePov": "第三人称（以XX视角切入，严禁切换第一人称）",\n' +
        '  "beats": [\n' +
        '    {\n' +
        '      "index": 1,\n' +
        '      "title": "6-14字幕标题",\n' +
        '      "targetChars": 1300,\n' +
        '      "summary": "100-220字具体场次细纲，含场景、关键动作与对话节点",\n' +
        '      "mustNotReveal": "本幕禁止提前写到的后续情节或禁区",\n' +
        '      "endHook": "本幕精确停笔的画面或台词衔接点"\n' +
        '    }\n' +
        '  ]\n' +
        '}',
    },
    {
      role: 'user',
      content:
        `作品形态：${opts.isShort ? '完整短篇小说' : '长篇小说单章'}\n` +
        `总目标字数：约 ${opts.targetWords} 字\n` +
        `拆幕数量：严格拆为 ${opts.beatCount} 幕（每幕约 ${perBeat} 字）\n` +
        (loreLines.length > 0 ? `\n【已有设定】\n${loreLines.join('\n')}\n` : '') +
        `\n【用户的原始故事梗概与写作要求】\n${opts.promptText.trim()}`,
    },
  ];
}

export function buildFallbackScenePlan(
  promptText: string,
  beatCount: number,
  targetWords: number
): ScenePlan {
  const count = Math.max(1, Math.min(12, Math.round(beatCount)));
  const perBeat = Math.round(targetWords / count);
  const cleanPrompt = String(promptText || '').trim();
  const wantsFirstPerson = /第一人称/.test(cleanPrompt) && !/禁止.*第一人称|严禁.*第一人称/.test(cleanPrompt);
  const narrativePov = wantsFirstPerson
    ? '第一人称（全篇统一视角，严禁切换人称）'
    : '第三人称（全篇统一视角，严禁切换到第一人称“我”）';

  const stageTemplates: Array<{ title: string; focus: string; forbid: string; hook: string }> =
    count === 2
      ? [
          {
            title: '上半篇 · 入戏与异象展开',
            focus: '按总纲前半部分细写现场环境、人物动作、简短对话与核心冲突升级，写足场景细节，不要匆忙概括。',
            forbid: '不要提前进入总纲后半段的核心反转或大结局。',
            hook: '停在冲突骤然升级、悬念悬而未决的瞬间，为下半篇留出自然接口。',
          },
          {
            title: '下半篇 · 真相逼近与自然收束',
            focus: '紧接上一幕结尾，按总纲后半部分深入推进核心发现、正面交锋与最终落点。',
            forbid: '严禁重复上半篇已经写过的设定、排障步骤或相似对话。',
            hook: '按总纲自然收束全篇，留出克制余韵。',
          },
        ]
      : Array.from({ length: count }, (_, idx) => {
          const isFirst = idx === 0;
          const isLast = idx === count - 1;
          return {
            title: isFirst
              ? '第 1 幕 · 开篇立景与引子'
              : isLast
                ? `第 ${idx + 1} 幕 · 高潮落点与收束`
                : `第 ${idx + 1} 幕 · 冲突深化推进`,
            focus: isFirst
              ? `细写总纲开篇约 1/${count} 的情节，把现场细节、器物与人物状态立住。`
              : isLast
                ? `紧接上文，完成总纲最后 1/${count} 的高潮推进与克制收束。`
                : `紧接上文，专注展开总纲第 ${idx + 1}/${count} 阶段的冲突演变与人物互动。`,
            forbid: isLast
              ? '严禁重复前几幕已经发生过的桥段与句子。'
              : '不要跳过当前场次提前写到后续幕的真相或结局。',
            hook: isLast ? '完成本篇/本章收束。' : '停在动作或悬念自然承接的瞬间，不要提前收尾。',
          };
        });

  return {
    narrativePov,
    usedFallback: true,
    beats: stageTemplates.map((tpl, idx) => ({
      index: idx + 1,
      title: tpl.title,
      targetChars: perBeat,
      summary: tpl.focus,
      mustNotReveal: tpl.forbid,
      endHook: tpl.hook,
    })),
  };
}

export function parseScenePlan(
  rawText: string,
  promptText: string,
  beatCount: number,
  targetWords: number
): ScenePlan {
  const fallback = buildFallbackScenePlan(promptText, beatCount, targetWords);
  const trimmed = String(rawText || '').trim();
  if (!trimmed) return fallback;

  const fenced = trimmed.match(/```(?:json)?\s*([\s\S]*?)```/i);
  let jsonCandidate = fenced ? fenced[1].trim() : trimmed;
  const start = jsonCandidate.indexOf('{');
  const end = jsonCandidate.lastIndexOf('}');
  if (start === -1 || end <= start) return fallback;
  jsonCandidate = jsonCandidate.slice(start, end + 1);

  try {
    const parsed = JSON.parse(jsonCandidate);
    const rawBeats = Array.isArray(parsed?.beats) ? parsed.beats : [];
    if (rawBeats.length === 0) return fallback;

    const perBeat = Math.round(targetWords / Math.max(1, beatCount));
    const normalized: SceneBeat[] = rawBeats.slice(0, Math.max(beatCount, 1)).map((b: any, idx: number) => ({
      index: idx + 1,
      title: String(b?.title || fallback.beats[idx]?.title || `第 ${idx + 1} 幕`).trim().slice(0, 40),
      targetChars: Math.max(
        800,
        Math.min(2200, Number(b?.targetChars) || perBeat)
      ),
      summary: String(b?.summary || fallback.beats[idx]?.summary || '').trim(),
      mustNotReveal: String(b?.mustNotReveal || fallback.beats[idx]?.mustNotReveal || '').trim(),
      endHook: String(b?.endHook || fallback.beats[idx]?.endHook || '').trim(),
    }));

    const valid = normalized.filter((b) => b.summary.length >= 10);
    if (valid.length === 0) return fallback;

    // Ensure incomplete planner output never silently drops tail beats
    const expectedCount = Math.max(1, beatCount);
    const completed = [...valid];
    while (completed.length < expectedCount && completed.length < fallback.beats.length) {
      completed.push(fallback.beats[completed.length]);
    }

    return {
      narrativePov: String(parsed?.narrativePov || fallback.narrativePov).trim(),
      beats: completed.map((b, i) => ({ ...b, index: i + 1 })),
      usedFallback: completed.length !== valid.length,
    };
  } catch {
    return fallback;
  }
}

export function buildSceneBeatMessages(opts: {
  baseSystemContent: string;
  overallPrompt: string;
  plan: ScenePlan;
  beatIndex: number;
  accumulatedProse: string;
  isShort: boolean;
  title?: string;
  chapterTitle?: string;
  prevChapterEnding?: string;
  targetWords: number;
}): ChatMsg[] {
  const totalBeats = opts.plan.beats.length;
  const beat = opts.plan.beats[opts.beatIndex];
  const isFirst = opts.beatIndex === 0;
  const isLast = opts.beatIndex === totalBeats - 1;
  const paraMin = Math.max(7, Math.round(beat.targetChars / 145));
  const paraMax = Math.max(paraMin + 3, Math.round(beat.targetChars / 105));

  const beatSystemRules = [
    opts.baseSystemContent,
    `叙事人称锁定：${opts.plan.narrativePov}`,
    isLast
      ? `分幕节奏：当前是全篇 ${totalBeats} 幕中的最后一幕（第 ${beat.index}/${totalBeats} 幕），本幕请充分展开写满约 ${beat.targetChars} 字（约 ${paraMin}–${paraMax} 个自然段），顺接前文完成高潮与自然收束，段落之间用空行分隔，不要输出幕标题或章节号。`
      : `分幕节奏：当前是全篇 ${totalBeats} 幕中的第 ${beat.index}/${totalBeats} 幕，本幕请充分展开写满约 ${beat.targetChars} 字（约 ${paraMin}–${paraMax} 个自然段），把动作、感官细节与简短对话写透，停在指定衔接点即可，严禁提前写到后续幕或提前完结，不要输出幕标题或章节号。`,
  ].join('\n');

  const headingLabel = opts.isShort
    ? opts.title && !/^短篇新稿\s*\d+$/.test(opts.title) && opts.title !== '未命名短篇'
      ? `短篇标题：${opts.title}\n\n`
      : ''
    : `章节标题：${opts.chapterTitle || '当前章节'}\n\n`;

  const prevChapterBlock =
    !opts.isShort && opts.prevChapterEnding?.trim()
      ? `【上一章末尾衔接片段】\n${opts.prevChapterEnding.trim().slice(-1500)}\n\n`
      : '';

  const overallUserTurn =
    `${headingLabel}${prevChapterBlock}` +
    `【全篇总纲与写作要求（总目标约 ${opts.targetWords} 字，共分 ${totalBeats} 幕依次完成）】\n${opts.overallPrompt.trim()}`;

  const beatDirective =
    `【当前只写第 ${beat.index}/${totalBeats} 幕：${beat.title}（本幕目标约 ${beat.targetChars} 字、${paraMin}–${paraMax} 个自然段）】\n` +
    `- 本幕核心内容：${beat.summary}\n` +
    (beat.opening ? '- 本幕开始前的状态（以已写正文为准）　'+beat.opening+'\n' : '') +
    (beat.mustNotReveal ? `- 本幕禁区：${beat.mustNotReveal}\n` : '') +
    (beat.endHook ? `- 本幕停笔衔接点：${beat.endHook}\n` : '') +
    `- 格式要求：直接输出小说正文，不要写“第${beat.index}幕”或小标题，段落之间用空行清晰分段。`;

  if (isFirst) {
    return [
      { role: 'system', content: beatSystemRules },
      { role: 'user', content: `${overallUserTurn}\n\n${beatDirective}` },
    ];
  }

  const writtenChars = countProseCharsFlow(opts.accumulatedProse);
  const assistantContext = buildContinueAssistantContext(opts.accumulatedProse, 2400);
  const doneBeatsRecap = opts.plan.beats
    .slice(0, opts.beatIndex)
    .map((b) => `- 第 ${b.index} 幕（已完成，严禁重复写）：${b.title} — ${b.summary.slice(0, 75)}`)
    .join('\n');

  return [
    { role: 'system', content: beatSystemRules },
    {
      role: 'user',
      content:
        `${headingLabel}${prevChapterBlock}` +
        `【前序已完成场次概要（仅供参考，严禁回头重写）】\n${doneBeatsRecap}`,
    },
    { role: 'assistant', content: assistantContext },
    {
      role: 'user',
      content:
        `前 ${opts.beatIndex} 幕正文已累计约 ${writtenChars} 字。请严格保持相同人称、人物性格与行文语气，` +
        `直接从上面最后一句之后无缝顺接往下写，严禁重复或概括前文已写过的情节与句子。\n\n${beatDirective}`,
    },
  ];
}

// ───────── Scheme A: Two-Stage Decoupled Writing Flow (Editor Brain Dramatic Scene Script -> LoRA Style Realization) ─────────

export const STYLE_REWRITE_SYSTEM_BASE =
  '从现场动作、环境或人物对白直接起笔，写成目标文风的中文小说正文。\n' +
  '不要先概述或复述草稿，不要照抄草稿原句，不要写标题或解释。\n' +
  '保持草稿中的人物、事件顺序、关键数值与因果关系，把潜台词与情绪张力融进具体细节与对白里，写到本场终点即停，自然段之间用空行分隔。';

export function inferNarrativePovFromText(text: string): string {
  const s = String(text || '');
  // Strip negated POV mentions before checking positive explicit POV directives
  const negFirstRe = /(?:禁止|严禁|不要|请勿|勿用|勿|不用|不得|别|避免|切忌|非|不可)(?:使用|采用|切换(?:为|到)?)?[^\n，。；;]{0,6}第一人称/g;
  const negSecondRe = /(?:禁止|严禁|不要|请勿|勿用|勿|不用|不得|别|避免|切忌|非|不可)(?:使用|采用|切换(?:为|到)?)?[^\n，。；;]{0,6}第二人称/g;
  const negThirdRe = /(?:禁止|严禁|不要|请勿|勿用|勿|不用|不得|别|避免|切忌|非|不可)(?:使用|采用|切换(?:为|到)?)?[^\n，。；;]{0,6}第三人称/g;

  const cleanedDirective = s
    .replace(negFirstRe, '')
    .replace(negSecondRe, '')
    .replace(negThirdRe, '');

  const wantsThird = /第三人称/.test(cleanedDirective);
  const wantsFirst = /第一人称/.test(cleanedDirective);
  const wantsSecond = /第二人称/.test(cleanedDirective);

  if (wantsThird && !wantsFirst) return '第三人称';
  if (wantsFirst && !wantsThird) return '第一人称';
  if (wantsSecond && !wantsThird && !wantsFirst) return '第二人称';

  const stripped = s.replace(/“[^”\n]*”|"[^"\n]*"|「[^」\n]*」/g, '');
  const compactLen = stripped.replace(/\s+/g, '').length;
  if (compactLen >= 80 && !negFirstRe.test(s)) {
    const firstHits = (stripped.match(/我/g) || []).length;
    if (firstHits >= 4 && (firstHits * 100) / compactLen >= 0.5) return '第一人称';
  }
  return '第三人称';
}

export function narrativeRule(pov: string) {
  if (pov === '第一人称') return '全程第一人称。提纲、正文、状态记录都用“我”指代叙述者，姓名如有只是“我”的名字，不得当成另一个人物。只写我当时可知的事。';
  if (pov === '第二人称') return '全程第二人称。提纲、正文、状态记录都用“你”指代视角人物，其姓名不得另作一人。';
  return '保持第三人称，叙述者不以“我”入场。不要把某人的猜测写成全体都知道的事实。';
}

export function buildLogicDraftMessages(opts: {
  narrativePov?: string;
  compiledMemoryText: string;
  userPrompt: string;
  targetWords: number;
  isShort: boolean;
  mode: 'write' | 'continue';
  title?: string;
  chapterTitle?: string;
  prevEnding?: string;
  existingContent?: string;
}): ChatMsg[] {
  const compactDraftTarget = Math.max(300, Math.min(1800, Math.round(opts.targetWords * 0.48)));
  const sysParts = [
    narrativeRule(opts.narrativePov || inferNarrativePovFromText(opts.userPrompt)),
    '你负责给小说写手准备本场的事件梗概。用客观、简明的间接叙述交代谁为什么作出什么选择、遇到什么障碍、实际引起什么变化。每个动作只发生一次。写手将按梗概扩写为约两倍篇幅的完整小说正文。',
    '核心创作准则：\n' +
      '1. 聚焦高密度单场戏：每次只写 1–2 个连续紧绷的现场，严禁写「上午八点→中午→下午」跨时段流水账或走流程式汇报。\n' +
      '2. 只用间接引语概述对话意图。禁止逐字对白、引号、比喻、感官铺陈、心理独白、章名和创作说明。原要求没有的反转、伏笔或不可逆动作不要擅自添加。\n' +
      '3. 严格区分信息边界：明确标注谁看见了什么、谁只是猜测、谁尚不知情，严禁把某个角色的推断写成全知事实；保留全部关键数字、单位、参照系与因果链。\n' +
      '4. 确定动作与结果的先后关系，按事件自然分段。每段概述一组新的行动，写清人物、条件、证据、判断、后果。保留指定停笔动作。梗概约为最终正文的 45%～55%。',
    opts.compiledMemoryText ? `\n【本场精准编译记忆锚点】\n${opts.compiledMemoryText}` : '',
  ].filter(Boolean);

  const heading = opts.isShort
    ? opts.title
      ? `短篇标题：${opts.title}`
      : '短篇小说'
    : `章节：${opts.chapterTitle || '当前章节'}`;

  const userParts = [heading];
  if (opts.mode === 'continue' && opts.existingContent?.trim()) {
    userParts.push(
      `【已写正文末尾（以下情节已经发生，严禁重演或重复汇报；请直接从最后一句之后推进尚未发生的新冲突与新后果）】\n${buildContinueAssistantContext(opts.existingContent, 1600)}`
    );
    userParts.push(
      `【后续推进要求（请对照已写末尾，只写尚未写到的下一场核心推进，输出约 ${compactDraftTarget} 字的戏剧分镜草稿，最终将展开至约 ${opts.targetWords} 字）】\n${opts.userPrompt.trim() || '紧接上文停笔瞬间推进下一个不可逆的冲突转折。'}`
    );
  } else {
    if (!opts.isShort && opts.prevEnding?.trim()) {
      userParts.push(`【上一章末尾衔接片段】\n${opts.prevEnding.trim().slice(-1000)}`);
    }
    userParts.push(
      `【本场剧情要求（最终成稿目标约 ${opts.targetWords} 字，请先输出约 ${compactDraftTarget} 字的高张力戏剧分镜草稿）】\n${opts.userPrompt.trim() || '顺接前文自然推进下一场核心冲突。'}`
    );
  }

  return [
    { role: 'system', content: sysParts.join('\n\n') },
    { role: 'user', content: userParts.join('\n\n') },
  ];
}

function splitLongParagraphBySentences(para: string, maxChars: number): string[] {
  const trimmed = String(para || '').trim();
  if (trimmed.length <= maxChars) return trimmed ? [trimmed] : [];
  const sentences = trimmed.match(/[^。！？!?]+[。！？!?]+[”’」』）)]*|[^。！？!?]+$/g) || [trimmed];
  const parts: string[] = [];
  let buf = '';
  for (const s of sentences) {
    if (buf && buf.length + s.length > maxChars) {
      parts.push(buf.trim());
      buf = s;
    } else {
      buf += s;
    }
  }
  if (buf.trim()) parts.push(buf.trim());
  return parts;
}

export function splitDraftForStyleRewrite(draftText: string, targetChunkChars = 500): string[] {
  const cleaned = String(draftText || '').replace(/\r\n?/g, '\n').trim();
  if (!cleaned) return [];
  const hardMax = Math.max(targetChunkChars, Math.round(targetChunkChars * 1.35));
  if (cleaned.length <= hardMax) return [cleaned];

  const rawParas = cleaned.split(/\n+/).map((p) => p.trim()).filter(Boolean);
  const paras = rawParas.flatMap((p) => (p.length > hardMax ? splitLongParagraphBySentences(p, targetChunkChars) : [p]));
  const chunks: string[] = [];
  let buf = '';

  for (const p of paras) {
    if (buf && buf.length + p.length + 2 > targetChunkChars) {
      chunks.push(buf.trim());
      buf = p;
    } else {
      buf = buf ? `${buf}\n\n${p}` : p;
    }
  }
  if (buf.trim()) {
    if (chunks.length > 0 && buf.trim().length < 220 && chunks[chunks.length - 1].length + buf.trim().length + 2 <= Math.round(targetChunkChars * 1.45)) {
      chunks[chunks.length - 1] = `${chunks[chunks.length - 1]}\n\n${buf.trim()}`;
    } else {
      chunks.push(buf.trim());
    }
  }
  return chunks;
}

// Shared by local SFT rebuilds, fixed probes and live writing.
export function priorFromUser(user: string) {
  return user.match(/^【(?:上一段已定稿末尾|前文衔接末尾)[^】]*】\s*([\s\S]*?)\n\s*【叙事人称】/u)?.[1]?.trim() || '';
}

export function buildStyleRewriteMessages(opts: {
  plainDraft: string;
  prevStyledTail?: string;
  narrativePov?: string;
  styleNote?: string;
  targetChars?: number;
  sceneEnd?: boolean;
}): ChatMsg[] {
  const pov = opts.narrativePov?.trim() || inferNarrativePovFromText(opts.plainDraft);
  const sysContent = [
    STYLE_REWRITE_SYSTEM_BASE,
    `叙事人称锁定：${pov}`,
    opts.styleNote?.trim() ? `目标文风：${opts.styleNote.trim()}` : '',
  ]
    .filter(Boolean)
    .join('\n\n');

  const goal = opts.targetChars
    ? `\n只展开当前段约 ${Math.max(1, Math.round(opts.targetChars))} 字。${opts.sceneEnd ? '停在本幕指定动作。' : '不要替下一段收尾。'}`
    : '';
  const userParts: string[] = [];
  if (opts.prevStyledTail?.trim()) {
    userParts.push(`【上一段已定稿末尾（仅用于衔接语气与节奏，严禁复述或照抄）】\n${opts.prevStyledTail.trim().slice(-160)}`);
  }
  userParts.push(`【叙事人称】${pov}`);
  userParts.push(`【待文风改写的剧情逻辑初稿】\n${opts.plainDraft.trim()}`);

  return [
    { role: 'system', content: sysContent + goal },
    { role: 'user', content: userParts.join('\n\n') },
  ];
}

// Only shorten optional history. Keep the same instructions and full answer at every budget.
export function trainingVariants(opts: Parameters<typeof buildStyleRewriteMessages>[0], answer: string): ChatMsg[][] {
  const tail = (opts.prevStyledTail || '').trim().slice(-160);
  return [...new Set([tail, tail.slice(-80), ''])].map(prevStyledTail => [
    ...buildStyleRewriteMessages({ ...opts, prevStyledTail }),
    { role: 'assistant', content: answer },
  ]);
}

// First pass of a single writing segment. Probes use this exact request before any retries.
export function styleRewriteRequest(opts: Parameters<typeof buildStyleRewriteMessages>[0] & {targetChars: number}) {
  return {
    messages: buildStyleRewriteMessages(opts),
    maxTokens: Math.min(3200, Math.max(512, Math.ceil(opts.targetChars * 1.5 + 240))),
  };
}
