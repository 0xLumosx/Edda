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
  if (n < 2500) return 1;
  if (n <= 3500) return 2;
  if (n <= 5200) return 3;
  if (n <= 7000) return 4;
  return 5;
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
  const maxCheck = Math.min(tailWindow.length, next.length, 120);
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
        '2. 必须精准识别叙事人称（默认第三人称；仅当原文明确要求第一人称时才写第一人称），全篇锁死绝不切换。\n' +
        '3. 各幕在时间线上严格衔接、互不重复：前几幕的 mustNotReveal 必须明确禁止提前写到后续幕的核心揭晓或提前结局；最后一幕必须完成自然收束。\n' +
        '4. 每幕 summary 要给出具体的场景动作、人物交锋和物理细节落点，确保写作模型有足够内容写满对应字数，不注水、不概括跳步。\n' +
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
  const count = Math.max(1, Math.min(6, Math.round(beatCount)));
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

    return {
      narrativePov: String(parsed?.narrativePov || fallback.narrativePov).trim(),
      beats: valid.map((b, i) => ({ ...b, index: i + 1 })),
      usedFallback: false,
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

// ───────── Scheme A: Two-Stage Decoupled Writing Flow (Editor Brain Logic Draft -> LoRA Style Rewrite) ─────────

export const STYLE_REWRITE_SYSTEM_BASE =
  '你是资深中文小说文风精修作家。请将给定的「压缩剧情逻辑草稿」展开并改写为目标文风的完整小说正文。\n' +
  '改写铁律：\n' +
  '1. 100% 忠实保留草稿中的全部人物、事件顺序、因果逻辑、数字参数与科学/设定推演步骤，绝不增删关键剧情，不篡改人设，不提前剧透。\n' +
  '2. 严禁逐字照搬草稿原句！必须彻底重组句式与叙事节奏，补足贴合目标文风的现场画面、动作细节、冷峻质感与自然对话（将草稿中的间接转述还原为贴合人物性格的现场对白），成稿篇幅通常为草稿的 1.6～2.4 倍。\n' +
  '3. 直接输出改写后的小说正文，不要写标题、开场白或解释，自然段落之间用空行分隔，严禁重复情节或复读句子。';

export function inferNarrativePovFromText(text: string): string {
  const s = String(text || '');
  if (/第一人称/.test(s) && !/禁止.*第一人称|严禁.*第一人称/.test(s)) return '第一人称';
  if (/第二人称/.test(s) && !/禁止.*第二人称|严禁.*第二人称/.test(s)) return '第二人称';
  const stripped = s.replace(/“[^”\n]*”|"[^"\n]*"|「[^」\n]*」/g, '');
  const compactLen = stripped.replace(/\s+/g, '').length;
  if (compactLen >= 80) {
    const firstHits = (stripped.match(/我/g) || []).length;
    if (firstHits >= 4 && (firstHits * 100) / compactLen >= 0.5) return '第一人称';
  }
  return '第三人称';
}

export function buildLogicDraftMessages(opts: {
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
  const compactDraftTarget = Math.max(300, Math.round(opts.targetWords * 0.5));
  const sysParts = [
    '你是资深中文长篇小说编剧与科学逻辑架构师。请严格依据给定的记忆锚点、物理/世界观硬公理、角色性格底线、信息差矩阵与伏笔状态机，写出一份紧凑、客观平实、因果严密的「压缩剧情逻辑草稿」（后续将由微调文风模型展开精修至约 2 倍篇幅的正文）。',
    '重要原则：\n' +
      '1. 优先保证事件因果链严谨、硬设定/物理推演与数字参数自洽、人物不 OOC、严格遵守「不知情」信息差禁区与伏笔推进。\n' +
      '2. 采用紧凑干瘪的客观事实叙述（字数控制在最终正文的 45%–55%），人物对话用间接转述交代核心意思与情绪立场即可，严禁堆砌华丽修辞、比喻渲染、抒情套话或原地复读。\n' +
      '3. 每个自然段推进一个清晰的事件/推演节点，段落之间用空行分隔，不要写章节标题或幕标题。',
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
      `【已写正文末尾（请紧接最后一句继续往下推演，严禁重复已写情节）】\n${buildContinueAssistantContext(opts.existingContent, 1400)}`
    );
  } else if (!opts.isShort && opts.prevEnding?.trim()) {
    userParts.push(`【上一章末尾衔接片段】\n${opts.prevEnding.trim().slice(-1000)}`);
  }

  userParts.push(
    `【本场剧情细纲与推进指令（最终成稿目标约 ${opts.targetWords} 字，请先输出约 ${compactDraftTarget} 字的紧凑剧情逻辑草稿）】\n${opts.userPrompt.trim() || '顺接前文自然推进下一场核心冲突。'}`
  );

  return [
    { role: 'system', content: sysParts.join('\n\n') },
    { role: 'user', content: userParts.join('\n\n') },
  ];
}

export function splitDraftForStyleRewrite(draftText: string, targetChunkChars = 500): string[] {
  const cleaned = String(draftText || '').replace(/\r\n?/g, '\n').trim();
  if (!cleaned) return [];
  if (cleaned.length <= targetChunkChars * 1.35) return [cleaned];

  const paras = cleaned.split(/\n+/).map((p) => p.trim()).filter(Boolean);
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
    if (chunks.length > 0 && buf.trim().length < 240 && chunks[chunks.length - 1].length + buf.trim().length + 2 <= targetChunkChars * 1.45) {
      chunks[chunks.length - 1] = `${chunks[chunks.length - 1]}\n\n${buf.trim()}`;
    } else {
      chunks.push(buf.trim());
    }
  }
  return chunks;
}

/**
 * Matches server/memory.mjs Scheme A (`style_rewrite`) SFT training prompt 100% verbatim
 * so the fine-tuned Qwen3-14B LoRA experiences zero train-inference distribution shift.
 */
export function buildStyleRewriteMessages(opts: {
  plainDraft: string;
  prevStyledTail?: string;
  narrativePov?: string;
  styleNote?: string;
}): ChatMsg[] {
  const pov = opts.narrativePov?.trim() || inferNarrativePovFromText(opts.plainDraft);
  const sysContent = [
    STYLE_REWRITE_SYSTEM_BASE,
    `叙事人称锁定：${pov}`,
    opts.styleNote?.trim() ? `目标文风：${opts.styleNote.trim()}` : '',
  ]
    .filter(Boolean)
    .join('\n\n');

  const userParts: string[] = [];
  if (opts.prevStyledTail?.trim()) {
    userParts.push(`【上一段已定稿末尾（仅用于衔接语气与节奏，严禁复述或照抄）】\n${opts.prevStyledTail.trim().slice(-240)}`);
  }
  userParts.push(`【叙事人称】${pov}`);
  userParts.push(`【待文风改写的剧情逻辑初稿】\n${opts.plainDraft.trim()}`);

  return [
    { role: 'system', content: sysContent },
    { role: 'user', content: userParts.join('\n\n') },
  ];
}
