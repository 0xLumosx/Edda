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
 * Preserves full text up to `maxChars`; beyond that, anchors the opening tone and the
 * latest ~2550 characters on clean paragraph/sentence boundaries.
 */
export function buildContinueAssistantContext(fullText: string, maxChars = 3200): string {
  const cleaned = String(fullText || '').trim();
  if (!cleaned || cleaned.length <= maxChars) return cleaned;

  const headTarget = 520;
  const tailTarget = Math.max(1200, maxChars - headTarget - 80);

  // Snap opening anchor to paragraph or sentence end
  let head = cleaned.slice(0, headTarget + 160);
  const headParaCut = head.lastIndexOf('\n\n', headTarget + 120);
  if (headParaCut >= 220) {
    head = head.slice(0, headParaCut).trim();
  } else {
    const headNl = head.lastIndexOf('\n', headTarget + 120);
    if (headNl >= 220) {
      head = head.slice(0, headNl).trim();
    } else {
      head = cleaned.slice(0, headTarget).trim();
    }
  }

  // Snap trailing window to a clean paragraph or sentence start
  const rawTailStart = Math.max(head.length, cleaned.length - tailTarget);
  let tail = cleaned.slice(rawTailStart);
  if (rawTailStart > head.length && cleaned[rawTailStart - 1] !== '\n') {
    const paraIdx = tail.indexOf('\n\n');
    if (paraIdx !== -1 && tail.length - paraIdx >= 900) {
      tail = tail.slice(paraIdx + 2).trim();
    } else {
      const nlIdx = tail.indexOf('\n');
      if (nlIdx !== -1 && tail.length - nlIdx >= 900) {
        tail = tail.slice(nlIdx + 1).trim();
      } else {
        const m = tail.match(/[。！？!?…][”’」』）)]*/);
        if (m && m.index !== undefined && tail.length - (m.index + m[0].length) >= 900) {
          tail = tail.slice(m.index + m[0].length).trim();
        }
      }
    }
  } else {
    tail = tail.trim();
  }

  const omitted = Math.max(0, cleaned.length - head.length - tail.length);
  if (omitted < 120) return cleaned;
  return `${head}\n\n……（前文中段已写约 ${omitted} 字，以下紧接最新正文）……\n\n${tail}`;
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
  const assistantContext = buildContinueAssistantContext(opts.accumulatedProse);

  return [
    { role: 'system', content: beatSystemRules },
    { role: 'user', content: overallUserTurn },
    { role: 'assistant', content: assistantContext },
    {
      role: 'user',
      content:
        `前 ${opts.beatIndex} 幕正文已累计约 ${writtenChars} 字。请严格保持相同人称、人物性格与行文语气，` +
        `直接从上面最后一句之后无缝顺接往下写，严禁重复或概括前文已写过的情节与句子。\n\n${beatDirective}`,
    },
  ];
}
