import fs from 'node:fs';
import { saveDatasetRecords } from './datasets.mjs';

const STOP_TERMS = new Set([
  '章节', '剧情', '细纲', '描写', '对话', '场景', '段落', '推进', '继续', '续写',
  '主角', '人物', '心理', '动作', '环境', '氛围', '细节', '要求', '避免', '需要',
  '一个', '这个', '那个', '他们', '她们', '我们', '自己', '已经', '开始', '然后',
  '可以', '没有', '不是', '就是', '因为', '所以', '但是', '如果', '时候', '什么',
]);

function extractSearchTerms(text) {
  const clean = String(text || '').replace(/[^\u4e00-\u9fa5a-zA-Z0-9]+/g, ' ').trim();
  if (!clean) return [];
  const terms = new Set();

  // Latin/numeric tokens (length >= 2)
  for (const m of clean.matchAll(/[a-zA-Z0-9_-]{2,}/g)) {
    terms.add(m[0].toLowerCase());
  }

  // CJK segments -> extract 2-char and 3-char sliding grams
  for (const m of clean.matchAll(/[\u4e00-\u9fa5]{2,}/g)) {
    const seg = m[0];
    if (seg.length <= 4 && !STOP_TERMS.has(seg)) {
      terms.add(seg);
    }
    for (let len = 2; len <= 3; len++) {
      for (let i = 0; i <= seg.length - len; i++) {
        const gram = seg.slice(i, i + len);
        if (!STOP_TERMS.has(gram)) {
          terms.add(gram);
        }
      }
    }
  }
  return [...terms].slice(0, 80);
}

function splitIntoBlocks(content) {
  const paras = String(content || '')
    .split(/\n+/)
    .map((p) => p.trim())
    .filter(Boolean);
  const blocks = [];
  let buf = '';
  for (const p of paras) {
    if (buf && buf.length + p.length + 1 > 420) {
      blocks.push(buf);
      buf = p;
    } else {
      buf = buf ? `${buf}\n${p}` : p;
    }
  }
  if (buf) blocks.push(buf);
  return blocks;
}

/**
 * Lightweight zero-dependency cross-chapter retrieval over earlier novel chapters.
 * Scores blocks by character card names (high weight) + prompt keywords.
 */
export function retrieveHistoricalContext({
  chapters,
  currentChapterNumber,
  prompt = '',
  characterCards = [],
  maxSnippets = 4,
}) {
  const promptText = String(prompt || '').trim();
  const promptTerms = extractSearchTerms(promptText);

  const characterNames = [];
  for (const card of Array.isArray(characterCards) ? characterCards : []) {
    const name = String(card?.name || '').trim();
    if (name.length >= 2) {
      characterNames.push({
        name,
        mentionedInPrompt: promptText.includes(name),
      });
    }
  }

  const candidates = [];
  for (const ch of chapters) {
    if (ch.number >= currentChapterNumber) continue;
    const rawContent = String(ch.content || '').trim();
    if (!rawContent) continue;

    // Exclude the last 2000 chars of the immediately preceding chapter since it is injected verbatim
    const searchable =
      ch.number === currentChapterNumber - 1
        ? rawContent.length > 2200
          ? rawContent.slice(0, rawContent.length - 2000)
          : ''
        : rawContent;
    if (!searchable.trim()) continue;

    const blocks = splitIntoBlocks(searchable);
    for (const block of blocks) {
      if (block.length < 30) continue;
      let score = 0;
      const matchedTerms = [];
      const lowerBlock = block.toLowerCase();

      for (const cn of characterNames) {
        if (block.includes(cn.name)) {
          score += cn.mentionedInPrompt ? 6.0 : 2.0;
          matchedTerms.push(cn.name);
        }
      }

      for (const term of promptTerms) {
        if (lowerBlock.includes(term)) {
          score += term.length >= 3 ? 2.5 : 1.2;
          if (matchedTerms.length < 6 && !matchedTerms.includes(term)) {
            matchedTerms.push(term);
          }
        }
      }

      if (score > 0) {
        // Mild recency tie-breaker without burying chapter 1 foundations
        score += (ch.number / Math.max(1, currentChapterNumber)) * 0.4;
        candidates.push({
          chapterNumber: ch.number,
          chapterTitle: ch.title,
          text: block.slice(0, 480),
          matchedTerms: matchedTerms.slice(0, 5),
          score: Number(score.toFixed(2)),
        });
      }
    }
  }

  candidates.sort((a, b) => b.score - a.score);

  // Pick top snippets while capping at most 2 snippets per historical chapter for breadth
  const picked = [];
  const perChapterCount = new Map();
  for (const item of candidates) {
    if (picked.length >= maxSnippets) break;
    const cnt = perChapterCount.get(item.chapterNumber) || 0;
    if (cnt >= 2) continue;
    perChapterCount.set(item.chapterNumber, cnt + 1);
    picked.push(item);
  }

  picked.sort((a, b) => a.chapterNumber - b.chapterNumber);
  return picked;
}

function stripJsonFence(raw) {
  const trimmed = String(raw || '').trim();
  const thinkEnd = trimmed.lastIndexOf('</think>');
  const cleaned = thinkEnd !== -1 ? trimmed.slice(thinkEnd + '</think>'.length).trim() : trimmed;
  const fenced = cleaned.match(/```(?:json)?\s*([\s\S]*?)```/i);
  if (fenced) return fenced[1].trim();
  const firstBrace = cleaned.indexOf('{');
  const lastBrace = cleaned.lastIndexOf('}');
  if (firstBrace !== -1 && lastBrace > firstBrace) {
    return cleaned.slice(firstBrace, lastBrace + 1);
  }
  return cleaned;
}

async function callExternalOpenAi({ baseUrl, apiKey, model, messages, temperature = 0.3, maxTokens = 900 }) {
  const endpoint = `${String(baseUrl || '').replace(/\/+$/, '')}/chat/completions`;
  const res = await fetch(endpoint, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      ...(apiKey ? { Authorization: `Bearer ${apiKey}` } : {}),
    },
    body: JSON.stringify({
      model,
      messages,
      temperature,
      max_tokens: maxTokens,
      stream: false,
    }),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data?.error?.message || data?.error || `外部 API 请求失败 (HTTP ${res.status})`);
  }
  return String(data?.choices?.[0]?.message?.content || '').trim();
}

/**
 * Reverse-engineers raw novel text_cpt chunks into memory-aligned SFT messages pairs
 * matching Edda's 4-layer memory writing prompt structure.
 */
export async function synthesizeMemoryAlignedSft({
  datasetRow,
  userId,
  outputName,
  bookTheme = '',
  styleHint = '',
  maxSamples = 50,
  provider = 'worker', // 'worker' | 'external'
  externalConfig = null,
  runWorkerCompletion,
  onProgress,
}) {
  if (!datasetRow?.file_path || !fs.existsSync(datasetRow.file_path)) {
    throw new Error('源数据集文件不存在');
  }
  const lines = fs
    .readFileSync(datasetRow.file_path, 'utf8')
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter(Boolean);

  const chunks = [];
  for (const line of lines) {
    try {
      const obj = JSON.parse(line);
      const txt =
        typeof obj.text === 'string' && obj.text.trim()
          ? obj.text.trim()
          : typeof obj.output === 'string' && obj.output.trim()
            ? obj.output.trim()
            : '';
      if (txt.length >= 60) chunks.push(txt);
    } catch {
      // skip malformed line
    }
  }

  if (chunks.length === 0) {
    throw new Error('源数据集中没有可用于反向提炼的纯文本正文片段');
  }

  const limit = Math.max(1, Math.min(200, Number(maxSamples) || 50));
  const targetChunks = chunks.slice(0, limit);
  const synthesized = [];
  const rollingLedger = [];
  const rollingForeshadowing = [];

  for (let i = 0; i < targetChunks.length; i++) {
    const prose = targetChunks[i];
    onProgress?.({
      stage: 'running',
      current: i + 1,
      total: targetChunks.length,
      completed: synthesized.length,
    });

    const extractMessages = [
      {
        role: 'system',
        content:
          '你是资深中文长篇小说编辑。请阅读给定小说片段，严格输出一个合法 JSON 对象（不要任何 Markdown 解释文字），包含字段：\n' +
          '- "theme": 本片段呼应的核心主旨与底线（20-40字）\n' +
          '- "chapterGoal": 本场核心剧情推进目标（25-50字）\n' +
          '- "forbidden": 本场尚不能提前揭破的悬念或叙事禁区（15-35字，无则留空）\n' +
          '- "characters": 出场角色性格与状态简表（字符串，每人一行：姓名｜性格底线与口癖｜当前处境）\n' +
          '- "foreshadowingNote": 本段呼应/回收或新埋设的关键伏笔一句话（15-40字，无则留空）\n' +
          '- "sceneSummary": 用 60-100 字客观概括本片段发生的关键事实、物品与状态变化（供下一场当前情账本）\n' +
          '- "sceneOutline": 反向提炼出写这段正文所需的剧情细纲与冲突推进指令（80-160字，不要照抄原句）\n' +
          '- "styleNote": 文风特征一句话（15-30字）',
      },
      {
        role: 'user',
        content:
          (bookTheme ? `【作品已知主旨参考】${bookTheme}\n` : '') +
          (styleHint ? `【目标文风参考】${styleHint}\n` : '') +
          (rollingForeshadowing.length > 0
            ? `【前序在手伏笔】${rollingForeshadowing.slice(-4).join('；')}\n`
            : '') +
          (rollingLedger.length > 0
            ? `【前序事件账本】\n${rollingLedger.slice(-4).join('\n')}\n\n`
            : '') +
          `【待反向提炼的小说正文片段（第 ${i + 1} 段）】\n${prose.slice(0, 4500)}`,
      },
    ];

    let rawReply = '';
    if (provider === 'external') {
      if (!externalConfig?.baseUrl || !externalConfig?.model) {
        throw new Error('请填写完整的外部 OpenAI 兼容 API Base URL 与模型名称');
      }
      rawReply = await callExternalOpenAi({
        baseUrl: externalConfig.baseUrl,
        apiKey: externalConfig.apiKey || '',
        model: externalConfig.model,
        messages: extractMessages,
      });
    } else {
      rawReply = await runWorkerCompletion(extractMessages);
    }

    let parsed = null;
    try {
      parsed = JSON.parse(stripJsonFence(rawReply));
    } catch {
      parsed = null;
    }

    const theme = String(parsed?.theme || bookTheme || '保持叙事连贯与人物动机真实').trim();
    const chapterGoal = String(parsed?.chapterGoal || '').trim();
    const forbidden = String(parsed?.forbidden || '').trim();
    const characters = String(parsed?.characters || '').trim();
    const foreshadowingNote = String(parsed?.foreshadowingNote || '').trim();
    const sceneOutline = String(parsed?.sceneOutline || '').trim() || '请延续前文氛围与人物性格推进本场剧情。';
    const sceneSummary = String(parsed?.sceneSummary || '').trim();
    const styleNote = String(parsed?.styleNote || styleHint || '').trim();

    const roadmapLines = [];
    if (chapterGoal) roadmapLines.push(`本章推进目标：${chapterGoal}`);
    if (forbidden) roadmapLines.push(`本章禁区（不得提前揭露或违背）：${forbidden}`);

    const fsLines = [];
    if (foreshadowingNote) fsLines.push(`本场需呼应/推进伏笔：${foreshadowingNote}`);
    if (rollingForeshadowing.length > 0) {
      fsLines.push(`在手未收伏笔池：${rollingForeshadowing.slice(-4).join('；')}`);
    }

    const sysParts = [
      '你是 Edda，一位注重长篇连贯性、人物性格一致性与文学细节的中文小说作家。',
      '写作准则：直接输出高质量小说正文，不要写开场白或结尾总结，不要用 Markdown 标题或列表符号，以自然段落呈现；严格遵守全书主旨、本章禁区与每位角色的性格底线、说话口癖，绝不 OOC。',
      styleNote ? `文风要求：${styleNote}` : '',
      `【全书主旨与不可违背底线】\n${theme}`,
      roadmapLines.length > 0 ? `【本章路线目标与禁区】\n${roadmapLines.join('\n')}` : '',
      characters ? `【角色状态卡】\n${characters}` : '',
      fsLines.length > 0 ? `【伏笔状态机】\n${fsLines.join('\n')}` : '',
      rollingLedger.length > 0 ? `【前序事件账本】\n${rollingLedger.slice(-6).join('\n')}` : '',
    ].filter(Boolean);

    const prevTail = i > 0 ? targetChunks[i - 1].slice(-500) : '';
    const userPrompt =
      (prevTail ? `【上一段末尾衔接】\n${prevTail}\n\n` : '') +
      `【本场剧情细纲与指令】\n${sceneOutline}`;

    synthesized.push({
      messages: [
        { role: 'system', content: sysParts.join('\n\n') },
        { role: 'user', content: userPrompt },
        { role: 'assistant', content: prose },
      ],
    });

    if (sceneSummary) {
      rollingLedger.push(`[片段${i + 1}] ${sceneSummary}`);
    }
    if (foreshadowingNote) {
      rollingForeshadowing.push(foreshadowingNote);
    }
  }

  const finalName = String(outputName || `${datasetRow.name}-记忆对齐SFT`).trim();
  const saved = saveDatasetRecords({
    userId,
    name: finalName,
    filename: `${finalName.replace(/[^\w\u4e00-\u9fa5-]+/g, '_')}.jsonl`,
    format: 'messages',
    records: synthesized,
  });

  onProgress?.({
    stage: 'done',
    current: targetChunks.length,
    total: targetChunks.length,
    completed: synthesized.length,
  });

  return saved;
}
