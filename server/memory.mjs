import fs from 'node:fs';
import path from 'node:path';
import { DATASETS_DIR } from './db.mjs';
import { saveDatasetRecords, stripLeadingChapterHeading } from './datasets.mjs';
import { interleaveGeneralReplay } from './replayAnchors.mjs';

const SYNTH_CKPT_DIR = path.join(DATASETS_DIR, '.synth_checkpoints');

function ensureCkptDir() {
  fs.mkdirSync(SYNTH_CKPT_DIR, { recursive: true });
}

function getCkptPaths(datasetId) {
  const safe = String(datasetId || '').replace(/[^a-zA-Z0-9_-]/g, '_');
  return {
    jsonlPath: path.join(SYNTH_CKPT_DIR, `${safe}.ckpt.jsonl`),
    metaPath: path.join(SYNTH_CKPT_DIR, `${safe}.meta.json`),
  };
}

export function listSynthCheckpoints() {
  ensureCkptDir();
  const out = {};
  for (const name of fs.readdirSync(SYNTH_CKPT_DIR)) {
    if (!name.endsWith('.meta.json')) continue;
    const metaPath = path.join(SYNTH_CKPT_DIR, name);
    try {
      const meta = JSON.parse(fs.readFileSync(metaPath, 'utf8'));
      if (!meta?.datasetId) continue;
      const { jsonlPath } = getCkptPaths(meta.datasetId);
      if (!fs.existsSync(jsonlPath)) continue;
      const lines = fs
        .readFileSync(jsonlPath, 'utf8')
        .split(/\r?\n/)
        .filter((l) => l.trim().length > 0);
      if (lines.length === 0) continue;
      out[meta.datasetId] = {
        datasetId: meta.datasetId,
        datasetName: meta.datasetName || '',
        outputName: meta.outputName || '',
        completedCount: lines.length,
        totalTarget: Number(meta.totalTarget || lines.length),
        maxSamples: Number(meta.maxSamples || meta.totalTarget || lines.length),
        updatedAt: Number(meta.updatedAt || Date.now()),
      };
    } catch {
      // ignore corrupted meta
    }
  }
  return out;
}

export function clearSynthCheckpoint(datasetId) {
  const { jsonlPath, metaPath } = getCkptPaths(datasetId);
  try {
    if (fs.existsSync(jsonlPath)) fs.unlinkSync(jsonlPath);
  } catch {
    // ignore
  }
  try {
    if (fs.existsSync(metaPath)) fs.unlinkSync(metaPath);
  } catch {
    // ignore
  }
}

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

export async function callExternalOpenAi({
  baseUrl,
  apiKey,
  model,
  messages,
  temperature = 0.3,
  maxTokens = 1200,
  signal,
}) {
  const endpoint = `${String(baseUrl || '').replace(/\/+$/, '')}/chat/completions`;
  let lastErr = null;

  for (let attempt = 0; attempt < 3; attempt++) {
    if (signal?.aborted) {
      const err = new Error('请求已取消');
      err.name = 'AbortError';
      throw err;
    }

    const timeoutCtrl = new AbortController();
    const timer = setTimeout(() => timeoutCtrl.abort(), 90_000);
    const onOuterAbort = () => timeoutCtrl.abort();
    signal?.addEventListener('abort', onOuterAbort, { once: true });

    try {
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
        signal: timeoutCtrl.signal,
      });
      const data = await res.json().catch(() => ({}));
      if (res.ok) {
        return String(data?.choices?.[0]?.message?.content || '').trim();
      }
      const msg = data?.error?.message || data?.error || `外部 API 请求失败 (HTTP ${res.status})`;
      // Only retry transient 429/5xx
      if ((res.status === 429 || res.status >= 500) && attempt < 2) {
        lastErr = new Error(msg);
        await new Promise((r) => setTimeout(r, 1500 * (attempt + 1)));
        continue;
      }
      throw new Error(msg);
    } catch (err) {
      if (signal?.aborted) {
        const abortErr = new Error('请求已取消');
        abortErr.name = 'AbortError';
        throw abortErr;
      }
      lastErr = err;
      if (attempt < 2) {
        await new Promise((r) => setTimeout(r, 1500 * (attempt + 1)));
        continue;
      }
      throw err;
    } finally {
      clearTimeout(timer);
      signal?.removeEventListener('abort', onOuterAbort);
    }
  }
  throw lastErr || new Error('外部 API 请求失败');
}

function stripOverlapPrefix(prevText, curText) {
  if (!prevText || !curText) return curText;
  const maxK = Math.min(prevText.length, curText.length, 1000);
  for (let k = maxK; k >= 12; k--) {
    if (curText.startsWith(prevText.slice(-k))) {
      return curText.slice(k).replace(/^[\r\n\s]+/, '');
    }
  }
  return curText;
}

const FOOTNOTE_SECTION_HEADER_RE =
  /^(?:[【\[［〔（(]\s*)?(?:注\s*释|脚\s*注|尾\s*注|原\s*注|译\s*注|译\s*者\s*注|编\s*者\s*注|校\s*注)(?:\s*[】\]］〕）)])?\s*[:：]?\s*$/;

const FOOTNOTE_DEF_LINE_RE =
  /^(?:(?:\[|［|〔|【)\s*(?:\^|(?:(?:原|译者?|编者?|校者?|作者?)?注(?:释)?\s*))?[1-9]\d{0,2}\s*(?:\]|］|〕|】)|[（(]\s*(?:原|译者?|编者?|校者?|作者?)?注(?:释)?\s*[1-9]\d{0,2}\s*[）)]|(?:原|译者?|编者?|校者?|作者?)?注(?:释)?\s*(?:[1-9]\d{0,2}\s*)?[:：]|(?:脚|尾)注\s*(?:[1-9]\d{0,2}\s*)?[:：])/;

const FOOTNOTE_NUMBERED_ITEM_RE = /^[1-9]\d{0,2}\s*[.．、)）]\s*/;

const CHAPTER_HEADING_PREFIX_RE =
  /^第[零一二三四五六七八九十百千万两0-9]{1,8}[章节回卷部集篇]/;

// Matches inline footnote markers like [1], [2], [1,2], [1-3], [^1], ［1］, 〔1〕, 【1】.
// Caps numbers at 1-3 digits (1-999) so years like [2016] and zero-indexed code like [0] stay intact.
const SINGLE_NUMERIC_FOOTNOTE =
  '(?:\\[\\s*\\^?[1-9]\\d{0,2}(?:\\s*[,，、\\-–—~]\\s*[1-9]\\d{0,2}){0,5}\\s*\\](?!\\()|［\\s*[1-9]\\d{0,2}(?:\\s*[,，、\\-–—~]\\s*[1-9]\\d{0,2}){0,5}\\s*］|〔\\s*[1-9]\\d{0,2}(?:\\s*[,，、\\-–—~]\\s*[1-9]\\d{0,2}){0,5}\\s*〕|【\\s*[1-9]\\d{0,2}(?:\\s*[,，、\\-–—~]\\s*[1-9]\\d{0,2}){0,5}\\s*】)';

const INLINE_NUMERIC_FOOTNOTE_RE = new RegExp(
  `[ \\t]*${SINGLE_NUMERIC_FOOTNOTE}(?:[ \\t]*${SINGLE_NUMERIC_FOOTNOTE})*[ \\t]*`,
  'g'
);

// Matches inline labeled footnote markers like [注1], 【注2】, （注1）, (译注), [原注]
const INLINE_LABELED_FOOTNOTE_RE =
  /[ \t]*(?:\[\s*(?:原|译者?|编者?|校者?|作者?)?注(?:释)?(?:\s*[1-9]\d{0,2})?\s*\]|［\s*(?:原|译者?|编者?|校者?|作者?)?注(?:释)?(?:\s*[1-9]\d{0,2})?\s*］|〔\s*(?:原|译者?|编者?|校者?|作者?)?注(?:释)?(?:\s*[1-9]\d{0,2})?\s*〕|【\s*(?:原|译者?|编者?|校者?|作者?)?注(?:释)?(?:\s*[1-9]\d{0,2})?\s*】|[（(]\s*(?:原|译者?|编者?|校者?|作者?)?注(?:释)?(?:\s*[1-9]\d{0,2})?\s*[）)])[ \t]*/g;

// Matches inline explanatory notes like （注：...）, [译者注：...], 【原注：...】
const INLINE_EXPLANATORY_NOTE_RE =
  /[ \t]*(?:\[\s*(?:(?:原|译者?|编者?|校者?|作者?)?注(?:释)?\s*(?:[1-9]\d{0,2}\s*)?|(?:脚|尾)注\s*(?:[1-9]\d{0,2}\s*)?)[:：][^\[\]\n]{1,500}\]|［\s*(?:(?:原|译者?|编者?|校者?|作者?)?注(?:释)?\s*(?:[1-9]\d{0,2}\s*)?|(?:脚|尾)注\s*(?:[1-9]\d{0,2}\s*)?)[:：][^［］\n]{1,500}］|〔\s*(?:(?:原|译者?|编者?|校者?|作者?)?注(?:释)?\s*(?:[1-9]\d{0,2}\s*)?|(?:脚|尾)注\s*(?:[1-9]\d{0,2}\s*)?)[:：][^〔〕\n]{1,500}〕|【\s*(?:(?:原|译者?|编者?|校者?|作者?)?注(?:释)?\s*(?:[1-9]\d{0,2}\s*)?|(?:脚|尾)注\s*(?:[1-9]\d{0,2}\s*)?)[:：][^【】\n]{1,500}】|[（(]\s*(?:(?:原|译者?|编者?|校者?|作者?)?注(?:释)?\s*(?:[1-9]\d{0,2}\s*)?|(?:脚|尾)注\s*(?:[1-9]\d{0,2}\s*)?)[:：](?:[^（()）\n]|（[^（）\n]{0,80}）|\([^()\n]{0,80}\)){1,500}[）)])[ \t]*/g;

// Matches inline circled footnote digits ①-⑳ directly attached to prose/punctuation
const INLINE_CIRCLED_FOOTNOTE_RE =
  /(?<=[\u4e00-\u9fa5。！？；：，”’」』）》〉\)a-zA-Z0-9])[ \t]*[\u2460-\u2473]+[ \t]*/g;

// Matches inline half-width/full-width parenthesized numeric footnote markers like (1), (2), (1,2), (1-3), （1）
// attached to Chinese prose or closing punctuation, while preserving years (2016), (0), f(1), and 第(1)条 / 图(1).
const SINGLE_PAREN_NUMERIC_FOOTNOTE =
  '(?:\\(\\s*[1-9]\\d{0,2}(?:\\s*[,，、\\-–—~]\\s*[1-9]\\d{0,2}){0,5}\\s*\\)|（\\s*[1-9]\\d{0,2}(?:\\s*[,，、\\-–—~]\\s*[1-9]\\d{0,2}){0,5}\\s*）)';

const INLINE_PAREN_NUMERIC_FOOTNOTE_RE = new RegExp(
  `(?<=[\\u4e00-\\u9fa5。！？；：，”’」』）》〉…—\\]"'])(?<![第式图表节条项款])[ \\t]*${SINGLE_PAREN_NUMERIC_FOOTNOTE}(?:[ \\t]*${SINGLE_PAREN_NUMERIC_FOOTNOTE})*[ \\t]*`,
  'g'
);

const PAREN_NUMERIC_DEF_START_RE = /^(?:\(\s*[1-9]\d{0,2}\s*\)|（\s*[1-9]\d{0,2}\s*）)\s*/;

const PAREN_FOOTNOTE_GLOSS_RE =
  /^(?:\(\s*[1-9]\d{0,2}\s*\)|（\s*[1-9]\d{0,2}\s*）)\s*(?:(?:原|译者?|编者?|校者?|作者?)?注|[^。！？\n]{1,22}[:：]|(?:指|意为|即|系|日语|日文|英语|英文|法语|德语|古称|又称|参见|见第|出自)|.*(?:——|--|—)\s*(?:原|译者?|编者?|校者?|作者?)?注\s*$)/;

function replaceMarkerCleanly(text, regex) {
  return text.replace(regex, (match, offset, full) => {
    const prev = offset > 0 ? full[offset - 1] : '';
    const next = offset + match.length < full.length ? full[offset + match.length] : '';
    const hasLeadSpace = /^[ \t]/.test(match);
    const hasTrailSpace = /[ \t]$/.test(match);
    const prevWord = /[A-Za-z0-9]/.test(prev);
    const nextWord = /[A-Za-z0-9]/.test(next);
    const prevCjk = /[\u4e00-\u9fa5]/.test(prev);
    const nextCjk = /[\u4e00-\u9fa5]/.test(next);

    if (prevWord && nextWord && (hasLeadSpace || hasTrailSpace)) return ' ';
    if (((prevWord && nextCjk) || (prevCjk && nextWord)) && hasLeadSpace && hasTrailSpace) return ' ';
    return '';
  });
}

function stripInlineFootnoteMarkers(text, { stripCircled = true } = {}) {
  let out = String(text || '');
  out = replaceMarkerCleanly(out, INLINE_EXPLANATORY_NOTE_RE);
  out = replaceMarkerCleanly(out, INLINE_LABELED_FOOTNOTE_RE);
  out = replaceMarkerCleanly(out, INLINE_NUMERIC_FOOTNOTE_RE);
  out = replaceMarkerCleanly(out, INLINE_PAREN_NUMERIC_FOOTNOTE_RE);
  if (stripCircled) {
    out = replaceMarkerCleanly(out, INLINE_CIRCLED_FOOTNOTE_RE);
  }
  return out;
}

/**
 * Strips footnote/endnote markers ([1], [2], (1), (2), [^1], ［1］, 〔1〕, 【1】, [注1], ①, （注：...）)
 * and standalone footnote definition lines / endnote blocks from novel prose during SFT synthesis.
 */
export function stripFootnoteAnnotations(text) {
  const rawLines = String(text || '').replace(/\r\n?/g, '\n').split('\n');
  const hasInlineCircled = rawLines.some((l) => {
    const t = l.trim();
    if (!t || /^[\u2460-\u2473]/.test(t)) return false;
    INLINE_CIRCLED_FOOTNOTE_RE.lastIndex = 0;
    return INLINE_CIRCLED_FOOTNOTE_RE.test(t);
  });
  const hasInlineParenNumeric = rawLines.some((l) => {
    const t = l.trim();
    if (!t || PAREN_NUMERIC_DEF_START_RE.test(t)) return false;
    INLINE_PAREN_NUMERIC_FOOTNOTE_RE.lastIndex = 0;
    return INLINE_PAREN_NUMERIC_FOOTNOTE_RE.test(t);
  });

  const kept = [];
  let inFootnoteSection = false;

  for (const rawLine of rawLines) {
    const trimmed = rawLine.trim();
    if (!trimmed) {
      continue;
    }

    if (FOOTNOTE_SECTION_HEADER_RE.test(trimmed)) {
      inFootnoteSection = true;
      continue;
    }

    const defMatch = trimmed.match(FOOTNOTE_DEF_LINE_RE);
    if (defMatch) {
      const rest = trimmed.slice(defMatch[0].length).trim();
      if (!CHAPTER_HEADING_PREFIX_RE.test(rest)) {
        continue;
      }
      const cleanedHeading = stripInlineFootnoteMarkers(rest).trim();
      if (cleanedHeading) {
        inFootnoteSection = false;
        kept.push(cleanedHeading);
      }
      continue;
    }

    if (
      PAREN_NUMERIC_DEF_START_RE.test(trimmed) &&
      (inFootnoteSection || hasInlineParenNumeric || PAREN_FOOTNOTE_GLOSS_RE.test(trimmed))
    ) {
      const rest = trimmed.replace(PAREN_NUMERIC_DEF_START_RE, '').trim();
      if (!CHAPTER_HEADING_PREFIX_RE.test(rest)) {
        continue;
      }
      const cleanedHeading = stripInlineFootnoteMarkers(rest).trim();
      if (cleanedHeading) {
        inFootnoteSection = false;
        kept.push(cleanedHeading);
      }
      continue;
    }

    if (/^[\u2460-\u2473]/.test(trimmed) && (inFootnoteSection || hasInlineCircled)) {
      continue;
    }

    if (inFootnoteSection && FOOTNOTE_NUMBERED_ITEM_RE.test(trimmed)) {
      continue;
    }

    inFootnoteSection = false;
    const cleanedLine = stripInlineFootnoteMarkers(trimmed).trim();
    if (cleanedLine) {
      kept.push(cleanedLine);
    }
  }

  // Always separate kept prose paragraphs with double newlines (\n\n) so SFT targets preserve clean paragraphing.
  return kept.join('\n\n').trim();
}

function extractCleanTailForPrompt(text, maxChars = 500) {
  const s = String(text || '').trim();
  if (!s || s.length <= maxChars) return s;
  const startIdx = s.length - maxChars;
  const slice = s.slice(startIdx);
  // If we already landed right at a paragraph boundary, keep as-is
  if (s[startIdx - 1] === '\n') return slice.trim();
  // Prefer starting at the first full paragraph inside the tail window
  const nlIdx = slice.indexOf('\n');
  if (nlIdx !== -1 && slice.length - nlIdx >= 120) {
    return slice.slice(nlIdx + 1).trim();
  }
  // Otherwise snap to the next complete sentence boundary
  const m = slice.match(/[。！？!?…][”’」』）)]*/);
  if (m && m.index !== undefined && slice.length - (m.index + m[0].length) >= 60) {
    return slice.slice(m.index + m[0].length).trim();
  }
  return slice.trim();
}

const PROSE_EXTRACT_MAX_CHARS = 12000;
const PROSE_EXTRACT_HEAD_CHARS = 9000;
const PROSE_EXTRACT_TAIL_CHARS = 3000;

export function buildProseExcerptForExtraction(prose) {
  const text = String(prose || '');
  if (text.length <= PROSE_EXTRACT_MAX_CHARS) return text;
  const omitted = text.length - PROSE_EXTRACT_HEAD_CHARS - PROSE_EXTRACT_TAIL_CHARS;
  return (
    `${text.slice(0, PROSE_EXTRACT_HEAD_CHARS)}\n\n` +
    `……（中段省略 ${omitted} 字）……\n\n` +
    `${text.slice(-PROSE_EXTRACT_TAIL_CHARS)}`
  );
}

function stripDialogueForPovDetection(text) {
  return String(text || '')
    .replace(/“[^”\n]*”|「[^」\n]*」|『[^』\n]*』|"[^"\n]*"/g, '')
    .replace(/[“「『"][^\n]*$/gm, '')
    .replace(/^[^\n“「『”」』]*[”」』]/gm, '');
}

export function detectNarrativePovFallback(prose) {
  const narration = stripDialogueForPovDetection(prose);
  const compactLen = narration.replace(/\s+/g, '').length;
  if (compactLen < 60) return '第三人称';

  const firstPersonHits = (narration.match(/我/g) || []).length;
  if (firstPersonHits >= 3 && (firstPersonHits * 100) / compactLen >= 0.45) {
    return '第一人称';
  }

  const secondPersonHits = (narration.match(/你/g) || []).length;
  if (secondPersonHits >= 4 && (secondPersonHits * 100) / compactLen >= 0.8) {
    return '第二人称';
  }

  return '第三人称';
}

export function normalizeNarrativePov(rawPov, prose) {
  const cleaned = stripInlineFootnoteMarkers(String(rawPov || '')).trim();
  if (cleaned) {
    if (/(?:第一人称|第三人称|第二人称)/.test(cleaned)) {
      return cleaned.slice(0, 60);
    }
    if (/(?:第一视角|1st|我视角)/i.test(cleaned)) return '第一人称';
    if (/(?:第二视角|2nd)/i.test(cleaned)) return '第二人称';
    if (/(?:第三视角|3rd|限知视角|全知视角|上帝视角)/i.test(cleaned)) return '第三人称';
  }
  return detectNarrativePovFallback(prose);
}

export const STYLE_REWRITE_SYSTEM_BASE =
  '你是资深中文小说文风精修作家。请将给定的「压缩剧情逻辑草稿」展开并改写为目标文风的完整小说正文。\n' +
  '改写铁律：\n' +
  '1. 100% 忠实保留草稿中的全部人物、事件顺序、因果逻辑、数字参数与科学/设定推演步骤，绝不增删关键剧情，不篡改人设，不提前剧透。\n' +
  '2. 严禁逐字照搬草稿原句！必须彻底重组句式与叙事节奏，补足贴合目标文风的现场画面、动作细节、冷峻质感与自然对话（将草稿中的间接转述还原为贴合人物性格的现场对白），成稿篇幅通常为草稿的 1.6～2.4 倍。\n' +
  '3. 直接输出改写后的小说正文，不要写标题、开场白或解释，自然段落之间用空行分隔，严禁重复情节或复读句子。';

export function buildStyleRewriteSystemPrompt({ narrativePov = '第三人称', styleNote = '' } = {}) {
  const cleanStyle = String(styleNote || '').trim();
  return [
    STYLE_REWRITE_SYSTEM_BASE,
    `叙事人称锁定：${narrativePov}`,
    cleanStyle ? `目标文风：${cleanStyle}` : '',
  ]
    .filter(Boolean)
    .join('\n\n');
}

export function buildStyleRewriteUserPrompt({ plainDraft, prevStyledTail = '', narrativePov = '第三人称' } = {}) {
  const parts = [];
  if (prevStyledTail) {
    parts.push(`【上一段已定稿末尾（仅用于衔接语气与节奏，严禁复述或照抄）】\n${prevStyledTail}`);
  }
  parts.push(`【叙事人称】${narrativePov}`);
  parts.push(`【待文风改写的剧情逻辑初稿】\n${String(plainDraft || '').trim()}`);
  return parts.join('\n\n');
}

function splitOverlongChunkForRewrite(text, targetChars = 950, maxChars = 1350) {
  const clean = String(text || '').trim();
  if (clean.length <= maxChars) return [clean];
  const paras = clean.split(/\n+/).map((p) => p.trim()).filter(Boolean);
  const out = [];
  let buf = '';
  for (const p of paras) {
    if (buf && buf.length + p.length + 2 > targetChars) {
      out.push(buf.trim());
      buf = p;
    } else {
      buf = buf ? `${buf}\n\n${p}` : p;
    }
  }
  if (buf.trim()) {
    if (out.length > 0 && buf.trim().length < 220 && out[out.length - 1].length + buf.trim().length + 2 <= maxChars) {
      out[out.length - 1] = `${out[out.length - 1]}\n\n${buf.trim()}`;
    } else if (buf.trim().length >= 80) {
      out.push(buf.trim());
    }
  }
  return out.length > 0 ? out : [clean];
}

const PUNCT_AND_SPACE_RE =
  /[\s，。！？、；：“”‘’「」『』《》〈〉（）()【】\[\]—…·\-~`.,!?;:'"<>\/\\|_+=@#$%^&*]+/g;

export function measureDraftCopyOverlap(draft, original) {
  const cleanA = String(draft || '').replace(PUNCT_AND_SPACE_RE, '');
  const cleanB = String(original || '').replace(PUNCT_AND_SPACE_RE, '');
  if (cleanA.length < 24 || cleanB.length < 24) {
    return { overlap4: 0, overlap6: 0, copiedSnippets: [] };
  }

  const calcNgramOverlap = (n) => {
    if (cleanA.length < n || cleanB.length < n) return 0;
    const origSet = new Set();
    for (let i = 0; i <= cleanB.length - n; i += 1) {
      origSet.add(cleanB.slice(i, i + n));
    }
    let hits = 0;
    const total = cleanA.length - n + 1;
    for (let i = 0; i <= cleanA.length - n; i += 1) {
      if (origSet.has(cleanA.slice(i, i + n))) hits += 1;
    }
    return total > 0 ? hits / total : 0;
  };

  const overlap4 = calcNgramOverlap(4);
  const overlap6 = calcNgramOverlap(6);

  // Collect up to 3 verbatim copied 7+ char spans so retry feedback names exact leaks
  const copiedSnippets = [];
  if (cleanA.length >= 7 && cleanB.length >= 7) {
    const orig7 = new Set();
    for (let i = 0; i <= cleanB.length - 7; i += 1) {
      orig7.add(cleanB.slice(i, i + 7));
    }
    let i = 0;
    while (i <= cleanA.length - 7 && copiedSnippets.length < 3) {
      if (orig7.has(cleanA.slice(i, i + 7))) {
        let end = i + 7;
        while (end < cleanA.length && cleanB.includes(cleanA.slice(i, end + 1))) {
          end += 1;
        }
        copiedSnippets.push(cleanA.slice(i, Math.min(end, i + 18)));
        i = end + 1;
      } else {
        i += 1;
      }
    }
  }

  return { overlap4, overlap6, copiedSnippets };
}

/**
 * Reverse-engineers raw novel text_cpt chunks into high-fidelity SFT messages pairs:
 * - synthMode = 'style_rewrite' (Scheme A, default): DeepSeek filters filler/noise chunks,
 *   de-stylizes each 600-1200 char scene into a plain neutral logic draft (1:1 plot & causal parity),
 *   and builds (plainDraft -> authentic novel prose) pairs with strict JSON retry & quality gates.
 * - synthMode = 'outline_prose' (Scheme B, legacy fixed): Reverse-outlines with fixed bookTheme
 *   priority, chapter-boundary resets, foreshadowing dedup, and strict JSON validation (no silent fallback).
 * Supports per-chunk disk persistence, checkpoint resume, and optional general Chinese replay mixing.
 */
export async function synthesizeMemoryAlignedSft({
  datasetRow,
  userId,
  outputName,
  bookTheme = '',
  styleHint = '',
  synthMode = 'style_rewrite', // 'style_rewrite' | 'outline_prose'
  minQualityScore = 3,
  mixGeneralReplay = true,
  replayRatio = 0.2,
  maxSamples = 100,
  provider = 'worker', // 'editor_api' | 'external' | 'worker'
  externalConfig = null,
  resume = true,
  signal = null,
  runWorkerCompletion,
  onProgress,
}) {
  if (!datasetRow?.file_path || !fs.existsSync(datasetRow.file_path)) {
    throw new Error('源数据集文件不存在');
  }
  const effectiveMode = synthMode === 'outline_prose' ? 'outline_prose' : 'style_rewrite';
  const qualityFloor = Math.max(1, Math.min(5, Number(minQualityScore) || 3));

  const lines = fs
    .readFileSync(datasetRow.file_path, 'utf8')
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter(Boolean);

  /** @type {Array<{ text: string, chapterStart: boolean, chapterTitle: string }>} */
  const rawEntries = [];
  for (const line of lines) {
    try {
      const obj = JSON.parse(line);
      const txt =
        typeof obj.text === 'string' && obj.text.trim()
          ? obj.text.trim()
          : typeof obj.output === 'string' && obj.output.trim()
            ? obj.output.trim()
            : '';
      if (txt.length >= 60) {
        rawEntries.push({
          text: txt,
          chapterStart: Boolean(obj.chapterStart),
          chapterTitle: String(obj.chapterTitle || '').trim(),
        });
      }
    } catch {
      // skip malformed line
    }
  }

  // Strip sliding-window overlap prefixes, leading chapter headings ("第一章..."), and footnotes,
  // and sub-split overlong chunks cleanly in style_rewrite mode so user only needs to upload raw .txt.
  /** @type {Array<{ prose: string, chapterStart: boolean, chapterTitle: string }>} */
  const chunks = [];
  let prevRawChunk = '';
  for (const entry of rawEntries) {
    const deduped = prevRawChunk ? stripOverlapPrefix(prevRawChunk, entry.text) : entry.text;
    prevRawChunk = entry.text;

    const { chapterTitle: detectedHeading, body: headingStripped } = stripLeadingChapterHeading(deduped);
    const cleaned = stripFootnoteAnnotations(headingStripped || deduped);
    if (cleaned.length < 100) continue;

    const isChapStart = Boolean(entry.chapterStart || detectedHeading);
    const chapTitle = entry.chapterTitle || detectedHeading;

    if (effectiveMode === 'style_rewrite') {
      const subParts = splitOverlongChunkForRewrite(cleaned, 950, 1350);
      subParts.forEach((sub, idx) => {
        if (sub.length >= 100) {
          chunks.push({
            prose: sub,
            chapterStart: isChapStart && idx === 0,
            chapterTitle: chapTitle,
          });
        }
      });
    } else {
      chunks.push({
        prose: cleaned,
        chapterStart: isChapStart,
        chapterTitle: chapTitle,
      });
    }
  }

  if (chunks.length === 0) {
    throw new Error('源数据集中没有可用于反向提炼的纯文本正文片段（单段需不少于 100 字）');
  }

  const limit = Math.max(1, Math.min(2000, Number(maxSamples) || 100));
  const targetChunks = chunks.slice(0, limit);
  const defaultSuffix = effectiveMode === 'style_rewrite' ? '-StyleRewrite-SFT' : '-Outline-SFT';
  const finalName = String(outputName || `${datasetRow.name}${defaultSuffix}`).trim();

  ensureCkptDir();
  const { jsonlPath, metaPath } = getCkptPaths(datasetRow.id);
  if (!resume) {
    clearSynthCheckpoint(datasetRow.id);
  }

  // Restore any persisted per-chunk progress from disk (invalidate automatically if synthMode or prompt version changed)
  const STYLE_REWRITE_PROMPT_VERSION = 2;
  const byIndex = new Map();
  let ckptModeMatches = true;
  if (resume && fs.existsSync(metaPath)) {
    try {
      const prevMeta = JSON.parse(fs.readFileSync(metaPath, 'utf8'));
      if (
        (prevMeta?.synthMode && prevMeta.synthMode !== effectiveMode) ||
        (effectiveMode === 'style_rewrite' && prevMeta?.synthPromptVersion !== STYLE_REWRITE_PROMPT_VERSION)
      ) {
        ckptModeMatches = false;
        clearSynthCheckpoint(datasetRow.id);
      }
    } catch {
      // ignore corrupted meta
    }
  }

  if (resume && ckptModeMatches && fs.existsSync(jsonlPath)) {
    const rawCkpt = fs.readFileSync(jsonlPath, 'utf8').split(/\r?\n/);
    for (const line of rawCkpt) {
      const trimmed = line.trim();
      if (!trimmed) continue;
      try {
        const entry = JSON.parse(trimmed);
        if (typeof entry.index === 'number' && entry.index >= 0 && entry.index < targetChunks.length) {
          if (entry.record || entry.skipped) {
            byIndex.set(entry.index, entry);
          }
        }
      } catch {
        // ignore truncated tail line if process died mid-write
      }
    }
  }

  const rollingLedger = [];
  const rollingForeshadowing = [];
  const seenForeshadowKeys = new Set();
  const pushForeshadowUnique = (note) => {
    const clean = String(note || '').trim();
    if (!clean || clean.length < 6) return;
    const key = clean.slice(0, 14).toLowerCase();
    if (seenForeshadowKeys.has(key)) return;
    seenForeshadowKeys.add(key);
    rollingForeshadowing.push(clean);
    if (rollingForeshadowing.length > 8) rollingForeshadowing.shift();
  };

  let keptCount = 0;
  let skippedLowQuality = 0;
  let skippedFailed = 0;

  const sortedDone = [...byIndex.keys()].sort((a, b) => a - b);
  for (const idx of sortedDone) {
    const entry = byIndex.get(idx);
    if (entry.skipped) {
      if (entry.skipType === 'low_quality') skippedLowQuality += 1;
      else skippedFailed += 1;
    } else if (entry.record) {
      keptCount += 1;
    }
    if (effectiveMode === 'outline_prose') {
      if (targetChunks[idx]?.chapterStart) {
        rollingLedger.length = 0;
      }
      if (entry.sceneSummary) rollingLedger.push(`[片段${idx + 1}] ${entry.sceneSummary}`);
      if (entry.foreshadowingNote) pushForeshadowUnique(entry.foreshadowingNote);
    }
  }

  const writeMeta = () => {
    fs.writeFileSync(
      metaPath,
      JSON.stringify({
        datasetId: datasetRow.id,
        datasetName: datasetRow.name,
        outputName: finalName,
        synthMode: effectiveMode,
        synthPromptVersion: effectiveMode === 'style_rewrite' ? STYLE_REWRITE_PROMPT_VERSION : 1,
        totalTarget: targetChunks.length,
        maxSamples: limit,
        completedCount: byIndex.size,
        keptCount,
        skippedLowQuality,
        skippedFailed,
        updatedAt: Date.now(),
        userId,
      }),
      'utf8'
    );
  };

  if (byIndex.size > 0) {
    writeMeta();
    onProgress?.({
      stage: 'resumed',
      current: byIndex.size,
      total: targetChunks.length,
      completed: byIndex.size,
      keptCount,
      skippedLowQuality,
      skippedFailed,
      resumedFrom: byIndex.size,
    });
  }

  const runLlmCall = async (messages, { temperature = 0.25, maxTokens = 2000 } = {}) => {
    if (provider === 'external' || provider === 'editor_api') {
      if (!externalConfig?.baseUrl || !externalConfig?.model) {
        throw new Error('请先在「节点与权限」配置强模型编辑脑 API（如 DeepSeek），或手动填写外部 API 参数');
      }
      return callExternalOpenAi({
        baseUrl: externalConfig.baseUrl,
        apiKey: externalConfig.apiKey || '',
        model: externalConfig.model,
        messages,
        temperature,
        maxTokens,
        signal,
      });
    }
    return runWorkerCompletion(messages, { temperature, maxTokens });
  };

  const cleanField = (val, fallback = '') => stripInlineFootnoteMarkers(String(val || fallback)).trim();

  for (let i = 0; i < targetChunks.length; i++) {
    if (byIndex.has(i)) continue;
    if (signal?.aborted) {
      writeMeta();
      return {
        paused: true,
        completedCount: byIndex.size,
        totalTarget: targetChunks.length,
      };
    }

    const chunkItem = targetChunks[i];
    const prose = chunkItem.prose;
    onProgress?.({
      stage: 'running',
      current: byIndex.size + 1,
      total: targetChunks.length,
      completed: byIndex.size,
      keptCount,
      skippedLowQuality,
      skippedFailed,
    });

    if (effectiveMode === 'style_rewrite') {
      const targetMaxTokens = Math.min(3072, Math.max(1200, Math.round(prose.length * 1.4) + 400));
      const extractMessages = [
        {
          role: 'system',
          content:
            '你是中文小说语料工程专家，正在为「文风迁移微调（压缩剧情逻辑草稿 → 目标作家原著）」构造高质量训练对。\n' +
            '请阅读给定的原著小说片段，完成两件事，并严格只输出一个合法 JSON 对象（不要任何 Markdown 解释文字）：\n' +
            '1. 质量把关：判断该片段是否具有清晰的情节/场景/描写/推演价值且值得用于文风训练。如果全是过场废话、乱码、目录、单纯碎片对话且无文风价值，设 "keep": false。\n' +
            '2. 信息瓶颈压缩去风格改写（plainDraft）：将原著改写并压缩成一份【干瘪、紧凑、平实客观的剧情事实骨架草稿】，刻意拉开与原著的表达差距，防止微调模型学成照抄输入。\n' +
            '   - 篇幅硬要求：plainDraft 字数必须压缩在原著的 35%～60% 之间（严禁写成与原著等长！）。\n' +
            '   - 彻底打碎句式（严禁逐句同义替换）：先通读全段，再按事件因果顺序用自己的平直白话重述，严禁沿用原句语序或连续照抄原著词句。\n' +
            '   - 删光修辞与意象：把原著里的比喻、环境渲染、镜头质感与作者特色节奏全部剥离，只写客观事实结果（例如「象一只凶猛的鳄鱼」「如同一道栅栏」一律改为「直升机俯冲扫射雪地」）。\n' +
            '   - 直接对话改间接转述：原著中带引号的人物原话必须改成简洁的间接转述（例如「中尉命令林云立刻躺倒在车轮旁装死，并提醒她睁眼更逼真」），严禁整句照搬原台词。\n' +
            '   - 100% 保留硬事实：全部人名、地名、装备/科技/物理专有名词、关键数字、因果推演链与情节转折顺序必须完整保留，不可遗漏或瞎编。\n' +
            'JSON 字段定义：\n' +
            '{\n' +
            '  "keep": true或false,\n' +
            '  "qualityScore": 1到5的整数（5=极具代表性的高质量场景/推演/描写，3=合格正常情节，1-2=水文/碎片/噪声）,\n' +
            '  "skipReason": "若 keep 为 false 或分数低于 3，简述原因；否则留空",\n' +
            '  "narrativePov": "仅看引号外叙述正文，以「第一人称」「第三人称」或「第二人称」开头",\n' +
            '  "styleNote": "用15-30字精准概括这段原著最突出的文风与节奏特征",\n' +
            '  "plainDraft": "压缩去风格后的剧情事实逻辑草稿（字数为原著的 35%～60%，若 keep 为 false 可留空）"\n' +
            '}\n' +
            '注意：不要保留或生成任何 [1]、[2]、注： 等脚注标记，不要在 plainDraft 中输出章节标题。',
        },
        {
          role: 'user',
          content:
            (styleHint ? `【目标作家文风参考】${styleHint}\n` : '') +
            (bookTheme ? `【作品主题参考】${bookTheme}\n` : '') +
            `【原著正文片段（第 ${i + 1} 段，共 ${prose.length} 字；plainDraft 目标约 ${Math.max(80, Math.round(prose.length * 0.45))} 字）】\n${buildProseExcerptForExtraction(prose)}`,
        },
      ];

      let parsed = null;
      let validRewrite = false;
      let lastRejectReason = '';

      for (let attempt = 0; attempt < 3; attempt++) {
        let rawReply = '';
        try {
          const retryMessages =
            attempt === 0
              ? extractMessages
              : [
                  ...extractMessages,
                  {
                    role: 'user',
                    content:
                      `上一次输出未通过质检（原因：${lastRejectReason}）。` +
                      `请严格输出合法 JSON：必须彻底打碎原著句式、删去比喻修辞、将直接引语改为间接转述，且 plainDraft 字数严格压缩在原著的 35%–60% 之间（约 ${Math.max(80, Math.round(prose.length * 0.45))} 字），4字重合率必须低于 35%！`,
                  },
                ];
          rawReply = await runLlmCall(retryMessages, {
            temperature: attempt === 0 ? 0.35 : 0.48,
            maxTokens: targetMaxTokens,
          });
        } catch (err) {
          if (err?.name === 'AbortError' || signal?.aborted) {
            writeMeta();
            return {
              paused: true,
              completedCount: byIndex.size,
              totalTarget: targetChunks.length,
            };
          }
          if (attempt === 2) {
            writeMeta();
            throw err;
          }
          continue;
        }

        try {
          parsed = JSON.parse(stripJsonFence(rawReply));
        } catch {
          parsed = null;
          lastRejectReason = 'JSON 格式无效或被截断';
          continue;
        }

        const keepFlag = parsed?.keep !== false;
        const score = Number(parsed?.qualityScore ?? 3);
        if (!keepFlag || (Number.isFinite(score) && score < qualityFloor)) {
          validRewrite = true; // Intentionally filtered out as low-quality
          break;
        }

        const draftText = stripFootnoteAnnotations(cleanField(parsed?.plainDraft));
        const lenRatio = draftText.length / Math.max(1, prose.length);
        const maxLenRatio = prose.length < 300 ? 0.78 : 0.72;
        const { overlap4, overlap6, copiedSnippets } = measureDraftCopyOverlap(draftText, prose);

        if (draftText.length < 60) {
          lastRejectReason = 'plainDraft 为空或过短';
          continue;
        }
        if (lenRatio < 0.24 || lenRatio > maxLenRatio) {
          lastRejectReason = `plainDraft 长度占比 ${Math.round(lenRatio * 100)}% 超出压缩目标（要求 30%–65%）`;
          continue;
        }
        if (overlap4 > 0.32 || overlap6 > 0.18) {
          const leakHint = copiedSnippets.length > 0 ? `，检测到照抄片段如「${copiedSnippets.join('」「')}」` : '';
          lastRejectReason = `plainDraft 与原著逐字雷同过高（4-gram=${Math.round(overlap4 * 100)}%, 6-gram=${Math.round(overlap6 * 100)}%${leakHint}）`;
          continue;
        }

        parsed._cleanPlainDraft = draftText;
        validRewrite = true;
        break;
      }

      if (!validRewrite || !parsed) {
        const skipEntry = {
          index: i,
          skipped: true,
          skipType: 'failed_validation',
          skipReason: lastRejectReason || '反推质检失败已跳过',
        };
        fs.appendFileSync(jsonlPath, JSON.stringify(skipEntry) + '\n', 'utf8');
        byIndex.set(i, skipEntry);
        skippedFailed += 1;
        writeMeta();
        onProgress?.({
          stage: 'saved_chunk',
          current: byIndex.size,
          total: targetChunks.length,
          completed: byIndex.size,
          keptCount,
          skippedLowQuality,
          skippedFailed,
        });
        continue;
      }

      const keepFlag = parsed.keep !== false;
      const score = Number(parsed.qualityScore ?? 3);
      if (!keepFlag || (Number.isFinite(score) && score < qualityFloor)) {
        const skipEntry = {
          index: i,
          skipped: true,
          skipType: 'low_quality',
          qualityScore: score,
          skipReason: cleanField(parsed.skipReason) || `质量分 ${score} < ${qualityFloor}`,
        };
        fs.appendFileSync(jsonlPath, JSON.stringify(skipEntry) + '\n', 'utf8');
        byIndex.set(i, skipEntry);
        skippedLowQuality += 1;
        writeMeta();
        onProgress?.({
          stage: 'saved_chunk',
          current: byIndex.size,
          total: targetChunks.length,
          completed: byIndex.size,
          keptCount,
          skippedLowQuality,
          skippedFailed,
        });
        continue;
      }

      const narrativePov = normalizeNarrativePov(parsed.narrativePov, prose);
      // Conditioning dropout (~15%): when user specifies a styleHint (e.g. "刘慈欣硬科幻"), keep it
      // verbatim on ~85% of samples for precise trigger/multi-style switching, and omit it on ~15%
      // so leaving style blank at inference also preserves the trained voice. When styleHint is empty,
      // stay purely unconditional (never inject noisy per-chunk LLM-guessed style sentences).
      const explicitStyle = cleanField(styleHint);
      const dropStyleCondition = explicitStyle && keptCount % 7 === 6;
      const sampleStyleTag = explicitStyle && !dropStyleCondition ? explicitStyle : '';
      const plainDraft = parsed._cleanPlainDraft;

      // Only pass previous styled tail when consecutive inside the same chapter (never across chapter jumps!)
      // Drop tail on ~25% of samples so standalone rewrites (first scene / probe) stay equally strong.
      const prevStyledTail =
        i > 0 && !chunkItem.chapterStart && keptCount % 4 !== 0
          ? extractCleanTailForPrompt(targetChunks[i - 1].prose, 160)
          : '';

      const record = {
        messages: [
          { role: 'system', content: buildStyleRewriteSystemPrompt({ narrativePov, styleNote: sampleStyleTag }) },
          { role: 'user', content: buildStyleRewriteUserPrompt({ plainDraft, prevStyledTail, narrativePov }) },
          { role: 'assistant', content: prose },
        ],
      };

      const ckptEntry = { index: i, record, qualityScore: score };
      fs.appendFileSync(jsonlPath, JSON.stringify(ckptEntry) + '\n', 'utf8');
      byIndex.set(i, ckptEntry);
      keptCount += 1;
      writeMeta();

      onProgress?.({
        stage: 'saved_chunk',
        current: byIndex.size,
        total: targetChunks.length,
        completed: byIndex.size,
        keptCount,
        skippedLowQuality,
        skippedFailed,
      });
      continue;
    }

    // ───────── Scheme B: outline_prose (Fixed: bookTheme priority, chapter reset, strict JSON retry) ─────────
    if (chunkItem.chapterStart) {
      rollingLedger.length = 0;
    }

    const extractMessages = [
      {
        role: 'system',
        content:
          '你是资深中文长篇小说编辑。请阅读给定小说片段，严格输出一个合法 JSON 对象（不要任何 Markdown 解释文字），包含字段：\n' +
          '- "keep": true或false（若为纯废话、噪声或碎片则设 false）\n' +
          '- "qualityScore": 1到5整数\n' +
          '- "narrativePov": 判断正文叙述人称（仅看引号外叙述正文），必须以「第一人称」「第三人称」或「第二人称」开头\n' +
          '- "theme": 本片段呼应的核心主旨与底线（20-40字）\n' +
          '- "chapterGoal": 本场核心剧情推进目标（25-50字）\n' +
          '- "forbidden": 本场尚不能提前揭破的悬念或叙事禁区（15-35字，无则留空）\n' +
          '- "characters": 出场角色性格与状态简表（字符串，每人一行：姓名｜性格底线与口癖｜当前处境）\n' +
          '- "foreshadowingNote": 本段呼应/回收或新埋设的关键伏笔一句话（15-40字，无则留空）\n' +
          '- "sceneSummary": 用 60-100 字客观概括本片段发生的关键事实、物品与状态变化\n' +
          '- "sceneOutline": 反向提炼出写这段正文所需的剧情细纲与冲突推进指令（100-220字，不要照抄原句）\n' +
          '- "styleNote": 文风特征一句话（15-30字）\n' +
          '注意：所有输出字段中均不要保留或生成 [1]、[2]、注： 等脚注或引用标记。',
      },
      {
        role: 'user',
        content:
          (bookTheme ? `【作品已知主旨（必须保留）】${bookTheme}\n` : '') +
          (styleHint ? `【目标文风参考】${styleHint}\n` : '') +
          (rollingForeshadowing.length > 0
            ? `【前序在手伏笔】${rollingForeshadowing.slice(-4).join('；')}\n`
            : '') +
          (rollingLedger.length > 0
            ? `【本章前序事件账本】\n${rollingLedger.slice(-4).join('\n')}\n\n`
            : '') +
          `【待反向提炼的小说正文片段（第 ${i + 1} 段，全文共 ${prose.length} 字）】\n${buildProseExcerptForExtraction(prose)}`,
      },
    ];

    let parsed = null;
    for (let attempt = 0; attempt < 3; attempt++) {
      let rawReply = '';
      try {
        rawReply = await runLlmCall(extractMessages, { temperature: 0.25, maxTokens: 2000 });
      } catch (err) {
        if (err?.name === 'AbortError' || signal?.aborted) {
          writeMeta();
          return {
            paused: true,
            completedCount: byIndex.size,
            totalTarget: targetChunks.length,
          };
        }
        if (attempt === 2) {
          writeMeta();
          throw err;
        }
        continue;
      }
      try {
        const obj = JSON.parse(stripJsonFence(rawReply));
        if (obj && typeof obj === 'object' && (obj.keep === false || String(obj.sceneOutline || '').trim().length >= 25)) {
          parsed = obj;
          break;
        }
      } catch {
        // retry on invalid/truncated JSON instead of silent garbage fallback
      }
    }

    if (!parsed) {
      const skipEntry = {
        index: i,
        skipped: true,
        skipType: 'failed_validation',
        skipReason: 'JSON 解析或细纲校验失败已跳过（避免污染训练集）',
      };
      fs.appendFileSync(jsonlPath, JSON.stringify(skipEntry) + '\n', 'utf8');
      byIndex.set(i, skipEntry);
      skippedFailed += 1;
      writeMeta();
      continue;
    }

    const score = Number(parsed.qualityScore ?? 3);
    if (parsed.keep === false || (Number.isFinite(score) && score < qualityFloor)) {
      const skipEntry = {
        index: i,
        skipped: true,
        skipType: 'low_quality',
        qualityScore: score,
        skipReason: `质量分 ${score} < ${qualityFloor}`,
      };
      fs.appendFileSync(jsonlPath, JSON.stringify(skipEntry) + '\n', 'utf8');
      byIndex.set(i, skipEntry);
      skippedLowQuality += 1;
      writeMeta();
      continue;
    }

    const narrativePov = normalizeNarrativePov(parsed.narrativePov, prose);
    // Prioritize user-supplied bookTheme so global theme is never overwritten by per-chunk guesses
    const theme = cleanField(bookTheme || parsed.theme || '保持叙事连贯与人物动机真实');
    const chapterGoal = cleanField(parsed.chapterGoal);
    const forbidden = cleanField(parsed.forbidden);
    const characters = cleanField(parsed.characters);
    const foreshadowingNote = cleanField(parsed.foreshadowingNote);
    const sceneOutline = cleanField(parsed.sceneOutline);
    const sceneSummary = cleanField(parsed.sceneSummary);
    const explicitStyle = cleanField(styleHint);
    const dropStyleCondition = explicitStyle && keptCount % 7 === 6;
    const sampleStyleTag = explicitStyle && !dropStyleCondition ? explicitStyle : '';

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
      '写作准则：直接输出高质量小说正文，不要写开场白或结尾总结，不要用 Markdown 标题或列表符号，以自然段落呈现、段落之间用空行清晰分段；严禁复述提示词或照抄上文衔接内容，严格遵守指定叙事人称、全书主旨、本章禁区与每位角色的性格底线、说话口癖，绝不擅自切换人称或 OOC。',
      `叙事人称与视角：${narrativePov}`,
      sampleStyleTag ? `目标文风：${sampleStyleTag}` : '',
      `【全书主旨与不可违背底线】\n${theme}`,
      roadmapLines.length > 0 ? `【本章路线目标与禁区】\n${roadmapLines.join('\n')}` : '',
      characters ? `【角色状态卡】\n${characters}` : '',
      fsLines.length > 0 ? `【伏笔状态机】\n${fsLines.join('\n')}` : '',
      rollingLedger.length > 0 ? `【前序事件账本】\n${rollingLedger.slice(-5).join('\n')}` : '',
    ].filter(Boolean);

    // Do NOT bleed previous chapter's tail across a chapter jump
    const prevTail =
      i > 0 && !chunkItem.chapterStart ? extractCleanTailForPrompt(targetChunks[i - 1].prose, 420) : '';
    const userPrompt =
      (prevTail ? `【上一段末尾衔接】\n${prevTail}\n\n` : '') +
      `【叙事人称要求】${narrativePov}\n\n` +
      `【本场剧情细纲与指令】\n${sceneOutline}`;

    const record = {
      messages: [
        { role: 'system', content: sysParts.join('\n\n') },
        { role: 'user', content: userPrompt },
        { role: 'assistant', content: prose },
      ],
    };

    const ckptEntry = { index: i, record, sceneSummary, foreshadowingNote, qualityScore: score };
    fs.appendFileSync(jsonlPath, JSON.stringify(ckptEntry) + '\n', 'utf8');
    byIndex.set(i, ckptEntry);
    keptCount += 1;
    writeMeta();

    if (sceneSummary) rollingLedger.push(`[片段${i + 1}] ${sceneSummary}`);
    if (foreshadowingNote) pushForeshadowUnique(foreshadowingNote);

    onProgress?.({
      stage: 'saved_chunk',
      current: byIndex.size,
      total: targetChunks.length,
      completed: byIndex.size,
      keptCount,
      skippedLowQuality,
      skippedFailed,
    });
  }

  const orderedRecords = [...byIndex.keys()]
    .sort((a, b) => a - b)
    .slice(0, targetChunks.length)
    .map((idx) => byIndex.get(idx))
    .filter((entry) => entry && !entry.skipped && entry.record)
    .map((entry) => entry.record);

  if (orderedRecords.length === 0) {
    clearSynthCheckpoint(datasetRow.id);
    throw new Error('所有片段均未通过质量或格式校验，请检查源文本内容或调低质量阈值后重试。');
  }

  let finalRecords = orderedRecords;
  let mixedReplayCount = 0;
  if (mixGeneralReplay && replayRatio > 0) {
    const mixed = interleaveGeneralReplay(orderedRecords, {
      ratio: Math.min(0.35, Math.max(0, Number(replayRatio) || 0.2)),
    });
    finalRecords = mixed.records;
    mixedReplayCount = mixed.mixedReplayCount;
  }

  const saved = saveDatasetRecords({
    userId,
    name: finalName,
    filename: `${finalName.replace(/[^\w\u4e00-\u9fa5-]+/g, '_')}.jsonl`,
    format: 'messages',
    records: finalRecords,
  });

  clearSynthCheckpoint(datasetRow.id);

  const synthStats = {
    synthMode: effectiveMode,
    totalProcessed: targetChunks.length,
    keptNovelSamples: orderedRecords.length,
    skippedLowQuality,
    skippedFailed,
    mixedReplayCount,
    totalSaved: finalRecords.length,
  };

  onProgress?.({
    stage: 'done',
    current: targetChunks.length,
    total: targetChunks.length,
    completed: orderedRecords.length,
    keptCount: orderedRecords.length,
    skippedLowQuality,
    skippedFailed,
    mixedReplayCount,
  });

  return { paused: false, saved, synthStats };
}
