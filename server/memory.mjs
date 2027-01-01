import { trainingVariants } from '../src/lib/writingFlow.ts';
export { STYLE_REWRITE_SYSTEM_BASE } from '../src/lib/writingFlow.ts';
import { missingQuantities } from '../src/lib/proseQuality.ts';
import { findPlot, getPlot, getImport, rememberPlot } from './plotStore.mjs';
import { createBudget, fitMessages, REWRITE_VERSION, splitNatural } from './sftBudget.mjs';
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { DATASETS_DIR } from './db.mjs';
import { saveDatasetRecords, stripLeadingChapterHeading } from './datasets.mjs';
import { interleaveGeneralReplay } from './replayAnchors.mjs';
import { draftBounds, validDraftReply, useBulkPlots } from './plotPipeline.mjs';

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
      if (!meta?.datasetId || meta.wholeBook) continue;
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

export function stripJsonFence(raw) {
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

const MATH_CONTEXT_PREFIX_RE =
  /(?:区间|范围|坐标|向量|矩阵|张量|点|位置|序列|集合|维度|数组|参数|取值|属于|满足|[=∈≈<>≤≥+\-*/^×÷A-Za-z])$/;

function replaceMarkerCleanly(text, regex, { allowMultiNum = false } = {}) {
  return text.replace(regex, (match, offset, full) => {
    const trimmed = match.trim();
    // Protect math intervals, vectors, and coordinate tuples like [2,5], (1,2,3), （12，34，56）
    const isMultiNumTuple = /[,，、]/.test(trimmed);
    if (isMultiNumTuple) {
      const before = full.slice(Math.max(0, offset - 12), offset).trimEnd();
      if (!allowMultiNum || MATH_CONTEXT_PREFIX_RE.test(before)) {
        return match;
      }
    }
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

function stripInlineFootnoteMarkers(text, { stripCircled = true, allowMultiNum = false } = {}) {
  let out = String(text || '');
  out = replaceMarkerCleanly(out, INLINE_EXPLANATORY_NOTE_RE, { allowMultiNum: true });
  out = replaceMarkerCleanly(out, INLINE_LABELED_FOOTNOTE_RE, { allowMultiNum: true });
  out = replaceMarkerCleanly(out, INLINE_NUMERIC_FOOTNOTE_RE, { allowMultiNum });
  out = replaceMarkerCleanly(out, INLINE_PAREN_NUMERIC_FOOTNOTE_RE, { allowMultiNum });
  if (stripCircled) {
    out = replaceMarkerCleanly(out, INLINE_CIRCLED_FOOTNOTE_RE, { allowMultiNum: true });
  }
  return out;
}

/**
 * Strips footnote/endnote markers ([1], [2], (1), (2), [^1], ［1］, 〔1〕, 【1】, [注1], ①, （注：...）)
 * and standalone footnote definition lines / endnote blocks from novel prose during SFT synthesis,
 * while preserving mathematical intervals/vectors/coordinates like [2,5], (1,2,3), （12，34，56）.
 */
export function stripFootnoteAnnotations(text) {
  const rawLines = String(text || '').replace(/\r\n?/g, '\n').split('\n');
  const hasExplicitFootnoteBlock = rawLines.some((l) => {
    const t = l.trim();
    return Boolean(t && (FOOTNOTE_SECTION_HEADER_RE.test(t) || FOOTNOTE_DEF_LINE_RE.test(t) || PAREN_FOOTNOTE_GLOSS_RE.test(t)));
  });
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
      const cleanedHeading = stripInlineFootnoteMarkers(rest, { allowMultiNum: hasExplicitFootnoteBlock }).trim();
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
      const cleanedHeading = stripInlineFootnoteMarkers(rest, { allowMultiNum: hasExplicitFootnoteBlock }).trim();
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
    const cleanedLine = stripInlineFootnoteMarkers(trimmed, { allowMultiNum: hasExplicitFootnoteBlock }).trim();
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

export function buildDraftExtractionMessages({prose,i,sceneEnd,styleHint='',bookTheme='',bounds}) {
  const range=bounds ? bounds.floor+'～'+bounds.ceiling+' 字' : '原著的 35%～60%';
  return [
    {
      role: 'system',
      content:
        '你是中文小说语料工程专家，正在为「文风迁移微调（压缩剧情逻辑草稿 → 目标作家原著）」构造高质量训练对。\n' +
        '请阅读给定的原著小说片段，完成两件事，并严格只输出一个合法 JSON 对象（不要任何 Markdown 解释文字）：\n' +
        '1. 质量把关：判断该片段是否具有清晰的情节/场景/描写/推演价值且值得用于文风训练。如果全是过场废话、乱码、目录、单纯碎片对话且无文风价值，设 "keep": false。\n' +
        '2. 信息瓶颈压缩去风格改写（plainDraft）：将原著改写并压缩成一份【干瘪、紧凑、平实客观的剧情事实骨架草稿】，刻意拉开与原著的表达差距，防止微调模型学成照抄输入。\n' +
        '   - 篇幅硬要求：plainDraft 字数必须压缩在'+range+' 之间（严禁写成与原著等长！）。\n' +
        '   - 彻底打碎句式（严禁照抄开头与逐句同义替换）：先通读全段，保持事件先后，改用不同句式重述，严禁沿用原著开头十余字或连续照抄任意20字以上片段。\n' +
        '   - 保留戏剧张力与信息边界、删光文学修辞：剥离原著的比喻、意象渲染与作者节奏，但必须清楚写明人物真实意图、谁对谁隐瞒/撒谎、谁知道/不知道什么、否定与条件关系、以及本场核心冲突落点。\n' +
        '   - 直接对话改间接转述：将引号原话改为包含说话人、对象与潜台词意图的间接转述（仅专有名词、关键数字和决定结局的短语可保留），严禁整句照搬原台词。\n' +
        '   - 100% 保留硬事实：全部人名、地名、装备/科技/物理专有名词、精确数值与单位、因果推演链与情节转折顺序必须完整保留，不可遗漏或瞎编。\n' +
        '   - 仅保留本段可见事实。明确最后一个动作及执行者、说话人和各人当时所知，按原时序停笔，不外推后续事件或把推测写成事实。\n' +
        'JSON 字段定义：\n' +
        '{\n' +
        '  "keep": true或false,\n' +
        '  "qualityScore": 1到5的整数（5=极具代表性的高质量场景/推演/描写，3=合格正常情节，1-2=水文/碎片/噪声）,\n' +
        '  "skipReason": "若 keep 为 false 或分数低于 3，简述原因；否则留空",\n' +
        '  "narrativePov": "仅看引号外叙述正文，以「第一人称」「第三人称」或「第二人称」开头",\n' +
        '  "sceneGoal": "仅凭本段概括场景目标与停笔动作，不添加后文",\n' +
        '  "plainDraft": "压缩去风格后的剧情分镜逻辑草稿（字数为'+range+'，若 keep 为 false 可留空）"\n' +
        '}\n' +
        '注意：不要保留或生成任何 [1]、[2]、注： 等脚注标记，不要在 plainDraft 中输出章节标题。',
    },
    {
      role: 'user',
      content:
        (styleHint ? `【目标作家文风参考】${styleHint}\n` : '') +
        (bookTheme ? `【作品主题参考】${bookTheme}\n` : '') +
        (sceneEnd ? "此处为章末，明确停笔动作。\n" : "此处在章中，只写本段，禁止替后文收束。\n") +
        `【原著正文片段（第 ${i + 1} 段，共 ${prose.length} 字；plainDraft 目标约 ${bounds?.target ?? Math.max(80, Math.round(prose.length * 0.45))} 字）】\n${buildProseExcerptForExtraction(prose)}`,
    },
  ];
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

const PUNCT_AND_SPACE_RE =
  /[\s，。！？、；：“”‘’「」『』《》〈〉（）()【】\[\]—…·\-~`.,!?;:'"<>\/\\|_+=@#$%^&*]+/g;

export function measureDraftCopyOverlap(draft, original) {
  const cleanA = String(draft || '').replace(PUNCT_AND_SPACE_RE, '');
  const cleanB = String(original || '').replace(PUNCT_AND_SPACE_RE, '');
  if (cleanA.length < 24 || cleanB.length < 24) {
    return { overlap4: 0, overlap6: 0, prefixMatch: 0, longestMatch: 0, copiedSnippets: [] };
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

  // Leading prefix exact match (catches copying the opening 20-65 chars verbatim even when global 4-gram is low)
  let prefixMatch = 0;
  const prefLim = Math.min(cleanA.length, cleanB.length);
  while (prefixMatch < prefLim && cleanA[prefixMatch] === cleanB[prefixMatch]) {
    prefixMatch += 1;
  }

  // Track longest contiguous copied span anywhere AND up to 3 verbatim 7+ char spans for retry feedback
  let longestMatch = prefixMatch;
  const copiedSnippets = [];
  if (cleanA.length >= 7 && cleanB.length >= 7) {
    const orig7 = new Set();
    for (let i = 0; i <= cleanB.length - 7; i += 1) {
      orig7.add(cleanB.slice(i, i + 7));
    }
    let i = 0;
    while (i <= cleanA.length - 7) {
      if (orig7.has(cleanA.slice(i, i + 7))) {
        let end = i + 7;
        while (end < cleanA.length && cleanB.includes(cleanA.slice(i, end + 1))) {
          end += 1;
        }
        const spanLen = end - i;
        if (spanLen > longestMatch) longestMatch = spanLen;
        if (copiedSnippets.length < 3) {
          copiedSnippets.push(cleanA.slice(i, Math.min(end, i + 18)));
        }
        i = end + 1;
      } else {
        i += 1;
      }
    }
  }

  const tooSimilar = overlap4 > 0.30 || overlap6 > 0.16 || prefixMatch >= 16 || longestMatch >= 20;
  return { overlap4, overlap6, prefixMatch, longestMatch, copiedSnippets, tooSimilar };
}

/**
 * Selects up to `limit` chunks evenly stratified across the entire corpus (opening, middle, climax, ending)
 * in small contiguous windows so narrative diversity and genuine adjacent tails are both preserved.
 */
export function selectStratifiedChunks(chunks, limit) {
  if (!Array.isArray(chunks) || chunks.length <= limit) return chunks || [];
  const winSize = limit >= 40 ? 4 : 2;
  const numWindows = Math.max(1, Math.floor(limit / winSize));
  const pickedIndices = new Set();
  for (let w = 0; w < numWindows; w++) {
    const maxStart = Math.max(0, chunks.length - winSize);
    const start = numWindows === 1 ? 0 : Math.round((w * maxStart) / (numWindows - 1));
    for (let k = 0; k < winSize && pickedIndices.size < limit; k++) {
      if (start + k < chunks.length) pickedIndices.add(start + k);
    }
  }
  for (let i = 0; i < chunks.length && pickedIndices.size < limit; i++) {
    pickedIndices.add(i);
  }
  return [...pickedIndices]
    .sort((a, b) => a - b)
    .slice(0, limit)
    .map((idx) => chunks[idx]);
}

function hashShort(str) {
  return crypto.createHash('sha1').update(String(str || '')).digest('hex').slice(0, 12);
}

function seedFromString(str) {
  const hex = crypto.createHash('sha1').update(String(str || 'edda')).digest('hex').slice(0, 8);
  return parseInt(hex, 16) || 42;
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
export async function synthesizeMemoryAlignedSft(options) {
  const budget = await createBudget(options);
  try {
    return await synthesizeWithBudget({...options,budget});
  } finally {
    budget.close();
  }
}

async function synthesizeWithBudget({
  budget,
  migrate = false,
  repair = false,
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
  wholeBook = false,
  prepareRecords,
  provider = 'worker', // 'editor_api' | 'external' | 'worker'
  externalConfig = null,
  resume = true,
  retainUntilPublished = false,
  onFreshStart,
  signal = null,
  runWorkerCompletion,
  plotWindow=1,
  onProgress,
}) {
  if (!datasetRow?.file_path || !fs.existsSync(datasetRow.file_path)) {
    throw new Error('源数据集文件不存在');
  }
  const migration = migrate ? getImport(datasetRow.id) : null;
  if (migrate && (!migration || datasetRow.format !== 'messages')) throw new Error('请先检查旧数据集的原文和剧情匹配情况');
  if (migrate) { synthMode='style_rewrite'; mixGeneralReplay=false; }
  const effectiveMode = synthMode === 'outline_prose' ? 'outline_prose' : 'style_rewrite';
  const qualityFloor = Math.max(1, Math.min(5, Number(minQualityScore) || 3));

  const lines = fs
    .readFileSync(datasetRow.file_path, 'utf8')
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter(Boolean);

  /** @type {Array<{ text: string, chapterStart: boolean, chapterTitle: string }>} */
  const rawEntries = [];
  for (const line of migrate ? [] : lines) {
    try {
      const obj = JSON.parse(line);
      const txt =
        typeof obj.text === 'string' && obj.text.trim()
          ? obj.text.trim()
          : typeof obj.output === 'string' && obj.output.trim()
            ? obj.output.trim()
            : '';
      if (txt.length >= 60 || obj.bookSpan) {
        rawEntries.push({
          text: txt,
          prepared: Boolean(obj.bookSpan),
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
  /** @type {Array<{ origIndex: number, prose: string, chunkHash: string, chapterStart: boolean, chapterTitle: string }>} */
  const chunks = [];
  let prevRawChunk = '';
  let pendingBoundary = false;
  for (const [sourceIndex,entry] of rawEntries.entries()) {
    const deduped = prevRawChunk && !entry.chapterStart ? stripOverlapPrefix(prevRawChunk, entry.text) : entry.text;
    prevRawChunk = entry.text;

    const { chapterTitle: detectedHeading, body: headingStripped } = stripLeadingChapterHeading(deduped);
    // Reviewed spans have zero overlap and already went through the chapter cleaner.
    // Never strip math/coordinates or lose a gap when a short fragment is CPT-only.
    const cleaned = entry.prepared ? entry.text : stripFootnoteAnnotations(headingStripped || deduped);
    if (cleaned.length < 100) { pendingBoundary = true; continue; }

    const isChapStart = Boolean(pendingBoundary || entry.chapterStart || (!entry.prepared && detectedHeading));
    pendingBoundary = false;
    const chapTitle = entry.chapterTitle || detectedHeading;

    // Input rows are authorial units. Final subdivision depends on the actual encoded pair.
    chunks.push({origIndex:chunks.length, sourceIndex, prose:cleaned, chunkHash:hashShort(cleaned),
      chapterStart:isChapStart, chapterTitle:chapTitle});
  }
  chunks.forEach((c,i) => {
    c.sceneEnd = i === chunks.length-1 || chunks[i+1].chapterStart;
    c.prev = i > 0 && !c.chapterStart ? chunks[i-1].prose.slice(-160) : '';
  });

  if (migration) {
    for (const entry of migration.entries) {
      if (['unmatched','invalid'].includes(entry.status)) continue;
      const original = JSON.parse(lines[entry.index]);
      const plot = getPlot(entry.plotId);
      const prose = original.messages.at(-1).content.trim();
      if (entry.status !== 'replay' && !plot) throw new Error('历史剧情记录缺失，请重新检查');
      const task = ['creative','outline','replay'].includes(entry.status) ? entry.status : null;
      chunks.push({origIndex:entry.index,chunkHash:hashShort(prose),prose,
        sourceId:plot?.source.id,sourceIndex:plot?.source.index,offset:plot?.source.offset,
        sceneEnd:plot?.source.sceneEnd,prev:plot?.source.prev || '',plotId:entry.plotId,
        plotStyle:plot?.fields.styleNote,auxiliary:task?{task,messages:original.messages}:null});
    }
  }
  if (chunks.length === 0) {
    throw new Error('源数据集中没有可用于反向提炼的纯文本正文片段（单段需不少于 100 字）');
  }

  const limit = migrate || wholeBook ? chunks.length : Math.max(1, Math.min(2000, Number(maxSamples) || 100));
  const targetChunks =
    effectiveMode === 'style_rewrite' ? selectStratifiedChunks(chunks, limit) : chunks.slice(0, limit);
  const defaultSuffix = effectiveMode === 'style_rewrite' ? '-StyleRewrite-SFT' : '-Outline-SFT';
  const finalName = String(outputName || `${datasetRow.name}${defaultSuffix}`).trim();

  ensureCkptDir();
  const { jsonlPath, metaPath } = getCkptPaths(datasetRow.id);
  if (!resume) {
    clearSynthCheckpoint(datasetRow.id);
    onFreshStart?.();
  }

  // Restore persisted per-chunk progress ONLY when mode, prompt version, style/theme config, AND chunk hash match
  const splits = [];
  const inputHash = hashShort(lines.join("\n"));
  const synthConfigHash = hashShort(
    JSON.stringify({
      effectiveMode, inputHash, migration:migration?.revision, repair, budget:budget.config, provider, editor:externalConfig?.model, mixGeneralReplay, replayRatio,
      promptVersion: REWRITE_VERSION,
      styleHint: String(styleHint || '').trim(),
      bookTheme: String(bookTheme || '').trim(),
      qualityFloor,
      limit,
    })
  );
  const byIndex = new Map();
  const divide = (index, expectedHash) => {
    const source = targetChunks[index];
    if (!source || source.chunkHash !== expectedHash) return false;
    const pieces = splitNatural(source.prose);
    if (!pieces) return false;
    targetChunks.splice(index,1,...pieces.map((prose,n)=>({
      ...source,prose,plotId:null,chunkHash:hashShort(prose), chapterStart:!n && source.chapterStart,
      offset:(source.offset || 0)+(n?source.prose.lastIndexOf(prose):0),
      prev:n ? pieces[0].slice(-160) : source.prev, sceneEnd:Boolean(n && source.sceneEnd),
    })));
    splits.push({index,hash:expectedHash});
    return true;
  };
  let ckptModeMatches = false;
  if (resume && fs.existsSync(metaPath)) {
    let prevMeta;
    try { prevMeta = JSON.parse(fs.readFileSync(metaPath,'utf8')); } catch { /* discard invalid metadata */ }
    if (prevMeta?.configHash === synthConfigHash && prevMeta?.synthPromptVersion === REWRITE_VERSION) {
      for (const step of prevMeta.splits || []) {
        if (!divide(step.index,step.hash)) throw new Error('断点分段与原文不符，请关闭续传重新提炼');
      }
      ckptModeMatches = true;
    }
  }
  if (!ckptModeMatches && resume) clearSynthCheckpoint(datasetRow.id);
  if (resume && ckptModeMatches && fs.existsSync(jsonlPath)) {
    const rawCkpt = fs.readFileSync(jsonlPath, 'utf8').split(/\r?\n/);
    for (const line of rawCkpt) {
      const trimmed = line.trim();
      if (!trimmed) continue;
      try {
        const entry = JSON.parse(trimmed);
        if (typeof entry.index === 'number' && entry.index >= 0 && entry.index < targetChunks.length) {
          const expectedHash = targetChunks[entry.index]?.chunkHash;
          if (entry.chunkHash !== expectedHash) {
            continue;
          }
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
  let reused = 0, extracted = 0, apiCalls = 0;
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
      reused++;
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
        wholeBook,
        outputName: finalName,
        synthMode: effectiveMode,
        synthPromptVersion: REWRITE_VERSION,
        configHash: synthConfigHash, splits, budget: budget.config,
        totalTarget: targetChunks.length,
        maxSamples: limit,
        completedCount: byIndex.size,
        keptCount,reused,extracted,apiCalls,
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

  const bulk=plotWindow>1 && provider==='worker' && effectiveMode==='style_rewrite' && !migrate &&
    useBulkPlots(targetChunks,(item,i)=>!byIndex.has(i) && !item.auxiliary &&
      !findPlot(item.sourceId||datasetRow.id,item.prose,'rewrite') &&
      !(resume && findPlot(item.sourceId||datasetRow.id,item.prose,'failed_rewrite')));
  const runLlmCall = async (messages, { temperature = 0.25, maxTokens = 2000 } = {}) => {
    if (migrate && !repair) throw new Error('仅复用模式禁止调用编辑脑');
    apiCalls++;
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
    return runWorkerCompletion(messages, { temperature, maxTokens, bulk });
  };

  const cleanField = (val, fallback = '') => stripInlineFootnoteMarkers(String(val || fallback)).trim();

  const skip = (index,skipType,skipReason) => {
    const entry = {index,chunkHash:targetChunks[index].chunkHash,skipped:true,skipType,skipReason};
    fs.appendFileSync(jsonlPath, JSON.stringify(entry)+'\n','utf8');
    byIndex.set(index,entry);
    skippedFailed++;
    writeMeta();
    onProgress?.({stage:'saved_chunk',completed:byIndex.size,current:byIndex.size,total:targetChunks.length,
      keptCount,skippedLowQuality,skippedFailed,reused,extracted,apiCalls});
  };
  const splitOrSkip = (index, reason) => {
    const chunkHash = targetChunks[index].chunkHash;
    if (divide(index,chunkHash)) { writeMeta(); return true; }
    skip(index,'over_budget',reason+'，没有足够长的自然分界，已跳过完整原段');
    return false;
  };

  // Only the independent draft is prepared early. The mutable split list and
  // checkpoint indexes stay in the original serial loop. Keys are chunk objects,
  // not indexes: a split earlier in the list must never retarget a reply.
  async function extractDraft(chunkItem,i) {
      const prose=chunkItem.prose;
      const targetMaxTokens = Math.min(3072, Math.max(1200, Math.round(prose.length * 1.4) + 400));
      let parsed=null, validRewrite=false, lastRejectReason='', previous=0;
      for (let attempt=0;attempt<3;attempt++) {
        signal?.throwIfAborted();
        const bounds=draftBounds(prose.length,previous,attempt,lastRejectReason);
        const messages=buildDraftExtractionMessages({prose,i,sceneEnd:chunkItem.sceneEnd,styleHint,bookTheme,bounds});
        if(attempt) {
          messages[0].content+='\n上次未通过的原因是 '+lastRejectReason+'。'+bounds.hint;
          retries++;
        }
        let rawReply;
        try {
          rawReply=await runLlmCall(messages,{temperature:attempt?0.48:0.35,maxTokens:targetMaxTokens});
        } catch(err) {
          if(signal?.aborted || err.name==='AbortError' || attempt===2)throw err;
          lastRejectReason='提炼请求未完成，重新按原文生成';
          continue;
        }
        try {parsed = JSON.parse(stripJsonFence(rawReply));}
        catch {parsed=null;}
        if(!validDraftReply(parsed)) {
          if(attempt===2)throw Error('提炼接口未返回完整的 JSON 剧情和评分，已保留断点');
          lastRejectReason = '提炼格式不完整，请按要求返回合法 JSON，含剧情和 1 到 5 的整数评分';
          previous=0;
          continue;
        }

        const keepFlag = parsed?.keep !== false;
        const score = Number(parsed?.qualityScore ?? 3);
        if (!keepFlag || (Number.isFinite(score) && score < qualityFloor)) {
          validRewrite = true; // Intentionally filtered out as low-quality
          break;
        }

        const draftText = stripFootnoteAnnotations(cleanField(parsed?.plainDraft));
        previous = draftText.length;
        const lenRatio = draftText.length / Math.max(1, prose.length);
        const maxLenRatio = prose.length < 300 ? 0.74 : 0.68;
        const { overlap4, overlap6, prefixMatch, longestMatch, copiedSnippets } = measureDraftCopyOverlap(draftText, prose);

        if (draftText.length < 60) {
          lastRejectReason = 'plainDraft 为空或过短';
          continue;
        }
        if (lenRatio < 0.28 || lenRatio > maxLenRatio) {
          lastRejectReason = `plainDraft 长度占比 ${Math.round(lenRatio * 100)}% 超出压缩目标（要求 28%–${Math.round(maxLenRatio * 100)}%）`;
          continue;
        }
        if (overlap4 > 0.32 || overlap6 > 0.18 || prefixMatch >= 16 || longestMatch >= 20) {
          const leakHint = copiedSnippets.length > 0 ? `，检测到照抄片段如「${copiedSnippets.join('」「')}」` : '';
          lastRejectReason =
            `plainDraft 与原著逐字雷同过高（4-gram=${Math.round(overlap4 * 100)}%, 6-gram=${Math.round(overlap6 * 100)}%, ` +
            `开头重合=${prefixMatch}字, 最长连续重合=${longestMatch}字${leakHint}）`;
          continue;
        }

        const missing = missingQuantities(prose,draftText);
        const invented = missingQuantities(draftText,prose);
        if (missing.length || invented.length) {
          lastRejectReason = '量值不一致，缺少 ' + missing.join('、') + '，多出 ' + invented.join('、');
          continue;
        }
        parsed._cleanPlainDraft = draftText;
        validRewrite = true;
        break;
      }

      return {validRewrite,parsed,lastRejectReason};
  }
  const ahead=new Map();
  const width=provider==='worker' && !migrate && effectiveMode==='style_rewrite'
    ? Math.min(16,Math.max(1,plotWindow|0)) : 1;
  let retries=0;
  function fillDrafts(index) {
    for(let j=index;j<targetChunks.length && j<index+width;j++) {
      const item=targetChunks[j];
      if(ahead.has(item)||byIndex.has(j)||item.auxiliary)continue;
      const text=item.prose;
      if(j!==index && (text.length>PROSE_EXTRACT_MAX_CHARS || findPlot(datasetRow.id,text,'rewrite') ||
        (resume && findPlot(datasetRow.id,text,'failed_rewrite')) ||
        splitNatural(text)?.some(piece=>findPlot(datasetRow.id,piece,'rewrite'))))continue;
      const task=async()=>{
        if(j!==index) {
          const check=await budget.measure([{role:'user',content:'续写'},{role:'assistant',content:text}]);
          if(check.tokens>budget.config.cutoffLen)return null;
        }
        return extractDraft(item,j);
      };
      ahead.set(item,task().catch(error=>({error})));
    }
  }

  try {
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
    const source = {id:chunkItem.sourceId || datasetRow.id,index:chunkItem.sourceIndex ?? chunkItem.origIndex,
      offset:chunkItem.offset || 0,prev:chunkItem.prev,sceneEnd:chunkItem.sceneEnd,prose};
    const origin = {datasetId:datasetRow.id,index:chunkItem.origIndex,provider,model:externalConfig?.model || ''};
    if (chunkItem.auxiliary) {
      const {task,messages} = chunkItem.auxiliary;
      const variants = [messages];
      const marker = task==='creative'?'【叙事人称】':task==='outline'?'【叙事人称要求】':'';
      const at = marker ? messages.at(-2).content.indexOf(marker) : -1;
      if (at>0) variants.push([...messages.slice(0,-2),{role:'user',content:messages.at(-2).content.slice(at)},messages.at(-1)]);
      const record=await fitMessages(budget,variants,{task,plotId:chunkItem.plotId});
      if (record.overflow) { skip(i,'over_budget',task+' 独立任务超限，保留原样本供复核'); continue; }
      const entry={index:i,chunkHash:chunkItem.chunkHash,record};
      fs.appendFileSync(jsonlPath,JSON.stringify(entry)+'\n','utf8');
      byIndex.set(i,entry);
      keptCount++; reused++;
      writeMeta();
      onProgress?.({stage:'saved_chunk',completed:byIndex.size,current:byIndex.size,total:targetChunks.length,
        keptCount,skippedLowQuality,skippedFailed,reused,extracted,apiCalls});
      continue;
    }
    const task = effectiveMode==='style_rewrite'?'rewrite':'outline';
    const linked = getPlot(chunkItem.plotId);
    const cached = linked?.kind===task ? linked : findPlot(source.id,prose,task);
    // A previous small-budget job may already cover the full source with independently
    // extracted children. Reuse those boundaries if no whole-scene plot exists.
    if (!cached && task==='rewrite') {
      const pieces=splitNatural(prose);
      if (pieces && pieces.some(piece=>findPlot(source.id,piece,task))) {
        if (divide(i,chunkItem.chunkHash)) { writeMeta(); i--; continue; }
      }
    }
    if (!cached && migrate && !repair) {
      skip(i,'needs_repair',linked?.origin.reason || '拆分后需单独提炼');
      continue;
    }
    if (!cached && resume) {
      const failed = findPlot(source.id,prose,'failed_'+task);
      if (failed) {skip(i,'failed_validation',failed.fields.reason);continue;}
    }
    if (prose.length > PROSE_EXTRACT_MAX_CHARS) {
      if (splitOrSkip(i,'原段超过编辑脑提炼窗口')) i--;
      continue;
    }
    // Avoid asking the editor for an unusable full draft when the answer alone exceeds the budget.
    const minimum = await budget.measure([{role:'user',content:'续写'},{role:'assistant',content:prose}]);
    if (minimum.tokens > budget.config.cutoffLen) {
      if (splitOrSkip(i,'仅正文与最短模板已有 '+minimum.tokens+' tokens，超过 '+budget.config.cutoffLen)) i--;
      continue;
    }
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
      let result;
      if(cached)result={parsed:{...cached.fields,_cleanPlainDraft:cached.fields.plainDraft},validRewrite:true};
      else {
        fillDrafts(i);
        result=await ahead.get(chunkItem);
        ahead.delete(chunkItem);
        if (signal?.aborted || result?.error?.name==='AbortError') {
          writeMeta();
          return {paused:true,completedCount:byIndex.size,totalTarget:targetChunks.length};
        }
        if(result?.error) {writeMeta();throw result.error;}
        if(!result)throw Error('提炼片段与预检预算不一致，已保留断点');
      }
      const {parsed,validRewrite,lastRejectReason}=result;
      if (!validRewrite || !parsed) {
        rememberPlot(source,'failed_rewrite',{reason:lastRejectReason || '提炼质检失败'},origin);
        const skipEntry = {
          index: i, chunkHash: chunkItem.chunkHash,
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

      const plotId = cached?.id || rememberPlot(source,'rewrite',{
        ...parsed,plainDraft:parsed._cleanPlainDraft || '',_cleanPlainDraft:undefined,
        styleNote:cleanField(styleHint || chunkItem.plotStyle),sceneGoal:cleanField(parsed.sceneGoal),
      },origin);
      if (cached) reused++; else extracted++;
      const keepFlag = parsed.keep !== false;
      const score = Number(parsed.qualityScore ?? 3);
      if (!keepFlag || (Number.isFinite(score) && score < qualityFloor)) {
        const skipEntry = {
          index: i, chunkHash: chunkItem.chunkHash,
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
      const targetChars = prose.replace(/\s+/gu,'').length;
      const sceneEnd = Boolean(chunkItem.sceneEnd);
      const tail = chunkItem.prev?.trim() || '';
      const variants = trainingVariants({plainDraft:parsed._cleanPlainDraft,prevStyledTail:tail,
        narrativePov,styleNote:cleanField(styleHint || chunkItem.plotStyle || cached?.fields.styleNote),targetChars,sceneEnd},prose);
      const record = await fitMessages(budget,variants,{task:'rewrite',plotId,sceneEnd,targetChars});
      if (record.overflow) {
        if (splitOrSkip(i,record.overflow+' tokens 超过 '+budget.config.cutoffLen)) i--;
        continue;
      }
      const ckptEntry = { index: i, chunkHash: chunkItem.chunkHash, record, qualityScore: score };
      fs.appendFileSync(jsonlPath, JSON.stringify(ckptEntry) + '\n', 'utf8');
      byIndex.set(i, ckptEntry);
      keptCount += 1;
      writeMeta();

      onProgress?.({
        stage: 'saved_chunk',
        current: byIndex.size,
        total: targetChunks.length,
        completed: byIndex.size,
        keptCount,reused,extracted,apiCalls,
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

    let parsed = cached?.fields || null;
    for (let attempt = 0; !cached && attempt < 3; attempt++) {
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
        index: i, chunkHash: chunkItem.chunkHash,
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
        index: i, chunkHash: chunkItem.chunkHash,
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

    const variants = [userPrompt,userPrompt.slice(userPrompt.indexOf('【叙事人称要求】'))].map(content=>[
      {role:'system',content:sysParts.join('\n\n')},{role:'user',content},{role:'assistant',content:prose},
    ]);
    const plotId = cached?.id || rememberPlot(source,'outline',parsed,origin);
    if (cached) reused++; else extracted++;
    const record = await fitMessages(budget,variants,{task:'outline',plotId});
    if (record.overflow) {
      if (splitOrSkip(i,record.overflow+' tokens 超过 '+budget.config.cutoffLen)) i--;
      continue;
    }
    const ckptEntry = { index: i, chunkHash:chunkItem.chunkHash, record, sceneSummary, foreshadowingNote, qualityScore: score };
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

  } finally {
    await Promise.allSettled(ahead.values());
  }
  const orderedRecords = [...byIndex.keys()]
    .sort((a, b) => a - b)
    .slice(0, targetChunks.length)
    .map((idx) => byIndex.get(idx))
    .filter((entry) => entry && !entry.skipped && entry.record)
    .map((entry) => entry.record);

  const budgetSkips = [...byIndex.values()].filter(e=>e.skipType==='over_budget');
  if (orderedRecords.length === 0) {
    clearSynthCheckpoint(datasetRow.id);
    throw new Error('没有通过校验的样本。' + (budgetSkips[0]?.skipReason || [...byIndex.values()][0]?.skipReason || '请检查原文和提炼质量'));
  }

  let finalRecords = orderedRecords;
  let mixedReplayCount = 0;
  if (mixGeneralReplay && replayRatio > 0) {
    // Keep the contiguous tail 10% purely novel records so validation split never leaks replay anchors
    const reserveValTail = orderedRecords.length >= 10 ? Math.max(1, Math.round(orderedRecords.length * 0.1)) : 0;
    const trainRegion = reserveValTail > 0 ? orderedRecords.slice(0, orderedRecords.length - reserveValTail) : orderedRecords;
    const valTail = reserveValTail > 0 ? orderedRecords.slice(orderedRecords.length - reserveValTail) : [];
    const mixed = interleaveGeneralReplay(trainRegion, {
      ratio: Math.min(0.35, Math.max(0, Number(replayRatio) || 0.2)),
      seed: seedFromString(datasetRow.id),
    });
    finalRecords = [...mixed.records, ...valTail];
    mixedReplayCount = mixed.mixedReplayCount;
  }

  const complete = [];
  let skippedReplay = 0;
  for (const row of finalRecords) {
    if (row.sftBudget) { complete.push(row); continue; }
    const replay = await fitMessages(budget,[row.messages],{task:'replay'});
    if (replay.overflow) { skippedReplay++; mixedReplayCount--; }
    else complete.push(replay);
  }
  finalRecords = prepareRecords ? prepareRecords(complete) : complete;
  const saved = saveDatasetRecords({
    userId,
    name: finalName,
    filename: `${finalName.replace(/[^\w\u4e00-\u9fa5-]+/g, '_')}.jsonl`,
    format: 'messages',
    records: finalRecords,
  });

  if (!retainUntilPublished) clearSynthCheckpoint(datasetRow.id);

  const synthStats = {
    retries,
    synthMode: effectiveMode,
    totalProcessed: targetChunks.length,
    reused,extracted,apiCalls,unmatched:migration?.summary.unmatched || 0,invalid:migration?.summary.invalid || 0,
    needsRepair:[...byIndex.values()].filter(e=>e.skipType==='needs_repair').length,
    failures:[...byIndex.values()].filter(e=>e.skipped).slice(0,30).map(e=>({index:e.index,reason:e.skipReason})),
    budget: budget.config, splitCount:splits.length, overBudget:budgetSkips.length, skippedReplay,
    maxTokens:Math.max(...finalRecords.map(r=>r.sftBudget.tokens)),
    budgetErrors:budgetSkips.slice(0,20).map(e=>({index:e.index,reason:e.skipReason})),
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
