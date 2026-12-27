import fs from 'node:fs';
import path from 'node:path';
import { DATASETS_DIR } from './db.mjs';
import { saveDatasetRecords } from './datasets.mjs';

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
  if (stripCircled) {
    out = replaceMarkerCleanly(out, INLINE_CIRCLED_FOOTNOTE_RE);
  }
  return out;
}

/**
 * Strips footnote/endnote markers ([1], [2], [^1], ［1］, 〔1〕, 【1】, [注1], ①, （注：...）)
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

/**
 * Reverse-engineers raw novel text_cpt chunks into memory-aligned SFT messages pairs
 * matching Edda's 10-chapter writing prompt structure, with per-chunk disk persistence
 * and automatic checkpoint resume across restarts or disconnects.
 */
export async function synthesizeMemoryAlignedSft({
  datasetRow,
  userId,
  outputName,
  bookTheme = '',
  styleHint = '',
  maxSamples = 50,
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
  const lines = fs
    .readFileSync(datasetRow.file_path, 'utf8')
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter(Boolean);

  const rawChunks = [];
  for (const line of lines) {
    try {
      const obj = JSON.parse(line);
      const txt =
        typeof obj.text === 'string' && obj.text.trim()
          ? obj.text.trim()
          : typeof obj.output === 'string' && obj.output.trim()
            ? obj.output.trim()
            : '';
      if (txt.length >= 60) rawChunks.push(txt);
    } catch {
      // skip malformed line
    }
  }

  // Strip sliding-window overlap prefixes inherited from CPT chunking and clean
  // footnote/endnote annotations ([1], [2], 注释行等) so neither prompts nor assistant targets carry them.
  const chunks = [];
  let prevRawChunk = '';
  for (const raw of rawChunks) {
    const deduped = prevRawChunk ? stripOverlapPrefix(prevRawChunk, raw) : raw;
    prevRawChunk = raw;
    const cleaned = stripFootnoteAnnotations(deduped);
    if (cleaned.length >= 60) {
      chunks.push(cleaned);
    }
  }

  if (chunks.length === 0) {
    throw new Error('源数据集中没有可用于反向提炼的纯文本正文片段');
  }

  const limit = Math.max(1, Math.min(500, Number(maxSamples) || 50));
  const targetChunks = chunks.slice(0, limit);
  const finalName = String(outputName || `${datasetRow.name}-SFT`).trim();

  ensureCkptDir();
  const { jsonlPath, metaPath } = getCkptPaths(datasetRow.id);
  if (!resume) {
    clearSynthCheckpoint(datasetRow.id);
  }

  // Restore any persisted per-chunk progress from disk
  const byIndex = new Map();
  if (resume && fs.existsSync(jsonlPath)) {
    const rawCkpt = fs.readFileSync(jsonlPath, 'utf8').split(/\r?\n/);
    for (const line of rawCkpt) {
      const trimmed = line.trim();
      if (!trimmed) continue;
      try {
        const entry = JSON.parse(trimmed);
        if (typeof entry.index === 'number' && entry.index >= 0 && entry.index < targetChunks.length && entry.record) {
          byIndex.set(entry.index, entry);
        }
      } catch {
        // ignore truncated tail line if process died mid-write
      }
    }
  }

  const rollingLedger = [];
  const rollingForeshadowing = [];
  const sortedDone = [...byIndex.keys()].sort((a, b) => a - b);
  for (const idx of sortedDone) {
    const entry = byIndex.get(idx);
    if (entry.sceneSummary) rollingLedger.push(`[片段${idx + 1}] ${entry.sceneSummary}`);
    if (entry.foreshadowingNote) rollingForeshadowing.push(entry.foreshadowingNote);
  }

  const writeMeta = () => {
    fs.writeFileSync(
      metaPath,
      JSON.stringify({
        datasetId: datasetRow.id,
        datasetName: datasetRow.name,
        outputName: finalName,
        totalTarget: targetChunks.length,
        maxSamples: limit,
        completedCount: byIndex.size,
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
      resumedFrom: byIndex.size,
    });
  }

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

    const prose = targetChunks[i];
    onProgress?.({
      stage: 'running',
      current: byIndex.size + 1,
      total: targetChunks.length,
      completed: byIndex.size,
    });

    const extractMessages = [
      {
        role: 'system',
        content:
          '你是资深中文长篇小说编辑。请阅读给定小说片段，严格输出一个合法 JSON 对象（不要任何 Markdown 解释文字），包含字段：\n' +
          '- "narrativePov": 判断正文叙述人称（仅看引号外叙述正文，不要受人物对话里的“我/你”干扰），必须以「第一人称」「第三人称」或「第二人称」开头，可附简短视角说明（如「第一人称（“我”为值班工程师）」「第三人称（限知视角，围绕周明远）」或直接写「第三人称」）\n' +
          '- "theme": 本片段呼应的核心主旨与底线（20-40字）\n' +
          '- "chapterGoal": 本场核心剧情推进目标（25-50字）\n' +
          '- "forbidden": 本场尚不能提前揭破的悬念或叙事禁区（15-35字，无则留空）\n' +
          '- "characters": 出场角色性格与状态简表（字符串，每人一行：姓名｜性格底线与口癖｜当前处境）\n' +
          '- "foreshadowingNote": 本段呼应/回收或新埋设的关键伏笔一句话（15-40字，无则留空）\n' +
          '- "sceneSummary": 用 60-100 字客观概括本片段发生的关键事实、物品与状态变化（供下一场当前情账本）\n' +
          '- "sceneOutline": 反向提炼出写这段正文所需的剧情细纲与冲突推进指令（100-220字，覆盖本段从开头到结尾的主要情节点，不要照抄原句）\n' +
          '- "styleNote": 文风特征一句话（15-30字）\n' +
          '注意：所有输出字段中均不要保留或生成 [1]、[2]、注： 等脚注或引用标记。',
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
          `【待反向提炼的小说正文片段（第 ${i + 1} 段，全文共 ${prose.length} 字）】\n${buildProseExcerptForExtraction(prose)}`,
      },
    ];

    let rawReply = '';
    try {
      if (provider === 'external' || provider === 'editor_api') {
        if (!externalConfig?.baseUrl || !externalConfig?.model) {
          throw new Error('请先在「节点与权限」配置强模型编辑脑 API（如 DeepSeek），或手动填写外部 API 参数');
        }
        rawReply = await callExternalOpenAi({
          baseUrl: externalConfig.baseUrl,
          apiKey: externalConfig.apiKey || '',
          model: externalConfig.model,
          messages: extractMessages,
          signal,
        });
      } else {
        rawReply = await runWorkerCompletion(extractMessages);
      }
    } catch (err) {
      if (err?.name === 'AbortError' || signal?.aborted) {
        writeMeta();
        return {
          paused: true,
          completedCount: byIndex.size,
          totalTarget: targetChunks.length,
        };
      }
      writeMeta();
      throw err;
    }

    let parsed = null;
    try {
      parsed = JSON.parse(stripJsonFence(rawReply));
    } catch {
      parsed = null;
    }

    const cleanField = (val, fallback = '') =>
      stripInlineFootnoteMarkers(String(val || fallback)).trim();

    const narrativePov = normalizeNarrativePov(parsed?.narrativePov, prose);
    const theme = cleanField(parsed?.theme || bookTheme || '保持叙事连贯与人物动机真实');
    const chapterGoal = cleanField(parsed?.chapterGoal);
    const forbidden = cleanField(parsed?.forbidden);
    const characters = cleanField(parsed?.characters);
    const foreshadowingNote = cleanField(parsed?.foreshadowingNote);
    const sceneOutline = cleanField(parsed?.sceneOutline) || '请延续前文氛围与人物性格推进本场剧情。';
    const sceneSummary = cleanField(parsed?.sceneSummary);
    const styleNote = cleanField(parsed?.styleNote || styleHint);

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
      styleNote ? `文风要求：${styleNote}` : '',
      `【全书主旨与不可违背底线】\n${theme}`,
      roadmapLines.length > 0 ? `【本章路线目标与禁区】\n${roadmapLines.join('\n')}` : '',
      characters ? `【角色状态卡】\n${characters}` : '',
      fsLines.length > 0 ? `【伏笔状态机】\n${fsLines.join('\n')}` : '',
      rollingLedger.length > 0 ? `【前序事件账本】\n${rollingLedger.slice(-6).join('\n')}` : '',
    ].filter(Boolean);

    const prevTail = i > 0 ? extractCleanTailForPrompt(targetChunks[i - 1], 500) : '';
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

    const ckptEntry = { index: i, record, sceneSummary, foreshadowingNote };
    fs.appendFileSync(jsonlPath, JSON.stringify(ckptEntry) + '\n', 'utf8');
    byIndex.set(i, ckptEntry);
    writeMeta();

    if (sceneSummary) rollingLedger.push(`[片段${i + 1}] ${sceneSummary}`);
    if (foreshadowingNote) rollingForeshadowing.push(foreshadowingNote);

    onProgress?.({
      stage: 'saved_chunk',
      current: byIndex.size,
      total: targetChunks.length,
      completed: byIndex.size,
    });
  }

  const orderedRecords = [...byIndex.keys()]
    .sort((a, b) => a - b)
    .slice(0, targetChunks.length)
    .map((idx) => byIndex.get(idx).record);

  const saved = saveDatasetRecords({
    userId,
    name: finalName,
    filename: `${finalName.replace(/[^\w\u4e00-\u9fa5-]+/g, '_')}.jsonl`,
    format: 'messages',
    records: orderedRecords,
  });

  clearSynthCheckpoint(datasetRow.id);

  onProgress?.({
    stage: 'done',
    current: targetChunks.length,
    total: targetChunks.length,
    completed: orderedRecords.length,
  });

  return { paused: false, saved };
}
