/**
 * Edda 50K-Word Hierarchical Long-Novel Memory System & Context Compiler
 *
 * Implements the 4-layer storage + scene-scoped Context Compiler + Hybrid RAG (Embedding + BM25/Entity)
 * + structured write-after Memory Diff extraction & review:
 *   L0: Immutable Canon & Hard Physics/World Rules (`novel_canon_rules` + `novels.theme`)
 *   L1: Hierarchical Macro Arcs (`novel_arcs`) & Chapter Roadmap (`novels.roadmap_json`)
 *   L2: Scoped Character Cards (static/dynamic split), Epistemic Matrix (`novel_epistemic_facts`),
 *       Foreshadowing State Machine (`novels.foreshadowing_json`), & Timeline Ledger (`novel_timeline_events`)
 *   L3: Compressed Episodic Summaries + Hybrid Vector/BM25 Historical Prose Index (`novel_memory_chunks`)
 */

import crypto from 'node:crypto';
import { db, getEmbeddingConfigForServer } from './db.mjs';

const STOP_TERMS = new Set([
  '章节', '剧情', '细纲', '描写', '对话', '场景', '段落', '推进', '继续', '续写',
  '主角', '人物', '心理', '动作', '环境', '氛围', '细节', '要求', '避免', '需要',
  '一个', '这个', '那个', '他们', '她们', '我们', '自己', '已经', '开始', '然后',
  '可以', '没有', '不是', '就是', '因为', '所以', '但是', '如果', '时候', '什么',
  '以及', '或者', '虽然', '不过', '还是', '这样', '那样', '这里', '那里', '一些',
]);

function safeJson(str, fallback) {
  try {
    return JSON.parse(str);
  } catch {
    return fallback;
  }
}

function sha1(text) {
  return crypto.createHash('sha1').update(String(text || ''), 'utf8').digest('hex');
}

function normalizeList(raw) {
  if (Array.isArray(raw)) {
    return [...new Set(raw.map((x) => String(x || '').trim()).filter(Boolean))];
  }
  if (typeof raw === 'string') {
    return [...new Set(raw.split(/[,，、;；\n]+/).map((x) => x.trim()).filter(Boolean))];
  }
  return [];
}

function tokenizeChineseAndLatin(text) {
  const clean = String(text || '').replace(/[^\u4e00-\u9fa5a-zA-Z0-9]+/g, ' ').trim();
  if (!clean) return [];
  const tokens = [];
  for (const m of clean.matchAll(/[a-zA-Z0-9_-]{2,}/g)) {
    tokens.push(m[0].toLowerCase());
  }
  for (const m of clean.matchAll(/[\u4e00-\u9fa5]{2,}/g)) {
    const seg = m[0];
    if (seg.length <= 4 && !STOP_TERMS.has(seg)) {
      tokens.push(seg);
    }
    for (let len = 2; len <= 3; len++) {
      for (let i = 0; i <= seg.length - len; i++) {
        const g = seg.slice(i, i + len);
        if (!STOP_TERMS.has(g)) tokens.push(g);
      }
    }
  }
  return tokens;
}

function splitProseIntoMemoryBlocks(content, maxChars = 480) {
  const paras = String(content || '')
    .split(/\n+/)
    .map((p) => p.trim())
    .filter(Boolean);
  const blocks = [];
  let buf = '';
  for (const p of paras) {
    if (buf && buf.length + p.length + 1 > maxChars) {
      blocks.push(buf);
      buf = p;
    } else {
      buf = buf ? `${buf}\n${p}` : p;
    }
  }
  if (buf) blocks.push(buf);
  return blocks.filter((b) => b.length >= 30);
}

// ───────── Optional OpenAI-Compatible Embedding Client ─────────

export async function fetchEmbeddings(texts) {
  const cfg = getEmbeddingConfigForServer();
  if (!cfg.ready || !Array.isArray(texts) || texts.length === 0) {
    return null;
  }
  const endpoint = `${cfg.baseUrl.replace(/\/+$/, '')}/embeddings`;
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), 30_000);
  try {
    const res = await fetch(endpoint, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        ...(cfg.apiKey ? { Authorization: `Bearer ${cfg.apiKey}` } : {}),
      },
      body: JSON.stringify({
        model: cfg.model,
        input: texts.map((t) => String(t || '').slice(0, 1500)),
      }),
      signal: ctrl.signal,
    });
    if (!res.ok) return null;
    const data = await res.json().catch(() => null);
    if (!Array.isArray(data?.data)) return null;
    const sorted = [...data.data].sort((a, b) => Number(a.index || 0) - Number(b.index || 0));
    const vecs = sorted.map((d) => (Array.isArray(d?.embedding) ? d.embedding : null));
    return vecs.length === texts.length && vecs.every(Boolean) ? vecs : null;
  } catch {
    return null;
  } finally {
    clearTimeout(timer);
  }
}

function cosineSimilarity(a, b) {
  if (!Array.isArray(a) || !Array.isArray(b) || a.length === 0 || a.length !== b.length) return 0;
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < a.length; i++) {
    const va = a[i];
    const vb = b[i];
    dot += va * vb;
    normA += va * va;
    normB += vb * vb;
  }
  const denom = Math.sqrt(normA) * Math.sqrt(normB);
  return denom > 1e-8 ? dot / denom : 0;
}

// ───────── L0–L3 Structured Memory CRUD ─────────

export function mapCanonRuleRow(r) {
  return {
    id: r.id,
    novelId: r.novel_id,
    category: r.category || 'physics',
    title: r.title || '',
    content: r.content || '',
    keywords: r.keywords || '',
    isLocked: Boolean(r.is_locked),
    priority: Number(r.priority || 5),
    updatedAt: Number(r.updated_at || 0),
  };
}

export function mapArcRow(r) {
  return {
    id: r.id,
    novelId: r.novel_id,
    arcNumber: Number(r.arc_number || 1),
    title: r.title || '',
    startChapter: Number(r.start_chapter || 1),
    endChapter: Number(r.end_chapter || 5),
    goal: r.goal || '',
    summary: r.summary || '',
    status: r.status || 'planned',
    updatedAt: Number(r.updated_at || 0),
  };
}

export function mapEpistemicRow(r) {
  return {
    id: r.id,
    novelId: r.novel_id,
    factKey: r.fact_key || '',
    factSummary: r.fact_summary || '',
    introducedChapter: Number(r.introduced_chapter || 1),
    knownBy: safeJson(r.known_by_json || '[]', []),
    unknownBy: safeJson(r.unknown_by_json || '[]', []),
    status: r.status || 'active',
    updatedAt: Number(r.updated_at || 0),
  };
}

export function mapTimelineRow(r) {
  return {
    id: r.id,
    novelId: r.novel_id,
    chapterNumber: Number(r.chapter_number || 1),
    storyTime: r.story_time || '',
    location: r.location || '',
    summary: r.summary || '',
    involvedChars: safeJson(r.involved_chars_json || '[]', []),
    keyItems: safeJson(r.key_items_json || '[]', []),
    createdAt: Number(r.created_at || 0),
  };
}

export function getNovelMemoryBundle(novelId, userId) {
  const canonRules = db
    .prepare('SELECT * FROM novel_canon_rules WHERE novel_id = ? AND user_id = ? ORDER BY priority DESC, updated_at DESC')
    .all(novelId, userId)
    .map(mapCanonRuleRow);
  const arcs = db
    .prepare('SELECT * FROM novel_arcs WHERE novel_id = ? AND user_id = ? ORDER BY arc_number ASC')
    .all(novelId, userId)
    .map(mapArcRow);
  const epistemicFacts = db
    .prepare('SELECT * FROM novel_epistemic_facts WHERE novel_id = ? AND user_id = ? ORDER BY introduced_chapter ASC, updated_at DESC')
    .all(novelId, userId)
    .map(mapEpistemicRow);
  const timelineEvents = db
    .prepare('SELECT * FROM novel_timeline_events WHERE novel_id = ? AND user_id = ? ORDER BY chapter_number ASC, created_at ASC')
    .all(novelId, userId)
    .map(mapTimelineRow);
  const chunkStats = db
    .prepare(
      `SELECT COUNT(*) AS total_chunks,
              SUM(CASE WHEN LENGTH(embedding_json) > 10 THEN 1 ELSE 0 END) AS embedded_chunks
       FROM novel_memory_chunks WHERE novel_id = ? AND user_id = ?`
    )
    .get(novelId, userId);

  return {
    canonRules,
    arcs,
    epistemicFacts,
    timelineEvents,
    chunkStats: {
      totalChunks: Number(chunkStats?.total_chunks || 0),
      embeddedChunks: Number(chunkStats?.embedded_chunks || 0),
    },
  };
}

export function saveNovelMemoryBundle(novelId, userId, payload = {}) {
  const now = Date.now();

  if (Array.isArray(payload.canonRules)) {
    db.prepare('DELETE FROM novel_canon_rules WHERE novel_id = ? AND user_id = ?').run(novelId, userId);
    const ins = db.prepare(
      `INSERT INTO novel_canon_rules
       (id, novel_id, user_id, category, title, content, keywords, is_locked, priority, updated_at)
       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
    );
    for (const item of payload.canonRules) {
      const title = String(item?.title || '').trim();
      const content = String(item?.content || '').trim();
      if (!title && !content) continue;
      ins.run(
        String(item?.id || `rule_${crypto.randomBytes(5).toString('hex')}`),
        novelId,
        userId,
        ['theme', 'physics', 'world_law', 'tech_spec', 'taboo'].includes(item?.category) ? item.category : 'physics',
        title || content.slice(0, 18),
        content,
        String(item?.keywords || '').trim(),
        item?.isLocked === false ? 0 : 1,
        Math.max(1, Math.min(10, Number(item?.priority) || 5)),
        now
      );
    }
  }

  if (Array.isArray(payload.arcs)) {
    db.prepare('DELETE FROM novel_arcs WHERE novel_id = ? AND user_id = ?').run(novelId, userId);
    const ins = db.prepare(
      `INSERT INTO novel_arcs
       (id, novel_id, user_id, arc_number, title, start_chapter, end_chapter, goal, summary, status, updated_at)
       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
    );
    payload.arcs.forEach((item, idx) => {
      ins.run(
        String(item?.id || `arc_${crypto.randomBytes(5).toString('hex')}`),
        novelId,
        userId,
        Math.max(1, Number(item?.arcNumber) || idx + 1),
        String(item?.title || '').trim(),
        Math.max(1, Number(item?.startChapter) || idx * 5 + 1),
        Math.max(1, Number(item?.endChapter) || (idx + 1) * 5),
        String(item?.goal || '').trim(),
        String(item?.summary || '').trim(),
        ['planned', 'drafting', 'done'].includes(item?.status) ? item.status : 'planned',
        now
      );
    });
  }

  if (Array.isArray(payload.epistemicFacts)) {
    db.prepare('DELETE FROM novel_epistemic_facts WHERE novel_id = ? AND user_id = ?').run(novelId, userId);
    const ins = db.prepare(
      `INSERT INTO novel_epistemic_facts
       (id, novel_id, user_id, fact_key, fact_summary, introduced_chapter, known_by_json, unknown_by_json, status, updated_at)
       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
    );
    for (const item of payload.epistemicFacts) {
      const factKey = String(item?.factKey || '').trim();
      const factSummary = String(item?.factSummary || '').trim();
      if (!factKey && !factSummary) continue;
      ins.run(
        String(item?.id || `epi_${crypto.randomBytes(5).toString('hex')}`),
        novelId,
        userId,
        factKey || factSummary.slice(0, 18),
        factSummary,
        Math.max(1, Number(item?.introducedChapter) || 1),
        JSON.stringify(normalizeList(item?.knownBy)),
        JSON.stringify(normalizeList(item?.unknownBy)),
        ['active', 'public', 'obsolete'].includes(item?.status) ? item.status : 'active',
        now
      );
    }
  }

  if (Array.isArray(payload.timelineEvents)) {
    db.prepare('DELETE FROM novel_timeline_events WHERE novel_id = ? AND user_id = ?').run(novelId, userId);
    const ins = db.prepare(
      `INSERT INTO novel_timeline_events
       (id, novel_id, user_id, chapter_number, story_time, location, summary, involved_chars_json, key_items_json, created_at)
       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
    );
    for (const item of payload.timelineEvents) {
      const summary = String(item?.summary || '').trim();
      if (!summary) continue;
      ins.run(
        String(item?.id || `tl_${crypto.randomBytes(5).toString('hex')}`),
        novelId,
        userId,
        Math.max(1, Number(item?.chapterNumber) || 1),
        String(item?.storyTime || '').trim(),
        String(item?.location || '').trim(),
        summary,
        JSON.stringify(normalizeList(item?.involvedChars)),
        JSON.stringify(normalizeList(item?.keyItems)),
        Number(item?.createdAt) || now
      );
    }
  }

  return getNovelMemoryBundle(novelId, userId);
}

// ───────── L3 Incremental Chunk Indexing (BM25 + Optional Semantic Embeddings) ─────────

export async function indexChapterMemoryChunks({ novelId, userId, chapter, characterNames = [] }) {
  if (!chapter?.id) return { indexed: 0, embedded: 0 };
  const content = String(chapter.content || '').trim();
  if (!content) {
    db.prepare('DELETE FROM novel_memory_chunks WHERE chapter_id = ? AND user_id = ?').run(chapter.id, userId);
    return { indexed: 0, embedded: 0 };
  }

  const blocks = splitProseIntoMemoryBlocks(content, 480);
  const existingRows = db
    .prepare('SELECT chunk_index, content_hash, embedding_json FROM novel_memory_chunks WHERE chapter_id = ? AND user_id = ?')
    .all(chapter.id, userId);
  const existingByHash = new Map();
  for (const r of existingRows) {
    if (r.content_hash && r.embedding_json) {
      existingByHash.set(r.content_hash, r.embedding_json);
    }
  }

  const needsEmbedIdx = [];
  const needsEmbedTexts = [];
  const prepared = blocks.map((text, idx) => {
    const hash = sha1(text);
    const entities = characterNames.filter((n) => n.length >= 2 && text.includes(n));
    const cachedEmb = existingByHash.get(hash) || '';
    if (!cachedEmb) {
      needsEmbedIdx.push(idx);
      needsEmbedTexts.push(text);
    }
    return { idx, text, hash, entities, embeddingJson: cachedEmb };
  });

  let newlyEmbedded = 0;
  if (needsEmbedTexts.length > 0) {
    // Batch up to 16 chunks per embedding request
    for (let start = 0; start < needsEmbedTexts.length; start += 16) {
      const sliceTexts = needsEmbedTexts.slice(start, start + 16);
      const vecs = await fetchEmbeddings(sliceTexts);
      if (!vecs) break;
      for (let j = 0; j < vecs.length; j++) {
        const targetIdx = needsEmbedIdx[start + j];
        prepared[targetIdx].embeddingJson = JSON.stringify(vecs[j]);
        newlyEmbedded += 1;
      }
    }
  }

  const now = Date.now();
  db.prepare('DELETE FROM novel_memory_chunks WHERE chapter_id = ? AND user_id = ?').run(chapter.id, userId);
  const ins = db.prepare(
    `INSERT INTO novel_memory_chunks
     (id, novel_id, user_id, chapter_id, chapter_number, chapter_title, chunk_index, content, entities_json, embedding_json, content_hash, updated_at)
     VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
  );
  for (const item of prepared) {
    ins.run(
      `chk_${chapter.id}_${item.idx}`,
      novelId,
      userId,
      chapter.id,
      Number(chapter.number || 1),
      String(chapter.title || ''),
      item.idx,
      item.text,
      JSON.stringify(item.entities),
      item.embeddingJson,
      item.hash,
      now
    );
  }

  return { indexed: prepared.length, embedded: newlyEmbedded };
}

export async function ensureNovelChunksIndexed(novelId, userId, chapters, characterCards = []) {
  const charNames = (characterCards || []).map((c) => String(c?.name || '').trim()).filter((n) => n.length >= 2);
  const existingCounts = db
    .prepare('SELECT chapter_id, COUNT(*) AS cnt FROM novel_memory_chunks WHERE novel_id = ? AND user_id = ? GROUP BY chapter_id')
    .all(novelId, userId);
  const byChap = new Map(existingCounts.map((r) => [r.chapter_id, Number(r.cnt || 0)]));

  for (const ch of chapters) {
    const rawLen = String(ch.content || '').trim().length;
    if (rawLen >= 60 && !byChap.get(ch.id)) {
      await indexChapterMemoryChunks({ novelId, userId, chapter: ch, characterNames: charNames });
    }
  }
}

// ───────── Hybrid Retrieval (Vector Cosine + BM25 + Entity/Canon Boost) ─────────

export async function retrieveHybridHistoricalContext({
  novelId,
  userId,
  chapters,
  currentChapterNumber,
  queryText,
  activeCharacters = [],
  canonKeywords = [],
  maxSnippets = 3,
}) {
  const rows = db
    .prepare(
      `SELECT * FROM novel_memory_chunks
       WHERE novel_id = ? AND user_id = ? AND chapter_number < ?
       ORDER BY chapter_number ASC, chunk_index ASC`
    )
    .all(novelId, userId, currentChapterNumber);

  // Exclude the very last ~1800 chars of the immediately preceding chapter (injected verbatim separately)
  const prevChapter = chapters.find((c) => c.number === currentChapterNumber - 1);
  const prevTailCutoffText =
    prevChapter && String(prevChapter.content || '').length > 1800
      ? String(prevChapter.content).slice(-1600)
      : prevChapter
        ? String(prevChapter.content || '')
        : '';

  const docs = [];
  for (const r of rows) {
    const text = String(r.content || '').trim();
    if (text.length < 30) continue;
    if (r.chapter_number === currentChapterNumber - 1 && prevTailCutoffText && prevTailCutoffText.includes(text.slice(0, 60))) {
      continue;
    }
    const tokens = tokenizeChineseAndLatin(text);
    const tf = new Map();
    for (const t of tokens) tf.set(t, (tf.get(t) || 0) + 1);
    docs.push({
      row: r,
      text,
      len: Math.max(1, tokens.length),
      tf,
      embedding: r.embedding_json && r.embedding_json.length > 10 ? safeJson(r.embedding_json, null) : null,
      entities: safeJson(r.entities_json || '[]', []),
    });
  }

  if (docs.length === 0) {
    return { snippets: [], retrievalMode: 'empty' };
  }

  const queryTerms = [...new Set(tokenizeChineseAndLatin(queryText))].slice(0, 64);
  const N = docs.length;
  const avgDocLen = docs.reduce((acc, d) => acc + d.len, 0) / Math.max(1, N);
  const df = new Map();
  for (const term of queryTerms) {
    let cnt = 0;
    for (const d of docs) {
      if (d.tf.has(term)) cnt += 1;
    }
    if (cnt > 0) df.set(term, cnt);
  }

  // Optional query vector embedding when stored chunks have vectors
  const hasStoredVectors = docs.some((d) => Array.isArray(d.embedding) && d.embedding.length > 0);
  let queryVec = null;
  if (hasStoredVectors && queryText.trim()) {
    const embRes = await fetchEmbeddings([queryText.slice(0, 1200)]);
    if (embRes && embRes[0]) queryVec = embRes[0];
  }

  const k1 = 1.5;
  const b = 0.75;
  const scored = [];
  let maxLex = 0.001;

  for (const d of docs) {
    let bm25 = 0;
    const matchedTerms = [];

    for (const term of queryTerms) {
      const f = d.tf.get(term) || 0;
      if (f <= 0) continue;
      const docFreq = df.get(term) || 1;
      const idf = Math.log(1 + (N - docFreq + 0.5) / (docFreq + 0.5));
      const num = f * (k1 + 1);
      const den = f + k1 * (1 - b + b * (d.len / Math.max(1, avgDocLen)));
      bm25 += idf * (num / den);
      if (matchedTerms.length < 5 && !matchedTerms.includes(term)) matchedTerms.push(term);
    }

    // Entity boost for active characters & canon rule keywords
    let entityBoost = 0;
    for (const name of activeCharacters) {
      if (name.length >= 2 && (d.entities.includes(name) || d.text.includes(name))) {
        entityBoost += 1.6;
        if (!matchedTerms.includes(name)) matchedTerms.unshift(name);
      }
    }
    for (const kw of canonKeywords) {
      if (kw.length >= 2 && d.text.includes(kw)) {
        entityBoost += 1.0;
        if (matchedTerms.length < 6 && !matchedTerms.includes(kw)) matchedTerms.push(kw);
      }
    }

    const lexRaw = bm25 + entityBoost;
    if (lexRaw > maxLex) maxLex = lexRaw;
    const vecSim = queryVec && d.embedding ? Math.max(0, cosineSimilarity(queryVec, d.embedding)) : 0;

    scored.push({
      doc: d,
      lexRaw,
      vecSim,
      matchedTerms: matchedTerms.slice(0, 5),
    });
  }

  const retrievalMode = queryVec ? 'hybrid_vector_bm25' : 'bm25_entity';

  const ranked = scored
    .map((item) => {
      const lexNorm = item.lexRaw / maxLex;
      const finalScore = queryVec ? 0.62 * item.vecSim + 0.38 * lexNorm : item.lexRaw;
      return {
        chapterNumber: Number(item.doc.row.chapter_number),
        chapterTitle: String(item.doc.row.chapter_title || `第${item.doc.row.chapter_number}章`),
        text: item.doc.text.slice(0, 440),
        matchedTerms: item.matchedTerms,
        score: Number(finalScore.toFixed(3)),
        vecSim: queryVec ? Number(item.vecSim.toFixed(3)) : null,
      };
    })
    .filter((item) => item.score > (queryVec ? 0.18 : 0.4))
    .sort((a, b) => b.score - a.score);

  const picked = [];
  const perChap = new Map();
  for (const item of ranked) {
    if (picked.length >= maxSnippets) break;
    const cnt = perChap.get(item.chapterNumber) || 0;
    if (cnt >= 2) continue;
    perChap.set(item.chapterNumber, cnt + 1);
    picked.push(item);
  }
  picked.sort((a, b) => a.chapterNumber - b.chapterNumber);
  return { snippets: picked, retrievalMode };
}

// ───────── Scene-Scoped Context Compiler (Strict Budget Enforcement for 50K-Word Novels) ─────────

function trimToBudget(text, maxChars) {
  const s = String(text || '').trim();
  if (s.length <= maxChars) return s;
  if (maxChars <= 20) return s.slice(0, maxChars);
  return `${s.slice(0, maxChars - 1).trimEnd()}…`;
}

export async function compileSceneContext({
  novel,
  chapters,
  userId,
  currentChapterNumber,
  scenePrompt = '',
  currentChapterContent = '',
  budgetChars = 2200,
  enableRetrieval = true,
  maxSnippets = 3,
}) {
  const totalBudget = Math.max(1000, Math.min(5000, Number(budgetChars) || 2200));
  const curNum = Math.max(1, Number(currentChapterNumber) || 1);
  const memoryBundle = getNovelMemoryBundle(novel.id, userId);

  const characterCards = safeJson(novel.character_cards_json || '[]', []).filter((c) => String(c?.name || '').trim());
  const roadmap = safeJson(novel.roadmap_json || '[]', []).sort((a, b) => a.chapterNumber - b.chapterNumber);
  const fsItems = safeJson(novel.foreshadowing_json || '[]', []).filter((f) => String(f?.title || '').trim());

  const curRoad = roadmap.find((r) => r.chapterNumber === curNum);
  const nextRoad = roadmap.find((r) => r.chapterNumber === curNum + 1);
  const finalRoad = roadmap.length > 1 ? roadmap[roadmap.length - 1] : null;
  const prevChapter = chapters.find((c) => c.number === curNum - 1);

  const probeCorpus = [
    scenePrompt,
    curRoad?.goal || '',
    curRoad?.forbidden || '',
    (curRoad?.cast || []).join(' '),
    String(currentChapterContent || '').slice(-450),
    String(prevChapter?.content || '').slice(-450),
  ].join('\n');

  // Step 1: Identify active characters for this scene (prune non-appearing cast!)
  const explicitCast = new Set((curRoad?.cast || []).map((x) => String(x || '').trim()).filter(Boolean));
  const activeCards = [];
  const prunedCharacterNames = [];
  for (const card of characterCards) {
    const name = String(card.name || '').trim();
    if (explicitCast.has(name) || probeCorpus.includes(name)) {
      activeCards.push(card);
    } else {
      prunedCharacterNames.push(name);
    }
  }
  // If user didn't mention any card names yet, keep top-2 protagonists so voice doesn't vanish
  if (activeCards.length === 0 && characterCards.length > 0) {
    activeCards.push(...characterCards.slice(0, 2));
    prunedCharacterNames.splice(0, Math.min(2, prunedCharacterNames.length));
  }
  const activeCharNames = activeCards.map((c) => String(c.name || '').trim());

  const sections = [];
  const manifestLayers = [];
  let usedChars = 0;

  const pushLayer = (id, label, bodyText, maxCap) => {
    const remaining = totalBudget - usedChars;
    if (remaining < 40) return;
    const cap = Math.min(maxCap, remaining);
    const trimmed = trimToBudget(bodyText, cap);
    if (!trimmed) return;
    sections.push(trimmed);
    usedChars += trimmed.length + 2;
    manifestLayers.push({ id, label, chars: trimmed.length, cap });
  };

  // ── L0: Immutable Canon & Hard Physics/World Rules (~24% budget) ──
  const l0Lines = [];
  if (novel.theme?.trim()) {
    const finaleHint =
      finalRoad && finalRoad.chapterNumber > curNum && finalRoad.goal?.trim()
        ? `｜终局锚点(第${finalRoad.chapterNumber}章)：${finalRoad.goal.trim()}`
        : '';
    l0Lines.push(`主旨底线：${novel.theme.trim()}${finaleHint}`);
  }
  if (novel.world_setting?.trim()) {
    l0Lines.push(`世界基调：${trimToBudget(novel.world_setting.trim(), 160)}`);
  }

  // Rank hard canon rules by keyword match + priority
  const rankedRules = memoryBundle.canonRules
    .map((rule) => {
      const kws = normalizeList(rule.keywords);
      let rel = rule.priority * 0.5 + (rule.isLocked ? 1.5 : 0);
      if (probeCorpus.includes(rule.title)) rel += 4;
      for (const kw of kws) {
        if (kw.length >= 2 && probeCorpus.includes(kw)) rel += 3;
      }
      return { rule, rel };
    })
    .sort((a, b) => b.rel - a.rel);

  const selectedRules = rankedRules.slice(0, 5).map((x) => x.rule);
  if (selectedRules.length > 0) {
    const catLabels = {
      theme: '主旨',
      physics: '物理公理',
      world_law: '世界铁律',
      tech_spec: '技术边界',
      taboo: '叙事红线',
    };
    for (const r of selectedRules) {
      l0Lines.push(`- [${catLabels[r.category] || '铁律'}] ${r.title}：${r.content}`);
    }
  }
  if (l0Lines.length > 0) {
    pushLayer('L0_canon', 'L0 主旨与硬设定公理', `【L0 全书主旨与不可违背硬规则】\n${l0Lines.join('\n')}`, Math.round(totalBudget * 0.25));
  }

  // ── L1: Hierarchical Macro Arc + Current Chapter Roadmap (~16% budget) ──
  const l1Lines = [];
  const curArc = memoryBundle.arcs.find((a) => curNum >= a.startChapter && curNum <= a.endChapter);
  if (curArc) {
    l1Lines.push(`当前卷/幕（第${curArc.arcNumber}幕·${curArc.title || `第${curArc.startChapter}-${curArc.endChapter}章`}）：${curArc.goal || curArc.summary}`);
  }
  if (curRoad?.goal?.trim()) l1Lines.push(`本章（第${curNum}章）核心目标：${curRoad.goal.trim()}`);
  if (curRoad?.forbidden?.trim()) l1Lines.push(`本章禁区（严禁提前揭露或违背）：${curRoad.forbidden.trim()}`);
  if (nextRoad?.goal?.trim()) {
    l1Lines.push(`下章（第${curNum + 1}章）接口：${nextRoad.goal.trim()}（留出钩子，勿提前演完）`);
  }
  if (l1Lines.length > 0) {
    pushLayer('L1_roadmap', 'L1 卷幕与本章路线', `【L1 宏观结构与本章禁区】\n${l1Lines.join('\n')}`, Math.round(totalBudget * 0.16));
  }

  // ── L2A: Scene-Scoped Character State Cards (~18% budget) ──
  if (activeCards.length > 0) {
    const charLines = activeCards.slice(0, 6).map((c) => {
      const segs = [
        c.name.trim(),
        c.coreTraits?.trim() ? `底线:${c.coreTraits.trim()}` : '',
        c.speechStyle?.trim() ? `口癖:${c.speechStyle.trim()}` : '',
        c.currentState?.trim() ? `现状:${c.currentState.trim()}` : '',
        c.relationships?.trim() ? `关系:${c.relationships.trim()}` : '',
      ].filter(Boolean);
      return `- ${segs.join('｜')}`;
    });
    pushLayer('L2_chars', `L2 本场出场角色 (${activeCards.length}/${characterCards.length})`, `【L2 本场角色状态卡（严禁 OOC）】\n${charLines.join('\n')}`, Math.round(totalBudget * 0.19));
  }

  // ── L2B: Epistemic Matrix (Who Knows What / Anti-Omniscience) (~13% budget) ──
  const activeFacts = memoryBundle.epistemicFacts.filter((f) => {
    if (f.status === 'obsolete') return false;
    if (f.introducedChapter > curNum) return false;
    const touchesCast =
      activeCharNames.some((n) => f.knownBy.includes(n) || f.unknownBy.includes(n)) ||
      probeCorpus.includes(f.factKey);
    return touchesCast || f.status === 'active';
  });
  if (activeFacts.length > 0) {
    const epiLines = activeFacts.slice(0, 5).map((f) => {
      const known = f.knownBy.length > 0 ? `已知:[${f.knownBy.join('、')}]` : '';
      const unknown = f.unknownBy.length > 0 ? `不知情(禁穿帮):[${f.unknownBy.join('、')}]` : '';
      return `- ${f.factKey}（${f.factSummary}）｜${[known, unknown].filter(Boolean).join(' ')}`;
    });
    pushLayer('L2_epistemic', 'L2 信息差矩阵', `【L2 角色信息差矩阵（严禁不知情角色提前知晓）】\n${epiLines.join('\n')}`, Math.round(totalBudget * 0.13));
  }

  // ── L2C: Foreshadowing State Machine (~12% budget) ──
  if (fsItems.length > 0) {
    const fsLines = [];
    const dueNow = fsItems.filter((f) => (f.status === 'open' || f.status === 'reinforced') && f.targetChapter === curNum);
    const overdue = fsItems.filter(
      (f) => (f.status === 'open' || f.status === 'reinforced') && f.targetChapter !== null && f.targetChapter < curNum
    );
    const openPool = fsItems.filter(
      (f) => (f.status === 'open' || f.status === 'reinforced') && (f.targetChapter === null || f.targetChapter > curNum)
    );
    const resolved = fsItems.filter((f) => f.status === 'resolved');

    if (dueNow.length > 0) {
      fsLines.push(`本章必收：${dueNow.map((f) => `${f.title}(第${f.plantedChapter}章埋${f.detail ? `:${f.detail}` : ''})`).join('；')}`);
    }
    if (overdue.length > 0) {
      fsLines.push(`超期未收：${overdue.map((f) => `${f.title}(原定第${f.targetChapter}章)`).join('；')}`);
    }
    if (openPool.length > 0) {
      fsLines.push(`在手未收：${openPool.slice(0, 4).map((f) => `${f.title}(第${f.plantedChapter}章)`).join('；')}`);
    }
    if (resolved.length > 0) {
      fsLines.push(`已回收(勿重演)：${resolved.slice(-5).map((f) => `${f.title}(第${f.resolvedChapter || '?'}章)`).join('；')}`);
    }
    if (fsLines.length > 0) {
      pushLayer('L2_foreshadow', 'L2 伏笔状态机', `【L2 伏笔状态机】\n${fsLines.join('\n')}`, Math.round(totalBudget * 0.12));
    }
  }

  // ── L3A: Multi-Tier Compressed Episodic Ledger (Older Arc Summaries + Recent 3 Chapters + Timeline) ──
  const l3Lines = [];
  const earlierArcs = memoryBundle.arcs.filter((a) => a.endChapter < curNum - 2 && a.summary?.trim());
  for (const arc of earlierArcs) {
    l3Lines.push(`[第${arc.arcNumber}幕 第${arc.startChapter}-${arc.endChapter}章卷摘要] ${arc.summary.trim()}`);
  }
  const coveredMax = earlierArcs.length > 0 ? Math.max(...earlierArcs.map((a) => a.endChapter)) : 0;
  const recentThreshold = Math.max(coveredMax + 1, curNum - 3);
  const recentChapters = chapters.filter(
    (c) => c.number < curNum && c.number >= recentThreshold && (c.summary?.trim() || c.foreshadowing?.trim())
  );
  for (const c of recentChapters) {
    const sum = c.summary?.trim() || '';
    const fore = c.foreshadowing?.trim() ? `（线索：${c.foreshadowing.trim()}）` : '';
    l3Lines.push(`[第${c.number}章 ${c.title}] ${sum}${fore}`);
  }
  const recentTimeline = memoryBundle.timelineEvents
    .filter((ev) => ev.chapterNumber < curNum)
    .slice(-5);
  if (recentTimeline.length > 0) {
    l3Lines.push(
      `近期时间线与物件：${recentTimeline
        .map((ev) => `[第${ev.chapterNumber}章${ev.storyTime ? `·${ev.storyTime}` : ''}${ev.location ? `@${ev.location}` : ''}] ${ev.summary}${ev.keyItems.length ? `(物件:${ev.keyItems.join('/')})` : ''}`)
        .join('；')}`
    );
  }
  if (l3Lines.length > 0) {
    pushLayer('L3_ledger', 'L3 分级事件与时间线账本', `【L3 分级前情与时间线账本】\n${l3Lines.join('\n')}`, Math.round(totalBudget * 0.18));
  }

  // ── L3B: Hybrid Vector/BM25 Historical Prose Retrieval (Remaining budget) ──
  let retrievedSnippets = [];
  let retrievalMode = 'disabled';
  if (enableRetrieval && curNum > 1 && totalBudget - usedChars >= 160) {
    await ensureNovelChunksIndexed(novel.id, userId, chapters, characterCards);
    const canonKeywords = selectedRules.flatMap((r) => normalizeList(r.keywords).concat(r.title));
    const ret = await retrieveHybridHistoricalContext({
      novelId: novel.id,
      userId,
      chapters,
      currentChapterNumber: curNum,
      queryText: probeCorpus,
      activeCharacters: activeCharNames,
      canonKeywords,
      maxSnippets,
    });
    retrievedSnippets = ret.snippets;
    retrievalMode = ret.retrievalMode;
    if (retrievedSnippets.length > 0) {
      const snipText = retrievedSnippets
        .map((s) => `[第${s.chapterNumber}章·${s.chapterTitle}]\n${s.text}`)
        .join('\n\n');
      pushLayer('L3_rag', `L3 历史原文召回 (${retrievalMode === 'hybrid_vector_bm25' ? '向量+BM25' : 'BM25+实体'})`, `【L3 跨章历史原文召回（核对细节与口癖）】\n${snipText}`, totalBudget - usedChars);
    }
  }

  return {
    compiledMemoryText: sections.join('\n\n'),
    activeCharacters: activeCharNames,
    prunedCharacters: prunedCharacterNames,
    retrievedSnippets,
    manifest: {
      totalChars: usedChars,
      budgetChars: totalBudget,
      retrievalMode,
      layers: manifestLayers,
    },
  };
}

// ───────── Write-After Structured Memory Diff Proposal & Safe Application ─────────

export function buildMemoryDiffExtractionMessages({ novel, chapter, memoryBundle }) {
  const existingCards = safeJson(novel.character_cards_json || '[]', []).filter((c) => c?.name?.trim());
  const activeFs = safeJson(novel.foreshadowing_json || '[]', []).filter((f) => f?.status !== 'dropped');
  const activeEpi = (memoryBundle?.epistemicFacts || []).filter((f) => f.status !== 'obsolete');

  return [
    {
      role: 'system',
      content:
        '你是 5 万字长篇小说记忆架构编辑。请客观阅读本章正文，提取需要同步到四层记忆库的结构化增量（Diff），严格只输出一个合法 JSON 对象（不要任何 Markdown 解释文字）：\n' +
        '{\n' +
        '  "summary": "150-240字客观事实账本，按时间顺序记录关键事件、伤势、位置与信息变动，不写抒情评价",\n' +
        '  "foreshadowing": "本章线索一句话概括（无则空）",\n' +
        '  "characterUpdates": [{"name": "角色名", "currentState": "本章结束时的处境、伤势与心理", "relationships": "本章新发生的人物关系变动（无则空）"}],\n' +
        '  "foreshadowingUpdates": [{"title": "已有伏笔标题", "status": "reinforced 或 resolved", "resolutionNote": "本章如何呼应或回收"}],\n' +
        '  "newForeshadowing": [{"title": "新埋设伏笔短标题", "detail": "埋设细节", "targetChapter": null}],\n' +
        '  "epistemicUpdates": [{"factKey": "关键秘密/事实短标题", "factSummary": "一句话事实内容", "knownBy": ["已知角色"], "unknownBy": ["明确不知情角色"], "status": "active 或 public"}],\n' +
        '  "timelineEvents": [{"storyTime": "故事内时间点(如1971年冬/次日凌晨)", "location": "地点", "summary": "25-60字关键节点", "involvedChars": ["角色"], "keyItems": ["关键物件或数据"]}]\n' +
        '}\n' +
        '注意：\n' +
        '1. characterUpdates 只能更新动态处境与关系，绝不修改角色原有性格底线与口癖。\n' +
        '2. epistemicUpdates 重点记录本章出现的新秘密或“某角色得知了此前不知道的真相”。\n' +
        '3. timelineEvents 每章最多提炼 2-3 条最关键的不可逆事件。',
    },
    {
      role: 'user',
      content:
        (existingCards.length > 0 ? `【已有角色卡】${existingCards.map((c) => c.name).join('、')}\n` : '') +
        (activeFs.length > 0
          ? `【已有伏笔清单】\n${activeFs.map((f) => `- ${f.title}（${f.status}，第${f.plantedChapter}章埋）`).join('\n')}\n`
          : '') +
        (activeEpi.length > 0
          ? `【已有信息差事实】\n${activeEpi.map((f) => `- ${f.factKey}：已知[${f.knownBy.join('、')}] / 不知[${f.unknownBy.join('、')}]`).join('\n')}\n`
          : '') +
        `【章节】第${chapter.number}章 ${chapter.title}\n\n${String(chapter.content || '').slice(0, 12000)}`,
    },
  ];
}

export function applyMemoryDiffToNovel({ novel, chapter, userId, diff }) {
  const now = Date.now();
  const nextSummary = String(diff?.summary || '').trim();
  const nextForeshadow = String(diff?.foreshadowing || '').trim();
  const contentLen = String(chapter.content || '').replace(/\s+/g, '').length;

  // 1. Update chapter summary & foreshadowing
  db.prepare(
    `UPDATE chapters
     SET summary = ?, foreshadowing = ?, archived_content_len = ?, updated_at = ?
     WHERE id = ? AND user_id = ?`
  ).run(
    nextSummary || chapter.summary || '',
    nextForeshadow || chapter.foreshadowing || '',
    contentLen,
    now,
    chapter.id,
    userId
  );

  // 2. Character dynamic state updates (strictly locking static coreTraits & speechStyle!)
  const cards = safeJson(novel.character_cards_json || '[]', []);
  if (Array.isArray(diff?.characterUpdates)) {
    for (const u of diff.characterUpdates) {
      const uname = String(u?.name || '').trim();
      if (!uname) continue;
      const idx = cards.findIndex((c) => String(c?.name || '').trim() === uname);
      if (idx !== -1) {
        cards[idx] = {
          ...cards[idx],
          currentState: String(u.currentState || '').trim() || cards[idx].currentState,
          relationships: String(u.relationships || '').trim() || cards[idx].relationships,
        };
      } else {
        cards.push({
          id: `char_${crypto.randomBytes(4).toString('hex')}`,
          name: uname,
          coreTraits: '',
          speechStyle: '',
          currentState: String(u.currentState || '').trim(),
          relationships: String(u.relationships || '').trim(),
        });
      }
    }
  }

  // 3. Foreshadowing state machine transitions
  const fsItems = safeJson(novel.foreshadowing_json || '[]', []);
  if (Array.isArray(diff?.foreshadowingUpdates)) {
    for (const upd of diff.foreshadowingUpdates) {
      const utitle = String(upd?.title || '').trim();
      if (!utitle) continue;
      const idx = fsItems.findIndex(
        (f) => f.title.trim() === utitle || f.title.includes(utitle) || utitle.includes(f.title.trim())
      );
      if (idx !== -1) {
        const st = upd.status === 'resolved' ? 'resolved' : upd.status === 'reinforced' ? 'reinforced' : fsItems[idx].status;
        fsItems[idx] = {
          ...fsItems[idx],
          status: st,
          resolvedChapter: st === 'resolved' ? chapter.number : fsItems[idx].resolvedChapter,
          resolutionNote: String(upd.resolutionNote || '').trim() || fsItems[idx].resolutionNote,
        };
      }
    }
  }
  if (Array.isArray(diff?.newForeshadowing)) {
    const existingTitles = new Set(fsItems.map((f) => String(f?.title || '').trim()));
    for (const nf of diff.newForeshadowing) {
      const ntitle = String(nf?.title || '').trim();
      if (!ntitle || existingTitles.has(ntitle)) continue;
      existingTitles.add(ntitle);
      fsItems.unshift({
        id: `fs_${crypto.randomBytes(4).toString('hex')}`,
        title: ntitle,
        detail: String(nf?.detail || '').trim(),
        plantedChapter: chapter.number,
        targetChapter: nf?.targetChapter ? Math.max(chapter.number + 1, Number(nf.targetChapter)) : null,
        status: 'open',
        resolvedChapter: null,
        resolutionNote: '',
      });
    }
  }

  // Advance roadmap status
  const roadmap = safeJson(novel.roadmap_json || '[]', []).map((r) =>
    r.chapterNumber === chapter.number ? { ...r, status: contentLen >= 2200 ? 'done' : 'drafting' } : r
  );

  db.prepare(
    `UPDATE novels
     SET character_cards_json = ?, foreshadowing_json = ?, roadmap_json = ?, updated_at = ?
     WHERE id = ? AND user_id = ?`
  ).run(JSON.stringify(cards), JSON.stringify(fsItems), JSON.stringify(roadmap), now, novel.id, userId);

  // 4. Upsert Epistemic Matrix updates
  if (Array.isArray(diff?.epistemicUpdates)) {
    const existingEpi = db
      .prepare('SELECT * FROM novel_epistemic_facts WHERE novel_id = ? AND user_id = ?')
      .all(novel.id, userId);
    for (const ep of diff.epistemicUpdates) {
      const key = String(ep?.factKey || '').trim();
      const summary = String(ep?.factSummary || '').trim();
      if (!key) continue;
      const found = existingEpi.find((r) => r.fact_key === key || r.fact_key.includes(key) || key.includes(r.fact_key));
      const newKnown = normalizeList(ep?.knownBy);
      const newUnknown = normalizeList(ep?.unknownBy);
      const st = ['active', 'public', 'obsolete'].includes(ep?.status) ? ep.status : 'active';
      if (found) {
        const mergedKnown = [...new Set([...safeJson(found.known_by_json || '[]', []), ...newKnown])];
        const mergedUnknown = [...new Set([...safeJson(found.unknown_by_json || '[]', []), ...newUnknown])].filter(
          (n) => !mergedKnown.includes(n)
        );
        db.prepare(
          `UPDATE novel_epistemic_facts
           SET fact_summary = ?, known_by_json = ?, unknown_by_json = ?, status = ?, updated_at = ?
           WHERE id = ? AND user_id = ?`
        ).run(summary || found.fact_summary, JSON.stringify(mergedKnown), JSON.stringify(mergedUnknown), st, now, found.id, userId);
      } else if (summary) {
        db.prepare(
          `INSERT INTO novel_epistemic_facts
           (id, novel_id, user_id, fact_key, fact_summary, introduced_chapter, known_by_json, unknown_by_json, status, updated_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
        ).run(
          `epi_${crypto.randomBytes(5).toString('hex')}`,
          novel.id,
          userId,
          key,
          summary,
          chapter.number,
          JSON.stringify(newKnown),
          JSON.stringify(newUnknown.filter((n) => !newKnown.includes(n))),
          st,
          now
        );
      }
    }
  }

  // 5. Replace chapter's auto-extracted timeline events (idempotent re-archive!)
  if (Array.isArray(diff?.timelineEvents) && diff.timelineEvents.length > 0) {
    db.prepare('DELETE FROM novel_timeline_events WHERE novel_id = ? AND user_id = ? AND chapter_number = ?').run(
      novel.id,
      userId,
      chapter.number
    );
    const insTl = db.prepare(
      `INSERT INTO novel_timeline_events
       (id, novel_id, user_id, chapter_number, story_time, location, summary, involved_chars_json, key_items_json, created_at)
       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
    );
    for (const ev of diff.timelineEvents.slice(0, 5)) {
      const sum = String(ev?.summary || '').trim();
      if (!sum) continue;
      insTl.run(
        `tl_${crypto.randomBytes(5).toString('hex')}`,
        novel.id,
        userId,
        chapter.number,
        String(ev?.storyTime || '').trim(),
        String(ev?.location || '').trim(),
        sum,
        JSON.stringify(normalizeList(ev?.involvedChars)),
        JSON.stringify(normalizeList(ev?.keyItems)),
        now
      );
    }
  }

  return {
    characterCards: cards,
    foreshadowingItems: fsItems,
    roadmap,
    memoryBundle: getNovelMemoryBundle(novel.id, userId),
  };
}
