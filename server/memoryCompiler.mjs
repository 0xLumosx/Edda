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

function normalizeExactMemoryKey(raw) {
  return String(raw || '')
    .trim()
    .toLowerCase()
    .replace(/[\s·\-—_:：()（）【】[\]「」『』《》"']+/g, '');
}

function splitLongParagraphForMemory(para, maxChars) {
  if (para.length <= maxChars) return [para];
  const sentences = para.split(/(?<=[。！？；!?;…])/).map((s) => s.trim()).filter(Boolean);
  if (sentences.length <= 1) {
    const pieces = [];
    for (let i = 0; i < para.length; i += maxChars) {
      pieces.push(para.slice(i, i + maxChars));
    }
    return pieces;
  }
  const out = [];
  let buf = '';
  for (const s of sentences) {
    if (s.length > maxChars) {
      if (buf) {
        out.push(buf);
        buf = '';
      }
      for (let i = 0; i < s.length; i += maxChars) {
        out.push(s.slice(i, i + maxChars));
      }
      continue;
    }
    if (buf && buf.length + s.length > maxChars) {
      out.push(buf);
      buf = s;
    } else {
      buf += s;
    }
  }
  if (buf) out.push(buf);
  return out;
}

function splitProseIntoMemoryBlocks(content, maxChars = 480) {
  const paras = String(content || '')
    .split(/\n+/)
    .map((p) => p.trim())
    .filter(Boolean)
    .flatMap((p) => splitLongParagraphForMemory(p, maxChars));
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

function normalizeLearnedEvents(raw) {
  if (!Array.isArray(raw)) return [];
  const out = [];
  for (const ev of raw) {
    const name = String(ev?.name || '').trim();
    const chapterNumber = Math.max(0, Number(ev?.chapterNumber) || 0);
    const status = ['known', 'unaware', 'misled'].includes(ev?.status) ? ev.status : 'known';
    if (!name) continue;
    out.push({ name, chapterNumber, status, ...(ev.archiveId ? {archiveId:ev.archiveId} : {}) });
  }
  out.sort((a, b) => a.chapterNumber - b.chapterNumber);
  return out;
}

function evaluateEpistemicEventsAtChapter(events, maxChapter = Infinity) {
  const stateByChar = new Map();
  const ordered = normalizeLearnedEvents(events);
  for (const ev of ordered) {
    if (ev.chapterNumber > maxChapter) continue;
    // Once a character learns a secret (known), earlier unaware is superseded; explicit later event wins
    const prev = stateByChar.get(ev.name);
    if (prev === 'known' && ev.status !== 'known') continue;
    stateByChar.set(ev.name, ev.status);
  }
  const knownBy = [];
  const unknownBy = [];
  for (const [name, st] of stateByChar.entries()) {
    if (st === 'known') knownBy.push(name);
    else unknownBy.push(name);
  }
  return { knownBy, unknownBy };
}

export function resolveCharacterCardAtChapter(card, curNum, excluded = new Set()) {
  const history = Array.isArray(card?.stateHistory)
    ? card.stateHistory
        .filter((h) => h && Number.isFinite(Number(h.chapterNumber)))
        .map((h) => ({
          chapterNumber: Number(h.chapterNumber),
          state: String(h.state || '').trim(),
          relationships: typeof h.relationships === 'string' ? h.relationships.trim() : undefined,
        }))
        .sort((a, b) => a.chapterNumber - b.chapterNumber)
    : [];

  if (history.length === 0) {
    return {
      ...card,
      currentState: String(card?.currentState || '').trim(),
      relationships: String(card?.relationships || '').trim(),
    };
  }

  let resolvedState = '';
  let resolvedRel = '';
  for (const entry of history) {
    if (entry.chapterNumber > curNum) break;
    if (excluded.has(entry.chapterNumber)) continue;
    if (entry.state) resolvedState = entry.state;
    if (entry.relationships !== undefined && entry.relationships !== '') {
      resolvedRel = entry.relationships;
    }
  }
  return {
    ...card,
    currentState: resolvedState,
    relationships: resolvedRel,
  };
}

export function resolveEpistemicFactAtChapter(fact, curNum, excluded = new Set()) {
  if (!fact) return null;
  const intro = Number(fact.introducedChapter || 1);
  if (intro > curNum || excluded.has(intro)) return null;
  const revisions = fact.summaryHistory || [];
  if (revisions.length) {
    const snapshot = revisions.filter(h => h.chapterNumber <= curNum && !excluded.has(h.chapterNumber)).at(-1);
    if (!snapshot) return null;
    fact = {...fact, factSummary:snapshot.summary, status:snapshot.status};
  }
  if (fact.status === 'obsolete') return null;
  const events = normalizeLearnedEvents(fact.learnedEvents);
  if (events.length === 0) {
    return {
      ...fact,
      knownBy: normalizeList(fact.knownBy),
      unknownBy: normalizeList(fact.unknownBy),
      effectiveStatus: fact.status || 'active',
    };
  }
  const { knownBy, unknownBy } = evaluateEpistemicEventsAtChapter(events.filter(e=>!excluded.has(e.chapterNumber)), curNum);
  const effectiveStatus = unknownBy.length > 0 ? 'active' : fact.status || 'public';
  return {
    ...fact,
    knownBy,
    unknownBy,
    effectiveStatus,
  };
}

export function resolveForeshadowingAtChapter(item, curNum, excluded = new Set()) {
  if (!item || item.status === 'dropped') return null;
  const planted = Math.max(1, Number(item.plantedChapter) || 1);
  if (planted > curNum || excluded.has(planted)) return null;
  let effectiveStatus = item.status || 'open';
  let resolvedChapter = item.resolvedChapter != null ? Number(item.resolvedChapter) : null;
  if (effectiveStatus === 'resolved' && resolvedChapter != null && (resolvedChapter > curNum || excluded.has(resolvedChapter))) {
    // Resolved in a FUTURE chapter — still open at curNum!
    effectiveStatus = 'open';
    resolvedChapter = null;
  }
  return {
    ...item,
    plantedChapter: planted,
    status: effectiveStatus,
    resolvedChapter,
  };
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
    summaryHistory: safeJson(r.summary_history_json || '[]', []),
    introducedChapter: Number(r.introduced_chapter || 1),
    knownBy: safeJson(r.known_by_json || '[]', []),
    unknownBy: safeJson(r.unknown_by_json || '[]', []),
    learnedEvents: normalizeLearnedEvents(safeJson(r.learned_events_json || '[]', [])),
    status: r.status || 'active',
    updatedAt: Number(r.updated_at || 0),
  };
}

export function mapTimelineRow(r) {
  return {
    id: r.id,
    novelId: r.novel_id,
    chapterId: r.chapter_id || '',
    chapterNumber: Number(r.chapter_number || 1),
    storyTime: r.story_time || '',
    location: r.location || '',
    summary: r.summary || '',
    involvedChars: safeJson(r.involved_chars_json || '[]', []),
    keyItems: safeJson(r.key_items_json || '[]', []),
    source: r.source === 'manual' ? 'manual' : 'auto',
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
    const prevRows = db
      .prepare('SELECT * FROM novel_epistemic_facts WHERE novel_id = ? AND user_id = ?')
      .all(novelId, userId);
    const factsById = new Map(prevRows.map(r=>[r.id,r]));
    const prevEventsById = new Map(prevRows.map((r) => [r.id, normalizeLearnedEvents(safeJson(r.learned_events_json || '[]', []))]));

    db.prepare('DELETE FROM novel_epistemic_facts WHERE novel_id = ? AND user_id = ?').run(novelId, userId);
    const ins = db.prepare(
      `INSERT INTO novel_epistemic_facts
       (id, novel_id, user_id, fact_key, fact_summary, introduced_chapter, known_by_json, unknown_by_json, learned_events_json, summary_history_json, status, updated_at)
       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
    );
    for (const item of payload.epistemicFacts) {
      const factKey = String(item?.factKey || '').trim();
      const factSummary = String(item?.factSummary || '').trim();
      if (!factKey && !factSummary) continue;
      const rowId = String(item?.id || `epi_${crypto.randomBytes(5).toString('hex')}`);
      const introChap = Math.max(1, Number(item?.introducedChapter) || 1);
      const known = normalizeList(item?.knownBy);
      const unknown = normalizeList(item?.unknownBy).filter((n) => !known.includes(n));
      let events = Array.isArray(item?.learnedEvents)
        ? normalizeLearnedEvents(item.learnedEvents)
        : prevEventsById.get(rowId) || [];
      if (events.length === 0 && (known.length > 0 || unknown.length > 0)) {
        events = [
          ...known.map((name) => ({ name, chapterNumber: introChap, status: 'known' })),
          ...unknown.map((name) => ({ name, chapterNumber: introChap, status: 'unaware' })),
        ];
      }
      const previous = factsById.get(rowId);
      const state = ['active', 'public', 'obsolete'].includes(item?.status) ? item.status : 'active';
      const keepHistory = previous && previous.fact_summary === factSummary && previous.status === state &&
        previous.introduced_chapter === introChap && previous.fact_key === factKey &&
        JSON.stringify(known) === previous.known_by_json && JSON.stringify(unknown) === previous.unknown_by_json &&
        JSON.stringify(events) === JSON.stringify(prevEventsById.get(rowId));
      ins.run(
        rowId,
        novelId,
        userId,
        factKey || factSummary.slice(0, 18),
        factSummary,
        introChap,
        JSON.stringify(known),
        JSON.stringify(unknown),
        JSON.stringify(events),
        keepHistory ? previous.summary_history_json : '[]',
        state,
        now
      );
    }
  }

  if (Array.isArray(payload.timelineEvents)) {
    db.prepare('DELETE FROM novel_timeline_events WHERE novel_id = ? AND user_id = ?').run(novelId, userId);
    const ins = db.prepare(
      `INSERT INTO novel_timeline_events
       (id, novel_id, user_id, chapter_id, chapter_number, story_time, location, summary, involved_chars_json, key_items_json, source, created_at)
       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
    );
    for (const item of payload.timelineEvents) {
      const summary = String(item?.summary || '').trim();
      if (!summary) continue;
      ins.run(
        String(item?.id || `tl_${crypto.randomBytes(5).toString('hex')}`),
        novelId,
        userId,
        String(item?.chapterId || '').trim(),
        Math.max(1, Number(item?.chapterNumber) || 1),
        String(item?.storyTime || '').trim(),
        String(item?.location || '').trim(),
        summary,
        JSON.stringify(normalizeList(item?.involvedChars)),
        JSON.stringify(normalizeList(item?.keyItems)),
        item?.source === 'auto' ? 'auto' : 'manual',
        Number(item?.createdAt) || now
      );
    }
  }

  return getNovelMemoryBundle(novelId, userId);
}

// ───────── L3 Incremental Chunk Indexing (BM25 + Optional Semantic Embeddings) ─────────

export async function indexChapterMemoryChunks({ novelId, userId, chapter, characterNames = [] }) {
  if (!chapter?.id) return { indexed: 0, embedded: 0 };

  const currentChapterRow = db
    .prepare('SELECT content_version, archive_state, number, title FROM chapters WHERE id = ? AND user_id = ?')
    .get(chapter.id, userId);
  if (!currentChapterRow || currentChapterRow.archive_state !== 'ready') return { indexed: 0, embedded: 0, staleSkipped: true };

  const expectedContentVersion =
    Number(chapter.contentVersion ?? chapter.content_version ?? currentChapterRow.content_version ?? 1);
  if (Number(currentChapterRow.content_version || 1) !== expectedContentVersion) {
    return { indexed: 0, embedded: 0, staleSkipped: true };
  }

  const content = String(chapter.content || '').trim();
  if (!content) {
    db.prepare('DELETE FROM novel_memory_chunks WHERE chapter_id = ? AND user_id = ?').run(chapter.id, userId);
    return { indexed: 0, embedded: 0 };
  }

  const embCfg = getEmbeddingConfigForServer();
  const activeEmbeddingModel = embCfg.ready ? embCfg.model : '';
  const blocks = splitProseIntoMemoryBlocks(content, 480);
  const existingRows = db
    .prepare(
      'SELECT chunk_index, content_hash, embedding_json, embedding_model, chunk_version FROM novel_memory_chunks WHERE chapter_id = ? AND user_id = ?'
    )
    .all(chapter.id, userId);
  const existingByHash = new Map();
  for (const r of existingRows) {
    if (
      r.content_hash &&
      r.embedding_json &&
      Number(r.chunk_version || 1) >= 2 &&
      String(r.embedding_model || '') === activeEmbeddingModel
    ) {
      existingByHash.set(r.content_hash, r.embedding_json);
    }
  }

  const needsEmbedIdx = [];
  const needsEmbedTexts = [];
  const prepared = blocks.map((text, idx) => {
    const hash = sha1(text);
    const entities = characterNames.filter((n) => n.length >= 2 && text.includes(n));
    const cachedEmb = activeEmbeddingModel ? existingByHash.get(hash) || '' : '';
    if (activeEmbeddingModel && !cachedEmb) {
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

  // CAS re-check: abort if a newer chapter edit landed while embeddings were in flight
  const latestRow = db
    .prepare('SELECT content_version, archive_state, number, title FROM chapters WHERE id = ? AND user_id = ?')
    .get(chapter.id, userId);
  if (!latestRow || latestRow.archive_state !== 'ready' || Number(latestRow.content_version || 1) !== expectedContentVersion) {
    return { indexed: 0, embedded: 0, staleSkipped: true };
  }

  const now = Date.now();
  const ins = db.prepare(
    `INSERT INTO novel_memory_chunks
     (id, novel_id, user_id, chapter_id, chapter_number, chapter_title, chunk_index, content, entities_json, embedding_json, content_hash, chunk_version, embedding_model, content_version, updated_at)
     VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
  );
  db.exec('BEGIN IMMEDIATE');
  try {
    db.prepare('DELETE FROM novel_memory_chunks WHERE chapter_id = ? AND user_id = ?').run(chapter.id, userId);
    for (const item of prepared) {
      ins.run(
        `chk_${chapter.id}_${item.idx}`,
        novelId,
        userId,
        chapter.id,
        Number(latestRow.number || chapter.number || 1),
        String(latestRow.title || chapter.title || ''),
        item.idx,
        item.text,
        JSON.stringify(item.entities),
        item.embeddingJson,
        item.hash,
        2,
        item.embeddingJson ? activeEmbeddingModel : '',
        expectedContentVersion,
        now
      );
    }
    db.exec('COMMIT');
  } catch (err) {
    db.exec('ROLLBACK');
    throw err;
  }

  return { indexed: prepared.length, embedded: newlyEmbedded };
}

export async function ensureNovelChunksIndexed(novelId, userId, chapters, characterCards = []) {
  const charNames = (characterCards || []).map((c) => String(c?.name || '').trim()).filter((n) => n.length >= 2);
  const existingCounts = db
    .prepare(`SELECT m.chapter_id, COUNT(*) AS cnt FROM novel_memory_chunks m
       JOIN chapters c ON c.id = m.chapter_id AND c.content_version = m.content_version AND c.archive_state = 'ready'
       WHERE m.novel_id = ? AND m.user_id = ? GROUP BY m.chapter_id`)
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
      `SELECT m.* FROM novel_memory_chunks m
       JOIN chapters c ON c.id=m.chapter_id AND c.novel_id=m.novel_id AND c.user_id=m.user_id
       WHERE m.novel_id = ? AND m.user_id = ? AND m.chapter_number < ? AND c.archive_state = 'ready'
         AND m.content_version = c.content_version AND m.chapter_number=c.number
       ORDER BY m.chapter_number ASC, m.chunk_index ASC`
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

function archiveUsable(chapter) {
  const version = Number(chapter.archived_version ?? chapter.archivedVersion ?? 0);
  return (chapter.archive_state ?? chapter.archiveState ?? 'ready') === 'ready' &&
    (!version || version === Number(chapter.content_version ?? chapter.contentVersion));
}

function visibleCard(card, asOf, excluded) {
  if (!card?.name?.trim()) return false;
  if (!card.createdByArchive || card.coreTraits || card.speechStyle) return true;
  return card.stateHistory?.some(h=>h.chapterNumber<=asOf && !excluded.has(h.chapterNumber));
}

export async function compileSceneContext({
  novel,
  chapters,
  userId,
  currentChapterNumber,
  scenePrompt = '',
  currentChapterContent = '',
  fromChapterStart = false,
  budgetChars = 2200,
  enableRetrieval = true,
  maxSnippets = 3,
}) {
  const totalBudget = Math.max(1000, Math.min(5000, Number(budgetChars) || 2200));
  const curNum = Math.max(1, Number(currentChapterNumber) || 1);
  const memoryBundle = getNovelMemoryBundle(novel.id, userId);
  const asOf = fromChapterStart ? curNum - 1 : curNum;
  const excluded = new Set();
  // Unreviewed chapters stay readable, but neither their draft nor a previous
  // version's ledger is evidence. A saved replacement can supply its actual text.
  chapters = chapters.flatMap(ch => {
    if ((ch.archive_state ?? ch.archiveState ?? 'ready') !== 'ready') {
      excluded.add(ch.number);
      return [];
    }
    if (!archiveUsable(ch)) {
      excluded.add(ch.number);
      return [{...ch, summary:'', foreshadowing:''}];
    }
    return [ch];
  });
  memoryBundle.timelineEvents = memoryBundle.timelineEvents.filter(e => e.source === 'manual' || !excluded.has(e.chapterNumber));

  const rawCharacterCards = safeJson(novel.character_cards_json || '[]', []).filter(c=>visibleCard(c,asOf,excluded));
  const characterCards = rawCharacterCards.map((c) => resolveCharacterCardAtChapter(c, asOf, excluded));
  const roadmap = safeJson(novel.roadmap_json || '[]', []).sort((a, b) => a.chapterNumber - b.chapterNumber);
  const fsItems = safeJson(novel.foreshadowing_json || '[]', [])
    .filter((f) => String(f?.title || '').trim())
    .map((f) => resolveForeshadowingAtChapter(f, asOf, excluded))
    .filter(Boolean);

  const curRoad = roadmap.find((r) => r.chapterNumber === curNum);
  const nextRoad = roadmap.find((r) => r.chapterNumber === curNum + 1);
  const finalRoad = roadmap.length > 1 ? roadmap[roadmap.length - 1] : null;
  const prevChapter = chapters.find((c) => c.number === curNum - 1);

  const probeCorpus = [
    scenePrompt,
    curRoad?.goal || '',
    curRoad?.forbidden || '',
    (curRoad?.cast || []).join(' '),
    fromChapterStart ? '' : String(currentChapterContent || '').slice(-450),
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
  if (activeCards.length === 0 && characterCards.length > 0) {
    activeCards.push(...characterCards.slice(0, 2));
    prunedCharacterNames.splice(0, Math.min(2, prunedCharacterNames.length));
  }
  const activeCharNames = activeCards.map((c) => String(c.name || '').trim());

  const truncatedLayers = [];
  const droppedConstraints = [];

  // ── Build Tier 1 (Guaranteed Hard Constraints) candidates ──
  // 1) L0: Theme + ALL locked canon rules FIRST, then top unlocked rules + concise world_setting
  const l0Lines = [];
  if (novel.theme?.trim()) {
    const finaleHint =
      finalRoad && finalRoad.chapterNumber > curNum && finalRoad.goal?.trim()
        ? `｜终局锚点(第${finalRoad.chapterNumber}章)：${finalRoad.goal.trim()}`
        : '';
    l0Lines.push(`主旨底线：${novel.theme.trim()}${finaleHint}`);
  }
  const catLabels = {
    theme: '主旨',
    physics: '物理公理',
    world_law: '世界铁律',
    tech_spec: '技术边界',
    taboo: '叙事红线',
  };
  const scoreRule = (rule) => {
    const kws = normalizeList(rule.keywords);
    let rel = rule.priority * 0.5 + (rule.isLocked ? 10 : 0);
    if (probeCorpus.includes(rule.title)) rel += 4;
    for (const kw of kws) {
      if (kw.length >= 2 && probeCorpus.includes(kw)) rel += 3;
    }
    return rel;
  };
  const lockedRules = memoryBundle.canonRules
    .filter((r) => r.isLocked)
    .sort((a, b) => scoreRule(b) - scoreRule(a));
  const unlockedRules = memoryBundle.canonRules
    .filter((r) => !r.isLocked)
    .sort((a, b) => scoreRule(b) - scoreRule(a));
  const selectedRules = [...lockedRules, ...unlockedRules.slice(0, Math.max(2, 6 - lockedRules.length))];
  for (const r of selectedRules) {
    l0Lines.push(`- [${catLabels[r.category] || '铁律'}${r.isLocked ? '·锁' : ''}] ${r.title}：${r.content}`);
  }
  if (novel.world_setting?.trim()) {
    l0Lines.push(`世界基调：${trimToBudget(novel.world_setting.trim(), 150)}`);
  }

  // 2) L1: Macro Arc + Current Chapter Goal & Forbidden Redlines
  const l1Lines = [];
  const curArc = memoryBundle.arcs.find((a) => curNum >= a.startChapter && curNum <= a.endChapter);
  if (curRoad?.forbidden?.trim()) l1Lines.push(`本章禁区（严禁提前揭露或违背）：${curRoad.forbidden.trim()}`);
  if (curRoad?.goal?.trim()) l1Lines.push(`本章（第${curNum}章）核心目标：${curRoad.goal.trim()}`);
  if (curArc) {
    l1Lines.push(`当前卷/幕（第${curArc.arcNumber}幕·${curArc.title || `第${curArc.startChapter}-${curArc.endChapter}章`}）：${curArc.goal || curArc.summary}`);
  }
  if (nextRoad?.goal?.trim()) {
    l1Lines.push(`下章（第${curNum + 1}章）接口：${nextRoad.goal.trim()}（留出钩子，勿提前演完）`);
  }

  // 3) L2A: Scene-Scoped Character State Cards (temporally bounded at curNum)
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

  // 4) L2B: Epistemic Matrix (temporally reconstructed at curNum!)
  const activeFacts = memoryBundle.epistemicFacts
    .map((f) => resolveEpistemicFactAtChapter(f, asOf, excluded))
    .filter((f) => {
      if (!f) return false;
      const touchesCast =
        [...f.knownBy,...f.unknownBy].some(n=>activeCharNames.includes(n) || (n.length>1 && probeCorpus.includes(n))) ||
        probeCorpus.includes(f.factKey);
      return touchesCast || f.unknownBy.length > 0 || f.effectiveStatus === 'active';
    })
    .sort((a, b) => (b.unknownBy.length > 0 ? 1 : 0) - (a.unknownBy.length > 0 ? 1 : 0));

  const epiLines = activeFacts.slice(0, 6).map((f) => {
    const known = f.knownBy.length > 0 ? `已知:[${f.knownBy.join('、')}]` : '';
    const unknown = f.unknownBy.length > 0 ? `不知情(禁穿帮):[${f.unknownBy.join('、')}]` : '';
    return `- ${f.factKey}（${f.factSummary}）｜${[known, unknown].filter(Boolean).join(' ')}`;
  });

  // 5) L2C: Foreshadowing State Machine (temporally bounded at curNum!)
  const fsLines = [];
  if (fsItems.length > 0) {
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
  }

  // 6) L3_prev_anchor: Guaranteed immediate predecessor chapter (curNum - 1) anchor
  // Ensures writing Ch 20 NEVER squeezes out Ch 19's summary / ending state!
  const prevAnchorLines = [];
  if (prevChapter) {
    const prevSum = String(prevChapter.summary || '').trim();
    const prevFore = String(prevChapter.foreshadowing || '').trim();
    const prevTl = memoryBundle.timelineEvents.filter((ev) => ev.chapterNumber === prevChapter.number).slice(-2);
    if (prevSum) {
      prevAnchorLines.push(`[第${prevChapter.number}章 ${prevChapter.title}] ${prevSum}${prevFore ? `（线索：${prevFore}）` : ''}`);
    } else if (String(prevChapter.content || '').trim()) {
      const tail = String(prevChapter.content).trim().slice(-220).replace(/\s+/g, ' ');
      prevAnchorLines.push(`[第${prevChapter.number}章 ${prevChapter.title}·章末状态] …${tail}`);
    }
    if (prevTl.length > 0) {
      prevAnchorLines.push(
        `上章末节点：${prevTl
          .map((ev) => `${ev.storyTime ? `${ev.storyTime}` : ''}${ev.location ? `@${ev.location}` : ''} ${ev.summary}`.trim())
          .join('；')}`
      );
    }
  }

  // Two-pass Priority Budget Allocation for Tier 1 (weights sum strictly to 0.90)
  const tier1Candidates = [
    l0Lines.length > 0
      ? { id: 'L0_canon', label: 'L0 主旨与硬设定公理', weight: 0.24, text: `【L0 全书主旨与不可违背硬规则】\n${l0Lines.join('\n')}` }
      : null,
    l1Lines.length > 0
      ? { id: 'L1_roadmap', label: 'L1 卷幕与本章路线', weight: 0.14, text: `【L1 宏观结构与本章禁区】\n${l1Lines.join('\n')}` }
      : null,
    charLines.length > 0
      ? { id: 'L2_chars', label: `L2 本场出场角色 (${activeCards.length}/${characterCards.length})`, weight: 0.18, text: `【L2 本场角色状态卡（严禁 OOC）】\n${charLines.join('\n')}` }
      : null,
    epiLines.length > 0
      ? { id: 'L2_epistemic', label: 'L2 信息差矩阵', weight: 0.12, text: `【L2 角色信息差矩阵（严禁不知情角色提前知晓）】\n${epiLines.join('\n')}` }
      : null,
    fsLines.length > 0
      ? { id: 'L2_foreshadow', label: 'L2 伏笔状态机', weight: 0.10, text: `【L2 伏笔状态机】\n${fsLines.join('\n')}` }
      : null,
    prevAnchorLines.length > 0
      ? { id: 'L3_prev_anchor', label: `L3 上章锚点 (第${curNum - 1}章)`, weight: 0.12, text: `【L3 紧邻前章衔接锚点（必保）】\n${prevAnchorLines.join('\n')}` }
      : null,
  ].filter(Boolean);

  const tier1PoolBudget = Math.round(totalBudget * 0.88);
  const tier1Caps = new Map();
  const sumRawTier1 = tier1Candidates.reduce((acc, item) => acc + item.text.length + 2, 0);

  if (sumRawTier1 <= tier1PoolBudget) {
    for (const item of tier1Candidates) {
      tier1Caps.set(item.id, item.text.length);
    }
  } else {
    // Allocate guaranteed weighted shares first, then redistribute surplus from short layers to hungry ones
    const totalWeight = tier1Candidates.reduce((acc, item) => acc + item.weight, 0) || 1;
    let remainingPool = tier1PoolBudget - tier1Candidates.length * 2;
    const unresolved = new Set(tier1Candidates.map((item) => item.id));
    for (const item of tier1Candidates) {
      const share = Math.max(80, Math.floor((remainingPool * item.weight) / totalWeight));
      if (item.text.length <= share) {
        tier1Caps.set(item.id, item.text.length);
        remainingPool -= item.text.length;
        unresolved.delete(item.id);
      }
    }
    if (unresolved.size > 0) {
      const hungryItems = tier1Candidates.filter((item) => unresolved.has(item.id));
      const hungryWeight = hungryItems.reduce((acc, item) => acc + item.weight, 0) || 1;
      for (const item of hungryItems) {
        const cap = Math.max(80, Math.floor((Math.max(0, remainingPool) * item.weight) / hungryWeight));
        tier1Caps.set(item.id, cap);
      }
    }
  }

  const sections = [];
  const manifestLayers = [];
  let usedChars = 0;

  const pushLayer = (id, label, bodyText, maxCap) => {
    const remaining = totalBudget - usedChars;
    if (remaining < 40) {
      droppedConstraints.push(label);
      return;
    }
    const cap = Math.min(maxCap, remaining);
    const trimmed = trimToBudget(bodyText, cap);
    if (!trimmed) return;
    if (trimmed.length < String(bodyText || '').trim().length) {
      truncatedLayers.push(id);
    }
    sections.push(trimmed);
    usedChars += trimmed.length + 2;
    manifestLayers.push({ id, label, chars: trimmed.length, cap });
  };

  for (const item of tier1Candidates) {
    pushLayer(item.id, item.label, item.text, tier1Caps.get(item.id) || item.text.length);
  }

  // ── Tier 2: Dynamically Reallocated Elastic Layers (L3 Ledger + L3 Hybrid RAG) ──
  const l3Lines = [];
  const earlierArcs = memoryBundle.arcs.filter((a) => a.endChapter < curNum - 2 && a.summary?.trim());
  for (const arc of earlierArcs) {
    l3Lines.push(`[第${arc.arcNumber}幕 第${arc.startChapter}-${arc.endChapter}章卷摘要] ${arc.summary.trim()}`);
  }
  const coveredMax = earlierArcs.length > 0 ? Math.max(...earlierArcs.map((a) => a.endChapter)) : 0;
  const recentThreshold = Math.max(coveredMax + 1, curNum - 3);
  // curNum - 1 is already preserved in L3_prev_anchor, so include curNum - 3 .. curNum - 2 here
  const recentChapters = chapters.filter(
    (c) => c.number < curNum - 1 && c.number >= recentThreshold && (c.summary?.trim() || c.foreshadowing?.trim())
  );
  for (const c of recentChapters) {
    const sum = c.summary?.trim() || '';
    const fore = c.foreshadowing?.trim() ? `（线索：${c.foreshadowing.trim()}）` : '';
    l3Lines.push(`[第${c.number}章 ${c.title}] ${sum}${fore}`);
  }
  const recentTimeline = memoryBundle.timelineEvents
    .filter((ev) => ev.chapterNumber < curNum - 1)
    .slice(-5);
  if (recentTimeline.length > 0) {
    l3Lines.push(
      `更早时间线与物件：${recentTimeline
        .map((ev) => `[第${ev.chapterNumber}章${ev.storyTime ? `·${ev.storyTime}` : ''}${ev.location ? `@${ev.location}` : ''}] ${ev.summary}${ev.keyItems.length ? `(物件:${ev.keyItems.join('/')})` : ''}`)
        .join('；')}`
    );
  }

  const elasticBudget = Math.max(0, totalBudget - usedChars);
  let retrievedSnippets = [];
  let retrievalMode = 'disabled';

  if (l3Lines.length > 0 && elasticBudget >= 80) {
    const ledgerText = `【L3 分级前情与时间线账本】\n${l3Lines.join('\n')}`;
    const ledgerCap =
      enableRetrieval && curNum > 1
        ? Math.min(ledgerText.length, Math.max(160, Math.round(elasticBudget * 0.48)))
        : elasticBudget;
    pushLayer('L3_ledger', 'L3 分级事件与时间线账本', ledgerText, ledgerCap);
  }

  if (enableRetrieval && curNum > 1 && totalBudget - usedChars >= 120) {
    await ensureNovelChunksIndexed(novel.id, userId, chapters.filter(ch=>ch.number < curNum), characterCards);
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
      pushLayer(
        'L3_rag',
        `L3 历史原文召回 (${retrievalMode === 'hybrid_vector_bm25' ? '向量+BM25' : 'BM25+实体'})`,
        `【L3 跨章历史原文召回（核对细节与口癖）】\n${snipText}`,
        totalBudget - usedChars
      );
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
      truncatedLayers,
      droppedConstraints,
    },
  };
}

// ───────── Write-After Structured Memory Diff Proposal & Safe Application ─────────

export function buildMemoryDiffExtractionMessages({ novel, chapter, memoryBundle, chapters=[] }) {
  const before = Math.max(0, chapter.number-1);
  const excluded = new Set(chapters.filter(ch=>!archiveUsable(ch)).map(ch=>ch.number));
  const existingCards = safeJson(novel.character_cards_json || '[]', []).filter(c=>visibleCard(c,before,excluded));
  const activeFs = safeJson(novel.foreshadowing_json || '[]', [])
    .map(f=>resolveForeshadowingAtChapter(f,before,excluded)).filter(Boolean);
  const activeEpi = (memoryBundle?.epistemicFacts || [])
    .map(f=>resolveEpistemicFactAtChapter(f,before,excluded)).filter(Boolean);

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
        '2. epistemicUpdates 只记录正文实际发生的认知变化，对已有事实沿用完全相同的 factKey。分清亲眼见到、听到报告和推测。读者知道不等于角色知道。未知者不可凭空获知。\n' +
        '3. timelineEvents 每章提炼 2～3 条关键事件，保留数值单位、关键物件在谁手里以及最后实际发生的动作。划清已做与打算做的界线，不补写下一步。',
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

export function applyMemoryDiffToNovel(args) {
  db.exec('SAVEPOINT archive_chapter');
  try {
    const result = applyMemoryChanges(args);
    db.exec('RELEASE archive_chapter');
    return result;
  } catch (err) {
    db.exec('ROLLBACK TO archive_chapter; RELEASE archive_chapter');
    throw err;
  }
}

// On a replacement, withdraw only entries carrying this chapter's source ID.
// Keep manual baselines, legacy records of unknown origin and later chapters.
function withoutArchive(novel, userId, chapterId) {
  const keep = entry => entry?.archiveId !== chapterId;
  const cards = safeJson(novel.character_cards_json || '[]', []).flatMap(card => {
    if (!card.stateHistory?.some(h=>!keep(h))) return [card];
    const stateHistory = card.stateHistory.filter(keep);
    const current = resolveCharacterCardAtChapter(card,Infinity);
    const manualState = current.currentState !== card.currentState;
    const manualRel = current.relationships !== card.relationships;
    if (!stateHistory.length && card.createdByArchive === chapterId && !card.coreTraits && !card.speechStyle &&
        !manualState && !manualRel) return [];
    const restored = resolveCharacterCardAtChapter({...card,stateHistory,currentState:'',relationships:''}, Infinity);
    return [{...restored, currentState:manualState ? card.currentState : restored.currentState,
      relationships:manualRel ? card.relationships : restored.relationships}];
  });
  const foreshadowing = safeJson(novel.foreshadowing_json || '[]', []).flatMap(item => {
    const mark=item.plantedByArchive;
    if (mark?.id === chapterId && mark.title === item.title && mark.detail === item.detail &&
        item.status === 'open' && mark.targetChapter === item.targetChapter) return [];
    if (item.resolvedByArchive === chapterId && item.status === 'resolved') {
      return [{...item,status:item.previousStatus || 'open',resolvedChapter:null,resolutionNote:'',resolvedByArchive:null}];
    }
    return [item];
  });
  const rows = db.prepare('SELECT * FROM novel_epistemic_facts WHERE novel_id = ? AND user_id = ?').all(novel.id,userId);
  for (const row of rows) {
    const history = safeJson(row.summary_history_json || '[]', []);
    if (!history.some(h=>!keep(h))) continue;
    const versions = history.filter(keep);
    if (!versions.length) {
      // A fact with no surviving version was created solely by this chapter.
      db.prepare('DELETE FROM novel_epistemic_facts WHERE id=? AND novel_id=? AND user_id=?').run(row.id,novel.id,userId);
      continue;
    }
    const latest = versions.at(-1);
    const events = normalizeLearnedEvents(safeJson(row.learned_events_json || '[]', [])).filter(keep);
    const knowledge = evaluateEpistemicEventsAtChapter(events);
    db.prepare(
      'UPDATE novel_epistemic_facts SET introduced_chapter=?,fact_summary=?,status=?,known_by_json=?,unknown_by_json=?, learned_events_json=?,summary_history_json=?,updated_at=? WHERE id=? AND novel_id=? AND user_id=?'
    ).run(versions[0].chapterNumber,latest.summary,latest.status,JSON.stringify(knowledge.knownBy),JSON.stringify(knowledge.unknownBy),
      JSON.stringify(events),JSON.stringify(versions),Date.now(),row.id,novel.id,userId);
  }
  return {...novel,character_cards_json:JSON.stringify(cards),foreshadowing_json:JSON.stringify(foreshadowing)};
}


function applyMemoryChanges({ novel, chapter, userId, diff }) {
  const replacing = chapter.archived_version > 0 && chapter.content_version !== chapter.archived_version;
  if (replacing) novel = withoutArchive(novel,userId,chapter.id);
  const archiveId = chapter.id;
  const now = Date.now();
  const nextSummary = String(diff?.summary || '').trim();
  const nextForeshadow = String(diff?.foreshadowing || '').trim();
  const contentLen = String(chapter.content || '').replace(/\s+/g, '').length;

  // 1. Update chapter summary & foreshadowing
  db.prepare(
    `UPDATE chapters
     SET summary = ?, foreshadowing = ?, archived_content_len = ?, archive_state = 'ready',
         archived_version = content_version, updated_at = ?
     WHERE id = ? AND user_id = ?`
  ).run(
    nextSummary || (!replacing && chapter.summary) || '',
    nextForeshadow || (!replacing && chapter.foreshadowing) || '',
    contentLen,
    now,
    chapter.id,
    userId
  );

  // 2. Character dynamic state updates (strictly locking static coreTraits & speechStyle, keeping per-chapter stateHistory!)
  const cards = safeJson(novel.character_cards_json || '[]', []);
  if (Array.isArray(diff?.characterUpdates)) {
    for (const u of diff.characterUpdates) {
      const uname = String(u?.name || '').trim();
      if (!uname) continue;
      const newState = String(u.currentState || '').trim();
      const newRel = String(u.relationships || '').trim();
      const idx = cards.findIndex((c) => normalizeExactMemoryKey(c?.name) === normalizeExactMemoryKey(uname));
      if (idx !== -1) {
        const existing = cards[idx];
        const history = Array.isArray(existing.stateHistory)
          ? existing.stateHistory.map((h) => ({ ...h }))
          : [];
        // Preserve manual baseline state as chapter 0 before appending chapter-stamped states
        if (history.length === 0 && (String(existing.currentState || '').trim() || String(existing.relationships || '').trim())) {
          history.push({
            chapterNumber: 0,
            state: String(existing.currentState || '').trim(),
            relationships: String(existing.relationships || '').trim(),
          });
        }
        const existingChapIdx = history.findIndex((h) => Number(h.chapterNumber) === chapter.number);
        const entry = {
          chapterNumber: chapter.number,
          archiveId,
          state: newState || history[existingChapIdx]?.state || '',
          relationships: newRel || history[existingChapIdx]?.relationships || '',
        };
        if (existingChapIdx !== -1) history[existingChapIdx] = entry;
        else history.push(entry);
        history.sort((a, b) => Number(a.chapterNumber) - Number(b.chapterNumber));

        cards[idx] = resolveCharacterCardAtChapter({...existing, stateHistory:history}, Infinity);
      } else {
        cards.push({
          id: `char_${crypto.randomBytes(4).toString('hex')}`,
          name: uname,
          createdByArchive:archiveId,
          coreTraits: '',
          speechStyle: '',
          currentState: newState,
          relationships: newRel,
          stateHistory: [
            {
              chapterNumber: chapter.number, archiveId,
              state: newState,
              relationships: newRel,
            },
          ],
        });
      }
    }
  }

  // 3. Foreshadowing state machine transitions (exact ID / normalized title match, monotonic state machine)
  const fsItems = safeJson(novel.foreshadowing_json || '[]', []);
  if (Array.isArray(diff?.foreshadowingUpdates)) {
    for (const upd of diff.foreshadowingUpdates) {
      const uid = String(upd?.id || '').trim();
      const utitle = String(upd?.title || '').trim();
      if (!uid && !utitle) continue;
      const normTitle = normalizeExactMemoryKey(utitle);
      const idx = fsItems.findIndex(
        (f) => (uid && f.id === uid) || (normTitle && normalizeExactMemoryKey(f.title) === normTitle)
      );
      if (idx !== -1) {
        const prevItem = fsItems[idx];
        const prevStatus = prevItem.status || 'open';
        const requested = upd.status === 'resolved' ? 'resolved' : upd.status === 'reinforced' ? 'reinforced' : prevStatus;

        // Enforce state machine: a resolved or dropped foreshadowing must NOT regress to open/reinforced
        let nextStatus = prevStatus;
        let nextResolvedChapter = prevItem.resolvedChapter ?? null;
        if (prevStatus === 'resolved' || prevStatus === 'dropped') {
          nextStatus = prevStatus;
          if (prevStatus === 'resolved' && requested === 'resolved' && prevItem.resolvedChapter != null) {
            nextResolvedChapter = Math.min(Number(prevItem.resolvedChapter), chapter.number);
          }
        } else {
          nextStatus = requested;
          if (nextStatus === 'resolved') {
            nextResolvedChapter = chapter.number;
          }
        }

        fsItems[idx] = {
          ...prevItem,
          ...(nextStatus === 'resolved' && prevStatus !== nextStatus ? {resolvedByArchive:archiveId,previousStatus:prevStatus} : {}),
          status: nextStatus,
          resolvedChapter: nextResolvedChapter,
          resolutionNote: String(upd.resolutionNote || '').trim() || prevItem.resolutionNote,
        };
      }
    }
  }
  if (Array.isArray(diff?.newForeshadowing)) {
    const existingKeys = new Set(fsItems.map((f) => normalizeExactMemoryKey(f?.title)));
    for (const nf of diff.newForeshadowing) {
      const ntitle = String(nf?.title || '').trim();
      const nkey = normalizeExactMemoryKey(ntitle);
      if (!ntitle || !nkey || existingKeys.has(nkey)) continue;
      existingKeys.add(nkey);
      fsItems.unshift({
        id: `fs_${crypto.randomBytes(4).toString('hex')}`,
        title: ntitle,
        plantedByArchive:{id:archiveId,title:ntitle,detail:String(nf?.detail || '').trim(),
          targetChapter:nf?.targetChapter ? Math.max(chapter.number + 1, Number(nf.targetChapter)) : null},
        detail: String(nf?.detail || '').trim(),
        plantedChapter: chapter.number,
        targetChapter: nf?.targetChapter ? Math.max(chapter.number + 1, Number(nf.targetChapter)) : null,
        status: 'open',
        resolvedChapter: null,
        resolutionNote: '',
      });
    }
  }

  // Advance roadmap status without blindly auto-completing purely from char length
  const roadmap = safeJson(novel.roadmap_json || '[]', []).map((r) => {
    if (r.chapterNumber !== chapter.number) return r;
    if (r.status === 'done' || diff?.markChapterDone === true) return { ...r, status: 'done' };
    return { ...r, status: 'drafting' };
  });

  db.prepare(
    `UPDATE novels
     SET character_cards_json = ?, foreshadowing_json = ?, roadmap_json = ?, updated_at = ?
     WHERE id = ? AND user_id = ?`
  ).run(JSON.stringify(cards), JSON.stringify(fsItems), JSON.stringify(roadmap), now, novel.id, userId);

  // 4. Upsert Epistemic Matrix updates (exact key match + chapter-stamped learned_events_json)
  if (Array.isArray(diff?.epistemicUpdates)) {
    const existingEpi = db
      .prepare('SELECT * FROM novel_epistemic_facts WHERE novel_id = ? AND user_id = ?')
      .all(novel.id, userId);
    for (const ep of diff.epistemicUpdates) {
      const eid = String(ep?.id || '').trim();
      const key = String(ep?.factKey || '').trim();
      const summary = String(ep?.factSummary || '').trim();
      if (!eid && !key) continue;
      const normKey = normalizeExactMemoryKey(key);
      const found = existingEpi.find(
        (r) => (eid && r.id === eid) || (normKey && normalizeExactMemoryKey(r.fact_key) === normKey)
      );
      const newKnown = normalizeList(ep?.knownBy);
      const newUnknown = normalizeList(ep?.unknownBy).filter((n) => !newKnown.includes(n));
      const st = ['active', 'public', 'obsolete'].includes(ep?.status) ? ep.status : 'active';
      if (found) {
        let events = normalizeLearnedEvents(safeJson(found.learned_events_json || '[]', []));
        if (events.length === 0) {
          const baseChap = Math.max(1, Number(found.introduced_chapter) || 1);
          events = [
            ...safeJson(found.known_by_json || '[]', []).map((name) => ({ name, chapterNumber: baseChap, status: 'known' })),
            ...safeJson(found.unknown_by_json || '[]', []).map((name) => ({ name, chapterNumber: baseChap, status: 'unaware' })),
          ];
        }
        // Replace any prior events recorded by THIS same chapter for characters mentioned now, then append
        const touchedSet = new Set([...newKnown, ...newUnknown]);
        events = events.filter((ev) => !(ev.chapterNumber === chapter.number && touchedSet.has(ev.name)));
        for (const name of newKnown) {
          events.push({ name, chapterNumber: chapter.number, status: 'known', archiveId });
        }
        for (const name of newUnknown) {
          events.push({ name, chapterNumber: chapter.number, status: 'unaware', archiveId });
        }
        events = normalizeLearnedEvents(events);
        const latestEval = evaluateEpistemicEventsAtChapter(events, Infinity);
        const nextIntro = Math.min(Number(found.introduced_chapter || chapter.number), chapter.number);
        const history = safeJson(found.summary_history_json || '[]', []);
        if (!history.length) history.push({chapterNumber:found.introduced_chapter, summary:found.fact_summary, status:found.status});
        const versions = history.filter(h => h.chapterNumber !== chapter.number);
        const prior = history.filter(h=>h.chapterNumber<=chapter.number).at(-1);
        versions.push({chapterNumber:chapter.number, summary:summary || prior?.summary || key, status:st, archiveId});
        versions.sort((a,b)=>a.chapterNumber-b.chapterNumber);
        const latest = versions.at(-1);
        db.prepare(
          `UPDATE novel_epistemic_facts
           SET fact_summary = ?, introduced_chapter = ?, known_by_json = ?, unknown_by_json = ?, learned_events_json = ?, summary_history_json = ?, status = ?, updated_at = ?
           WHERE id = ? AND user_id = ?`
        ).run(
          latest.summary,
          nextIntro,
          JSON.stringify(latestEval.knownBy),
          JSON.stringify(latestEval.unknownBy),
          JSON.stringify(events),
          JSON.stringify(versions),
          latest.status,
          now,
          found.id,
          userId
        );
      } else if (summary) {
        const initEvents = normalizeLearnedEvents([
          ...newKnown.map((name) => ({ name, chapterNumber: chapter.number, status: 'known', archiveId })),
          ...newUnknown.map((name) => ({ name, chapterNumber: chapter.number, status: 'unaware', archiveId })),
        ]);
        const newRow = {
          id: `epi_${crypto.randomBytes(5).toString('hex')}`,
          fact_key: key,
          fact_summary: summary,
          introduced_chapter: chapter.number,
          known_by_json: JSON.stringify(newKnown),
          unknown_by_json: JSON.stringify(newUnknown),
          learned_events_json: JSON.stringify(initEvents),
          status:st,
          summary_history_json:JSON.stringify([{chapterNumber:chapter.number, summary, status:st, archiveId}]),
        };
        db.prepare(
          `INSERT INTO novel_epistemic_facts
           (id, novel_id, user_id, fact_key, fact_summary, introduced_chapter, known_by_json, unknown_by_json, learned_events_json, summary_history_json, status, updated_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
        ).run(
          newRow.id,
          novel.id,
          userId,
          key,
          summary,
          chapter.number,
          newRow.known_by_json,
          newRow.unknown_by_json,
          newRow.learned_events_json,
          newRow.summary_history_json,
          st,
          now
        );
        existingEpi.push(newRow);
      }
    }
  }

  // 5. Replace ONLY chapter's auto-extracted timeline events (preserves manual entries and anchors by chapter_id!)
  if (replacing || Array.isArray(diff?.timelineEvents)) {
    db.prepare(
      `DELETE FROM novel_timeline_events
       WHERE novel_id = ? AND user_id = ? AND source = 'auto'
         AND (chapter_id = ? OR (chapter_id = '' AND chapter_number = ?))`
    ).run(novel.id, userId, chapter.id, chapter.number);
    const insTl = db.prepare(
      `INSERT INTO novel_timeline_events
       (id, novel_id, user_id, chapter_id, chapter_number, story_time, location, summary, involved_chars_json, key_items_json, source, created_at)
       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
    );
    for (const ev of (Array.isArray(diff?.timelineEvents) ? diff.timelineEvents.slice(0,5) : [])) {
      const sum = String(ev?.summary || '').trim();
      if (!sum) continue;
      insTl.run(
        `tl_${crypto.randomBytes(5).toString('hex')}`,
        novel.id,
        userId,
        chapter.id,
        chapter.number,
        String(ev?.storyTime || '').trim(),
        String(ev?.location || '').trim(),
        sum,
        JSON.stringify(normalizeList(ev?.involvedChars)),
        JSON.stringify(normalizeList(ev?.keyItems)),
        'auto',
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

// ───────── Transactional Chapter Deletion & Cross-Table Renumbering ─────────

export function deleteChapterAndRemapMemory(chapterId, userId) {
  const existing = db
    .prepare('SELECT id, novel_id, number FROM chapters WHERE id = ? AND user_id = ?')
    .get(chapterId, userId);
  if (!existing) return { ok: false, status: 404, error: '章节不存在' };

  const allChapters = db
    .prepare('SELECT id, number FROM chapters WHERE novel_id = ? AND user_id = ? ORDER BY number ASC')
    .all(existing.novel_id, userId);
  if (allChapters.length <= 1) {
    return { ok: false, status: 400, error: '至少保留一个章节' };
  }

  const deletedNum = Number(existing.number);
  const surviving = allChapters.filter((c) => c.id !== existing.id);
  const survivingCount = surviving.length;
  const newNumberByChapterId = new Map();
  surviving.forEach((c, idx) => {
    newNumberByChapterId.set(c.id, idx + 1);
  });

  const remapNum = (n) => {
    if (n == null || !Number.isFinite(Number(n))) return null;
    const v = Number(n);
    if (v > deletedNum) return Math.max(1, v - 1);
    return Math.min(survivingCount, Math.max(1, v));
  };

  db.exec('BEGIN IMMEDIATE');
  try {
    const source = db.prepare('SELECT * FROM novels WHERE id=? AND user_id=?').get(existing.novel_id,userId);
    const clean = withoutArchive(source,userId,existing.id);
    db.prepare('UPDATE novels SET character_cards_json=?,foreshadowing_json=? WHERE id=? AND user_id=?')
      .run(clean.character_cards_json,clean.foreshadowing_json,source.id,userId);
    // 1. Delete chapter (cascades novel_memory_chunks for this chapter)
    db.prepare('DELETE FROM chapters WHERE id = ? AND user_id = ?').run(existing.id, userId);

    // 2. Delete timeline events belonging to the deleted chapter
    db.prepare(
      `DELETE FROM novel_timeline_events
       WHERE novel_id = ? AND user_id = ?
         AND (chapter_id = ? OR (chapter_id = '' AND chapter_number = ?))`
    ).run(existing.novel_id, userId, existing.id, deletedNum);

    // 3. Renumber surviving chapters & their memory chunks / anchored timeline events
    const updChap = db.prepare('UPDATE chapters SET number = ? WHERE id = ? AND user_id = ?');
    const updChunk = db.prepare('UPDATE novel_memory_chunks SET chapter_number = ? WHERE chapter_id = ? AND user_id = ?');
    const updTlById = db.prepare('UPDATE novel_timeline_events SET chapter_number = ? WHERE chapter_id = ? AND user_id = ?');
    for (const [cid, nextNum] of newNumberByChapterId.entries()) {
      updChap.run(nextNum, cid, userId);
      updChunk.run(nextNum, cid, userId);
      updTlById.run(nextNum, cid, userId);
    }

    // Legacy timeline events without chapter_id: shift chapter_number > deletedNum
    db.prepare(
      `UPDATE novel_timeline_events
       SET chapter_number = chapter_number - 1
       WHERE novel_id = ? AND user_id = ? AND chapter_id = '' AND chapter_number > ?`
    ).run(existing.novel_id, userId, deletedNum);

    // 4. Remap epistemic facts (introduced_chapter + learned_events_json)
    const epiRows = db
      .prepare('SELECT id, introduced_chapter, learned_events_json, summary_history_json FROM novel_epistemic_facts WHERE novel_id = ? AND user_id = ?')
      .all(existing.novel_id, userId);
    const updEpi = db.prepare(
      'UPDATE novel_epistemic_facts SET introduced_chapter = ?, learned_events_json = ?, summary_history_json = ?, updated_at = ? WHERE id = ? AND user_id = ?'
    );
    const now = Date.now();
    for (const row of epiRows) {
      const nextIntro = remapNum(row.introduced_chapter) || 1;
      const events = normalizeLearnedEvents(safeJson(row.learned_events_json || '[]', [])).map((ev) => ({
        ...ev,
        chapterNumber: ev.chapterNumber === 0 ? 0 : remapNum(ev.chapterNumber) || 1,
      }));
      const history = safeJson(row.summary_history_json || '[]', []).map(h => ({
        ...h, chapterNumber:remapNum(h.chapterNumber) || 1,
      }));
      updEpi.run(nextIntro, JSON.stringify(events), JSON.stringify(history), now, row.id, userId);
    }

    // 5. Remap macro arcs
    const arcRows = db
      .prepare('SELECT id, start_chapter, end_chapter FROM novel_arcs WHERE novel_id = ? AND user_id = ?')
      .all(existing.novel_id, userId);
    const updArc = db.prepare(
      'UPDATE novel_arcs SET start_chapter = ?, end_chapter = ?, updated_at = ? WHERE id = ? AND user_id = ?'
    );
    for (const arc of arcRows) {
      const nextStart = remapNum(arc.start_chapter) || 1;
      const nextEnd = Math.max(nextStart, remapNum(arc.end_chapter) || nextStart);
      updArc.run(nextStart, nextEnd, now, arc.id, userId);
    }

    // 6. Remap novel JSON fields: roadmap_json, foreshadowing_json, character_cards_json.stateHistory
    const novelRow = db
      .prepare('SELECT roadmap_json, foreshadowing_json, character_cards_json FROM novels WHERE id = ? AND user_id = ?')
      .get(existing.novel_id, userId);
    if (novelRow) {
      const roadmap = safeJson(novelRow.roadmap_json || '[]', [])
        .filter((r) => Number(r?.chapterNumber) !== deletedNum)
        .map((r) => ({
          ...r,
          chapterNumber: Number(r.chapterNumber) > deletedNum ? Number(r.chapterNumber) - 1 : Number(r.chapterNumber),
        }))
        .sort((a, b) => a.chapterNumber - b.chapterNumber);

      const fsItems = safeJson(novelRow.foreshadowing_json || '[]', []).map((f) => ({
        ...f,
        plantedChapter: remapNum(f.plantedChapter) || 1,
        targetChapter: f.targetChapter != null ? remapNum(f.targetChapter) : null,
        resolvedChapter: f.resolvedChapter != null ? remapNum(f.resolvedChapter) : null,
      }));

      const cards = safeJson(novelRow.character_cards_json || '[]', []).map((c) => {
        if (!Array.isArray(c?.stateHistory)) return c;
        const nextHistory = c.stateHistory
          .filter((h) => Number(h?.chapterNumber) !== deletedNum)
          .map((h) => ({
            ...h,
            chapterNumber:
              Number(h.chapterNumber) > deletedNum ? Number(h.chapterNumber) - 1 : Number(h.chapterNumber),
          }))
          .sort((a, b) => a.chapterNumber - b.chapterNumber);
        return { ...c, stateHistory: nextHistory };
      });

      db.prepare(
        'UPDATE novels SET roadmap_json = ?, foreshadowing_json = ?, character_cards_json = ?, updated_at = ? WHERE id = ? AND user_id = ?'
      ).run(JSON.stringify(roadmap), JSON.stringify(fsItems), JSON.stringify(cards), now, existing.novel_id, userId);
    }

    db.exec('COMMIT');
    return { ok: true, deletedChapterNumber: deletedNum, remainingCount: survivingCount };
  } catch (err) {
    db.exec('ROLLBACK');
    throw err;
  }
}
