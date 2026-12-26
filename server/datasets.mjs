import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { DATASETS_DIR } from './db.mjs';

function recordCharLength(rec) {
  if (typeof rec.chosen === 'string' && typeof rec.rejected === 'string') {
    return (
      String(rec.system || '').length +
      String(rec.prompt || rec.instruction || '').length +
      rec.chosen.length +
      rec.rejected.length
    );
  }
  if (typeof rec.text === 'string') return rec.text.length;
  if (Array.isArray(rec.messages)) {
    return rec.messages.reduce((sum, m) => sum + String(m.content || '').length, 0);
  }
  if (Array.isArray(rec.conversations)) {
    return rec.conversations.reduce((sum, m) => sum + String(m.value || '').length, 0);
  }
  return (
    String(rec.system || '').length +
    String(rec.instruction || '').length +
    String(rec.input || '').length +
    String(rec.output || '').length
  );
}

function detectFormat(records) {
  const sample = records.find((r) => r && typeof r === 'object');
  if (!sample) return 'text_cpt';
  if (typeof sample.chosen === 'string' && typeof sample.rejected === 'string') {
    return 'dpo_preference';
  }
  if (Array.isArray(sample.messages)) return 'messages';
  if (Array.isArray(sample.conversations)) return 'sharegpt';
  if (typeof sample.instruction === 'string' && typeof sample.output === 'string') return 'alpaca';
  if (typeof sample.prompt === 'string' && typeof sample.completion === 'string') return 'alpaca';
  if (typeof sample.text === 'string') return 'text_cpt';
  return 'unknown';
}

function normalizeRecord(rec, format) {
  if (!rec || typeof rec !== 'object') return null;
  if (format === 'dpo_preference') {
    const prompt =
      typeof rec.prompt === 'string' && rec.prompt.trim()
        ? rec.prompt.trim()
        : [String(rec.instruction || '').trim(), String(rec.input || '').trim()]
            .filter(Boolean)
            .join('\n\n');
    const chosen = String(rec.chosen || '').trim();
    const rejected = String(rec.rejected || '').trim();
    if (!prompt || !chosen || !rejected) return null;
    const out = { prompt, chosen, rejected };
    if (typeof rec.system === 'string' && rec.system.trim()) {
      out.system = rec.system.trim();
    }
    return out;
  }
  if (format === 'alpaca' && typeof rec.prompt === 'string' && typeof rec.completion === 'string') {
    return {
      instruction: rec.prompt,
      input: '',
      output: rec.completion,
    };
  }
  return rec;
}

/**
 * Splits raw novel text (.txt / .md) into clean training chunks by chapter heading
 * or target character length with optional overlap.
 */
export function chunkRawNovelText(rawText, options = {}) {
  const mode = options.splitMode === 'chapter' ? 'chapter' : 'length';
  const chunkChars = Math.max(300, Math.min(8000, Number(options.chunkChars) || 1800));
  const overlapChars = Math.max(0, Math.min(Math.floor(chunkChars / 3), Number(options.overlapChars) || 150));

  const cleaned = rawText.replace(/\r\n/g, '\n').replace(/\n{3,}/g, '\n\n').trim();
  if (!cleaned) return [];

  const blocks = [];

  if (mode === 'chapter') {
    const chapterRegex = /(?:^|\n)(第[零一二三四五六七八九十百千万0-9]+[章节回卷部][^\n]*|Chapter\s+\d+[^\n]*|#{1,3}\s+[^\n]+)/gi;
    const matches = [...cleaned.matchAll(chapterRegex)];
    if (matches.length >= 2) {
      for (let i = 0; i < matches.length; i++) {
        const start = matches[i].index ?? 0;
        const end = i + 1 < matches.length ? matches[i + 1].index : cleaned.length;
        const segment = cleaned.slice(start, end).trim();
        if (segment.length >= 80) {
          blocks.push(segment);
        }
      }
    }
  }

  // Fallback to paragraph-aware length chunking (also breaks overlong chapters cleanly)
  const sources = blocks.length > 0 ? blocks : [cleaned];
  const chunks = [];

  for (const src of sources) {
    if (src.length <= chunkChars * 1.35 && mode === 'chapter') {
      chunks.push(src);
      continue;
    }
    const paragraphs = src.split(/\n+/).map((p) => p.trim()).filter(Boolean);
    let current = '';
    for (const para of paragraphs) {
      if (current && current.length + para.length + 1 > chunkChars) {
        chunks.push(current.trim());
        const tail = overlapChars > 0 ? current.slice(-overlapChars).trim() : '';
        current = tail ? `${tail}\n${para}` : para;
      } else {
        current = current ? `${current}\n${para}` : para;
      }
    }
    if (current.trim().length >= 40) {
      chunks.push(current.trim());
    }
  }

  return chunks.map((text) => ({ text }));
}

export function saveDatasetRecords({ userId, name, filename, format, records }) {
  const cleanRecords = records.filter(Boolean);
  if (cleanRecords.length === 0) {
    throw new Error('未解析出任何有效训练样本');
  }

  const datasetId = `ds_${crypto.randomBytes(6).toString('hex')}`;
  const userDir = path.join(DATASETS_DIR, userId);
  fs.mkdirSync(userDir, { recursive: true });
  const filePath = path.join(userDir, `${datasetId}.jsonl`);

  const jsonlBody = cleanRecords.map((r) => JSON.stringify(r)).join('\n') + '\n';
  fs.writeFileSync(filePath, jsonlBody, 'utf8');

  const totalChars = cleanRecords.reduce((acc, r) => acc + recordCharLength(r), 0);
  const avgChars = Math.round(totalChars / cleanRecords.length);
  const preview = cleanRecords.slice(0, 5);

  return {
    id: datasetId,
    name: String(name || filename || datasetId).trim(),
    filename: filename || `${datasetId}.jsonl`,
    format,
    filePath,
    sampleCount: cleanRecords.length,
    totalChars,
    avgChars,
    preview,
  };
}

export function ingestDataset({ userId, name, filename, content, chunkOptions = {} }) {
  const ext = path.extname(filename || '').toLowerCase();
  const raw = String(content || '').trim();
  if (!raw) {
    throw new Error('数据集内容不能为空');
  }

  let records = [];
  let format = 'text_cpt';

  if (ext === '.jsonl') {
    const lines = raw.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
    for (let i = 0; i < lines.length; i++) {
      try {
        records.push(JSON.parse(lines[i]));
      } catch (e) {
        throw new Error(`JSONL 第 ${i + 1} 行解析失败：${e.message}`);
      }
    }
    format = detectFormat(records);
  } else if (ext === '.json') {
    let parsed;
    try {
      parsed = JSON.parse(raw);
    } catch (e) {
      throw new Error(`JSON 解析失败：${e.message}`);
    }
    if (!Array.isArray(parsed)) {
      throw new Error('JSON 数据集顶层必须是数组 ([{...}, ...])');
    }
    records = parsed;
    format = detectFormat(records);
  } else {
    // Raw novel .txt / .md -> chunk into clean JSONL CPT records
    records = chunkRawNovelText(raw, chunkOptions);
    format = 'text_cpt';
  }

  if (format === 'unknown') {
    throw new Error(
      '未能识别样本结构。支持 Alpaca (instruction/output)、ShareGPT (conversations)、Messages (messages)、DPO 偏好对 (prompt/chosen/rejected) 或纯文本 ({text}) 格式。'
    );
  }

  records = records.map((r) => normalizeRecord(r, format)).filter(Boolean);
  if (records.length === 0) {
    throw new Error('未解析出任何有效训练样本（单条文本需不少于 40 字，DPO 需包含 prompt/chosen/rejected）');
  }

  return saveDatasetRecords({ userId, name, filename, format, records });
}

/**
 * Reads paginated/filtered records from a stored JSONL dataset for full-text inspection.
 */
export function readDatasetRecords(filePath, { offset = 0, limit = 50, query = '' } = {}) {
  if (!filePath || !fs.existsSync(filePath)) {
    throw new Error('数据集文件不存在');
  }
  const raw = fs.readFileSync(filePath, 'utf8');
  const lines = raw.split(/\r?\n/).filter((l) => l.trim().length > 0);
  const total = lines.length;
  const q = String(query || '').trim().toLowerCase();

  const safeOffset = Math.max(0, Number(offset) || 0);
  const safeLimit = Math.max(1, Math.min(200, Number(limit) || 50));

  const matchedItems = [];
  let matchedCount = 0;

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    if (q && !line.toLowerCase().includes(q)) {
      continue;
    }
    if (matchedCount >= safeOffset && matchedItems.length < safeLimit) {
      try {
        matchedItems.push({ index: i, record: JSON.parse(line) });
      } catch {
        matchedItems.push({ index: i, record: { raw: line } });
      }
    }
    matchedCount += 1;
  }

  return {
    total,
    matched: matchedCount,
    offset: safeOffset,
    limit: safeLimit,
    hasMore: safeOffset + matchedItems.length < matchedCount,
    items: matchedItems,
  };
}
