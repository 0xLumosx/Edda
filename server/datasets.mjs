import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { DATASETS_DIR } from './db.mjs';

function recordCharLength(rec) {
  if (typeof rec.text === 'string') return rec.text.length;
  if (Array.isArray(rec.messages)) {
    return rec.messages.reduce((sum, m) => sum + String(m.content || '').length, 0);
  }
  if (Array.isArray(rec.conversations)) {
    return rec.conversations.reduce((sum, m) => sum + String(m.value || '').length, 0);
  }
  return (
    String(rec.instruction || '').length +
    String(rec.input || '').length +
    String(rec.output || '').length
  );
}

function detectFormat(records) {
  const sample = records.find((r) => r && typeof r === 'object');
  if (!sample) return 'text_cpt';
  if (Array.isArray(sample.messages)) return 'messages';
  if (Array.isArray(sample.conversations)) return 'sharegpt';
  if (typeof sample.instruction === 'string' && typeof sample.output === 'string') return 'alpaca';
  if (typeof sample.prompt === 'string' && typeof sample.completion === 'string') return 'alpaca';
  if (typeof sample.text === 'string') return 'text_cpt';
  return 'unknown';
}

function normalizeRecord(rec, format) {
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
  const chunkChars = Math.max(300, Math.min(8000, Number(options.chunkChars) || 1500));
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
      '未能识别样本结构。支持 Alpaca (instruction/output)、ShareGPT (conversations)、Messages (messages) 或纯文本 ({text}) 格式。'
    );
  }

  records = records.map((r) => normalizeRecord(r, format)).filter(Boolean);
  if (records.length === 0) {
    throw new Error('未解析出任何有效训练样本（单条文本需不少于 40 字）');
  }

  const datasetId = `ds_${crypto.randomBytes(6).toString('hex')}`;
  const userDir = path.join(DATASETS_DIR, userId);
  fs.mkdirSync(userDir, { recursive: true });
  const filePath = path.join(userDir, `${datasetId}.jsonl`);

  const jsonlBody = records.map((r) => JSON.stringify(r)).join('\n') + '\n';
  fs.writeFileSync(filePath, jsonlBody, 'utf8');

  const totalChars = records.reduce((acc, r) => acc + recordCharLength(r), 0);
  const avgChars = Math.round(totalChars / records.length);
  const preview = records.slice(0, 5);

  return {
    id: datasetId,
    name: String(name || filename || datasetId).trim(),
    filename: filename || `${datasetId}.jsonl`,
    format,
    filePath,
    sampleCount: records.length,
    totalChars,
    avgChars,
    preview,
  };
}
