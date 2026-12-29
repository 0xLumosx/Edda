import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { DATASETS_DIR } from './db.mjs';

const CHAPTER_HEADING_RE =
  /^(?:第[零一二三四五六七八九十百千万两0-9]{1,8}[章节回卷部集篇](?:[^\n，。！？“”"']{0,36})?|Chapter\s+\d+(?:[^\n。！？]{0,40})?|#{1,3}\s+.+|(?:序章|序幕|楔子|引子|尾声|终章)(?:[\s　:：\-—][^\n，。！？“”"']{0,30})?)$/i;

const CHAPTER_SPLIT_RE =
  /(?:^|\n)(第[零一二三四五六七八九十百千万两0-9]{1,8}[章节回卷部集篇](?:[^\n，。！？“”"']{0,36})?|Chapter\s+\d+(?:[^\n。！？]{0,40})?|#{1,3}\s+[^\n]+|(?:序章|序幕|楔子|引子|尾声|终章)(?:[\s　:：\-—][^\n，。！？“”"']{0,30})?)(?=\n|$)/gi;

const META_CHAPTER_TITLE_RE =
  /(?:上架感言|完本感言|完结感言|新书感言|感言单章|请假条|请假一天|请假两天|今天请假|今日请假|请假说明|作品相关|更新通知|更新说明|停更通知|断更说明|推书单章|推本书|求月票|求订阅|求首订|求全订|求推荐票|求追读|书友群|读者群|关于更新|关于本书|写在前面|写在最后|致读者|作者的话|作者有话说|防盗章|防盗版|防盗说明|替身章|占位章|抽奖活动|番外说明|修改通知|封面展示|角色楼|龙套楼|设定集汇总)/i;

const ANTI_THEFT_BODY_RE =
  /(?:本章为防盗|这是防盗|防盗章节|防盗内容|防盗版内容|订阅比例不足|购买比例不足|防盗比例|请于\s*\d+\s*(?:小时|分钟)后|将在\s*\d+\s*(?:小时|分钟)后替换|待会儿替换|稍后替换|先发后改|正文稍后|占坑待更|支持正版阅读|请支持正版订阅|盗版网站.*乱码|正版读者.*刷新)/i;

const FRONT_MATTER_SIGNAL_RE =
  /(?:内容简介|作品简介|内容提要|故事简介|文案[:：\s]|作者[:：]|书名[:：]|小说名称[:：]|本书由|版权声明|版权所有|版权归原作者|仅供学习交流|请在下载后\s*24\s*小时内删除|ISBN|出版时间|出版社|首发于|字数[:：]\s*\d|标签[:：]|主角[:：]|配角[:：]|最新章节|全文目录|正文卷|内容标签|搜索关键字|一句话简介)/i;

const FRONT_HEADER_LINE_RE =
  /^(?:【?(?:书名|小说名|作品名|作者|原著|简介|内容简介|作品简介|内容提要|文案|分类|类别|状态|字数|更新时间|最新章节|标签|主角|配角|来源|整理|校对|声明|版权|免责声明|下载地址|原文链接|本书首发)】?\s*[:：]|本书由.{0,40}(?:整理|制作|收集|提供|校对|发布|下载)|声明[:：]?.{0,50}(?:版权|24小时|学习交流|删除)|更多(?:免费|精彩|好看)?(?:小说|电子书|TXT).{0,30}|(?:TXT|电子书)?(?:下载|整理)自.{0,30}|=+.*(?:简介|目录|版权|声明).*?=+)/i;

const AUTHOR_NOTE_HEADER_RE =
  /^(?:【?\s*(?:P\.?S\.?|PS|附言|作者有话说|作者的话|作者注|作者菌|题外话|小剧场|碎碎念|说两句|唠两句|上架感言|完本感言|请假条)\s*】?\s*[:：\-—]?|（\s*(?:P\.?S\.?|PS|作者|求月票|求订阅|求推荐|求收藏|未完待续|本章完|感谢).{0,120}）|\(\s*(?:P\.?S\.?|PS|作者|求月票|求订阅|求推荐|求收藏|未完待续|本章完|感谢).{0,120}\))/i;

const AUTHOR_SOLICIT_LINE_RE =
  /(?:求月票|求推荐票|求订阅|求首订|求全订|求收藏|求追读|求打赏|求鲜花|求评价票|求票票|求书评|求扩散|投张月票|投点推荐票|给个订阅|点个收藏|加个书架|支持正版|正版订阅|今天请假|今日请假|请假一天|请假两天|明天加更|明日加更|加更规则|盟主加更|感谢.{0,30}(?:打赏|月票|推荐票|盟主|白银|黄金|订阅|支持)|书友群|读者群|企鹅群|QQ群|扣扣群|微信号|微信公众号|关注公众号|未完待续|本章完|下章预告|敬请期待|看书领红包|扫码关注)/i;

const WATERMARK_SITE_RE =
  /(?:笔趣阁|新笔趣阁|顶点小说|飘天文学|八一中文|铅笔小说|书趣阁|起点中文网|纵横中文网|飞卢小说|番茄小说网|晋江文学城|潇湘书院|17K小说|逐浪网|UU看书|69书吧|69中文|燃文小说|全本小说网|奇书网|久久小说|知轩藏书|书包网|宝书网|爱下电子书|小书亭|无错小说|免费小说网|手机看书|零点看书|看书啦|红袖添香|塔读文学|黑岩网|刺猬猫|菠萝包轻小说|精校版|精校TXT)/i;

const WATERMARK_LINE_RE =
  /(?:本书由.{0,30}(?:整理|制作|收集|提供|校对|发布)|(?:最新章节|全文阅读|无弹窗|免费阅读|手机阅读|最快更新|更多精彩小说|小说下载|TXT下载|电子书下载|记住本站域名|请记住本站|请收藏本站|一秒记住|点击下一页继续阅读|手机用户请浏览|推荐阅读[:：]|上一章.*目录.*下一章|返回书页|加入书签|投推荐票|直达底部))/i;

const URL_OR_DOMAIN_RE =
  /(?:https?:\/\/\S+|(?:w\s*w\s*w\s*[.。．]\s*)[a-z0-9\s-]{2,40}\s*[.。．]\s*(?:c\s*o\s*m|c\s*n|n\s*e\s*t|o\s*r\s*g|c\s*c|l\s*a|m\s*e|t\s*w|x\s*y\s*z|v\s*i\s*p|t\s*o\s*p|i\s*n\s*f\s*o|i\s*c\s*u)|(?<![a-z0-9])[a-z0-9-]{2,30}\.(?:com|cn|net|org|cc|la|tw|xyz|vip|top|info|icu)(?:\/[^\s，。！？；：]*)?)/gi;

const INLINE_BRACKET_WATERMARK_RE =
  /[【\[\(（][^【\[\(（）\]\)】]{2,80}(?:笔趣阁|顶点|飘天|八一中文|起点|晋江|番茄|飞卢|69书吧|UU看书|全本小说|无弹窗|最新章节|免费阅读|最快更新|记住本站|求月票|求订阅|求推荐票|求收藏|求追读|未完待续|本章完|手机阅读|精校|https?:\/\/|www\.|\.(?:com|cn|net|cc|org|xyz|vip|top))[^【\[\(（）\]\)】]{0,40}[】\]\)）]/gi;

const SEPARATOR_ONLY_RE = /^[\s　=*~_—\-·•★☆▲△■□◆◇●○※#@+\\/|:;,.，。！？]{4,}$/;

export function normalizeTags(rawTags) {
  let list = [];
  if (Array.isArray(rawTags)) {
    list = rawTags;
  } else if (typeof rawTags === 'string') {
    list = rawTags.split(/[,，、;；\n]+/);
  }
  const seen = new Set();
  const out = [];
  for (const item of list) {
    const clean = String(item || '')
      .trim()
      .replace(/^#+/, '')
      .slice(0, 32);
    if (!clean) continue;
    const key = clean.toLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);
    out.push(clean);
    if (out.length >= 12) break;
  }
  return out;
}

export function validateUtf8TextOrThrow(rawText, filename = '') {
  const str = String(rawText || '');
  if (!str) return;
  const replacementMatches = str.match(/\uFFFD/g);
  const replacementCount = replacementMatches ? replacementMatches.length : 0;
  const ratio = replacementCount / Math.max(1, str.length);
  if (replacementCount >= 8 && (ratio >= 0.002 || replacementCount >= 40)) {
    throw new Error(
      `文件「${filename || '上传内容'}」包含 ${replacementCount} 处非法字符（\\uFFFD），疑似非 UTF-8 编码（常见为 GBK/GB18030）。请先转换为 UTF-8 后再入库。`
    );
  }
}

function isGarbledOrCorruptedBlock(text) {
  const compact = text.replace(/\s+/g, '');
  if (compact.length < 40) return false;

  // Replacement characters, Private Use Area glyphs, or classic UTF-8/GBK mojibake tokens
  const replacementCount = (compact.match(/\uFFFD/g) || []).length;
  const puaCount = (compact.match(/[\uE000-\uF8FF]/g) || []).length;
  const mojibakeTokens = (compact.match(/(?:锟斤拷|烫烫烫|锘挎|Ã[\x80-\xBF]|å[\x80-\xBF]|ç[\x80-\xBF])/g) || []).length;
  if (replacementCount / compact.length > 0.015 || puaCount / compact.length > 0.03 || mojibakeTokens >= 5) {
    return true;
  }

  // Strange control characters or rare non-CJK symbol flood
  const weirdChars = (compact.match(/[\x00-\x08\x0B\x0C\x0E-\x1F\x7F\u0080-\u009F\uFFF0-\uFFFF]/g) || []).length;
  if (weirdChars / compact.length > 0.02) {
    return true;
  }

  // Anti-theft repeated filler paragraphs / lines
  const lines = text
    .split('\n')
    .map((l) => l.trim())
    .filter((l) => l.length >= 10);
  if (lines.length >= 8) {
    const uniq = new Set(lines);
    if (uniq.size / lines.length < 0.35) {
      return true;
    }
  }

  // Anti-theft sentence spam inside a single paragraph (same 12+ char clause repeated >= 5 times)
  const sentences = compact.split(/[。！？!?；;]+/).filter((s) => s.length >= 12);
  if (sentences.length >= 8) {
    const freq = new Map();
    for (const s of sentences) {
      freq.set(s, (freq.get(s) || 0) + 1);
      if (freq.get(s) >= 5 && freq.get(s) / sentences.length > 0.35) {
        return true;
      }
    }
  }

  return false;
}

function stripInlineWatermarks(line) {
  let removed = 0;
  let out = line;

  const afterBracket = out.replace(INLINE_BRACKET_WATERMARK_RE, () => {
    removed += 1;
    return '';
  });
  out = afterBracket;

  const afterUrl = out.replace(URL_OR_DOMAIN_RE, () => {
    removed += 1;
    return '';
  });
  out = afterUrl;

  return { line: out.trim(), removed };
}

function isTocBlock(lines, startIdx) {
  let count = 0;
  let j = startIdx;
  while (j < lines.length) {
    const t = lines[j].trim();
    if (!t) {
      j += 1;
      continue;
    }
    if (t.length <= 48 && (CHAPTER_HEADING_RE.test(t) || /^(?:目\s*录|正文卷|第一卷|卷[一二三四五六七八九十0-9]+)/i.test(t))) {
      count += 1;
      j += 1;
    } else {
      break;
    }
  }
  return count >= 5 ? j : -1;
}

function cleanSingleBlockLines(blockText, stats) {
  const rawLines = blockText.split('\n');
  const kept = [];
  let inTrailingAuthorNote = false;

  for (let i = 0; i < rawLines.length; i++) {
    let line = rawLines[i].replace(/[\u200B-\u200D\uFEFF\u2060]/g, '').replace(/\u3000/g, ' ').trim();
    if (!line) {
      if (kept.length > 0 && kept[kept.length - 1] !== '') kept.push('');
      continue;
    }

    if (SEPARATOR_ONLY_RE.test(line)) {
      stats.removedWatermarkLines += 1;
      continue;
    }

    // Detect standalone TOC list (5+ consecutive short chapter-only lines)
    const tocEnd = isTocBlock(rawLines, i);
    if (tocEnd !== -1) {
      stats.removedFrontMatterChars += rawLines.slice(i, tocEnd).join('\n').length;
      i = tocEnd - 1;
      continue;
    }

    // Once an explicit author-note section starts near the end of a chapter, drop trailing solicitation lines
    if (inTrailingAuthorNote) {
      if (line.length <= 260 && !CHAPTER_HEADING_RE.test(line)) {
        stats.removedAuthorNoteLines += 1;
        continue;
      }
      inTrailingAuthorNote = false;
    }

    // Drop explicit book metadata / copyright lines
    if (line.length <= 220 && FRONT_HEADER_LINE_RE.test(line)) {
      stats.removedFrontMatterChars += line.length;
      continue;
    }

    // Drop explicit author-note header lines (PS / 作者有话说 / 作者的话 / 题外话)
    if (AUTHOR_NOTE_HEADER_RE.test(line) && line.length <= 320) {
      stats.removedAuthorNoteLines += 1;
      // If we're in the final 25% of the block, treat subsequent short lines as part of the author note
      if (i >= Math.floor(rawLines.length * 0.7)) {
        inTrailingAuthorNote = true;
      }
      continue;
    }

    // Strip inline bracketed watermarks & URLs FIRST so normal prose paragraphs containing
    // an injected pirate watermark keep the real story text instead of dropping the whole line
    const inlineRes = stripInlineWatermarks(line);
    if (inlineRes.removed > 0) {
      stats.removedInlineWatermarks += inlineRes.removed;
    }
    line = inlineRes.line;
    if (!line || SEPARATOR_ONLY_RE.test(line)) {
      continue;
    }

    // Drop short solicitation / vote / leave-notice lines
    if (line.length <= 180 && AUTHOR_SOLICIT_LINE_RE.test(line)) {
      stats.removedAuthorNoteLines += 1;
      continue;
    }

    // Drop pure pirate-site watermark lines
    if (line.length <= 160 && (WATERMARK_LINE_RE.test(line) || (WATERMARK_SITE_RE.test(line) && line.length <= 90))) {
      stats.removedWatermarkLines += 1;
      continue;
    }

    // Drop anti-theft notice lines
    if (line.length <= 260 && ANTI_THEFT_BODY_RE.test(line)) {
      stats.removedWatermarkLines += 1;
      continue;
    }

    kept.push(line);
  }

  return kept.join('\n').replace(/\n{3,}/g, '\n\n').trim();
}

/**
 * Automatically cleans raw Chinese novel text (.txt / .md):
 * - Strips front-matter (book synopsis, copyright page, table of contents)
 * - Removes non-prose chapters (上架感言, 请假条, 作品相关, 推书, 防盗乱码章)
 * - Removes author notes (PS, 求月票/求订阅/加更/书友群) & pirate-site watermarks/URLs
 */
export function cleanRawNovelText(rawText, options = {}) {
  const normalized = String(rawText || '')
    .replace(/^\uFEFF/, '')
    .replace(/\r\n?/g, '\n')
    .replace(/[\u200B-\u200D\uFEFF\u2060]/g, '')
    .replace(/[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]/g, '');

  const stats = {
    enabled: options.enabled !== false,
    rawChars: normalized.length,
    cleanedChars: normalized.length,
    removedChars: 0,
    removedFrontMatterChars: 0,
    removedNoiseChapters: 0,
    removedAuthorNoteLines: 0,
    removedWatermarkLines: 0,
    removedInlineWatermarks: 0,
  };

  if (options.enabled === false) {
    return { text: normalized.replace(/\n{3,}/g, '\n\n').trim(), stats };
  }

  const matches = [...normalized.matchAll(CHAPTER_SPLIT_RE)];
  let cleanedText = '';

  if (matches.length >= 1) {
    const firstMatch = matches[0];
    const firstStart = firstMatch.index ?? 0;
    const preamble = normalized.slice(0, firstStart).trim();

    const keptChapters = [];

    // Inspect front-matter before the first chapter heading
    if (preamble) {
      const preambleLines = preamble.split('\n').map((l) => l.trim()).filter(Boolean);
      const shortLineRatio =
        preambleLines.filter((l) => l.length <= 36).length / Math.max(1, preambleLines.length);
      const looksLikeFrontMatter =
        preamble.length <= 40000 &&
        (FRONT_MATTER_SIGNAL_RE.test(preamble) ||
          (WATERMARK_SITE_RE.test(preamble) && preamble.length <= 3000) ||
          (preamble.length <= 800 && shortLineRatio >= 0.7));

      if (looksLikeFrontMatter) {
        stats.removedFrontMatterChars += preamble.length;
      } else {
        const cleanedPreamble = cleanSingleBlockLines(preamble, stats);
        if (cleanedPreamble && !isGarbledOrCorruptedBlock(cleanedPreamble)) {
          keptChapters.push(cleanedPreamble);
        }
      }
    }

    for (let i = 0; i < matches.length; i++) {
      const start = matches[i].index ?? 0;
      const end = i + 1 < matches.length ? matches[i + 1].index : normalized.length;
      const rawChapter = normalized.slice(start, end).trim();
      const firstNl = rawChapter.indexOf('\n');
      const titleLine = (firstNl === -1 ? rawChapter : rawChapter.slice(0, firstNl)).trim();
      const bodyRaw = firstNl === -1 ? '' : rawChapter.slice(firstNl + 1).trim();

      // Skip bare TOC entries (heading with almost no body text)
      if (bodyRaw.replace(/\s+/g, '').length < 30) {
        stats.removedFrontMatterChars += rawChapter.length;
        continue;
      }

      // Drop explicit meta/notice chapters (上架感言 / 请假条 / 作品相关 / 防盗章 / 作者的话)
      const isMetaTitle = META_CHAPTER_TITLE_RE.test(titleLine);
      const isPureMetaWithoutNumber =
        isMetaTitle &&
        (!/^第[零一二三四五六七八九十百千万两0-9]+[章节回]/i.test(titleLine) || bodyRaw.length < 1800);
      if (isPureMetaWithoutNumber) {
        stats.removedNoiseChapters += 1;
        continue;
      }

      // Drop explicit anti-theft or garbled chapters
      const antiTheftHits = (bodyRaw.match(new RegExp(ANTI_THEFT_BODY_RE.source, 'gi')) || []).length;
      if (antiTheftHits >= 1 && bodyRaw.length < 8000) {
        stats.removedNoiseChapters += 1;
        continue;
      }
      if (isGarbledOrCorruptedBlock(bodyRaw)) {
        stats.removedNoiseChapters += 1;
        continue;
      }

      const cleanedBody = cleanSingleBlockLines(bodyRaw, stats);
      if (cleanedBody.replace(/\s+/g, '').length < 40) {
        stats.removedNoiseChapters += 1;
        continue;
      }

      keptChapters.push(`${titleLine}\n${cleanedBody}`);
    }

    cleanedText = keptChapters.join('\n\n');
  } else {
    // Single-chapter or chapterless text
    const trimmedSingle = normalized.trim();
    const firstNl = trimmedSingle.indexOf('\n');
    const firstLine = (firstNl === -1 ? trimmedSingle : trimmedSingle.slice(0, firstNl)).trim();
    const bodyPart = firstNl === -1 ? '' : trimmedSingle.slice(firstNl + 1).trim();
    const isSingleMetaChapter =
      META_CHAPTER_TITLE_RE.test(firstLine) &&
      (!/^第[零一二三四五六七八九十百千万两0-9]+[章节回]/i.test(firstLine) || bodyPart.length < 1800);
    const isSingleAntiTheft = ANTI_THEFT_BODY_RE.test(trimmedSingle) && trimmedSingle.length < 8000;

    if (isSingleMetaChapter || isSingleAntiTheft || isGarbledOrCorruptedBlock(trimmedSingle)) {
      stats.removedNoiseChapters += 1;
      cleanedText = '';
    } else {
      cleanedText = cleanSingleBlockLines(trimmedSingle, stats);
    }
  }

  cleanedText = cleanedText.replace(/\n{3,}/g, '\n\n').trim();
  stats.cleanedChars = cleanedText.length;
  stats.removedChars = Math.max(0, stats.rawChars - stats.cleanedChars);
  return { text: cleanedText, stats };
}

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

export function normalizeParagraphBreaks(text) {
  return String(text || '')
    .replace(/\r\n?/g, '\n')
    .split(/\n+/)
    .map((p) => p.trim())
    .filter(Boolean)
    .join('\n\n');
}

function extractCleanOverlapTail(text, maxOverlapChars) {
  if (!text || maxOverlapChars <= 0) return '';
  const paras = text
    .split(/\n+/)
    .map((p) => p.trim())
    .filter(Boolean);
  if (paras.length === 0) return '';

  // Prefer accumulating whole trailing paragraphs so chunks never start mid-sentence
  const picked = [];
  let total = 0;
  const softCap = Math.round(maxOverlapChars * 1.35);
  for (let i = paras.length - 1; i >= 0; i--) {
    const p = paras[i];
    if (picked.length > 0 && total + p.length + 2 > softCap) break;
    if (picked.length === 0 && p.length > softCap) {
      // Single overlong paragraph: snap forward to the first complete sentence boundary inside the tail window
      const win = p.slice(-Math.min(p.length, Math.round(maxOverlapChars * 1.5)));
      const m = win.match(/[。！？!?…][”’」』）)]*/);
      if (m && m.index !== undefined) {
        const after = win.slice(m.index + m[0].length).trim();
        return after.length >= 20 ? after : '';
      }
      return '';
    }
    picked.unshift(p);
    total += p.length + 2;
    if (total >= maxOverlapChars) break;
  }
  return picked.join('\n\n').trim();
}

const SCENE_BREAK_LINE_RE =
  /^(?:[\s　]*(?:\*[\s　]*){3,}|[\s　]*(?:—|－|-|=|~|·|•|◆|◇|■|□|★|☆){3,}[\s　]*)$/;

export function isChapterHeadingLine(line) {
  const clean = String(line || '').trim();
  if (!clean || clean.length > 60) return false;
  return CHAPTER_HEADING_RE.test(clean);
}

export function stripLeadingChapterHeading(text) {
  const lines = String(text || '').replace(/\r\n?/g, '\n').split('\n');
  let chapterTitle = '';
  let idx = 0;
  while (idx < lines.length && !lines[idx].trim()) idx += 1;
  if (idx < lines.length && isChapterHeadingLine(lines[idx])) {
    chapterTitle = lines[idx].trim();
    idx += 1;
    while (idx < lines.length && !lines[idx].trim()) idx += 1;
  }
  return {
    chapterTitle,
    body: lines.slice(idx).join('\n').trim(),
  };
}

function deduplicateRepeatedParagraphs(text) {
  const paras = String(text || '')
    .split(/\n+/)
    .map((p) => p.trim())
    .filter(Boolean);
  const kept = [];
  const freq = new Map();
  let prevNorm = '';
  for (const p of paras) {
    const norm = p.replace(/[\s\u3000，。！？、；：“”"‘’'（）()【】\[\]]+/g, '');
    // Skip consecutive identical paragraphs (>=16 chars) or spam paragraphs repeated >3 times
    if (norm.length >= 16) {
      if (norm === prevNorm) continue;
      const cnt = (freq.get(norm) || 0) + 1;
      freq.set(norm, cnt);
      if (norm.length >= 28 && cnt > 3) continue;
    }
    prevNorm = norm;
    kept.push(p);
  }
  return kept.join('\n\n');
}

/**
 * Splits raw novel text (.txt / .md) into clean scene/paragraph-aligned chunks:
 * - Strips chapter heading lines from prose body (stores them in `chapterTitle` & `chapterStart` metadata)
 *   so SFT targets never inherit raw "第一章" headings.
 * - Respects scene breaks (*** / ---) and deduplicates repeated filler paragraphs.
 * - Defaults to zero-overlap ~1000-char scenes ideal for Scheme A style-rewrite SFT while
 *   still supporting custom overlap for CPT.
 */
export function chunkRawNovelText(rawText, options = {}) {
  const mode = options.splitMode === 'chapter' ? 'chapter' : 'length';
  const chunkChars = Math.max(300, Math.min(8000, Number(options.chunkChars) || 1000));
  const overlapChars =
    options.overlapChars === undefined || options.overlapChars === null
      ? 0
      : Math.max(0, Math.min(Math.floor(chunkChars / 3), Number(options.overlapChars) || 0));

  const cleaned = rawText.replace(/\r\n/g, '\n').replace(/\n{3,}/g, '\n\n').trim();
  if (!cleaned) return [];

  /** @type {Array<{ chapterTitle: string, body: string }>} */
  const blocks = [];

  if (mode === 'chapter') {
    const matches = [...cleaned.matchAll(CHAPTER_SPLIT_RE)];
    if (matches.length >= 2) {
      for (let i = 0; i < matches.length; i++) {
        const start = matches[i].index ?? 0;
        const end = i + 1 < matches.length ? matches[i + 1].index : cleaned.length;
        const segment = cleaned.slice(start, end).trim();
        const { chapterTitle, body } = stripLeadingChapterHeading(segment);
        const dedupedBody = deduplicateRepeatedParagraphs(body);
        if (dedupedBody.length >= 40) {
          blocks.push({ chapterTitle, body: dedupedBody });
        }
      }
    }
  }

  if (blocks.length === 0) {
    const { chapterTitle, body } = stripLeadingChapterHeading(cleaned);
    const dedupedBody = deduplicateRepeatedParagraphs(body || cleaned);
    if (dedupedBody.length >= 40) {
      blocks.push({ chapterTitle, body: dedupedBody });
    }
  }

  /** @type {Array<{ text: string, chapterTitle?: string, chapterStart?: boolean }>} */
  const chunks = [];

  for (const src of blocks) {
    const pushChunk = (txt, isFirstInChapter) => {
      const normalized = normalizeParagraphBreaks(txt);
      if (normalized.length < 40) return;
      const item = { text: normalized };
      if (src.chapterTitle) item.chapterTitle = src.chapterTitle;
      if (isFirstInChapter) item.chapterStart = true;
      chunks.push(item);
    };

    if (src.body.length <= chunkChars * 1.3 && mode === 'chapter') {
      pushChunk(src.body, true);
      continue;
    }

    const rawParas = src.body.split(/\n+/).map((p) => p.trim()).filter(Boolean);
    const chapterChunks = [];
    let current = '';

    for (const para of rawParas) {
      // Explicit scene separator inside a chapter -> flush current chunk if reasonably sized
      if (SCENE_BREAK_LINE_RE.test(para)) {
        if (current.trim().length >= Math.round(chunkChars * 0.45)) {
          chapterChunks.push(current.trim());
          current = '';
        }
        continue;
      }

      if (current && current.length + para.length + 2 > chunkChars) {
        chapterChunks.push(current.trim());
        const tail = overlapChars > 0 ? extractCleanOverlapTail(current, overlapChars) : '';
        current = tail ? `${tail}\n\n${para}` : para;
      } else {
        current = current ? `${current}\n\n${para}` : para;
      }
    }

    if (current.trim().length > 0) {
      // Merge tiny trailing orphan paragraphs (<220 chars) back into the last chunk of the same chapter
      if (
        chapterChunks.length > 0 &&
        current.trim().length < 220 &&
        chapterChunks[chapterChunks.length - 1].length + current.trim().length + 2 <= chunkChars * 1.45
      ) {
        chapterChunks[chapterChunks.length - 1] = `${chapterChunks[chapterChunks.length - 1]}\n\n${current.trim()}`;
      } else if (current.trim().length >= 60) {
        chapterChunks.push(current.trim());
      }
    }

    chapterChunks.forEach((seg, idx) => pushChunk(seg, idx === 0));
  }

  return chunks;
}

export function saveDatasetRecords({ userId, name, filename, format, records, tags = [] }) {
  const cleanRecords = records.filter(Boolean);
  if (cleanRecords.length === 0) {
    throw new Error('未解析出任何有效训练样本');
  }

  const normalizedTags = normalizeTags(tags);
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
    tags: normalizedTags,
  };
}

export function ingestDataset({
  userId,
  name,
  filename,
  content,
  tags = [],
  chunkOptions = {},
  cleanOptions = {},
}) {
  const ext = path.extname(filename || '').toLowerCase();
  const raw = String(content || '').trim();
  if (!raw) {
    throw new Error('数据集内容不能为空');
  }

  validateUtf8TextOrThrow(raw, filename || name);

  let records = [];
  let format = 'text_cpt';
  let cleaningStats = null;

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
    // Raw novel .txt / .md -> auto-clean front-matter, watermarks, author notes & anti-theft chapters, then chunk
    const cleaned = cleanRawNovelText(raw, cleanOptions);
    cleaningStats = cleaned.stats;
    if (!cleaned.text) {
      throw new Error('自动清洗后未保留有效正文（文件可能全为感言、目录、广告或乱码防盗内容）');
    }
    records = chunkRawNovelText(cleaned.text, chunkOptions);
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

  const saved = saveDatasetRecords({ userId, name, filename, format, records, tags });
  return { ...saved, cleaningStats };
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
