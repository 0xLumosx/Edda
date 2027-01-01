import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { DATASETS_DIR } from './db.mjs';

const CHAPTER_HEADING_RE =
  /^(?:第[零一二三四五六七八九十百千万两0-9]{1,8}[章节回卷部集篇](?:[^\n，。！？“”"']{0,36})?|Chapter\s+\d+(?:[^\n。！？]{0,40})?|#{1,3}\s+.+|(?:序章|序幕|楔子|引子|尾声|终章)(?:[\s　:：\-—][^\n，。！？“”"']{0,30})?)$/i;

const CHAPTER_SPLIT_RE =
  /(?:^|\n)(第[零一二三四五六七八九十百千万两0-9]{1,8}[章节回卷部集篇](?:[^\n，。！？“”"']{0,36})?|Chapter\s+\d+(?:[^\n。！？]{0,40})?|#{1,3}\s+[^\n]+|(?:序章|序幕|楔子|引子|尾声|终章)(?:[\s　:：\-—][^\n，。！？“”"']{0,30})?)(?=\n|$)/gi;

// Standalone ebook/publication non-prose section headings (prefaces, translator notes, Nobel speeches, author chronologies, publisher notes).
// Deliberately excludes real story headings such as 序章 / 序幕 / 楔子 / 引子 / 尾声 / 终章.
const PUBLICATION_META_HEADING_CORE =
  '(?:' +
  '(?:总|自|代|再版|初版|新版|重版|文库版|中文版?|中译本|译者?|原版|修订版|增订版)?序言|' +
  '(?:总|自|代|再版|初版|新版|重版|文库版|中文版?|中译本|译者?)序|' +
  '序(?!章|幕)(?:[一二三四五六七八九十0-9]{1,2}|[\\s　:：\\-—·][^\\n，。！？“”"\']{1,24})?|' +
  '跋(?:[\\s　:：\\-—·][^\\n，。！？“”"\']{1,24})?|' +
  '(?:总|自|代|再版|初版|新版|重版|文库版|中文版?|中译本|译者?|原版|修订版|增订版|编|出版)?后\\s*记|' +
  '(?:译者?|出版|编者?)?前\\s*言|导\\s*言|(?:名家|译者?|作品)?导\\s*读|(?:作品|文库版|新潮文库|名家|译者?)?解\\s*说|绪\\s*论|弁\\s*言|引\\s*言|' +
  '译者的话|译者说明|译者简介|译者小传|关于译者|译后感|译\\s*跋|' +
  '编者按|编者的话|编者序|附\\s*记|出版说明|再版说明|编辑说明|校订说明|版权说明|版权页|版权信息|图书在版编目|' +
  '关于作者|(?:作者|作家|著者)(?:简介|小传|生平|年表|年谱|传略|生平年表|创作年表)|' +
  '(?:生平|创作|作品|大事)(?:年表|年谱|简介)|' +
  '(?:[\\u4e00-\\u9fa5·]{2,6}(?:生平|创作|作品)?)?(?:年表|年谱)|' +
  '主要作品(?:目录|年表)|参考文献|延伸阅读|' +
  '[^\\n，。！？]{0,20}(?:诺贝尔文学奖|诺贝尔奖|瑞典文?学院)(?:[^\\n，。！？]{0,30})?|' +
  '(?:诺贝尔|文学奖|瑞典文?学院)?(?:授奖辞|授奖词|受奖演说|获奖演说|获奖感言|颁奖辞|颁奖词|答谢辞|答谢词)(?:[^\\n，。！？]{0,24})?|' +
  '附\\s*录(?:[一二三四五六七八九十0-9\\s　:：\\-—·][^\\n，。！？“”"\']{0,28})?' +
  ')';

const PUBLICATION_META_LINE_RE = new RegExp(
  `^[ \\t]*(?:#{1,3}[ \\t]+)?(?:【|\\[|（|\\()?[ \\t]*${PUBLICATION_META_HEADING_CORE}(?:[ \\t]*(?:[:：\\-—·][^\\n，。！？“”"']{0,24}|（[^（）\\n]{1,20}）|\\([^()\\n]{1,20}\\)))?[ \\t]*(?:】|\\]|）|\\))?[ \\t]*$`,
  'i'
);

const CHRONOLOGY_PROSE_GUARD_RE = /[他她我你这那了一张本份翻看写拿摊开桌旧新]/;
const EXPLICIT_CHRONOLOGY_HEADING_RE =
  /(?:作者|作家|著者|生平|创作|作品|大事|主要作品)(?:年表|年谱)|^(?:【|\[|（|\()?\s*(?:年表|年谱)\s*(?:】|\]|）|\))?$/;

const LITERARY_SECTION_HEADING_CORE =
  '(?:' +
  '正\\s*文(?:开始)?|' +
  '第[零一二三四五六七八九十百千万两0-9]{1,8}[章节回卷部集篇](?:[^\\n，。！？“”"\']{0,36})?|' +
  'Chapter\\s+\\d+(?:[^\\n。！？]{0,40})?|' +
  '#{1,3}\\s+[^\\n]+|' +
  '(?:序章|序幕|楔子|引子|尾声|终章)(?:[\\s　:：\\-—][^\\n，。！？“”"\']{0,30})?|' +
  '(?:上篇|中篇|下篇|上部|中部|下部|上卷|中卷|下卷|卷[一二三四五六七八九十0-9]{1,3})(?:[\\s　:：\\-—][^\\n，。！？“”"\']{0,24})?|' +
  '[一二三四五六七八九十百]{1,4}|' +
  '（[一二三四五六七八九十]{1,3}）' +
  ')';

const CLEAN_SECTION_SPLIT_RE = new RegExp(
  `(?:^|\\n)([ \\t]*(?:` +
    `${LITERARY_SECTION_HEADING_CORE}|` +
    `(?:【|\\[|（|\\()?[ \\t]*${PUBLICATION_META_HEADING_CORE}(?:[ \\t]*(?:[:：\\-—·][^\\n，。！？“”"']{0,24}|（[^（）\\n]{1,20}）|\\([^()\\n]{1,20}\\)))?[ \\t]*(?:】|\\]|）|\\))?` +
    `)[ \\t]*)(?=\\n|$)`,
  'gi'
);

const STRICT_PUBLICATION_META_TITLE_RE =
  /(?:译后记|译者后记|译者序|译者的话|译者导读|作品解说|文库版解说|文库版后记|新版后记|重版后记|诺贝尔文学奖|授奖辞|授奖词|受奖演说|获奖演说|作者年表|作家年表|生平年表|创作年表|作品年表|出版说明|出版后记|版权信息|图书在版编目)/i;

const FRONT_PREFACE_HEADING_RE =
  /^(?:【|\[|（|\()?\s*(?:(?:#{1,3}\s+)?(?:(?:总|自|代|再版|初版|新版|重版|文库版|中文版?|中译本|译者?|原版|修订版|增订版)?序言|(?:总|自|代|再版|初版|新版|重版|文库版|中文版?|中译本|译者?)序|序(?!章|幕)(?:[一二三四五六七八九十0-9]{1,2})?|(?:译者?|出版|编者?)?前\s*言|导\s*言|(?:名家|译者?|作品)?导\s*读|绪\s*论|弁\s*言|引\s*言|译者的话|译者说明|出版说明))/i;

const BARE_BODY_DIVIDER_RE = /^(?:正\s*文(?:开始)?)$/;

const NUMBERED_STORY_CHAPTER_HEADING_RE =
  /^(?:#{1,3}\s+)?(?:第[零一二三四五六七八九十百千万两0-9]{1,8}[章节回卷部集篇]|Chapter\s+\d+|CHAPTER\s+\d+)/i;

function isPublicationMetaHeading(line) {
  const clean = String(line || '').trim();
  if (!clean || clean.length > 52) return false;
  if (/[。！？!?]/.test(clean)) return false;
  // Never misclassify real numbered story chapters (e.g. "第一章 诺贝尔文学奖") as publication back-matter
  if (NUMBERED_STORY_CHAPTER_HEADING_RE.test(clean)) return false;
  if (STRICT_PUBLICATION_META_TITLE_RE.test(clean)) return true;
  if (!PUBLICATION_META_LINE_RE.test(clean)) return false;
  // Prevent short prose lines like "桌面摊着一张旧年表" from masquerading as an author chronology heading
  if (/(?:年表|年谱)/.test(clean) && !EXPLICIT_CHRONOLOGY_HEADING_RE.test(clean)) {
    const stripped = clean.replace(/^#{1,3}\s+/, '').replace(/^[【\[（(]\s*|\s*[】\]）)]$/g, '').trim();
    const prefix = stripped.replace(/(?:生平|创作|作品)?(?:年表|年谱).*$/, '');
    if (!prefix || prefix.length > 6 || CHRONOLOGY_PROSE_GUARD_RE.test(prefix)) {
      return false;
    }
  }
  return true;
}

const META_CHAPTER_TITLE_RE =
  /(?:上架感言|完本感言|完结感言|新书感言|感言单章|请假条|请假一天|请假两天|今天请假|今日请假|请假说明|作品相关|更新通知|更新说明|停更通知|断更说明|推书单章|推本书|求月票|求订阅|求首订|求全订|求推荐票|求追读|书友群|读者群|关于更新|关于本书|写在前面|写在最后|致读者|作者的话|作者有话说|防盗章|防盗版|防盗说明|替身章|占位章|抽奖活动|番外说明|修改通知|封面展示|角色楼|龙套楼|设定集汇总|序言|前言|导言|导读|译者序|译序|译者的话|译后记|译者后记|译跋|编后记|编者按|出版说明|出版后记|再版说明|版权说明|版权页|版权信息|授奖辞|授奖词|受奖演说|获奖演说|颁奖辞|颁奖词|作者简介|译者简介|作者年表|作家年表|生平年表|创作年表|作品年表|参考文献)/i;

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

const TOC_HEADER_RE =
  /^(?:#{1,3}\s+)?(?:【|\[|（|\()?\s*(?:全书|全文|作品|总|分卷|章节)?\s*(?:目\s*录|篇\s*目|索引|Contents|Table\s+of\s+Contents)\s*(?:】|\]|）|\))?\s*[:：]?$/i;

const TOC_EXPLICIT_CHAPTER_LINE_RE =
  /^(?:正文卷|第一卷|卷[一二三四五六七八九十0-9]+|第[零一二三四五六七八九十百千万两0-9]{1,8}[章节回卷部集篇]|Chapter\s+\d+|(?:上|中|下)[卷篇部])/i;

const TOC_SUBSECTION_NUM_RE =
  /^(?:[一二三四五六七八九十百]{1,4}|（[一二三四五六七八九十]{1,3}）|\([一二三四五六七八九十0-9]{1,3}\)|\d{1,3})$/;

const TOC_PAGE_NUM_SUFFIX_RE = /(?:\s*(?:\.{2,}|…+|—+|-+|·{2,})\s*|\s{2,})\d{1,5}\s*$/;

const TOC_PROSE_PUNCT_RE = /[。！？!?，；“”‘’「」『』,;]/;

const TOC_NARRATIVE_SENTENCE_RE = /[他她我你][说问道看笑哭走站坐抬头低头转身停住觉得认为知道]/;

function normalizeCleanLine(rawLine) {
  return String(rawLine || '')
    .replace(/[\u200B-\u200D\uFEFF\u2060]/g, '')
    .replace(/\u3000/g, ' ')
    .trim();
}

function isUnnumberedTocEntryLine(rawLine) {
  const t = normalizeCleanLine(rawLine);
  if (!t || SEPARATOR_ONLY_RE.test(t)) return false;
  if (TOC_HEADER_RE.test(t) || CHAPTER_HEADING_RE.test(t) || TOC_SUBSECTION_NUM_RE.test(t)) {
    return true;
  }
  if (t.length > 48) return false;
  const body = t.replace(TOC_PAGE_NUM_SUFFIX_RE, '').trim();
  if (!body) return false;
  // Real prose/dialogue sentences contain sentence-ending/clause punctuation or quotation marks; TOC titles do not
  if (TOC_PROSE_PUNCT_RE.test(body)) return false;
  const compactLen = body.replace(/\s+/g, '').length;
  return compactLen >= 1 && compactLen <= 28;
}

function findTocBlockEnd(lines, startIdx, { allowFrontHeaderless = false, allLinesFreq = null } = {}) {
  const first = normalizeCleanLine(lines[startIdx]);
  if (!first || !isUnnumberedTocEntryLine(first)) return -1;

  const hasExplicitTocHeader = TOC_HEADER_RE.test(first);
  const entryIndices = [];
  const entryTexts = [];
  let emptyRun = 0;
  let j = startIdx;

  while (j < lines.length) {
    const t = normalizeCleanLine(lines[j]);
    if (!t) {
      emptyRun += 1;
      // Stop if separated by a huge multi-blank gap unless explicit TOC header just started
      if (emptyRun > 4 && entryIndices.length >= 2) break;
      j += 1;
      continue;
    }
    if (!isUnnumberedTocEntryLine(t)) {
      break;
    }
    emptyRun = 0;
    entryIndices.push(j);
    entryTexts.push(t);
    j += 1;
  }

  if (entryIndices.length < 5) return -1;

  // Classify run against 3 high-precision TOC signatures
  const explicitChapterCount = entryTexts.filter(
    (t) => CHAPTER_HEADING_RE.test(t) || TOC_HEADER_RE.test(t) || TOC_EXPLICIT_CHAPTER_LINE_RE.test(t)
  ).length;

  const bodyEntries = hasExplicitTocHeader ? entryTexts.slice(1) : entryTexts;
  const compactLens = bodyEntries.map((t) => t.replace(TOC_PAGE_NUM_SUFFIX_RE, '').replace(/\s+/g, '').length);
  const avgCompactLen =
    compactLens.reduce((sum, n) => sum + n, 0) / Math.max(1, compactLens.length);
  const narrativeHits = bodyEntries.filter((t) => TOC_NARRATIVE_SENTENCE_RE.test(t)).length;

  let matched = false;
  if (explicitChapterCount >= 5 && explicitChapterCount / entryTexts.length >= 0.7) {
    // 1. Standard numbered-chapter TOC block
    matched = true;
  } else if (hasExplicitTocHeader && bodyEntries.length >= 4 && avgCompactLen <= 16) {
    // 2. Explicit "目录 / 篇目 / Contents" header followed by unnumbered story/chapter titles
    matched = true;
  } else if (
    entryTexts.length >= 8 &&
    avgCompactLen <= 12 &&
    narrativeHits / Math.max(1, bodyEntries.length) < 0.2
  ) {
    // 3. Headerless full-page ebook TOC (e.g. anthology titles "社 戏 / 一件小事 / 孤独者 一 / 二 / 三 ...")
    if (allowFrontHeaderless) {
      matched = true;
    } else if (entryTexts.length >= 12 && avgCompactLen <= 10) {
      const structuralSignals = bodyEntries.filter(
        (t) =>
          TOC_SUBSECTION_NUM_RE.test(t) ||
          TOC_PAGE_NUM_SUFFIX_RE.test(t) ||
          TOC_EXPLICIT_CHAPTER_LINE_RE.test(t)
      ).length;
      let repeatedInDoc = 0;
      if (allLinesFreq) {
        const seenKeys = new Set();
        for (const t of bodyEntries) {
          const key = t.replace(TOC_PAGE_NUM_SUFFIX_RE, '').replace(/\s+/g, '');
          if (key.length >= 2 && !seenKeys.has(key)) {
            seenKeys.add(key);
            if ((allLinesFreq.get(key) || 0) >= 2) repeatedInDoc += 1;
          }
        }
      }
      if (structuralSignals >= 2 || repeatedInDoc >= 2) {
        matched = true;
      }
    }
  }

  if (!matched) return -1;

  // Boundary preservation: if real prose immediately follows the TOC block and the last line of the run
  // is an explicit story chapter heading (e.g. "第一章 科学边界") or publication meta heading (e.g. "序言"),
  // back up 1 line so that heading remains attached to its actual body section below.
  let nextNonEmpty = j;
  while (nextNonEmpty < lines.length && !normalizeCleanLine(lines[nextNonEmpty])) {
    nextNonEmpty += 1;
  }
  let endEntryPos = entryIndices.length - 1;
  if (nextNonEmpty < lines.length && endEntryPos >= 4) {
    const lastLine = entryTexts[endEntryPos];
    const minRemaining = hasExplicitTocHeader ? 4 : 5;
    if (
      endEntryPos >= minRemaining &&
      (CHAPTER_HEADING_RE.test(lastLine) || isPublicationMetaHeading(lastLine))
    ) {
      endEntryPos -= 1;
    }
  }

  return entryIndices[endEntryPos] + 1;
}

function isTocBlock(lines, startIdx) {
  return findTocBlockEnd(lines, startIdx, { allowFrontHeaderless: false });
}

function stripFullPageTocBlocks(text, stats) {
  const lines = String(text || '').split('\n');
  const lineFreq = new Map();
  for (const raw of lines) {
    const key = normalizeCleanLine(raw).replace(TOC_PAGE_NUM_SUFFIX_RE, '').replace(/\s+/g, '');
    if (key.length >= 2 && key.length <= 24) {
      lineFreq.set(key, (lineFreq.get(key) || 0) + 1);
    }
  }

  const kept = [];
  let keptProseChars = 0;
  for (let i = 0; i < lines.length; i++) {
    const trimmed = normalizeCleanLine(lines[i]);
    if (!trimmed) {
      kept.push(lines[i]);
      continue;
    }
    const tocEnd = findTocBlockEnd(lines, i, {
      allowFrontHeaderless: keptProseChars <= 2500,
      allLinesFreq: lineFreq,
    });
    if (tocEnd !== -1) {
      stats.removedFrontMatterChars += lines.slice(i, tocEnd).join('\n').length;
      i = tocEnd - 1;
      continue;
    }
    kept.push(lines[i]);
    if (TOC_PROSE_PUNCT_RE.test(trimmed) || trimmed.length >= 30) {
      keptProseChars += trimmed.length;
    }
  }
  return kept.join('\n').replace(/\n{3,}/g, '\n\n').trim();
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
  // A replacement glyph should go to OCR review, not erase an entire short chapter.
  const isCorrupted = text => isGarbledOrCorruptedBlock(options.reviewOCR ? text.replace(/[\p{Co}�]/gu,'□') : text);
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

  // Strip full-page ebook TOC blocks (numbered or unnumbered anthology title lists, with or without "目录")
  // BEFORE section splitting so standalone numerals ("一/二/三") inside a TOC cannot fragment the TOC.
  const preCleaned = stripFullPageTocBlocks(normalized, stats);

  const rawMatches = [...preCleaned.matchAll(CLEAN_SECTION_SPLIT_RE)];
  // Filter out false-positive matches (such as unpunctuated prose lines ending in 年表)
  const matches = rawMatches.filter((m) => {
    const heading = String(m[1] || '').trim();
    if (!heading) return false;
    if (
      CHAPTER_HEADING_RE.test(heading) ||
      BARE_BODY_DIVIDER_RE.test(heading) ||
      /^(?:[一二三四五六七八九十百]{1,4}|（[一二三四五六七八九十]{1,3}）|(?:上篇|中篇|下篇|上部|中部|下部|上卷|中卷|下卷|卷[一二三四五六七八九十0-9]{1,3})(?:[\s　:：\-—][^\n，。！？“”"']{0,24})?)$/.test(
        heading
      )
    ) {
      return true;
    }
    return isPublicationMetaHeading(heading);
  });
  let cleanedText = '';

  if (matches.length >= 1) {
    const firstMatch = matches[0];
    const firstStart = firstMatch.index ?? 0;
    const firstHeading = String(firstMatch[1] || '').trim();
    const firstIsPubMeta = isPublicationMetaHeading(firstHeading);
    const preamble = preCleaned.slice(0, firstStart).trim();

    const keptChapters = [];

    // Inspect front-matter before the first chapter/meta heading.
    // Guard: never wipe a long chapterless/dialogue-heavy novella before a trailing 译后记/作者年表
    // just because a word like "出版社" appears inside story dialogue or short dialogue lines raise shortLineRatio.
    if (preamble) {
      const preambleLines = preamble.split('\n').map((l) => l.trim()).filter(Boolean);
      const shortLineRatio =
        preambleLines.filter((l) => l.length <= 36).length / Math.max(1, preambleLines.length);
      const preambleHead = preamble.slice(0, 1500);
      const hasProsePunctuation = (preamble.match(/[。！？“”「」『』]/g) || []).length >= 20;
      const looksLikeChapterlessBody =
        firstIsPubMeta && preamble.length > 1800 && (hasProsePunctuation || shortLineRatio < 0.65);
      const looksLikeFrontMatter =
        !looksLikeChapterlessBody &&
        ((preamble.length <= 6000 &&
          (FRONT_MATTER_SIGNAL_RE.test(preambleHead) ||
            (WATERMARK_SITE_RE.test(preamble) && preamble.length <= 3000) ||
            (preamble.length <= 800 && shortLineRatio >= 0.7))) ||
          (!firstIsPubMeta &&
            preamble.length <= 40000 &&
            shortLineRatio >= 0.72 &&
            FRONT_MATTER_SIGNAL_RE.test(preambleHead)));

      if (looksLikeFrontMatter) {
        stats.removedFrontMatterChars += preamble.length;
      } else {
        const cleanedPreamble = cleanSingleBlockLines(preamble, stats);
        if (cleanedPreamble && !isCorrupted(cleanedPreamble)) {
          keptChapters.push(cleanedPreamble);
        }
      }
    }

    const hasExplicitStoryHeading = matches.some((m) => !isPublicationMetaHeading(String(m[1] || '').trim()));

    for (let i = 0; i < matches.length; i++) {
      const start = matches[i].index ?? 0;
      const end = i + 1 < matches.length ? matches[i + 1].index : preCleaned.length;
      const rawChapter = preCleaned.slice(start, end).trim();
      const firstNl = rawChapter.indexOf('\n');
      const titleLine = (firstNl === -1 ? rawChapter : rawChapter.slice(0, firstNl)).trim();
      const bodyRaw = firstNl === -1 ? '' : rawChapter.slice(firstNl + 1).trim();

      // Skip bare TOC entries (heading with almost no body text)
      if (bodyRaw.replace(/\s+/g, '').length < 30) {
        stats.removedFrontMatterChars += rawChapter.length;
        continue;
      }

      // Drop explicit publication meta sections (序言 / 前言 / 译者序 / 译后记 / 诺贝尔文学奖授奖辞 / 作者年表 / 出版说明)
      // and web-novel meta/notice chapters (上架感言 / 请假条 / 作品相关 / 防盗章 / 作者的话)
      const isPubMetaTitle = isPublicationMetaHeading(titleLine);
      const isMetaTitle = META_CHAPTER_TITLE_RE.test(titleLine);
      const isFrontPreface = FRONT_PREFACE_HEADING_RE.test(titleLine);
      // Safety valve: if a book has NO chapter/section headings at all and a front preface heading (序言/前言)
      // stretches >20,000 chars, it has likely swallowed an unheaded novella body — do not wipe the entire book.
      const swallowedUnheadedNovel =
        isFrontPreface && !hasExplicitStoryHeading && bodyRaw.length > 20000;
      const isPureMetaWithoutNumber =
        !swallowedUnheadedNovel &&
        (isPubMetaTitle ||
          (isMetaTitle &&
            (!/^第[零一二三四五六七八九十百千万两0-9]+[章节回]/i.test(titleLine) || bodyRaw.length < 1800)));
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
      if (isCorrupted(bodyRaw)) {
        stats.removedNoiseChapters += 1;
        continue;
      }

      const cleanedBody = cleanSingleBlockLines(bodyRaw, stats);
      if (cleanedBody.replace(/\s+/g, '').length < 40) {
        stats.removedNoiseChapters += 1;
        continue;
      }

      if (BARE_BODY_DIVIDER_RE.test(titleLine) || swallowedUnheadedNovel) {
        keptChapters.push(cleanedBody);
      } else {
        keptChapters.push(`${titleLine}\n${cleanedBody}`);
      }
    }

    cleanedText = keptChapters.join('\n\n');
  } else {
    // Single-chapter or chapterless text
    const trimmedSingle = preCleaned.trim();
    const firstNl = trimmedSingle.indexOf('\n');
    const firstLine = (firstNl === -1 ? trimmedSingle : trimmedSingle.slice(0, firstNl)).trim();
    const bodyPart = firstNl === -1 ? '' : trimmedSingle.slice(firstNl + 1).trim();
    const isSingleMetaChapter =
      isPublicationMetaHeading(firstLine) ||
      (META_CHAPTER_TITLE_RE.test(firstLine) &&
        (!/^第[零一二三四五六七八九十百千万两0-9]+[章节回]/i.test(firstLine) || bodyPart.length < 1800));
    const isSingleAntiTheft = ANTI_THEFT_BODY_RE.test(trimmedSingle) && trimmedSingle.length < 8000;

    if (isSingleMetaChapter || isSingleAntiTheft || isCorrupted(trimmedSingle)) {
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

function buildLowerKeyMap(rec) {
  const map = Object.create(null);
  if (!rec || typeof rec !== 'object' || Array.isArray(rec)) return map;
  for (const [k, v] of Object.entries(rec)) {
    const lk = String(k).toLowerCase();
    // Exact lowercase keys take precedence over uppercase variants if both exist
    if (!(lk in map) || k === lk) {
      map[lk] = v;
    }
  }
  return map;
}

function getStringField(lk, ...names) {
  for (const name of names) {
    if (typeof lk[name] === 'string') {
      const trimmed = lk[name].trim();
      if (trimmed) return trimmed;
    }
  }
  return '';
}

function hasStringKey(lk, ...names) {
  return names.some((name) => typeof lk[name] === 'string');
}

/**
 * Strips ChatGLM / LuXun-GPT style `Instruction: ...\nInput: ...\nAnswer: ` wrappers
 * from `context` fields so normalized records are clean Alpaca/SFT structures.
 */
export function parseContextWrapper(rawContext) {
  let text = String(rawContext || '').replace(/\r\n?/g, '\n').trim();
  if (!text) return { instruction: '', input: '' };

  // Strip trailing prompt suffix like "Answer:", "Response:", "Output:"
  text = text.replace(/(?:^|\n)[ \t]*(?:Answer|Response|Output)[ \t]*[:：][ \t]*$/i, '').trim();

  const instMatch = text.match(/^Instruction[ \t]*[:：][ \t]*([\s\S]*?)(?:\n[ \t]*Input[ \t]*[:：][ \t]*([\s\S]*))?$/i);
  if (instMatch) {
    let instruction = (instMatch[1] || '').trim();
    let input = (instMatch[2] || '').trim();
    if (!instruction && input) {
      instruction = input;
      input = '';
    }
    return { instruction, input };
  }

  const inputOnlyMatch = text.match(/^Input[ \t]*[:：][ \t]*([\s\S]*)$/i);
  if (inputOnlyMatch) {
    return { instruction: (inputOnlyMatch[1] || '').trim(), input: '' };
  }

  return { instruction: text, input: '' };
}

function normalizeMessageTurns(rawMessages) {
  const roleMap = {
    system: 'system',
    user: 'user',
    human: 'user',
    assistant: 'assistant',
    gpt: 'assistant',
    model: 'assistant',
  };
  const out = [];
  for (const turn of rawMessages) {
    if (!turn || typeof turn !== 'object') continue;
    const lk = buildLowerKeyMap(turn);
    const rawRole = getStringField(lk, 'role', 'from').toLowerCase();
    const role = roleMap[rawRole];
    const content = typeof lk.content === 'string' ? lk.content : typeof lk.value === 'string' ? lk.value : '';
    if (role && content.trim()) {
      out.push({ role, content });
    }
  }
  return out;
}

function normalizeSharegptTurns(rawConversations) {
  const out = [];
  let hasAssistant = false;
  for (const turn of rawConversations) {
    if (!turn || typeof turn !== 'object') continue;
    const lk = buildLowerKeyMap(turn);
    const from = getStringField(lk, 'from', 'role');
    const value = typeof lk.value === 'string' ? lk.value : typeof lk.content === 'string' ? lk.content : '';
    const lowerFrom = from.toLowerCase();
    if (!from || !value.trim()) continue;
    if (lowerFrom === 'gpt' || lowerFrom === 'assistant' || lowerFrom === 'model') {
      hasAssistant = true;
    }
    out.push({ from, value });
  }
  return hasAssistant ? out : [];
}

/**
 * Classifies and normalizes a single JSONL/JSON record across all supported schemas,
 * including case-insensitive Alpaca/Input-Output/Question-Answer/Prompt-Completion and context/target.
 */
export function classifyAndNormalizeRecord(rec) {
  if (!rec || typeof rec !== 'object' || Array.isArray(rec)) {
    return { kind: 'unknown', record: null };
  }
  const lk = buildLowerKeyMap(rec);

  // 1. DPO preference pair
  if (hasStringKey(lk, 'chosen') && hasStringKey(lk, 'rejected')) {
    const parsedCtx = parseContextWrapper(getStringField(lk, 'context'));
    const ctxPrompt = [parsedCtx.instruction, parsedCtx.input].filter(Boolean).join('\n\n');
    const prompt =
      getStringField(lk, 'prompt') ||
      [getStringField(lk, 'instruction'), getStringField(lk, 'input')].filter(Boolean).join('\n\n') ||
      ctxPrompt ||
      getStringField(lk, 'question', 'query');
    const chosen = getStringField(lk, 'chosen');
    const rejected = getStringField(lk, 'rejected');
    if (!prompt || !chosen || !rejected) return { kind: 'dpo_preference', record: null };
    const out = { prompt, chosen, rejected };
    const system = getStringField(lk, 'system');
    if (system) out.system = system;
    return { kind: 'dpo_preference', record: out };
  }

  // 2. OpenAI messages array (require final effective turn = assistant AND at least one preceding user turn)
  if (Array.isArray(lk.messages)) {
    const msgs = normalizeMessageTurns(lk.messages);
    const valid = msgs.length >= 2 && msgs[msgs.length - 1].role === 'assistant' && msgs.slice(0, -1).some((m) => m.role === 'user');
    return { kind: 'messages', record: valid ? { messages: msgs } : null };
  }

  // 3. ShareGPT conversations array (require final effective turn = gpt/assistant/model AND at least one preceding human/user turn)
  if (Array.isArray(lk.conversations)) {
    const convs = normalizeSharegptTurns(lk.conversations);
    const isAsstTurn = (t) => ['gpt', 'assistant', 'model'].includes(String(t?.from || '').toLowerCase());
    const isUserTurn = (t) => ['human', 'user'].includes(String(t?.from || '').toLowerCase());
    const valid = convs.length >= 2 && isAsstTurn(convs[convs.length - 1]) && convs.slice(0, -1).some(isUserTurn);
    return { kind: 'sharegpt', record: valid ? { conversations: convs } : null };
  }

  // 4. Alpaca & SFT pair variants (case-insensitive)
  const system = getStringField(lk, 'system');
  let instruction = '';
  let input = '';
  let output = '';
  let matchedSftPair = false;

  if (hasStringKey(lk, 'instruction') && hasStringKey(lk, 'output', 'response', 'completion', 'target', 'answer')) {
    instruction = getStringField(lk, 'instruction');
    input = getStringField(lk, 'input', 'context');
    output = getStringField(lk, 'output', 'response', 'completion', 'target', 'answer');
    matchedSftPair = true;
  } else if (hasStringKey(lk, 'question') && hasStringKey(lk, 'answer', 'response', 'output', 'target')) {
    instruction = getStringField(lk, 'question');
    input = getStringField(lk, 'context', 'input');
    output = getStringField(lk, 'answer', 'response', 'output', 'target');
    matchedSftPair = true;
  } else if (hasStringKey(lk, 'query') && hasStringKey(lk, 'response', 'answer', 'output', 'target')) {
    instruction = getStringField(lk, 'query');
    input = getStringField(lk, 'context', 'input');
    output = getStringField(lk, 'response', 'answer', 'output', 'target');
    matchedSftPair = true;
  } else if (hasStringKey(lk, 'prompt') && hasStringKey(lk, 'completion', 'response', 'output', 'target', 'answer')) {
    instruction = getStringField(lk, 'prompt');
    input = getStringField(lk, 'input', 'context');
    output = getStringField(lk, 'completion', 'response', 'output', 'target', 'answer');
    matchedSftPair = true;
  } else if (hasStringKey(lk, 'context') && hasStringKey(lk, 'target', 'output', 'response', 'answer', 'completion')) {
    const parsed = parseContextWrapper(getStringField(lk, 'context'));
    instruction = parsed.instruction;
    input = parsed.input;
    output = getStringField(lk, 'target', 'output', 'response', 'answer', 'completion');
    matchedSftPair = true;
  } else if (hasStringKey(lk, 'input') && hasStringKey(lk, 'output', 'response', 'target', 'answer', 'completion')) {
    instruction = getStringField(lk, 'input');
    input = '';
    output = getStringField(lk, 'output', 'response', 'target', 'answer', 'completion');
    matchedSftPair = true;
  } else if (hasStringKey(lk, 'user', 'human') && hasStringKey(lk, 'assistant', 'gpt', 'model', 'output', 'response')) {
    instruction = getStringField(lk, 'user', 'human');
    input = '';
    output = getStringField(lk, 'assistant', 'gpt', 'model', 'output', 'response');
    matchedSftPair = true;
  }

  if (matchedSftPair) {
    if (!instruction && input) {
      instruction = input;
      input = '';
    }
    if (!output) return { kind: 'alpaca', record: null };
    const out = system ? { system, instruction, input, output } : { instruction, input, output };
    return { kind: 'alpaca', record: out };
  }

  // 5. Raw CPT text
  if (hasStringKey(lk, 'text') || hasStringKey(lk, 'content')) {
    const text = getStringField(lk, 'text', 'content');
    if (!text) return { kind: 'text_cpt', record: null };
    const out = { text };
    if (typeof rec.chapterTitle === 'string' && rec.chapterTitle) out.chapterTitle = rec.chapterTitle;
    if (rec.chapterStart === true) out.chapterStart = true;
    return { kind: 'text_cpt', record: out };
  }

  return { kind: 'unknown', record: null };
}

function toUnifiedMessagesRecord(kind, rec) {
  if (!rec) return null;
  if (kind === 'messages') return rec;
  if (kind === 'sharegpt') {
    const msgs = normalizeMessageTurns(rec.conversations || []);
    return msgs.some((m) => m.role === 'assistant') ? { messages: msgs } : null;
  }
  if (kind === 'alpaca') {
    const msgs = [];
    if (rec.system) msgs.push({ role: 'system', content: rec.system });
    const userTxt = [rec.instruction, rec.input].filter(Boolean).join('\n\n').trim() || '请续写小说正文。';
    msgs.push({ role: 'user', content: userTxt });
    msgs.push({ role: 'assistant', content: rec.output });
    return { messages: msgs };
  }
  if (kind === 'text_cpt') {
    return {
      messages: [
        { role: 'user', content: '请撰写一段高质量中文小说正文。' },
        { role: 'assistant', content: rec.text },
      ],
    };
  }
  return null;
}

export function detectAndNormalizeRecords(rawRecords) {
  const list = Array.isArray(rawRecords) ? rawRecords : [];
  if (list.some(row => row?.sftBudget)) throw new Error('已计量的提炼样本请直接使用原数据集，不能按普通消息重新导入');
  if (list.some(row => row?.edda?.plan)) throw new Error('不能把已分组数据作为普通样本导入。请用原文重建作品分组。');
  const classified = [];
  const recognizedKinds = new Set();
  const validKinds = new Set();
  const sampleKeys = new Set();

  for (const rec of list) {
    if (rec && typeof rec === 'object' && !Array.isArray(rec) && sampleKeys.size < 12) {
      for (const k of Object.keys(rec)) {
        sampleKeys.add(k);
        if (sampleKeys.size >= 12) break;
      }
    }
    const item = classifyAndNormalizeRecord(rec);
    if (item.kind !== 'unknown') {
      recognizedKinds.add(item.kind);
      if (item.record) {
        validKinds.add(item.kind);
        classified.push(item);
      }
    }
  }

  if (recognizedKinds.size === 0) {
    return {
      format: 'unknown',
      records: [],
      detectedKeys: [...sampleKeys],
    };
  }

  const activeKinds = validKinds.size > 0 ? validKinds : recognizedKinds;

  if (activeKinds.has('dpo_preference') && activeKinds.size > 1) {
    throw new Error('检测到 DPO 偏好对与其他 SFT/纯文本格式混排，无法合并为同一份训练集，请分开入库。');
  }

  if (activeKinds.size === 1) {
    return {
      format: [...activeKinds][0],
      records: classified.map((c) => c.record),
      detectedKeys: [...sampleKeys],
    };
  }

  // Heterogeneous SFT / JSONL merge (e.g. messages + alpaca/context-target/Input-Output/sharegpt):
  // normalize every record into canonical `messages` so character stats and training are 100% consistent.
  const unified = classified
    .map((c) => toUnifiedMessagesRecord(c.kind, c.record))
    .filter(Boolean);
  return {
    format: 'messages',
    records: unified,
    detectedKeys: [...sampleKeys],
  };
}

function recordCharLength(rec) {
  if (!rec || typeof rec !== 'object') return 0;
  const lk = buildLowerKeyMap(rec);
  if (typeof lk.chosen === 'string' && typeof lk.rejected === 'string') {
    return (
      String(lk.system || '').length +
      String(lk.prompt || lk.instruction || lk.context || '').length +
      lk.chosen.length +
      lk.rejected.length
    );
  }
  if (typeof lk.text === 'string') return lk.text.length;
  if (Array.isArray(lk.messages)) {
    return lk.messages.reduce((sum, m) => sum + String(m?.content || m?.value || '').length, 0);
  }
  if (Array.isArray(lk.conversations)) {
    return lk.conversations.reduce((sum, m) => sum + String(m?.value || m?.content || '').length, 0);
  }
  return (
    String(lk.system || '').length +
    String(lk.instruction || lk.question || lk.query || lk.prompt || lk.context || lk.user || lk.human || '').length +
    String(lk.input || '').length +
    String(lk.output || lk.target || lk.completion || lk.response || lk.answer || lk.assistant || lk.gpt || '').length
  );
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
  const preserve = options.preserveText === true;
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
    if (matches.length >= 2 || (preserve && matches.length)) {
      const lead = cleaned.slice(0,matches[0].index).trim();
      if (preserve && lead) blocks.push({chapterTitle:'',body:lead});
      for (let i = 0; i < matches.length; i++) {
        const start = matches[i].index ?? 0;
        const end = i + 1 < matches.length ? matches[i + 1].index : cleaned.length;
        const segment = cleaned.slice(start, end).trim();
        const { chapterTitle, body } = stripLeadingChapterHeading(segment);
        const dedupedBody = preserve ? body : deduplicateRepeatedParagraphs(body);
        if (dedupedBody.length >= (preserve ? 1 : 40)) {
          blocks.push({ chapterTitle, body: dedupedBody });
        }
      }
    }
  }

  if (blocks.length === 0) {
    const { chapterTitle, body } = stripLeadingChapterHeading(cleaned);
    const dedupedBody = preserve ? (body || cleaned) : deduplicateRepeatedParagraphs(body || cleaned);
    if (dedupedBody.length >= (preserve ? 1 : 40)) {
      blocks.push({ chapterTitle, body: dedupedBody });
    }
  }

  /** @type {Array<{ text: string, chapterTitle?: string, chapterStart?: boolean }>} */
  const chunks = [];

  for (const src of blocks) {
    const pushChunk = (txt, isFirstInChapter) => {
      const normalized = normalizeParagraphBreaks(txt);
      if (normalized.length < (preserve ? 1 : 40)) return;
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
    const splitLongPara = (para) => {
      if (para.length <= Math.round(chunkChars * 1.35)) return [para];
      const sents = para.match(/[^。！？!?]+[。！？!?]+[”’」』）)]*|[^。！？!?]+$/g) || [para];
      const parts = [];
      let b = '';
      for (const s of sents) {
        if (b && b.length + s.length > chunkChars) {
          parts.push(b.trim());
          b = s;
        } else {
          b += s;
        }
      }
      if (b.trim()) parts.push(b.trim());
      return parts;
    };
    const expandedParas = rawParas.flatMap((p) => (SCENE_BREAK_LINE_RE.test(p) ? [p] : splitLongPara(p)));
    const chapterChunks = [];
    let current = '';

    for (const para of expandedParas) {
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
      } else if (preserve || current.trim().length >= 60) {
        chapterChunks.push(current.trim());
      }
    }

    chapterChunks.forEach((seg, idx) => pushChunk(seg, idx === 0));
  }

  return chunks;
}

export const newDatasetId = () => `ds_${crypto.randomBytes(6).toString('hex')}`;

export function saveDatasetRecords({ userId, name, filename, format, records, tags = [] }, datasetId = newDatasetId()) {
  const cleanRecords = records.filter(Boolean);
  if (cleanRecords.length === 0) {
    throw new Error('未解析出任何有效训练样本');
  }

  const normalizedTags = normalizeTags(tags);
  if (!/^ds_[0-9a-f]{12}$/.test(datasetId)) throw Error('训练副本 ID 无效');
  const userDir = path.join(DATASETS_DIR, userId);
  fs.mkdirSync(userDir, { recursive: true });
  const filePath = path.join(userDir, `${datasetId}.jsonl`);

  const jsonlBody = cleanRecords.map((r) => JSON.stringify(r)).join('\n') + '\n';
  fs.writeFileSync(filePath, jsonlBody, {encoding:'utf8',flag:'wx'});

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

export function originalFiles(filePath) {
  const manifest=filePath+'.originals/manifest.json';
  return fs.existsSync(manifest)?JSON.parse(fs.readFileSync(manifest,'utf8')):[];
}

export function ingestDataset({
  originals,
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
  let detectedKeys = [];

  if (ext === '.jsonl') {
    const lines = raw
      .split(/\r?\n/)
      .map((l) => l.replace(/^\uFEFF/, '').trim())
      .filter(Boolean);
    const parsedLines = [];
    for (let i = 0; i < lines.length; i++) {
      try {
        parsedLines.push(JSON.parse(lines[i]));
      } catch (e) {
        throw new Error(`JSONL 第 ${i + 1} 行解析失败：${e.message}`);
      }
    }
    const normalized = detectAndNormalizeRecords(parsedLines);
    format = normalized.format;
    records = normalized.records;
    detectedKeys = normalized.detectedKeys;
  } else if (ext === '.json') {
    let parsed;
    try {
      parsed = JSON.parse(raw.replace(/^\uFEFF/, ''));
    } catch (e) {
      throw new Error(`JSON 解析失败：${e.message}`);
    }
    if (!Array.isArray(parsed)) {
      throw new Error('JSON 数据集顶层必须是数组 ([{...}, ...])');
    }
    const normalized = detectAndNormalizeRecords(parsed);
    format = normalized.format;
    records = normalized.records;
    detectedKeys = normalized.detectedKeys;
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
    const fieldHint = detectedKeys.length > 0 ? `（检测到字段：${detectedKeys.slice(0, 8).join(', ')}）` : '';
    throw new Error(
      `未能识别样本结构${fieldHint}。支持 Alpaca (instruction/output、Input/Output、context/target、question/answer、prompt/completion)、ShareGPT (conversations)、Messages (messages)、DPO 偏好对 (prompt/chosen/rejected) 或纯文本 ({text}) 格式。`
    );
  }

  if (records.length === 0) {
    throw new Error('未解析出任何有效训练样本（单条文本需不少于 40 字，SFT 需包含有效输出，DPO 需包含 prompt/chosen/rejected）');
  }

  const saved = saveDatasetRecords({ userId, name, filename, format, records, tags });
  if (ext==='.txt' || ext==='.md') {
    const dir=saved.filePath+'.originals';
    const list=originals ?? [{name:filename}];
    if (!Array.isArray(list) || !list.length || list.length>1000) throw Error('请检查原始文本列表');
    fs.mkdirSync(dir,{mode:0o700});
    const manifest=list.map((entry,i)=>{
      const bytes=entry.base64 ? Buffer.from(entry.base64,'base64') : Buffer.from(String(content),'utf8');
      if (list.length>1 && !entry.base64) throw Error('合并文本缺少原件');
      fs.writeFileSync(path.join(dir,String(i)),bytes,{flag:'wx',mode:0o600});
      return {name:path.basename(String(entry.name||filename)),sha256:crypto.createHash('sha256').update(bytes).digest('hex')};
    });
    fs.writeFileSync(path.join(dir,'manifest.json'),JSON.stringify(manifest),{flag:'wx',mode:0o600});
    saved.originals=manifest;
  }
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
