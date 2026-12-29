import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

const tmpDataDir = fs.mkdtempSync(path.join(os.tmpdir(), 'edda-ds-test-'));
process.env.EDDA_DATA_DIR = tmpDataDir;

const {
  ingestDataset,
  cleanRawNovelText,
  parseContextWrapper,
  detectAndNormalizeRecords,
  readDatasetRecords,
} = await import('../server/datasets.mjs');
const { stripFootnoteAnnotations } = await import('../server/memory.mjs');
const { GENERAL_CHINESE_REPLAY_ANCHORS, interleaveGeneralReplay } = await import('../server/replayAnchors.mjs');

test.after(() => {
  fs.rmSync(tmpDataDir, { recursive: true, force: true });
});

test('parseContextWrapper strips LuXun-GPT / ChatGLM Instruction-Input-Answer wrappers cleanly', () => {
  const r1 = parseContextWrapper('Instruction: 用鲁迅风格写一段冬夜随笔\nInput: 外面正在下雪，街上行人稀少\nAnswer: ');
  assert.equal(r1.instruction, '用鲁迅风格写一段冬夜随笔');
  assert.equal(r1.input, '外面正在下雪，街上行人稀少');

  const r2 = parseContextWrapper('Instruction: 谈谈读书与思考\nInput: \nAnswer:');
  assert.equal(r2.instruction, '谈谈读书与思考');
  assert.equal(r2.input, '');

  const r3 = parseContextWrapper('Instruction: 评价孔乙己\nResponse： ');
  assert.equal(r3.instruction, '评价孔乙己');
  assert.equal(r3.input, '');

  const r4 = parseContextWrapper('夜深了，修船棚外的雾越来越浓。');
  assert.equal(r4.instruction, '夜深了，修船棚外的雾越来越浓。');
  assert.equal(r4.input, '');
});

test('ingestDataset recognizes LuXun-GPT context/target and capitalized Input/Output merged JSONL', () => {
  const luxunLine1 = JSON.stringify({
    context: 'Instruction: 请以鲁迅杂文口吻点评当下人沉迷手机的现象。\nInput: \nAnswer: ',
    target: '这方寸铁匣原不过器物耳，如今倒将世人的魂灵收得严严实实。',
  });
  const luxunLine2 = JSON.stringify({
    context: 'Instruction: 改写下面句子为白描杂文风\nInput: 很多人天天喊忙碌，其实只是随波逐流。\nAnswer: ',
    target: '终日奔忙者固多，然细究其所忙，大约不过顺着人潮挪步罢了。',
  });
  // Simulates selected_aug.jsonl with capitalized keys & UTF-8 BOM on second file boundary
  const selectedLine1 =
    '\uFEFF' +
    JSON.stringify({
      Input: '写一句冷峻讽刺的开场白。',
      Output: '我向来不惮以最坏的恶意来推测某些体面人的算盘。',
    });
  const selectedLine2 = JSON.stringify({
    Instruction: '以旧式杂文笔调写冬日茶馆。',
    Input: '炉火快熄了',
    Output: '茶馆里的煤炉只剩一点暗红，坐客们却还在高谈阔论着明春的收成。',
  });
  const qaLine = JSON.stringify({
    Question: '为什么世人常怕沉默？',
    Answer: '因为一旦四下安静，人便不得不听见自己肚里那点空响。',
  });

  const mergedContent = [luxunLine1, luxunLine2, selectedLine1, selectedLine2, qaLine].join('\n');
  const saved = ingestDataset({
    userId: 'u_test',
    name: 'luxun_merged_test',
    filename: 'merged_batch.jsonl',
    content: mergedContent,
    tags: ['鲁迅'],
  });

  assert.equal(saved.format, 'alpaca');
  assert.equal(saved.sampleCount, 5);
  assert.ok(saved.totalChars > 180, `expected accurate totalChars > 180, got ${saved.totalChars}`);
  assert.ok(saved.avgChars > 35);

  const page = readDatasetRecords(saved.filePath, { offset: 0, limit: 10 });
  assert.equal(page.total, 5);
  // Wrapper must be stripped
  assert.equal(page.items[0].record.instruction, '请以鲁迅杂文口吻点评当下人沉迷手机的现象。');
  assert.equal(page.items[0].record.input, '');
  assert.ok(!page.items[0].record.instruction.includes('Answer:'));
  assert.equal(page.items[1].record.input, '很多人天天喊忙碌，其实只是随波逐流。');
  // Capitalized Input/Output normalized to lowercase instruction/output
  assert.equal(page.items[2].record.instruction, '写一句冷峻讽刺的开场白。');
  assert.equal(page.items[2].record.output, '我向来不惮以最坏的恶意来推测某些体面人的算盘。');
  assert.equal(page.items[4].record.instruction, '为什么世人常怕沉默？');
});

test('classifyAndNormalizeRecord preserves question/query/prompt when context is also present and handles empty neighbor rows cleanly', () => {
  const mixed = [
    { question: '作者为何叹气？', context: '窗外下着冷雨，他合上旧书叹了口气。', answer: '因记起往事。' },
    { Query: '主角去了哪里？', Context: '列车穿过长隧道驶入雪国。', Response: '去了越后汤泽的温泉乡。' },
    { Prompt: '续写下一句', Context: '雪停了，屋檐垂着冰棱。', Completion: '门轴轻响了一声，无人推门。' },
    { User: '写一句秋夜描写', Assistant: '檐角残月如钩，虫声渐稀。' },
    { text: '' }, // Empty text row must NOT spuriously trigger heterogeneous messages conversion!
  ];
  const res = detectAndNormalizeRecords(mixed);
  assert.equal(res.format, 'alpaca');
  assert.equal(res.records.length, 4);
  assert.equal(res.records[0].instruction, '作者为何叹气？');
  assert.equal(res.records[0].input, '窗外下着冷雨，他合上旧书叹了口气。');
  assert.equal(res.records[0].output, '因记起往事。');
  assert.equal(res.records[1].instruction, '主角去了哪里？');
  assert.equal(res.records[1].input, '列车穿过长隧道驶入雪国。');
  assert.equal(res.records[2].instruction, '续写下一句');
  assert.equal(res.records[2].input, '雪停了，屋檐垂着冰棱。');
  assert.equal(res.records[3].instruction, '写一句秋夜描写');
  assert.equal(res.records[3].output, '檐角残月如钩，虫声渐稀。');
});

test('ingestDataset unifies heterogeneous SFT formats (messages + sharegpt + context/target + Input/Output) without dropping records', () => {
  const lines = [
    JSON.stringify({}), // Empty leading object must not cause unknown failure
    JSON.stringify({
      messages: [
        { role: 'system', content: '你是中文作家。' },
        { role: 'user', content: '写雨夜码头。' },
        { role: 'assistant', content: '细雨打在铁皮棚顶上，潮水慢慢漫过石阶。' },
      ],
    }),
    JSON.stringify({
      context: 'Instruction: 写秋夜书房\nInput: 油灯将尽\nAnswer: ',
      target: '灯芯噼啪轻爆了一声，书页边缘落下一层薄灰。',
    }),
    JSON.stringify({
      Input: '写雪后清晨',
      Output: '檐下冰棱垂成一排，日头照上去泛着冷光。',
    }),
    JSON.stringify({
      conversations: [
        { from: 'human', value: '写茶馆清晨' },
        { from: 'gpt', value: '铜壶里的水刚响，门板便卸开了两扇。' },
      ],
    }),
  ].join('\n');

  const saved = ingestDataset({
    userId: 'u_test',
    name: 'hetero_sft',
    filename: 'merged_batch.jsonl',
    content: lines,
  });

  assert.equal(saved.format, 'messages');
  assert.equal(saved.sampleCount, 4);
  assert.ok(saved.totalChars > 100);

  const page = readDatasetRecords(saved.filePath, { offset: 0, limit: 10 });
  for (const item of page.items) {
    assert.ok(Array.isArray(item.record.messages), 'every unified record must have messages[]');
    assert.ok(item.record.messages.some((m) => m.role === 'assistant' && m.content.length > 0));
  }
});

test('ingestDataset reports actual detected field names on unrecognized schema and rejects DPO+SFT mix', () => {
  assert.throws(
    () =>
      ingestDataset({
        userId: 'u_test',
        name: 'bad_schema',
        filename: 'bad.jsonl',
        content: JSON.stringify({ alphaField: 'hello', betaField: 'world' }),
      }),
    (err) => {
      assert.match(err.message, /未能识别样本结构/);
      assert.match(err.message, /alphaField/);
      assert.match(err.message, /betaField/);
      return true;
    }
  );

  assert.throws(
    () =>
      detectAndNormalizeRecords([
        { prompt: 'p', chosen: 'good', rejected: 'bad' },
        { instruction: 'i', output: 'o' },
      ]),
    /DPO/
  );
});

test('cleanRawNovelText strips publication prefaces, translator notes, Nobel speeches, and author chronologies while preserving real story chapters', () => {
  const novelText = [
    '序言',
    '川端康成是日本第一位荣获诺贝尔文学奖的作家。本书收录了他的多部代表作，充分体现了日本传统美学中的虚无与物哀精神。'.repeat(5),
    '',
    '译者序',
    '这篇译文初版于上世纪八十年代，此次修订对照了新潮文库定本，特此向读者说明若干译名改动之处。'.repeat(4),
    '',
    '序章 雪夜列车',
    '穿过县界长长的隧道，便是雪国。夜空下一片白茫茫。火车在信号所前停了下来。他在前言与后记之间夹了一张旧车票，并没有抬头看窗外。'.repeat(3),
    '',
    '第一章 温泉街',
    '山谷里的积雪很深，温泉旅馆的走廊安静无声。远处传来说起诺贝尔文学奖的收音机杂音，很快被窗外风雪盖了过去。'.repeat(3),
    '',
    '尾声',
    '银河倾泻在雪原上方，火光映红了半边夜空，人群静静散去。'.repeat(3),
    '',
    '译后记',
    '翻译完这三篇中篇小说，已是深秋时节。译者在研读日文原版时参考了多部注解词典。'.repeat(4),
    '',
    '诺贝尔文学奖授奖辞',
    '瑞典学院常任秘书安德斯·奥斯特林在斯德哥尔摩音乐厅发表授奖辞，高度赞扬川端康成纤细敏锐的叙事艺术。'.repeat(5),
    '',
    '诺贝尔文学奖评述',
    '日本文坛对此次获奖反响强烈，各大报刊纷纷刊发长篇评论文章。'.repeat(4),
    '',
    '作者年表',
    '1899年6月14日 生于日本大阪市北区此花町。1924年毕业于东京帝国大学国文科。1968年获诺贝尔文学奖。'.repeat(4),
    '',
    '出版说明',
    '本社此次推出的精装典藏版对全书标点及注释做了统一校订。'.repeat(4),
    '',
    '第十二章 译后记',
    '即便是电子书工具强行加上章节编号的长篇译后记与出版校勘记，也必须完整剔除不能混进正文训练。'.repeat(50),
    '',
    '年表',
    '1926年发表《伊豆的舞女》，1935年发表《雪国》，1954年发表《山音》，1962年发表《古都》。'.repeat(3),
  ].join('\n');

  const { text, stats } = cleanRawNovelText(novelText);
  assert.ok(text.includes('序章 雪夜列车'), 'must preserve story prologue 序章');
  assert.ok(text.includes('穿过县界长长的隧道，便是雪国'));
  assert.ok(text.includes('第一章 温泉街'));
  assert.ok(text.includes('前言与后记之间夹了一张旧车票'), 'must preserve normal prose mentioning 前言/后记');
  assert.ok(text.includes('尾声'), 'must preserve story epilogue 尾声');

  assert.ok(!text.includes('瑞典学院常任秘书'), 'must drop 诺贝尔文学奖授奖辞');
  assert.ok(!text.includes('日本文坛对此次获奖反响强烈'), 'must drop 诺贝尔文学奖评述');
  assert.ok(!text.includes('1899年6月14日 生于日本大阪'), 'must drop 作者年表');
  assert.ok(!text.includes('翻译完这三篇中篇小说'), 'must drop 译后记');
  assert.ok(!text.includes('此次修订对照了新潮文库定本'), 'must drop 译者序');
  assert.ok(!text.includes('本社此次推出的精装典藏版'), 'must drop 出版说明');
  assert.ok(!text.includes('强行加上章节编号的长篇译后记'), 'must drop numbered 译后记 even when >1800 chars');
  assert.ok(!text.includes('1926年发表《伊豆的舞女》'), 'must drop standalone 年表');
  assert.ok(stats.removedNoiseChapters >= 8);
});

test('cleanRawNovelText preserves chapterless novella body when followed by trailing 译后记 / 作者年表', () => {
  const bodyParas = Array.from(
    { length: 45 },
    (_, i) =>
      `第${i + 1}段描写：穿过县界长长的隧道，便是雪国。夜空下一片白茫茫。火车在信号所前停了下来，岛村用手指擦去第${i + 1}节车厢玻璃上的雾气，望见远山灯火与积雪坡道。`
  ).join('\n\n');
  const fullText = [
    bodyParas,
    '',
    '译后记',
    '本书译文历时半年完成，特此说明参考版本与出版社鸣谢信息。译者在京都查阅了初版与定本异文，谨此致谢。',
    '',
    '川端康成生平年表',
    '1899年 生于大阪。1935年开始连载《雪国》。1968年获颁诺贝尔文学奖。',
  ].join('\n');

  const { text } = cleanRawNovelText(fullText);
  assert.ok(text.includes('岛村用手指擦去第1节车厢玻璃上的雾气'), 'chapterless novella body must stay intact');
  assert.ok(text.includes('第45节车厢玻璃上的雾气'), 'end of chapterless novella body must stay intact');
  assert.ok(!text.includes('参考版本与出版社鸣谢信息'), 'trailing 译后记 must be stripped');
  assert.ok(!text.includes('1935年开始连载'), 'trailing 年表 must be stripped');
});

test('cleanRawNovelText preserves Japanese numeral-divided & dialogue-heavy novellas, drops titled Nobel lectures/afterwords, and avoids prose 年表 false positives', () => {
  // 1) Preface + standalone numeral section (一) + prose + titled Nobel lecture + 新版后记 + 文库版解说
  const body = Array.from(
    { length: 25 },
    (_, i) => `第${i + 1}段：雪国夜色深沉，列车在山谷间缓缓前行，车窗外一片白茫茫的积雪。`
  ).join('\n\n');
  const ebook1 = [
    '序言',
    '这是一段介绍川端康成与日本物哀传统的出版序言，共约三百字。'.repeat(5),
    '',
    '一',
    body,
    '桌面摊着一张旧年表',
    '岛村合上车窗，听着远处温泉旅馆传来的三味线琴声，炉火映亮了走廊的木柱。'.repeat(3),
    '',
    '我在美丽的日本——诺贝尔文学奖受奖演说',
    '川端康成在斯德哥尔摩发表诺贝尔文学奖受奖演说，回顾日本古典和歌与禅宗美学。'.repeat(5),
    '',
    '瑞典文学院诺贝尔文学奖授奖辞',
    '瑞典文学院常任秘书在颁奖礼上赞扬作家细腻敏锐的叙事。'.repeat(4),
    '',
    '新版后记',
    '此次新版对译文标点做了统一修订，谨向编辑致谢。'.repeat(4),
    '',
    '文库版解说',
    '这篇解说原载于日本新潮文库，评析作品结构。'.repeat(4),
    '',
    '川端康成年表',
    '1899年生于大阪，1968年获诺贝尔文学奖。'.repeat(4),
  ].join('\n');

  const res1 = cleanRawNovelText(ebook1).text;
  assert.ok(res1.includes('雪国夜色深沉'), 'numeral-divided story after 序言 must NOT be swallowed');
  assert.ok(res1.includes('三味线琴声'), 'prose line 桌面摊着一张旧年表 must NOT split/delete rest of chapter');
  assert.ok(!res1.includes('介绍川端康成与日本物哀传统的出版序言'), '序言 must be stripped');
  assert.ok(!res1.includes('在斯德哥尔摩发表诺贝尔文学奖受奖演说'), 'titled Nobel lecture must be stripped');
  assert.ok(!res1.includes('瑞典文学院常任秘书'), 'titled Nobel presentation speech must be stripped');
  assert.ok(!res1.includes('此次新版对译文标点做了统一修订'), '新版后记 must be stripped');
  assert.ok(!res1.includes('这篇解说原载于日本新潮文库'), '文库版解说 must be stripped');
  assert.ok(!res1.includes('1899年生于大阪'), '川端康成年表 must be stripped');

  // 2) Dialogue-heavy chapterless novella mentioning 出版社 inside dialogue + trailing 译后记
  const dialogueBody = Array.from({ length: 120 }, (_, i) =>
    i === 20
      ? '“你在东京那家出版社当编辑还顺利吗？”她轻声问道。'
      : i % 2 === 0
        ? `“第${i}次下雪了。”`
        : `第${i}段：他望向窗外飘落的细雪，久久没有作声，炉火在屋内发出细微的噼啪声。`
  ).join('\n');
  const ebook2 = `${dialogueBody}\n\n译后记\n译者写于深秋东京，谨向读者与出版方致谢。${'说明文字。'.repeat(20)}`;
  const res2 = cleanRawNovelText(ebook2).text;
  assert.ok(res2.includes('你在东京那家出版社当编辑还顺利吗'), 'dialogue-heavy novella mentioning 出版社 must stay intact');
  assert.ok(!res2.includes('译者写于深秋东京'), 'trailing 译后记 must be stripped');

  // 3) Safety valve: 序言 followed by >20,000-char completely unheaded novel must not wipe entire file
  const longUnheaded = Array.from(
    { length: 450 },
    (_, i) => `第${i + 1}段正文：冬夜山谷风雪弥漫，旅馆廊灯在白雪映照下泛出淡淡暖光，远处传来列车驶出隧道的低鸣。`
  ).join('\n\n');
  const ebook3 = `序言\n简短导语。\n\n${longUnheaded}\n\n译后记\n${'译者附记内容。'.repeat(30)}`;
  const res3 = cleanRawNovelText(ebook3).text;
  assert.ok(res3.length > 18000, `unheaded novel after 序言 must not be wiped (got ${res3.length} chars)`);
  assert.ok(!res3.includes('译者附记内容'), 'trailing 译后记 still stripped');
});

test('stripFootnoteAnnotations removes half-width (1)/(2) & full-width （1） footnotes while keeping years, code, and legal clauses', () => {
  const input = [
    '她穿着一件结城绸(1)和服，站在昏暗的走廊尽头。(2)',
    '“雪国”(1)(2)发表于一九三五年（1935年），而在(2016)年又出了新译本。',
    '窗外一片白茫茫……(1)他停住脚步——(2)',
    '远处传来三味线（3）的琴声，他合上书，翻到第(1)条与图(2)里的公式 f(1) 和数组下标 [0]（笑）。',
    '',
    '(1) 结城绸：日本茨城县结城地区出产的传统高级丝织品。',
    '(2) 译注：此处指越后汤泽温泉街。',
    '（3）日本传统三弦乐器。',
  ].join('\n');

  const out = stripFootnoteAnnotations(input);
  assert.ok(out.includes('她穿着一件结城绸和服，站在昏暗的走廊尽头。'));
  assert.ok(out.includes('“雪国”发表于一九三五年（1935年），而在(2016)年又出了新译本。'));
  assert.ok(out.includes('窗外一片白茫茫……他停住脚步——'), `ellipsis/dash footnotes must be stripped, got: ${out}`);
  assert.ok(out.includes('远处传来三味线的琴声'));
  assert.ok(out.includes('第(1)条与图(2)里的公式 f(1) 和数组下标 [0]（笑）'));
  assert.ok(!out.includes('结城绸：日本茨城县'));
  assert.ok(!out.includes('译注：此处指越后汤泽'));
  assert.ok(!out.includes('日本传统三弦乐器'));

  // Cross-chunk orphaned footnote ending with ——译者注 (no inline (1) in this chunk)
  const crossChunk = stripFootnoteAnnotations(
    '夜空下一片白茫茫。\n\n(1) 越后汤泽是日本新潟县南鱼沼郡的温泉乡。——译者注'
  );
  assert.equal(crossChunk, '夜空下一片白茫茫。');
});

test('replayAnchors maintains >=15% unique diverse replay ratio on 579-sample dataset with balanced categories and even spacing', () => {
  assert.ok(GENERAL_CHINESE_REPLAY_ANCHORS.length >= 100, `expected >= 100 anchors, got ${GENERAL_CHINESE_REPLAY_ANCHORS.length}`);

  const seenUsers = new Set();
  const seenAssts = new Set();
  let multiTurnCount = 0;
  let creativeCount = 0;

  for (const item of GENERAL_CHINESE_REPLAY_ANCHORS) {
    assert.ok(Array.isArray(item.messages) && item.messages.length >= 3);
    const userKey = item.messages.filter((m) => m.role === 'user').map((m) => m.content).join(' || ');
    const asstKey = item.messages.filter((m) => m.role === 'assistant').map((m) => m.content).join(' || ');
    assert.ok(!seenUsers.has(userKey), `duplicate user prompt found: ${userKey.slice(0, 40)}`);
    assert.ok(!seenAssts.has(asstKey), `duplicate assistant content found: ${asstKey.slice(0, 40)}`);
    seenUsers.add(userKey);
    seenAssts.add(asstKey);

    if (item.messages.length >= 5) multiTurnCount += 1;
    if (item.messages[0].content.includes('中文小说作家')) creativeCount += 1;
  }

  assert.ok(multiTurnCount >= 20, `expected >= 20 multi-turn anchors, got ${multiTurnCount}`);
  assert.ok(creativeCount >= 35, `expected >= 35 creative writing anchors, got ${creativeCount}`);

  const primary = Array.from({ length: 579 }, (_, i) => ({
    _primary: true,
    messages: [
      { role: 'user', content: `primary-${i}` },
      { role: 'assistant', content: `prose-${i}` },
    ],
  }));

  const { records, mixedReplayCount } = interleaveGeneralReplay(primary, { ratio: 0.2, seed: 42 });
  const actualRatio = mixedReplayCount / records.length;
  assert.ok(actualRatio >= 0.15, `expected >=15% replay ratio on 579 samples, got ${(actualRatio * 100).toFixed(1)}%`);

  // Verify uniform spacing across first, middle, and last thirds (no tail clustering)
  const third = Math.floor(records.length / 3);
  const countReplay = (slice) => slice.filter((r) => !r._primary).length;
  const c1 = countReplay(records.slice(0, third));
  const c2 = countReplay(records.slice(third, third * 2));
  const c3 = countReplay(records.slice(third * 2));
  assert.ok(Math.abs(c1 - c2) <= 3 && Math.abs(c2 - c3) <= 3, `uneven replay spacing: ${c1}, ${c2}, ${c3}`);
});

test('cleanRawNovelText strips full-page unnumbered ebook TOC blocks (Lu Xun anthology & explicit 目录) while preserving body and headings', () => {
  const luxunAnthology = [
    '社 戏',
    '',
    '一件小事',
    '',
    '鸭的喜剧',
    '',
    '端午节',
    '',
    '兔和猫',
    '',
    '风 波',
    '',
    '头发的故事',
    '',
    '明 天',
    '',
    '白 光',
    '',
    '彷徨',
    '',
    '祝 福',
    '',
    '孤独者 一',
    '',
    '二',
    '',
    '三',
    '',
    '四',
    '',
    '五',
    '',
    '示 众',
    '',
    '伤 逝',
    '',
    '离 婚',
    '',
    '故事新编',
    '',
    '自 序',
    '',
    '补 天 一',
    '',
    '二',
    '',
    '三',
    '',
    '出 关',
    '',
    '起 死',
    '',
    '呐喊',
    '',
    '自 序',
    '',
    '我在年青时候也曾经做过许多梦，后来大半忘却了，但自己也并不以为可惜。所谓回忆者，虽说可以使人欢欣，有时也不免使人寂寞。',
    '',
    '我有四年多，曾经常常，——几乎是每天，出入于质铺和药店里，年纪可是忘却了，总之是药店的柜台正和我一样高。',
  ].join('\n');

  const res1 = cleanRawNovelText(luxunAnthology);
  assert.ok(!res1.text.includes('鸭的喜剧'), 'headerless anthology TOC must be removed');
  assert.ok(!res1.text.includes('孤独者 一'), 'subsection numeral lines inside TOC must be removed');
  assert.ok(!res1.text.includes('起 死'), 'trailing TOC entries must be removed');
  assert.ok(res1.text.startsWith('我在年青时候也曾经做过许多梦'), `expected clean prose start, got: ${res1.text.slice(0, 60)}`);
  assert.ok(res1.text.includes('出入于质铺和药店里'));
  assert.ok(res1.stats.removedFrontMatterChars > 100);

  // Explicit 目录 with unnumbered titles + page numbers + preface + numbered chapter boundary preservation
  const explicitTocBook = [
    '目 录',
    '序言 ...... 1',
    '第一章 科学边界 ...... 5',
    '第二章 台球 ...... 28',
    '第三章 射手和农场主 ...... 47',
    '第四章 三体、周文王、长夜 ...... 69',
    '',
    '序言',
    '本书初版于2006年，此次精装版修订了若干物理术语译名，特此说明。'.repeat(3),
    '',
    '第一章 科学边界',
    '汪淼觉得，来找他的这四个人是一个奇怪的组合：两名警察和两名军人，如果那两个军官是武警还算正常，但他们穿的是陆军制服。',
  ].join('\n');

  const res2 = cleanRawNovelText(explicitTocBook);
  assert.ok(!res2.text.includes('目 录'), 'explicit TOC header must be removed');
  assert.ok(!res2.text.includes('第二章 台球'), 'TOC entry must be removed');
  assert.ok(!res2.text.includes('此次精装版修订了若干物理术语'), 'preface right after TOC must still be dropped');
  assert.ok(res2.text.includes('第一章 科学边界'), 'real chapter heading after TOC/preface must be preserved');
  assert.ok(res2.text.includes('汪淼觉得，来找他的这四个人是一个奇怪的组合'));

  // Explicit 目录 with unnumbered short stories (e.g. Liu Cixin anthology)
  const scifiAnthology = [
    '目录',
    '流浪地球',
    '乡村教师',
    '微纪元',
    '朝闻道',
    '赡养上帝',
    '全频带阻塞干扰',
    '',
    '我没见过黑夜，我没见过星星，我没见过春天、秋天和冬天。我出生在刹车时代结束的时候，那时地球刚刚停止转动。',
  ].join('\n');

  const res3 = cleanRawNovelText(scifiAnthology);
  assert.ok(!res3.text.includes('乡村教师'), 'unnumbered story TOC under 目录 must be removed');
  assert.ok(!res3.text.includes('全频带阻塞干扰'));
  assert.ok(res3.text.includes('我没见过黑夜，我没见过星星'));
});

test('cleanRawNovelText does not false-positive on short-sentence literary prose, rapid dialogue, or mid-book short unpunctuated verse', () => {
  const shortDialogueAndProse = [
    '雾很浓。',
    '他推门。',
    '木轴吱呀。',
    '“是谁？”',
    '“我。”',
    '“进来。”',
    '“灯灭了。”',
    '“别点。”',
    '“外面还在下雪。”',
    '“我知道。”',
    '他坐下，把湿大衣搭在椅背上，听见窗外潮水拍打码头的声音。',
  ].join('\n');

  const res1 = cleanRawNovelText(shortDialogueAndProse);
  assert.ok(res1.text.includes('雾很浓。'));
  assert.ok(res1.text.includes('“是谁？”'));
  assert.ok(res1.text.includes('“外面还在下雪。”'));
  assert.ok(res1.text.includes('潮水拍打码头的声音'));

  // Mid-book 9-line unpunctuated poem after >2500 chars of prose must NOT be mistaken for a TOC
  const leadProse = Array.from(
    { length: 80 },
    (_, i) => `第${i + 1}小时值班记录：船舱里的油灯微微晃动，远处海面上浮着一层灰白色的冷雾，值班水手低头记下第${i + 1}次罗盘读数。`
  ).join('\n');
  const midBookVerse = [
    '风过石桥',
    '霜落旧瓦',
    '孤灯照影',
    '潮水不归',
    '岸边芦荻',
    '白露未晞',
    '钟声远去',
    '星沉海角',
    '夜色苍茫',
  ].join('\n');
  const res2 = cleanRawNovelText(`${leadProse}\n\n${midBookVerse}\n\n他合上泛黄的笔记本，起身走向甲板。`);
  assert.ok(res2.text.includes('风过石桥'));
  assert.ok(res2.text.includes('夜色苍茫'));
});
