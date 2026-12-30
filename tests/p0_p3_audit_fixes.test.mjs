import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import net from 'node:net';
import crypto from 'node:crypto';
import { spawn } from 'node:child_process';
import { WebSocket } from 'ws';

// Isolated temp DB for direct module tests (must be set before importing db.mjs / memoryCompiler.mjs)
const MODULE_TMP_DIR = fs.mkdtempSync(path.join(os.tmpdir(), 'edda-p0p3-mod-'));
process.env.EDDA_DATA_DIR = MODULE_TMP_DIR;

const { db } = await import('../server/db.mjs');
const {
  STYLE_REWRITE_SYSTEM_BASE: SERVER_STYLE_BASE,
  measureDraftCopyOverlap,
  selectStratifiedChunks,
  stripFootnoteAnnotations,
} = await import('../server/memory.mjs');
const {
  classifyAndNormalizeRecord,
  cleanRawNovelText,
  chunkRawNovelText,
  detectAndNormalizeRecords,
} = await import('../server/datasets.mjs');
const {
  applyMemoryDiffToNovel,
  compileSceneContext,
  deleteChapterAndRemapMemory,
  getNovelMemoryBundle,
  indexChapterMemoryChunks,
  saveNovelMemoryBundle,
} = await import('../server/memoryCompiler.mjs');
const {
  STYLE_REWRITE_SYSTEM_BASE: FRONTEND_STYLE_BASE,
  inferNarrativePovFromText,
  parseScenePlan,
  splitDraftForStyleRewrite,
} = await import('../src/lib/writingFlow.ts');

test.after(() => {
  try {
    fs.rmSync(MODULE_TMP_DIR, { recursive: true, force: true });
  } catch {
    // ignore cleanup error
  }
});

// ───────────────────────────────────────────────────────────────────────────
// P0: Writing Flow, Negated POV, Style Prompt Parity, Single-Paragraph Split
// ───────────────────────────────────────────────────────────────────────────

test('P0: STYLE_REWRITE_SYSTEM_BASE matches exactly between training (server) and inference (frontend)', () => {
  assert.equal(SERVER_STYLE_BASE, FRONTEND_STYLE_BASE);
  assert.ok(SERVER_STYLE_BASE.length < 180, 'Style rewrite system prompt should stay concise and action-first');
  assert.ok(!SERVER_STYLE_BASE.includes('100% 忠实保留草稿'), 'Must not contain copy-triggering verbose rule');
});

test('P0: inferNarrativePovFromText strips negated POV directives before matching', () => {
  assert.equal(inferNarrativePovFromText('不要用第一人称，请用第三人称冷峻视角写一段观测站夜班'), '第三人称');
  assert.equal(inferNarrativePovFromText('切忌第一人称自述，保持第三人称限知视角'), '第三人称');
  assert.equal(inferNarrativePovFromText('请勿使用第三人称，改用第一人称内心独白'), '第一人称');
  assert.equal(inferNarrativePovFromText('用第一人称「我」讲述在冷湖值夜班的经历'), '第一人称');
});

test('P0: splitDraftForStyleRewrite splits single 2200-char paragraph cleanly at sentence boundaries', () => {
  const sentence = '凌晨三点，射电阵列四十二号天线捕捉到了持续八分二十秒的窄带脉冲信号，冷湖观测站的控制室里只有机柜风扇在低鸣。';
  const singlePara = sentence.repeat(40); // ~2200 chars, zero newlines
  assert.ok(singlePara.length > 2000);
  const parts = splitDraftForStyleRewrite(singlePara, 900);
  assert.ok(parts.length >= 2, `Expected >=2 segments, got ${parts.length}`);
  for (const seg of parts) {
    assert.ok(seg.length <= 1050, `Segment too long: ${seg.length}`);
  }
  assert.equal(parts.join(''), singlePara);
});

test('P0: parseScenePlan pads missing beats instead of dropping requested beat count', () => {
  const partialJson = JSON.stringify({
    narrativePov: '第三人称',
    beats: [
      { index: 1, title: '异常告警', targetChars: 1200, summary: '值班员陈默在冷湖观测站控制室发现异常脉冲信号并排查轨道卫星反射干扰', mustNotReveal: '幕后真相', endHook: '红灯亮起' },
    ],
  });
  const plan = parseScenePlan(partialJson, '第三人称写冷湖观测站夜班发现脉冲信号', 3, 3600);
  assert.equal(plan.beats.length, 3);
  assert.equal(plan.beats[0].title, '异常告警');
  assert.equal(plan.beats[1].index, 2);
  assert.equal(plan.beats[2].index, 3);
});

// ───────────────────────────────────────────────────────────────────────────
// P2: Copy Gate, Stratified Sampling, Math/Chapter Protection, SFT/DPO Ingest
// ───────────────────────────────────────────────────────────────────────────

test('P2: measureDraftCopyOverlap rejects prefix copy and mid-body verbatim substring even with low global 4-gram', () => {
  const origPrefix = '深秋的风从戈壁滩北麓横扫过来，吹得四十二号射电望远镜的钢缆发出低沉而持久的金属颤鸣，值班员陈默合上了手里的观测日志。';
  const origRest =
    '他走到主控台前，把液氮冷却阀往左旋了半圈，压力表的指针慢慢回到绿色刻度线以内。示波器屏幕的右下角闪出三组陌生的频谱峰值，它们既不属于已知脉冲星，也无法用近地轨道卫星的二次反射来解释。';
  const original = origPrefix + origRest;

  // Case 1: 60-char prefix verbatim copy + paraphrased tail (global 4-gram can be ~20%, still MUST reject!)
  const prefixCopyDraft = origPrefix + '随后他检查冷却压力并发现屏幕出现未知频谱峰值。';
  const r1 = measureDraftCopyOverlap(prefixCopyDraft, original);
  assert.ok(r1.prefixMatch >= 16, `Expected prefixMatch >= 16, got ${r1.prefixMatch}`);
  assert.equal(r1.tooSimilar, true, 'Must reject leading verbatim prefix copy');

  // Case 2: Mid-body 26-char verbatim copy
  const midCopyDraft = '夜班开始后陈默检修设备，随后示波器屏幕的右下角闪出三组陌生的频谱峰值，他立刻记下参数上报。';
  const r2 = measureDraftCopyOverlap(midCopyDraft, original);
  assert.ok(r2.longestMatch >= 20, `Expected longestMatch >= 20, got ${r2.longestMatch}`);
  assert.equal(r2.tooSimilar, true, 'Must reject mid-body verbatim copy >= 20 chars');

  // Case 3: Genuine distilled plot summary passes cleanly
  const cleanSummary = '陈默在戈壁夜班检查射电阵列冷却系统时，于示波器发现三组无法归因于天体或卫星的异常频谱，决定核查参数。';
  const r3 = measureDraftCopyOverlap(cleanSummary, original);
  assert.equal(r3.tooSimilar, false, `Clean summary should pass, got ${JSON.stringify(r3)}`);
});

test('P2: stripFootnoteAnnotations preserves math intervals/coordinates while stripping real footnotes', () => {
  const raw =
    '轨道共振区间落在[2,5]之内，三维空间坐标标定为(1,2,3)以及全角坐标（12，34，56），这是早期观测(1)与后续复核[2]共同确认的结论（3）。';
  const cleaned = stripFootnoteAnnotations(raw);
  assert.ok(cleaned.includes('[2,5]'), `Should preserve math interval [2,5], got: ${cleaned}`);
  assert.ok(cleaned.includes('(1,2,3)'), `Should preserve coordinate (1,2,3), got: ${cleaned}`);
  assert.ok(cleaned.includes('（12，34，56）'), `Should preserve fullwidth tuple, got: ${cleaned}`);
  assert.ok(!cleaned.includes('(1)'), `Should strip real footnote (1), got: ${cleaned}`);
  assert.ok(!cleaned.includes('[2]'), `Should strip real footnote [2], got: ${cleaned}`);
  assert.ok(!cleaned.includes('（3）'), `Should strip real footnote （3）, got: ${cleaned}`);
});

test('P2: cleanRawNovelText preserves numbered story chapter titled 诺贝尔文学奖 while dropping standalone speech appendix', () => {
  const novel = [
    '第一章 诺贝尔文学奖',
    '老陈站在斯德哥尔摩寒冷的街头，手里攥着那张已经揉皱的旧船票。四十年前他在北方小城写下第一行字时，从未想过会走到今天。',
    '雪片落在他的大衣领口，化作细小的水珠，远处市政厅的钟声正好敲过七点。',
    '',
    '第二章 归途',
    '返程航班穿越平流层时，窗外是一望无际的云海，老陈重新打开笔记本，写下了故事的真正开头。',
    '',
    '诺贝尔文学奖受奖演说',
    '尊敬的瑞典学院各位院士、女士们先生们，今天能够站在这里发表演说我深感荣幸。以下是我回顾文学创作生涯的演讲稿全文。',
  ].join('\n');

  const { text: cleanedText } = cleanRawNovelText(novel, { enabled: true });
  assert.ok(cleanedText.includes('第一章 诺贝尔文学奖'), 'Numbered story chapter heading must be preserved');
  assert.ok(cleanedText.includes('斯德哥尔摩寒冷的街头'), 'Story body under numbered chapter must be preserved');
  assert.ok(cleanedText.includes('第二章 归途'), 'Second story chapter must be preserved');
  assert.ok(!cleanedText.includes('尊敬的瑞典学院各位院士'), 'Standalone Nobel lecture appendix must be stripped');
});

test('P2: selectStratifiedChunks samples across opening, middle, and ending preserving chronological order', () => {
  const chunks = Array.from({ length: 100 }, (_, i) => ({ origIndex: i, text: `CHUNK_${i}` }));
  const picked = selectStratifiedChunks(chunks, 15);
  assert.equal(picked.length, 15);
  // Opening (<15), middle (25..75), ending (>85) all represented
  assert.ok(picked.some((p) => p.origIndex < 15), 'Must sample opening chunks');
  assert.ok(picked.some((p) => p.origIndex >= 30 && p.origIndex <= 70), 'Must sample middle chunks');
  assert.ok(picked.some((p) => p.origIndex >= 85), 'Must sample ending chunks');
  for (let i = 1; i < picked.length; i++) {
    assert.ok(picked[i].origIndex > picked[i - 1].origIndex, 'Selected chunks must stay strictly ordered');
  }
});

test('P2: SFT/DPO ingest enforces strict turn hygiene, skips empty alias fields, and preserves DPO instruction+input', () => {
  // Trailing user turn rejected (record === null)
  const trailingRes = classifyAndNormalizeRecord({
    messages: [
      { role: 'user', content: '写一段开场' },
      { role: 'assistant', content: '夜色降临。' },
      { role: 'user', content: '再写一段' },
    ],
  });
  assert.equal(trailingRes?.record ?? null, null);
  // Assistant-only rejected (record === null)
  const assistOnlyRes = classifyAndNormalizeRecord({
    messages: [{ role: 'assistant', content: '孤立的助手输出' }],
  });
  assert.equal(assistOnlyRes?.record ?? null, null);
  // Empty string in primary alias `input: ""` does NOT block falling back to `prompt`
  const norm = classifyAndNormalizeRecord({
    input: '',
    prompt: '请写一段暴雨夜港口场景',
    output: '探照灯劈开雨幕，货轮的汽笛在浓雾里拉长了尾音。',
  });
  assert.ok(norm && norm.record && norm.kind === 'alpaca');
  assert.equal(norm.record.instruction, '请写一段暴雨夜港口场景');

  // DPO preserves both instruction and input in prompt
  const dpo = classifyAndNormalizeRecord({
    instruction: '按冷峻科幻文风改写',
    input: '飞船引擎发生微小震颤。',
    chosen: '主推进器在毫秒级内传出一声低频共振，舱壁铆钉随之发出脆响。',
    rejected: '飞船引擎抖了一下，大家都非常害怕。',
  });
  assert.ok(dpo && dpo.record && dpo.kind === 'dpo_preference');
  assert.ok(dpo.record.prompt.includes('按冷峻科幻文风改写'));
  assert.ok(dpo.record.prompt.includes('飞船引擎发生微小震颤'));

  // Sentence-level fallback in chunkRawNovelText for single 3600-char paragraph
  const giantPara = '天文台的穹顶缓缓开启，冷冽的高原夜风灌入镜筒大厅，激光导星在稀薄大气中拉出一道笔直的钠黄光柱。'.repeat(75);
  const chunks = chunkRawNovelText(giantPara, { splitMode: 'length', chunkChars: 1200, overlapChars: 150 });
  assert.ok(chunks.length >= 3, `Expected >=3 chunks, got ${chunks.length}`);
  assert.ok(chunks.every((c) => c.text.length <= 1400));

  // detectAndNormalizeRecords skips malformed rows when mixed with valid ones
  const res = detectAndNormalizeRecords([
    { messages: [{ role: 'assistant', content: '坏样本' }] },
    { messages: [{ role: 'user', content: '写雪夜' }, { role: 'assistant', content: '雪压低了松枝。' }] },
  ]);
  assert.equal(res.records.length, 1);
});

// ───────────────────────────────────────────────────────────────────────────
// P3.1: 50K-Word Memory Temporal Isolation, Budget Guarantee, CAS & Renumber
// ───────────────────────────────────────────────────────────────────────────

test('P3.1: Temporal isolation prevents Ch 15 future state/knowledge/foreshadowing from leaking into Ch 7', async () => {
  const userId = `u_${crypto.randomBytes(4).toString('hex')}`;
  const novelId = `nov_${crypto.randomBytes(4).toString('hex')}`;
  const now = Date.now();
  db.prepare('INSERT INTO users (id, username, display_name, password_hash, role, created_at) VALUES (?, ?, ?, ?, ?, ?)').run(
    userId, `u_${userId}`, 'Writer', 'hash', 'admin', now
  );

  const initialCards = [
    {
      id: 'char_chen',
      name: '陈默',
      coreTraits: '冷静克制、只信仪器读数',
      speechStyle: '短句、少感叹',
      currentState: '健康完好，驻守冷湖观测站',
      relationships: '与林启保持上下级配合',
    },
    {
      id: 'char_lin',
      name: '林启',
      coreTraits: '多疑果断',
      speechStyle: '直奔结论',
      currentState: '在基地总部值班',
      relationships: '陈默的上级',
    },
  ];
  const initialFs = [
    {
      id: 'fs_key_1',
      title: '密钥',
      detail: '保险柜里的旧铜钥匙',
      plantedChapter: 2,
      targetChapter: 15,
      status: 'open',
      resolvedChapter: null,
      resolutionNote: '',
    },
    {
      id: 'fs_key_2',
      title: '相位密钥',
      detail: '射电脉冲里隐藏的调制码',
      plantedChapter: 3,
      targetChapter: 18,
      status: 'open',
      resolvedChapter: null,
      resolutionNote: '',
    },
  ];
  const initialRoadmap = [
    { chapterNumber: 7, title: '夜班异常', goal: '陈默和林启排查脉冲来源', forbidden: '严禁提前揭露地外来源', cast: ['陈默', '林启'], status: 'planned' },
    { chapterNumber: 15, title: '事故爆发', goal: '陈默受伤并解密铜钥匙', forbidden: '', cast: ['陈默', '林启'], status: 'planned' },
  ];

  db.prepare(
    `INSERT INTO novels (id, user_id, title, theme, world_setting, character_cards_json, roadmap_json, foreshadowing_json, updated_at)
     VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)`
  ).run(
    novelId,
    userId,
    '冷湖纪事',
    '理性在宇宙尺度下的边界',
    '1998年青海冷湖射电观测站',
    JSON.stringify(initialCards),
    JSON.stringify(initialRoadmap),
    JSON.stringify(initialFs),
    now
  );

  // Create chapters 1..15
  const chapters = [];
  for (let n = 1; n <= 15; n++) {
    const cid = `chap_${novelId}_${n}`;
    const content = `第${n}章正文内容：陈默与林启在冷湖观测站处理射电信号数据，记录了频谱漂移与天线校准过程。`.repeat(35);
    db.prepare(
      `INSERT INTO chapters (id, novel_id, user_id, number, title, content, summary, content_version, updated_at)
       VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?)`
    ).run(cid, novelId, userId, n, `第${n}章`, content, `第${n}章客观摘要：完成了第${n}阶段观测。`, now);
    chapters.push({ id: cid, number: n, title: `第${n}章`, content, summary: `第${n}章客观摘要：完成了第${n}阶段观测。`, foreshadowing: '' });
  }

  // Seed epistemic fact at Ch 5: 陈默 knows, 林启 is unaware; plus manual timeline entry on Ch 15
  saveNovelMemoryBundle(novelId, userId, {
    epistemicFacts: [
      {
        id: 'epi_secret',
        factKey: '脉冲坐标真相',
        factSummary: '脉冲源自太阳背面而非在轨卫星',
        introducedChapter: 5,
        knownBy: ['陈默'],
        unknownBy: ['林启'],
        status: 'active',
      },
      {
        id: 'epi_phase_key',
        factKey: '相位密钥算法',
        factSummary: '频谱相位差对应素数序列',
        introducedChapter: 4,
        knownBy: ['陈默'],
        unknownBy: ['林启'],
        status: 'active',
      },
    ],
    timelineEvents: [
      {
        id: 'tl_manual_15',
        chapterId: chapters[14].id,
        chapterNumber: 15,
        storyTime: '1998年冬',
        location: '一号天线塔',
        summary: '手动锚点：气象站测得零下三十度',
        involvedChars: ['陈默'],
        keyItems: ['温度记录仪'],
        source: 'manual',
      },
    ],
  });

  // Apply Ch 15 memory diff:
  // - 陈默 gets injured in Ch 15
  // - 林启 learns 脉冲坐标真相 in Ch 15
  // - 密钥 (NOT 相位密钥!) is resolved in Ch 15
  // - New foreshadowing planted in Ch 15
  const novelRow1 = db.prepare('SELECT * FROM novels WHERE id = ?').get(novelId);
  const diff15 = applyMemoryDiffToNovel({
    novel: novelRow1,
    chapter: chapters[14],
    userId,
    diff: {
      summary: '第15章：陈默左臂骨折并向林启公开脉冲坐标真相。',
      characterUpdates: [{ name: '陈默', currentState: '左臂骨折，在急救舱休养', relationships: '与林启结成秘密同盟' }],
      foreshadowingUpdates: [{ title: '密钥', status: 'resolved', resolutionNote: '打开了旧保险柜' }],
      newForeshadowing: [{ title: '第十五章地下室黑匣子', detail: '急救舱下发现黑匣子', targetChapter: 19 }],
      epistemicUpdates: [
        { factKey: '脉冲坐标真相', factSummary: '脉冲源自太阳背面', knownBy: ['陈默', '林启'], unknownBy: [], status: 'public' },
      ],
      timelineEvents: [
        { storyTime: '次日凌晨', location: '急救舱', summary: '陈默骨折后公开坐标', involvedChars: ['陈默', '林启'], keyItems: ['旧铜钥匙'] },
      ],
    },
  });

  // Check exact matching: `密钥` resolved, `相位密钥` untouched!
  const fsKey1 = diff15.foreshadowingItems.find((f) => f.id === 'fs_key_1');
  const fsKey2 = diff15.foreshadowingItems.find((f) => f.id === 'fs_key_2');
  assert.equal(fsKey1.status, 'resolved');
  assert.equal(fsKey2.status, 'open', 'Fuzzy substring match must NOT affect 相位密钥 when updating 密钥');

  // Check roadmap was NOT blindly marked done just because content > 2200 chars
  const road15 = diff15.roadmap.find((r) => r.chapterNumber === 15);
  assert.equal(road15.status, 'drafting', 'Roadmap must not auto-complete purely from character count');

  // Check manual timeline entry on Ch 15 survived auto-archive!
  const tl15 = diff15.memoryBundle.timelineEvents.filter((e) => e.chapterNumber === 15);
  assert.ok(tl15.some((e) => e.id === 'tl_manual_15' && e.source === 'manual'), 'Manual timeline event must survive auto-archive');
  assert.ok(tl15.some((e) => e.source === 'auto' && e.summary.includes('陈默骨折')), 'Auto timeline event should be recorded');

  // Check foreshadowing state machine: subsequent auto-diff cannot regress `resolved` back to `reinforced`
  const novelRow2 = db.prepare('SELECT * FROM novels WHERE id = ?').get(novelId);
  const diffRegress = applyMemoryDiffToNovel({
    novel: novelRow2,
    chapter: chapters[14],
    userId,
    diff: {
      foreshadowingUpdates: [{ title: '密钥', status: 'reinforced', resolutionNote: '尝试回退' }],
    },
  });
  assert.equal(
    diffRegress.foreshadowingItems.find((f) => f.id === 'fs_key_1').status,
    'resolved',
    'Resolved foreshadowing must never regress back to reinforced'
  );

  // NOW compile context for Ch 7: ZERO Ch 15 future state may leak!
  const novelFinal = db.prepare('SELECT * FROM novels WHERE id = ?').get(novelId);
  const compiled7 = await compileSceneContext({
    novel: novelFinal,
    chapters,
    userId,
    currentChapterNumber: 7,
    scenePrompt: '陈默和林启核对脉冲坐标与旧保险柜密钥',
    budgetChars: 2400,
    enableRetrieval: false,
  });

  const text7 = compiled7.compiledMemoryText;
  assert.ok(text7.includes('健康完好，驻守冷湖观测站'), `Ch 7 must see Ch<=7 healthy state, got:\n${text7}`);
  assert.ok(!text7.includes('左臂骨折'), `Ch 15 injury leaked into Ch 7!\n${text7}`);
  assert.ok(text7.includes('不知情(禁穿帮):[林启]'), `Ch 7 must still show 林启 unaware of secret!\n${text7}`);
  assert.ok(!text7.includes('第十五章地下室黑匣子'), `Ch 15 planted foreshadowing leaked into Ch 7!\n${text7}`);
  assert.ok(!text7.includes('已回收(勿重演)：密钥'), `Ch 15-resolved foreshadowing must still be open at Ch 7!\n${text7}`);
  assert.ok(text7.includes('在手未收：') && text7.includes('密钥(第2章)'), `密钥 should remain open at Ch 7!\n${text7}`);

  // CAS protection in indexChapterMemoryChunks: stale version aborts cleanly
  const staleRes = await indexChapterMemoryChunks({
    novelId,
    userId,
    chapter: { ...chapters[6], contentVersion: 999 },
    characterNames: ['陈默'],
  });
  assert.equal(staleRes.staleSkipped, true, 'Stale contentVersion must abort indexing cleanly');
});

test('P3.1: Ch 20 strict budget guarantees locked L0 rules and Ch 19 immediate anchor survive', async () => {
  const userId = `u_${crypto.randomBytes(4).toString('hex')}`;
  const novelId = `nov_${crypto.randomBytes(4).toString('hex')}`;
  const now = Date.now();
  db.prepare('INSERT INTO users (id, username, display_name, password_hash, role, created_at) VALUES (?, ?, ?, ?, ?, ?)').run(
    userId, `u_${userId}`, 'Writer2', 'hash', 'admin', now
  );
  db.prepare(
    `INSERT INTO novels (id, user_id, title, theme, world_setting, character_cards_json, roadmap_json, foreshadowing_json, updated_at)
     VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)`
  ).run(
    novelId,
    userId,
    '二十章测试',
    '不可超光速通信的文明孤独',
    '庞大的深空观测网络与复杂历史设定。'.repeat(12),
    JSON.stringify([
      { id: 'c1', name: '周航', coreTraits: '极端理性'.repeat(8), speechStyle: '简短精准'.repeat(6), currentState: '驻守木卫二轨道站'.repeat(6), relationships: '与沈岚长期异地通信'.repeat(5) },
      { id: 'c2', name: '沈岚', coreTraits: '执着求证'.repeat(8), speechStyle: '多用物理隐喻'.repeat(6), currentState: '留在地球阵列中心'.repeat(6), relationships: '周航搭档'.repeat(5) },
    ]),
    JSON.stringify([
      { chapterNumber: 20, title: '终局脉冲', goal: '周航在轨道站接收最终回复并作出牺牲选择', forbidden: '严禁引入瞬时通信', cast: ['周航', '沈岚'], status: 'planned' },
    ]),
    JSON.stringify([
      { id: 'f1', title: '太阳帆裂纹', detail: '第4章遗留的结构疲劳', plantedChapter: 4, targetChapter: 20, status: 'open', resolvedChapter: null, resolutionNote: '' },
    ]),
    now
  );

  saveNovelMemoryBundle(novelId, userId, {
    canonRules: [
      { id: 'r_lock_1', category: 'physics', title: '光速铁律', content: '任何信号传输不得超过真空光速', keywords: '光速,信号', isLocked: true, priority: 10 },
      { id: 'r_unlock_1', category: 'world_law', title: '普通设定', content: '背景杂项说明。'.repeat(25), keywords: '背景', isLocked: false, priority: 3 },
    ],
  });

  const chapters = [];
  for (let n = 1; n <= 20; n++) {
    const cid = `chap_${novelId}_${n}`;
    const summary = n === 19
      ? '第十九章关键收尾：主太阳帆出现三厘米裂纹，周航决定手动切断推进舱。'
      : `第${n}章摘要：执行深空巡航任务并排查日常硬件告警。`;
    db.prepare(
      `INSERT INTO chapters (id, novel_id, user_id, number, title, content, summary, content_version, updated_at)
       VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?)`
    ).run(cid, novelId, userId, n, `第${n}章`, `${summary} `.repeat(10), summary, now);
    chapters.push({ id: cid, number: n, title: `第${n}章`, content: `${summary} `.repeat(10), summary, foreshadowing: '' });
  }

  const novelRow = db.prepare('SELECT * FROM novels WHERE id = ?').get(novelId);
  const compiled20 = await compileSceneContext({
    novel: novelRow,
    chapters,
    userId,
    currentChapterNumber: 20,
    scenePrompt: '周航面对裂纹与光速延迟做最后决定',
    budgetChars: 1300,
    enableRetrieval: false,
  });

  assert.ok(compiled20.manifest.totalChars <= 1360, `Exceeded budget: ${compiled20.manifest.totalChars}`);
  assert.ok(compiled20.compiledMemoryText.includes('光速铁律'), 'Locked L0 canon rule must survive tight budget');
  assert.ok(
    compiled20.compiledMemoryText.includes('第十九章关键收尾'),
    `Ch 19 immediate anchor must survive at Ch 20! Got:\n${compiled20.compiledMemoryText}`
  );
  assert.ok(
    compiled20.manifest.layers.some((l) => l.id === 'L3_prev_anchor'),
    'Manifest should explicitly track L3_prev_anchor layer'
  );
});

test('P3.1: deleteChapterAndRemapMemory atomically renumbers chapters, chunks, timeline, epistemic, arcs, and novel JSON', async () => {
  const userId = `u_${crypto.randomBytes(4).toString('hex')}`;
  const novelId = `nov_${crypto.randomBytes(4).toString('hex')}`;
  const now = Date.now();
  db.prepare('INSERT INTO users (id, username, display_name, password_hash, role, created_at) VALUES (?, ?, ?, ?, ?, ?)').run(
    userId, `u_${userId}`, 'Writer3', 'hash', 'admin', now
  );
  db.prepare(
    `INSERT INTO novels (id, user_id, title, character_cards_json, roadmap_json, foreshadowing_json, updated_at)
     VALUES (?, ?, ?, ?, ?, ?, ?)`
  ).run(
    novelId,
    userId,
    '删章测试',
    JSON.stringify([
      {
        id: 'c1',
        name: '林远',
        coreTraits: '果断',
        speechStyle: '干脆',
        currentState: '抵达港口',
        relationships: '',
        stateHistory: [
          { chapterNumber: 1, state: '出发' },
          { chapterNumber: 2, state: '中转站' },
          { chapterNumber: 4, state: '抵达港口' },
        ],
      },
    ]),
    JSON.stringify([
      { chapterNumber: 1, title: '一', goal: 'g1', forbidden: '', cast: [], status: 'done' },
      { chapterNumber: 2, title: '二', goal: 'g2', forbidden: '', cast: [], status: 'drafting' },
      { chapterNumber: 3, title: '三', goal: 'g3', forbidden: '', cast: [], status: 'planned' },
      { chapterNumber: 4, title: '四', goal: 'g4', forbidden: '', cast: [], status: 'planned' },
    ]),
    JSON.stringify([
      { id: 'f1', title: '怀表', detail: '旧怀表', plantedChapter: 1, targetChapter: 4, status: 'open', resolvedChapter: null, resolutionNote: '' },
    ]),
    now
  );

  const cids = [];
  for (let n = 1; n <= 4; n++) {
    const cid = `chap_${novelId}_${n}`;
    cids.push(cid);
    const body = `第${n}章正文，林远沿着海堤检查灯塔蓄电池与信号灯，记录下每个夜晚的潮位变化与风速数据。`.repeat(4);
    db.prepare(
      'INSERT INTO chapters (id, novel_id, user_id, number, title, content, content_version, updated_at) VALUES (?, ?, ?, ?, ?, ?, 1, ?)'
    ).run(cid, novelId, userId, n, `第${n}章`, body, now);
    await indexChapterMemoryChunks({ novelId, userId, chapter: { id: cid, number: n, title: `第${n}章`, content: body, contentVersion: 1 }, characterNames: ['林远'] });
  }

  saveNovelMemoryBundle(novelId, userId, {
    arcs: [{ id: 'a1', arcNumber: 1, title: '启程', startChapter: 1, endChapter: 4, goal: '到达港口', summary: '', status: 'drafting' }],
    epistemicFacts: [
      {
        id: 'e1',
        factKey: '灯塔密道',
        factSummary: '灯塔下方有补给通道',
        introducedChapter: 3,
        knownBy: ['林远'],
        unknownBy: ['港口守卫'],
        learnedEvents: [
          { name: '林远', chapterNumber: 3, status: 'known' },
          { name: '港口守卫', chapterNumber: 3, status: 'unaware' },
        ],
        status: 'active',
      },
    ],
    timelineEvents: [
      { id: 't2', chapterId: cids[1], chapterNumber: 2, storyTime: 'D2', location: '中转站', summary: '第2章事件', involvedChars: [], keyItems: [], source: 'auto' },
      { id: 't3', chapterId: cids[2], chapterNumber: 3, storyTime: 'D3', location: '灯塔', summary: '第3章事件', involvedChars: [], keyItems: [], source: 'manual' },
      { id: 't4', chapterId: cids[3], chapterNumber: 4, storyTime: 'D4', location: '港口', summary: '第4章事件', involvedChars: [], keyItems: [], source: 'auto' },
    ],
  });

  // Delete Chapter 2!
  const delRes = deleteChapterAndRemapMemory(cids[1], userId);
  assert.equal(delRes.ok, true);
  assert.equal(delRes.remainingCount, 3);

  const remChaps = db.prepare('SELECT id, number FROM chapters WHERE novel_id = ? ORDER BY number ASC').all(novelId);
  assert.deepEqual(remChaps.map((c) => [c.id, c.number]), [[cids[0], 1], [cids[2], 2], [cids[3], 3]]);

  const chunksCh3 = db.prepare('SELECT chapter_number FROM novel_memory_chunks WHERE chapter_id = ?').all(cids[2]);
  assert.ok(chunksCh3.length > 0 && chunksCh3.every((r) => r.chapter_number === 2), 'Old Ch 3 chunks must remap to Ch 2');

  const bundle = getNovelMemoryBundle(novelId, userId);
  assert.equal(bundle.timelineEvents.find((e) => e.id === 't2'), undefined, 'Deleted chapter timeline event must be removed');
  assert.equal(bundle.timelineEvents.find((e) => e.id === 't3')?.chapterNumber, 2, 'Old Ch 3 timeline must remap to Ch 2');
  assert.equal(bundle.timelineEvents.find((e) => e.id === 't4')?.chapterNumber, 3, 'Old Ch 4 timeline must remap to Ch 3');
  assert.equal(bundle.epistemicFacts[0].introducedChapter, 2, 'Epistemic introducedChapter 3 -> 2');
  assert.equal(bundle.epistemicFacts[0].learnedEvents[0].chapterNumber, 2, 'Epistemic learnedEvent 3 -> 2');
  assert.equal(bundle.arcs[0].endChapter, 3, 'Arc endChapter 4 -> 3');

  const updatedNovel = db.prepare('SELECT roadmap_json, foreshadowing_json, character_cards_json FROM novels WHERE id = ?').get(novelId);
  const road = JSON.parse(updatedNovel.roadmap_json);
  assert.deepEqual(road.map((r) => r.chapterNumber), [1, 2, 3]);
  const fsItems = JSON.parse(updatedNovel.foreshadowing_json);
  assert.equal(fsItems[0].targetChapter, 3, 'Foreshadowing targetChapter 4 -> 3');
  const cards = JSON.parse(updatedNovel.character_cards_json);
  assert.deepEqual(cards[0].stateHistory.map((h) => h.chapterNumber), [1, 3], 'Character stateHistory must drop Ch 2 and shift Ch 4 -> 3');
});

// ───────────────────────────────────────────────────────────────────────────
// P3.1 + P3.2 E2E Server Test: CAS 409, Idempotent Upload Status, Reconnect Settle
// ───────────────────────────────────────────────────────────────────────────

function getFreePort() {
  return new Promise((resolve, reject) => {
    const srv = net.createServer();
    srv.listen(0, '127.0.0.1', () => {
      const addr = srv.address();
      srv.close(() => resolve(addr.port));
    });
    srv.on('error', reject);
  });
}

async function waitForServer(baseUrl, timeoutMs = 10_000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    try {
      const res = await fetch(`${baseUrl}/api/ping`);
      if (res.ok) return;
    } catch {
      // retry
    }
    await new Promise((r) => setTimeout(r, 80));
  }
  throw new Error(`Server did not start at ${baseUrl}`);
}

test('P3 E2E: apply-memory-diff 409 CAS, idempotent upload-status/finalize, and reconnect-idle settle + late train_failed guard', async () => {
  const port = await getFreePort();
  const dataDir = fs.mkdtempSync(path.join(os.tmpdir(), 'edda-p3-e2e-'));
  const baseUrl = `http://127.0.0.1:${port}`;
  const wsBase = `ws://127.0.0.1:${port}`;
  const workerToken = 'edda_wk_p3_e2e_token';

  const srv = spawn(process.execPath, ['server/index.mjs'], {
    cwd: process.cwd(),
    env: {
      ...process.env,
      PORT: String(port),
      EDDA_DATA_DIR: dataDir,
      EDDA_WORKER_TOKEN: workerToken,
      EDDA_WORKER_GRACE_MS: '5000',
      EDDA_RECONNECT_SETTLE_MS: '600',
    },
    stdio: ['ignore', 'pipe', 'pipe'],
  });

  let stderrBuf = '';
  srv.stderr.on('data', (d) => {
    stderrBuf += d.toString();
  });

  try {
    await waitForServer(baseUrl);

    // 1. Register admin user
    const reg = await fetch(`${baseUrl}/api/auth/register`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ username: 'p3admin', displayName: 'P3Admin', password: 'password123' }),
    });
    assert.equal(reg.status, 200, `register failed: ${stderrBuf}`);
    const cookie = (reg.headers.get('set-cookie') || '').split(';')[0];

    const apiFetch = async (urlPath, opts = {}) => {
      const r = await fetch(`${baseUrl}${urlPath}`, {
        ...opts,
        headers: {
          Cookie: cookie,
          ...(opts.body ? { 'Content-Type': 'application/json' } : {}),
          ...(opts.headers || {}),
        },
      });
      return { status: r.status, body: await r.json().catch(() => ({})) };
    };

    // 2. CAS 409 on /apply-memory-diff when chapter content advances
    const wsRes = await apiFetch('/api/workspace');
    assert.equal(wsRes.status, 200);
    const novelId = wsRes.body.novel.id;
    const chap = wsRes.body.chapters[0];
    const ver1 = chap.contentVersion;
    assert.equal(ver1, 1);

    const updRes = await apiFetch(`/api/chapters/${chap.id}`, {
      method: 'PUT',
      body: JSON.stringify({ content: '新版正文内容，用户刚刚又改写了一大段情节。' }),
    });
    assert.equal(updRes.status, 200);
    assert.equal(updRes.body.contentVersion, 2);

    const staleApply = await apiFetch(`/api/novels/${novelId}/apply-memory-diff`, {
      method: 'POST',
      body: JSON.stringify({
        chapterId: chap.id,
        expectedContentVersion: ver1,
        diff: { summary: '旧版摘要' },
      }),
    });
    assert.equal(staleApply.status, 409);
    assert.equal(staleApply.body.code, 'CONTENT_VERSION_CONFLICT');

    const freshApply = await apiFetch(`/api/novels/${novelId}/apply-memory-diff`, {
      method: 'POST',
      body: JSON.stringify({
        chapterId: chap.id,
        expectedContentVersion: 2,
        diff: { summary: '新版摘要' },
      }),
    });
    assert.equal(freshApply.status, 200);
    assert.equal(freshApply.body.chapter.archivedVersion,2);
    for (const state of ['draft','review']) {
      const changed = await apiFetch('/api/chapters/'+chap.id,{method:'PUT',body:JSON.stringify({archiveState:state})});
      assert.equal(changed.status,200);
      const saved = await apiFetch('/api/workspace');
      assert.equal(saved.body.chapters[0].archiveState,state);
      for (const route of ['extract-memory-diff','apply-memory-diff']) {
        const held = await apiFetch('/api/novels/'+novelId+'/'+route,{method:'POST',
          body:JSON.stringify({chapterId:chap.id,automatic:true,diff:{summary:'不应写入'}})});
        assert.equal(held.body.code,'ARCHIVE_HELD');
      }
    }
    const staleExtract=await apiFetch('/api/novels/'+novelId+'/extract-memory-diff',{
      method:'POST',body:JSON.stringify({chapterId:chap.id,content:'未持久化的正文版本'})});
    assert.equal(staleExtract.body.code,'CONTENT_VERSION_CONFLICT');
    const reviewed=await apiFetch('/api/novels/'+novelId+'/apply-memory-diff',{method:'POST',
      body:JSON.stringify({chapterId:chap.id,expectedContentVersion:2,diff:{summary:'手工核准'}})});
    assert.equal(reviewed.body.chapter.archiveState,'ready');
    assert.equal(reviewed.body.chapter.summary,'手工核准');

    // 3. Create dataset & training run first (so isAdapterUploadAborted recognizes the active run!)
    const dsRes = await apiFetch('/api/datasets', {
      method: 'POST',
      body: JSON.stringify({
        name: 'p3-ds',
        filename: 'p3.jsonl',
        content: '{"messages":[{"role":"user","content":"写一段深空"},{"role":"assistant","content":"星尘在舷窗外缓慢滑过，雷达屏幕静默如水。"}]}\n',
      }),
    });
    assert.equal(dsRes.status, 200);
    const datasetId = dsRes.body.dataset.id;

    // Connect mock train worker
    const connectWorker = (status = 'idle', activeRunId = null) =>
      new Promise((resolve, reject) => {
        const ws = new WebSocket(`${wsBase}/ws/worker?token=${workerToken}`);
        const inbox = [];
        ws.on('open', () => {
          ws.send(
            JSON.stringify({
              type: 'register',
              workerId: 'wk_p3_train',
              bootId: 'boot_p3_1',
              name: 'gpu-p3',
              role: 'train',
              engine: 'transformers',
              gpuName: 'RTX 5090',
              vramTotalMb: 32768,
              baseModel: 'Qwen/Qwen3-14B',
              status,
              activeRunId,
              loadedLoras: [],
            })
          );
          resolve({ ws, inbox });
        });
        ws.on('message', (raw) => inbox.push(JSON.parse(raw.toString('utf8'))));
        ws.on('error', reject);
      });

    const w1 = await connectWorker('idle', null);
    const runRes = await apiFetch('/api/runs', {
      method: 'POST',
      body: JSON.stringify({
        datasetId,
        name: 'P3 Reconnect Run',
        baseModel: 'Qwen/Qwen3-14B',
        trainMethod: 'sft_lora',
        config: { epochs: 1, batchSize: 1, gradAccum: 1, cutoffLen: 512, learningRate: 1e-4 },
      }),
    });
    assert.equal(runRes.status, 200);
    const runId = runRes.body.run.id;
    const adapterKey = `edda_${runId.replace(/^run_/, '')}`;

    // Wait for train_start
    for (let i = 0; i < 30 && !w1.inbox.some((m) => m.type === 'train_start'); i++) {
      await new Promise((r) => setTimeout(r, 50));
    }
    assert.ok(w1.inbox.some((m) => m.type === 'train_start' && m.runId === runId));

    // Idempotent LoRA chunk upload on this active run: upload 2 chunks -> assemble -> upload-status reports completed:true -> retry finalize succeeds
    const part0 = Buffer.from('AAAA_FIRST_CHUNK_BYTES_0000');
    const part1 = Buffer.from('BBBB_SECOND_CHUNK_BYTES_1111');
    const fullArchive = Buffer.concat([part0, part1]);
    const fullSha = crypto.createHash('sha256').update(fullArchive).digest('hex');

    const c0 = await fetch(`${baseUrl}/api/worker/loras/${adapterKey}/upload-chunk?index=0&total=2&token=${workerToken}`, {
      method: 'POST',
      body: part0,
    });
    assert.equal(c0.status, 200);
    const c1 = await fetch(
      `${baseUrl}/api/worker/loras/${adapterKey}/upload-chunk?index=1&total=2&sha256=${fullSha}&token=${workerToken}`,
      { method: 'POST', body: part1 }
    );
    assert.equal(c1.status, 200);
    assert.equal((await c1.json()).done, true);

    const stRes = await fetch(`${baseUrl}/api/worker/loras/${adapterKey}/upload-status?token=${workerToken}`);
    assert.equal(stRes.status, 200);
    const stBody = await stRes.json();
    assert.equal(stBody.completed, true);
    assert.equal(stBody.sha256, fullSha);
    assert.equal(stBody.storageUri, `local://${adapterKey}.tar.gz`);

    // Simulate lost HTTP response on final chunk: worker retries POST index=1 after server already deleted .chunks!
    const retryFinal = await fetch(
      `${baseUrl}/api/worker/loras/${adapterKey}/upload-chunk?index=1&total=2&sha256=${fullSha}&token=${workerToken}`,
      { method: 'POST', body: part1 }
    );
    assert.equal(retryFinal.status, 200, 'Retried final chunk after assembly must succeed idempotently');
    const retryFinalBody = await retryFinal.json();
    assert.equal(retryFinalBody.done, true);
    assert.equal(retryFinalBody.alreadyCompleted, true);

    // 4. Disconnect-then-complete reconnect ordering & late train_failed protection
    // Simulate WS drop mid-run
    w1.ws.terminate();
    await new Promise((r) => setTimeout(r, 120));

    // Worker finishes training while offline, reconnects reporting `idle`, then flushes buffered `train_complete` 150ms later!
    const w2 = await connectWorker('idle', null);
    await new Promise((r) => setTimeout(r, 150));

    // Run MUST still be `running` during the settle window (not prematurely failed!)
    const midDetail = await apiFetch(`/api/runs/${runId}`);
    assert.equal(midDetail.body.run.status, 'running', 'Run must not prematurely fail while waiting for buffered completion event');

    // Now worker flushes buffered train_complete
    w2.ws.send(
      JSON.stringify({
        type: 'train_complete',
        runId,
        eventSeq: 1,
        bootId: 'boot_p3_1',
        adapterKey: `edda_${runId.replace(/^run_/, '')}`,
        storageType: 'local',
        storageUri: `local://edda_${runId.replace(/^run_/, '')}.tar.gz`,
        finalLoss: 1.23,
        sizeMb: 42.5,
      })
    );
    await new Promise((r) => setTimeout(r, 150));

    const doneDetail = await apiFetch(`/api/runs/${runId}`);
    assert.equal(doneDetail.body.run.status, 'completed', 'Buffered train_complete must complete the run cleanly');

    // Wait past EDDA_RECONNECT_SETTLE_MS (600ms) AND send a late spurious train_failed -> must NOT overwrite completed!
    await new Promise((r) => setTimeout(r, 700));
    w2.ws.send(
      JSON.stringify({
        type: 'train_failed',
        runId,
        eventSeq: 2,
        bootId: 'boot_p3_1',
        error: 'stale network hiccup',
      })
    );
    await new Promise((r) => setTimeout(r, 120));

    const afterLateFail = await apiFetch(`/api/runs/${runId}`);
    assert.equal(afterLateFail.body.run.status, 'completed', 'Late train_failed must NEVER overwrite a completed run');

    w2.ws.close();
  } finally {
    srv.kill('SIGTERM');
    await new Promise((r) => setTimeout(r, 200));
    fs.rmSync(dataDir, { recursive: true, force: true });
  }
});
