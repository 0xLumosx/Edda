import test from 'node:test';
import assert from 'node:assert/strict';
import { chapterReview, quoteLocations, reviewAlerts } from '../src/lib/reviewLocations.ts';
import { checkProbe, probeContext } from '../src/lib/trainingProbe.ts';
import { proseChars } from '../src/lib/proseQuality.ts';

test('saved continuations locate quoted text and bound unquoted notes to the actual scene',()=>{
  const old = '雾散了。\n\n船到了。';
  const scene = '  他系紧缆绳。\r\n\r\n 水手又说：“雾还没有散。”';
  const text = old+'\n\n'+scene;
  const n = proseChars(scene);
  const trace = '【已写 '+n+' 字】第 1 幕　记录\n\n【逐幕初审，供对照】\n已核实排除\n\n【待复核】\n'+
    '第 1 幕　动作顺序不对\n第 1 幕　前文“雾散了”与本幕“雾还没有散”有冲突\n新增 '+n+' 字，目标范围为 40～60 字\n未直接匹配要求中的量值 三米';
  const items = chapterReview(text,trace,'三米');
  assert.equal(items.length,4);
  assert.equal(items[0].locations[0].label,'幕首 · 第 3～4 段');
  assert.equal(items[0].locations[0].start,text.indexOf('他'));
  assert.deepEqual(items[1].locations.map(p=>text.slice(p.start,p.end)),['雾散了','雾还没有散']);
  assert.equal(items[2].locations.length+items[3].locations.length,0);
  assert.equal(chapterReview(text+'新增',trace,'')[0].locations.length,0);
  assert.equal(chapterReview(text,'【编辑脑校订全章】\n'+trace,'')[0].locations.length,0);
  assert.equal(chapterReview(text,trace.replace('雾还没有散','早就晴了'),'')[1].locations.length,1);
});

test('preserves paragraph spacing, nested dialogue, repeated quotes and character positions',()=>{
  const text = ' 🛶他喊：“出来！”\r\n\r\n  桥下无人。\n桥下无人。';
  const [first,second] = chapterReview(text,'【待复核】分幕不完整\n\n【逐项复核】已处理\n\n【待复核】\n“他喊：“出来！””与“桥下无人。”　时间不符\n分幕不完整','');
  assert.equal(first.locations.length,0);
  assert.equal(second.locations.length,3);
  assert.equal(second.locations[0].label,'第 1 段 · 第 2 字');
  assert.equal(second.locations[2].label,'第 3 段 · 第 1 字');
  assert.deepEqual(quoteLocations(text,['找不到的位置']),[]);
  assert.equal(chapterReview(text,'【待复核】\n“旧的句子”　未找到','')[0].locations.length,0);
});

test('probe copy and repetition recover original punctuation and both locations',()=>{
  const fragment = '码头边堆满橡木箱子，仓库里飘来机油和松节油混合的气味。';
  const draft = fragment+'雨停以后，老水手穿过货场，手里拿着新送来的清单。';
  const prompt = '【上一段已定稿末尾】\n一路无话。\n【待文风改写的剧情逻辑初稿】'+draft;
  const text = draft+'\n\n'+fragment.replace('，','。');
  const q = checkProbe(prompt,text,'长度上限');
  const {draft:d,prev} = probeContext(prompt);
  const items = reviewAlerts(text,q.alerts,d,prev);
  const repeats = items.find(i=>i.reason.startsWith('内部重复'));
  assert.equal(repeats.locations.length,2);
  assert.ok(text.slice(repeats.locations[1].start,repeats.locations[1].end).includes('。仓库'));
  assert.equal(items.find(i=>i.reason.startsWith('与题干')).locations[0].start,0);
  assert.match(items.at(-1).locations[0].label,/结尾/);
  const trace = '【续写范围】前文 '+proseChars(draft)+' 字，新增 '+proseChars(fragment)+' 字\n\n【待复核】\n重复前文 '+proseChars(fragment.replace(/[，。]/g,''))+' 字';
  assert.equal(chapterReview(text,trace,'')[0].locations.length,2);
  const only = reviewAlerts(fragment,['重复前文 20 字'],'',draft)[0];
  assert.equal(only.locations.length,1);
});

test('similar turns, adjacent lines and repeated sentence openings use actual matching evidence',()=>{
  for (const text of [
    '“你把那把红色的钥匙放在哪里了？”\n“你把那把蓝色的钥匙放在哪里了？”',
    '陌生人慢慢松开了手指。陌生人慢慢松开了手指。',
    '远处的林子里立着一棵树。远处的林子里飞出几只鸟。远处的林子里卷起了风沙。远处的林子里传出汽笛声。',
    '“左边！”“左边！”“左边！”',
  ]) {
    const {alerts} = checkProbe('',text);
    assert.ok(alerts.length);
    for(const item of reviewAlerts(text,alerts,'')) assert.ok(item.locations.length>=2,item.reason);
  }
});

test('a repeated short reply does not highlight narration, old turns or a different run',()=>{
  const previous = '好的天气。他说：“好！”“好！”';
  const next = '“好！”好天气持续了很多天，终于可以出去走走了。“好！”';
  const text = previous+'\n\n'+next;
  const alert = '相同引语连续出现 3 次';
  const locations = reviewAlerts(text,[alert],'',previous,previous.length+2)[0].locations;
  assert.equal(locations.length,3);
  for(const spot of locations) assert.equal(text.slice(spot.start-1,spot.end+1),'“好！”');
  const probe = reviewAlerts(next,[alert],'',previous)[0];
  assert.deepEqual(probe.locations.map(p=>next.slice(p.start,p.end)),['好！']);
  assert.equal(reviewAlerts('“好！”',[alert],'')[0].locations.length,0);
});
