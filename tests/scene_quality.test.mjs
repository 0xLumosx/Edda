import test from 'node:test';
import assert from 'node:assert/strict';
import os from 'node:os';
import fs from 'node:fs';
import path from 'node:path';
import {checkProbe,rewriteSuite} from '../src/lib/trainingProbe.ts';
import {inspectProse} from '../src/lib/proseQuality.ts';
import {reviewedPairs} from '../scripts/review_preferences.mjs';
process.env.EDDA_DATA_DIR=fs.mkdtempSync(path.join(os.tmpdir(),'DELETABLE-scenes-'));
const {collectWorks,renderScene}=await import('../server/sceneCorpus.mjs');

test('short quotes, changing nouns and stop labels',()=>{
  const dual='“这不可能！”林启说。\n“这不可能！”陈默说。\n';
  assert.equal(inspectProse('',dual.repeat(4)).dialogueRun,8);
  assert.equal(inspectProse('',dual).dialogue,100);
  const s=['耳朵','下巴','嘴唇','眼睛','鼻子'].map(t=>'他伸手摸了摸自己的'+t+'，然后放下手。').join('');
  assert.equal(inspectProse('',s).phraseRun,5);
  assert.ok(checkProbe('冷湖封存上报北京',s,'原始 · 长度上限').alerts.includes('达到生成上限'));
  const scattered=('“洪水”'+ '在黑暗的山地里他们继续行军，走了整整一夜。').repeat(3);
  assert.equal(inspectProse('',scattered).dialogueRun,1);
});
test('reviewed boundaries split inside rows, isolate works and reject duplicates',()=>{
  const manifest={starts:[{index:0,split:'train'},{index:0,marker:'第二本',split:'validation'},
    {index:1,marker:'第三本',split:'test'}]};
  const works=collectWorks([{text:'甲'.repeat(150)+'第二本'+'乙'.repeat(200)},
    {text:'乙'.repeat(20)+'续文第三本'+'丙'.repeat(180)}],manifest);
  assert.equal(works[1].text,'\0'+'乙'.repeat(200)+'续文');
  assert.throws(()=>collectWorks([{text:'甲'.repeat(150)+'第二本'+'甲'.repeat(200)},
    {text:'第三本'+'丙'.repeat(180)}],manifest),/重复/);
});
test('positions follow actual context, not an optional tail removed by cutoff',async()=>{
  const b={measure:async m=>({tokens:m[1].content.includes('上一段')?2000:800,cutoffLen:1800})};
  const r=await renderScene(b,{answer:'这是完整结尾。',draft:'结束',pov:'第三人称',style:'',tail:'前段',ending:true});
  assert.equal(r.sftBudget.position,'single');
  assert.match(r.messages[0].content,/停在本幕/);
  const suite=rewriteSuite({seed:42});assert.deepEqual(suite.seeds,[42,137]);
  assert.equal(suite.cases.length,2);
  assert.match(suite.cases[0].messages[1].content,/上一段/);
  const pair={messages:[{role:'system',content:'写正文'},{role:'user',content:'开门'}],source:'qa',
    reason:'复读',split:'train',chosen:'他开门。',rejected:'他敲了敲门。'.repeat(5)};
  assert.throws(()=>reviewedPairs([pair,{...pair,split:'validation',rejected:'另一个负例'}]),/跨区/);
});

test('monitor only measures text, without plot or numeric judgements for any prompt',()=>{
  const plain='屋里一片漆黑。';
  for (const prompt of ['冷湖封存上报北京，延迟十四秒。', ...rewriteSuite({}).cases.map(c=>c.messages[1].content),
    '十秒后关闭舱门。停在签字。']) {
    const q=checkProbe(prompt,plain);
    assert.deepEqual(q.alerts,[]);
    assert.ok(!('missing' in q));
  }
  const shared='时间过去了很久山里的雨还没有停'.repeat(4);
  assert.ok(checkProbe(shared,shared).alerts.some(a=>a.includes('连续重合')));
  assert.equal(checkProbe('山下小镇空无一人',shared).overlap,'');
});
