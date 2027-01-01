import test from 'node:test';
import assert from 'node:assert/strict';
import os from 'node:os';
import fs from 'node:fs';
import path from 'node:path';
process.env.EDDA_DATA_DIR=fs.mkdtempSync(path.join(os.tmpdir(),'DELETABLE-edda-revision-'));
const {remapReviews}=await import('../server/bookRevision.mjs');
const {workCandidates,reviewWorks,validateWorks}=await import('../server/workReview.mjs');

test('revision remaps only uniquely matching corrections after text offsets move',()=>{
  const left='屋外下起雨来。'.repeat(13);
  const text=left+'己经'+left;
  const edit={id:'a',index:0,offset:left.length,before:'己',after:'已'};
  const job={boundaryHash:'v',edits:[edit],results:[{...edit,decision:'correct',reason:'正字'}]};
  const moved={...edit,index:1,offset:left.length+1,id:'b'};
  const next=[{text:'序'},{text:'雨'+text}];
  const map=(rows,edits)=>remapReviews(job,[{text}],rows,edits);
  const [r]=map(next,[moved]);
  assert.deepEqual([r.id,r.index,r.offset,r.decision,r.reusedFrom.id],['b',1,moved.offset,'correct','a']);
  assert.equal(map(next,[{...moved,after:'以'}]).length,0);
  assert.equal(map([next[0],{text:next[1].text.replace('己经','己身')}],[moved]).length,0);
  assert.equal(map([...next,next[1]],[moved,{...moved,id:'c',index:2}]).length,0);
  job.results[0].offset=0;
  assert.equal(map(next,[moved]).length,0);
});

test('review catches old false positives and missing works, preserves uncertainty and rejects invented edits',async()=>{
  const prose='街角有人点起一盏灯，照出了门前的积雪。'.repeat(24);
  const lines=['序章',prose,'第一章',prose,'雾中','一',prose,'春风','第一回',prose];
  const plan=workCandidates(lines,'','合集',[{line:1},{line:3,name:'作品 2',heading:false,reason:'存疑'}]);
  assert.deepEqual(plan.items.map(i=>i.line),[3,5,8]);
  assert.equal(plan.items[0].previousSection,'序章');
  assert.equal(plan.items[1].previousSection,undefined);
  const contrary=await reviewWorks(plan,{ask:async(_,p,parse)=>parse(JSON.stringify({
    results:p.items.map(({line})=>({line,decision:'split',reason:'人物变化'}))
  }))});
  assert.equal(contrary.decisions[0].decision,'uncertain');
  const restart=workCandidates(['序幕',prose,'第一回',prose,'第二回',prose,'第一回',prose],'','选集');
  assert.equal(restart.items[0].previousSection,'已有编号章节');
  assert.ok(plan.items.every(i=>i.before.length<=180 && i.after.length<=180 && i.candidate.length<=90));
  const rows=plan.items.map(({line},i)=>({line,decision:['merge','split','uncertain'][i],reason:'依据前后文'}));
  const check=await reviewWorks(plan,{ask:async(_,p,parse)=>parse(JSON.stringify({results:rows}))});
  assert.deepEqual(check.starts.map(s=>s.line),[1,5,8]);
  assert.equal(check.decisions[2].decision,'uncertain');
  for(const first of [null,{...rows[0],line:99},rows[1],{...rows[0],text:'替代正文'},{...rows[0],decision:'accept'}])
    assert.throws(()=>validateWorks(JSON.stringify({results:[first,...rows.slice(1)]}),plan.items),/边界/);
});
