import assert from 'node:assert/strict';
import test from 'node:test';
import {DatabaseSync} from 'node:sqlite';
import {withBookProgress} from '../server/bookProgress.mjs';
import {bookTracks} from '../src/lib/bookTracks.ts';

const resume=Date.parse('2026-12-31T18:00:00+08:00');
function sample(t,overrides={},draftWindow) {
  const db=new DatabaseSync(':memory:');
  t.after(()=>db.close());
  db.exec(`CREATE TABLE book_jobs(id TEXT, data TEXT);
    CREATE TABLE plot_artifacts (source_id TEXT, prose_hash TEXT, kind TEXT);
    INSERT INTO book_jobs VALUES('a','{"source":{"id":"published"}}'),('b','{"pendingSourceId":"new"}'),('c','{"source":{"id":"reviewed"}}');
    INSERT INTO plot_artifacts VALUES ('new','one','scene_candidate_v1_compact4_worker_0'),
      ('new','two','scene_candidate_v1_compact4_worker_0'),('new','two','scene_candidate_v1_compact4_worker_0'),
      ('new','one','scene_candidate_v1_compact4_worker_1'),('new','one','rewrite'),
      ('old','one','scene_candidate_v1_compact4_worker_0'),('new','three','scene_candidate_v1_compact4_editor_api_0'),
      ('reviewed','alpha','rewrite'),('reviewed','beta','rewrite');`);
  const lanes={initial:700,retry:30,gpuOnline:true,paused:true,review:'cutting',
    reviewBook:'转场',gpuBook:'港口',cutCurrent:27,cutTotal:312,...overrides};
  const others=[
    {name:'归途',progress:{current:103,total:103,lanes,draftWindow},stage:'extracting',reviewBreaks:[[resume-3600000,resume]]},
    {name:'港口',progress:{current:99,total:308},stage:'queued'},
    {name:'转场',progress:{current:17,total:34},stage:'extracting'},
  ].map((r,position)=>({...r,kind:'book',position,other:true}));
  const entries=others.map((r,i)=>({key:'book:'+'abc'[i],bookName:r.name,lane:{counts:()=>({n:i===1?7:0,retries:2})},
    describe:()=>({...r,progress:{...r.progress,processed:12}})}));
  const queue={scheduledBooks:()=>entries};
  const read=()=>withBookProgress({items:[],others:others.map(r=>({...r}))},queue,db);
  const tracks=()=>bookTracks(read(),resume-5000);
  return {db,entries,others,tracks,read,lanes};
}

test('queue head, GPU and cutter are distinct, only scoped counts leave the server',t=>{
  const {tracks,read,lanes,db}=sample(t);
  db.exec('PRAGMA query_only=ON');
  const {cards:[gpu,cut,review],label}=tracks();
  assert.deepEqual([gpu.book,gpu.current,gpu.total],['港口',3,10]);
  assert.match(gpu.detail,/待初提 5 · 待重提 2/);
  assert.deepEqual([cut.book,cut.current,cut.total],['转场',27,312]);
  assert.equal(review.book,undefined);
  assert.match(review.detail,/18:00/);
  assert.equal(label(0),'入库队首');
  assert.equal(label(1),'GPU 提炼');
  assert.equal(label(2),'DeepSeek 场景切分');
  assert.ok(!lanes.tracks);
  assert.doesNotMatch(JSON.stringify(read()),/book:|published|reviewed|prose_hash|pendingSourceId/);
});

test('normal review uses active book, distinguishes aligned plots from scan position and clears old cuts',t=>{
  const {tracks}=sample(t,{review:'active',paused:false});
  const [gpu,cut,review]=tracks().cards;
  assert.equal(gpu.book,'港口');
  assert.equal(cut.book,undefined);
  assert.deepEqual([review.book,review.current,review.total],['转场',12,34]);
  assert.match(review.status,/2 条/);
});

test('streamed planning has its own batches and the alignment denominator is still unknown',t=>{
  const {others,tracks}=sample(t,{review:'active',paused:false});
  others[2].stage='planning';
  const [,cut,review]=tracks().cards;
  assert.deepEqual([cut.book,cut.current,cut.total],['转场',17,34]);
  assert.deepEqual([review.book,review.current,review.total],['转场',12,undefined]);
  others[2].stage='reviewing';
  assert.ok(!tracks().cards[2].book && !tracks().cards[1].book);
});

test('preview, hand-off, outage, wait and recovery never borrow the head counts',t=>{
  const draft={bookName:'港口',current:6,total:15,waiting:false,resumeAt:resume};
  const {tracks,lanes}=sample(t,{gpuBook:undefined},draft);
  const [gpu]=tracks().cards;
  assert.deepEqual([gpu.book,gpu.current,gpu.total],['港口',6,15]);
  lanes.gpuBook='港口';
  assert.equal(tracks().cards[0].current,3);
  lanes.gpuOnline=false;
  assert.equal(tracks().cards[0].book,undefined);
  lanes.gpuOnline=true;delete lanes.gpuBook;
  draft.waiting=true;lanes.review='waiting';
  assert.ok(tracks().cards.every(c=>!c.book && !c.total));
  lanes.paused=false;lanes.review='paused';draft.recovering=true;
  assert.match(tracks().cards[1].status,/重试/);
  assert.match(tracks().cards[2].status,/重试/);
});

test('ambiguous jobs and missing counters never take another book’s progress',t=>{
  const {tracks,entries,db}=sample(t);
  entries[2].bookName='港口';
  entries[2].lane=entries[1].lane;
  assert.equal(tracks().cards[0].total,undefined);
  entries[2].bookName='转场';
  db.exec('DROP TABLE plot_artifacts');
  assert.match(tracks().notes,/暂不可用/);
  assert.equal(tracks().cards[0].total,undefined);
  assert.equal(tracks().cards[1].current,27);
});

test('traditional queue keeps its existing single progress display',()=>{
  assert.equal(bookTracks({items:[{position:0,progress:{current:2,total:12}}]}),undefined);
});
