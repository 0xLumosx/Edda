import test from 'node:test';
import assert from 'node:assert/strict';
import {DatabaseSync} from 'node:sqlite';
import {mkdtempSync} from 'node:fs';
import {join} from 'node:path';
import {tmpdir} from 'node:os';
import {arm,inspect,recover} from '../scripts/recover_locked_batch.mjs';
import {runReviewSchedule} from '../server/reviewSchedule.mjs';

const locked='本批次已暂停。database is locked';
function fixture(t) {
  const db=new DatabaseSync(':memory:');
  t.after(()=>db.close());
  db.exec(`CREATE TABLE dataset_queue(seq INTEGER,task TEXT,owner TEXT,request TEXT,parked INTEGER);
    CREATE TABLE book_jobs(id TEXT,user_id TEXT,data TEXT,updated_at INTEGER)`);
  for(const i of [1,2]) {
    const req={schedule:{batchId:'b',workerId:'gpu1',partnerId:'gpu2',additionalIds:['gpu3'],independent:true},
      op:'confirm',consent:true,sceneConsent:true,channelVersion:'1',sha256:'s'+i};
    db.prepare('INSERT INTO dataset_queue VALUES (?,?,?,?,0)').run(i,'book:'+i,'u',JSON.stringify(req));
    db.prepare("INSERT INTO book_jobs VALUES (?,'u','{}',123)").run(String(i));
  }
  const scope=arm(db,'b');
  const pause=(error=locked)=>{
    db.exec('UPDATE dataset_queue SET parked=1');
    db.prepare('UPDATE book_jobs SET data=?,updated_at=updated_at+1').run(JSON.stringify({status:'paused',error}));
  };
  return {db,scope,pause};
}

test('only the unchanged locked batch can request resumption, with no new consent',async t=>{
  const {db,scope,pause}=fixture(t);
  assert.equal(inspect(db,scope).state,'active');
  pause();
  const before=inspect(db,scope);
  let posts=0;
  const call=async(route,body)=>{
    if(!body)return {queue:{total:0,parked:{total:2,revision:'r',items:[{},{}]}}};
    assert.equal(route,'datasets/resume-paused');
    assert.deepEqual(body,{scope:'mine',revision:'r',consent:false});
    posts++;
    db.exec('UPDATE dataset_queue SET parked=0,seq=seq+100');
    return {accepted:2,skipped:[]};
  };
  assert.equal((await recover(db,scope,before,call)).state,'resumed');
  assert.equal((await recover(db,scope,before,call)).state,'changed');
  assert.equal(posts,1);
  db.exec('DELETE FROM dataset_queue WHERE seq=101');
  pause();
  db.exec(`UPDATE dataset_queue SET request=json_set(request,'$.schedule.additionalIds[1]','wk_colab_l4_42')`);
  assert.equal(inspect(db,scope).count,1);
  db.exec('DELETE FROM dataset_queue');
  assert.equal(inspect(db,scope).state,'finished');
});

test('manual pause, other errors, changed inputs and other queues stay parked',async t=>{
  const {db,scope,pause}=fixture(t);
  for(const reason of ['已暂停，可继续处理。','本批次已暂停。HTTP 503',locked+' extra']) {
    pause(reason);
    assert.equal(inspect(db,scope).state,'held');
  }
  pause();
  for(const query of [
    "UPDATE dataset_queue SET request=json_set(request,'$.sha256','changed')",
    "UPDATE dataset_queue SET request=json_set(request,'$.schedule.workerId','other')",
    "UPDATE dataset_queue SET request=json_set(request,'$.consent',0)",
    'UPDATE dataset_queue SET seq=3-seq',
    'UPDATE dataset_queue SET parked=0 WHERE seq=1',
    "UPDATE dataset_queue SET owner='other' WHERE seq=1",
    "INSERT INTO dataset_queue VALUES(3,'book:3','u','{}',1)",
  ]) {
    db.exec('BEGIN; '+query);
    assert.equal(inspect(db,scope).state,'held',query);
    db.exec('ROLLBACK');
  }
  const result=await recover(db,scope,inspect(db,scope),async(route,body)=>{
    assert.equal(body,undefined);
    pause('已暂停，可继续处理。');
    return {queue:{total:0,parked:{total:2,revision:'r',items:[{},{}]}}};
  });
  assert.equal(result.state,'changed');
});

test('a concurrent WAL writer reproduces the unhandled lock, reads still work',async t=>{
  const path=join(mkdtempSync(join(tmpdir(),'DELETABLE-edda-lock-')),'test.db');
  const a=new DatabaseSync(path);
  a.exec('PRAGMA journal_mode=WAL;CREATE TABLE x(v INTEGER)');
  const b=new DatabaseSync(path);
  const read=new DatabaseSync(path,{readOnly:true});
  t.after(()=>{read.close();b.close();a.close();});
  a.exec('BEGIN IMMEDIATE;INSERT INTO x VALUES(1)');
  let calls=0;
  await assert.rejects(runReviewSchedule([],new AbortController().signal,()=>{
    calls++;
    b.exec('BEGIN IMMEDIATE');
  },()=>assert.fail('network retry'),[1,2]),e=>e.errcode===5 && e.message==='database is locked');
  assert.equal(calls,1);
  assert.equal(read.prepare('SELECT count(*) n FROM x').get().n,0);
  a.exec('COMMIT');
  b.exec('BEGIN IMMEDIATE;COMMIT');
});
