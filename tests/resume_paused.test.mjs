import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import {setImmediate as turn} from 'node:timers/promises';

process.env.EDDA_DATA_DIR=fs.mkdtempSync(path.join(os.tmpdir(),'DELETABLE-edda-resume-'));
const {db,setSetting,DATA_DIR}=await import('../server/db.mjs');
const {registerUser,createInviteCode}=await import('../server/auth.mjs');
const {parkBooks,queueEntries,saveQueueEntry,pauseQueueEntry}=await import('../server/datasetQueueState.mjs');
const {queueView,activeSynthJobs}=await import('../server/sftJobs.mjs');
const {bookEndpoint,confirmBook,getJob,deleteBookJob}=await import('../server/bookJobs.mjs');
const {sftQueue}=await import('../server/sftQueue.mjs');
const {hash}=await import('../server/plotStore.mjs');
const {resumePausedQueue}=await import('../server/restoreDatasetQueue.mjs');
const admin=registerUser({username:'adminresume',password:'test-password'});
const member=registerUser({username:'memberresume',password:'test-password',inviteCode:createInviteCode(admin.id)});
for(const [key,value] of Object.entries({enabled:'1',base_url:'https://test.invalid/v1',model:'deepseek-chat',key:'synthetic-key'}))
  setSetting('editor_api_'+key,value);
const hub={broadcastToAll(){},pickInferenceWorker(){return null;}};
let calls=0;
globalThis.fetch=async()=>{calls++;throw Error('unexpected request');};

function book(id,owner,overrides={}) {
  const folder=path.join(DATA_DIR,'book-jobs',id);
  fs.mkdirSync(folder,{recursive:true});
  const text='窗台上放着一张纸。过了一会儿，那张纸被吹到了街上。'.repeat(12);
  const body=JSON.stringify({text,chapterStart:true,bookWork:{index:0,name:'纸'}})+'\n';
  fs.writeFileSync(path.join(folder,'original.txt'),text);
  fs.writeFileSync(path.join(folder,'cleaned.jsonl'),body);
  const job={id,userId:owner.id,name:'档案'+id[0],status:'paused',sha256:hash(text),cleanHash:hash(body),
    bounds:[{line:1,name:'纸',heading:false}],boundaryHash:'bound-'+id,edits:[],results:[],
    params:{provider:'worker',targetModel:'Qwen/Qwen3-14B',cutoffLen:2560,styleHint:'原参数',minQualityScore:3,
      mixGeneralReplay:false,bookTheme:''},progress:{current:7,total:12},...overrides};
  db.prepare('INSERT INTO book_jobs VALUES (?,?,?,?)').run(id,owner.id,JSON.stringify(job),Date.now());
  return job;
}
function payload(user,scope='team') {
  const {parked}=queueView(user.id);
  return {scope,revision:parked.revision,consent:true,channelVersion:parked.channel?.version};
}
function resume(user,body=payload(user)) {return resumePausedQueue(user,body,hub);}
async function stop(user,id) {
  let status;
  await bookEndpoint({pathname:'/api/book-jobs/'+id+'/stop',method:'POST',user,workerHub:hub,sendJson:(_,n)=>{status=n;}});
  return status;
}
async function drain() {
  for(let i=0;i<20 && sftQueue.size;i++) await turn();
  assert.equal(sftQueue.size,0);
}

test('team restores a saved order behind existing work, preserves ownership, and rejects stale or duplicate approval',async()=>{
  const a=book('a'.repeat(64),member),b=book('b'.repeat(64),admin),c=book('c'.repeat(64),member);
  const conflict=book('d'.repeat(64),admin,{workCheck:{conflict:true}});
  const missing=book('e'.repeat(64),member,{cleanHash:'mismatch'});
  const outside=book('f'.repeat(64),member);
  const gone=book('0'.repeat(64),member);
  parkBooks([b.id,conflict.id,a.id,missing.id,c.id,gone.id]);
  const before=payload(admin);
  assert.equal(deleteBookJob(member.id,gone.id).status,200);
  assert.throws(()=>resume(admin,before),e=>e.status===409);
  assert.throws(()=>resume(member),e=>e.status===403);
  assert.throws(()=>resume(admin,{...payload(admin),consent:false}),e=>e.status===409);
  const stale=payload(admin);
  setSetting('editor_api_model','deepseek-other');
  assert.throws(()=>resume(admin,stale),e=>e.status===409);
  assert.equal(queueEntries().length,0);
  setSetting('editor_api_model','deepseek-chat');
  const hold=Promise.withResolvers();
  sftQueue.enqueue({key:'dataset:first',userId:admin.id,controller:new AbortController(),
    describe:()=>({id:'first',kind:'dataset',stage:'extracting'}),run:()=>hold.promise});
  const approved={...payload(admin),params:{cutoffLen:300},ids:[outside.id]};
  const result=resume(admin,approved);
  assert.equal(result.accepted,3);
  assert.deepEqual(result.skipped.map(r=>r.name),[conflict.name,missing.name]);
  assert.equal(getJob(member.id,outside.id).status,'paused');
  assert.deepEqual(queueEntries().map(r=>r.task),[b,a,c].map(j=>'book:'+j.id));
  assert.deepEqual(queueEntries().map(r=>r.owner),[admin.id,member.id,member.id]);
  assert.deepEqual(queueView(member.id).items.map(i=>i.position),[2,3]);
  assert.equal(queueView(admin.id).parked.total,2);
  assert.equal(getJob(member.id,a.id).progress.current,7);
  assert.deepEqual(getJob(member.id,a.id).params,a.params);
  assert.throws(()=>resume(admin,approved),e=>e.status===409);
  assert.equal(await stop(admin,a.id),404);
  for(const j of [a,b,c]) assert.equal(await stop(j.userId===member.id?member:admin,j.id),200);
  hold.resolve();
  await drain();
  assert.equal(queueEntries().length,0);
  assert.equal(queueView(admin.id).parked.total,2);
  assert.equal(deleteBookJob(admin.id,conflict.id).status,200);
  assert.equal(deleteBookJob(member.id,missing.id).status,200);
  assert.equal(calls,0);
});

test('member can resume only own holds, a running pause can be resumed, and review-only remains review-only',async()=>{
  const a=book('1'.repeat(64),member),b=book('2'.repeat(64),admin);
  const consent={...a.params,reviewOnly:true,boundaryHash:a.boundaryHash};
  confirmBook(a,consent,{});
  assert.equal(await stop(member,a.id),200);
  await drain();
  parkBooks([b.id]);
  assert.equal(queueView(admin.id).parked.total,2);
  const result=resume(member,{...payload(member,'mine'),ids:[b.id]});
  assert.equal(result.accepted,1);
  assert.equal(JSON.parse(queueEntries()[0].request).reviewOnly,true);
  assert.equal(getJob(admin.id,b.id).status,'paused');
  await drain();
  assert.equal(getJob(member.id,a.id).status,'reviewed');
  assert.equal(queueView(admin.id).parked.total,1);
  assert.equal(deleteBookJob(admin.id,b.id).status,200);
  assert.equal(calls,0);
});

test('mixed holds keep their relative sequence and standalone SFT waits for inference without clearing saved progress',async()=>{
  const first=book('3'.repeat(64),admin);
  const file=path.join(DATA_DIR,'input.jsonl');
  fs.writeFileSync(file,'{}\n');
  const createdAt=Date.now(),id='raw';
  db.prepare('INSERT INTO datasets VALUES (?,?,?,?,?,?,?,?,?,?,?,?)')
    .run(id,member.id,'测试原文','input.jsonl','text_cpt',file,1,1,1,'[]','[]',createdAt);
  const stat=fs.statSync(file);
  const saved={op:'dataset',params:{provider:'worker',resume:true,extraTags:['续传']},editor:null,
    outputName:'保留输出名',source:hash(JSON.stringify([id,createdAt,stat.size,stat.mtimeMs]))};
  saveQueueEntry('dataset:'+id,member.id,saved);
  pauseQueueEntry('dataset:'+id,sftQueue);
  parkBooks([first.id]);
  assert.deepEqual(queueView(member.id).parked.items.map(r=>r.kind),['dataset']);
  assert.equal(resume(admin).accepted,2);
  await turn();
  assert.deepEqual(queueEntries().map(r=>r.task),['dataset:raw','book:'+first.id]);
  assert.equal(queueView(member.id).items[0].stage,'waiting');
  assert.equal(queueView(member.id).items[0].outputName,saved.outputName);
  assert.equal(await stop(admin,first.id),200);
  activeSynthJobs.get(id).abortCtrl.abort();
  await drain();
  assert.equal(queueView(member.id).parked.items[0].id,id);
  assert.equal(queueEntries().length,0);
  assert.equal(calls,0);
});
