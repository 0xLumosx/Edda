// Offline official tokenizer. All sources and task callers are synthetic.
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import assert from 'node:assert/strict';
import {setTimeout as delay} from 'node:timers/promises';
process.env.EDDA_DATA_DIR=fs.mkdtempSync(path.join(os.tmpdir(),'DELETABLE-edda-queue-'));
const {db,setSetting}=await import('../server/db.mjs');
const {registerUser,createInviteCode}=await import('../server/auth.mjs');
const {queueView,submitSft,activeSynthJobs}=await import('../server/sftJobs.mjs');
const {sftQueue}=await import('../server/sftQueue.mjs');
const admin=registerUser({username:'queueadmin',password:'test-password'});
const user=registerUser({username:'collab123',password:'test-password',inviteCode:createInviteCode(admin.id)});
const entered=[];
const letters=(code,n)=>Array.from({length:n},(_,i)=>String.fromCharCode(code+i)).join('');
for(let i=1;i<=5;i++) {
  const file=path.join(process.env.EDDA_DATA_DIR,'source'+i+'.jsonl');
  const text=Array.from({length:8},(_,j)=>letters(0x5400+i*500+j*50,49)+'。').join('');
  fs.writeFileSync(file,JSON.stringify({text})+'\n');
  db.prepare("INSERT INTO datasets VALUES(?,?,?,?,?,?,?,?,?,?,?,?)").run('raw'+i,user.id,'作品'+i,'file'+i,'text_cpt',file,1,400,400,'[]','[]',Date.now());
}
globalThis.fetch=async()=>{throw Error('unexpected external call');};
const workerHub={
  plotWindow:()=>8,broadcastToAll:()=>{},
  runPlotCompletion:async({messages})=>{
    const text=messages[1].content.split('】\n').at(-1);
    entered.push((text.charCodeAt(0)-0x5400)/500);
    return JSON.stringify({qualityScore:4,narrativePov:'第三人称',plainDraft:letters(0x8600+text.charCodeAt(0)%600,158)});
  },
};
const submit=(indexes,options={},who=user,stream)=>submitSft({
  items:indexes.map(i=>({id:'raw'+i,outputName:'输出'+i})),
  params:{provider:'worker',targetModel:'Qwen/Qwen3-14B',cutoffLen:1800,mixGeneralReplay:false,maxSamples:1,...options},
  user:who,workerHub,stream,
});
const lock=Promise.withResolvers();
sftQueue.enqueue({key:'book:active',userId:admin.id,describe:()=>({kind:'book',id:'private-id',name:'冬日夜车',stage:'planning',progress:{current:9,total:20,detail:'private'}}),run:()=>lock.promise,controller:new AbortController()});
assert.throws(()=>submit([1,1]),/一次/);
assert.throws(()=>submit([1,9]),/不存在/);
assert.equal(activeSynthJobs.size,0);
assert.equal(submit([1,2]).accepted,2);
assert.throws(()=>submit([3,2]),/重复提交/);
assert.equal(activeSynthJobs.has('raw3'),false);
const stream=[];
submit([3],{},user,{open:()=>{},send:r=>stream.push(r.type),close:()=>stream.push('close')});
assert.deepEqual(stream,['queued']);
assert.deepEqual(queueView(user.id).items.map(i=>i.position),[1,2,3]);
assert.equal(JSON.stringify(queueView(user.id)).includes('private'),false);
assert.deepEqual(queueView(user.id).others,[{kind:'book',other:true,name:'冬日夜车',stage:'planning',position:0,stopping:false,progress:{current:9,total:20}}]);
const team=queueView(admin.id);
assert.deepEqual(team.others.map(i=>[i.id,i.position]),[['raw1',1],['raw2',2],['raw3',3]]);
assert.equal(JSON.stringify(team).includes('输出1'),false);
assert.equal(team.items.length+team.others.length,team.total);
activeSynthJobs.get('raw2').abortCtrl.abort();
assert.equal(queueView(user.id).recent[0].status,'cancelled');
assert.deepEqual(entered,[]);
for (const [key,value] of Object.entries({enabled:'1',base_url:'https://test.invalid/v1',model:'deepseek-chat',key:'never-persist'})) setSetting('editor_api_'+key,value);
submit([4],{provider:'editor_api'});
setSetting('editor_api_model','deepseek-other');
submit([5],{},admin);
assert.equal(JSON.stringify(queueView(user.id)).includes('never-persist'),false);
const pending=db.prepare('SELECT task,request FROM dataset_queue ORDER BY seq').all();
assert.deepEqual(pending.map(r=>r.task),['dataset:raw1','dataset:raw3','dataset:raw4','dataset:raw5']);
assert.ok(!JSON.stringify(pending).includes('never-persist'));
lock.resolve();
for(let i=0;i<900 && sftQueue.size;i++) await delay(100);
assert.equal(sftQueue.size,0);
const recent=queueView(user.id).recent;
assert.equal(recent.find(i=>i.id==='raw4').status,'failed');
assert.match(recent.find(i=>i.id==='raw4').error,/配置已变更/);
assert.deepEqual(entered,[1,3,5]);
assert.deepEqual(stream.slice(-2),['done','close']);
assert.equal(recent.filter(i=>i.status==='done').length,2);
assert.equal(queueView(admin.id).recent[0].status,'done');
assert.equal(db.prepare("SELECT count(*) n FROM datasets WHERE format='messages'").get().n,3);
assert.equal(db.prepare("SELECT count(*) n FROM sft_receipts WHERE data LIKE '%never-persist%'").get().n,0);
assert.equal(activeSynthJobs.size,0);
assert.equal(db.prepare('SELECT count(*) n FROM dataset_queue').get().n,0);
console.log('PASS atomic batch admission, book and manual FIFO, per-owner privacy, waiting cancellation, channel change, no retries or leaked keys, legacy SSE, 3 published SFT');

// Simulate a restart with an admitted job waiting on a reconnecting GPU.
// Reuse a previously cancelled input, with a fresh explicit submission.
const {restoreDatasetQueue}=await import('../server/restoreDatasetQueue.mjs');
const {spawnSync}=await import('node:child_process');
const admitted=spawnSync(process.execPath,['--input-type=module','-e',`
  import {submitSft} from './server/sftJobs.mjs';
  submitSft({items:[{id:'raw2',outputName:'恢复的提炼'}],user:${JSON.stringify({id:user.id})},
    params:{provider:'worker',maxSamples:1,resume:false,mixGeneralReplay:false,extraTags:['续传']},
    workerHub:{broadcastToAll(){}}});
  process.exit(0);
`],{encoding:'utf8'});
assert.equal(admitted.status,0,admitted.stderr);
let online=false;
workerHub.pickInferenceWorker=()=>online?{}:null;
restoreDatasetQueue(workerHub);
await delay(40);
assert.equal(queueView(user.id).items[0].stage,'waiting');
assert.deepEqual(entered,[1,3,5]);
online=true;
for(let i=0;i<600 && sftQueue.size;i++) await delay(100);
assert.equal(sftQueue.size,0);
assert.deepEqual(entered,[1,3,5,2]);
assert.deepEqual(JSON.parse(db.prepare("SELECT tags_json FROM datasets WHERE name=?").get('恢复的提炼').tags_json),['续传']);
assert.equal(db.prepare("SELECT count(*) n FROM dataset_queue").get().n,0);
restoreDatasetQueue(workerHub);
assert.equal(sftQueue.size,0);
console.log('PASS reconnected worker published once, preserving output name and tags');
