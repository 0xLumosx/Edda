import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import assert from 'node:assert/strict';

const root=fs.mkdtempSync(path.join(os.tmpdir(),'DELETABLE-edda-plots-'));
process.env.EDDA_DATA_DIR=root;
const {db}=await import('../server/db.mjs');
const {scanLegacy}=await import('../server/plotMigration.mjs');
const {getPlot}=await import('../server/plotStore.mjs');
const {clearSynthCheckpoint,synthesizeMemoryAlignedSft}=await import('../server/memory.mjs');
const {registerUser}=await import('../server/auth.mjs');
const {GENERAL_CHINESE_REPLAY_ANCHORS}=await import('../server/replayAnchors.mjs');
const {id:userId}=registerUser({username:'plot-tester',displayName:'Test',password:'local-test-only'});
function addDataset(id,format,rows) {
  const file=path.join(root,id+'.jsonl');
  fs.writeFileSync(file,rows.map(x=>JSON.stringify(x)).join('\n'));
  db.prepare('INSERT INTO datasets (id,user_id,name,filename,format,file_path,sample_count,total_chars,avg_chars,preview_json,tags_json,created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)')
    .run(id,userId,id,id+'.jsonl',format,file,rows.length,1000,500,JSON.stringify(rows.slice(0,3)),'[]',Date.now());
  return db.prepare('SELECT * FROM datasets WHERE id=?').get(id);
}
const letters=(n,start)=>Array.from({length:n},(_,i)=>String.fromCodePoint(start+i)).join('');
const prose=[0x6300,0x6500,0x6700,0x6900].map(n=>letters(280,n)+'。');
prose[1]='相隔十四秒。'+prose[1];
const draft=letters(120,0x7500);
const msg=(body,plain,marker='【待文风改写的剧情逻辑初稿】')=>({messages:[
  {role:'system',content:'旧指令\n目标文风：简短'},
  {role:'user',content:'【上一段已定稿末尾】不可信的旧前文\n【叙事人称】第三人称\n'+marker+plain},
  {role:'assistant',content:body},
]});
addDataset('book','text_cpt',prose.slice(0,3).map(text=>({text})));
const ds=addDataset('legacy','messages',[msg(prose[0],draft),msg(prose[1],draft),
  msg(prose[2],'目标是核对记录，停在现场。','【本场创作指令】'),msg(prose[3],draft),
  GENERAL_CHINESE_REPLAY_ANCHORS[0],{messages:[]}]);
const before=fs.readFileSync(ds.file_path);
const scan=()=>scanLegacy({ids:[ds.id]})[0].summary;
const first=scan();
assert.deepEqual([first.reuse,first.repair,first.creative,first.replay,first.unmatched,first.invalid],[1,1,1,1,1,1]);
let calls=0;
const runWorkerCompletion=async messages=>{
  calls++;
  assert.ok(messages[1].content.endsWith(prose[1]));
  return JSON.stringify({keep:true,qualityScore:4,narrativePov:'第三人称',plainDraft:'相隔14秒。'+draft,sceneGoal:'核对回波'});
};
const run=(cutoffLen,repair=true,opts={})=>synthesizeMemoryAlignedSft({
  userId,datasetRow:ds,runWorkerCompletion,cutoffLen,migrate:true,repair,...opts,
});
const records=r=>fs.readFileSync(r.saved.filePath,'utf8').trim().split('\n').map(s=>JSON.parse(s));
const free=await run(1800,false);
assert.equal(calls,0);
assert.equal(free.synthStats.needsRepair,1);
assert.equal(free.synthStats.totalSaved,3);
const fixed=await run(1800);
assert.equal(calls,1);
assert.equal(fixed.synthStats.totalSaved,4);
const rows=records(fixed);
assert.ok(rows[0].messages[0].content.includes('目标文风：简短'));
assert.ok(rows[0].messages[0].content.includes('只展开当前段约 281 字'));
assert.ok(rows[0].messages[1].content.endsWith(draft));
assert.ok(!rows[0].messages[1].content.includes('不可信'));
assert.ok(rows[1].messages[1].content.includes('上一段已定稿末尾'));
assert.equal(getPlot(rows[1].sftBudget.plotId).fields.sceneGoal,'核对回波');
assert.deepEqual(rows[3].messages,GENERAL_CHINESE_REPLAY_ANCHORS[0].messages);
clearSynthCheckpoint(ds.id);
assert.equal(scan().repair,0);
const count=()=>db.prepare('SELECT count(*) AS n FROM plot_artifacts').get().n;
const n=count();
scan();assert.equal(count(),n);
const rebuilt=await run(2560,true,{resume:false});
assert.equal(calls,1);
assert.equal(rebuilt.synthStats.apiCalls,0);
assert.deepEqual(records(rebuilt).map(r=>r.messages),rows.map(r=>r.messages));
assert.deepEqual(fs.readFileSync(ds.file_path),before);
const raw=await synthesizeMemoryAlignedSft({userId,datasetRow:db.prepare("SELECT * FROM datasets WHERE id='book'").get(),
  maxSamples:2,cutoffLen:1800,mixGeneralReplay:false,runWorkerCompletion});
assert.equal(raw.synthStats.apiCalls,0);
console.log('PASS isolated plots, matching, style/POV, replay, source preservation, one local repair, rebuild at 2560, no repeat billing');
