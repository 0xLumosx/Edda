import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import assert from 'node:assert/strict';

const root=fs.mkdtempSync(path.join(os.tmpdir(),'DELETABLE-edda-proof-'));
process.env.EDDA_DATA_DIR=root;
const {db}=await import('../server/db.mjs');
const {proofPreview,publishProof,getEdition}=await import('../server/proofreading.mjs');
const {getImport}=await import('../server/plotStore.mjs');
const {scanLegacy}=await import('../server/plotMigration.mjs');
const {ingestDataset,originalFiles}=await import('../server/datasets.mjs');
const {registerUser}=await import('../server/auth.mjs');
const {id:userId}=registerUser({username:'proof-user',displayName:'Test',password:'local-proof-only'});
const letters=(n,start)=>Array.from({length:n},(_,i)=>String.fromCodePoint(start+i)).join('');
const original=['😀'+letters(240,0x6700)+'粗绳壮。她己经开门。',letters(270,0x7000)+'他没有锁门。',letters(260,0x7300)+'头皮发\uE3AB。'];
const draft='身材健壮的船员遇到粗绳壮。'+letters(106,0x8000);
const txt='\ufeff  '+original.join('\r\n')+'\r\n';
const raw=ingestDataset({userId,name:'旧书',filename:'原著.txt',content:txt,cleanOptions:{enabled:false}});
assert.equal(originalFiles(raw.filePath)[0].name,'原著.txt');
assert.equal(fs.readFileSync(raw.filePath+'.originals/0','utf8'),txt);
const byId=id=>db.prepare('SELECT * FROM datasets WHERE id=?').get(id);
function insert(id,format,rows) {
  const file=path.join(root,id+'.jsonl');
  fs.writeFileSync(file,rows.map(r=>JSON.stringify(r)).join('\n'));
  db.prepare('INSERT INTO datasets (id,user_id,name,filename,format,file_path,sample_count,total_chars,avg_chars,preview_json,tags_json,created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)')
    .run(id,userId,id,id+'.jsonl',format,file,rows.length,1000,500,JSON.stringify(rows.slice(0,3)),'[]',Date.now());
  return fs.readFileSync(file);
}
const records=id=>fs.readFileSync(byId(id).file_path,'utf8').trim().split('\n').map(s=>JSON.parse(s));
const parent=insert('book','text_cpt',original.map(text=>({text})));
const legacy=insert('sft','messages',original.map((text,i)=>({messages:[
  {role:'system',content:'旧改写指令'},{role:'user',content:'【叙事人称】第三人称\n【待文风改写的剧情逻辑初稿】\n'+(i===2?text:draft)},
  {role:'assistant',content:text},
]})));
const preview=proofPreview('book','sft');
assert.equal(preview.edits.length,2);
assert.equal(preview.edits[1].after,'');
const input={...preview,cutoffLen:1800,trainingCutoff:1800,edits:[preview.edits[0],
  {index:0,offset:original[0].indexOf('壮'),before:'壮',after:'状',reason:'形近',semantic:false}]};
let calls=0;
const opts={userId,runWorkerCompletion:async messages=>{
  calls++;
  assert.ok(messages[1].content.endsWith('他锁了门。'));
  return JSON.stringify({keep:true,plainDraft:'他锁了门。'+letters(112,0x8000)});
}};
await assert.rejects(publishProof({...input,sourceSha256:'wrong'},opts),/指纹/);
await assert.rejects(publishProof({...input,edits:[...input.edits,input.edits[0]]},opts),/重叠/);
const r=await publishProof(input,opts);
assert.equal(calls,0);
assert.equal(r.review,1);
assert.equal(r.trainingIndexes.length,2);
assert.equal(records(r.cleanCptId).length,2);
const cpt=records(r.datasetIds[0]),sft=records(r.datasetIds[1]);
assert.equal(cpt[0].text,sft[0].messages.at(-1).content);
assert.match(sft[0].messages[1].content,/健壮的船员遇到粗绳状/);
assert.ok(sft[1].messages[1].content.includes('粗绳状。她已经开门。'));
assert.equal(sft[1].messages.at(-1).content,original[1]);
assert.equal(getImport(r.datasetIds[1]).summary.repair,1);
assert.ok((await publishProof(input,opts)).existing);
assert.equal(getEdition(r.trainingId).revision,r.revision);
assert.equal(scanLegacy({ids:['sft']})[0].summary.unmatched,0);
const sem={index:1,offset:original[1].indexOf('没有锁'),before:'没有锁',after:'锁了',reason:'对照原件确认否定错误',semantic:true};
const changed={...input,edits:[...input.edits,sem]};
const rev=await publishProof(changed,opts);
assert.equal(rev.refreshed,1);
assert.equal(calls,1);
await publishProof({...changed,cutoffLen:2560},opts);
assert.equal(calls,1);
assert.deepEqual(fs.readFileSync(byId('book').file_path),parent);
assert.deepEqual(fs.readFileSync(byId('sft').file_path),legacy);
console.log('PASS raw archive, proof offsets, original hashes, context, held-out OCR, selective re-extraction, idempotence');
