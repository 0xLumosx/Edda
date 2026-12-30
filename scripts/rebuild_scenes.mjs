// Usage: node scripts/rebuild_scenes.mjs reviewed-manifest.json [--publish]
// Both inputs are immutable. Never derive validation or chapter boundaries from row counts.
import fs from 'node:fs';
import {db} from '../server/db.mjs';
import {saveDatasetRecords} from '../server/datasets.mjs';
import {createBudget} from '../server/sftBudget.mjs';
import {buildScenes} from '../server/sceneCorpus.mjs';
import {hash,norm,rememberPlot,saveImport} from '../server/plotStore.mjs';

const manifest=JSON.parse(fs.readFileSync(process.argv[2],'utf8'));
const load=(id,format)=>{
  const d=db.prepare('SELECT * FROM datasets WHERE id=? AND format=?').get(id,format);
  if(!d) throw Error('找不到输入 '+id);
  return {...d,rows:fs.readFileSync(d.file_path,'utf8').trim().split(/\r?\n/).map(JSON.parse)};
};
const original=load(manifest.sourceId,'text_cpt');
const sft=load(manifest.sftId,'messages');
if(original.user_id!==sft.user_id)throw Error('输入所有者不同');
const budget=await createBudget({cutoffLen:manifest.cutoffLen || 1800});
let data;
try {data=await buildScenes({raw:original.rows,old:sft.rows,manifest,budget});}
finally{budget.close();}
const {plan,counts,used,buckets:{cpt,sft:rows},held,cutIssues}=data;
const revision=hash(JSON.stringify([manifest,budget.config,cpt,rows]));
const report={plan,revision,used,counts,held,cutIssues,measured:rows[0].edda.measured};
const paths=[];
function publish() {
  const owner=original.user_id;
  const existing=db.prepare("SELECT id,format,sample_count FROM datasets WHERE user_id=? AND json_extract(preview_json,'$[0].edda.revision')=?").all(owner,revision);
  if(existing.length===2)return existing;
  if(existing.length)throw Error('上次登记不完整，请先检查');
  const now=Date.now();
  function store(stage,format,records) {
    const name=manifest.label+' · '+stage+' · 作品隔离 '+plan.slice(0,8);
    records[0].edda.revision=revision;
    records[0].edda.counts=counts;
    const d=saveDatasetRecords({userId:owner,name,format,records,filename:name+'.jsonl',
      tags:[stage,'作品隔离','场景训练',plan.slice(0,8)]});
    paths.push(d.filePath);
    db.prepare('INSERT INTO datasets (id,user_id,name,filename,format,file_path,sample_count,total_chars,avg_chars,preview_json,tags_json,created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)')
      .run(d.id,owner,d.name,d.filename,format,d.filePath,d.sampleCount,d.totalChars,d.avgChars,JSON.stringify(d.preview),JSON.stringify(d.tags),now);
    return {id:d.id,format,sample_count:records.length};
  }
  const a=store('CPT','text_cpt',cpt);
  const offsets=[];
  let book='';
  for(const t of cpt){offsets.push(book.length);book+=norm(t.text);}
  const links=rows.map((r,index)=>{
    if(r.edda.task==='replay')return {index,status:'replay',plotId:null};
    const [sys,u,answer]=r.messages;
    const y=norm(answer.content);
    const offset=book.indexOf(y);
    if(offset<0 || offset!==book.lastIndexOf(y))throw Error('监督答案无法唯一定位 '+index);
    const sourceIndex=offsets.findLastIndex(n=>n<=offset);
    const prev=u.content.match(/【上一段[^】]*】\s*([\s\S]*?)\n\s*【/)?.[1]?.trim()||'';
    if(prev&&!book.slice(0,offset).endsWith(norm(prev)))throw Error('衔接不一致 '+index);
    const source={id:a.id,index:sourceIndex,offset,prev,prose:answer.content,sceneEnd:r.sftBudget.sceneEnd};
    const fields={plainDraft:u.content.split('【待文风改写的剧情逻辑初稿】').at(-1).trim(),
      narrativePov:u.content.match(/【叙事人称】([^\n]+)/)?.[1]||'第三人称',
      styleNote:sys.content.match(/目标文风：([^\n]+)/)?.[1]||''};
    const plotId=rememberPlot(source,'rewrite',fields,{datasetId:sft.id,index:r.edda.parentIndex,
      part:r.edda.part,revision,plan,split:r.edda.split,work:r.edda.work});
    r.sftBudget.plotId=plotId;
    return {index,status:'reuse',plotId};
  });
  const b=store('SFT','messages',rows);
  const replay=links.filter(x=>x.status==='replay').length;
  saveImport(b.id,revision,{total:links.length,reuse:links.length-replay,replay,repair:0,invalid:0,outline:0,unmatched:0,creative:0,reasons:{}},links);
  return [a,b];
}
if(process.argv.includes('--publish')) {
  db.exec('BEGIN IMMEDIATE');
  try {
    report.datasets=publish();
    db.exec('COMMIT');
  } catch(err) {
    db.exec('ROLLBACK');
    for(const file of paths)fs.rmSync(file,{force:true});
    throw err;
  }
}
console.log(JSON.stringify(report));
