import fs from 'node:fs';
import {db} from './db.mjs';
import {saveDatasetRecords} from './datasets.mjs';
import {stripJsonFence,buildDraftExtractionMessages,normalizeNarrativePov,stripFootnoteAnnotations} from './memory.mjs';
import {draftIssue,scanLegacy,sourceIndex} from './plotMigration.mjs';
import {getPlot,hash,norm,rememberPlot,findPlot,saveImport} from './plotStore.mjs';
import {createBudget,fitMessages} from './sftBudget.mjs';
import {buildStyleRewriteMessages} from '../src/lib/writingFlow.ts';

const version=1;
const rules=new Map(Object.entries({
  '按装':'安装','不径而走':'不胫而走','再接再励':'再接再厉','一愁莫展':'一筹莫展',
  '迫不急待':'迫不及待','莫明其妙':'莫名其妙','不知所错':'不知所措','一如继往':'一如既往',
  '走投无璐':'走投无路','不约而同地地':'不约而同地','目不转晴':'目不转睛','大吃一惊地地':'大吃一惊地',
  '己经':'已经','自已':'自己','因该':'应该','忽然间间':'忽然间','刹那问':'刹那间',
  '抬起失':'抬起头','冋答':'回答','囬答':'回答','吋间':'时间','时侯':'时候','眼晴':'眼睛',
  '丨的':'的','冋头':'回头','睁幵':'睁开','幵始':'开始','离幵':'离开','闭上眼晴':'闭上眼睛',
}));
const pattern=new RegExp([...rules.keys()].sort((a,b)=>b.length-a.length).join('|')+'|[�□\\p{Co}]|(?<=\\d)[OoIl](?=\\d)','gu');
const plain=text=>norm(stripFootnoteAnnotations(text));

function read(id,format,expected) {
  const row=db.prepare('SELECT * FROM datasets WHERE id=?').get(id);
  if (!row || row.format!==format || JSON.parse(row.preview_json)[0]?.edda)
    throw Error('请选择未分组的原文和对应的 Messages 数据');
  const file=fs.readFileSync(row.file_path);
  const sha=hash(file);
  if (expected!==undefined && sha!==expected) throw Error('文件指纹已变化，请重新检查原文和 SFT');
  const rows=file.toString('utf8').split(/\r?\n/).filter(x=>x.trim()).map(line=>JSON.parse(line));
  if (rows.length!==row.sample_count) throw Error('文件条数与登记不符');
  return {row,rows,sha};
}

export function ruleCandidates(rows) {
  const edits=[];
  for (const [index,{text}] of rows.entries()) {
    for (const m of text.matchAll(pattern)) {
      const offset=m.index, before=m[0], after=rules.get(before)||'';
      edits.push({index,offset,before,after,semantic:false,
        reason:after?'疑似错别字或形近字，需核对原文':'疑似 OCR 缺字或数字混淆，请对照原件',
        context:text.slice(Math.max(0,offset-24),offset+before.length+24)});
    }
  }
  return edits;
}

export function proofPreview(sourceId,sftId) {
  const source=read(sourceId,'text_cpt');
  const edits=ruleCandidates(source.rows);
  return {sourceId,sourceSha256:source.sha,sftId:sftId||undefined,
    sftSha256:sftId?read(sftId,'messages').sha:undefined,edits};
}

function patch(text,edits) {
  for (const {before,after,offset} of edits.toReversed()) {
    if (text.slice(offset,offset+before.length)!==before) throw Error('校订文字和原位置不匹配');
    text=text.slice(0,offset)+after+text.slice(offset+before.length);
  }
  return text;
}

// Proof offsets are UTF-16 in the untouched source row. Legacy positions count
// normalized, footnote-free text. Accept an alignment only if the whole row agrees.
function mapEdits(source,changes) {
  if (!Array.isArray(changes) || !changes.length) throw Error('请先核对并勾选需要更正的字词');
  const edits=changes.map(({index,offset,before,after,reason,semantic})=>{
    if (!Number.isSafeInteger(index) || !source[index] || !Number.isSafeInteger(offset) || offset<0 ||
        typeof before!=='string'|| typeof after!=='string'|| !before || before===after ||
        typeof reason!=='string'||!reason.trim()||reason.length>240||typeof semantic!=='boolean'||
        [before,after].some(x=>x.length>24 || /[\r\n<>]/.test(x) || !x.isWellFormed()) ||
        source[index].text.slice(offset,offset+before.length)!==before)
      throw Error(`第 ${Number(index)+1} 行的更正无效。请仅提交带位置和理由的字词级修改`);
    return {index,offset,before,after,reason,semantic};
  }).sort((a,b)=>a.index-b.index||a.offset-b.offset);
  const byRow=Map.groupBy(edits,x=>x.index);
  let start=0;
  const spans=[];
  const rows=source.map((r,index)=>{
    const list=byRow.get(index)||[];
    const old=plain(r.text);
    let end=0;
    const mapped=[];
    for (const e of list) {
      if (e.offset<end) throw Error('同一位置有重复或重叠的更正');
      end=e.offset+e.before.length;
      const before=norm(e.before), after=norm(e.after);
      if (!before) throw Error('请勿改动段落或排版');
      const raw=norm(r.text);
      let offset=norm(r.text.slice(0,e.offset)).length;
      if (raw!==old) {
        offset=-1;
        for (const n of [20,10,5,2,0]) {
          const a=norm(r.text.slice(Math.max(0,e.offset-n),e.offset));
          const b=norm(r.text.slice(end,end+n));
          const k=a+before+b;
          const pos=old.indexOf(k);
          if (pos>=0 && old.lastIndexOf(k)===pos) {offset=pos+a.length;break;}
        }
        if (offset<0) throw Error(`第 ${index+1} 行去脚注后定位不唯一，请核对`);
      }
      mapped.push({offset,before,after});
      spans.push({at:start+offset,before,after,edit:e});
    }
    start+=old.length;
    if (!list.length) return r;
    const text=patch(r.text,list);
    if (plain(text)!==patch(old,mapped)) throw Error(`第 ${index+1} 行的校订影响脚注或正文边界`);
    return {...r,text};
  });
  return {edits,rows,spans};
}

function project(answer,offset,spans) {
  const last=offset+norm(answer).length;
  const hits=spans.filter(x=>x.at<last && x.at+x.before.length>offset);
  if (!hits.length) return {answer,hits};
  const indices=[];
  let pos=0;
  for (const c of answer) {
    for (let j=0;j<norm(c).length;j++) indices.push(pos);
    pos+=c.length;
  }
  const edits=hits.map(x=>{
    const a=x.at-offset,b=a+x.before.length;
    if (a<0 || b>indices.length) throw Error('改动跨越两个答案边界，请把改动拆成单字核对');
    const start=indices[a], end=indices[b-1]+(answer.codePointAt(indices[b-1])>65535?2:1);
    const before=answer.slice(start,end);
    if (norm(before)!==x.before || /\s/.test(before)) throw Error('原文与答案对应位置不一致，须人工复查');
    return {offset:start,before,after:x.edit.after};
  });
  return {answer:patch(answer,edits),hits};
}

// Propagate only an unambiguous local word. A one-character replacement
// needs a matching neighbouring word, never a book-wide search and replace.
function syncField(value,hits,rows) {
  if (!value) return value;
  for (const {edit:e} of hits) {
    const text=rows[e.index].text;
    for (const [left,right] of [[3,3],[2,1],[1,2],[1,1],[1,0],[0,1],[0,0]]) {
      const a=text.slice(Math.max(0,e.offset-left),e.offset);
      const b=text.slice(e.offset+e.before.length,e.offset+e.before.length+right);
      if (e.before.length===1 && (!a || !b)) continue;
      const part=a+e.before+b;
      if (part.length<2 || !value.includes(part) || value.indexOf(part)!==value.lastIndexOf(part)) continue;
      value=value.replace(part,()=>a+e.after+b);
      break;
    }
  }
  return value;
}

async function refreshPlot(source,fields,runWorkerCompletion,key,index) {
  const cache={...source,id:'proof:'+key};
  const prior=findPlot(cache.id,source.prose);
  if (prior) return prior.fields;
  if (!runWorkerCompletion) throw Error('语义变化的片段需要推理节点补提，未发出请求');
  const messages=buildDraftExtractionMessages({prose:source.prose,i:index,sceneEnd:source.sceneEnd,styleHint:fields.styleNote});
  const raw=await runWorkerCompletion(messages);
  const data=JSON.parse(stripJsonFence(raw));
  const draft=stripFootnoteAnnotations(data.plainDraft);
  const issue=draftIssue(draft,source.prose);
  if (issue || data.keep===false || Number(data.qualityScore??3)<3) throw Error(`第 ${index+1} 条补提未通过　${issue||'质量过低'}`);
  const next={...data,plainDraft:draft,styleNote:fields.styleNote};
  rememberPlot(cache,'rewrite',next,{revision:key,index});
  return next;
}

export function getEdition(id) {
  const row=db.prepare('SELECT report FROM proof_editions WHERE cpt_id=? OR sft_id=? OR training_id=? OR clean_cpt_id=?').get(id,id,id,id);
  return row?JSON.parse(row.report):null;
}

export async function publishProof(input,{userId,runWorkerCompletion,preview=false}={}) {
  const {sourceId,sftId,sourceSha256,sftSha256,cutoffLen=1800,targetModel}=input;
  if (!sourceSha256 || (sftId && !sftSha256)) throw Error('校订清单缺少原始文件指纹');
  const original=read(sourceId,'text_cpt',sourceSha256);
  const sft=sftId?read(sftId,'messages',sftSha256):null;
  if (!userId) throw Error('未指定校订副本所有者');
  const {rows,edits,spans}=mapEdits(original.rows,input.edits);
  const key=hash(JSON.stringify({version,sourceId,sftId,sourceSha256,sftSha256,edits}));
  const reviewIds=new Set(input.reviewIds||[]);
  for (const i of reviewIds) if (!Number.isInteger(i)||!sft?.rows[i]) throw Error('待复核样本位置超出范围');
  const trainingCutoff=Number(input.trainingCutoff||0);
  if (trainingCutoff && (!Number.isInteger(trainingCutoff)||trainingCutoff<256||trainingCutoff>cutoffLen))
    throw Error('训练副本预算不能高于完整校订版');
  const unreadable=s=>/[\p{Co}�□]/u.test(s);
  const heldRows=rows.flatMap((r,i)=>unreadable(r.text)?[i]:[]);
  const budget=sft?await createBudget({targetModel,cutoffLen}):null;
  try {
    const revision=hash(JSON.stringify([userId,key,budget?.config,[...reviewIds],trainingCutoff]));
    const prior=db.prepare('SELECT report FROM proof_editions WHERE revision=?').get(revision);
    if (prior) {
      const report=JSON.parse(prior.report);
      if (report.datasetIds.every(id=>db.prepare('SELECT id FROM datasets WHERE id=?').get(id))) return {...report,existing:true};
      throw Error('该校订版本的副本已被移除，请检查历史记录');
    }
    const title='校订 · '+revision.slice(0,7);
    const out=[],links=[],plots=[],overflow=[],training=[],trainingIndexes=[];
    let replay=0,changed=0,refreshed=0,review=0,maxTokens=0;
    if (sft) {
      const scan=scanLegacy({ids:[sftId],sourceId})[0];
      if (!scan || scan.summary.invalid || scan.summary.unmatched) throw Error('有样本无法唯一对应这部原著，已停止发布。请检查所选 SFT 是否与原文配套');
      const beforeLookup=sourceIndex([{id:sourceId,rows:original.rows}]);
      const locate=sourceIndex([{id:key,rows}]);
      for (const entry of scan.entries) {
        const i=entry.index, old=sft.rows[i];
        let next,link={index:i,status:entry.status,reason:entry.reason,oldPlotId:entry.plotId};
        if (entry.status==='replay') {
          next=await fitMessages(budget,[old.messages],{task:'replay'});replay++;
        } else {
          const plot=getPlot(entry.plotId);
          if (plot) {
            // A freshly extracted plot can carry a chunk-relative offset. Locate the full
            // answer in the selected version before projecting corrections.
            const originalSource=beforeLookup(plot.source.prose);
            if (originalSource.error) throw Error(`第 ${i+1} 条定位失败　${originalSource.error}`);
            plot.source=originalSource;
          }
          if (!plot || !Number.isSafeInteger(plot.source.offset) || norm(plot.source.prose)!==norm(old.messages.at(-1).content))
            throw Error(`第 ${i+1} 条缺少可靠原文位置`);
          const {answer,hits}=project(old.messages.at(-1).content,plot.source.offset,spans);
          const source=locate(answer);
          if (source.error) throw Error(`第 ${i+1} 条校订答案无法与原著对齐　${source.error}`);
          const semantic=hits.some(x=>x.edit.semantic);
          Object.assign(link,{row:source.index,offset:source.offset,previousOffset:plot.source.offset,
            changed:!!hits.length,semantic,edits:hits.map(x=>edits.indexOf(x.edit))});
          if (hits.length) changed++;
          let fields={...plot.fields},kind=plot.kind;
          if (semantic) {
            if (!['rewrite','rejected'].includes(kind)) throw Error('独立细纲和创作样本发生语义变化，需要人工核对');
            fields=await refreshPlot(source,fields,runWorkerCompletion,key,i);
            kind='rewrite';link.status='reuse';link.reason='';refreshed++;
          } else {
            for (const k of ['plainDraft','sceneGoal','sceneOutline']) if (fields[k])
              fields[k]=syncField(fields[k],hits,original.rows);
          }
          link.previousIssue=entry.reason;
          link.currentIssue=['rewrite','rejected'].includes(kind)?draftIssue(fields.plainDraft,answer):'';
          if (link.currentIssue && !semantic) {
            link.status='repair';link.reason ||= link.currentIssue;kind='rejected';
          }
          if (kind==='rejected') review++;
          const origin={datasetId:sftId,index:i,parentPlot:plot.id,reason:link.reason,revision};
          const rewrite=kind==='rewrite'||kind==='rejected';
          const task=rewrite?'rewrite':kind;
          const targetChars=answer.replace(/\s+/gu,'').length,sceneEnd=source.sceneEnd;
          const variants=[...new Set([source.prev,source.prev.slice(-80),''])].map(prevStyledTail=>{
            const last={role:'assistant',content:answer};
            if (rewrite) return [...buildStyleRewriteMessages({plainDraft:fields.plainDraft,prevStyledTail,
              narrativePov:normalizeNarrativePov(fields.narrativePov,answer),styleNote:fields.styleNote,targetChars,sceneEnd}),last];
            const u=old.messages.at(-2);
            const content=syncField(u.content,hits,original.rows).replace(/(【上一段[^\n]*】\s*)[\s\S]*?(?=【叙事人称)/u,(_,heading)=>prevStyledTail?heading+prevStyledTail+'\n\n':'');
            return [...old.messages.slice(0,-2),{role:'user',content},last];
          });
          next=await fitMessages(budget,variants,{task,sceneEnd,targetChars});
          plots.push({source,kind,fields,origin,index:i});
        }
        if (next.overflow) overflow.push({index:i,tokens:next.overflow});
        else {
          maxTokens=Math.max(maxTokens,next.sftBudget.tokens);
          const manual=reviewIds.has(i)?'人工标记待核对':unreadable(JSON.stringify(next.messages))?'疑似 OCR 缺字':'';
          if (manual) {
            link.manualReview=manual;
            if (link.status!=='repair') {
              link.status='invalid';link.reason=manual;
              next.sftBudget.proofReview=manual;review++;
            }
          }
          if (link.status==='repair') next.sftBudget.proofReview=link.reason;
          if (trainingCutoff && !link.reason) {
            if (next.sftBudget.tokens>trainingCutoff) link.trainingSkip='超过训练副本上限';
            else {trainingIndexes.push(i);training.push(next);}
          }
        }
        out.push(next);links.push(link);
      }
    }
    const report={version,revision,trainingIndexes,trainingCutoff,heldRows,sourceId,sftId,sourceSha256,sftSha256,edits,links,changed,refreshed,replay,review,
      reused:out.length-replay-refreshed,total:out.length,sourceRows:rows.length,maxTokens,overflow,budget:budget?.config};
    if (preview) return report;
    if (overflow.length) throw Error(`${overflow.length} 条超出 cutoff_len，最大需要 ${Math.max(...overflow.map(x=>x.tokens))} tokens。请提高上限后再保存。原数据未改动`);
    const cpt=saveDatasetRecords({userId,name:original.row.name+' · '+title,filename:title+'.jsonl',format:'text_cpt',records:rows,tags:['校订','CPT']});
    const saved=[cpt];
    db.exec('BEGIN IMMEDIATE');
    try {
      for (const p of plots) {
        const id=rememberPlot({...p.source,id:cpt.id},p.kind,p.fields,p.origin);
        links[p.index].plotId=id;
        out[p.index].sftBudget.plotId=id;
      }
      if (sft) {
        const result=saveDatasetRecords({userId,name:sft.row.name+' · '+title+(review?' · 含待复核':''),
          filename:title+'-SFT.jsonl',format:'messages',records:out,tags:['校订','SFT',...(review?['含待复核']:[])]});
        saved.push(result);
      }
      if (trainingCutoff && training.length && (training.length<out.length || trainingCutoff!==cutoffLen)) {
        const train=saveDatasetRecords({userId,name:sft.row.name+' · 训练版 '+trainingCutoff+' · '+revision.slice(0,7),
          filename:title+'-train.jsonl',format:'messages',tags:['校订训练版','SFT'],
          records:training.map(r=>({...r,sftBudget:{...r.sftBudget,cutoffLen:trainingCutoff}}))});
        saved.push(train);
        report.trainingId=train.id;
        report.trainingMax=Math.max(...training.map(r=>r.sftBudget.tokens));
      }
      if (trainingCutoff && heldRows.length && heldRows.length<rows.length) {
        const clean=saveDatasetRecords({userId,name:original.row.name+' · 训练版 · '+revision.slice(0,7),
          filename:title+'-train-CPT.jsonl',format:'text_cpt',tags:['校订训练版','CPT'],
          records:rows.flatMap((r,i)=>heldRows.includes(i)?[]:[heldRows.includes(i-1)?{...r,chapterStart:true}:r])});
        saved.push(clean);
        report.cleanCptId=clean.id;
      }
      report.datasetIds=saved.map(d=>d.id);
      report.sha256=saved.map(d=>hash(fs.readFileSync(d.filePath)));
      const now=Date.now();
      const insert=db.prepare('INSERT INTO datasets (id,user_id,name,filename,format,file_path,sample_count,total_chars,avg_chars,preview_json,tags_json,created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)');
      for (const d of saved) insert.run(d.id,userId,d.name,d.filename,d.format,d.filePath,d.sampleCount,d.totalChars,d.avgChars,
        JSON.stringify(d.preview),JSON.stringify(d.tags),now);
      if (sft) saveImport(saved[1].id,revision,{...scanCounts(links),total:links.length},links);
      db.prepare('INSERT INTO proof_editions VALUES (?,?,?,?,?,?,?,?,?)').run(revision,sourceId,sftId||null,cpt.id,sft?saved[1].id:null,report.trainingId||null,report.cleanCptId||null,JSON.stringify(report),now);
      db.exec('COMMIT');
      return report;
    } catch (e) {db.exec('ROLLBACK');throw e;}
  } finally {budget?.close();}
}

function scanCounts(links) {
  const counts={reuse:0,repair:0,replay:0,creative:0,outline:0,invalid:0,unmatched:0,reasons:{}};
  for (const e of links) {
    counts[e.status]++;
    if (e.reason) counts.reasons[e.reason]=(counts.reasons[e.reason]||0)+1;
  }
  return counts;
}
