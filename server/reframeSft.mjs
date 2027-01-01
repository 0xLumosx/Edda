import fs from 'node:fs';
import {createBudget,fitMessages} from './sftBudget.mjs';
import {getPlot,norm} from './plotStore.mjs';
import {saveDatasetRecords} from './datasets.mjs';
import {db} from './db.mjs';
import {priorFromUser,trainingVariants} from '../src/lib/writingFlow.ts';

// Re-render already measured rows in place in the selection order, writing a
// separate dataset only when ALL rows fit. No channel or AI client is accepted.
export async function reframeRow(row,budget,lookup=getPlot,prior,readSource=()=>null) {
  const {messages:m,sftBudget:b,edda}=row;
  if(!b || !Array.isArray(m)||m.at(-1)?.role!=='assistant'||!m.at(-1)?.content?.trim())
    throw Error('缺少原始消息或计量记录，请先使用迁移与重建');
  if(b.proofReview)throw Error('该条仍待校对，保留原批次标记');
  if(edda && (edda.stage!=='sft'||!['train','validation'].includes(edda.split)||
      (b.task==='replay'&&edda.split!=='train')))throw Error('作品分区与任务不符');
  if(b.task!=='rewrite') {
    if(!['creative','outline','replay'].includes(b.task))throw Error('未识别的训练任务');
    const next=await fitMessages(budget,[m],{task:b.task,...(b.plotId?{plotId:b.plotId}:{})});
    return next.overflow?next:{...row,...next};
  }
  if (m.length!==3||m[0].role!=='system'||m[1].role!=='user'||typeof b.sceneEnd!=='boolean')
    throw Error('缺少改写模板或场景边界');
  const [head,body,...other]=m[1].content.split('【待文风改写的剧情逻辑初稿】');
  const plainDraft=body?.trim(),pov=head.match(/【叙事人称】(第[一二三]人称)/u)?.[1];
  const given=priorFromUser(head), answer=m[2].content;
  const plot=b.plotId && lookup(b.plotId);
  if(!plainDraft||!pov||other.length||!plot||plot.kind!=='rewrite'||plot.fields.keep===false||
    norm(plot.source.prose)!==norm(answer)||plot.fields.plainDraft?.trim()!==plainDraft)
    throw Error('已保存剧情、前文与原文未能对应，未重提或改动原件');
  // Early previews saved plots before assembly, so source.prev can be empty.
  // Only retain an existing tail when it belongs to this exact predecessor.
  const adjacent=prior && !prior.ending && prior.work===edda?.work && prior.split===edda?.split &&
    prior.source.id===plot.source.id && (plot.source.index===prior.source.index+1 ||
      (plot.source.index===prior.source.index && contiguous(prior.source,plot.source,readSource)));
  const tail=given && (norm(plot.source.prev||'').endsWith(norm(given)) ||
    (adjacent && norm(prior.source.prose).endsWith(norm(given)))) ? given : '';
  const targetChars=answer.replace(/\s+/gu,'').length;
  const styleNote=m[0].content.match(/目标文风：([^\n]+)/u)?.[1];
  const variants=trainingVariants({plainDraft,prevStyledTail:tail,narrativePov:pov,styleNote,targetChars,sceneEnd:b.sceneEnd},answer);
  const next=await fitMessages(budget,variants,{task:b.task,sceneEnd:b.sceneEnd,plotId:b.plotId,targetChars,
    ...(given&&!tail?{omittedUnverifiedTail:true}:{})});
  if(next.overflow)return next;
  return {...row,...next,...(edda?{edda:{...edda,task:next.sftBudget.position}}:{})};
}

function contiguous(a,b,read){
  const end=a.offset+a.prose.length;
  if(b.offset===end)return true;
  if(!(b.offset>end))return false;
  const raw=read(b.id,b.index);
  return typeof raw==='string' && raw.slice(a.offset,end)===a.prose &&
    raw.slice(b.offset,b.offset+b.prose.length)===b.prose && !raw.slice(end,b.offset).trim();
}

export async function reframeSft(options){
  const {datasetRow:source,outputName,userId,signal,onProgress}=options;
  const rows=fs.readFileSync(source.file_path,'utf8').split(/\r?\n/).filter(l=>l.trim()).map(l=>JSON.parse(l));
  const grouped=rows[0]?.edda;
  if(!rows.length || rows.length!==source.sample_count ||
     rows.some(r=>!!r.edda!==!!grouped || r.edda?.plan!==grouped?.plan))throw Error('来源条数或作品划分异常');
  if(grouped){
    const works=new Map();
    for(const {edda} of rows) {
      if(!edda.work || !edda.plan || (works.has(edda.work) && works.get(edda.work)!==edda.split))
        throw Error('同一作品不得跨分区或缺少作品标识');
      works.set(edda.work,edda.split);
    }
  }
  const budget=await createBudget(options);
  let lastSource,lines;
  const readSource=(id,index)=>{
    if(lastSource!==id){
      const row=db.prepare("SELECT file_path FROM datasets WHERE id=? AND format='text_cpt'").get(id);
      lines=row&&fs.existsSync(row.file_path)?fs.readFileSync(row.file_path,'utf8').split(/\r?\n/):[];
      lastSource=id;
    }
    return lines[index]?JSON.parse(lines[index]).text:null;
  };
  let maxTokens=0,reused=0,prior,omittedTails=0;
  try {
    for(const [i,row] of rows.entries()){
      signal.throwIfAborted();
      let next;
      let plot;
      try{next=await reframeRow(row,budget,id=>plot=getPlot(id),prior,readSource);}catch(e){throw Error('第 '+(i+1)+' 条：'+e.message);}
      if(next.overflow)throw Error('第 '+(i+1)+' 条精简前文后仍需 '+next.overflow+' tokens。请提高上限或先对齐切分，未导出不完整副本');
      maxTokens=Math.max(maxTokens,next.sftBudget.tokens);
      if(next.sftBudget.task==='rewrite'){
        reused++;
        if(next.sftBudget.omittedUnverifiedTail)omittedTails++;
        prior={source:plot.source,work:row.edda?.work,split:row.edda?.split,ending:row.sftBudget.sceneEnd};
      } else if(next.sftBudget.task!=='replay')prior=undefined;
      rows[i]=next;
      if(i%64===0||i===rows.length-1){
        onProgress?.({stage:'saved_chunk',current:i+1,total:rows.length,keptCount:i+1,reused,extracted:0,apiCalls:0});
        await new Promise(resolve=>setImmediate(resolve));
      }
    }
    signal.throwIfAborted();
    if(!reused)throw Error('无可复用的改写剧情');
    if(grouped)rows[0].edda.measured={targetModel:budget.config.targetModel,count:rows.length,maxTokens};
    const name=outputName||source.name+' · 本地重建';
    const saved=saveDatasetRecords({userId,name,filename:name+'.jsonl',format:'messages',records:rows});
    return {saved,synthStats:{totalProcessed:rows.length,keptNovelSamples:reused,reused,extracted:0,apiCalls:0,
      skippedFailed:0,skippedLowQuality:0,maxTokens,omittedTails,sourceDatasetId:source.id,templateVersion:budget.config.templateVersion,
      mixedReplayCount:rows.filter(r=>r.sftBudget.task==='replay').length,needsRepair:0,unmatched:0,invalid:0,splitCount:0,overBudget:0,skippedReplay:0}};
  } finally {budget.close();}
}
