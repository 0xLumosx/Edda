// Prep may finish out of order. Only the caller's serial commit step can
// advance a checkpoint, change the previous answer or append training data.
export async function orderedPlots(rows,{width,signal,eligible,prepare,commit,produce,cancel,buffered=false}) {
  const pending=new Map();
  const slots=Math.min(16,Math.max(1,Number(width)|0));
  // A bounded backlog of independent drafts. Network concurrency is enforced
  // separately by WorkerHub and makeSceneReviewer, including retries.
  const limit=buffered?slots*4:slots;
  // A completed result waiting for an earlier row no longer consumes a
  // preparation slot. Keep at most two extra windows for ordered commits.
  const capacity=buffered?limit*3:limit;
  let cursor=0,preparing=0,failure,wake,finished=!produce;
  const fail=err=>{
    if(!failure) {failure=err;cancel?.(err);}
    wake?.();
  };
  const producer=produce && Promise.resolve().then(()=>produce(()=>{if(buffered)fill();wake?.();}))
    .catch(fail).finally(()=>{finished=true;wake?.();});
  function fill() {
    while(!failure && !signal.aborted && preparing<limit && pending.size<capacity && cursor<rows.length) {
      const i=cursor++;
      if (!eligible(rows[i],i)) continue;
      preparing++;
      const result=Promise.resolve().then(()=>prepare(rows[i],i)).catch(fail).finally(()=>{
        preparing--;
        if(buffered)fill();
      }).catch(fail);
      pending.set(i,result);
    }
  }
  try {
    for(let i=0;;i++) {
      while(i>=rows.length && !finished && !failure)
        await new Promise(resolve=>{wake=resolve;});
      if(failure)throw failure;
      signal.throwIfAborted();
      if(i>=rows.length)break;
      fill();
      const prepared=await pending.get(i);
      if(failure)throw failure;
      signal.throwIfAborted();
      pending.delete(i);
      await commit(rows[i],i,prepared);
    }
  } catch(err) {
    fail(err);
    throw failure;
  } finally {
    // An in-flight reviewer can still finish and cache its paid decision.
    // Do not let a resumed job race the preceding run's writes.
    await Promise.allSettled([producer,...pending.values()]);
  }
}

// Switching a shared card costs a model load in each direction. Count only
// outstanding drafts, so resuming a large book near its end stays inexpensive.
export const BULK_MINIMUM=80;
export function useBulkPlots(rows, needsDraft) {
  const minimum=BULK_MINIMUM;
  if(rows.length<minimum)return false;
  let count=0;
  for(const [index,row] of rows.entries()) {
    if(needsDraft(row,index) && ++count>=minimum)return true;
  }
  return false;
}

export function validDraftReply(item) {
  return !!item && (item.keep===undefined || typeof item.keep==='boolean') &&
    Number.isInteger(item.qualityScore) && item.qualityScore>=1 && item.qualityScore<=5 &&
    (item.keep===false || typeof item.plainDraft==='string');
}

export function draftBounds(size,previous=0,attempt=0,reason='') {
  const floor=Math.max(60,Math.ceil(size*0.35));
  const ceiling=Math.max(68,Math.round(size*0.55));
  const short=previous>0 && (previous<60 || previous<size*0.28);
  const long=previous>size*(size<300?0.74:0.68);
  const expand=short || !previous && /过短|为空|草稿缺失/.test(reason);
  const ratio=expand ? (attempt>1?0.54:0.51) : long ? (attempt>1?0.36:0.39) : 0.44;
  // At the shortest supported sizes, the ordinary target is already close
  // to the absolute minimum. Still move toward the requested end on retry.
  const minimum=expand?Math.min(68,ceiling):long?floor:64;
  const target=Math.max(floor,Math.min(ceiling,Math.max(minimum,Math.round(size*ratio))));
  const hint=expand?'上一稿太短。补全原文中的动作、动机、因果和人物所知，不能编造事实或加景物凑字。'
    :long?'上一稿太长。合并同一目的下的连续动作，删去修辞和无关细节，保留人物、量值、先后关系和停笔点。'
    :'按指出的问题修正事实和表达，保持同一段的起点和停笔点。';
  return {floor,ceiling,target,hint};
}

// Bound concurrent calls separately from the number of GPU requests.
export function limitCalls(max) {
  let active=0;
  const waiting=[];
  return async fn=>{
    if(active>=max)await new Promise(resolve=>waiting.push(resolve));
    else active++;
    try{return await fn();}
    finally{if(waiting.length)waiting.shift()();else active--;}
  };
}
