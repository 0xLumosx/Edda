import {setTimeout as delay} from 'node:timers/promises';

// Absolute ranges belong to a single batch. They do not repeat on later days.
export function reviewPhase(breaks,now=Date.now()) {
  for(const [start,end] of breaks||[]) {
    if(now<start)return {draftOnly:false,until:start};
    if(now<end)return {draftOnly:true,until:end};
  }
  return {draftOnly:false};
}

// Keep the same FIFO slot and controller for the whole book. Only the inner
// phase is cancelled at a boundary. A user's stop always cancels the parent.
export async function runReviewSchedule(breaks,signal,processBook,draft,retryDelays=[],allowCuts=false) {
  // Retry only the authenticated batch's existing work. Replay reads verified
  // receipts. A transient outage never becomes a content decision.
  const failures=[];
  let retryAt=0;
  for(;;) {
    signal.throwIfAborted();
    const now=Date.now();
    const phaseInfo=reviewPhase(breaks,now);
    const recovering=(!phaseInfo.draftOnly || allowCuts) && retryAt>now;
    const draftOnly=(phaseInfo.draftOnly && !allowCuts) || recovering;
    const until=recovering?Math.min(retryAt,phaseInfo.until??Infinity):phaseInfo.until;
    const phase=new AbortController();
    const inner=AbortSignal.any([signal,phase.signal]);
    const timer=until && setTimeout(()=>phase.abort(),Math.max(0,until-Date.now()));
    try {
      if(!draftOnly)return await processBook(inner,until,phaseInfo.draftOnly);
      await draft(inner,until,recovering);
      await delay(Math.max(0,until-Date.now()),undefined,{signal:inner});
    } catch(err) {
      signal.throwIfAborted();
      if(phase.signal.aborted || (until && Date.now()>=until))continue;
      if(draftOnly || err?.code!=='REVIEW_TRANSPORT')throw err;
      const failed=Date.now();
      while(failures.length && failures[0]<=failed-900000)failures.shift();
      if(failures.length>=retryDelays.length) {
        // Stop paid retries, but use the remaining verified local work
        // before parking the failed batch. No time here permits an API call.
        if(retryDelays.length)await draft(signal,0,true);
        throw err;
      }
      retryAt=failed+Math.max(retryDelays[failures.length],err.retryAfter||0);
      failures.push(failed);
    } finally {clearTimeout(timer);}
  }
}
