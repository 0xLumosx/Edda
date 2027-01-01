// A reservation uses the same single planning slot as the production
// planner. Only the current authorised batch may hold it. No GPU slot,
// cached scene reader, queue lease or semantic review is involved.
export async function reserveCuts({batch,until,entries,slot,onHold=()=>{},onRelease=()=>{}}) {
  const head=entries()[0];
  const valid=()=>head && entries()[0]===head && head.schedule?.batchId===batch &&
    head.schedule.independent && head.schedule.cutsDuringBreaks && !head.controller.signal.aborted &&
    head.schedule.reviewBreaks?.some(([start,end])=>start<=Date.now() && end===until && Date.now()<end);
  if(!valid())return false;
  return slot(async()=>{
    if(!valid())return false;
    await new Promise(resolve=>{
      const finish=()=>{
        clearTimeout(deadline);
        clearInterval(watch);
        head.controller.signal.removeEventListener('abort',finish);
        resolve();
      };
      const deadline=setTimeout(finish,Math.max(0,until-Date.now()));
      const watch=setInterval(()=>{if(!valid())finish();},1000);
      head.controller.signal.addEventListener('abort',finish,{once:true});
      onHold();
    });
    onRelease();
    return true;
  });
}
