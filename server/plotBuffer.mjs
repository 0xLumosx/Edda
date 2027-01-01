// The buffer contains only locally checked work. Sending a request still
// needs a slot on a live, authorised worker. Never reserve worker slots ahead.
import {EventEmitter} from 'node:events';

const arrivals=new EventEmitter();
export function plotAdded(){arrivals.emit('ready');}

export function bufferSize(slots,completedIn30s) {
  return Math.min(4*slots,slots+completedIn30s);
}

// One consumer owns all leases for a batch. A single wakeup covers arbitrarily
// many inserts in the same turn without attaching listeners to long requests.
export async function dispatchPlots({entries,signal,state,background,finished=()=>false,stopWhenEmpty=false}) {
  const active=new Map(),checked=new Set(),seen=new Set(),ready=[],returns=[];
  let producer,reading,failure,wake,closed=false;
  const stop=new AbortController();
  const notify=()=>wake?.();
  const wait=()=>new Promise(resolve=>{
    const timer=setTimeout(()=>wake(),500); // reconnect / pool resize
    wake=()=>{clearTimeout(timer);wake=null;resolve();};
  });
  arrivals.on('ready',notify);
  signal.addEventListener('abort',notify);
  const valid=e=>background && !background.has(e) && !e.controller.signal.aborted;
  const local=e=>AbortSignal.any([signal,stop.signal,e.controller.signal]);
  function check(e) {
    if(!checked.has(e)){e.lane.check();checked.add(e);}
  }
  function fill(list,target) {
    if(!background || reading || ready.length>=target || !list[0]?.schedule.draftAhead)return;
    if(!producer) {
      const e=list.slice(1).find(x=>valid(x) && !seen.has(x) && x.schedule.draftAhead &&
        x.lane.spares && !x.lane.counts().n && (x.hasScenes() || (x.schedule.previewAhead && x.canPreview())));
      if(!e)return;
      seen.add(e);
      const iterator=e.lane.spares(local(e));
      producer={e,iterator};
    }
    const {e,iterator}=producer;
    const next=async()=>{
      // Produce only from that book's sealed receipts. A normal review takes
      // ownership as soon as it reaches this entry, even during tokenization.
      while(!closed && valid(e) && ready.length<target) {
        const item=await iterator.next();
        if(item.done){producer=null;return;}
        if(valid(e) && !closed)ready.push({e,...item.value});
        notify();
      }
      if(!valid(e))producer=null;
    };
    reading=next().catch(()=>{
      producer=null;
      if(!signal.aborted && valid(e))console.warn('[Edda Preview] skipped unavailable cached draft input');
    }).finally(async()=>{
      if(!producer || closed)await iterator.return();
      reading=null;
      notify();
    });
  }
  function start(e,id,run,preview) {
    const link=local(e);
    const task={e,preview};
    active.set(id,task);
    task.done=(async()=>{
      try{
        await run(link);
        if(!link.aborted)returns.push(Date.now());
      } catch(error) {
        if(!preview && !link.aborted)failure??=error;
        if(preview && !link.aborted)console.warn('[Edda Preview] draft deferred to normal review');
      } finally {
        active.delete(id);
        notify();
      }
    })();
  }
  try {
    while(true) {
      signal.throwIfAborted();
      if(failure)throw failure;
      const list=entries();
      const first=list[0];
      const capacity=first?.lane.capacity()||0;
      if(finished()) {
        if(!active.size || !capacity)return;
        await wait();
        continue;
      }
      const pending=list.filter(e=>e.lane.counts().n);
      if(stopWhenEmpty && !pending.length && !active.size)return;
      const share=background && first?.schedule.draftAhead && pending.every(e=>e.schedule.draftAhead);
      // Without permission to draft ahead the oldest outstanding book owns
      // all slots. Future books cannot pass a parked or unbound entry.
      const eligible=share?pending:pending.slice(0,1);
      if(capacity>active.size) {
        for(const retry of [true,false]) {
          for(const e of eligible) {
            if(active.size>=capacity)break;
            const tasks=e.lane.take(capacity,retry);
            if(tasks.length)check(e);
            for(const task of tasks) {
              if(active.size>=capacity)break;
              if(!active.has(task.id))start(e,task.id,s=>e.lane.consume(task,s),false);
            }
          }
        }
      }
      while(returns.length && Date.now()-returns[0]>30000)returns.shift();
      while(ready.length && capacity>active.size && first?.schedule.draftAhead) {
        const {e,run}=ready.shift();
        if(!valid(e) || !list.includes(e) || !e.schedule.draftAhead)continue;
        check(e);
        start(e,Symbol(),run,true);
      }
      if(capacity)fill(list,bufferSize(capacity,returns.length));
      const live=[...active.values()];
      const book=live.find(t=>!t.preview)?.e || live[0]?.e || pending[0];
      if(book)state.gpuBook=book.bookName;
      else delete state.gpuBook;
      await wait();
    }
  } finally {
    closed=true;
    stop.abort();
    arrivals.off('ready',notify);
    signal.removeEventListener('abort',notify);
    await Promise.allSettled([reading,...[...active.values()].map(t=>t.done)]);
    await producer?.iterator.return();
    delete state.gpuBook;
  }
}
