// A scheduled book may only send prose to its bound nodes. Re-check identity,
// role and loaded base on every dispatch, including after a reconnect.
export function colabType(id) {
  return /^wk_colab_(l4|a100|h100)_/.exec(id)?.[1].toUpperCase();
}
export const colabGpu=w=>!!colabType(w.id) && colabType(w.id)===/^NVIDIA (L4|A100|H100)\b/.exec(w.gpuName)?.[1];
export const rtx4090=w=>/^(?:NVIDIA )?(?:GeForce )?RTX 4090$/i.test(w.gpuName) && !w.id.startsWith('wk_colab_');
export const boundIds=s=>[s.workerId,...(s.partnerId?[s.partnerId]:[]),...(s.additionalIds||[])];
export const plotLabel=id=>colabType(id)?'Colab '+colabType(id):'RTX 4090';
export const plotCapacity=w=>w.plotBatch?Math.min(8,2*w.plotBatch):1;
export const readyPlotNode=w=>w.role==='infer' && !w.activeRunId && !w.activeModelKey &&
  ['idle','inferring'].includes(w.status) && !!w.baseModel && w.plotBatch>0;

export function scheduledWorkers(workers,schedule) {
  const ids=boundIds(schedule);
  const {plotModel}=schedule;
  if(ids.some(id=>!id) || new Set(ids).size!==ids.length || (!plotModel && ids.length>1))return [];
  return workers.filter(w=>{
    if(!ids.includes(w.id) || w.activeRunId || w.activeModelKey || !['idle','inferring'].includes(w.status))return false;
    if(plotModel && (!readyPlotNode(w) || w.baseModel!==plotModel))return false;
    if(w.id.startsWith('wk_colab_'))return colabGpu(w);
    return plotModel?rtx4090(w):w.id===schedule.workerId;
  });
}

// One shared queue of *unassigned* draft requests. A freed slot claims the
// oldest eligible request. There is no per-GPU backlog to strand on a slow card.
export class PlotSlots {
  pending=new Set();
  timer=null;

  run(candidates,start,signal,order=Infinity) {
    return new Promise((resolve,reject)=>{
      const item={candidates,start,resolve,reject,signal,order};
      item.abort=()=>{
        this.pending.delete(item);
        reject(signal.reason);
        this.pump();
      };
      if(signal?.aborted)return reject(signal.reason);
      signal?.addEventListener('abort',item.abort,{once:true});
      this.pending.add(item);
      this.pump();
    });
  }

  pump() {
    // A retry of an early row should not sit behind an entire window of
    // later drafts from the same book. Equal/unranked requests remain FIFO.
    for(const item of [...this.pending].sort((a,b)=>a.order-b.order)) {
      if(!this.pending.has(item))continue;
      let worker;
      try {
        for(const w of item.candidates()) {
          const load=(w.plotInFlight||0)/plotCapacity(w);
          if(load<1 && (!worker || load<(worker.plotInFlight||0)/plotCapacity(worker))) worker=w;
        }
        if(!worker)continue;
      } catch(error) {
        this.pending.delete(item);
        item.signal?.removeEventListener('abort',item.abort);
        item.reject(error);
        continue;
      }
      this.pending.delete(item);
      item.signal?.removeEventListener('abort',item.abort);
      worker.plotInFlight=(worker.plotInFlight||0)+1;
      const run=async()=>{
        try {item.resolve(await item.start(worker));}
        catch(err) {item.reject(err);}
        finally {
          worker.plotInFlight--;
          this.pump();
        }
      };
      void run();
    }
    // Telemetry may leave a card loading, or both cards may be offline.
    // Unlike a sent request, a queued segment has no generation timeout.
    if(this.pending.size && !this.timer) {
      this.timer=setTimeout(()=>{this.timer=null;this.pump();},500);
    } else if(!this.pending.size && this.timer) {
      clearTimeout(this.timer);
      this.timer=null;
    }
  }
}
