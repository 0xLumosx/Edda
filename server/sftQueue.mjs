// Serial within each lane. A slot stays occupied until in-flight calls drain.
export class SftQueue {
  #entries = new Map();
  #running = null;

  get size() { return this.#entries.size; }
  has(key) { return this.#entries.has(key); }
  scheduledBooks() {
    const batch=this.#running?.schedule?.batchId;
    if(!batch)return [];
    return [...this.#entries.values()].filter(item=>item.schedule?.batchId===batch && !item.controller.signal.aborted);
  }
  pauseBatch(batchId,message) {
    if(!batchId)return;
    for(const entry of [...this.#entries.values()]) {
      if(entry.batchId===batchId)entry.controller.abort({park:true,message});
    }
  }

  ahead(key) {
    let n=0;
    for (const id of this.#entries.keys()) {
      if (id===key) return n;
      n++;
    }
    return 0;
  }

  forUser(userId) {
    const items=[],others=[];
    let position=0;
    for (const job of this.#entries.values()) {
      const entry=job.describe(position);
      const stopping=job.controller.signal.aborted;
      if (job.userId===userId) items.push({...entry,position,stopping});
      else {
        // Share book titles and counts. Keep book IDs, provider settings,
        // output names and extended progress details with the submitter.
        const {kind,stage,progress}=entry;
        others.push({other:true,kind,position,stopping,stage,
          ...(entry.until?{until:entry.until}:{}),...(entry.reviewBreaks?{reviewBreaks:entry.reviewBreaks}:{}),
          ...(entry.dual?{dual:true}:{}),...(entry.plotLabels?{plotLabels:entry.plotLabels}:{}),
          ...(kind==='dataset'?{id:entry.id,migrate:entry.migrate,...(entry.reframe?{reframe:true}:{})}:{name:entry.name}),
          progress:{current:progress?.current??0,total:progress?.total??0,
            ...(progress?.lanes?{lanes:progress.lanes}:{}),
            ...(progress?.draftWindow?{draftWindow:progress.draftWindow}:{})}});
      }
      position++;
    }
    return {total:this.size,items,others};
  }

  enqueue(job) {
    if (this.#entries.has(job.key)) throw Error('该任务已提交，请查看提炼队列');
    this.#entries.set(job.key,job);
    job.cancel=()=>{
      if (this.#running===job) return;
      // Never start a waiting job just to stop it. In particular, do not
      // clear its saved checkpoint even if the user chose a fresh run.
      this.#entries.delete(job.key);
      job.cancelled();
    };
    job.controller.signal.addEventListener('abort',job.cancel,{once:true});
    this.#next();
  }

  #next() {
    if (this.#running || !this.size) return;
    const job=this.#entries.values().next().value;
    this.#running=job;
    job.controller.signal.removeEventListener('abort',job.cancel);
    setImmediate(async()=>{
      try {
        if (job.controller.signal.aborted) job.cancelled();
        else await job.run();
      } catch (error) {
        console.error('[SFT queue] task cleanup failed',error?.name);
      } finally {
        this.#entries.delete(job.key);
        this.#running=null;
        this.#next();
      }
    });
  }
}

export const sftQueue = new SftQueue();
export const scanQueue = new SftQueue();
