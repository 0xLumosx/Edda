import {gpuStep} from '../lib/bookReview';
import {bookTracks} from '../lib/bookTracks';
import {BookProgress} from './BookProgress';
import {compareGpuNodes,gpuDisplayName,liveEngine} from '../lib/gpuLabels';
import {useEffect,useState} from 'react';
import {api} from '../lib/api';
import type {GpuWorker,SftQueueSnapshot} from '../types';

const stages = {waiting:'等待节点',scanning:'本地校对',planning:'划分场景',queued:'排队中',extracting:'提炼剧情',reviewing:'原文复核'};

export function usePlotMonitor(enabled:boolean) {
  const [queue,setQueue]=useState<SftQueueSnapshot>();
  const [stale,setStale]=useState(false);
  useEffect(()=>{
    if(!enabled)return;
    let disposed=false;
    let timer:number;
    async function refresh() {
      try {
        if(document.visibilityState==='visible') {
          const result=await api.synthCheckpoints();
          if(!disposed) {
            setQueue(result.queue);
            setStale(false);
          }
        }
      } catch {
        if(!disposed)setStale(true);
      } finally {
        if(!disposed)timer=window.setTimeout(refresh,8000);
      }
    }
    void refresh();
    return ()=>{disposed=true;window.clearTimeout(timer);};
  },[enabled]);
  return {queue:enabled?queue:undefined,stale};
}

export function PlotMonitor({workers,queue,stale}:{workers:GpuWorker[]} & ReturnType<typeof usePlotMonitor>) {
  const batch=queue?.plotRouting?.active;
  if(!batch || !queue)return null;
  const item=[...queue.items,...(queue.others||[])].find(row=>row.position===0);
  if(!item)return null;
  const {draftWindow,current,total}=item.progress;
  const tracks=bookTracks(queue);
  const stage=draftWindow?(draftWindow.waiting?'GPU 等待复核':(draftWindow.recovering?'复核中断，':'')+gpuStep(draftWindow)):stages[item.stage];
  const progress=draftWindow||{current,total};
  const ready=batch.ready.filter(n=>workers.some(w=>w.id===n.id && w.status!=='error'));
  return <section className="plot-monitor" aria-label="整本提炼进度">
    <div className="plot-monitor-summary">
      <strong>{tracks?'整本处理':draftWindow && !draftWindow.waiting && draftWindow.bookName || item.name}</strong>
      {!tracks && <span>{stage}{progress.total>0?' '+progress.current+' / '+progress.total:''}</span>}
      <span>{stale && !tracks?'数据更新中断，显示上次读数':ready.length+' / '+batch.selected.length+' 台就绪'}</span>
    </div>
    {tracks && <BookProgress batch={tracks} stale={stale}/>}
    <div className="plot-monitor-nodes">
      {[...batch.selected].sort(compareGpuNodes).map(({id,label})=>{
        const sample=ready.find(n=>n.id===id);
        const node=workers.find(w=>w.id===id);
        return <div key={id} className={sample?'':'plot-monitor-waiting'} title={id}
          aria-label={node?undefined:gpuDisplayName(id,label)+'，离线'}>
          <strong>{gpuDisplayName(id,label)}</strong>
          {node && liveEngine(node) && <span>{liveEngine(node)}</span>}
          {sample && <span>在途 {sample.inFlight} / {sample.limit} · 已返回 {sample.completed} 次</span>}
        </div>;
      })}
    </div>
    <small>按当前连接统计，含重试。样本通过核对后才会入库。</small>
  </section>;
}
