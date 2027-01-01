import type {DatasetQueue} from '../types';

export interface BookTrack {
  label:string;
  book?:string;
  position?:number;
  status:string;
  detail?:string;
  current?:number;
  total?:number;
}

const clock=(ms:number)=>new Date(ms).toLocaleTimeString('zh-CN',{
  timeZone:'Asia/Shanghai',hour:'2-digit',minute:'2-digit',hourCycle:'h23'
});

// Progress is scoped to one pass on one book. The FIFO head owns the
// scheduling state, never a fallback title or denominator for another pass.
export function bookTracks(queue:DatasetQueue,now=Date.now()) {
  const rows=[...queue.items,...(queue.others||[])];
  const head=rows.find(r=>r.position===0);
  const l=head?.progress.lanes;
  if(!l || !head)return;
  const d=head.progress.draftWindow;
  const t=l.tracks;
  const gpu:BookTrack={label:'GPU 提炼',status:'等待可提炼片段'};
  const cut:BookTrack={label:'DeepSeek 场景切分',status:'等待分场任务'};
  const review:BookTrack={label:'DeepSeek 剧情复核',status:'等待可复核初稿'};
  const cards=[gpu,cut,review];
  const resume=head.reviewBreaks?.find(([start,end])=>start<=now && now<end)?.[1];
  const preview=!l.gpuBook && d && !d.waiting && (l.paused || l.review==='paused');
  if(!l.gpuOnline)gpu.status='等待 GPU 上线';
  else if(preview) {
    if(d.bookName && d.total>0)Object.assign(gpu,{book:d.bookName,position:t?.gpu?.position,
      current:d.current,total:d.total,status:'本轮预提炼 '+d.current+' / '+d.total+' 段',detail:'初稿暂存，等待复核'});
    else gpu.status='正在检查可提炼片段';
  } else if(l.gpuBook) {
    const g=t?.gpu;
    gpu.book=l.gpuBook;
    gpu.position=g?.position;
    if(g?.done!==undefined && g.pending!==undefined) {
      gpu.current=g.done;
      gpu.total=g.done+g.pending;
      gpu.status='已保存 '+gpu.current+' / '+gpu.total+' 份';
      gpu.detail='本书待初提 '+(g.pending-(g.retries||0))+' · 待重提 '+(g.retries||0);
    } else gpu.status='正在提炼 · 本书进度待更新';
  }
  const cutting=l.review==='cutting';
  const working=l.review==='active' && !l.paused;
  const retry=l.review==='paused' && (!l.paused || d?.recovering);
  if(retry)cut.status=d?.resumeAt?'等待重试 · 北京时间 '+clock(d.resumeAt):'等待重试';
  if((cutting || (working && t?.cut)) && l.reviewBook) {
    const current=cutting?l.cutCurrent:t?.cut?.current;
    const total=cutting?l.cutTotal:t?.cut?.total;
    Object.assign(cut,{book:l.reviewBook,position:t?.cut?.position,current,total,
      status:total && current!==undefined?'已切分 '+current+' / '+total+' 批':'正在准备分场'});
  }
  if(l.paused) {
    review.status='定时暂停';
    if(resume)review.detail='北京时间 '+clock(resume)+' 恢复';
  } else if(retry)review.status=cut.status;
  else if(working && l.reviewBook) {
    const a=t?.alignment;
    if(t?.preparing) {
      review.status='等待原文校对或分场';
      review.detail=l.reviewBook;
    } else if(a && t?.cut && !a.scanned && !a.aligned) {
      review.status='等待首批初稿';
    } else {
      review.book=l.reviewBook;
      review.position=a?.position;
      review.status=a?.aligned===undefined?'正在核对剧情':'已核准 '+a.aligned+' 条';
      if(a) {
        review.current=a.scanned;
        review.total=a.total;
        review.detail='本轮检查至 '+a.scanned+(a.total?' / '+a.total:'')+' 段（含待补）';
      }
    }
  }
  if(head.stopping)for(const card of cards) {
    card.status='正在暂停';
    card.detail=undefined;
  }
  const assigned=(position:number)=>cards.filter(c=>c.position===position && c.book);
  const label=(position:number)=>assigned(position).map(c=>c.label).join(' · ') ||
    (position===0?'入库队首':'入库第 '+(position+1)+' 位');
  const notes=['全批待初提 '+l.initial+' 段','待重提 '+l.retry+' 段'];
  if(t?.gpu?.pending!==undefined)notes.push('总数含重提，随任务增加而更新');
  if(d?.skipped && (l.paused||retry))notes.push(d.skipped+' 本预提炼未完成');
  if(l.statsUnavailable)notes.push('部分进度暂不可用');
  return {cards,assigned,label,notes:notes.join(' · '),head};
}

export type BatchTracks=NonNullable<ReturnType<typeof bookTracks>>;
