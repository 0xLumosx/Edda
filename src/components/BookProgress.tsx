import type {BatchTracks} from '../lib/bookTracks';

export function BookProgress({batch,stale}:{batch:BatchTracks;stale?:boolean}) {
  return <section className="book-progress" aria-label="分项处理进度">
    {stale && <div role="status">数据更新中断，显示上次读数</div>}
    <div className="book-tracks">
      {batch.cards.map(c=><div className="book-track" key={c.label}>
        <span>{c.label}</span>
        <strong>{c.book||c.status}</strong>
        {c.book && <span>{c.status}</span>}
        {c.current!==undefined && !!c.total && <progress aria-label={c.label+' · '+c.book}
          aria-valuetext={c.status+' '+(c.detail||'')} value={c.current} max={c.total}/>}
        {c.detail && <small>{c.detail}</small>}
      </div>)}
    </div>
    <small>{batch.notes}</small>
  </section>;
}
