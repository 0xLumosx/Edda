// Extend only the queue response. The running books and their checkpoints
// are owned by the scheduler. Never advance a pass to obtain a progress bar.
export function withBookProgress(view,queue,db) {
  const rows=[...view.items,...(view.others||[])];
  const head=rows.find(r=>r.position===0);
  const lanes=head?.progress?.lanes;
  if(!lanes || head.stopping)return view;
  try {
    const entries=queue.scheduledBooks();
    const tracks={};
    const saved=new Map();
    function totals(entry) {
      if(saved.has(entry))return saved.get(entry);
      const source=db.prepare(`SELECT coalesce(json_extract(data,'$.source.id'),
        json_extract(data,'$.pendingSourceId')) id FROM book_jobs WHERE id=?`).get(entry.key.slice(5));
      if(!source?.id)return;
      // Covered by idx_plot_source. Count a stored draft once per text and
      // attempt, including re-extractions, without loading a single payload.
      const counts=db.prepare(`SELECT count(*) FILTER (WHERE kind!='rewrite') drafts,
        count(*) FILTER (WHERE kind='rewrite') aligned FROM (
          SELECT prose_hash,kind FROM plot_artifacts WHERE source_id=?
          AND (kind='rewrite' OR kind GLOB 'scene_candidate_*_worker_[0-9]*')
          GROUP BY prose_hash,kind
        )`).get(source.id);
      saved.set(entry,counts);
      return counts;
    }
    // The active batch occupies the FIFO prefix. Do not guess positions
    // across cancellations or attribute counters by title alone.
    function position(entry) {
      const i=entries.indexOf(entry);
      const row=rows.find(r=>r.position===i);
      if(row?.kind==='book' && !row.stopping && row.name===entry.bookName &&
         (!row.id || entry.key==='book:'+row.id))return i;
    }
    function unique(name) {
      const matches=entries.filter(e=>name && e.bookName===name);
      return matches.length===1?matches[0]:undefined;
    }
    const draft=head.progress.draftWindow;
    if(lanes.gpuBook) {
      const candidates=entries.filter(e=>e.bookName===lanes.gpuBook && e.lane?.counts().n);
      if(candidates.length===1) {
        const entry=candidates[0];
        const {n,retries}=entry.lane.counts();
        tracks.gpu={position:position(entry),done:totals(entry)?.drafts,pending:n,retries};
      }
    } else if(draft?.bookName && !draft.waiting) {
      const entry=unique(draft.bookName);
      if(entry)tracks.gpu={position:position(entry)};
    }
    const entry=unique(lanes.reviewBook);
    if(lanes.review==='cutting' && entry)tracks.cut={position:position(entry)};
    if(lanes.review==='active' && entry && !lanes.paused) {
      const {stage,progress:p}=entry.describe();
      const pos=position(entry);
      if(stage==='planning')tracks.cut={position:pos,current:p.current,total:p.total};
      if(stage==='extracting' || stage==='planning') {
        tracks.alignment={position:pos,scanned:p.processed??(stage==='extracting'?p.current:0),
          total:stage==='extracting'?p.total:undefined,aligned:totals(entry)?.aligned};
      } else tracks.preparing={position:pos};
    }
    // This replaces the projected object only, including for other members.
    head.progress={...head.progress,lanes:{...lanes,tracks}};
  } catch {
    // Counters may be unavailable during an upgrade. Keep the original
    // queue readable and do not leak a database error into the response.
    head.progress={...head.progress,lanes:{...lanes,statsUnavailable:true}};
  }
  return view;
}
