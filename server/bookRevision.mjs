// Match the same proposed correction in its original review context. The
// ordinal and offset can change after splitting, and may also be reused by
// an unrelated candidate. Never use an old location as the sole identity.
function byContext(rows,edits) {
  const unique=new Map();
  for(const edit of edits) {
    const {index,offset,before,after}=edit;
    const text=rows[index]?.text;
    if(!text || !before || !Number.isSafeInteger(offset) || offset<0 ||
       text.slice(offset,offset+before.length)!==before) continue;
    const key=JSON.stringify([before,after,text.slice(Math.max(0,offset-56),offset),
      text.slice(offset+before.length,offset+before.length+56)]);
    unique.set(key,unique.has(key)?null:edit);
  }
  return unique;
}

export function remapReviews(previous,oldRows,rows,edits) {
  const old=byContext(oldRows,previous.edits||[]);
  const checked=new Map((previous.results||[]).map(r=>[r.id,r]));
  const results=[];
  for(const [key,next] of byContext(rows,edits)) {
    const prior=old.get(key);
    if(!prior || !next) continue;
    const record=checked.get(prior.id);
    if(!record || !['correct','keep','uncertain'].includes(record.decision) ||
       ['index','offset','before','after'].some(k=>record[k]!==prior[k])) continue;
    results.push({...record,id:next.id,index:next.index,offset:next.offset,
      reusedFrom:{boundaryHash:previous.boundaryHash,id:prior.id}});
  }
  return results;
}
