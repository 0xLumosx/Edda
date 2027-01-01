import { useLayoutEffect, useMemo, useRef, useState } from 'react';
import { ArrowRight, MagnifyingGlass } from '@phosphor-icons/react';
import { reviewAlerts, type Location, type ReviewItem } from '../lib/reviewLocations';
import { probeContext } from '../lib/trainingProbe';

export function focusReview(node:HTMLElement|null, block:ScrollLogicalPosition='start') {
  node?.focus({preventScroll:true});
  node?.scrollIntoView({block,inline:'nearest'});
}

export function useReviewJump(text:string, scope:string) {
  const [selection,select] = useState<{spot:Location; text:string; scope:string}|null>(null);
  const mark = useRef<HTMLElement>(null);
  const current = selection?.text===text && selection.scope===scope ? selection : null;
  // Only a deliberate click moves the reader. Log updates and streaming never do.
  useLayoutEffect(()=>{
    if (current) focusReview(mark.current,'center');
    else if (selection) select(null);
  },[current,selection]);
  function highlight(value:string, start=0) {
    const spot = current?.spot;
    if (!spot || spot.end<=start || spot.start>=start+value.length) return value;
    const a = Math.max(0,spot.start-start), b = spot.end-start;
    const first = spot.start>=start;
    return <>{value.slice(0,a)}<mark className="review-mark" tabIndex={first?-1:undefined}
      ref={first?mark:undefined}>{value.slice(a,b)}</mark>{value.slice(b)}</>;
  }
  return {
    current:current?.spot, highlight, jump:(spot:Location)=>select({spot,text,scope}),
    clear:()=>select(null),
  };
}

export function ReviewList({items,review}:{items:ReviewItem[];review:ReturnType<typeof useReviewJump>}) {
  return <div className="review-list">
    <div className="review-head">
      <MagnifyingGlass size={15} aria-hidden="true"/>待复核 · {items.length} 项
      {review.current && <button className="link-btn" type="button" onClick={review.clear}>取消高亮</button>}
    </div>
    <ol>
      {items.map(({reason,locations,hint},i)=><li key={i}>
        <span>{reason}</span>
        {locations.length>0 && <LocationLinks review={review} locations={locations}/>}
        {hint && <small>{hint}</small>}
      </li>)}
    </ol>
  </div>;
}

function LocationLinks({review,locations}:{review:ReturnType<typeof useReviewJump>;locations:Location[]}) {
  const [expanded,expand] = useState(false);
  return <div className="review-links">
    {(expanded?locations:locations.slice(0,6)).map(spot=><button type="button" key={spot.start}
      onClick={()=>review.jump(spot)} aria-pressed={review.current?.start===spot.start && review.current.end===spot.end}>
      {spot.label}<ArrowRight size={13} aria-hidden="true"/>
    </button>)}
    {locations.length>6 && <button type="button" aria-expanded={expanded} onClick={()=>expand(!expanded)}>
      {expanded?'收起':'另外 '+(locations.length-6)+' 处'}
    </button>}
  </div>;
}

export function ProbeResult({prompt,output,alerts,overlap}:{prompt:string;output:string;alerts:string[];overlap:string}) {
  const review = useReviewJump(output,prompt);
  const items = useMemo(()=>{
    if (!alerts.length) return [];
    const {draft,prev} = probeContext(prompt);
    return reviewAlerts(output,alerts,draft,prev);
  },[output,prompt,alerts]);
  return <>
    {items.length>0 && <ReviewList items={items} review={review}/>}
    <details className="probe-preview"><summary>本篇题干与重合片段</summary><pre>{prompt}</pre>
      {overlap && <p>最长连续重合　{overlap}</p>}
    </details>
    <div className="sample-item-prose">{review.highlight(output)}</div>
  </>;
}
