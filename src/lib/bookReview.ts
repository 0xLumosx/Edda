export type Choice = 'skip' | 'keep' | 'correct';
export interface BookSuggestion {
  id: string;
  index: number;
  offset: number;
  before: string;
  after: string;
  reason: string;
  context: string;
  start: number;
  end: number;
  size: number;
  score?: number;
}
export type Decisions = Record<string,Choice>;

export function reviewSummary(edits: BookSuggestion[], choices: Decisions, total: number) {
  const skipped = new Map<string,BookSuggestion>();
  let corrections = 0;
  for (const e of edits) {
    if (choices[e.id] === 'skip') skipped.set(e.index+'-'+e.start,e);
  }
  for (const e of edits) {
    if (!skipped.has(e.index+'-'+e.start) && choices[e.id] === 'correct') corrections++;
  }
  const excluded = [...skipped.values()].map(({index,start,end,size})=>({index,start,end,size}));
  const removed = excluded.reduce((sum,e)=>sum+e.size,0);
  return {excluded, removed, corrections, retained:total-removed};
}


export interface BookOptions {
  targetModel:string;
  cutoffLen:number;
  minQualityScore:number;
  mixGeneralReplay:boolean;
  styleHint:string;
  bookTheme:string;
  provider:'editor_api'|'worker';
}
export interface BookBoundary {
  name:string;
  line:number;
  heading:boolean;
  reason:string;
  first:string;
  last:string;
  duplicate:boolean;
  chars:number;
}

export interface BookRendering {
  id:string;
  count:number;
  maxTokens:number;
  replay:number;
  cutoffLen:number;
  targetModel:string;
  templateVersion:number;
}

export interface BookJob {
  bounds?:BookBoundary[];
  boundaryHash?:string;
  paragraphCount?:number;
  hasArchive?:boolean;
  workCount?:number;
  shortWorks?:string[];
  trainable?:number;
  sceneEstimate?:{batches:number;chars:number};
  sceneVersion?:number;
  renderings?:BookRendering[];
  group?:{plan:string;works:{name:string;key:string;split:'train'|'validation'|'test'}[]};
  id:string;
  name:string;
  filename:string;
  status:'scanning'|'ready'|'reviewing'|'reviewed'|'planning'|'extracting'|'done'|'paused'|'failed'|'excluded';
  channel?:{model:string;canonical?:string;host:string;version:string};
  sha256:string;
  params?:BookOptions;
  progress:{current:number;total:number};
  chunks?:number;
  chars?:number;
  cleaning?:{removedChars:number};
  device?:string;
  candidates:number;
  reviewed:number;
  batches?:number;
  contextChars?:number;
  worstCase?:{sentences:number;removed:number};
  error?:string;
  summary?:{excludedCount:number;corrections:number;retained:number;removed:number};
  cptOnly?:number;
  heldSceneCount?:number;
  synthStats?:{totalProcessed:number;keptNovelSamples:number;skippedFailed:number;skippedLowQuality:number;
    maxTokens:number;overBudget:number;mixedReplayCount:number;reused:number;splitCount?:number;refusedCuts?:number;
    positions?:Record<string,number>;review?:{apiCalls:number;cached:number};
    failures?:{index:number;reason:string}[]};
  cptId?:string;
  sftId?:string;
  cptCount?:number;
  sftCount?:number;
}
