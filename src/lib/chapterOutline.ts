import {inspectProse,missingQuantities} from './proseQuality.ts';
import { buildBeatPlannerMessages, parseScenePlan, inferNarrativePovFromText, narrativeRule } from './writingFlow.ts';
import type { ChatMsg, SceneBeat } from './writingFlow.ts';

// Preserve the author's wording. The planner assigns each clause exactly once
// so an early scene need not see the ending of the story. Quoted dialogue,
// bracketed instructions and thousands separators are kept together.
export function splitRequirements(prompt: string) {
  const parts: string[] = [], stack: string[] = [];
  const pairs: Record<string,string> = {'“':'”','‘':'’','「':'」','『':'』','（':'）','【':'】','(' : ')','"':'"'};
  let start=0;
  for (let i=0;i<prompt.length;i++) {
    const c=prompt[i];
    if (stack.length && c===stack.at(-1)) stack.pop();
    else if (pairs[c]) stack.push(pairs[c]);
    if (stack.length || !/[，。！？；：,;!?\n]/u.test(c)) continue;
    if (c===',' && /\d/.test(prompt[i-1]) && /\d/.test(prompt[i+1])) continue;
    const part = prompt.slice(start,i+1).trim();
    if (part) parts.push(part);
    start=i+1;
  }
  const end=prompt.slice(start).trim();
  if (end) parts.push(end);
  return parts;
}

export function assignRequirements(parts:string[], count:number): ChatMsg[] {
  return [
    {role:'system',content:[
      '你负责将一章小说的原始细纲分配给连续写作的不同写手。每位写手只看到本幕的原文、全程约束和已经写过的正文。只分配编号和推导各幕的限制，不续编。',
      '把每项只用一次。shared 只放适用于全章的文体、人称、设定、禁忌或持续状态，例如行动限制、交流方式。秘密的具体内容不能作为全程设定提前交给未得知它的人。作者写明当前动作的动机、条件或结果必须和该动作同幕。',
      '把具体事件按作者顺序分给各幕。关联的动作和宾语、承接上句的代词、因果条件、发现和当场推断不要生拆。不要把一个决定和执行当成两次事件。结尾动作和指定停笔放在末幕，该幕还要包含至少一个此前尚未发生的事件。各幕尽量均衡，最短的收尾不单独成幕。每幕必须有实际行动，不能只有一条禁区、人物不知情等限制条件。可将最后一幕前的长事件分开。',
      '逐个核实人名和动作的主语。后面才第一次告知的消息，在此前所有幕的 limit 里写明具体谁还不知道。后面才到场、离场、查到、拿走的事也按此处理。limit 只写进入本幕前的状态，注明此刻谁还不能获知什么，不要写本幕后续动作、秘密细节或结局。把身体、语言、行动限制只约束在原来的一个人身上，注明主语，不能套在别人身上。不得假定题外经历、性别、物件或关系。',
      '只返回 JSON {"shared":[全程约束的编号],"beats":[{"ids":[本幕原句编号],"title":"本幕简短标题","limit":"本幕开始时尚不知情的人、尚未发生的事和个人限制，60字内，无则留空"}]}。所有编号为数字。若是宽泛命题、没有足够事件、要求非线性安排，或无法按原文顺序分配，返回 {"beats":[]} 交给自由规划。',
    ].join('\n')},
    {role:'user',content:'分成 '+count+' 幕。下列 '+parts.length+' 项编号均须且只能出现一次。\n'+
      parts.map((s,i)=>'['+(i+1)+'] '+s).join('\n')},
  ];
}

// The requested stop can span commas and be followed by a prohibition.
// Preserve that prohibition in the scene brief, without turning it into an action.
export function stopInstruction(summary:string) {
  const clauses=splitRequirements(summary);
  const start=clauses.findIndex(s=>/^(?:(?:本章|最后|结尾|故事|请|正文|必须|严格|就|只))*?(?:停在|止于|收在|结束于|停笔于|停到|写到.+为止|到.+为止)/u.test(s));
  if(start<0)return '';
  let end=start+1;
  while(end<clauses.length && !/[。！？；;!?]$/u.test(clauses[end-1]) &&
    !/^(?:不要|不许|不得|禁止|勿|别再|无需|不能)/u.test(clauses[end])) end++;
  return clauses.slice(start,end).join('').replace(/[，,；;]$/u,'');
}

export function readAssignments(raw: string, parts:string[], count:number, target:number) {
  const {shared,beats} = JSON.parse(raw.slice(raw.indexOf('{'),raw.lastIndexOf('}')+1));
  if (!Array.isArray(beats) || beats.length<count || beats.length>count+1 || !Array.isArray(shared)) return null;
  const seen = new Set<number>();
  let prior = 0;
  const take = (ids: number[], ordered: boolean) => {
    if (!Array.isArray(ids) || (ordered && !ids.length)) throw new Error('分幕没有对应的作者原句');
    return ids.map(i=>{
      if (!Number.isInteger(i) || i<1 || i>parts.length || seen.has(i) || (ordered && i<=prior)) {
        throw new Error('分幕原句编号有重复、错序或越界');
      }
      seen.add(i);
      if (ordered) prior=i;
      return parts[i-1];
    }).join('');
  };
  const constraints = take(shared,false);
  const assigned: SceneBeat[] = beats.map(({ids,title,limit},i)=>{
    const summary = take(ids,true);
    return {index:i+1,title:typeof title==='string' && title.trim()?title.trim().slice(0,36):'场景 '+(i+1),
      summary,targetChars:Math.round(target/count),
      mustNotReveal:'', opening:typeof limit==='string' ? limit.trim().slice(0,180) : '',
      endHook:parts[ids.at(-1)-1]};
  });
  if (seen.size!==parts.length) throw new Error('分幕漏掉了作者原句');
  // A natural entrance or closing gesture may get its own extra beat. Fold
  // the shortest adjacent pair together, keeping the original order, the
  // entrance conditions of the first beat and the actual exit of the second.
  if (assigned.length>count) {
    const weight=assigned.slice(1).map((b,i)=>b.summary.length+assigned[i].summary.length);
    const k=weight.indexOf(Math.min(...weight));
    const first=assigned[k],last=assigned[k+1];
    assigned.splice(k,2,{...first, title:[first.title,last.title].join(' · ').slice(0,40),
      summary:first.summary+last.summary,endHook:last.endHook});
    assigned.forEach((b,i)=>{b.index=i+1});
  }
  // Allocate less space to a brief closing gesture than to a scene with
  // several causally related events. Leave room for setting and dialogue.
  const mean = assigned.reduce((sum,b)=>sum+b.summary.length,0) / count;
  for (const b of assigned) {
    const weight = Math.max(0.6,Math.min(1.35,Math.sqrt(b.summary.length/mean)));
    b.targetChars = Math.round(b.targetChars*weight);
  }
  const last=assigned.at(-1)!;
  const stop=stopInstruction(last.summary);
  if(stop)last.endHook=stop;
  // A short explicit stop instruction is a moment, not another full scene.
  // Reserve one block for it, distributing the remaining space upstream.
  if (stop && last.summary.indexOf(stop)+stop.length<=54 && (last.summary.indexOf(stop)<=10 || count>=3)) {
    const simple=last.summary.indexOf(stop)<=10;
    last.targetChars=Math.min(last.targetChars,Math.floor(target/count*(simple?0.45:0.5)));
  }
  return {shared:constraints,beats:assigned};
}

// The draft drives every writer segment. Correct swapped actors or an
// event repeated in two instructions before they become two pages of prose.
export function reviseDraftParts(parts: string[], raw:string) {
  const {changes}=JSON.parse(raw.slice(raw.indexOf('{'),raw.lastIndexOf('}')+1));
  if (!Array.isArray(changes)) throw new Error('提纲核对缺少修订列表');
  const result=parts.slice(), ids=new Set<number>();
  for(const c of changes) {
    if (!Number.isInteger(c?.id) || c.id<1 || c.id>parts.length || ids.has(c.id) ||
        typeof c.reason!=='string' || !c.reason.trim() || typeof c.draft!=='string' || !c.draft.trim() ||
        c.draft.trim().length>Math.max(240,parts[c.id-1].length*1.2)) throw new Error('提纲校订编号、理由或长度无效');
    result[c.id-1]=c.draft.trim();
    ids.add(c.id);
  }
  if(new Set(result).size!==result.length) throw new Error('校订后存在完全相同的事件段');
  return result;
}

export async function planWritingBeats(
  opts: Parameters<typeof buildBeatPlannerMessages>[0],
  edit: (messages:ChatMsg[], temperature:number, maxTokens:number)=>Promise<string>,
  signal: AbortSignal,
  previous='',
) {
  const {promptText, beatCount, targetWords}=opts;
  const parts=splitRequirements(promptText);
  const explicit = /第[一二三]人称/.test(promptText);
  const pov=inferNarrativePovFromText(explicit ? promptText : previous || promptText);
  signal.throwIfAborted();
  if (parts.length >= beatCount+2 && parts.length<=160) {
    try {
      const raw=await edit(assignRequirements(parts,beatCount),0.1,Math.min(3000,500+parts.length*10+beatCount*160));
      signal.throwIfAborted();
      const assigned=readAssignments(raw,parts,beatCount,targetWords);
      if (assigned) return {...assigned,narrativePov:pov,usedFallback:false,assigned:true};
    } catch {
      // Invalid assignments are never used as a partial outline.
      signal.throwIfAborted();
    }
  }
  const messages=buildBeatPlannerMessages(opts);
  if (explicit || previous) messages[0].content+='\n'+narrativeRule(pov);
  const raw=await edit(messages,0.2,Math.min(4096,800+beatCount*550));
  signal.throwIfAborted();
  const plan=parseScenePlan(raw,promptText,beatCount,targetWords);
  return {...plan,shared:'',assigned:false,narrativePov:explicit || previous ? pov : inferNarrativePovFromText(plan.narrativePov)};
}

// Support a changed starting state using a real passage from the immediately
// preceding prose. Never erase a whole action or import a new numeric fact.
export function alignNextDraft(draft:string, written:string, raw:string) {
  const answer=JSON.parse(raw.slice(raw.indexOf('{'),raw.lastIndexOf('}')+1));
  if (!Array.isArray(answer?.changes)||answer.changes.length>1) throw Error('衔接复核没有返回单段修订');
  if (!answer.changes.length) return draft;
  const evidence=answer.changes[0]?.quote?.trim();
  if (typeof evidence!=='string'||evidence.length<6 || evidence.length>60 ||
      !written.includes(evidence) || written.indexOf(evidence)!==written.lastIndexOf(evidence)) throw Error('衔接复核缺少能定位的前文');
  const [candidate]=reviseDraftParts([draft],raw);
  if (candidate.length<Math.min(25,draft.length) || missingQuantities(draft,candidate).length ||
      missingQuantities(candidate,written+'\n'+draft).length || inspectProse('',candidate,written).loop ||
      /<\|im_|<\/?think>|【(?:上一段|叙事人称|待文风)/u.test(candidate)) throw Error('衔接修订复述前文或改变了段落约束');
  return candidate;
}
