import assert from 'node:assert/strict';
import test from 'node:test';
import { splitRequirements, readAssignments, reviseDraftParts, planWritingBeats, alignNextDraft } from '../src/lib/chapterOutline.ts';
import {
  checkBeatOrder, applySceneChanges, applySceneInserts, patchParagraphs, patchChapter, readChapterIssues, reconcileChapter, unresolvedSceneIssues, reviewLines, indexedIssues,
} from '../src/lib/chapterReview.ts';
import { basicChapterMemory, usableLedger } from '../src/lib/writingMemory.ts';
import { rewriteSuite, trainingProbe } from '../src/lib/trainingProbe.ts';
import { rewriteParts, runChapter } from '../src/lib/chapterFlow.ts';
import { proseChars } from '../src/lib/proseQuality.ts';

const prompt='第二人称。下雨了，你打开旧伞。你碰见一位裁缝，他接过伞柄。停在你松手的一刻。';
const parts=splitRequirements(prompt);
const outline={shared:[1],beats:[{title:'出门',ids:[2,3]},{title:'遇见',ids:[4,5,6]}]};
const signal=new AbortController().signal;
const object=JSON.stringify;
const noop=()=>{};
const opts={promptText:prompt,beatCount:2,targetWords:2500,isShort:false};

test('partition the actual request, preserving quotations, numbers and punctuation', async ()=>{
  assert.deepEqual(splitRequirements('他说：“别急，先等等！”后来，账上多了1,300元。'),['他说：','“别急，先等等！”后来，','账上多了1,300元。']);
  const r=readAssignments(object(outline),parts,2,2500);
  assert.equal(r.shared,'第二人称。');
  assert.equal(r.beats[0].summary,'下雨了，你打开旧伞。');
  assert.equal(r.beats[1].endHook,'停在你松手的一刻。');
  assert.equal(readAssignments('{"beats":[]}',parts,2,2500),null);
  for(const ids of [[4,5],[4,4,5,6],[3,4,5,6],[4,6,5],[4,5,0],[4,5,7],[4.1,5,6],['4',5,6],[]]) {
    assert.throws(()=>readAssignments(object({...outline,beats:[outline.beats[0],{ids}]}),parts,2,2500));
  }
  const planned=await planWritingBeats(opts,async ()=>object(outline),signal);
  assert.equal(planned.assigned,true);
  assert.equal(planned.narrativePov,'第二人称');
  const free=await planWritingBeats(opts,async (m,t)=>t===.1?'{"beats":[]}':object({beats:[
    {summary:'出门以后只想到去店里找伞。'},{summary:'在店门口把手里的物件交给他。'}]}),signal);
  assert.equal(free.assigned,false);
  assert.equal(free.usedFallback,false);
  const ac=new AbortController();
  await assert.rejects(planWritingBeats(opts,async()=>{ac.abort();return '{}'},ac.signal),{name:'AbortError'});
});

test('an assigned early scene and its writer never receive the future stop or global ending',async()=>{
  let i=0,actual=0,stage=0;
  const r=await runChapter({
    target:2500,prompt,signal,multi:true,short:false,chapter:'',title:'',memory:'',previous:'',existing:'',style:'',
    async edit(msg,t){
      if(!stage && t===.1)return object(outline);
      if(t===.09)return '{"issues":[]}';
      if(t===.1)return object({state:'已完成本幕',issues:[]});
      if(stage===1)assert.doesNotMatch(JSON.stringify(msg),/松手|伞柄|裁缝/);
      if(t===.14)return object({changes:[]});
      return object({parts:stage===1?['你从架子上取下旧伞。','你将伞撑开。']:['你遇到裁缝。','你松开伞柄。']});
    },
    async write(m){
      if(stage===1)assert.doesNotMatch(JSON.stringify(m),/松手|伞柄|裁缝/);
      const n=Number(m[0].content.match(/当前段约 (\d+)/)[1]);
      const content=Array.from({length:n},()=>String.fromCodePoint(0x5400+i++)).join('');
      actual+=n;
      return {content,finishReason:'stop'};
    },
    progress(n){stage=n},publish:noop,
  });
  assert.equal(actual,2500);
  assert.equal(r.warnings.length,0);
  assert.match(r.trace,/按原细纲分幕/);
});

test('a plan correction cannot reorder or remove scenes, or inflate their budgets', async()=>{
  const original=readAssignments(object(outline),parts,2,2500).beats;
  const change={index:1,reason:'人物错置',summary:'雨停了。',endHook:'收伞。',mustNotReveal:'',targetChars:8888};
  for(const changes of [[change,change],[{...change,index:0}],[{...change,index:3}],[{...change,endHook:''}],[null]]){
    await assert.rejects(checkBeatOrder({prompt,pov:'第二人称',previous:'',memory:'',edit:async()=>object({changes})},original));
  }
  const r=await checkBeatOrder({prompt,pov:'第二人称',previous:'',memory:'',edit:async()=>object({changes:[change]})},original);
  assert.equal(r.beats[1],original[1]);
  assert.equal(r.beats[0].targetChars,original[0].targetChars);
  assert.equal(r.beats[0].endHook,'收伞。');
});

test('revise only a uniquely identified original span, without changing another paragraph',()=>{
  const p=['她推开门。她推开门。','她推开门。你关上窗。','门开着。'];
  const base={id:2,before:'她推开门。',after:'他关上门。'};
  const apply=(...changes)=>patchChapter(p,object({changes}));
  assert.equal(apply(base,{id:2,before:'你关上窗。',after:''}),'她推开门。她推开门。\n\n他关上门。\n\n门开着。');
  for(const diff of [{id:1},{id:0},{id:4},{id:'2'},{before:'没这行'},{after:'<think>推理'},{after:'她推开门。'},{after:'雨'.repeat(200)}]){
    assert.throws(()=>apply({...base,...diff}));
  }
  assert.throws(()=>apply(base,base));
  assert.throws(()=>applySceneChanges(p,'{"changes":[{"from":1,"to":3,"text":"甲"},{"from":3,"to":3,"text":"乙"}]}'));
  assert.equal(applySceneChanges(p,'{"changes":[{"from":1,"to":1,"text":""}]}'),p.slice(1).join('\n\n'));
  const added=applySceneInserts(p,object({inserts:[{after:1,text:'甲'.repeat(50)},{after:2,text:'乙'.repeat(85)}]}),{min:70,max:85});
  assert.ok(proseChars(added)>=70 && proseChars(added)<=85);
  assert.ok(added.includes('甲'.repeat(50))&&!added.includes('乙')&&added.endsWith(p[2]));
  const draft=Array.from({length:10},(_,i)=>('他看见'+i+'白色的房子，高高的树，水泥船，还有船夫和他的家人，几条小鱼。')).join('');
  const segments=rewriteParts(draft,1125);
  assert.equal(segments.length,2);
  assert.equal(segments.join(''),draft);
});

test('validate two separate quotes, and never feed superseded accusations to the next whole chapter review',async()=>{
  const text='她拿起雨伞。你转过身。\n\n她又拿起雨伞。';
  for (const i of [{quote:'根本没有出现',reason:'无依据'},{quote:'她拿起雨伞',second:'她拿起雨伞',reason:'同一处'},{quote:'她拿起雨伞'},'套话']) {
    assert.throws(()=>readChapterIssues(object({issues:[i]}),text));
  }
  const old='第 1 幕　旧的误判';
  const rv={text,signal,prompt:'第三人称写下雨',pov:'第三人称',memory:'',previous:'',drafts:[],range:{min:8,max:50},warnings:[old],progress:noop};
  let read=0;
  const out=await reconcileChapter({...rv,edit:async (m,t)=>{
    if(t===.09){
      assert.doesNotMatch(JSON.stringify(m),/旧的误判/);
      return object({issues:read++?[]:[{quote:'她拿起雨伞',second:'她又拿起雨伞',reason:'两次拿起同一物品'}]});
    }
    if(t===.08){
      assert.match(m[1].content,/旧的误判/);
      return object({verdicts:[{id:1,status:'clear',quote:'她把雨伞递给你',reason:'第二次是转交'}]});
    }
    return object({changes:[{id:2,before:'她又拿起雨伞。',after:'她把雨伞递给你。'}]});
  }});
  assert.equal(out.text,'她拿起雨伞。你转过身。\n\n她把雨伞递给你。');
  assert.match(out.trace.join(''),/旧的误判/);
  assert.equal(read,2);
  assert.deepEqual(out.issues,[]);
  const failed=await reconcileChapter({...rv,edit:async()=>'{bad'});
  assert.equal(failed.text,text);
  assert.ok(failed.issues.includes(old)&&failed.issues.some(s=>s.includes('未完成')));
  const ac=new AbortController();
  await assert.rejects(reconcileChapter({...rv,signal:ac.signal,edit:async()=>{ac.abort();return '{}'}}),{name:'AbortError'});
});

test('additional training prompts stay independent and use the same style request',()=>{
  const cfg={probeExtras:['【叙事人称】第二人称\n【待改写初稿】你拿起伞。','他摇响车铃。'],probeStyle:'现实主义',
    probeTarget:590,probeTail:'以前写的另一篇小说',samplePrompt:'主试写',probePov:'第一人称',probeSceneEnd:false};
  const suite=rewriteSuite(cfg);
  for (let i=0;i<2;i++){
    const r=trainingProbe({...cfg,probePov:'',probeTail:'',trainMethod:'sft_lora',probeMode:'rewrite',samplePrompt:cfg.probeExtras[i]},[],false);
    assert.deepEqual(suite.cases[i].messages,r.request.messages);
    assert.doesNotMatch(JSON.stringify(suite.cases[i]),/水库|隔离舱|另一篇|主试写/);
  }
  assert.throws(()=>rewriteSuite({probeExtras:['【待改写初稿】']}));
});

test('failed memory compilation cannot expose the newest dynamic state or a stale earlier summary',()=>{
  const novel={injectIntoPrompt:true,worldSetting:'山村',theme:'离别',roadmap:[{chapterNumber:2,goal:'走到河边'},{chapterNumber:4,goal:'四章未来'}],
    characterCards:[{name:'甲',coreTraits:'守信',currentState:'末章消息',relationships:'未来姻亲'},{name:'未来人物',createdByArchive:'4'}],
    foreshadowingItems:[{title:'终局线索'}]};
  const chapters=[{number:1,summary:'上章已发生',archiveState:'ready',archivedVersion:3,contentVersion:3},{number:2,summary:'当前章节'},
    {number:4,summary:'未来情节'},{number:1,archiveState:'review',summary:'待核'},{number:1,archivedVersion:1,contentVersion:2,summary:'过时'}];
  const s=basicChapterMemory(novel,chapters,2,2200);
  assert.match(s,/上章已发生/);
  assert.match(s,/走到河边/);
  assert.match(s,/守信/);
  assert.doesNotMatch(s,/末章|终局|姻亲|未来|待核|过时|当前/);
  assert.equal(usableLedger(chapters[1],2),false);
  assert.equal(basicChapterMemory({...novel,injectIntoPrompt:false},chapters,2,2200),'');
});


test('a clean whole read cannot silently resolve an earlier concern without valid evidence',async()=>{
  const text='人群向两边散开。售货员关掉了柜台后的收音机。';
  const warnings=['重复关机','搭话对象不对'];
  const ok={id:1,quote:'人群向两边散开',reason:'此前没有关机动作',status:'clear'};
  const check=(...verdicts)=>unresolvedSceneIssues(object({verdicts}),text,warnings);
  assert.deepEqual(check(ok),[warnings[1]]);
  assert.deepEqual(check({...ok,status:'review'}),warnings);
  assert.deepEqual(check(ok,ok),warnings);
  assert.deepEqual(check({...ok,reason:''},{...ok,id:2,quote:'不在正文里的引文'}),warnings);
  assert.throws(()=>check({...ok,id:5}));
  const res=await reconcileChapter({text,warnings,range:{min:15,max:50},signal,previous:'',prompt:'',memory:'',pov:'第三人称',
    drafts:[],progress:noop,edit:async(_,t)=>t===.09?'{"issues":[]}':'not JSON'});
  for(const w of warnings)assert.ok(res.issues.includes(w));
  assert.equal(res.text,text);
});


test('reserve a short closing moment for its own final segment only when the author marks it as the ending',async()=>{
  const assigned={shared:[1],beats:[{ids:[2]},{ids:[3]},{ids:[4]},{ids:[5]}]};
  const first=['第三人称。','一个理发师推门进店。','他把收音机移到了架子上。','小徒弟找到了藏在后面的退工信。'];
  const stop=readAssignments(object(assigned),[...first,'停在他打开信封的一刻。'],4,4500);
  const normal=readAssignments(object(assigned),[...first,'他看完信去找师傅。'],4,4500);
  const {remainingBudget}=await import('../src/lib/chapterFlow.ts');
  assert.ok(remainingBudget(stop.beats,3,4500,2800)<600);
  assert.ok(remainingBudget(normal.beats,3,4500,2800)>1100);
  const tail='他走到外面。停在他松开手，信纸落地。不要写旁人的反应。';
  const full=readAssignments(object(assigned),[...first,tail],4,4500);
  assert.equal(full.beats[3].summary,tail);
  assert.equal(full.beats[3].endHook,'停在他松开手，信纸落地。');
  assert.ok(remainingBudget(full.beats,3,4500,2800)<600);
  const deny=readAssignments(object(assigned),[...first,'收在车门合上的一刻，不要写此后的事。'],4,4500);
  assert.equal(deny.beats[3].endHook,'收在车门合上的一刻');
  const ordinary=readAssignments(object(assigned),[...first,'车停在树下。司机推开门。'],4,4500);
  assert.ok(remainingBudget(ordinary.beats,3,4500,2800)>1100);
});


test('outline corrections change only the identified segment and cannot copy a different one',()=>{
  const d=['我独自进了店。','他打开折伞。'];
  const fix={id:2,reason:'动作主体不对',draft:'我打开折伞。'};
  assert.deepEqual(reviseDraftParts(d,object({changes:[fix]})),[d[0],fix.draft]);
  assert.deepEqual(reviseDraftParts(d,object({changes:[]})),d);
  for(const changes of [[fix,fix],[{...fix,id:3}],[{...fix,draft:d[0]}],[{...fix,draft:''}],[{...fix,draft:'长'.repeat(300)}]])
    assert.throws(()=>reviseDraftParts(d,object({changes})));
  assert.equal(d[1],'他打开折伞。');
});
test('bounded paragraph repairs can remove a repeated passage but cannot replace the chapter',()=>{
  const p=['雨下了一夜。','他把伞合上。','他再次把伞合了起来。','原有叙述。'.repeat(120)];
  assert.equal(patchParagraphs(p,object({changes:[{from:3,to:3,text:''}]})),[p[0],p[1],p[3]].join('\n\n'));
  for (const c of [{from:4,to:4,text:''},{from:0,to:2,text:''},{from:1,to:1,text:p[0]},{from:1,to:1,text:'太长'.repeat(170)}])
    assert.throws(()=>patchParagraphs(p,object({changes:[c]})));
});


test('malformed review anchors can be retried using distinct sentence positions in this revision only',async()=>{
  const text='“我去找她。”他笑了。\n\n钟声响起来。';
  const lines=reviewLines(text);
  assert.deepEqual(lines,['“我去找她。”','他笑了。','钟声响起来。']);
  const judgment=(at,other)=>object({issues:[{at,other,reason:'矛盾'}]});
  for(const p of [[1,1],[1,4],[-1,2],[1.5,0],['1',2],[1,'2']])
    assert.throws(()=>indexedIssues(judgment(...p),lines));
  assert.match(indexedIssues(judgment(1,3),lines)[0],/我去找她.*钟声/);
  let n=0;
  const r=await reconcileChapter({text,prompt:'叙述。',signal,pov:'第三人称',memory:'',previous:'',range:{min:1,max:45},drafts:[],warnings:[],progress:noop,
    edit:async m=>++n===1?object({issues:[{quote:'没有这句话',reason:'错字'}]}):
      m[1].content.includes('[3] 钟声响起来。')?'{"issues":[]}':'bad'});
  assert.equal(n,2);assert.deepEqual(r.issues,[]);
});


test('resolve a confirmed scene concern before accepting a clean full read',async()=>{
  const first='女孩把车票交给售票员。\n\n她又把车票交给售票员。';
  let revisions=0,confirmations=0;
  const res=await reconcileChapter({text:first,prompt:'第三人称。',signal,pov:'第三人称',memory:'',previous:'',
    range:{min:15,max:44},drafts:[],warnings:['第 2 幕　交票动作重演'],progress:noop,
    edit:async (m,t)=>{
      if(t===.09)return '{"issues":[]}';
      if(t===.08){
        confirmations++;
        return object({verdicts:[{id:1,status:revisions?'clear':'review',quote:revisions?'她退到一旁':'又把车票交给',reason:'核实交票时序'}]});
      }
      revisions++;
      return object({changes:[{id:2,before:'她又把车票交给售票员。',after:'她退到一旁，等他检票。'}]});
    }});
  assert.equal(revisions,1);assert.equal(confirmations,2);
  assert.equal(res.text,'女孩把车票交给售票员。\n\n她退到一旁，等他检票。');
  assert.deepEqual(res.issues,[]);
});

test('a disputed addition is dropped separately and the retained revision must pass a new check',async()=>{
  const first='他站在门廊下。\n\n手里只拿着一把长伞。\n\n篱笆后传来响声。';
  let checks=0;
  const res=await reconcileChapter({text:first,signal,prompt:'写一段。',pov:'第三人称',memory:'',previous:'',
    range:{min:40,max:81},drafts:[],warnings:[],progress:noop,edit:async(m,t)=>{
      if(t===.09) {
        checks++;
        return object({issues:m[1].content.includes('他握紧背包')?[{quote:'他握紧背包',reason:'多出一个物件'}]:[]});
      }
      return object({inserts:[{after:1,text:'他握紧背包。'},{after:2,text:'伞骨上的雨水顺着铜环一路滑到木柄，在他的手背上停住。'}]});
    }});
  assert.equal(checks,3);assert.deepEqual(res.issues,[]);
  assert.doesNotMatch(res.text,/背包/);assert.match(res.text,/伞骨/);
  assert.ok(res.text.endsWith('篱笆后传来响声。'));
});

test('a new full read cannot hide a previous scene concern or clear a conflict with one quote',async()=>{
  const text='商店门口只剩下一把旧伞。\n\n等送货车走后，店员又放出两把新伞。';
  const warning='第 1 幕　收货人不明';
  const paired='“只剩下一把旧伞”与“又放出两把新伞”　数量矛盾';
  const ok={id:2,status:'clear',quote:'只剩下一把旧伞',second:'店员又放出两把新伞',reason:'后来有新货送到'};
  const resolve=(second)=>unresolvedSceneIssues(object({verdicts:[{...ok,second}]}),text,[warning,paired]);
  assert.deepEqual(resolve(ok.second),[warning]);
  for (const b of [undefined,'','商店门口又多了','剩下一把旧伞','只剩下一把旧伞'])
    assert.deepEqual(resolve(b),[warning,paired]);
  let checks=0;
  const res=await reconcileChapter({text,warnings:[warning],range:{min:10,max:100},signal,previous:'',prompt:'',memory:'',pov:'第三人称',
    drafts:[],progress:noop,edit:async(m,t)=>{
      if(t===.09) return object({issues:[{quote:'只剩下一把旧伞',second:'又放出两把新伞',reason:'数量矛盾'}]});
      if(t===.08){checks++;return object({verdicts:[ok]});}
      return object({changes:[]});
    }});
  assert.equal(checks,1);assert.equal(res.text,text);assert.deepEqual(res.issues,[warning]);
});

test('a small deficit needs only local detail and the original ending is retained',async()=>{
  const text='天刚亮，客栈里还很安静。\n\n她推开窗。';
  const min=proseChars(text)+4;
  const requests=[];
  const r=await reconcileChapter({text,warnings:[],range:{min,max:min+1000},signal,previous:'',prompt:'',memory:'',pov:'第三人称',
    drafts:[],progress:noop,edit:async(m,t)=>{
      if (t===.09) return '{"issues":[]}';
      requests.push(m[1].content);
      return object({inserts:[{after:1,text:'窗纸微明。'}]});
    }});
  assert.equal(requests.length,1);
  assert.match(requests[0],/补写5 字/u);
  assert.ok(r.text.endsWith('她推开窗。'));
  assert.equal(proseChars(r.text),min+1);
});

test('the next outline needs unique prose evidence and may neither lose nor invent quantities',()=>{
  const old='工人取出一把扳手，把水表读数抄到纸上，再次核实刻度，记录相差12毫米。';
  const written='他从工具箱里拿出扳手，蹲在水表旁边，拧开了生锈的盖子。';
  const draft='工人蹲在水表边，抄下水表读数，核实刻度，记录相差12毫米。';
  const change=(c={})=>object({changes:[{id:1,reason:'已经取出工具',quote:'他从工具箱里拿出扳手',draft,...c}]});
  assert.equal(alignNextDraft(old,written,'{"changes":[]}'),old);
  assert.equal(alignNextDraft(old,written,change()),draft);
  for (const c of [{id:0},{id:2},{quote:'他在水箱边拿到了工具'},{draft:draft.replace('12','32')},
    {draft:draft+'过了39分钟，他才离开。'},{draft:draft.replace('12毫米','一小截')},{reason:''}])
    assert.throws(()=>alignNextDraft(old,written,change(c)));
  assert.throws(()=>alignNextDraft(old,written+written,change()));
});
