import test from 'node:test';
import assert from 'node:assert/strict';
import {inspectProse} from '../src/lib/proseQuality.ts';
import {writeSegment, RejectedProseError} from '../src/lib/proseGuard.ts';
import {styleRewriteRequest} from '../src/lib/writingFlow.ts';

const tail = '工厂只剩下一个值班员，门口墙上的电子钟坏了很久。';
const draft = '工程师独自去检查车间，灯光经过窗户落在斜面上，他看到裂缝，会错了意。看到灯罩才知道出了什么事，放下申请表。';
const clean = '工程师揭去防尘布，先看到一道细细的黑线。他把检修灯挪开，黑线跟着跑了。灯罩上少了一小块玻璃。他松开手，报废单飘到了地上。';
const loop = '“三号车间，我是四号车间，听到请回答。”\n对讲机里又是一阵电流声，然后是赵真自己的声音。'.repeat(4);
const windowLoop = '“不可能。”工程师把数据窗口关掉，把所有窗口都关掉，只留一个空空的屏幕。\n“不可能。”工程师把空空的屏幕关掉，把所有窗口都关掉，只留一个空空的屏幕。';
const messages=styleRewriteRequest({plainDraft:draft,prevStyledTail:tail,targetChars:60,sceneEnd:true}).messages;

test('detect near duplicate dialogue, similar lines and alternating exchanges without inheriting an old issue',()=>{
  for (const s of [loop,windowLoop, '“你一定得先把低温实验室的那把钥匙拿给我。”他说。“你一定要先把低温实验室的那把钥匙拿给我。”',
    '他伸手摸了摸自己的耳朵，慢慢收回手。他伸手摸了摸自己的下巴，慢慢收回手。她伸手摸了摸自己的眼睛，慢慢收回手。']) {
    assert.ok(inspectProse('',s).loop,s);
  }
  assert.equal(inspectProse('',clean,loop).loop,false);
  assert.equal(inspectProse('','“谁？”他关了灯。“谁？”楼下的人走远了。').loop,false);
  assert.equal(inspectProse('','“冰河期”是他最早读到的词。他上学前就从书上剪下那一页，贴在自家院子的围墙上。后来他又写下“冰河期”。').loop,false);
  assert.ok(inspectProse('','“目前没有任何依据推翻这个结论。”','他坚持说：“目前没有任何依据推翻这个结论。”').loop);
});

test('never accept a loop on stop or length, or copy the draft, even on a retry',async()=>{
  for(const reason of ['stop','length','incomplete']){
    const seen=[],rejected=[],provisional=[];
    const {completion,attempts}=await writeSegment({messages,target:60,signal:new AbortController().signal,previous:tail,draft,
      request:async(m,delta)=>{
        seen.push(m);
        const content=[loop,draft,tail+'\n'+clean][seen.length-1];
        delta(content);
        return {content,finishReason:seen.length===1?reason:'stop'};
      },rejected:x=>rejected.push(x),preview:t=>provisional.push(t)});
    assert.equal(attempts,3);
    assert.equal(completion.content,clean);
    assert.equal(rejected.length,2);
    assert.ok(!provisional.includes(loop)&&!provisional.includes(draft));
    assert.equal(seen[0],messages);
    assert.equal(seen[1][1].content,messages[1].content);
    assert.ok(!JSON.stringify(seen[2]).includes('三号车间'));
  }
});

test('three rejected outputs fail explicitly, abort never starts a retry',async()=>{
  for (const abort of [true,false]) {
    const ac=new AbortController();
    let n=0;
    await assert.rejects(writeSegment({messages,target:60,previous:tail,signal:ac.signal,
      request: async()=>{n++;if(abort)ac.abort();return {content:loop,finishReason:'stop'};}}),
      abort?{name:'AbortError'}:RejectedProseError);
    assert.equal(n,abort?1:3);
  }
});

test('only strip an exact seam and never hide a non-contiguous copy',async()=>{
  const s=Array.from({length:155},(_,i)=>String.fromCharCode(0x4e00+i)).join('')+'。';
  const prev='夜很冷。'+s;
  const candidates=['路上没有人。'+s+clean,s+clean];
  const r=await writeSegment({messages,target:60,previous:prev,signal:new AbortController().signal,
    request:async()=>({content:candidates.shift(),finishReason:'stop'})});
  assert.equal(r.attempts,2);
  assert.equal(r.completion.content,clean);
});


import {applySceneInserts,chapterRange,runChapter} from '../src/lib/chapterFlow.ts';
import {buildLogicDraftMessages, narrativeRule} from '../src/lib/writingFlow.ts';

test('two-stage repair is checked against the original, condensed outline, previous text, and formatting', async()=>{
  for (const replacement of [draft,loop,tail,clean,'【第1幕】'+clean, '### 修改说明\n'+clean]) {
    const ac = new AbortController();
    let calls=0,repairs=0;
    const candidate = writeSegment({
      messages,previous:tail,draft,target:60,signal:ac.signal,
      request: async()=>{calls++;return {content:draft,finishReason:'stop'};},
      redraft: async()=>({messages,draft:'工程师关闭三号车间。'}),
      repair: async(s,reason)=>{
        assert.equal(s,draft);
        assert.match(reason,/照搬/);
        repairs++;
        return replacement;
      },
    });
    if (replacement===clean) {
      const result=await candidate;
      assert.equal(result.completion.content,clean);
      assert.equal(result.repaired,true);
    } else await assert.rejects(candidate);
    assert.equal(calls,3);assert.equal(repairs,1);
  }
  await assert.rejects(writeSegment({messages,previous:'',target:60,draft,signal:new AbortController().signal,
    request:async()=>({content:draft,finishReason:'stop'}),
    redraft:async()=>({messages,draft:clean}),repair:async()=>clean,
  }), /照搬简化提纲/);
  const ac = new AbortController();
  await assert.rejects(writeSegment({messages,previous:'',target:60,draft,signal:ac.signal,
    request:async()=>({content:draft,finishReason:'stop'}),
    repair:async()=>{ac.abort();return clean;},
  }),{name:'AbortError'});
});

test('scene expansion never changes the last event, repeats an anchor, or accepts markup',()=>{
  const paragraphs=['翻开书。','合上书。','转身。'];
  const expand=(...inserts)=>applySceneInserts(paragraphs,JSON.stringify({inserts}));
  assert.equal(expand({after:1,text:'里面有张旧票。'}),'翻开书。\n\n里面有张旧票。\n\n合上书。\n\n转身。');
  for(const after of [0,1.5,3,10,'1']) assert.throws(()=>expand({after,text:clean}));
  assert.throws(()=>expand({after:1,text:clean},{after:1,text:clean}));
  assert.throws(()=>expand({after:1,text:'<think>好'}));
  assert.deepEqual(chapterRange(5200,'希望写 4700 至 5800 字'),{min:4700,max:5800});
  assert.deepEqual(chapterRange(3800,'内存大约 3000-6000 字节'),{min:3420,max:4180});
  assert.deepEqual(chapterRange(1450,'写１２００～１５００个汉字'),{min:1200,max:1500});
});

test('a named or unnamed narrator keeps the same point of view through planning and rewriting',async()=>{
  for(const [pov,instruction] of [['第一人称','我去买报。'],['第一人称','我叫小于，去买报。'],['第二人称','你去买报。'],['第三人称','读者去买报。']]) {
    const prompt=pov+'。'+instruction;
    assert.ok(buildLogicDraftMessages({userPrompt:prompt,targetWords:450,mode:'write',compiledMemoryText:'',isShort:false})[0].content.includes(narrativeRule(pov)));
    let i=0;
    const job={signal:new AbortController().signal,multi:true,short:false,title:'',chapter:'',previous:'',existing:'',
      prompt,memory:'',style:'',target:2600,
      async edit(m,t) {
        assert.ok(m[0].content.includes(narrativeRule(pov)));
        if(t===.12) return '{"changes":[]}';
        if(t===.09) return '{"issues":[],"resolved":[]}';
        if(t===.2) return JSON.stringify({narrativePov:'第三人称',beats:Array.from({length:3},()=>({summary:'清晨，买报的人拐进一条小巷。'}))});
        if(t===.1) return '{"state":"已到街口","issues":[]}';
        return '{"parts":["买报的人走向街道转角处。"]}';
      },
      async write(m) {
        assert.ok(m[1].content.includes('【叙事人称】'+pov));
        const n=Number(m[0].content.match(/当前段约 (\d+) 字/)[1]);
        return {content:Array.from({length:n},()=>String.fromCodePoint(0x4e00+i++)).join(''),finishReason:'stop'};
      }, publish(){},progress(){},
    };
    const result=await runChapter(job);
    assert.equal(result.warnings.length,0,result.trace);
    assert.equal(result.text.replace(/\s/g,'').length,2600);
  }
});


test('a copied passage inside a continuation is never trimmed or passed to a new rewrite as an example',async()=>{
  const seen=[];
  const mid='灯灭了。'+tail+'他拿起手电。';
  const rewrite=plainDraft=>styleRewriteRequest({plainDraft,targetChars:60,sceneEnd:true}).messages;
  const res=await writeSegment({messages,draft,target:60,previous:tail,withoutTail:rewrite,
    signal:new AbortController().signal,
    redraft:async()=>({messages,draft:'只写检查灯罩、放手的动作。'}),
    request:async m=>{seen.push(m);return {content:seen.length<3?mid:clean,finishReason:'stop'};}});
  assert.equal(res.completion.content,clean);
  assert.equal(seen[0],messages);
  assert.ok(seen[1][1].content.includes(draft));
  assert.ok(seen[2][1].content.includes('只写检查灯罩'));
  for(const m of seen.slice(1)) assert.ok(!JSON.stringify(m).includes(tail));
});


test('recover an exchange replayed in order with short edits, without flagging a name or a refrain',()=>{
  const one='河滩上架起了白色的帐篷，帐篷外站着一个人，只有他的鞋面上还沾着泥。你迟疑了片刻，把纸交给了坐在门口的小姑娘。';
  const two='河滩上架起了白色的帐篷，旁边又多出两个路人，只有他的鞋面上还沾着泥。我等到他们离开，把纸交给了坐在门口的小姑娘。';
  const middle='汽笛声响起来。早先泊在北岸的木船顺着水流转了个方向。老船工蹲下身，松开缆绳，挽起了裤腿。他走到甲板另一头，试了试竹篙的长短。';
  assert.equal(inspectProse('',two,one+middle).loop,true);
  assert.equal(inspectProse('',one+middle+two).loop,true);
  assert.equal(inspectProse('',middle,one+two).loop,false);
  assert.equal(inspectProse('',one+middle+'河滩上架起了白色的帐篷，冬天就要来了。').loop,false);
  assert.equal(inspectProse('',one+middle+'把纸交给了坐在门口的小姑娘。只有他的鞋面上还沾着泥。河滩上架起了白色的帐篷。').loop,false);
});


test('nearby matching clauses survive a subject change, but a term alone and old text do not block the next segment', async()=>{
  const aside=Array.from({length:232},(_,i)=>String.fromCharCode(0x5600+i)).join('');
  const one='灯芯斜斜地贴上杯壁，薄薄的冰花全散开了。';
  const two='棉线斜斜地贴上杯壁；薄薄的冰花全散开了，风停了。';
  const before=one+aside;
  const q=inspectProse('',two,before);
  assert.ok(q.seam<20&&q.loop);
  assert.match(q.alerts.join('/'),/分句/);
  assert.equal(inspectProse('',two.replace('散开了','散开来'),before).loop,false);
  assert.equal(inspectProse('',before+two).loop,true);
  assert.equal(inspectProse('',two.slice(-12),before+two.slice(0,-12)).loop,true);
  assert.equal(inspectProse('',clean,before+two).loop,false);
  assert.equal(inspectProse('','棉线斜斜地贴上杯壁，枝头落下大片的雪。',before).loop,false);
  const term='东部沿海地区古代陶瓷纹样资料整理所';
  assert.equal(inspectProse('','她走进'+term+'。','他去过'+term+'，后来回到村里。'+aside).loop,false);
  let calls=0;
  const r=await writeSegment({messages,target:80,previous:before,signal:new AbortController().signal,
    request:async()=>({content:calls++?clean:two,finishReason:'stop'})});
  assert.equal(calls,2);
  assert.equal(r.completion.content,clean);
});
