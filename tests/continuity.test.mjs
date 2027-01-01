import test from 'node:test';
import assert from 'node:assert/strict';
import {runChapter} from '../src/lib/chapterFlow.ts';
import {styleRewriteRequest,trainingVariants,STYLE_REWRITE_SYSTEM_BASE} from '../src/lib/writingFlow.ts';
import {trainingProbe,probeContext,probeRequirements,rewriteSuite,reviewProbe} from '../src/lib/trainingProbe.ts';

const origin='车厢沉寂下来。小海把图纸锁进柜子。';
const draft='只有小海知道口令。同行人留在北岸。他收到电话才决定出发。';
test('writer, probe and SFT use the same current event; original answer stays private',()=>{
  const tail=origin+'\n【海口】\n渔船到港。';
  const options={plainDraft:draft,prevStyledTail:tail,narrativePov:'第三人称',targetChars:500,sceneEnd:false};
  const request=styleRewriteRequest(options);
  const cfg={samplePrompt:request.messages[1].content,trainMethod:'sft_lora',probeMode:'rewrite',
    probeTarget:500,probeSceneEnd:false,probeSuite:true};
  assert.deepEqual(trainingProbe(cfg,[],false).request,request);
  const variants=trainingVariants(options,'原著答案绝不能混入约束。');
  assert.deepEqual(variants[0].slice(0,2),request.messages);
  assert.equal(probeContext(request.messages[1].content).prev,tail);
  assert.equal(probeRequirements(request.messages[1].content,cfg).ending,false);
  assert.deepEqual(probeRequirements(rewriteSuite(cfg).cases[1].messages[1].content,cfg),{target:400,ending:true});
  for(const v of variants){
    assert.doesNotMatch(JSON.stringify(v.slice(0,2)),/原著答案/);
    assert.ok(v[1].content.endsWith(draft));
    assert.equal(v[2].content,'原著答案绝不能混入约束。');
  }
});

test('budget variants shorten only the tail and never append an extra constraint',()=>{
  const opts={plainDraft:draft,prevStyledTail:origin.repeat(12),narrativePov:'第三人称',targetChars:550,sceneEnd:true};
  const variants=trainingVariants(opts,'原著正文。');
  assert.deepEqual(variants.map(v=>probeContext(v[1].content).prev.length),[160,80,0]);
  for(const [system,user] of variants){
    assert.equal(system.content,STYLE_REWRITE_SYSTEM_BASE+'\n\n叙事人称锁定：第三人称\n只展开当前段约 550 字。停在本幕指定动作。');
    assert.equal(user.content.split(draft).length,2);
    assert.doesNotMatch(user.content,/本段约束|行动条件|前情依据/);
  }
});

test('a legacy preference cannot trigger per-segment calls, alter sampling or block a save',async()=>{
  const text='小海掖好图纸，听见门响，随后接起了桌上的电话。';
  const saved=[], calls=[];
  const result=await runChapter({
    verifySegments:true,signal:new AbortController().signal,multi:false,short:true,
    previous:'',title:'',chapter:'',style:'',existing:'',memory:'',progress:()=>{},
    prompt:draft,target:text.length,
    edit:async()=>{ calls.push('edit');return calls.length===1?draft:JSON.stringify({state:'电话接通',issues:[]}); },
    write:async(...args)=>{ calls.push('write');assert.equal(args.length,3);return {content:text,finishReason:'stop'}; },
    publish:(prose,_,save)=>{ if(save)saved.push(prose); },
  });
  assert.equal(result.text,text);
  assert.deepEqual(calls,['edit','write','edit']);
  assert.deepEqual(saved,[text,text]); // segment save and scene save with updated trace
});

test('on-demand probe reports use actual quotations with no automatic retries or facts ledger',async()=>{
  const prompt=styleRewriteRequest({plainDraft:draft,prevStyledTail:origin,targetChars:500}).messages[1].content;
  const output='电话响了。\n\n老纪凭记忆输入口令。';
  const item={at:2,quote:'输入口令',reason:'老纪不知道口令'};
  let n=0;
  const check=issues=>reviewProbe(prompt,output,{probeTarget:500},async ([,user])=>{
    n++;
    const v=JSON.parse(user.content);
    assert.equal(v.previous,origin);
    assert.equal(v.target,500);
    assert.equal(v.draft,draft);
    return JSON.stringify({issues});
  });
  assert.deepEqual(await check([item]),['第 2 段“输入口令” 老纪不知道口令']);
  assert.deepEqual(await check([]),[]);
  await assert.rejects(check([{...item,at:1}]),/引文/);
  await assert.rejects(check(undefined),/无效|有效/);
  assert.equal(n,4);
});
