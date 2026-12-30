import assert from 'node:assert/strict';
import {test} from 'node:test';
import {createServer} from 'node:http';
import {once} from 'node:events';
import {setTimeout as delay} from 'node:timers/promises';
import {spawn} from 'node:child_process';
import {mkdtempSync} from 'node:fs';
import {tmpdir} from 'node:os';
import path from 'node:path';
import {memoryReviewMessages,verifyMemoryReview} from '../server/memoryReview.mjs';

const chapter={content:'老秦把钟移到了北墙。屋里只剩下他一个人。'};
const diff={summary:'老秦移动了钟。',foreshadowing:'',characterUpdates:[{name:'老秦',currentState:'独自在南墙边检查钟摆。',relationships:''}],
  timelineEvents:[],epistemicUpdates:[],newForeshadowing:[],foreshadowingUpdates:[]};
const yes={id:1,status:'ok',quote:'老秦把钟移到了北墙'};
const correction={id:2,status:'fix',quote:'把钟移到了北墙',field:'currentState',reason:'方位记反',before:'南墙',after:'北墙'};
test('a memory check can fix a minimal source-backed item only, without erasing its context',()=>{
  const check=(v)=>verifyMemoryReview(chapter,diff,{verdicts:[yes,v]});
  const good=check(correction);
  assert.equal(good.diff.characterUpdates[0].currentState,'独自在北墙边检查钟摆。');
  assert.deepEqual(good.issues,[]);
  assert.equal(good.corrections.length,1);
  assert.match(diff.characterUpdates[0].currentState,/南墙/);
  for (const patch of [{field:'name'},{field:'__proto__'},{status:'maybe'},{status:'review'},{after:'东墙'},
    {before:'南墙边检查钟摆'},{before:'西墙'},{quote:'这句话不在正文里'},{after:'钟移到了北墙',before:'南墙边检查钟摆'}]){
    const r=check({...correction,...patch});
    assert.equal(r.issues.length,1);
    assert.deepEqual(r.diff,diff);
  }
  for(const verdicts of [[yes],[yes,yes],[yes,{...correction,id:3}]])
    assert.throws(()=>verifyMemoryReview(chapter,diff,{verdicts}),/编号/);
  const uncertain=verifyMemoryReview(chapter,{summary:diff.summary,epistemicUpdates:[{knownBy:['甲'],unknownBy:['甲']}]},
      {verdicts:[yes,{...yes,id:2}]});
  assert.match(uncertain.issues.join(''),/冲突/);
  const req=memoryReviewMessages({...chapter,prompt:'明天才出现的内容'},diff);
  assert.doesNotMatch(JSON.stringify(req),/明天才出现/);
});

test('automatic archive requires the same provider and fresh evidence, checks versions again after awaiting the editor',async t=>{
  const data=mkdtempSync(path.join(tmpdir(),'DELETABLE-archive-'));
  const portServer=createServer().listen(0,'127.0.0.1');
  await once(portServer,'listening');
  const port=portServer.address().port;
  await new Promise(r=>portServer.close(r));
  const root='http://127.0.0.1:'+port;
  let mode='ok', calls=0, requests=[], start,release;
  const started=new Promise(r=>{start=r});
  const finish=new Promise(r=>{release=r});
  const editor=createServer(async(req,res)=>{
    let body='';
    for await (const part of req)body+=part;
    const m=JSON.parse(body);
    calls++;
    const review=m.messages[0].content.includes('待归档的记忆');
    requests.push(review?'review':'extract');
    if (mode==='wait') {start();await finish}
    const result = !review?diff:mode==='missing'?{verdicts:[yes]}:{verdicts:[yes,correction]};
    res.writeHead(200,{'Content-Type':'application/json'});
    res.end(JSON.stringify({choices:[{message:{content:JSON.stringify(result)}}]}));
  }).listen(0,'127.0.0.1');
  await once(editor,'listening');
  const srv=spawn(process.execPath,['server/index.mjs'],{env:{...process.env,
    EDDA_DATA_DIR:data,EDDA_EDITOR_API_KEY:'mock',EDDA_EDITOR_API_MODEL:'local-mock',EDDA_EMBEDDING_API_KEY:'',
    EDDA_EDITOR_API_BASE_URL:'http://127.0.0.1:'+editor.address().port+'/v1', PORT:String(port)},stdio:['ignore','ignore','pipe']});
  let err='';
  srv.stderr.on('data',s=>err+=s);
  t.after(async()=>{
    release();
    if (srv.exitCode==null && srv.signalCode==null){srv.kill();await once(srv,'exit')}
    editor.closeAllConnections();editor.close();
  });
  for(let i=0;i<100;i++){
    if((await fetch(root+'/api/ping').catch(()=>null))?.ok)break;
    assert.equal(srv.exitCode,null,err);
    await delay(50);
  }
  let cookie='';
  async function api(url,payload,method=payload?'POST':'GET'){
    const r=await fetch(root+'/api/'+url,{method,headers:{'Content-Type':'application/json',Cookie:cookie},
      body:payload?JSON.stringify(payload):undefined});
    cookie=r.headers.get('set-cookie')?.split(';')[0]||cookie;
    const data=await r.json();
    assert.ok(r.ok||data.code==='CONTENT_VERSION_CONFLICT',data.error||err);
    return data;
  }
  await api('auth/register',{username:'modeltest',password:'local-test-only'});
  const {novel,chapters}=await api('workspace'), id=chapters[0].id;
  const prefix='novels/'+novel.id+'/';
  const v=await api('chapters/'+id,{content:chapter.content},'PUT');
  const extracted=await api(prefix+'extract-memory-diff',{automatic:true,chapterId:id,content:chapter.content});
  const apply=extra=>api(prefix+'apply-memory-diff',{provider:extracted.provider,model:extracted.model,
    automatic:true,diff:extracted.diff,chapterId:id,expectedContentVersion:v.contentVersion,...extra});
  assert.ok((await apply({model:'new-model'})).held);
  assert.equal(calls,1);
  mode='missing';
  const held=await apply();
  assert.ok(held.held);
  assert.equal((await api('workspace')).chapters[0].summary,'');
  mode='ok';
  const good=await apply();
  assert.equal(good.chapter.summary,diff.summary);
  assert.match(good.characterCards[0].currentState,/北墙/);
  assert.equal(good.chapter.content,chapter.content);
  assert.deepEqual(requests,['extract','review','review']);
  mode='wait';
  const ongoing=apply();
  await Promise.race([started,delay(3000,undefined,{ref:false}).then(()=>{throw Error('missing review')})]);
  const saved=await api('chapters/'+id,{content:'修改后的正文。'},'PUT');
  assert.equal(saved.archivedVersion,v.contentVersion);
  release();
  assert.equal((await ongoing).code,'CONTENT_VERSION_CONFLICT');
  assert.equal((await api('workspace')).chapters[0].content,'修改后的正文。');
});
