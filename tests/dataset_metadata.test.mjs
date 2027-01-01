import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import net from 'node:net';
import os from 'node:os';
import path from 'node:path';
import {once} from 'node:events';
import {spawn} from 'node:child_process';
import {setTimeout as delay} from 'node:timers/promises';
import {editTags,splitTags} from '../src/lib/datasetTags.ts';

test('tags accept Chinese delimiters, deduplicate and never silently discard labels',()=>{
  assert.deepEqual(editTags(['旅行'],splitTags('#送审、 旅行，ABC；abc, 校对'),'append'),['旅行','送审','ABC','校对']);
  assert.deepEqual(editTags(['ABC','小说'],['abc'],'remove'),['小说']);
  assert.throws(()=>editTags([],['长'.repeat(33)],'replace'),/32/);
  const legacy=Array.from({length:14},(_,i)=>String(i));
  assert.throws(()=>editTags(legacy,['新标签'],'append'),/12/);
  assert.deepEqual(editTags(legacy,['13'],'remove'),legacy.slice(0,13));
  assert.deepEqual(editTags(legacy,legacy.slice(1),'replace'),legacy.slice(1));
});

test('dataset edits are restricted to uploader and admin, preserve bytes and reject stale writes',async t=>{
  const dir=fs.mkdtempSync(path.join(os.tmpdir(),'DELETABLE-edda-meta-'));
  const server=net.createServer().listen(0,'127.0.0.1');
  await once(server,'listening');
  const {port}=server.address();
  server.close();
  const child=spawn(process.execPath,['server/index.mjs'],{env:{...process.env,
    EDDA_HOST:'127.0.0.1',EDDA_PORT:String(port),EDDA_DATA_DIR:dir,EDDA_EDITOR_API_KEY:''}});
  t.after(()=>child.kill('SIGTERM'));
  const url='http://127.0.0.1:'+port+'/api/';
  for(let i=0;i<80;i++) {
    if(await fetch(url+'ping').then(r=>r.ok).catch(()=>false))break;
    await delay(80);
  }
  const request=(cookie,route,body,method=body?'POST':'GET')=>fetch(url+route,{
    method,headers:{cookie,'Content-Type':'application/json'},body:JSON.stringify(body),
  });
  async function create(username,inviteCode) {
    const res=await request('','auth/register',{username,password:'pwd-for-test',inviteCode});
    assert.equal(res.status,200);
    return res.headers.get('set-cookie').split(';')[0];
  }
  const admin=await create('metaadmin');
  const invite=async()=> (await (await request(admin,'admin/invites',{})).json()).code;
  const owner=await create('metawriter',await invite());
  const other=await create('otherwriter',await invite());
  const upload=async(cookie,name)=>{
    const res=await request(cookie,'datasets',{name,filename:'file.jsonl',tags:['待定','第一批'],
      content:JSON.stringify({instruction:'改写',input:'下了大雨',output:'雨水从窗边滑落，浸湿台阶。'})});
    assert.equal(res.status,200);
    return (await res.json()).dataset;
  };
  const ds=await upload(owner,'原名称'),foreign=await upload(other,'另一份');
  const route='datasets/'+ds.id;
  const file=async()=> (await request(owner,route+'/download')).text();
  const before=await file();
  const patch=(cookie,body)=>request(cookie,route,body,'PATCH');
  const original={name:ds.name,tags:ds.tags};
  assert.equal((await patch('',{name:'匿名'})).status,401);
  assert.equal((await patch(other,{name:'越权',tags:[]})).status,403);
  assert.equal((await patch(owner,{name:'   '})).status,400);
  assert.equal((await patch(owner,{name:'不应生效',tags:[null]})).status,400);
  assert.equal((await patch(owner,{name:'禁止',filename:'other.jsonl'})).status,400);
  assert.equal((await request(owner,'datasets/ds_missing',{tags:[]},'PATCH')).status,404);
  const update=await patch(owner,{name:'  新名称  ',tags:['#SFT','sft','第一批'],original});
  assert.equal(update.status,200);
  assert.deepEqual((await update.json()).dataset,{id:ds.id,name:'新名称',tags:['SFT','第一批']});
  assert.equal((await patch(admin,{name:'过期名称',original})).status,409);
  assert.equal((await patch(admin,{tags:['审核','第一批']})).status,200);
  const rename=await patch(owner,{name:'定稿',original:{name:'新名称',tags:['SFT','第一批']}});
  assert.deepEqual((await rename.json()).dataset.tags,['审核','第一批']);
  const batch=await request(owner,'datasets/batch-tags',{ids:[ds.id,foreign.id],mode:'remove',tags:['第一批']});
  assert.deepEqual(await batch.json(),{ok:true,updatedIds:[ds.id],skippedIds:[foreign.id]});
  const list=(await (await request(other,'datasets')).json()).datasets;
  const saved=list.find(r=>r.id===ds.id);
  assert.equal(saved.name,'定稿');
  assert.deepEqual(saved.tags,['审核']);
  assert.deepEqual(list.find(r=>r.id===foreign.id).tags,foreign.tags);
  assert.equal(saved.filename,ds.filename);
  assert.equal(saved.format,ds.format);
  assert.equal(saved.sampleCount,ds.sampleCount);
  assert.equal(saved.isOwner,false);
  assert.deepEqual((await (await patch(admin,{tags:[]})).json()).dataset.tags,[]);
  assert.equal(await file(),before);
});
