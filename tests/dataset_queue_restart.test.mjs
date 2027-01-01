import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import http from 'node:http';
import {once} from 'node:events';
import {spawn,spawnSync} from 'node:child_process';
import {setTimeout as delay} from 'node:timers/promises';

test('restarts restore a mixed FIFO, skip cancelled and temporary API jobs, and share only held titles and counts',async t=>{
  const root=fs.mkdtempSync(path.join(os.tmpdir(),'DELETABLE-edda-restart-'));
  process.env.EDDA_DATA_DIR=root;
  const {db}=await import('../server/db.mjs');
  const {registerUser,createInviteCode,createSession,makeSessionCookie}=await import('../server/auth.mjs');
  const {hash}=await import('../server/plotStore.mjs');
  const {queueEntries,parkBooks,parkedBooks}=await import('../server/datasetQueueState.mjs');
  const user=registerUser({username:'restoreadmin',password:'test-password'});
  const other=registerUser({username:'restoreuser',password:'test-password',inviteCode:createInviteCode(user.id)});
  const headers={cookie:makeSessionCookie(createSession(user.id).token).split(';')[0]};
  const text='夜色里，山风卷起一片枯叶，落到旧车站的窗台上。'.repeat(18);
  const body=JSON.stringify({text,chapterStart:true,bookWork:{index:0,name:'车站'}})+'\n';
  for (const id of ['first','second','cancelled','temporary','altered']) {
    const file=path.join(root,id+'.jsonl');
    fs.writeFileSync(file,body);
    db.prepare('INSERT INTO datasets VALUES(?,?,?,?,?,?,?,?,?,?,?,?)')
      .run(id,user.id,id,id+'.jsonl','text_cpt',file,1,text.length,body.length,'[]','[]',Date.now());
  }
  const book='a'.repeat(64),paused='b'.repeat(64),privateId='c'.repeat(64),changed='d'.repeat(64);
  for(const id of [book,paused,privateId,changed]) {
    const folder=path.join(root,'book-jobs',id);
    fs.mkdirSync(folder,{recursive:true});
    fs.writeFileSync(path.join(folder,'original.txt'),text);
    fs.writeFileSync(path.join(folder,'cleaned.jsonl'),body);
    const job={id,userId:id===privateId?other.id:user.id,name:id===privateId?'私人稿件':'车站',
      status:[book,changed].includes(id)?'ready':'paused',sha256:hash(text),cleanHash:hash(body),
      bounds:[{line:1,name:'车站',heading:false}],boundaryHash:'bounds',edits:[],results:[],progress:{current:3,total:7,detail:'private-notes'}};
    db.prepare('INSERT INTO book_jobs VALUES (?,?,?,?)').run(id,job.userId,JSON.stringify(job),Date.now());
  }
  const read=id=>JSON.parse(db.prepare('SELECT data FROM book_jobs WHERE id=?').get(id).data);
  assert.throws(()=>parkBooks([paused,book]),/变更/);
  assert.equal(parkedBooks(user.id).total,0);
  parkBooks([privateId,paused]);
  assert.equal(parkedBooks(other.id).items[0].id,privateId);

  // Exit after admission and before the first scheduled callback. No real
  // editor, inference worker or external credentials are used in this test.
  const submitted=spawnSync(process.execPath,['--input-type=module','-e',`
    import {db} from './server/db.mjs';
    import {confirmBook} from './server/bookJobs.mjs';
    import {submitSft,activeSynthJobs} from './server/sftJobs.mjs';
    const user={id:${JSON.stringify(user.id)},displayName:'测试'};
    const enqueue=(id,params={})=>submitSft({items:[{id}],params:{provider:'worker',...params},user,workerHub:{broadcastToAll(){}}});
    enqueue('first',{resume:false});
    for (const id of ${JSON.stringify([book,changed])}) {
      const job=JSON.parse(db.prepare('SELECT data FROM book_jobs WHERE id=?').get(id).data);
      confirmBook(job,{provider:'worker',reviewOnly:true,boundaryHash:'bounds'},{});
    }
    enqueue('second',{extraTags:['冬天'],cutoffLen:1800,externalConfig:{apiKey:'do-not-persist'}});
    enqueue('altered');
    enqueue('cancelled');
    activeSynthJobs.get('cancelled').abortCtrl.abort();
    enqueue('temporary',{provider:'external',externalConfig:{apiKey:'do-not-persist',model:'test',baseUrl:'http://127.0.0.1:1'}});
    process.exit(0);
  `],{encoding:'utf8'});
  assert.equal(submitted.status,0,submitted.stderr);
  assert.deepEqual(queueEntries().map(r=>r.task),['dataset:first','book:'+book,'book:'+changed,'dataset:second','dataset:altered']);
  assert.ok(!JSON.stringify(queueEntries()).includes('do-not-persist'));
  fs.appendFileSync(path.join(root,'altered.jsonl'),body);
  db.prepare("UPDATE book_jobs SET data=json_set(data,'$.boundaryHash','changed') WHERE id=?").run(changed);

  const server=http.createServer().listen(0,'127.0.0.1');
  await once(server,'listening');
  const port=server.address().port;
  server.close();
  const url='http://127.0.0.1:'+port+'/api/datasets/';
  let child,log='';
  async function stop() {
    if(child && child.exitCode===null && !child.signalCode) {
      const exited=once(child,'exit');
      child.kill('SIGKILL');
      await exited;
    }
  }
  t.after(async()=>{await stop();db.close();});
  async function poll(check) {
    let last;
    for(let i=0;i<160;i++) {
      if(child.exitCode!==null) assert.fail(log);
      const res=await fetch(url+'synth-checkpoints',{headers}).catch(()=>null);
      if(res) {
        assert.equal(res.status,200);
        last=(await res.json()).queue;
        if(check(last)) return last;
      }
      await delay(35);
    }
    assert.fail(log+' '+JSON.stringify(last));
  }
  async function start(count,heldCount=2) {
    await stop();
    child=spawn(process.execPath,['server/index.mjs'],{env:{...process.env,EDDA_HOST:'127.0.0.1',
      EDDA_PORT:String(port),EDDA_EDITOR_API_KEY:'',EDDA_EDITOR_API_BASE:'http://127.0.0.1:1'},stdio:['ignore','ignore','pipe']});
    child.stderr.on('data',chunk=>{log+=chunk;});
    const q=await poll(q=>q.total===count && (!count || q.items[0].stage==='waiting'));
    assert.equal(q.parked.total,heldCount);
    assert.deepEqual(q.parked.others,[{position:0,other:true,kind:'book',name:'私人稿件',progress:{current:3,total:7}}]);
    assert.equal(q.parked.items[0].id,paused);
    assert.equal(q.parked.items[0].position,1);
    assert.equal(q.parked.items[0].progress.current,3);
    assert.ok(!JSON.stringify(q).includes(privateId));
    assert.doesNotMatch(JSON.stringify(q),/do-not-persist/);
    assert.equal(read(privateId).status,'paused');
    return q;
  }
  for(let i=0;i<2;i++) {
    const queue=await start(3);
    assert.deepEqual(queue.items.map(r=>r.id),['first',book,'second']);
    assert.equal(read(changed).status,'paused');
    assert.match(read(changed).error,/边界/);
    assert.match(queue.recent.find(r=>r.id==='altered').error,/源数据集已变更/);
    assert.deepEqual(JSON.parse(queueEntries().at(-1).request).params.extraTags,['冬天']);
  }
  async function pause(id) {
    const res=await fetch(url+id+'/synthesize-stop',{headers,method:'POST'});
    assert.equal((await res.json()).stopped,true);
  }
  await pause('first');
  await poll(q=>q.total===1 && q.items[0].stage==='waiting');
  assert.equal(read(book).status,'reviewed');
  await pause('second');
  await poll(q=>!q.total);
  const stopped=await start(0,4);
  assert.deepEqual(stopped.parked.items.map(row=>row.id),[paused,'first','second']);
  assert.equal(queueEntries().length,0);
  assert.equal(read(book).status,'reviewed');
  assert.equal(read(paused).status,'paused');
});
