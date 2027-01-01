// Requires offline MacBERT and Qwen3 tokenizer. All prose is synthetic. No external calls.
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import assert from 'node:assert/strict';
import {setTimeout as delay} from 'node:timers/promises';
process.env.EDDA_DATA_DIR=fs.mkdtempSync(path.join(os.tmpdir(),'DELETABLE-edda-book-'));
const {db,setSetting}=await import('../server/db.mjs');
const {registerUser,createInviteCode}=await import('../server/auth.mjs');
const {getJob,startBook,confirmBook,bookEndpoint}=await import('../server/bookJobs.mjs');
const {candidates,prepareCopy}=await import('../server/bookProof.mjs');
const {reviewBatches,validateReview,reviewChannel}=await import('../server/deepseekReview.mjs');
const {sourceIndex}=await import('../server/plotMigration.mjs');
const {buildStyleRewriteMessages}=await import('../src/lib/writingFlow.ts');
const admin=registerUser({username:'bookadmin',password:'test-password'});
const user=registerUser({username:'bookowner',password:'test-password',inviteCode:createInviteCode(admin.id)});
assert.equal(user.role,'collaborator');
const {sftQueue,scanQueue}=await import('../server/sftQueue.mjs');
const {queueView}=await import('../server/sftJobs.mjs');
const active=new Set(['scanning','queued','reviewing','planning','extracting']);
const wait=async id=>{
  for (let i=0;i<1500;i++) {
    const job=getJob(user.id,id);
    if (!active.has(job.status)) return job;
    await delay(80);
  }
  throw Error('timeout');
};
function upload(text) {
  return startBook(user.id,{filename:'原件.txt',name:'回波',base64:Buffer.from(text).toString('base64')});
}
const frozen='兵蚁借位，象是惟一的办法。';
const fake=candidates([{text:frozen}],[[0,0,'兵','蚂',15.6],[0,2,'借','进',17],[0,5,'象','像',20],[0,7,'惟','唯',22]]);
assert.equal(fake.length,0);
assert.equal(candidates([{text:'他的名字叫做己经，那位眼晴教授也来了。'}],[]).length,0);
const {cleanRawNovelText,chunkRawNovelText}=await import('../server/datasets.mjs');
const body='雨停了，巷口响起一串脚步声，窗子上结满水汽，陈默拿手背去擦，才看到对面只剩一个�字。';
assert.ok(cleanRawNovelText(body,{reviewOCR:true}).text.includes('�'));
const chapters=chunkRawNovelText('第一章 进站\n'+body+'\n第二章 出站\n'+body,{splitMode:'chapter',preserveText:true});
assert.equal(chapters.length,2);
assert.ok(chapters.every(r=>r.chapterStart && r.text===body));
const rows=[{text:'第一句。\n“缺□后半段！还在说。”第二句。'}, {text:'丢□掉。'}, {text:'新段。'}];
const marks=candidates(rows,[]);
const skip=Object.fromEntries(marks.map(e=>[e.id,'skip']));
const cut=prepareCopy(rows,marks,skip);
assert.deepEqual(cut.rows.map(r=>r.text),['第一句。','第二句。','新段。']);
assert.ok(cut.rows[1].gapBefore && cut.rows[2].gapBefore);
const [batch]=reviewBatches(rows,marks);
const decisions=batch.flatMap(s=>s.items.map(e=>({...e,decision:'uncertain',reason:'空缺'})));
for (const patch of [[decisions[0]], [decisions[0],decisions[0]], [{...decisions[0],after:'改写整句'},decisions[1]],
  [{...decisions[0],decision:'correct'},decisions[1]],[{...decisions[0],offset:44},decisions[1]],
  [{...decisions[0],before:'错'},decisions[1]],[{...decisions[0],newText:'润色'},decisions[1]]]) {
  assert.throws(()=>validateReview(batch,JSON.stringify({results:patch})),/复核未完成/);
}
assert.equal(reviewChannel({ready:true,model:'other',baseUrl:'https://invalid.invalid'}),null);
for (const [k,v] of Object.entries({enabled:'0',base_url:'https://test.invalid/v1',model:'deepseek-chat',key:'fake-local-test'})) setSetting('editor_api_'+k,v);
let calls=0;
let transient=true;
let fault=false;
const reviewCalls=[],sceneRequests=[];
globalThis.fetch=async(url,opt)=>{
  assert.equal(url,'https://test.invalid/v1/chat/completions');
  const body=JSON.parse(opt.body);
  const input=JSON.parse(body.messages[1].content);
  if(input.task){
    sceneRequests.push(input);
    assert.ok(!JSON.stringify(input).includes('只在存疑句出现的标识'));
    const result=input.task==='work_boundaries'?{results:input.items.map(({line})=>({line,decision:'merge',reason:'章节延续'}))}:
      input.task==='scene_boundaries' ? {segments:[{end:input.sentences.length,position:'single',reason:'单场完整'}]} :
      {verdict:'accept',reason:'核对完成',answerEnd:0,draftEnd:0,newScene:false};
    return Response.json({model:'deepseek-chat',choices:[{finish_reason:'stop',message:{content:JSON.stringify(result)}}]});
  }
  const {excerpts}=input;
  const items=excerpts.flatMap(x=>x.items);
  reviewCalls.push(items.map(x=>x.id));
  calls++;
  if (calls===2 && transient) {transient=false;return new Response('',{status:429});}
  const results=items.map(e=>({...e,decision:!e.after?'uncertain':['己经','以'].includes(e.before)?'correct':'keep',reason:'校对测试'}));
  return Response.json({model:'deepseek-chat',choices:[{finish_reason:'stop',message:{content:JSON.stringify({results})}}]});
};
const left='😀他以经换好衣服。小船己经不见了。'+frozen+'大家都明白这是一处旧校样。'+
  Array.from({length:12},(_,i)=>String.fromCharCode(0x7532+i)+['他读到','灯下写着','她圈出','请核对','批注是','题目为','最后一行','尾页','扉页上','铅笔划过','书角','墨印'][i]+'再接再励'+String.fromCharCode(0x7532+i)+'。').join('')+
  '岸边响起一阵钟声，灯光透过雾气沿水面缓慢移动。';
const right='沙沙的雨声越发密集，林启拿起桌上的电话，听见了从值班室传来的说话声。那头的人叫他先别动，他把听筒从耳边拿开一点，瞧了瞧窗子，远处的天色亮起来了。隔着一条街的屋顶上，已经聚了一群麻雀。门外有人把自行车的脚架撑了起来。';
const lost='只在存疑句出现的标识□！';
const text='\ufeff  '+left+'\r\n'+lost+'\r\n'+right+'\r\n';
const draft='工作结束时他忽然意识到港口已不见那条小船，逐行校读样章的时候，他注意到其中同一处文字反复误印，等到远处传来暮钟，才发觉浓雾中依稀可见明灭的光点。';
const requests=[];
const deps={complete:async messages=>{
  requests.push(messages);
  const source=messages[1].content;
  assert.ok(!source.includes('只在存疑句出现的标识'));
  if (fault && source.includes('沙沙')) throw Error('模拟中断');
  const prose=source.split('】\n').at(-1);
  const plainDraft=Array.from({length:Math.max(65,Math.floor(prose.length*0.45))},(_,i)=>i<draft.length?draft[i]:String.fromCharCode(0x4e30+i)).join('');
  return JSON.stringify({qualityScore:4,plainDraft,narrativePov:'第三人称'});
},notify:()=>{}};
const options={provider:'worker',cutoffLen:1800};
const start=upload(text);
async function jobRequest(who,method,id='',readJsonBody=()=>({})) {
  let status,body;
  await bookEndpoint({user:who,method,pathname:'/api/book-jobs'+(id?'/'+id:''),readJsonBody,
    sendJson:(_,code,data)=>{status=code;body=data;}});
  return {status,body};
}
const localWaiting=upload('仅排队验证本地校对的独立队列和停止行为。');
assert.equal(localWaiting.status,'queued');
assert.equal(localWaiting.ahead,1);
assert.equal(queueView(user.id).total,0);
assert.deepEqual(queueView(user.id).scans.items.map(i=>[i.id,i.position]),[[start.id,0],[localWaiting.id,1]]);
assert.deepEqual(queueView(admin.id).scans.others.map(i=>[i.name,i.position]),[[start.name,0],[localWaiting.name,1]]);
assert.ok(!JSON.stringify(queueView(admin.id).scans).includes(start.id));
assert.equal((await jobRequest(admin,'POST',localWaiting.id+'/stop')).status,404);
assert.equal((await jobRequest(user,'POST',localWaiting.id+'/stop')).body.status,'paused');
assert.equal(scanQueue.size,1);
const entries=db.prepare('SELECT task,request FROM dataset_queue ORDER BY seq');
assert.deepEqual(entries.all().map(r=>r.task),['book:'+start.id]);
assert.equal(JSON.parse(entries.get().request).op,'scan');
assert.equal((await jobRequest(user,'DELETE',start.id)).status,409);
console.log('PASS independent scan queue, shared titles and positions, private IDs and owner cancellation');
assert.equal(getJob(admin.id,start.id),null);
const endpoint=async (who,action,method='GET')=>{
  let status,bytes;
  const res={writeHead:n=>{status=n;},end:b=>{bytes=b;}};
  await bookEndpoint({user:who,method,pathname:'/api/book-jobs/'+start.id+'/'+action,res,
    sendJson:(_,n)=>{status=n;},readJsonBody:()=>({})});
  return {status,bytes};
};
assert.equal((await endpoint(admin,'original')).status,404);
assert.equal((await endpoint(admin,'confirm','POST')).status,404);
assert.deepEqual((await endpoint(user,'original')).bytes,Buffer.from(text));
let job=await wait(start.id);
assert.equal(job.status,'ready',job.error);
assert.equal((await jobRequest(admin,'DELETE',start.id)).status,404);
const raced=await jobRequest(user,'POST',start.id+'/confirm',async()=>{
  assert.equal((await jobRequest(user,'DELETE',start.id)).status,200);
  return {};
});
assert.equal(raced.status,404);
assert.equal(getJob(user.id,start.id),null);
assert.equal((await endpoint(user,'original')).status,404);
assert.equal((await jobRequest(user,'DELETE',start.id)).status,404);
assert.equal(upload(text).status,'ready');
assert.deepEqual((await endpoint(user,'original')).bytes,Buffer.from(text));
job=getJob(user.id,start.id);
assert.ok(job.edits.length>12 && job.edits.some(e=>e.before==='以'&&e.offset===3));
assert.throws(()=>confirmBook(job,options,deps),/DeepSeek/);
setSetting('editor_api_enabled','1');
assert.throws(()=>confirmBook(job,options,deps),/外发范围/);
const consent={...options,consent:true,sceneConsent:true,channelVersion:upload(text).channel.version};
assert.throws(()=>confirmBook(job,{...consent,sceneConsent:false},deps),/场景切分/);
const blocker=Promise.withResolvers();
sftQueue.enqueue({userId:admin.id,key:'dataset:other',controller:new AbortController(),
  describe:()=>({name:'not visible'}),run:()=>blocker.promise});
assert.equal(confirmBook(job,consent,deps).status,'queued');
assert.equal(confirmBook(getJob(user.id,job.id),consent,deps).ahead,1);
assert.equal(sftQueue.size,2);
const confirmed=JSON.parse(entries.get().request);
assert.equal(confirmed.sceneConsent,true);
assert.equal(confirmed.op,'confirm');
assert.ok(!JSON.stringify(confirmed).includes(left));
assert.equal(sftQueue.forUser(user.id).items.length,1);
assert.equal((await jobRequest(admin,'POST',job.id+'/stop')).status,404);
assert.equal((await jobRequest(user,'POST',job.id+'/stop')).body.status,'paused');
assert.equal(sftQueue.size,1);
assert.equal(confirmBook(getJob(user.id,job.id),consent,deps).status,'queued');
assert.equal((await jobRequest(user,'DELETE',job.id)).status,200);
assert.equal(sftQueue.size,1);
assert.equal(entries.all().length,0);
assert.equal(upload(text).status,'paused');
assert.equal(calls,0);
assert.equal(confirmBook(getJob(user.id,job.id),consent,deps).status,'queued');
blocker.resolve();
job=await wait(job.id);
assert.equal(job.status,'failed');
assert.match(job.error,/429/);
assert.equal(job.results.length,12);
assert.equal(requests.length,0);
assert.equal(db.prepare('SELECT count(*) n FROM datasets').get().n,0);
confirmBook(job,{...consent,reviewOnly:true},deps);
job=await wait(job.id);
assert.equal(job.status,'reviewed',job.error);
assert.equal(job.summary.excluded.length,1);
assert.equal(job.summary.corrections,2);
assert.equal(calls,3);
assert.deepEqual(reviewCalls[1],reviewCalls[2]);
console.log('PASS shared queue, confirmation dedup, owner cancel, delete while waiting, restore, no early external calls');
fault=true;
confirmBook(job,consent,deps);
job=await wait(job.id);
assert.equal(job.status,'failed',JSON.stringify(job.synthStats));
assert.match(job.error,/模拟中断/);
assert.equal(db.prepare('SELECT count(*) n FROM datasets').get().n,0);
const oldRevision=job.boundaryHash;
const oldSource=job.source.id;
const reviseFailed=()=>jobRequest(user,'POST',job.id+'/boundaries',()=>({
  boundaryHash:oldRevision,starts:[{name:'渡口',line:1,heading:false}]}));
assert.equal((await reviseFailed()).status,200);
job=await wait(job.id);
assert.equal(job.status,'ready',job.error);
assert.equal(job.reusedReviews,job.edits.length);
assert.equal(job.source,undefined);
assert.deepEqual(job.legacySources,[oldSource]);
assert.notEqual(job.boundaryHash,oldRevision);
assert.equal((await reviseFailed()).status,400);
assert.deepEqual((await endpoint(user,'original')).bytes,Buffer.from(text));
console.log('PASS failed job boundary adjustment retains verified corrections and lineage, rejects stale requests');
fault=false;
confirmBook(job,consent,deps);
confirmBook(getJob(user.id,job.id),consent,deps);
job=await wait(job.id);
assert.equal(job.status,'done',job.error);
assert.equal(requests.filter(m=>m[1].content.includes('小船')).length,1);
assert.equal(job.synthStats.reused,1);
assert.equal(calls,3);
const load=id=>{
  const row=db.prepare('SELECT * FROM datasets WHERE id=?').get(id);
  assert.equal(row.user_id,user.id);
  return fs.readFileSync(row.file_path,'utf8').trim().split('\n').map(r=>JSON.parse(r));
};
const cpt=load(job.cptId),sft=load(job.sftId);
assert.equal(cpt.length,2);assert.equal(sft.length,2);
assert.ok(cpt[0].text.includes(frozen)&&cpt[0].text.includes('小船已经'));
assert.ok(cpt[1].gapBefore && cpt[1].chapterStart);
assert.ok(sourceIndex([{id:job.cptId,rows:cpt}])(cpt[0].text.slice(-80)+cpt[1].text.slice(0,80)).error);
for (const [i,row] of sft.entries()) {
  assert.equal(row.messages[2].content,cpt[i].text);
  assert.ok(!JSON.stringify(row).includes('只在存疑句出现的标识'));
  assert.ok(row.sftBudget.tokens<=1800 && row.sftBudget.plotId);
  assert.ok(!row.messages[1].content.includes('上一段'));
  assert.deepEqual(row.messages.slice(0,2),buildStyleRewriteMessages({
    plainDraft:row.messages[1].content.split('【待文风改写的剧情逻辑初稿】\n').at(-1),
    targetChars:row.sftBudget.targetChars,sceneEnd:true,narrativePov:'第三人称'}));
}
assert.deepEqual((await endpoint(user,'original')).bytes,Buffer.from(text));
assert.equal(upload(text).cptId,job.cptId);
assert.equal(confirmBook(job,consent,deps).sftId,job.sftId);
assert.equal(db.prepare('SELECT count(*) n FROM datasets').get().n,2);
const all=await wait(upload('林启打开门，看见那里放着一把黑色雨伞，他走过去低下头仔细地查看伞柄上的那一串字样，却只看到这个□字。').id);
const before=requests.length;
confirmBook(all,consent,deps);
assert.equal((await wait(all.id)).status,'excluded');
assert.equal(requests.length,before);
const count=calls;
const clearText='他的手指停在半空，窗外那条窄窄的河道已经覆上薄冰，远处传来船只靠岸的声音。他把桌上的纸张逐一收好，披上外套下了楼。屋檐上积着残雪，门把手冻得发亮，刚才停在楼下的汽车已经驶出大门。窗帘被风吹起又落下，屋里重新安静下来。';
const clean=await wait(upload(clearText).id);
assert.equal(clean.status,'ready',clean.error);
assert.equal(clean.edits.length,0);
confirmBook(clean,consent,deps);
assert.equal((await wait(clean.id)).status,'done');
assert.equal(calls,count);
// Whole-book extraction must ignore the old form's 120-sample default.
const {synthesizeMemoryAlignedSft}=await import('../server/memory.mjs');
const many=path.join(process.env.EDDA_DATA_DIR,'many.jsonl');
const source=Array.from({length:121},(_,i)=>({text:String.fromCodePoint(0x5a00+i)+clearText,chapterStart:true}));
fs.writeFileSync(many,source.map(r=>JSON.stringify(r)).join('\n'));
const result=await synthesizeMemoryAlignedSft({userId:user.id,datasetRow:{id:'many',name:'整本',file_path:many},
  wholeBook:true,cutoffLen:1800,maxSamples:120,mixGeneralReplay:false,plotWindow:8,runWorkerCompletion:deps.complete});
assert.equal(result.synthStats.totalProcessed,121);
assert.equal(result.saved.sampleCount,121);
assert.equal(JSON.parse(fs.readFileSync(result.saved.filePath,'utf8').trim().split('\n').at(-1)).messages.at(-1).content,source.at(-1).text);
// One upload, multiple independent works. Editing a boundary stays local.
const anthology=[
  [
    '蓝釉碗',
    '窑厂关门那天，收货的卡车陷在村口的泥地里。徒弟把最后一筐碗抬回屋，搁到炉边，一声轻响，师傅立刻转过身去。他挑出压在底下的蓝釉碗，用指节敲给徒弟听。声音又闷又短。徒弟对着窗看了半天也没瞧出裂缝，便把碗扣在长凳上，拿一块白棉布擦去碗底的窑灰。师傅舀来半瓢凉水，叫他倒进去，自己蹲在边上卷烟。等烟卷好，长凳上湿了一弯细线。徒弟默默撕掉了碗底的价签，把碗摆到窗台上，拿剪刀剪了几枝野菊花插进去。卡车的喇叭在院外响起来，他重新封好竹筐，扛着出了门。'
  ],
  [
    '消失的末班车',
    '我接班时，夜班司机把一把折伞交到我手里。伞柄上挂着个纸牌，写的是早已拆掉的终点站。失物柜里放不下，我就把伞靠在值班室门边。快打烊了，一个穿校服的女孩跑来打听，问今晚还有没有车去老站。我指着墙上的线路图，说改道已经很久了。她急得眼圈发红，从书包里摸出一张揉皱的纸，上面是照着旧地图画的路。她说外婆刚搬来，按那张图去接她了。我把纸摊在玻璃板上，记起拆站后还留了一截遮雨的顶棚。我拎起门边的伞，领她抄小路绕过菜场。棚子底下的老人看见我们站了起来，先认出了那把伞。'
  ],
  [
    '河岸剧场',
    '开演前，舞台左侧的幕布卡在滑轮里，台下已经坐满了乘凉的街坊。剧团里新来的阿竹顺着木梯爬到横梁边，伸手够了几次，才发现是只燕子正衔着线头，巢沿还有雏鸟探出脑袋。她叫底下的人别再拉绳，扶着梯子下来找团长。团长看了一眼怀表，冲锣鼓师傅摇摇手，叫戏班把桌椅直接搬到台口。他自己走到幕前，摘下帽子借着嗓子试音，顺嘴说起了镇子里那座过河的老桥。观众安静下来。阿竹趁大家的眼睛都盯在团长身上，带着小生从台侧绕到观众席，等到故事讲到桥头卖唱的父女，她便拉响了手里的胡琴。'
  ],
  [
    '白桦林的灯',
    '巡护员沿着山脊走到避风处，发现远处的白桦林里亮着一盏灯。风吹过来，灯光时隐时现。他放下背包，抽出望远镜，镜片上很快凝了一层水汽。昨日封山，山脚的路口已经落了锁，值守的小伙子也没见有人进来。他在地图上标好灯光的位置，顺着旧河床摸下去。越靠近林子，脚下的积雪越薄，露出几道拖行过的浅沟。他蹲下去用手套扫开枯叶，摸到一截冷冰冰的电线。电线的另一头拴在横倒的树干上，灯罩下贴着野外调查队的标签。他按标签上的号码呼叫了营地，等对方报出遗失设备的编号，才把灯从树上摘下来。'
  ]
].map(([title,prose])=>'《'+title+'》\n'+prose).join('\n');
let multi=await wait(upload(anthology).id);
assert.equal(multi.bounds.length,4,multi.error);
assert.throws(()=>confirmBook(multi,consent,deps),/最新作品边界/);
const revise=async(who,bounds)=>{
  let status;
  await bookEndpoint({user:who,method:'POST',pathname:'/api/book-jobs/'+multi.id+'/boundaries',
    sendJson:(_,n)=>{status=n;},readJsonBody:()=>({boundaryHash:multi.boundaryHash,starts:bounds})});
  return status;
};
const bounds=multi.bounds;
assert.equal(await revise(admin,bounds),404);
const priorCalls=calls;
assert.equal(await revise(user,bounds.slice(0,3)),200);
multi=await wait(multi.id);
assert.equal(multi.bounds.length,3);
assert.equal(await revise(user,bounds),200);
multi=await wait(multi.id);
assert.equal(multi.bounds.length,4);
assert.equal(calls,priorCalls);
const checkpoint=requests.length,sceneStart=sceneRequests.length;
let livePlots=0,peakPlots=0;
confirmBook(multi,{...consent,boundaryHash:multi.boundaryHash},{...deps,plotWindow:()=>8,
  complete:async(messages,opts)=>{
    assert.equal(opts.bulk,false);
    const batch=++livePlots;
    peakPlots=Math.max(peakPlots,batch);
    await new Promise(resolve=>setTimeout(resolve,55-10*batch));
    livePlots--;
    opts.onPlot({engine:'transformers',batch});
    return deps.complete(messages);
  }});
multi=await wait(multi.id);
assert.equal(multi.status,'done',multi.error);
assert.equal(peakPlots,3);
assert.equal(multi.synthStats.peakBatch,3);
assert.equal(multi.synthStats.plotEngine,'transformers');
const rawGroup=load(multi.cptId),answerGroup=load(multi.sftId);
assert.equal(rawGroup.length,3);
assert.equal(answerGroup.length,3);
const held=multi.group.works.find(w=>w.split==='test');
assert.ok(!JSON.stringify(requests.slice(checkpoint)).includes(held.name));
assert.ok(!JSON.stringify(sceneRequests.slice(sceneStart)).includes(held.name));
assert.ok(sceneRequests.slice(sceneStart).some(r=>r.task==='scene_boundaries'));
assert.ok(sceneRequests.slice(sceneStart).some(r=>r.task==='plot_alignment'));
for(const a of answerGroup){
  assert.equal(a.edda.plan,multi.group.plan);
  const raw=rawGroup.find(t=>t.edda.work===a.edda.work);
  assert.equal(a.edda.split,raw.edda.split);
  assert.equal(raw.text,a.messages.at(-1).content);
  assert.ok(!a.messages[1].content.includes('上一段'));
  assert.ok(raw.gapBefore && raw.chapterStart && raw.edda.split!=='test');
}
assert.equal(await revise(user,bounds),400);
assert.equal(confirmBook(multi,consent,deps).sftId,multi.sftId);
assert.ok(fs.existsSync(path.join(process.env.EDDA_DATA_DIR,'book-jobs',multi.id,'revisions',multi.revision,'retained.jsonl')));
const restart=await wait(upload('序章\n'+right+'\n第一章\n'+left+'\n第一章\n'+right).id);
assert.equal(restart.boundaryScope.count,1);
const beforeReview=calls;
confirmBook(restart,{...consent,boundaryHash:restart.boundaryHash,workConsent:true},deps);
const proposal=await wait(restart.id);
assert.equal(proposal.status,'paused',proposal.error);
assert.equal(proposal.bounds.length,2);
assert.equal(proposal.workCheck.starts.length,1);
assert.equal(proposal.workCheck.conflict,true);
assert.throws(()=>confirmBook(proposal,{...consent,boundaryHash:proposal.boundaryHash},deps),/边界建议/);
assert.equal(calls,beforeReview);
console.log('PASS work review asks before applying a change and suspends further processing');
process.env.EDDA_MACBERT_DIR=path.join(process.env.EDDA_DATA_DIR,'missing');
const missing=await wait(upload(clearText+'雨停了。').id);
assert.match(missing.error,/未安装/);
assert.equal(db.prepare('SELECT count(*) n FROM datasets').get().n,6);
// Re-encoding is independent of the review channel and the original TXT.
setSetting('editor_api_enabled','0');
const callCounts=()=>[requests.length,sceneRequests.length,calls];
const beforeRender=callCounts();
const created=[];
async function render(user,id,cutoffLen) {
  let status,reply;
  await bookEndpoint({user,method:'POST',pathname:'/api/book-jobs/'+id+'/render',
    readJsonBody:()=>({targetModel:'Qwen/Qwen3-14B',cutoffLen}),
    sendJson:(_,code,json)=>{status=code;reply=json;},
    workerHub:{broadcastToAll:(_,e)=>created.push(...e.datasetIds)}});
  return {status,...reply};
}
assert.equal((await render(admin,multi.id,2560)).status,404);
assert.equal((await render(user,multi.id,200)).status,400);
const current=await render(user,multi.id,1800);
assert.equal(current.status,200,current.error);
assert.ok(current.reused);
assert.equal(current.version.id,multi.sftId);
const rendering=render(user,multi.id,2560);
await Promise.resolve();
assert.equal((await jobRequest(user,'DELETE',multi.id)).status,409);
const variant=await rendering;
assert.equal(variant.status,200,variant.error);
assert.ok(!variant.reused);
assert.equal(variant.job.sftId,multi.sftId);
assert.equal(variant.job.cptId,multi.cptId);
assert.equal(variant.job.renderings.length,2);
const encoded=load(variant.version.id);
assert.deepEqual(encoded.map(r=>r.messages),answerGroup.map(r=>r.messages));
assert.deepEqual(encoded.map(r=>r.edda),answerGroup.map(r=>r.edda));
assert.ok(encoded.every(r=>r.sftBudget.cutoffLen===2560&&r.sftBudget.tokens<=2560));
assert.equal((await render(user,multi.id,2560)).version.id,variant.version.id);
assert.deepEqual(created,[variant.version.id]);
const tooShort=await render(user,multi.id,256);
assert.equal(tooShort.status,400);
assert.match(tooShort.error,/tokens/);
assert.deepEqual(load(multi.sftId),answerGroup);
assert.deepEqual(load(multi.cptId),rawGroup);
assert.deepEqual(callCounts(),beforeRender);
assert.equal(db.prepare('SELECT count(*) n FROM datasets').get().n,7);
const snapshot=()=>db.prepare('SELECT * FROM datasets ORDER BY id').all()
  .map(d=>[d,fs.readFileSync(d.file_path)]);
const saved=snapshot();
const list=async()=> (await jobRequest(user,'GET')).body.jobs.map(j=>j.id).sort();
const beforeDelete=await list();
assert.ok(beforeDelete.includes(multi.id));
assert.equal((await jobRequest(admin,'DELETE',multi.id)).status,404);
assert.equal((await jobRequest(user,'DELETE',multi.id+'/original')).status,405);
assert.equal((await jobRequest(user,'DELETE',multi.id)).status,200);
assert.deepEqual(await list(),beforeDelete.filter(id=>id!==multi.id));
assert.equal((await jobRequest(user,'GET',multi.id)).status,404);
assert.equal((await render(user,multi.id,2560)).status,404);
assert.deepEqual(snapshot(),saved);
const recovered=upload(anthology);
assert.equal(recovered.status,'done');
assert.equal(recovered.cptId,multi.cptId);
assert.equal(recovered.sftId,multi.sftId);
assert.equal((await render(user,multi.id,2560)).version.id,variant.version.id);
assert.deepEqual(await list(),beforeDelete);
assert.deepEqual(snapshot(),saved);
assert.deepEqual(callCounts(),beforeRender);
console.log('PASS delete only own inactive job, recover on identical upload, no changed files or extra calls');
console.log('PASS local budget rerender, owner, idempotency, provenance, no external calls, intact original pair');
console.log('PASS offline CSC, byte archive, access, structured review, faults, gap isolation, QC, tokenizer, atomic pairs and retries');
