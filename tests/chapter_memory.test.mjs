import assert from 'node:assert/strict';
import test from 'node:test';
import os from 'node:os';
import fs from 'node:fs';
import path from 'node:path';
process.env.EDDA_DATA_DIR=fs.mkdtempSync(path.join(os.tmpdir(),'DELETABLE-chapter-memory-'));
const {db}=await import('../server/db.mjs');
const {applyMemoryDiffToNovel,buildMemoryDiffExtractionMessages,compileSceneContext,
  getNovelMemoryBundle,indexChapterMemoryChunks,retrieveHybridHistoricalContext,
  saveNovelMemoryBundle}=await import('../server/memoryCompiler.mjs');

const userId='writer';
db.prepare("INSERT INTO users(id,username,display_name,password_hash,role,created_at) VALUES (?,'guest','guest','test','admin',1)").run(userId);
function story(id) {
  db.prepare('INSERT INTO novels(id,user_id,title,updated_at) VALUES (?,?,?,1)').run(id,userId,'合伙人');
  for(let n=1;n<=5;n++) db.prepare('INSERT INTO chapters(id,novel_id,user_id,number,title,content,updated_at) VALUES (?,?,?,?,?,?,1)')
    .run(id+n,id,userId,n,'第'+n+'章',n===1?'唐夕只给左茵看了一眼登记册。旧厂的钥匙藏在水井里，关于登记册的事情，她只说给左茵听过。画廊经理不知道钥匙的下落。':'');
  const novel=()=>db.prepare('SELECT * FROM novels WHERE id=?').get(id);
  const chapters=()=>db.prepare('SELECT * FROM chapters WHERE novel_id=? ORDER BY number').all(id);
  const apply=(n,diff)=>applyMemoryDiffToNovel({novel:novel(),userId,chapter:chapters()[n-1],diff});
  const compile=(n,opts={})=>compileSceneContext({novel:novel(),chapters:chapters(),userId,
    currentChapterNumber:n,scenePrompt:'唐夕问左茵登记册和钥匙的下落，画廊经理在场。',enableRetrieval:false,...opts});
  return {novel,chapters,apply,compile};
}

test('a rewrite sees pre-chapter knowledge, including the earlier version of a fact and relationship',async()=>{
  const {novel,chapters,apply,compile}=story('historical');
  apply(1,{summary:'唐夕已出示登记册。',characterUpdates:[{name:'左茵',currentState:'准备出门',relationships:'仅为同事'}],
    epistemicUpdates:[{factKey:'钥匙位置',factSummary:'藏在水井里',knownBy:['唐夕','左茵'],unknownBy:['画廊经理']}]});
  apply(3,{summary:'钥匙已转手。',characterUpdates:[{name:'左茵',currentState:'回到画廊',relationships:'成为合伙人'}],
    epistemicUpdates:[{factKey:'钥匙位置',factSummary:'经理拿到了钥匙',status:'public',knownBy:['画廊经理']}],
    newForeshadowing:[{title:'钥匙上的划痕'}]});
  // A partial update in the past must not import the latest relationship.
  apply(2,{characterUpdates:[{name:'左茵',currentState:'在车站'}]});
  const bundle=getNovelMemoryBundle('historical',userId);
  saveNovelMemoryBundle('historical',userId,{epistemicFacts:bundle.epistemicFacts});
  const earlier=(await compile(3,{fromChapterStart:true})).compiledMemoryText;
  assert.match(earlier,/藏在水井里/);
  assert.match(earlier,/不知情.*画廊经理/);
  assert.match(earlier,/仅为同事/);
  assert.doesNotMatch(earlier,/拿到了钥匙|成为合伙人|钥匙上的划痕/);
  const extraction=buildMemoryDiffExtractionMessages({novel:novel(),chapter:chapters()[1],memoryBundle:bundle});
  assert.match(extraction[1].content,/不知\[画廊经理\]/);
  assert.doesNotMatch(extraction[1].content,/钥匙上的划痕/);
  const after=(await compile(4)).compiledMemoryText;
  assert.match(after,/拿到了钥匙/);
  assert.match(after,/成为合伙人/);
});

test('draft, pending review and stale versions never enter chapter recall',async()=>{
  const {chapters,apply,compile}=story('hold');
  const idx=()=>indexChapterMemoryChunks({novelId:'hold',userId,chapter:chapters()[0]});
  const recall=()=>retrieveHybridHistoricalContext({novelId:'hold',userId,chapters:chapters(),
    currentChapterNumber:4,queryText:'登记册 唐夕 画廊经理',activeCharacters:['唐夕'],maxSnippets:3});
  apply(1,{summary:'旧摘要与账本',timelineEvents:[{summary:'把登记册交出'}],
    characterUpdates:[{name:'左茵',currentState:'在旧厂'}],
    epistemicUpdates:[{factKey:'消息来源',factSummary:'旧版事实',knownBy:['左茵']}]});
  assert.ok((await idx()).indexed);
  assert.ok((await recall()).snippets.length);
  for(const state of ['draft','review']){
    db.prepare("UPDATE chapters SET archive_state=? WHERE id='hold1'").run(state);
    assert.ok((await idx()).staleSkipped);
    assert.equal((await recall()).snippets.length,0);
    const context=await compile(2,{enableRetrieval:true});
    assert.doesNotMatch(context.compiledMemoryText,/旧摘要|旧版事实|水井|把登记册|在旧厂/);
  }
  db.prepare("UPDATE chapters SET archive_state='ready',content_version=2,content='换成新版本。' WHERE id='hold1'").run();
  assert.equal((await recall()).snippets.length,0);
  const actual=(await compile(2)).compiledMemoryText;
  assert.doesNotMatch(actual,/旧摘要|旧版事实|水井|把登记册|在旧厂/);
  assert.match(actual,/新版本/);
  apply(1,{summary:'重新归档'});
  assert.match((await compile(2)).compiledMemoryText,/重新归档/);
});

test('a failed memory write rolls back the entire set of related edits',()=>{
  const {apply,chapters,novel}=story('rollback');
  db.exec("CREATE TRIGGER test_fail BEFORE INSERT ON novel_timeline_events BEGIN SELECT RAISE(ABORT,'test rollback'); END");
  assert.throws(()=>apply(1,{summary:'不应保留',characterUpdates:[{name:'左茵',currentState:'回家'}],
    timelineEvents:[{summary:'不会发生'}]}),/test rollback/);
  assert.equal(chapters()[0].summary,'');
  assert.deepEqual(JSON.parse(novel().character_cards_json),[]);
  db.exec('DROP TRIGGER test_fail');
});


test('replacement withdraws the superseded chapter while preserving earlier, later and manually entered material',async()=>{
  const {novel,chapters,apply,compile}=story('revise');
  saveNovelMemoryBundle('revise',userId,{
    epistemicFacts:[{id:'fact-private',factKey:'联络点',factSummary:'画廊',introducedChapter:1,knownBy:['唐夕'],unknownBy:['经理']}],
    timelineEvents:[{id:'entry-private',chapterId:'revise2',chapterNumber:2,summary:'作者标记',source:'manual'}],
  });
  apply(1,{characterUpdates:[{name:'左茵',currentState:'在车站',relationships:'同事'}],
    newForeshadowing:[{title:'窗上的图案'}]});
  apply(2,{summary:'作废稿',foreshadowing:'钥匙和车票',characterUpdates:[
      {name:'左茵',currentState:'住院',relationships:'合伙人'},{name:'邓青',currentState:'乘飞机'}],
    epistemicUpdates:[{factKey:'联络点',factSummary:'咖啡店',knownBy:['经理'],status:'public'},
      {factKey:'暗号',factSummary:'手帕',knownBy:['邓青']}],
    foreshadowingUpdates:[{title:'窗上的图案',status:'resolved',resolutionNote:'找到刻字'}],
    newForeshadowing:[{title:'旧车票'}],timelineEvents:[{summary:'拿走钥匙'}]});
  apply(4,{characterUpdates:[{name:'左茵',currentState:'在北站'}],epistemicUpdates:[{factKey:'联络点',factSummary:'茶坊',knownBy:['唐夕']}]});
  const current=(await compile(3)).compiledMemoryText;
  assert.match(current,/住院/);
  assert.match(current,/咖啡店/);
  db.prepare("UPDATE chapters SET content_version=2,content='两人决定散步。' WHERE id='revise2'").run();
  const request=buildMemoryDiffExtractionMessages({novel:novel(),chapter:chapters()[2],memoryBundle:getNovelMemoryBundle('revise',userId),chapters:chapters()});
  assert.doesNotMatch(request[1].content,/旧车票|邓青|暗号|咖啡店/);
  const result=apply(2,{summary:'两人决定散步。',timelineEvents:[]});
  assert.equal(chapters()[1].foreshadowing,'');
  const after=(await compile(3)).compiledMemoryText;
  assert.match(after,/在车站/);
  assert.match(after,/同事/);
  assert.match(after,/联络点（画廊）/);
  assert.doesNotMatch(after,/住院|合伙人|咖啡店|手帕|邓青|拿走钥匙|旧车票|在北站|茶坊/);
  assert.equal(result.foreshadowingItems[0].status,'open');
  assert.deepEqual(result.memoryBundle.timelineEvents.map(e=>e.summary),['作者标记']);
  const future=(await compile(5)).compiledMemoryText;
  assert.match(future,/在北站/);
  assert.match(future,/茶坊/);
  assert.doesNotMatch(future,/住院|合伙人|手帕/);
});
test('future characters, auto facts and deleted chapter states cannot leak after renumbering', async()=>{
  const {apply,compile}=story('erase');
  apply(2,{characterUpdates:[{name:'独立新角色',currentState:'在阁楼'}],epistemicUpdates:[{factKey:'旧钟',factSummary:'钟在阁楼',knownBy:['唐夕']}]});
  assert.doesNotMatch((await compile(2,{fromChapterStart:true})).compiledMemoryText,/独立新角色|阁楼/);
  const {deleteChapterAndRemapMemory}=await import('../server/memoryCompiler.mjs');
  assert.equal(deleteChapterAndRemapMemory('erase2',userId).ok,true);
  assert.doesNotMatch((await compile(3)).compiledMemoryText,/独立新角色|阁楼/);
  assert.equal(getNovelMemoryBundle('erase',userId).epistemicFacts.length,0);
});
