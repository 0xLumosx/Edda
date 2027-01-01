import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
process.env.EDDA_DATA_DIR=fs.mkdtempSync(path.join(os.tmpdir(),'DELETABLE-anthology-'));
const {detectWorks,sectionRows,paragraphs,groupBook,groupAnswers}=await import('../server/anthology.mjs');
const {cleanRawNovelText}=await import('../server/datasets.mjs');
const {rememberPlot}=await import('../server/plotStore.mjs');
const {partitionWorks}=await import('../server/workCorpus.mjs');

const names=['青石巷','城里的雨','边城的雪','河边'];
const body=i=>Array.from({length:15},(_,n)=>'他在'+names[i]+'等着，窗外响起了'+String.fromCharCode(0x4ee0+n)+'声。').join('');
const prose=names.map((s,i)=>'《'+s+'》\n'+body(i)).join('\n');
const split=raw=>{
  const clean=cleanRawNovelText(raw,{enabled:true,reviewOCR:true}).text;
  const lines=paragraphs(clean);
  const starts=detectWorks(lines,raw,'合集');
  return {lines,starts,...sectionRows(lines,starts)};
};
test('title list is not treated as separate works and the first title survives cleaning',()=>{
  const o=split('目录\n'+names.join('\n')+'\n\n'+prose);
  assert.deepEqual(o.bounds.map(b=>b.name),names);
  assert.ok(o.rows.every(r=>r.gapBefore && !r.text.includes('《')));
});
test('ordered chapters belong to one novel; a restart and separators suggest editable boundaries',()=>{
  const parts=names.map((s,i)=>'第'+['一','二','三','四'][i]+'章 '+s+'\n'+body(i));
  const lines=paragraphs(parts.join('\n'));
  assert.equal(detectWorks(lines,'','长篇').length,1);
  const reset=paragraphs(parts.slice(0,2).join('\n')+'\n第一章 春天\n'+body(2));
  const detected=detectWorks(reset,'','长篇');
  assert.equal(detected.length,2);
  assert.match(detected[1].reason,/存疑/);
  const merged=sectionRows(reset,detected.slice(0,1));
  assert.equal(merged.bounds.length,1);
  assert.ok(merged.rows.some(r=>r.text.includes('边城的雪')));
  const other=paragraphs(body(0)+'\n***\n'+body(1));
  assert.equal(detectWorks(other,'','短篇').length,2);
  assert.throws(()=>sectionRows(other,[{line:2,name:'无效'}]),/首篇/);
});
test('same plan for both stages, no test provenance in either, no duplicate works',()=>{
  const x=split(prose);
  const {rows,group}=groupBook(x.rows,'abc');
  assert.equal(group.works.length,4);
  assert.equal(rows.length,3);
  const hold=group.works.find(w=>w.split==='test');
  assert.ok(rows.every(r=>r.gapBefore && !r.text.includes(hold.name)));
  const records=rows.map(({text},index)=>({messages:[{role:'assistant',content:text}],
    sftBudget:{task:'rewrite',tokens:541,targetModel:'Qwen/Qwen3-14B',
      plotId:rememberPlot({index,prose:text,id:'cpt'},'rewrite',{}, {})}}));
  const paired=groupAnswers(records,rows,group);
  assert.deepEqual(paired.map(r=>r.edda.split),rows.map(r=>r.edda.split));
  assert.deepEqual(paired.map(r=>r.edda.work),rows.map(r=>r.edda.work));
  assert.equal(paired[0].edda.plan,rows[0].edda.plan);
  assert.throws(()=>groupAnswers([records[0]],rows,group),/分区/);
  const bad=split(prose+'\n《副本》\n'+body(1));
  assert.ok(bad.bounds.at(-1).duplicate);
  assert.throws(()=>groupBook(bad.rows,'abc'),/重复/);
});
test('two confirmed works stay ungrouped and can later be joined with another source',()=>{
  const {lines,starts}=split(prose);
  const {rows}=sectionRows(lines.slice(0,4),starts.slice(0,2));
  assert.equal(groupBook(rows,'abc').group,undefined);
  const {works}=partitionWorks([{id:'two',rows,format:'text_cpt'},
    {id:'one',format:'text_cpt',name:names[2],rows:[{text:body(2)}]}]);
  assert.equal(works.length,3);
});

test('a very short or empty remainder cannot become a whole validation work',()=>{
  const {rows}=split(prose);
  rows[2].text='校对后仅剩一小句。';
  const partial=groupBook(rows.slice(0,3),'a');
  assert.equal(partial.group,undefined);
  assert.deepEqual(partial.shortWorks,[names[2]]);
  const ready=groupBook(rows,'b');
  assert.ok(ready.group && ready.group.works.length===3);
  assert.ok(ready.rows.every(row=>row.bookWork.name!==names[2]));
});

test('a prologue and first chapter stay together and plain titles before new numbering are detected',()=>{
  const lines=['序幕',body(0),'第一章 出发',body(1),'第二章 晚风',body(2),'潮汐','一',body(3),'归途','1',body(1)];
  const starts=detectWorks(lines,['港口',...lines].join('\n'),'短篇选');
  assert.deepEqual(starts.map(s=>[s.name,s.line,s.heading]),[['港口',1,false],['潮汐',7,true],['归途',10,true]]);
  const anthology=sectionRows(lines,starts);
  assert.equal(anthology.bounds.length,3);
  assert.ok(anthology.rows.every(r=>!r.text.includes('潮汐')&&!r.text.includes('归途')));
  assert.equal(detectWorks(['楔子',body(0),'第一回',body(1),'第二回',body(2)],'','武侠').length,1);
});

test('a signed preface before chapter one does not split a novel',()=>{
  for(const date of ['二〇一三年十二月','1998年 6 月 12 日','一九七六年秋']) {
    const lines=['前言',body(0),date,'第一章 出发',body(1)];
    assert.equal(detectWorks(lines,lines.join('\n'),'单部小说').length,1);
  }
  assert.equal(detectWorks([body(0),'《二〇二四年》','一',body(1)],'','有明确篇名').length,2);
});
