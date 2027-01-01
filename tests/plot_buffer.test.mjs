import test from 'node:test';
import assert from 'node:assert/strict';
import {setTimeout as delay} from 'node:timers/promises';
import {dispatchPlots,bufferSize,plotAdded} from '../server/plotBuffer.mjs';

function book(name,slots,n=0) {
  const tasks=new Map(),started=[],calls=new Map();
  function run(id,signal) {
    assert.ok(!calls.has(id));
    started.push(id);
    const {promise,resolve}=Promise.withResolvers();
    const done=()=>{tasks.delete(id);calls.delete(id);resolve();};
    calls.set(id,done);
    signal.addEventListener('abort',done,{once:true});
    return promise;
  }
  return {bookName:name,controller:new AbortController(),schedule:{draftAhead:true},
    hasScenes:()=>true,started,calls,produced:0,
    add(id,retry=false){tasks.set(id,{id,retry});plotAdded();},
    lane:{capacity:()=>slots.value,check:()=>{},counts:()=>({n:tasks.size}),
      take:(limit,r)=>[...tasks.values()].filter(t=>t.retry===r).slice(0,limit),
      consume:(t,s)=>run(t.id,s),
      async *spares(){for(let i=0;i<n;i++)yield {run:s=>run(name+i,s)};}}};
}
async function until(check) {
  for(let i=0;i<75;i++) {if(check())return;await delay(2);}
  assert.fail('No wake before the 500ms watchdog');
}
function launch(t,entries,background=new Set()) {
  const c=new AbortController(),state={};
  const p=dispatchPlots({signal:c.signal,state,entries:()=>entries,background});
  t.after(async()=>{c.abort();await assert.rejects(p,{name:'AbortError'});});
  return state;
}
test('new rows wake a single long request, all three nodes can fill without waiting for it',async t=>{
  const a=book('a',{value:24});
  a.add('slow');launch(t,[a]);
  await until(()=>a.started.length===1);
  for(let i=0;i<40;i++)a.add(i);
  await until(()=>a.started.length===24);
  assert.ok(a.calls.has('slow'));
  assert.equal(new Set(a.started).size,24);
});
test('retry gets next slot before initial and before ordered local previews',async t=>{
  const slots={value:3},a=book('a',slots),b=book('b',slots,3),c=book('c',slots,5);
  a.add('slow');
  launch(t,[a,b,c]);
  await until(()=>b.started.length===2);
  a.add('initial');a.add('retry',true);
  b.calls.get('b1')();
  await until(()=>a.started.length===2);
  assert.deepEqual(a.started,['slow','retry']);
  b.calls.get('b0')();
  await until(()=>a.started.length===3);
  assert.deepEqual(a.started,['slow','retry','initial']);
  assert.deepEqual(c.started,[]);
  a.calls.get('initial')();
  await until(()=>b.started.length===3);
  a.calls.get('retry')();
  await until(()=>c.started.length===1);
  assert.deepEqual(c.started,['c0']);
});
test('review claims buffered work, a pause excludes later entries, and an offline pool can rejoin',async t=>{
  const slots={value:0},a=book('a',slots),b=book('b',slots,10),c=book('c',slots,7);
  const list=[a,b,c],blocked=new Set();
  launch(t,list,blocked);
  await delay(10);assert.equal(b.started.length,0);
  slots.value=1;plotAdded();
  await until(()=>b.started.length===1);
  blocked.add(b);list.pop();b.calls.get('b0')();
  await delay(20);assert.deepEqual(b.started,['b0']);assert.equal(c.started.length,0);
  a.add('restored');await until(()=>a.started.length===1);
});
test('disabled preview and another batch never provide fill work',async t=>{
  const slots={value:2},a=book('a',slots),b=book('b',slots,3);
  a.schedule.draftAhead=false;
  launch(t,[a,b]);await delay(20);assert.equal(b.started.length,0);
});
test('bounded reserve scales with eligible slots and actual completions',()=>{
  assert.deepEqual([bufferSize(0,99),bufferSize(8,0),bufferSize(24,38),bufferSize(24,200),bufferSize(8,200)],[0,8,62,96,32]);
});
