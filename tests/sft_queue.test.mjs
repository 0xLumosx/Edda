import test from 'node:test';
import assert from 'node:assert/strict';
import {setImmediate as turn} from 'node:timers/promises';
import {SftQueue} from '../server/sftQueue.mjs';

test('FIFO spans books and standalone datasets, filters owners and removes waiting tasks immediately',async()=>{
  const queue=new SftQueue(), events=[], release=Promise.withResolvers();
  const add=(key,userId,run)=>{
    const controller=new AbortController();
    queue.enqueue({key,controller,userId,describe:()=>({id:key}),
      run:async()=>{events.push(key);await run?.();},cancelled:()=>events.push(key+' cancelled')});
    return controller;
  };
  add('book:a','a',()=>release.promise);
  const b=add('dataset:b','b');
  add('book:c','b');
  add('dataset:d','a');
  assert.throws(()=>add('book:a','b'),/已提交/);
  await turn();
  assert.deepEqual(events,['book:a']);
  assert.deepEqual(queue.forUser('b').items.map(i=>[i.id,i.position]),[['dataset:b',1],['book:c',2]]);
  b.abort();
  assert.equal(queue.ahead('book:c'),1);
  assert.equal(queue.size,3);
  release.resolve();
  for (let i=0;i<5;i++) await turn();
  assert.deepEqual(events,['book:a','dataset:b cancelled','book:c','dataset:d']);
  assert.equal(queue.size,0);
});

test('an active abort holds the slot until prior calls settle, including a failure in cleanup',async()=>{
  const queue=new SftQueue(),release=Promise.withResolvers(),ctrl=new AbortController();
  const events=[];
  queue.enqueue({key:'first',controller:ctrl,run:async()=>{
    events.push('start');
    await release.promise;
    events.push('drained');
    throw Error('fixture');
  }});
  queue.enqueue({key:'second',controller:new AbortController(),run:()=>events.push('next')});
  await turn();ctrl.abort();await turn();
  assert.deepEqual(events,['start']);
  assert.equal(queue.size,2);
  release.resolve();await turn();await turn();
  assert.deepEqual(events,['start','drained','next']);
  assert.equal(queue.size,0);
});
