import assert from 'node:assert/strict';
import test from 'node:test';
import {compareGpuNodes, gpuDisplayName, liveEngine} from '../src/lib/gpuLabels.ts';

test('numbered cards keep their places across disconnection and reconnect', () => {
  const card = n => ({id: 'wk_gpu-infer-' + n + '_host', name: 'gpu-infer-' + n});
  const other = {id:'wk_colab_l4_session', name:'Colab L4'};
  const display = rows => [...rows].sort(compareGpuNodes).map(w => gpuDisplayName(w.id, w.name));
  const connected = [card(3), other, card(10), card(1)];
  const offline = card(2);
  const expected = ['RTX 4090 · 01', 'RTX 4090 · 02', 'RTX 4090 · 03', 'RTX 4090 · 10', 'Colab L4'];
  assert.deepEqual(display([...connected, offline]), expected);
  assert.deepEqual(display([{...offline, status:'idle'}, ...connected.reverse()]), expected);
  assert.equal(gpuDisplayName(card(1).id, '训练卡', 'RTX 5090'), '训练卡');
});

test('training cards use their reported model and stable slot online and in the offline cache', () => {
  const id = 'wk_gpu-train-1_host';
  const label = gpuDisplayName(id, 'gpu-train-1', 'NVIDIA GeForce RTX 5090');
  assert.equal(label, 'RTX 5090 · 01');
  assert.equal(gpuDisplayName(id, label, 'RTX 5090'), label);
  assert.equal(gpuDisplayName('wk_gpu-train-1_newhost', 'gpu-train-1', 'RTX 5090'), label);
  assert.equal(gpuDisplayName('wk_gpu-train-2_host', 'gpu-train-2', 'NVIDIA GeForce RTX 5090 D'), 'RTX 5090 D · 02');
  assert.equal(gpuDisplayName(id, 'gpu-train-1'), 'gpu-train-1');
  assert.equal(gpuDisplayName(id, 'gpu-train-1', 'Unknown GPU'), 'gpu-train-1');
  assert.equal(gpuDisplayName('wk_custom_host', '自定义节点', 'RTX 5090'), '自定义节点');
});

test('only the live engine is shown, never the supported plot backend', () => {
  const w = {role:'infer', status:'inferring', plotEngine:'vllm'};
  assert.equal(liveEngine(w), '引擎待确认');
  assert.equal(liveEngine({...w,engine:'transformers',precision:'unloaded'}), '引擎待确认');
  assert.equal(liveEngine({...w,engine:'transformers',precision:'4bit'}), 'Transformers');
  assert.equal(liveEngine({...w,engine:'switching'}), '引擎切换中');
  assert.equal(liveEngine({...w,engine:'vllm',status:'idle'}), 'vLLM');
  assert.equal(liveEngine({...w,role:'train'}), '');
});
