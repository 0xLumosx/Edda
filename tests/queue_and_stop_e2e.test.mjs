import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import net from 'node:net';
import { spawn } from 'node:child_process';
import { WebSocket } from 'ws';

function getFreePort() {
  return new Promise((resolve, reject) => {
    const srv = net.createServer();
    srv.listen(0, '127.0.0.1', () => {
      const addr = srv.address();
      srv.close(() => resolve(addr.port));
    });
    srv.on('error', reject);
  });
}

async function waitForServer(baseUrl, timeoutMs = 10_000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    try {
      const res = await fetch(`${baseUrl}/api/ping`);
      if (res.ok) return;
    } catch {
      // retry
    }
    await new Promise((r) => setTimeout(r, 100));
  }
  throw new Error(`Server did not start at ${baseUrl}`);
}

class MockWorker {
  constructor(wsUrl, opts = {}) {
    this.wsUrl = wsUrl;
    this.workerId = opts.workerId || 'wk_test_gpu0';
    this.bootId = opts.bootId || 'boot_test_1';
    this.name = opts.name || 'test-gpu-0';
    this.role = opts.role || 'train';
    this.received = [];
    this.waiters = [];
    this.seq = 0;
    this.ws = null;
  }

  async connect({ status = 'idle', activeRunId = null } = {}) {
    return new Promise((resolve, reject) => {
      const ws = new WebSocket(this.wsUrl);
      this.ws = ws;
      ws.on('open', () => {
        ws.send(
          JSON.stringify({
            type: 'register',
            workerId: this.workerId,
            bootId: this.bootId,
            name: this.name,
            role: this.role,
            engine: 'transformers',
            gpuName: 'NVIDIA RTX 5090',
            vramTotalMb: 32768,
            baseModel: 'Qwen/Qwen3-14B',
            status,
            activeRunId,
            loadedLoras: [],
          })
        );
        resolve();
      });
      ws.on('message', (raw) => {
        const msg = JSON.parse(raw.toString('utf8'));
        this.received.push(msg);
        for (let i = this.waiters.length - 1; i >= 0; i--) {
          const w = this.waiters[i];
          if (w.pred(msg)) {
            clearTimeout(w.timer);
            this.waiters.splice(i, 1);
            w.resolve(msg);
          }
        }
      });
      ws.on('error', reject);
    });
  }

  waitForMessage(pred, timeoutMs = 5000) {
    const existingIdx = this.received.findIndex(pred);
    if (existingIdx !== -1) {
      const [found] = this.received.splice(existingIdx, 1);
      return Promise.resolve(found);
    }
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        const idx = this.waiters.findIndex((w) => w.timer === timer);
        if (idx !== -1) this.waiters.splice(idx, 1);
        reject(new Error(`Timed out waiting for worker WS message. Received so far: ${JSON.stringify(this.received)}`));
      }, timeoutMs);
      this.waiters.push({ pred, resolve, timer });
    });
  }

  sendReliable(payload) {
    this.seq += 1;
    this.ws.send(
      JSON.stringify({
        ...payload,
        eventSeq: this.seq,
        bootId: this.bootId,
        eventTs: Date.now(),
      })
    );
  }

  close() {
    return new Promise((resolve) => {
      if (!this.ws || this.ws.readyState === WebSocket.CLOSED) return resolve();
      this.ws.once('close', () => resolve());
      this.ws.close();
    });
  }
}

test('E2E queue & stop lifecycle: force-delete deadlock, HTTP 410 abort, graceful stop transitional state, disconnect/reconnect races, no status overwrite', async () => {
  const tmpDataDir = fs.mkdtempSync(path.join(os.tmpdir(), 'edda-e2e-'));
  const port = await getFreePort();
  const baseUrl = `http://127.0.0.1:${port}`;
  const workerToken = 'test_wk_token_e2e_12345';

  const child = spawn(process.execPath, ['server/index.mjs'], {
    cwd: process.cwd(),
    env: {
      ...process.env,
      EDDA_PORT: String(port),
      EDDA_HOST: '127.0.0.1',
      EDDA_DATA_DIR: tmpDataDir,
      EDDA_WORKER_TOKEN: workerToken,
      EDDA_WORKER_GRACE_MS: '1200',
    },
    stdio: ['ignore', 'pipe', 'pipe'],
  });

  let serverLogs = '';
  child.stdout.on('data', (d) => (serverLogs += d.toString()));
  child.stderr.on('data', (d) => (serverLogs += d.toString()));

  let worker = null;
  try {
    await waitForServer(baseUrl);

    // 1. Bootstrap admin user & session cookie
    const regRes = await fetch(`${baseUrl}/api/auth/register`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ username: 'admin', displayName: 'Admin', password: 'password123' }),
    });
    assert.equal(regRes.status, 200, `register failed: ${await regRes.text()}`);
    const setCookie = regRes.headers.get('set-cookie') || '';
    const cookie = setCookie.split(';')[0];
    assert.ok(cookie.includes('='), 'expected session cookie');

    const api = async (method, urlPath, body = null) => {
      const res = await fetch(`${baseUrl}${urlPath}`, {
        method,
        headers: {
          Cookie: cookie,
          ...(body ? { 'Content-Type': 'application/json' } : {}),
        },
        ...(body ? { body: JSON.stringify(body) } : {}),
      });
      const json = await res.json().catch(() => ({}));
      return { status: res.status, data: json };
    };

    // 2. Upload a small SFT dataset
    const dsRes = await api('POST', '/api/datasets', {
      name: 'e2e_sft',
      filename: 'e2e.jsonl',
      content: [
        JSON.stringify({ instruction: '写雪夜', output: '雪夜安静，灯影落进窗纸。' }),
        JSON.stringify({ instruction: '写码头', output: '雾里的铁皮门吱呀一声推开。' }),
      ].join('\n'),
    });
    assert.equal(dsRes.status, 200);
    const datasetId = dsRes.data.dataset.id;

    // 3. Connect mock GPU training worker
    worker = new MockWorker(`ws://127.0.0.1:${port}/ws/worker?token=${workerToken}`);
    await worker.connect({ status: 'idle' });

    const createRun = async (name) => {
      const r = await api('POST', '/api/runs', {
        name,
        datasetId,
        baseModel: 'Qwen/Qwen3-14B',
        trainMethod: 'sft_lora',
        config: { epochs: 1, maxSteps: 10 },
      });
      assert.equal(r.status, 200, `createRun ${name} failed: ${JSON.stringify(r.data)}`);
      return r.data.run;
    };

    // ───────── Scenario 1: Force-delete running job -> discard=true + HTTP 410 + orphan cleanup + auto-dispatch run2 ─────────
    const run1 = await createRun('Run-1-ForceDelete');
    const start1 = await worker.waitForMessage((m) => m.type === 'train_start' && m.runId === run1.id);
    assert.equal(start1.runId, run1.id);
    const key1 = start1.adapterKey;

    const run2 = await createRun('Run-2-GracefulStop');
    const run3 = await createRun('Run-3-FailDeleted');

    // Create a fake orphan local archive & chunk dir for run1 before force-delete
    const lorasDir = path.join(tmpDataDir, 'loras');
    fs.mkdirSync(path.join(lorasDir, `${key1}.chunks`), { recursive: true });
    fs.writeFileSync(path.join(lorasDir, `${key1}.tar.gz`), 'orphan-data');

    const del1 = await api('DELETE', `/api/runs/${run1.id}?force=1`);
    assert.equal(del1.status, 200);

    // Worker must receive train_stop with discard: true
    const stop1 = await worker.waitForMessage((m) => m.type === 'train_stop' && m.runId === run1.id);
    assert.equal(stop1.discard, true, 'force-delete must send discard: true to worker');

    // Orphan archive must be purged immediately
    assert.equal(fs.existsSync(path.join(lorasDir, `${key1}.tar.gz`)), false);
    assert.equal(fs.existsSync(path.join(lorasDir, `${key1}.chunks`)), false);

    // Upload endpoints for deleted run1 must immediately return HTTP 410 Gone
    const status410 = await fetch(`${baseUrl}/api/worker/loras/${key1}/upload-status?token=${workerToken}`);
    assert.equal(status410.status, 410, 'upload-status for deleted run must return 410 Gone');
    const chunk410 = await fetch(
      `${baseUrl}/api/worker/loras/${key1}/upload-chunk?index=0&total=2&token=${workerToken}`,
      { method: 'POST', body: Buffer.from('abc') }
    );
    assert.equal(chunk410.status, 410, 'upload-chunk for deleted run must return 410 Gone');
    const upload410 = await fetch(`${baseUrl}/api/worker/loras/${key1}/upload?token=${workerToken}`, {
      method: 'POST',
      body: Buffer.from('abc'),
    });
    assert.equal(upload410.status, 410, 'upload for deleted run must return 410 Gone');

    // Simulate an in-flight stale telemetry(idle) packet arriving right after force-delete:
    // hub MUST NOT prematurely release worker & double-dispatch run2 before train_stopped(run1)!
    worker.ws.send(
      JSON.stringify({
        type: 'telemetry',
        status: 'idle',
        activeRunId: null,
        gpuUtil: 0,
        vramUsedMb: 512,
        vramTotalMb: 32768,
        loadedLoras: [],
      })
    );
    await new Promise((r) => setTimeout(r, 150));
    const runsDuringAbort = await api('GET', '/api/runs');
    assert.equal(
      runsDuringAbort.data.runs.find((r) => r.id === run2.id).status,
      'queued',
      'stale telemetry(idle) during force-delete handoff must NOT double-dispatch run2 onto busy GPU'
    );

    // Simulate an orphan file recreated right before train_stopped arrives for deleted run1
    fs.writeFileSync(path.join(lorasDir, `${key1}.tar.gz`), 'late-orphan');
    worker.sendReliable({ type: 'train_stopped', runId: run1.id, adapterKey: key1, discarded: true });

    // Worker MUST NOT deadlock — Hub must release worker and immediately dispatch run2!
    const start2 = await worker.waitForMessage((m) => m.type === 'train_start' && m.runId === run2.id);
    assert.equal(start2.runId, run2.id);
    assert.equal(fs.existsSync(path.join(lorasDir, `${key1}.tar.gz`)), false, 'late orphan archive must be cleaned');

    // A stale duplicate train_stopped for run1 arriving AFTER run2 started must NOT release run2!
    worker.sendReliable({ type: 'train_stopped', runId: run1.id });
    await new Promise((r) => setTimeout(r, 150));
    const runsAfterStale = await api('GET', '/api/runs');
    const run2State = runsAfterStale.data.runs.find((r) => r.id === run2.id);
    const run3State = runsAfterStale.data.runs.find((r) => r.id === run3.id);
    assert.equal(run2State.status, 'running');
    assert.equal(run3State.status, 'queued', 'stale event for run1 must not prematurely dispatch run3');

    // ───────── Scenario 2: Graceful manual stop -> stopping=true UI feedback + upload allowed (200) + auto-dispatch run3 ─────────
    const stop2Res = await api('POST', `/api/runs/${run2.id}/stop`);
    assert.equal(stop2Res.status, 200);
    assert.equal(stop2Res.data.stopping, true);

    const stop2Msg = await worker.waitForMessage((m) => m.type === 'train_stop' && m.runId === run2.id);
    assert.equal(stop2Msg.discard, false, 'manual graceful stop must preserve weights (discard: false)');

    const runsWhileStopping = await api('GET', '/api/runs');
    const run2StoppingRow = runsWhileStopping.data.runs.find((r) => r.id === run2.id);
    assert.equal(run2StoppingRow.status, 'running');
    assert.equal(run2StoppingRow.stopping, true, 'API must report stopping=true while worker saves/uploads weights');

    // Graceful stop upload-chunk MUST succeed (HTTP 200, NOT 410)
    const key2 = start2.adapterKey;
    const okChunk = await fetch(
      `${baseUrl}/api/worker/loras/${key2}/upload-chunk?index=0&total=1&token=${workerToken}`,
      { method: 'POST', body: Buffer.from('valid-lora-bytes') }
    );
    assert.equal(okChunk.status, 200, 'graceful stop upload-chunk must return 200 OK');

    worker.sendReliable({
      type: 'train_stopped',
      runId: run2.id,
      adapterKey: key2,
      storageType: 'local',
      storageUri: `local://${key2}.tar.gz`,
      sizeMb: 1.2,
    });

    const start3 = await worker.waitForMessage((m) => m.type === 'train_start' && m.runId === run3.id);
    assert.equal(start3.runId, run3.id);
    const detail2 = await api('GET', `/api/runs/${run2.id}`);
    assert.equal(detail2.data.run.status, 'stopped');
    assert.equal(detail2.data.run.stopping, false);
    assert.equal(detail2.data.adapter.adapterKey, key2);

    // ───────── Scenario 3: Force-delete + worker sends train_failed for deleted run -> must still dispatch run4 ─────────
    const run4 = await createRun('Run-4-DisconnectStop');
    const run5 = await createRun('Run-5-DisconnectDelete');
    const run6 = await createRun('Run-6-FinalQueued');

    const del3 = await api('DELETE', `/api/runs/${run3.id}?force=1`);
    assert.equal(del3.status, 200);
    await worker.waitForMessage((m) => m.type === 'train_stop' && m.runId === run3.id && m.discard === true);
    worker.sendReliable({ type: 'train_failed', runId: run3.id, error: 'Subprocess aborted' });

    const start4 = await worker.waitForMessage((m) => m.type === 'train_start' && m.runId === run4.id);
    assert.equal(start4.runId, run4.id);

    // ───────── Scenario 4: WS drop -> user clicks stop while offline -> reconnect -> re-sends train_stop + blocks complete overwrite ─────────
    await worker.close();
    await new Promise((r) => setTimeout(r, 150));

    const stop4Offline = await api('POST', `/api/runs/${run4.id}/stop`);
    assert.equal(stop4Offline.status, 200);
    assert.equal(stop4Offline.data.status, 'stopped');

    // Worker reconnects still training run4!
    await worker.connect({ status: 'training', activeRunId: run4.id });
    const reSentStop4 = await worker.waitForMessage((m) => m.type === 'train_stop' && m.runId === run4.id);
    assert.equal(reSentStop4.runId, run4.id, 'hub must re-send train_stop when worker reconnects on a stopped run');

    // Even if worker had just finished last step and emits train_complete(run4), hub MUST NOT overwrite stopped -> completed!
    worker.sendReliable({
      type: 'train_complete',
      runId: run4.id,
      adapterKey: start4.adapterKey,
      storageType: 'local',
      storageUri: `local://${start4.adapterKey}.tar.gz`,
    });

    const start5 = await worker.waitForMessage((m) => m.type === 'train_start' && m.runId === run5.id);
    assert.equal(start5.runId, run5.id);

    const detail4 = await api('GET', `/api/runs/${run4.id}`);
    assert.equal(detail4.data.run.status, 'stopped', 'train_complete must NEVER overwrite stopped back to completed');

    // ───────── Scenario 5: WS drop -> user force-deletes run5 while offline -> reconnect -> sends train_stop(discard=true) -> dispatches run6 ─────────
    await worker.close();
    await new Promise((r) => setTimeout(r, 150));

    const del5Offline = await api('DELETE', `/api/runs/${run5.id}?force=1`);
    assert.equal(del5Offline.status, 200);

    await worker.connect({ status: 'training', activeRunId: run5.id });
    const reSentDiscard5 = await worker.waitForMessage((m) => m.type === 'train_stop' && m.runId === run5.id);
    assert.equal(reSentDiscard5.discard, true, 'hub must send discard: true when worker reconnects on a deleted run');

    worker.sendReliable({ type: 'train_stopped', runId: run5.id, discarded: true });
    const start6 = await worker.waitForMessage((m) => m.type === 'train_start' && m.runId === run6.id);
    assert.equal(start6.runId, run6.id);

    // ───────── Scenario 6: Worker fails after disconnect grace timeout -> reconnects on failed run -> sends discard=true, returns 410, preserves failed status & errorMsg, dispatches run7 ─────────
    const run7 = await createRun('Run-7-AfterFailedReconnect');
    await worker.close();

    // Wait for disconnect grace timeout (EDDA_WORKER_GRACE_MS=1200 in this test -> run6 becomes 'failed')
    const failDeadline = Date.now() + 4000;
    let run6AfterGrace = null;
    while (Date.now() < failDeadline) {
      const d = await api('GET', `/api/runs/${run6.id}`);
      if (d.data.run?.status === 'failed') {
        run6AfterGrace = d.data.run;
        break;
      }
      await new Promise((r) => setTimeout(r, 120));
    }
    assert.ok(run6AfterGrace, 'run6 should become failed after disconnect grace timeout');
    assert.ok(run6AfterGrace.errorMsg, 'run6 should have disconnect errorMsg');

    // Upload for failed run6 must immediately return 410 Gone
    const fail410 = await fetch(`${baseUrl}/api/worker/loras/${start6.adapterKey}/upload-status?token=${workerToken}`);
    assert.equal(fail410.status, 410, 'upload-status for failed run must return 410 Gone');

    // Zombie worker reconnects still running run6 -> hub must send discard=true & NOT overwrite failed -> stopped
    await worker.connect({ status: 'training', activeRunId: run6.id });
    const stopFailed6 = await worker.waitForMessage((m) => m.type === 'train_stop' && m.runId === run6.id);
    assert.equal(stopFailed6.discard, true, 'reconnecting on an already-failed run must instruct discard=true');

    worker.sendReliable({ type: 'train_stopped', runId: run6.id, adapterKey: start6.adapterKey, discarded: true });
    const start7 = await worker.waitForMessage((m) => m.type === 'train_start' && m.runId === run7.id);
    assert.equal(start7.runId, run7.id);

    const detail6Final = await api('GET', `/api/runs/${run6.id}`);
    assert.equal(detail6Final.data.run.status, 'failed', 'train_stopped must NEVER overwrite failed back to stopped');
    assert.ok(detail6Final.data.run.errorMsg, 'train_stopped must preserve errorMsg on failed run');
  } catch (err) {
    console.error('Server logs on failure:\n', serverLogs);
    throw err;
  } finally {
    if (worker) await worker.close().catch(() => {});
    child.kill('SIGTERM');
    await new Promise((r) => child.once('exit', () => r()));
    fs.rmSync(tmpDataDir, { recursive: true, force: true });
  }
});
