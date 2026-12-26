import crypto from 'node:crypto';
import { WebSocketServer } from 'ws';
import { db, getSetting, getStorageConfigForWorker } from './db.mjs';

const MAX_TELEMETRY_POINTS = 120;

class WorkerHub {
  constructor() {
    /** @type {Map<string, any>} */
    this.workers = new Map();
    /** @type {Map<string, Set<import('node:http').ServerResponse>>} */
    this.sseClientsByUser = new Map();
    /** @type {Map<string, any>} */
    this.activeInferences = new Map();
  }

  attach(httpServer) {
    this.wss = new WebSocketServer({ noServer: true, maxPayload: 16 * 1024 * 1024 });

    httpServer.on('upgrade', (req, socket, head) => {
      const urlObj = new URL(req.url || '/', `http://${req.headers.host || '127.0.0.1'}`);
      if (urlObj.pathname !== '/ws/worker') {
        socket.destroy();
        return;
      }
      const token =
        urlObj.searchParams.get('token') ||
        String(req.headers.authorization || '').replace(/^Bearer\s+/i, '').trim();
      const expected = getSetting('worker_token');
      if (!token || token !== expected) {
        socket.write('HTTP/1.1 401 Unauthorized\r\n\r\n');
        socket.destroy();
        return;
      }

      this.wss.handleUpgrade(req, socket, head, (ws) => {
        this.handleWorkerSocket(ws);
      });
    });
  }

  handleWorkerSocket(ws) {
    let workerId = null;

    ws.on('message', (raw) => {
      let msg;
      try {
        msg = JSON.parse(raw.toString('utf8'));
      } catch {
        return;
      }

      const type = msg?.type;
      if (type === 'register') {
        workerId = String(msg.workerId || `wk_${crypto.randomBytes(4).toString('hex')}`);
        const prev = this.workers.get(workerId);
        const worker = {
          id: workerId,
          ws,
          name: String(msg.name || workerId),
          role: ['both', 'train', 'infer'].includes(msg.role) ? msg.role : 'both',
          gpuName: String(msg.gpuName || 'Unknown GPU'),
          vramTotalMb: Number(msg.vramTotalMb || 0),
          computeCap: String(msg.computeCap || ''),
          baseModel: String(msg.baseModel || 'Qwen/Qwen3-8B'),
          precision: String(msg.precision || ''),
          status: String(msg.status || 'idle'),
          activeRunId: null,
          activeRunUserId: null,
          loadedLoras: Array.isArray(msg.loadedLoras) ? msg.loadedLoras : [],
          connectedAt: Date.now(),
          lastSeenAt: Date.now(),
          telemetryHistory: prev?.telemetryHistory || [],
          latestTelemetry: prev?.latestTelemetry || null,
        };
        this.workers.set(workerId, worker);
        console.log(`[Edda Hub] Worker connected: ${worker.name} (${worker.gpuName}, role=${worker.role})`);
        this.broadcastWorkersToAll();
        this.dispatchQueue();
        return;
      }

      if (!workerId) return;
      const worker = this.workers.get(workerId);
      if (!worker) return;
      worker.lastSeenAt = Date.now();

      if (type === 'telemetry') {
        worker.status = String(msg.status || worker.status);
        if (Array.isArray(msg.loadedLoras)) worker.loadedLoras = msg.loadedLoras;
        if (msg.precision) worker.precision = String(msg.precision);
        if (msg.baseModel) worker.baseModel = String(msg.baseModel);
        const point = {
          ts: Date.now(),
          gpuUtil: Number(msg.gpuUtil ?? 0),
          vramUsedMb: Number(msg.vramUsedMb ?? 0),
          vramTotalMb: Number(msg.vramTotalMb ?? worker.vramTotalMb),
          tempC: msg.tempC != null ? Number(msg.tempC) : null,
          powerW: msg.powerW != null ? Number(msg.powerW) : null,
        };
        worker.latestTelemetry = point;
        worker.telemetryHistory.push(point);
        if (worker.telemetryHistory.length > MAX_TELEMETRY_POINTS) {
          worker.telemetryHistory.shift();
        }
        this.broadcastToAll('worker_telemetry', {
          workerId,
          status: worker.status,
          loadedLoras: worker.loadedLoras,
          point,
        });
        if (worker.status === 'idle' && !worker.activeRunId) {
          this.dispatchQueue();
        }
        return;
      }

      if (type === 'infer_chunk') {
        const reqState = this.activeInferences.get(msg.requestId);
        if (reqState && !reqState.res.writableEnded) {
          const payload = {
            id: msg.requestId,
            object: 'chat.completion.chunk',
            created: Math.floor(Date.now() / 1000),
            model: reqState.modelId,
            choices: [{ index: 0, delta: { content: String(msg.content || '') }, finish_reason: null }],
          };
          reqState.res.write(`data: ${JSON.stringify(payload)}\n\n`);
        }
        return;
      }

      if (type === 'infer_done') {
        const reqState = this.activeInferences.get(msg.requestId);
        if (reqState) {
          this.activeInferences.delete(msg.requestId);
          if (!reqState.res.writableEnded) {
            const endPayload = {
              id: msg.requestId,
              object: 'chat.completion.chunk',
              created: Math.floor(Date.now() / 1000),
              model: reqState.modelId,
              choices: [{ index: 0, delta: {}, finish_reason: 'stop' }],
            };
            reqState.res.write(`data: ${JSON.stringify(endPayload)}\n\n`);
            reqState.res.write('data: [DONE]\n\n');
            reqState.res.end();
          }
        }
        return;
      }

      if (type === 'infer_error') {
        const reqState = this.activeInferences.get(msg.requestId);
        if (reqState) {
          this.activeInferences.delete(msg.requestId);
          if (!reqState.res.writableEnded) {
            reqState.res.write(`data: ${JSON.stringify({ error: String(msg.error || '推理出错') })}\n\n`);
            reqState.res.end();
          }
        }
        return;
      }

      if (type === 'train_started') {
        const run = db.prepare('SELECT id, user_id FROM training_runs WHERE id = ?').get(msg.runId);
        if (!run) return;
        db.prepare(
          "UPDATE training_runs SET status = 'running', total_steps = ?, started_at = ?, worker_id = ?, worker_gpu = ? WHERE id = ?"
        ).run(Number(msg.totalSteps || 0), Date.now(), worker.id, worker.gpuName, run.id);
        this.sendToUser(run.user_id, 'run_update', {
          runId: run.id,
          status: 'running',
          totalSteps: Number(msg.totalSteps || 0),
          workerGpu: worker.gpuName,
        });
        this.broadcastWorkersToAll();
        return;
      }

      if (type === 'train_metric') {
        const run = db.prepare('SELECT id, user_id FROM training_runs WHERE id = ?').get(msg.runId);
        if (!run) return;
        const now = Date.now();
        const step = Number(msg.step || 0);
        const totalSteps = Number(msg.totalSteps || 0);
        const epoch = msg.epoch != null ? Number(msg.epoch) : null;
        const trainLoss = msg.trainLoss != null ? Number(msg.trainLoss) : null;
        const evalLoss = msg.evalLoss != null ? Number(msg.evalLoss) : null;
        const lr = msg.lr != null ? Number(msg.lr) : null;
        const gradNorm = msg.gradNorm != null ? Number(msg.gradNorm) : null;
        const etaSec = msg.etaSec != null ? Number(msg.etaSec) : null;

        db.prepare(
          'INSERT INTO training_metrics (run_id, step, epoch, train_loss, eval_loss, lr, grad_norm, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)'
        ).run(run.id, step, epoch, trainLoss, evalLoss, lr, gradNorm, now);

        db.prepare(
          `UPDATE training_runs
           SET current_step = ?,
               total_steps = CASE WHEN ? > 0 THEN ? ELSE total_steps END,
               current_epoch = COALESCE(?, current_epoch),
               latest_loss = COALESCE(?, latest_loss),
               eval_loss = COALESCE(?, eval_loss),
               latest_lr = COALESCE(?, latest_lr),
               eta_sec = ?
           WHERE id = ?`
        ).run(step, totalSteps, totalSteps, epoch, trainLoss, evalLoss, lr, etaSec, run.id);

        this.sendToUser(run.user_id, 'run_metric', {
          runId: run.id,
          step,
          totalSteps,
          epoch,
          trainLoss,
          evalLoss,
          lr,
          gradNorm,
          etaSec,
          ts: now,
        });
        return;
      }

      if (type === 'train_log') {
        const run = db.prepare('SELECT id, user_id FROM training_runs WHERE id = ?').get(msg.runId);
        if (!run) return;
        const now = Date.now();
        const line = String(msg.line || '').slice(0, 2000);
        if (!line) return;
        db.prepare('INSERT INTO training_logs (run_id, line, created_at) VALUES (?, ?, ?)').run(
          run.id,
          line,
          now
        );
        this.sendToUser(run.user_id, 'run_log', { runId: run.id, line, ts: now });
        return;
      }

      if (type === 'train_sample') {
        const run = db.prepare('SELECT id, user_id FROM training_runs WHERE id = ?').get(msg.runId);
        if (!run) return;
        const now = Date.now();
        const step = Number(msg.step || 0);
        const prompt = String(msg.prompt || '');
        const output = String(msg.output || '');
        db.prepare(
          'INSERT INTO training_samples (run_id, step, prompt, output, created_at) VALUES (?, ?, ?, ?, ?)'
        ).run(run.id, step, prompt, output, now);
        this.sendToUser(run.user_id, 'run_sample', { runId: run.id, step, prompt, output, ts: now });
        return;
      }

      if (type === 'train_complete' || type === 'train_stopped') {
        const run = db.prepare('SELECT * FROM training_runs WHERE id = ?').get(msg.runId);
        if (!run) return;
        const finalStatus = type === 'train_stopped' ? 'stopped' : 'completed';
        const now = Date.now();
        db.prepare('UPDATE training_runs SET status = ?, finished_at = ?, eta_sec = 0 WHERE id = ?').run(
          finalStatus,
          now,
          run.id
        );

        let createdAdapter = null;
        if (msg.adapterKey && msg.storageUri) {
          const adapterId = `lora_${crypto.randomBytes(6).toString('hex')}`;
          const finalLoss = msg.finalLoss != null ? Number(msg.finalLoss) : run.latest_loss;
          const sizeMb = msg.sizeMb != null ? Number(msg.sizeMb) : null;
          db.prepare(
            `INSERT INTO lora_adapters
             (id, user_id, run_id, name, adapter_key, base_model, storage_type, storage_uri, is_shared, notes, final_loss, size_mb, created_at)
             VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?, ?)`
          ).run(
            adapterId,
            run.user_id,
            run.id,
            run.name,
            String(msg.adapterKey),
            run.base_model,
            String(msg.storageType || 'local'),
            String(msg.storageUri),
            `Trained on ${run.dataset_name}`,
            finalLoss,
            sizeMb,
            now
          );
          createdAdapter = db.prepare('SELECT * FROM lora_adapters WHERE id = ?').get(adapterId);
        }

        worker.activeRunId = null;
        worker.activeRunUserId = null;
        worker.status = 'idle';
        if (Array.isArray(msg.loadedLoras)) worker.loadedLoras = msg.loadedLoras;

        this.sendToUser(run.user_id, 'run_update', {
          runId: run.id,
          status: finalStatus,
          finishedAt: now,
          adapter: createdAdapter,
        });
        this.broadcastWorkersToAll();
        this.dispatchQueue();
        return;
      }

      if (type === 'adapter_synced') {
        if (msg.adapterKey && msg.storageUri) {
          db.prepare(
            'UPDATE lora_adapters SET storage_type = ?, storage_uri = ?, size_mb = COALESCE(?, size_mb) WHERE adapter_key = ?'
          ).run(
            String(msg.storageType || 'local'),
            String(msg.storageUri),
            msg.sizeMb != null ? Number(msg.sizeMb) : null,
            String(msg.adapterKey)
          );
          console.log(`[Edda Hub] Adapter synced in background: ${msg.adapterKey} -> ${msg.storageUri}`);
        }
        return;
      }

      if (type === 'train_failed') {
        const run = db.prepare('SELECT id, user_id FROM training_runs WHERE id = ?').get(msg.runId);
        if (!run) return;
        const now = Date.now();
        const errText = String(msg.error || 'Training failed');
        db.prepare(
          "UPDATE training_runs SET status = 'failed', error_msg = ?, finished_at = ?, eta_sec = 0 WHERE id = ?"
        ).run(errText, now, run.id);

        worker.activeRunId = null;
        worker.activeRunUserId = null;
        worker.status = 'idle';

        this.sendToUser(run.user_id, 'run_update', {
          runId: run.id,
          status: 'failed',
          errorMsg: errText,
          finishedAt: now,
        });
        this.broadcastWorkersToAll();
        this.dispatchQueue();
      }
    });

    ws.on('close', () => {
      if (!workerId) return;
      const worker = this.workers.get(workerId);
      if (worker && worker.ws === ws) {
        console.log(`[Edda Hub] Worker disconnected: ${worker.name}`);
        if (worker.activeRunId) {
          const run = db.prepare('SELECT id, user_id, status FROM training_runs WHERE id = ?').get(worker.activeRunId);
          if (run && run.status === 'running') {
            db.prepare(
              "UPDATE training_runs SET status = 'failed', error_msg = 'GPU worker disconnected mid-run', finished_at = ? WHERE id = ?"
            ).run(Date.now(), run.id);
            this.sendToUser(run.user_id, 'run_update', {
              runId: run.id,
              status: 'failed',
              errorMsg: 'GPU worker disconnected mid-run',
            });
          }
        }
        // Fail any active inference streams bound to this worker
        for (const [reqId, st] of this.activeInferences.entries()) {
          if (st.workerId === workerId) {
            this.activeInferences.delete(reqId);
            if (!st.res.writableEnded) {
              st.res.write(`data: ${JSON.stringify({ error: 'GPU 节点已断开连接' })}\n\n`);
              st.res.end();
            }
          }
        }
        this.workers.delete(workerId);
        this.broadcastWorkersToAll();
      }
    });
  }

  addSseClient(userId, res) {
    if (!this.sseClientsByUser.has(userId)) {
      this.sseClientsByUser.set(userId, new Set());
    }
    this.sseClientsByUser.get(userId).add(res);
    res.on('close', () => {
      const set = this.sseClientsByUser.get(userId);
      if (set) {
        set.delete(res);
        if (set.size === 0) this.sseClientsByUser.delete(userId);
      }
    });
  }

  sendToUser(userId, event, data) {
    const set = this.sseClientsByUser.get(userId);
    if (!set) return;
    const msg = `event: ${event}\ndata: ${JSON.stringify(data)}\n\n`;
    for (const res of set) {
      if (!res.writableEnded) res.write(msg);
    }
  }

  broadcastToAll(event, data) {
    const msg = `event: ${event}\ndata: ${JSON.stringify(data)}\n\n`;
    for (const set of this.sseClientsByUser.values()) {
      for (const res of set) {
        if (!res.writableEnded) res.write(msg);
      }
    }
  }

  getPublicWorkers(viewerUserId) {
    return [...this.workers.values()].map((w) => ({
      id: w.id,
      name: w.name,
      role: w.role,
      gpuName: w.gpuName,
      vramTotalMb: w.vramTotalMb,
      computeCap: w.computeCap,
      baseModel: w.baseModel,
      precision: w.precision,
      status: w.status,
      loadedLoras: w.loadedLoras,
      busyByOther: Boolean(w.activeRunId && w.activeRunUserId && w.activeRunUserId !== viewerUserId),
      activeRunId: w.activeRunUserId === viewerUserId ? w.activeRunId : null,
      connectedAt: w.connectedAt,
      lastSeenAt: w.lastSeenAt,
      latestTelemetry: w.latestTelemetry,
      telemetryHistory: w.telemetryHistory,
    }));
  }

  broadcastWorkersToAll() {
    for (const [uid, set] of this.sseClientsByUser.entries()) {
      const payload = `event: workers\ndata: ${JSON.stringify(this.getPublicWorkers(uid))}\n\n`;
      for (const res of set) {
        if (!res.writableEnded) res.write(payload);
      }
    }
  }

  pickInferenceWorker() {
    const candidates = [...this.workers.values()].filter(
      (w) =>
        (w.role === 'infer' || w.role === 'both') &&
        w.status !== 'training' &&
        w.status !== 'loading_model' &&
        w.ws.readyState === 1
    );
    // Prefer dedicated inference workers first, then idle 'both' workers
    candidates.sort((a, b) => {
      if (a.role === 'infer' && b.role !== 'infer') return -1;
      if (b.role === 'infer' && a.role !== 'infer') return 1;
      if (a.status === 'idle' && b.status !== 'idle') return -1;
      return 0;
    });
    return candidates[0] || null;
  }

  pickTrainingWorker() {
    const candidates = [...this.workers.values()].filter(
      (w) =>
        (w.role === 'train' || w.role === 'both') &&
        !w.activeRunId &&
        w.status !== 'training' &&
        w.status !== 'loading_model' &&
        w.ws.readyState === 1
    );
    // Prefer dedicated train workers first
    candidates.sort((a, b) => {
      if (a.role === 'train' && b.role !== 'train') return -1;
      if (b.role === 'train' && a.role !== 'train') return 1;
      return b.vramTotalMb - a.vramTotalMb;
    });
    return candidates[0] || null;
  }

  dispatchQueue() {
    const worker = this.pickTrainingWorker();
    if (!worker) return;
    const nextRun = db
      .prepare("SELECT * FROM training_runs WHERE status = 'queued' ORDER BY created_at ASC LIMIT 1")
      .get();
    if (!nextRun) return;

    const dataset = db.prepare('SELECT * FROM datasets WHERE id = ?').get(nextRun.dataset_id);
    if (!dataset) {
      db.prepare("UPDATE training_runs SET status = 'failed', error_msg = 'Dataset not found', finished_at = ? WHERE id = ?").run(
        Date.now(),
        nextRun.id
      );
      return;
    }

    worker.activeRunId = nextRun.id;
    worker.activeRunUserId = nextRun.user_id;
    worker.status = 'training';

    db.prepare("UPDATE training_runs SET status = 'running', worker_id = ?, worker_gpu = ?, started_at = ? WHERE id = ?").run(
      worker.id,
      worker.gpuName,
      Date.now(),
      nextRun.id
    );

    const storageConfig = getStorageConfigForWorker();
    const adapterKey = `edda_${nextRun.id.replace(/^run_/, '')}`;

    worker.ws.send(
      JSON.stringify({
        type: 'train_start',
        runId: nextRun.id,
        datasetId: dataset.id,
        datasetFormat: dataset.format,
        baseModel: nextRun.base_model,
        adapterKey,
        config: JSON.parse(nextRun.config_json),
        storageConfig,
      })
    );

    this.sendToUser(nextRun.user_id, 'run_update', {
      runId: nextRun.id,
      status: 'running',
      workerGpu: worker.gpuName,
    });
    this.broadcastWorkersToAll();
  }

  stopTrainingRun(runId) {
    for (const w of this.workers.values()) {
      if (w.activeRunId === runId && w.ws.readyState === 1) {
        w.ws.send(JSON.stringify({ type: 'train_stop', runId }));
        return true;
      }
    }
    return false;
  }

  mountLoraOnInferenceWorker(adapter) {
    const worker = this.pickInferenceWorker();
    if (!worker) {
      return { ok: false, error: '当前没有空闲的推理 GPU 节点（可能正在训练或未连接）' };
    }
    worker.ws.send(
      JSON.stringify({
        type: 'mount_lora',
        adapterKey: adapter.adapter_key,
        storageType: adapter.storage_type,
        storageUri: adapter.storage_uri,
        storageConfig: getStorageConfigForWorker(),
      })
    );
    return { ok: true, workerName: worker.name, gpuName: worker.gpuName };
  }

  startInference({ req, res, modelId, adapterInfo, messages, temperature, topP, repetitionPenalty, maxTokens, enableThinking }) {
    const worker = this.pickInferenceWorker();
    if (!worker) {
      const trainingAny = [...this.workers.values()].some((w) => w.status === 'training');
      res.writeHead(503, { 'Content-Type': 'application/json; charset=utf-8' });
      res.end(
        JSON.stringify({
          error: trainingAny
            ? '当前唯一 GPU 节点正在执行 LoRA 训练，训练结束后将自动恢复推理（或接入第二张 GPU 分离训推）。'
            : '当前没有在线的 GPU Worker，请在「节点与权限」查看接入命令并启动 Colab GPU 节点。',
        })
      );
      return;
    }

    const requestId = `inf_${crypto.randomBytes(8).toString('hex')}`;
    res.writeHead(200, {
      'Content-Type': 'text/event-stream; charset=utf-8',
      'Cache-Control': 'no-cache, no-transform',
      Connection: 'keep-alive',
      'X-Accel-Buffering': 'no',
    });

    this.activeInferences.set(requestId, {
      workerId: worker.id,
      modelId,
      res,
    });

    req.on('close', () => {
      if (this.activeInferences.has(requestId)) {
        this.activeInferences.delete(requestId);
        if (worker.ws.readyState === 1) {
          worker.ws.send(JSON.stringify({ type: 'infer_abort', requestId }));
        }
      }
    });

    worker.ws.send(
      JSON.stringify({
        type: 'infer_start',
        requestId,
        model: modelId,
        adapterInfo: adapterInfo
          ? {
              adapterKey: adapterInfo.adapter_key,
              storageType: adapterInfo.storage_type,
              storageUri: adapterInfo.storage_uri,
              storageConfig: getStorageConfigForWorker(),
            }
          : null,
        messages,
        temperature,
        topP,
        repetitionPenalty,
        maxTokens,
        enableThinking,
      })
    );
  }
}

export const workerHub = new WorkerHub();
