import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import {setTimeout as delay} from 'node:timers/promises';
import { WebSocketServer } from 'ws';
import {PlotSlots,scheduledWorkers,plotCapacity,colabType} from './plotRouting.mjs';
import { DEFAULT_BASE_MODEL, LORAS_DIR, db, getSetting, getStorageConfigForWorker, setSetting } from './db.mjs';

const MAX_TELEMETRY_POINTS = 120;
const DISCONNECT_GRACE_MS = Math.max(1_000, Number(process.env.EDDA_WORKER_GRACE_MS || 120_000));
const RECONNECT_SETTLE_MS = Math.max(50, Number(process.env.EDDA_RECONNECT_SETTLE_MS || 4_000));
const SERVER_WS_PING_MS = Math.max(5_000, Number(process.env.EDDA_WS_PING_MS || 25_000));
const RELIABLE_EVENT_TYPES = new Set([
  'train_started',
  'train_metric',
  'train_log',
  'train_sample',
  'train_complete',
  'train_stopped',
  'train_failed',
  'adapter_synced',
]);

class WorkerHub {
  constructor() {
    /** @type {Map<string, any>} */
    this.workers = new Map();
    this.plotSlots=new PlotSlots();
    /** @type {Map<string, any>} */
    this.disconnectedRuns = new Map();
    /** @type {Map<string, any>} */
    this.reconnectSettleTimers = new Map();
    /** @type {Map<string, Set<import('node:http').ServerResponse>>} */
    this.sseClientsByUser = new Map();
    /** @type {Map<string, any>} */
    this.activeInferences = new Map();
    /** @type {Map<string, number>} */
    this.lastEventSeqByBoot = new Map();
    /** @type {Map<string, { discard: boolean, requestedAt: number }>} */
    this.pendingStops = new Map();
  }

  _recordPendingStop(runId, discard = false) {
    if (!runId) return;
    const prev = this.pendingStops.get(runId);
    this.pendingStops.set(runId, {
      discard: Boolean(discard || prev?.discard),
      requestedAt: prev?.requestedAt || Date.now(),
    });
    if (this.pendingStops.size > 500) {
      const oldestKey = this.pendingStops.keys().next().value;
      if (oldestKey) this.pendingStops.delete(oldestKey);
    }
  }

  _clearPendingStop(runId) {
    if (!runId) return;
    this.pendingStops.delete(runId);
  }

  isRunStopping(runId) {
    return Boolean(runId && this.pendingStops.has(runId));
  }

  isRunDiscardRequested(runId) {
    return Boolean(runId && this.pendingStops.get(runId)?.discard);
  }

  cleanupOrphanLocalArtifact(adapterKeyOrRunId) {
    const raw = String(adapterKeyOrRunId || '').trim();
    if (!raw) return;
    const adapterKey = raw.startsWith('run_') ? `edda_${raw.replace(/^run_/, '')}` : raw;
    if (!/^[a-zA-Z0-9_-]+$/.test(adapterKey)) return;
    try {
      const owned = db
        .prepare('SELECT id FROM lora_adapters WHERE adapter_key = ? LIMIT 1')
        .get(adapterKey);
      if (owned) return;
      const tarPath = path.join(LORAS_DIR, `${adapterKey}.tar.gz`);
      const chunkDir = path.join(LORAS_DIR, `${adapterKey}.chunks`);
      if (fs.existsSync(tarPath)) fs.rmSync(tarPath, { force: true });
      if (fs.existsSync(chunkDir)) fs.rmSync(chunkDir, { recursive: true, force: true });
    } catch {
      // ignore filesystem cleanup failure
    }
  }

  _releaseWorkerForRun(worker, runId, loadedLoras = null) {
    if (!worker) return;
    if (Array.isArray(loadedLoras)) {
      worker.loadedLoras = loadedLoras;
    }
    const matchesActive = Boolean(runId && worker.activeRunId === runId);
    const matchesStopping = Boolean(runId && worker.stoppingRunId === runId);
    if (matchesActive) {
      worker.activeRunId = null;
      worker.activeRunUserId = null;
      worker.activeRunOwnerName = null;
      worker.stoppingRunId = null;
      worker.status = 'idle';
    } else if (matchesStopping) {
      worker.stoppingRunId = null;
      if (!worker.activeRunId) {
        worker.status = 'idle';
      }
    } else if (!worker.activeRunId && !worker.stoppingRunId && worker.status === 'training') {
      worker.status = 'idle';
    }
  }

  _clearDisconnectedRunByRunId(runId) {
    for (const [wid, pending] of this.disconnectedRuns.entries()) {
      if (pending.runId === runId) {
        clearTimeout(pending.timer);
        this.disconnectedRuns.delete(wid);
      }
    }
    this._clearReconnectSettleTimer(runId);
  }

  _clearReconnectSettleTimer(runId) {
    if (!runId) return;
    const entry = this.reconnectSettleTimers.get(runId);
    if (entry) {
      clearTimeout(entry.timer);
      this.reconnectSettleTimers.delete(runId);
    }
  }

  _scheduleReconnectSettleCheck(runId, workerId, workerName) {
    if (!runId) return;
    this._clearReconnectSettleTimer(runId);
    const settleSec = (RECONNECT_SETTLE_MS / 1000).toFixed(1).replace(/\.0$/, '');
    this._appendRunLog(
      runId,
      `[Hub] Worker '${workerName || workerId}' reconnected idle after disconnect; waiting ${settleSec}s for buffered completion event...`
    );
    const timer = setTimeout(() => {
      this.reconnectSettleTimers.delete(runId);
      const freshRun = db.prepare('SELECT id, status FROM training_runs WHERE id = ?').get(runId);
      if (!freshRun || freshRun.status !== 'running') {
        this._clearPendingStop(runId);
        return;
      }
      const errMsg = 'GPU worker restarted mid-run';
      const now = Date.now();
      db.prepare(
        "UPDATE training_runs SET status = 'failed', error_msg = ?, finished_at = ?, eta_sec = 0 WHERE id = ?"
      ).run(errMsg, now, freshRun.id);
      this._clearPendingStop(freshRun.id);
      this._appendRunLog(freshRun.id, `[Hub] ${errMsg}.`);
      this.broadcastToAll('run_update', {
        runId: freshRun.id,
        status: 'failed',
        stopping: false,
        errorMsg: errMsg,
        finishedAt: now,
      });
      this.dispatchQueue();
    }, RECONNECT_SETTLE_MS);
    this.reconnectSettleTimers.set(runId, { timer, workerId });
  }

  _appendRunLog(runId, line) {
    const now = Date.now();
    try {
      db.prepare('INSERT INTO training_logs (run_id, line, created_at) VALUES (?, ?, ?)').run(
        runId,
        String(line).slice(0, 2000),
        now
      );
      this.broadcastToAll('run_log', { runId, line, ts: now });
    } catch {
      // Ignore if run was already removed
    }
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
    ws.isAlive = true;
    ws.on('pong', () => {
      ws.isAlive = true;
    });
    const pingTimer = setInterval(() => {
      if (ws.readyState !== 1) return;
      if (!ws.isAlive) {
        try {
          ws.terminate();
        } catch {
          // ignore
        }
        return;
      }
      ws.isAlive = false;
      try {
        ws.ping();
      } catch {
        // ignore
      }
    }, SERVER_WS_PING_MS);

    ws.on('error', () => {
      clearInterval(pingTimer);
    });

    ws.on('message', (raw) => {
      ws.isAlive = true;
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
        const pending = this.disconnectedRuns.get(workerId);
        if (pending) {
          clearTimeout(pending.timer);
          this.disconnectedRuns.delete(workerId);
        }

        const reportedStatus = String(msg.status || 'idle');
        const reportedRunId = msg.activeRunId ? String(msg.activeRunId) : null;

        let activeRunId = null;
        let activeRunUserId = null;
        let activeRunOwnerName = null;
        let stoppingRunId = null;
        let stopInstructionToSend = null;

        const carrier = pending || (prev?.activeRunId
          ? {
              runId: prev.activeRunId,
              userId: prev.activeRunUserId,
              ownerName: prev.activeRunOwnerName,
              workerName: prev.name,
            }
          : prev?.stoppingRunId
            ? {
                runId: prev.stoppingRunId,
                userId: null,
                ownerName: null,
                workerName: prev.name,
              }
            : null);

        const candidateRunId = reportedRunId || carrier?.runId || null;
        const workerStillOnCandidate = Boolean(
          candidateRunId &&
            (reportedRunId === candidateRunId ||
              (!reportedRunId && Boolean(carrier) && (reportedStatus === 'training' || reportedStatus === 'loading_model')))
        );

        if (candidateRunId) {
          const runRow = db
            .prepare('SELECT id, user_id, status FROM training_runs WHERE id = ?')
            .get(candidateRunId);
          const pendingStop = this.pendingStops.get(candidateRunId);

          if (workerStillOnCandidate) {
            if (!runRow || runRow.status !== 'running' || pendingStop?.discard) {
              // Run was deleted, already stopped/failed/completed, or force-discarded while offline.
              // Do NOT rebind activeRunId; immediately instruct the worker to stop.
              // For deleted, failed, completed, or discard-flagged runs, send discard=true so the GPU
              // skips weight export/upload and releases immediately.
              const shouldDiscard =
                !runRow ||
                runRow.status === 'failed' ||
                runRow.status === 'completed' ||
                Boolean(pendingStop?.discard);
              this._recordPendingStop(candidateRunId, shouldDiscard);
              stopInstructionToSend = { runId: candidateRunId, discard: shouldDiscard };
              if (reportedStatus === 'training' || reportedStatus === 'loading_model') {
                stoppingRunId = candidateRunId;
              }
              console.log(
                `[Edda Hub] Worker '${msg.name || workerId}' reconnected on stale/stopped run ${candidateRunId} ` +
                  `(db=${runRow?.status || 'deleted'}); sending train_stop (discard=${shouldDiscard}).`
              );
            } else {
              activeRunId = runRow.id;
              activeRunUserId = carrier?.userId || runRow.user_id;
              if (carrier?.ownerName) {
                activeRunOwnerName = carrier.ownerName;
              } else {
                const ownerRow = db.prepare('SELECT display_name FROM users WHERE id = ?').get(runRow.user_id);
                activeRunOwnerName = ownerRow?.display_name || null;
              }
              if (pending) {
                const sec = Math.max(1, Math.round((Date.now() - pending.disconnectedAt) / 1000));
                console.log(
                  `[Edda Hub] Worker '${msg.name || workerId}' reconnected after ${sec}s; resumed run ${runRow.id}.`
                );
                this._appendRunLog(
                  runRow.id,
                  `[Hub] Worker '${msg.name || workerId}' reconnected after ${sec}s; resumed tracking.`
                );
              }
              if (pendingStop) {
                stopInstructionToSend = { runId: runRow.id, discard: Boolean(pendingStop.discard) };
                this._appendRunLog(
                  runRow.id,
                  `[Hub] Worker '${msg.name || workerId}' reconnected; re-sent pending stop instruction.`
                );
              }
            }
          } else if (pending) {
            // Worker came back reporting idle: wait briefly before failing the run so the worker's
            // reliable event queue can flush any buffered train_complete / train_stopped first!
            if (runRow && runRow.status === 'running') {
              this._scheduleReconnectSettleCheck(runRow.id, workerId, msg.name || pending.workerName || workerId);
            } else {
              this._clearPendingStop(candidateRunId);
            }
          }
        }

        const worker = {
          id: workerId,
          workCorpus: msg.workCorpus === 1,
          rewriteProbe: msg.rewriteProbe === 1,
          sceneTraining: msg.sceneTraining === 1,
          plotBatch: Number.isInteger(msg.plotBatch) ? Math.max(0,Math.min(8,msg.plotBatch)) : 0,
          plotEngine: ['transformers','vllm'].includes(msg.plotEngine)?msg.plotEngine:null,
          bootId: msg.bootId ? String(msg.bootId) : prev?.bootId || null,
          ws,
          name: colabType(workerId) ? 'Colab '+colabType(workerId) : String(msg.name || workerId),
          role: ['both', 'train', 'infer'].includes(msg.role) ? msg.role : 'both',
          engine: String(msg.engine || 'transformers'),
          gpuName: String(msg.gpuName || 'Unknown GPU'),
          vramTotalMb: Number(msg.vramTotalMb || 0),
          computeCap: String(msg.computeCap || ''),
          baseModel: String(msg.baseModel || DEFAULT_BASE_MODEL),
          activeModelKey: msg.activeModelKey ? String(msg.activeModelKey) : null,
          precision: String(msg.precision || ''),
          status: (activeRunId || stoppingRunId) && reportedStatus === 'idle' ? 'training' : reportedStatus,
          activeRunId,
          activeRunUserId,
          activeRunOwnerName,
          stoppingRunId,
          stoppingSentAt: stopInstructionToSend ? Date.now() : 0,
          loadedLoras: Array.isArray(msg.loadedLoras) ? msg.loadedLoras : [],
          connectedAt: Date.now(),
          lastSeenAt: Date.now(),
          telemetryHistory: prev?.telemetryHistory || [],
          latestTelemetry: prev?.latestTelemetry || null,
        };
        this.workers.set(workerId, worker);
        if (prev && prev.ws && prev.ws !== ws) {
          // A replacement socket can register before the old close arrives.
          for(const [id,state] of this.activeInferences) {
            if(state.internal && state.plot && state.workerId===workerId) {
              this.activeInferences.delete(id);
              state.reject(Object.assign(Error('提炼节点已重连'),{code:'PLOT_DISCONNECTED'}));
            }
          }
          try {
            prev.ws.terminate();
          } catch {
            // ignore
          }
        }
        if (stopInstructionToSend && ws.readyState === 1) {
          try {
            ws.send(
              JSON.stringify({
                type: 'train_stop',
                runId: stopInstructionToSend.runId,
                discard: stopInstructionToSend.discard,
              })
            );
          } catch {
            // ignore
          }
        }
        console.log(
          `[Edda Hub] Worker connected: ${worker.name} (${worker.gpuName}, role=${worker.role}, engine=${worker.engine}, model=${worker.baseModel})`
        );
        this.plotSlots.pump();
        this.broadcastWorkersToAll();
        this.dispatchQueue();
        return;
      }

      if (!workerId) return;
      const worker = this.workers.get(workerId);
      if (!worker || worker.ws!==ws) return;
      worker.lastSeenAt = Date.now();

      // Reliable ordered training event deduplication & acknowledgment
      const isReliableEvent = RELIABLE_EVENT_TYPES.has(type);
      const rawSeq = msg.eventSeq != null ? Number(msg.eventSeq) : 0;
      const hasEventSeq = isReliableEvent && Number.isFinite(rawSeq) && rawSeq > 0;
      const bootKey = hasEventSeq ? `${workerId}:${msg.bootId || worker.bootId || 'legacy'}` : null;
      const ackEvent = () => {
        if (!hasEventSeq) return;
        const prevSeq = this.lastEventSeqByBoot.get(bootKey) || 0;
        if (rawSeq > prevSeq) {
          this.lastEventSeqByBoot.set(bootKey, rawSeq);
          if (this.lastEventSeqByBoot.size > 200) {
            const oldestKey = this.lastEventSeqByBoot.keys().next().value;
            if (oldestKey) this.lastEventSeqByBoot.delete(oldestKey);
          }
        }
        if (ws.readyState === 1) {
          try {
            ws.send(JSON.stringify({ type: 'event_ack', eventSeq: rawSeq }));
          } catch {
            // ignore
          }
        }
      };

      if (hasEventSeq) {
        const lastAcked = this.lastEventSeqByBoot.get(bootKey) || 0;
        if (rawSeq <= lastAcked) {
          if (ws.readyState === 1) {
            try {
              ws.send(JSON.stringify({ type: 'event_ack', eventSeq: rawSeq }));
            } catch {
              // ignore
            }
          }
          return;
        }
      }

      if (type === 'telemetry') {
        const incomingStatus = String(msg.status || worker.status);
        const telemetryRunId = msg.activeRunId ? String(msg.activeRunId) : null;
        const nowTs = Date.now();
        const inDispatchHandoff = Boolean(
          worker.activeRunId &&
            incomingStatus === 'idle' &&
            nowTs - Number(worker.dispatchedAt || 0) < 5000
        );
        const inStopHandoff = Boolean(
          worker.stoppingRunId &&
            nowTs - Math.max(Number(worker.dispatchedAt || 0), Number(worker.stoppingSentAt || 0)) < 8000
        );
        if (
          worker.stoppingRunId &&
          !inDispatchHandoff &&
          !inStopHandoff &&
          incomingStatus === 'idle' &&
          (!telemetryRunId || telemetryRunId !== worker.stoppingRunId)
        ) {
          const finishedStopId = worker.stoppingRunId;
          this._clearPendingStop(finishedStopId);
          this._releaseWorkerForRun(worker, finishedStopId, msg.loadedLoras);
        }
        worker.status =
          inDispatchHandoff || (inStopHandoff && incomingStatus === 'idle')
            ? 'training'
            : incomingStatus;
        if (Array.isArray(msg.loadedLoras)) worker.loadedLoras = msg.loadedLoras;
        if (msg.precision) worker.precision = String(msg.precision);
        if (msg.baseModel) worker.baseModel = String(msg.baseModel);
        if (msg.engine) worker.engine = String(msg.engine);
        if (msg.activeModelKey !== undefined) {
          worker.activeModelKey = msg.activeModelKey ? String(msg.activeModelKey) : null;
        }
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
          baseModel: worker.baseModel,
          activeModelKey: worker.activeModelKey,
          loadedLoras: worker.loadedLoras,
          point,
        });
        if (worker.status === 'idle' && !worker.activeRunId && !worker.stoppingRunId) {
          this.dispatchQueue();
        }
        return;
      }

      if (type === 'switch_model_done') {
        if (msg.ok) {
          if (msg.baseModel) worker.baseModel = String(msg.baseModel);
          worker.activeModelKey = msg.activeModelKey ? String(msg.activeModelKey) : null;
          if (msg.precision) worker.precision = String(msg.precision);
          if (Array.isArray(msg.loadedLoras)) worker.loadedLoras = msg.loadedLoras;
          worker.status = 'idle';
        } else {
          worker.status = 'idle';
        }
        this.broadcastWorkersToAll();
        this.broadcastToAll('model_switched', {
          workerId: worker.id,
          workerName: worker.name,
          ok: Boolean(msg.ok),
          baseModel: worker.baseModel,
          activeModelKey: worker.activeModelKey,
          loadedLoras: worker.loadedLoras,
          error: msg.error ? String(msg.error) : null,
        });
        return;
      }

      if (type === 'infer_chunk') {
        const reqState = this.activeInferences.get(msg.requestId);
        if (!reqState || reqState.workerId!==workerId) return;
        const text = String(msg.content || '');
        if (reqState.internal) {
          reqState.chunks.push(text);
          return;
        }
        if (reqState.res && !reqState.res.writableEnded) {
          const payload = {
            id: msg.requestId,
            object: 'chat.completion.chunk',
            created: Math.floor(Date.now() / 1000),
            model: reqState.modelId,
            choices: [{ index: 0, delta: { content: text }, finish_reason: null }],
          };
          reqState.res.write(`data: ${JSON.stringify(payload)}\n\n`);
        }
        return;
      }

      if (type === 'infer_done') {
        const reqState = this.activeInferences.get(msg.requestId);
        if (!reqState || reqState.workerId!==workerId) return;
        this.activeInferences.delete(msg.requestId);
        if (reqState.internal) {
          if(reqState.plot && msg.finishReason && msg.finishReason!=='stop') {
            reqState.reject(Object.assign(Error('提炼输出未完整结束，已保留断点'),{code:'PLOT_INCOMPLETE'}));
            return;
          }
          if(reqState.plot && msg.plotEngine)reqState.onPlot?.({
            engine:msg.plotEngine==='vllm'?'vllm':'transformers',
            batch:Math.max(1,Math.min(8,Number(msg.plotBatch)||1)),
          });
          reqState.resolve(reqState.chunks.join(''));
          return;
        }
        if (reqState.res && !reqState.res.writableEnded) {
          const finishReason = String(msg.finishReason || 'stop');
          const completionTokens = Number(msg.completionTokens || 0);
          const endPayload = {
            id: msg.requestId,
            object: 'chat.completion.chunk',
            created: Math.floor(Date.now() / 1000),
            model: reqState.modelId,
            choices: [{ index: 0, delta: {}, finish_reason: finishReason }],
            ...(completionTokens > 0 ? { usage: { completion_tokens: completionTokens } } : {}),
            ...(typeof msg.effectiveLoraScale === 'number'
              ? { edda_meta: { effectiveLoraScale: msg.effectiveLoraScale } }
              : {}),
          };
          reqState.res.write(`data: ${JSON.stringify(endPayload)}\n\n`);
          reqState.res.write('data: [DONE]\n\n');
          reqState.res.end();
        }
        return;
      }

      if (type === 'infer_error') {
        const reqState = this.activeInferences.get(msg.requestId);
        if (!reqState || reqState.workerId!==workerId) return;
        this.activeInferences.delete(msg.requestId);
        const errText = String(msg.error || '推理出错');
        if (reqState.internal) {
          reqState.reject(new Error(errText));
          return;
        }
        if (reqState.res && !reqState.res.writableEnded) {
          reqState.res.write(`data: ${JSON.stringify({ error: errText })}\n\n`);
          reqState.res.end();
        }
        return;
      }

      if (type === 'train_started') {
        const runId = String(msg.runId || '');
        const run = db.prepare('SELECT id, user_id, status FROM training_runs WHERE id = ?').get(runId);
        if (!run) {
          if (ws.readyState === 1 && runId) {
            try {
              ws.send(JSON.stringify({ type: 'train_stop', runId, discard: true }));
            } catch {
              // ignore
            }
          }
          ackEvent();
          return;
        }
        if (run.status !== 'running' && run.status !== 'queued') {
          if (ws.readyState === 1) {
            try {
              ws.send(
                JSON.stringify({
                  type: 'train_stop',
                  runId: run.id,
                  discard: this.isRunDiscardRequested(run.id),
                })
              );
            } catch {
              // ignore
            }
          }
          ackEvent();
          return;
        }
        const eventTs = Number(msg.eventTs) || Date.now();
        db.prepare(
          "UPDATE training_runs SET status = 'running', total_steps = ?, started_at = COALESCE(started_at, ?), worker_id = ?, worker_gpu = ? WHERE id = ?"
        ).run(Number(msg.totalSteps || 0), eventTs, worker.id, worker.gpuName, run.id);
        this.broadcastToAll('run_update', {
          runId: run.id,
          status: 'running',
          stopping: this.isRunStopping(run.id),
          totalSteps: Number(msg.totalSteps || 0),
          workerGpu: worker.gpuName,
        });
        this.broadcastWorkersToAll();
        ackEvent();
        return;
      }

      if (type === 'train_metric') {
        const run = db.prepare('SELECT id, user_id, current_step FROM training_runs WHERE id = ?').get(msg.runId);
        if (!run) {
          ackEvent();
          return;
        }
        const eventTs = Number(msg.eventTs) || Date.now();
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
        ).run(run.id, step, epoch, trainLoss, evalLoss, lr, gradNorm, eventTs);

        db.prepare(
          `UPDATE training_runs
           SET current_step = CASE WHEN ? >= current_step THEN ? ELSE current_step END,
               total_steps = CASE WHEN ? > 0 THEN ? ELSE total_steps END,
               current_epoch = CASE WHEN ? >= current_step THEN COALESCE(?, current_epoch) ELSE current_epoch END,
               latest_loss = CASE WHEN ? >= current_step THEN COALESCE(?, latest_loss) ELSE latest_loss END,
               eval_loss = CASE WHEN ? >= current_step THEN COALESCE(?, eval_loss) ELSE eval_loss END,
               latest_lr = CASE WHEN ? >= current_step THEN COALESCE(?, latest_lr) ELSE latest_lr END,
               eta_sec = CASE WHEN ? >= current_step THEN ? ELSE eta_sec END
           WHERE id = ?`
        ).run(
          step,
          step,
          totalSteps,
          totalSteps,
          step,
          epoch,
          step,
          trainLoss,
          step,
          evalLoss,
          step,
          lr,
          step,
          etaSec,
          run.id
        );

        this.broadcastToAll('run_metric', {
          runId: run.id,
          step,
          totalSteps,
          epoch,
          trainLoss,
          evalLoss,
          lr,
          gradNorm,
          etaSec,
          ts: eventTs,
        });
        ackEvent();
        return;
      }

      if (type === 'train_log') {
        const run = db.prepare('SELECT id, user_id FROM training_runs WHERE id = ?').get(msg.runId);
        if (!run) {
          ackEvent();
          return;
        }
        const eventTs = Number(msg.eventTs) || Date.now();
        const line = String(msg.line || '').slice(0, 2000);
        if (!line) {
          ackEvent();
          return;
        }
        db.prepare('INSERT INTO training_logs (run_id, line, created_at) VALUES (?, ?, ?)').run(
          run.id,
          line,
          eventTs
        );
        this.broadcastToAll('run_log', { runId: run.id, line, ts: eventTs });
        ackEvent();
        return;
      }

      if (type === 'train_sample') {
        const run = db.prepare('SELECT id, user_id FROM training_runs WHERE id = ?').get(msg.runId);
        if (!run) {
          ackEvent();
          return;
        }
        const eventTs = Number(msg.eventTs) || Date.now();
        const step = Number(msg.step || 0);
        const prompt = String(msg.prompt || '');
        const output = String(msg.output || '');
        const variant = String(msg.variant || "").slice(0, 64);
        const dupSample = db
          .prepare('SELECT id FROM training_samples WHERE run_id = ? AND step = ? AND output = ? AND variant = ? LIMIT 1')
          .get(run.id, step, output, variant);
        if (!dupSample) {
          db.prepare(
            'INSERT INTO training_samples (run_id, step, prompt, output, variant, created_at) VALUES (?, ?, ?, ?, ?, ?)'
          ).run(run.id, step, prompt, output, variant, eventTs);
          this.broadcastToAll('run_sample', { runId: run.id, step, prompt, output, variant, ts: eventTs });
        }
        ackEvent();
        return;
      }

      if (type === 'train_complete' || type === 'train_stopped') {
        const runId = String(msg.runId || '');
        const pendingStop = this.pendingStops.get(runId);
        const run = db.prepare('SELECT * FROM training_runs WHERE id = ?').get(runId);
        this._clearDisconnectedRunByRunId(runId);
        this._clearPendingStop(runId);

        if (!run) {
          // Run was force-deleted while worker was still finishing/uploading:
          // always release the worker (only if it still holds this runId), purge any orphan archive, and dispatch next queued job!
          this.cleanupOrphanLocalArtifact(msg.adapterKey || runId);
          this._releaseWorkerForRun(worker, runId, msg.loadedLoras);
          this.broadcastWorkersToAll();
          ackEvent();
          this.dispatchQueue();
          return;
        }

        // Preserve already-terminal failed/completed runs (e.g., zombie worker reconnecting after timeout/restart)
        if (run.status === 'failed' || run.status === 'completed') {
          if (msg.discarded || pendingStop?.discard || run.status === 'failed') {
            this.cleanupOrphanLocalArtifact(msg.adapterKey || run.id);
          }
          this._releaseWorkerForRun(worker, run.id, msg.loadedLoras);
          this.broadcastWorkersToAll();
          ackEvent();
          this.dispatchQueue();
          return;
        }

        // Never overwrite an already-stopped run back to 'completed'
        const finalStatus =
          type === 'train_stopped' || run.status === 'stopped' || Boolean(pendingStop)
            ? 'stopped'
            : 'completed';
        const shouldDiscardArtifact = Boolean(msg.discarded || pendingStop?.discard);
        const now = Date.now();
        db.prepare(
          'UPDATE training_runs SET status = ?, error_msg = NULL, finished_at = ?, eta_sec = 0 WHERE id = ?'
        ).run(finalStatus, now, run.id);

        let createdAdapter = null;
        if (shouldDiscardArtifact) {
          this.cleanupOrphanLocalArtifact(msg.adapterKey || run.id);
        } else if (msg.adapterKey && msg.storageUri) {
          const adapterKeyStr = String(msg.adapterKey);
          const finalLoss = msg.finalLoss != null ? Number(msg.finalLoss) : run.latest_loss;
          const sizeMb = msg.sizeMb != null ? Number(msg.sizeMb) : null;
          const artifactType = String(msg.artifactType || (run.train_method === 'full_ft' ? 'full' : 'lora'));
          const trainMethod = String(msg.trainMethod || run.train_method || 'sft_lora');
          const existingAdapter = db
            .prepare('SELECT id FROM lora_adapters WHERE adapter_key = ?')
            .get(adapterKeyStr);
          if (existingAdapter) {
            db.prepare(
              `UPDATE lora_adapters
               SET storage_type = ?, storage_uri = ?, final_loss = COALESCE(?, final_loss), size_mb = COALESCE(?, size_mb)
               WHERE id = ?`
            ).run(
              String(msg.storageType || 'local'),
              String(msg.storageUri),
              finalLoss,
              sizeMb,
              existingAdapter.id
            );
            createdAdapter = db.prepare('SELECT * FROM lora_adapters WHERE id = ?').get(existingAdapter.id);
          } else {
            const adapterId = `lora_${crypto.randomBytes(6).toString('hex')}`;
            const notesText = run.resume_adapter_name
              ? `基于「${run.resume_adapter_name}」继续训练 · 语料 ${run.dataset_name}`
              : `Trained on ${run.dataset_name}`;
            db.prepare(
              `INSERT INTO lora_adapters
               (id, user_id, run_id, name, adapter_key, base_model, artifact_type, train_method, storage_type, storage_uri, is_shared, notes, final_loss, size_mb, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?, ?)`
            ).run(
              adapterId,
              run.user_id,
              run.id,
              run.name,
              adapterKeyStr,
              run.base_model,
              artifactType,
              trainMethod,
              String(msg.storageType || 'local'),
              String(msg.storageUri),
              notesText,
              finalLoss,
              sizeMb,
              now
            );
            createdAdapter = db.prepare('SELECT * FROM lora_adapters WHERE id = ?').get(adapterId);
          }
        }

        this._releaseWorkerForRun(worker, run.id, msg.loadedLoras);

        this.broadcastToAll('run_update', {
          runId: run.id,
          status: finalStatus,
          stopping: false,
          finishedAt: now,
          adapter: createdAdapter,
        });
        this.broadcastWorkersToAll();
        ackEvent();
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
        ackEvent();
        return;
      }

      if (type === 'train_failed') {
        const runId = String(msg.runId || '');
        const run = db.prepare('SELECT id, user_id, status FROM training_runs WHERE id = ?').get(runId);
        this._clearDisconnectedRunByRunId(runId);
        this._clearPendingStop(runId);

        if (!run) {
          this.cleanupOrphanLocalArtifact(msg.adapterKey || runId);
          this._releaseWorkerForRun(worker, runId);
          this.broadcastWorkersToAll();
          ackEvent();
          this.dispatchQueue();
          return;
        }

        const now = Date.now();
        const errText = String(msg.error || 'Training failed');
        if (run.status === 'stopped' || run.status === 'completed') {
          this._releaseWorkerForRun(worker, run.id);
          this.broadcastWorkersToAll();
          ackEvent();
          this.dispatchQueue();
          return;
        }
        db.prepare(
          "UPDATE training_runs SET status = 'failed', error_msg = ?, finished_at = ?, eta_sec = 0 WHERE id = ?"
        ).run(errText, now, run.id);

        this._releaseWorkerForRun(worker, run.id);

        this.broadcastToAll('run_update', {
          runId: run.id,
          status: 'failed',
          stopping: false,
          errorMsg: errText,
          finishedAt: now,
        });
        this.broadcastWorkersToAll();
        ackEvent();
        this.dispatchQueue();
      }
    });

    ws.on('close', () => {
      clearInterval(pingTimer);
      if (!workerId) return;
      const worker = this.workers.get(workerId);
      if (worker && worker.ws === ws) {
        console.log(`[Edda Hub] Worker disconnected: ${worker.name}`);
        if (worker.activeRunId) {
          const run = db.prepare('SELECT id, user_id, status FROM training_runs WHERE id = ?').get(worker.activeRunId);
          if (run && run.status === 'running') {
            const existingPending = this.disconnectedRuns.get(workerId);
            if (existingPending) clearTimeout(existingPending.timer);

            const graceSec = Math.round(DISCONNECT_GRACE_MS / 1000);
            const runId = run.id;
            const disconnectedWorkerId = workerId;
            const workerName = worker.name;
            console.log(
              `[Edda Hub] Holding active run ${runId} for ${graceSec}s reconnect grace period (worker=${workerName}).`
            );
            this._appendRunLog(
              runId,
              `[Hub] Worker '${workerName}' WebSocket disconnected; waiting up to ${graceSec}s for automatic reconnect...`
            );

            const timer = setTimeout(() => {
              const curPending = this.disconnectedRuns.get(disconnectedWorkerId);
              if (!curPending || curPending.runId !== runId) return;
              this.disconnectedRuns.delete(disconnectedWorkerId);

              const latestRun = db.prepare('SELECT id, status FROM training_runs WHERE id = ?').get(runId);
              if (latestRun && latestRun.status === 'running') {
                const errMsg = `GPU worker disconnected mid-run (no reconnect within ${graceSec}s)`;
                db.prepare(
                  "UPDATE training_runs SET status = 'failed', error_msg = ?, finished_at = ?, eta_sec = 0 WHERE id = ?"
                ).run(errMsg, Date.now(), runId);
                this._clearPendingStop(runId);
                this._appendRunLog(runId, `[Hub] ${errMsg}.`);
                this.broadcastToAll('run_update', {
                  runId,
                  status: 'failed',
                  stopping: false,
                  errorMsg: errMsg,
                });
                this.dispatchQueue();
              }
            }, DISCONNECT_GRACE_MS);

            this.disconnectedRuns.set(workerId, {
              runId,
              userId: worker.activeRunUserId,
              ownerName: worker.activeRunOwnerName,
              workerName,
              disconnectedAt: Date.now(),
              timer,
            });
          }
        }
        for (const [reqId, st] of this.activeInferences.entries()) {
          if (st.workerId === workerId) {
            this.activeInferences.delete(reqId);
            if (st.internal) {
              st.reject(Object.assign(new Error('GPU 节点已断开连接'),{code:'PLOT_DISCONNECTED'}));
            } else if (st.res && !st.res.writableEnded) {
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
      workCorpus: w.workCorpus,
      rewriteProbe: w.rewriteProbe,
      sceneTraining: w.sceneTraining,
      plotBatch: w.plotBatch,
      plotEngine: w.plotEngine,
      engine: w.engine,
      gpuName: w.gpuName,
      vramTotalMb: w.vramTotalMb,
      computeCap: w.computeCap,
      baseModel: w.baseModel,
      activeModelKey: w.activeModelKey,
      precision: w.precision,
      status: w.status,
      loadedLoras: w.loadedLoras,
      busyByOther: Boolean(w.activeRunId && w.activeRunUserId && w.activeRunUserId !== viewerUserId),
      activeRunId: w.activeRunId,
      activeRunOwnerName: w.activeRunOwnerName,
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

  listOnlineInferenceWorkers() {
    return [...this.workers.values()].filter(
      (w) => (w.role === 'infer' || w.role === 'both') && w.ws.readyState === 1
    );
  }

  pickInferenceWorker({ targetBaseModel = null, targetFullKey = null, requireExactMatch = false, workerId = null, schedule } = {}) {
    if(schedule)return scheduledWorkers(this.listOnlineInferenceWorkers(),schedule)[0]||null;
    const candidates = this.listOnlineInferenceWorkers().filter(
      (w) => (!workerId || (w.id === workerId && ['idle','inferring'].includes(w.status))) &&
        w.status !== 'training' && w.status !== 'loading_model' && w.status !== 'switching_model'
    );
    if (candidates.length === 0) return null;

    const matches = (w) => {
      if (targetFullKey) {
        return w.activeModelKey === targetFullKey;
      }
      if (targetBaseModel) {
        return w.baseModel === targetBaseModel && !w.activeModelKey;
      }
      return true;
    };

    const exact = candidates.filter(matches);
    const pool = exact.length > 0 ? exact : requireExactMatch ? [] : candidates;
    if (pool.length === 0) return null;

    pool.sort((a, b) => {
      if (a.role === 'infer' && b.role !== 'infer') return -1;
      if (b.role === 'infer' && a.role !== 'infer') return 1;
      if (a.status === 'idle' && b.status !== 'idle') return -1;
      if (b.status === 'idle' && a.status !== 'idle') return 1;
      return 0;
    });
    return pool[0] || null;
  }

  pickTrainingWorker(requireCorpus = false, requireProbe = false, requireScenes = false) {
    const candidates = [...this.workers.values()].filter(
      (w) =>
        (!requireCorpus || w.workCorpus) &&
        (!requireProbe || w.rewriteProbe) &&
        (!requireScenes || w.sceneTraining) &&
        (w.role === 'train' || w.role === 'both') &&
        !w.activeRunId &&
        !w.stoppingRunId &&
        w.status !== 'training' &&
        w.status !== 'loading_model' &&
        w.status !== 'switching_model' &&
        w.ws.readyState === 1
    );
    candidates.sort((a, b) => {
      if (a.role === 'train' && b.role !== 'train') return -1;
      if (b.role === 'train' && a.role !== 'train') return 1;
      return b.vramTotalMb - a.vramTotalMb;
    });
    return candidates[0] || null;
  }

  isQueuePaused() {
    return getSetting('queue_paused', '0') === '1';
  }

  setQueuePaused(paused) {
    const next = Boolean(paused);
    setSetting('queue_paused', next ? '1' : '0');
    this.broadcastToAll('queue_state', { paused: next });
    if (!next) {
      this.dispatchQueue();
    }
    return next;
  }

  hasRunningTraining() {
    const row = db.prepare("SELECT id FROM training_runs WHERE status = 'running' LIMIT 1").get();
    return Boolean(row);
  }

  dispatchQueue() {
    if (this.isQueuePaused()) return;

    while (true) {

      const available = this.pickTrainingWorker();
      if (!available) return;
      const compatible = available.workCorpus ? available : this.pickTrainingWorker(true);
      // Preserve queue order among compatible jobs without blocking legacy workers.
      const queuedRuns = db.prepare(
        `SELECT * FROM training_runs WHERE status = 'queued'
         ORDER BY CASE WHEN queue_order > 0 THEN queue_order ELSE created_at END ASC, created_at ASC`
      ).iterate();
      let job = null;
      for (const run of queuedRuns) {
        const config = JSON.parse(run.config_json || '{}');
        const needsUpgrade = config._workPlan || config._budgetCheck || config.pairedProbe ||
          (run.train_method === 'dpo_lora' && run.resume_adapter_id);
        const worker = config._probe?.suite || config.retainSnapshots || config._workPlan?.works?.some(w=>w.sceneVersion)
          ? this.pickTrainingWorker(!!needsUpgrade, !!config._probe, true)
          : config._probe ? this.pickTrainingWorker(!!needsUpgrade, true)
          : needsUpgrade ? compatible : available;
        if (worker) { job = {run,config,worker}; break; }
      }
      if (!job) return;
      const {run: nextRun,config,worker} = job;

      let dataset = null;
      if (nextRun.dataset_file_path && fs.existsSync(nextRun.dataset_file_path)) {
        dataset = {
          id: nextRun.dataset_id,
          format: nextRun.dataset_format || 'mixed',
        };
      } else {
        dataset = db.prepare('SELECT * FROM datasets WHERE id = ?').get(nextRun.dataset_id);
      }
      if (!dataset) {
        const errMsg = '所选数据集已不存在，无法启动排队任务';
        const now = Date.now();
        db.prepare(
          "UPDATE training_runs SET status = 'failed', error_msg = ?, finished_at = ?, eta_sec = 0 WHERE id = ?"
        ).run(errMsg, now, nextRun.id);
        this._appendRunLog(nextRun.id, `[Queue] ${errMsg}，自动跳过并继续调度下一任务。`);
        this.broadcastToAll('run_update', {
          runId: nextRun.id,
          status: 'failed',
          errorMsg: errMsg,
          finishedAt: now,
        });
        continue;
      }

      const parsedConfig = config;

      let resumeAdapter = null;
      if (nextRun.resume_adapter_id) {
        const parent = db
          .prepare('SELECT * FROM lora_adapters WHERE id = ? OR adapter_key = ?')
          .get(nextRun.resume_adapter_id, nextRun.resume_adapter_id);
        if (!parent) {
          const errMsg = '要继续训练的源模型版本已不存在，无法启动任务';
          const now = Date.now();
          db.prepare(
            "UPDATE training_runs SET status = 'failed', error_msg = ?, finished_at = ?, eta_sec = 0 WHERE id = ?"
          ).run(errMsg, now, nextRun.id);
          this._appendRunLog(nextRun.id, `[Queue] ${errMsg}，自动跳过并继续调度下一任务。`);
          this.broadcastToAll('run_update', {
            runId: nextRun.id,
            status: 'failed',
            errorMsg: errMsg,
            finishedAt: now,
          });
          continue;
        }
        resumeAdapter = {
          id: parent.id,
          name: parent.name,
          adapterKey: parent.adapter_key,
          baseModel: parent.base_model,
          artifactType: parent.artifact_type || 'lora',
          storageType: parent.storage_type,
          storageUri: parent.storage_uri,
        };
      }

      const owner = db.prepare('SELECT display_name FROM users WHERE id = ?').get(nextRun.user_id);
      const now = Date.now();

      worker.activeRunId = nextRun.id;
      worker.activeRunUserId = nextRun.user_id;
      worker.activeRunOwnerName = owner?.display_name || null;
      worker.dispatchedAt = now;
      worker.status = 'training';

      db.prepare(
        "UPDATE training_runs SET status = 'running', worker_id = ?, worker_gpu = ?, started_at = ? WHERE id = ?"
      ).run(worker.id, worker.gpuName, now, nextRun.id);

      this._appendRunLog(
        nextRun.id,
        `[Queue] 已自动调度至训练节点 ${worker.name} (${worker.gpuName})，开始准备训练...`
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
          trainMethod: nextRun.train_method || parsedConfig.trainMethod || 'sft_lora',
          adapterKey,
          resumeAdapter,
          config: parsedConfig,
          storageConfig,
        })
      );

      this.broadcastToAll('run_update', {
        runId: nextRun.id,
        status: 'running',
        workerGpu: worker.gpuName,
      });
      this.broadcastWorkersToAll();
    }
  }

  stopTrainingRun(runId, { discard = false } = {}) {
    this._recordPendingStop(runId, Boolean(discard));
    for (const w of this.workers.values()) {
      if ((w.activeRunId === runId || w.stoppingRunId === runId) && w.ws.readyState === 1) {
        if (discard && w.activeRunId === runId) {
          w.stoppingRunId = runId;
          w.stoppingSentAt = Date.now();
        }
        w.ws.send(JSON.stringify({ type: 'train_stop', runId, discard: Boolean(discard) }));
        return true;
      }
    }
    return false;
  }

  mountLoraOnInferenceWorker(adapter) {
    if ((adapter.artifact_type || 'lora') === 'full') {
      return this.requestSwitchModel({
        targetBaseModel: adapter.base_model,
        fullAdapter: adapter,
      });
    }
    const worker = this.pickInferenceWorker({
      targetBaseModel: adapter.base_model,
      requireExactMatch: true,
    });
    if (!worker) {
      return {
        ok: false,
        status: 409,
        code: 'MODEL_SWITCH_REQUIRED',
        error: `当前在线推理节点未加载 ${adapter.base_model}，请先切换推理底座后再挂载该 LoRA`,
      };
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

  requestSwitchModel({ workerId = null, targetBaseModel, fullAdapter = null, preMountLora = null }) {
    const allInfer = this.listOnlineInferenceWorkers();
    if (allInfer.length === 0) {
      return {
        ok: false,
        status: 503,
        error: '当前没有在线的推理 GPU 节点，请先在「节点与权限」接入算力节点',
      };
    }

    let candidate = workerId ? allInfer.find((w) => w.id === workerId) : null;
    if (workerId && !candidate) {
      return { ok: false, status: 404, error: '指定的推理节点不在线' };
    }

    if (!candidate) {
      const idlePool = allInfer.filter((w) => w.status === 'idle');
      if (idlePool.length === 0) {
        return {
          ok: false,
          status: 409,
          error: '所有在线推理节点当前都在生成或训练中，为避免打断协作者，请稍候待空闲后再切换底座',
        };
      }
      idlePool.sort((a, b) => {
        if (a.role === 'infer' && b.role !== 'infer') return -1;
        if (b.role === 'infer' && a.role !== 'infer') return 1;
        return 0;
      });
      candidate = idlePool[0];
    } else if (candidate.status !== 'idle') {
      return {
        ok: false,
        status: 409,
        error: `推理节点 ${candidate.name} 当前处于 ${candidate.status} 状态，暂不打断切换`,
      };
    }

    const requestId = `sw_${crypto.randomBytes(6).toString('hex')}`;
    candidate.status = 'loading_model';
    const storageConfig = getStorageConfigForWorker();

    candidate.ws.send(
      JSON.stringify({
        type: 'switch_model',
        requestId,
        baseModel: targetBaseModel,
        fullModelInfo: fullAdapter
          ? {
              adapterKey: fullAdapter.adapter_key,
              baseModel: fullAdapter.base_model,
              storageType: fullAdapter.storage_type,
              storageUri: fullAdapter.storage_uri,
              storageConfig,
            }
          : null,
        preMountLora: preMountLora
          ? {
              adapterKey: preMountLora.adapter_key,
              storageType: preMountLora.storage_type,
              storageUri: preMountLora.storage_uri,
              storageConfig,
            }
          : null,
      })
    );

    this.broadcastWorkersToAll();
    return {
      ok: true,
      status: 202,
      switching: true,
      workerId: candidate.id,
      workerName: candidate.name,
      gpuName: candidate.gpuName,
      targetBaseModel,
      targetFullKey: fullAdapter?.adapter_key || null,
    };
  }

  loadingInferenceWorker() {
    return this.listOnlineInferenceWorkers().find(w=>w.status==='loading_model' && !w.activeRunId);
  }

  plotWindow(workerId,schedule) {
    // Keep the original bounded producer and review windows. If the second
    // card reconnects mid-book the existing window can feed it immediately.
    if(schedule?.partnerId)return 16;
    const worker=this.pickInferenceWorker({workerId,schedule}) || (!workerId && !schedule && this.loadingInferenceWorker());
    if(!worker?.plotBatch)return 1;
    const window=plotCapacity(worker);
    return worker.plotEngine==='vllm'?2*window:window;
  }

  async runPlotCompletion(args) {
    const {workerId,schedule,signal}=args;
    let fixed;
    if(!schedule) {
      fixed=this.pickInferenceWorker({workerId});
      if(!fixed && !workerId && this.loadingInferenceWorker()) {
        const until=Date.now()+120_000;
        while(!fixed && this.loadingInferenceWorker() && Date.now()<until) {
          await delay(500,undefined,{signal:signal??undefined});
          fixed=this.pickInferenceWorker();
        }
      }
      if(!fixed)throw Error(workerId?'指定的推理节点已离线，任务已暂停':'当前没有空闲的推理 GPU 节点');
    }
    const candidates=()=>{
      if(schedule)return scheduledWorkers(this.listOnlineInferenceWorkers(),schedule);
      if(this.workers.get(fixed.id)!==fixed || fixed.ws.readyState!==1 ||
        !['idle','inferring'].includes(fixed.status))throw Error('提炼节点已切换或离线，请从断点继续');
      return [fixed];
    };
    for(let attempt=0;;attempt++) {
      try {
        return await this.plotSlots.run(candidates,async worker=>{
          const result=await this.runCompletionOnce({...args,enableThinking:false,plot:!!worker.plotBatch},worker);
          worker.plotFinished=(worker.plotFinished||0)+1;
          return result;
        },signal,args.plotIndex);
      } catch(err) {
        if(signal?.aborted)throw err;
        // Retry only an abandoned transport. Invalid model output and paid
        // review failures still follow their original, bounded quality gates.
        if(!schedule || err.code!=='PLOT_DISCONNECTED' || attempt>=2)throw err;
      }
    }
  }

  runCompletionOnce({ messages, temperature = 0.3, topP = 0.9, maxTokens = 900, enableThinking = false, signal = null,
    plot=false,bulk=false,onPlot }, selected=null) {
    const worker = selected || this.pickInferenceWorker();
    if (!worker) {
      return Promise.reject(new Error('当前没有空闲的推理 GPU 节点'));
    }
    if (signal?.aborted) {
      const abortErr = new Error('请求已中止');
      abortErr.name = 'AbortError';
      return Promise.reject(abortErr);
    }
    const requestId = `int_${crypto.randomBytes(8).toString('hex')}`;
    return new Promise((resolve, reject) => {
      const cleanup = () => {
        clearTimeout(timer);
        signal?.removeEventListener('abort', onAbort);
      };
      const onAbort = () => {
        if (this.activeInferences.has(requestId)) {
          this.activeInferences.delete(requestId);
          if (worker.ws.readyState === 1) {
            worker.ws.send(JSON.stringify({ type: 'infer_abort', requestId }));
          }
          cleanup();
          const abortErr = new Error('请求已中止');
          abortErr.name = 'AbortError';
          reject(abortErr);
        }
      };
      signal?.addEventListener('abort', onAbort, { once: true });

      const timer = setTimeout(() => {
        if (this.activeInferences.has(requestId)) {
          this.activeInferences.delete(requestId);
          if (worker.ws.readyState === 1) {
            worker.ws.send(JSON.stringify({ type: 'infer_abort', requestId }));
          }
          cleanup();
          reject(new Error('在线推理节点响应超时'));
        }
      }, plot && worker.plotEngine==='vllm' ? 480_000 : 180_000);

      this.activeInferences.set(requestId, {
        internal: true,plot,onPlot,
        workerId: worker.id,
        chunks: [],
        resolve: (val) => {
          cleanup();
          resolve(val);
        },
        reject: (err) => {
          cleanup();
          reject(err);
        },
      });

      try {
        worker.ws.send(JSON.stringify({
          type: 'infer_start',
          requestId,
          model: worker.activeModelKey || worker.baseModel,
          adapterInfo: null,
          ...(plot ? {purpose:'sft_plot',bulk:Boolean(bulk),minP:0,presencePenalty:0,dryMultiplier:0} : {}),
          messages,
          temperature,
          topP,
          repetitionPenalty: 1.02,
          maxTokens,
          enableThinking,
        }));
      } catch(error) {
        this.activeInferences.delete(requestId);
        cleanup();
        reject(error);
      }
    });
  }

  startInference({
    req,
    res,
    modelId,
    adapterInfo,
    messages,
    temperature,
    topP,
    topK = 0,
    minP = 0.06,
    repetitionPenalty = 1.0,
    presencePenalty = 0.15,
    seed = null,
    dryMultiplier = 0.8,
    loraScale = 1.0,
    maxTokens,
    enableThinking,
  }) {
    const isFull = Boolean(adapterInfo && (adapterInfo.artifact_type || 'lora') === 'full');
    const targetBaseModel = adapterInfo ? adapterInfo.base_model : modelId;
    const targetFullKey = isFull ? adapterInfo.adapter_key : null;

    const worker = this.pickInferenceWorker({
      targetBaseModel,
      targetFullKey,
      requireExactMatch: true,
    });

    if (!worker) {
      const anyInfer = this.listOnlineInferenceWorkers();
      const trainingAny = [...this.workers.values()].some((w) => w.status === 'training');
      if (anyInfer.length > 0) {
        const loadingAny = anyInfer.some((w) => w.status === 'loading_model' || w.status === 'switching_model');
        if (loadingAny) {
          res.writeHead(503, { 'Content-Type': 'application/json; charset=utf-8' });
          res.end(JSON.stringify({ error: '推理节点正在加载模型权重，请稍候片刻重试。' }));
          return;
        }
        res.writeHead(409, { 'Content-Type': 'application/json; charset=utf-8' });
        res.end(
          JSON.stringify({
            code: 'MODEL_SWITCH_REQUIRED',
            targetModel: modelId,
            targetBaseModel,
            artifactType: adapterInfo ? (isFull ? 'full' : 'lora') : 'base',
            error: isFull
              ? `当前在线推理卡尚未加载全参模型「${adapterInfo.name}」，请先在模型菜单确认切换加载。`
              : `当前在线推理卡加载的是 ${anyInfer[0].activeModelKey || anyInfer[0].baseModel}，与目标底座 ${targetBaseModel} 不一致，请先确认热换底座。`,
          })
        );
        return;
      }

      res.writeHead(503, { 'Content-Type': 'application/json; charset=utf-8' });
      res.end(
        JSON.stringify({
          error: trainingAny
            ? '当前唯一 GPU 节点正在执行训练任务，训练结束后将自动恢复推理（或接入第二张 GPU 分离训推）。'
            : '当前没有在线的 GPU Worker，请在「节点与权限」查看接入命令并启动 GPU 节点。',
        })
      );
      return;
    }

    if (seed !== null && !worker.workCorpus) {
      res.writeHead(409, { 'Content-Type': 'application/json; charset=utf-8' });
      res.end(JSON.stringify({error:'固定种子对照需要更新推理 Worker'}));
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

    res.on('close', () => {
      if (!res.writableEnded && this.activeInferences.has(requestId)) {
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
        model: isFull ? worker.baseModel : modelId,
        adapterInfo:
          adapterInfo && !isFull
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
        topK,
        minP,
        repetitionPenalty,
        presencePenalty,
        dryMultiplier,
        seed,
        loraScale,
        maxTokens,
        enableThinking,
      })
    );
  }
}

export const workerHub = new WorkerHub();
