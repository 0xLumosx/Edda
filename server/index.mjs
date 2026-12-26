import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { fileURLToPath } from 'node:url';
import {
  db,
  LORAS_DIR,
  getSetting,
  setSetting,
  getPublicStorageSettings,
  ensureDefaultNovelForUser,
} from './db.mjs';
import {
  countUsers,
  bootstrapEnvAdminIfNeeded,
  createSession,
  deleteSession,
  getAuthUser,
  makeSessionCookie,
  createInviteCode,
  registerUser,
  loginUser,
} from './auth.mjs';
import { ingestDataset } from './datasets.mjs';
import { workerHub } from './workerHub.mjs';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const ROOT_DIR = path.resolve(__dirname, '..');
const DIST_DIR = path.join(ROOT_DIR, 'dist');

const PORT = Number(process.env.EDDA_PORT || process.env.PORT || 3880);
const HOST = process.env.EDDA_HOST || '0.0.0.0';

bootstrapEnvAdminIfNeeded();

function sendJson(res, status, data, extraHeaders = {}) {
  const body = JSON.stringify(data);
  res.writeHead(status, {
    'Content-Type': 'application/json; charset=utf-8',
    'Cache-Control': 'no-store',
    ...extraHeaders,
  });
  res.end(body);
}

function readJsonBody(req, limitBytes = 25 * 1024 * 1024) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    let total = 0;
    req.on('data', (chunk) => {
      total += chunk.length;
      if (total > limitBytes) {
        reject(new Error('请求体超出大小限制 (25MB)'));
        req.destroy();
        return;
      }
      chunks.push(chunk);
    });
    req.on('end', () => {
      try {
        const raw = Buffer.concat(chunks).toString('utf8');
        resolve(raw ? JSON.parse(raw) : {});
      } catch {
        reject(new Error('无效的 JSON 请求体'));
      }
    });
    req.on('error', reject);
  });
}

function checkWorkerAuth(req, urlObj) {
  const token =
    urlObj.searchParams.get('token') ||
    String(req.headers.authorization || '').replace(/^Bearer\s+/i, '').trim();
  return Boolean(token && token === getSetting('worker_token'));
}

const MIME_TYPES = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.mjs': 'application/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.webp': 'image/webp',
  '.woff2': 'font/woff2',
  '.ico': 'image/x-icon',
};

function serveStatic(res, pathname) {
  if (!fs.existsSync(DIST_DIR)) {
    res.writeHead(404, { 'Content-Type': 'text/plain; charset=utf-8' });
    res.end('Frontend not built yet. Run `npm run build`.');
    return;
  }
  const safePath = pathname === '/' ? '/index.html' : pathname;
  let filePath = path.join(DIST_DIR, path.normalize(safePath).replace(/^(\.\.[/\\])+/, ''));
  if (!filePath.startsWith(DIST_DIR) || !fs.existsSync(filePath) || fs.statSync(filePath).isDirectory()) {
    filePath = path.join(DIST_DIR, 'index.html');
  }
  const ext = path.extname(filePath).toLowerCase();
  res.writeHead(200, { 'Content-Type': MIME_TYPES[ext] || 'application/octet-stream' });
  fs.createReadStream(filePath).pipe(res);
}

function mapChapterRow(row) {
  return {
    id: row.id,
    novelId: row.novel_id,
    number: row.number,
    title: row.title,
    prompt: row.prompt,
    content: row.content,
    thinking: row.thinking,
    modelId: row.model_id,
    modelLabel: row.model_label,
    styleId: row.style_id,
    styleLabel: row.style_label,
    targetWords: row.target_words,
    thinkingEnabled: Boolean(row.thinking_enabled),
    tokensPerSec: row.tokens_per_sec,
    durationSec: row.duration_sec,
    snapshots: JSON.parse(row.snapshots_json || '[]'),
    updatedAt: row.updated_at,
  };
}

function mapRunRow(row) {
  return {
    id: row.id,
    datasetId: row.dataset_id,
    datasetName: row.dataset_name,
    name: row.name,
    baseModel: row.base_model,
    workerId: row.worker_id,
    workerGpu: row.worker_gpu,
    status: row.status,
    config: JSON.parse(row.config_json || '{}'),
    currentStep: row.current_step,
    totalSteps: row.total_steps,
    currentEpoch: row.current_epoch,
    latestLoss: row.latest_loss,
    evalLoss: row.eval_loss,
    latestLr: row.latest_lr,
    etaSec: row.eta_sec,
    errorMsg: row.error_msg,
    startedAt: row.started_at,
    finishedAt: row.finished_at,
    createdAt: row.created_at,
  };
}

const server = http.createServer(async (req, res) => {
  const urlObj = new URL(req.url || '/', `http://${req.headers.host || '127.0.0.1'}`);
  const pathname = urlObj.pathname;
  const method = req.method || 'GET';

  try {
    // ───────── Public Health ─────────
    if (pathname === '/api/ping' && method === 'GET') {
      return sendJson(res, 200, { ok: true, service: 'Edda' });
    }

    // ───────── Worker File Transfer Endpoints (Worker-token auth) ─────────
    const workerDsMatch = pathname.match(/^\/api\/worker\/datasets\/([^/]+)$/);
    if (workerDsMatch && method === 'GET') {
      if (!checkWorkerAuth(req, urlObj)) return sendJson(res, 401, { error: 'Unauthorized worker' });
      const ds = db.prepare('SELECT file_path, filename FROM datasets WHERE id = ?').get(workerDsMatch[1]);
      if (!ds || !fs.existsSync(ds.file_path)) {
        return sendJson(res, 404, { error: 'Dataset file not found' });
      }
      res.writeHead(200, { 'Content-Type': 'application/x-ndjson; charset=utf-8' });
      fs.createReadStream(ds.file_path).pipe(res);
      return;
    }

    const workerLoraChunkMatch = pathname.match(/^\/api\/worker\/loras\/([a-zA-Z0-9_-]+)\/upload-chunk$/);
    if (workerLoraChunkMatch && method === 'POST') {
      if (!checkWorkerAuth(req, urlObj)) return sendJson(res, 401, { error: 'Unauthorized worker' });
      const key = workerLoraChunkMatch[1];
      const index = Number(urlObj.searchParams.get('index') || 0);
      const total = Math.max(1, Number(urlObj.searchParams.get('total') || 1));
      const chunkDir = path.join(LORAS_DIR, `${key}.chunks`);
      const destPath = path.join(LORAS_DIR, `${key}.tar.gz`);
      fs.mkdirSync(chunkDir, { recursive: true });
      const chunks = [];
      await new Promise((resolve, reject) => {
        req.on('data', (c) => chunks.push(c));
        req.on('end', resolve);
        req.on('error', reject);
      });
      fs.writeFileSync(path.join(chunkDir, `${index}.bin`), Buffer.concat(chunks));
      if (index + 1 >= total) {
        const outFd = fs.openSync(destPath, 'w');
        try {
          for (let i = 0; i < total; i++) {
            const p = path.join(chunkDir, `${i}.bin`);
            if (!fs.existsSync(p)) throw new Error(`Missing chunk ${i}/${total}`);
            fs.writeSync(outFd, fs.readFileSync(p));
          }
        } finally {
          fs.closeSync(outFd);
        }
        fs.rmSync(chunkDir, { recursive: true, force: true });
        const stat = fs.statSync(destPath);
        return sendJson(res, 200, {
          ok: true,
          done: true,
          storageType: 'local',
          storageUri: `local://${key}.tar.gz`,
          sizeMb: Number((stat.size / (1024 * 1024)).toFixed(2)),
        });
      }
      return sendJson(res, 200, { ok: true, done: false, index });
    }

    const workerLoraUploadMatch = pathname.match(/^\/api\/worker\/loras\/([a-zA-Z0-9_-]+)\/upload$/);
    if (workerLoraUploadMatch && method === 'POST') {
      if (!checkWorkerAuth(req, urlObj)) return sendJson(res, 401, { error: 'Unauthorized worker' });
      const key = workerLoraUploadMatch[1];
      const destPath = path.join(LORAS_DIR, `${key}.tar.gz`);
      const ws = fs.createWriteStream(destPath);
      await new Promise((resolve, reject) => {
        req.pipe(ws);
        ws.on('finish', resolve);
        ws.on('error', reject);
        req.on('error', reject);
      });
      const stat = fs.statSync(destPath);
      return sendJson(res, 200, {
        ok: true,
        storageType: 'local',
        storageUri: `local://${key}.tar.gz`,
        sizeMb: Number((stat.size / (1024 * 1024)).toFixed(2)),
      });
    }

    const workerLoraDownloadMatch = pathname.match(/^\/api\/worker\/loras\/([a-zA-Z0-9_-]+)\/download$/);
    if (workerLoraDownloadMatch && method === 'GET') {
      if (!checkWorkerAuth(req, urlObj)) return sendJson(res, 401, { error: 'Unauthorized worker' });
      const key = workerLoraDownloadMatch[1];
      const filePath = path.join(LORAS_DIR, `${key}.tar.gz`);
      if (!fs.existsSync(filePath)) return sendJson(res, 404, { error: 'Adapter archive not found' });
      res.writeHead(200, { 'Content-Type': 'application/gzip' });
      fs.createReadStream(filePath).pipe(res);
      return;
    }

    // ───────── Auth Routes ─────────
    if (pathname === '/api/auth/status' && method === 'GET') {
      const user = getAuthUser(req);
      return sendJson(res, 200, {
        needsSetup: countUsers() === 0,
        user: user
          ? { id: user.id, username: user.username, displayName: user.displayName, role: user.role }
          : null,
      });
    }

    if (pathname === '/api/auth/register' && method === 'POST') {
      const body = await readJsonBody(req);
      const user = registerUser(body);
      const session = createSession(user.id);
      return sendJson(
        res,
        200,
        { user },
        { 'Set-Cookie': makeSessionCookie(session.token) }
      );
    }

    if (pathname === '/api/auth/login' && method === 'POST') {
      const body = await readJsonBody(req);
      const user = loginUser(body);
      const session = createSession(user.id);
      return sendJson(
        res,
        200,
        { user },
        { 'Set-Cookie': makeSessionCookie(session.token) }
      );
    }

    if (pathname === '/api/auth/logout' && method === 'POST') {
      const user = getAuthUser(req);
      if (user) deleteSession(user.sessionToken);
      return sendJson(res, 200, { ok: true }, { 'Set-Cookie': makeSessionCookie('', true) });
    }

    // ───────── All other /api/* require authentication ─────────
    if (pathname.startsWith('/api/')) {
      const user = getAuthUser(req);
      if (!user) {
        return sendJson(res, 401, { error: '请先登录 Edda' });
      }

      // Live SSE stream (workers + current user's training metrics/logs/samples)
      if (pathname === '/api/events' && method === 'GET') {
        res.writeHead(200, {
          'Content-Type': 'text/event-stream; charset=utf-8',
          'Cache-Control': 'no-cache, no-transform',
          Connection: 'keep-alive',
          'X-Accel-Buffering': 'no',
        });
        workerHub.addSseClient(user.id, res);
        res.write(`event: workers\ndata: ${JSON.stringify(workerHub.getPublicWorkers(user.id))}\n\n`);
        const hb = setInterval(() => {
          if (!res.writableEnded) res.write(': ping\n\n');
        }, 20_000);
        req.on('close', () => clearInterval(hb));
        return;
      }

      // Workers status
      if (pathname === '/api/workers' && method === 'GET') {
        return sendJson(res, 200, { workers: workerHub.getPublicWorkers(user.id) });
      }

      // Available Models (Base + own private LoRAs + team shared LoRAs)
      if (pathname === '/api/models' && method === 'GET') {
        const workers = workerHub.getPublicWorkers(user.id);
        const inferWorker = workerHub.pickInferenceWorker();
        const mountedSet = new Set(inferWorker?.loadedLoras || []);

        const adapters = db
          .prepare(
            `SELECT a.*, u.display_name AS owner_name
             FROM lora_adapters a
             JOIN users u ON u.id = a.user_id
             WHERE a.user_id = ? OR a.is_shared = 1
             ORDER BY a.created_at DESC`
          )
          .all(user.id);

        return sendJson(res, 200, {
          connected: Boolean(inferWorker),
          anyWorkerConnected: workers.length > 0,
          activeWorker: inferWorker
            ? {
                id: inferWorker.id,
                name: inferWorker.name,
                gpuName: inferWorker.gpuName,
                status: inferWorker.status,
                baseModel: inferWorker.baseModel,
                precision: inferWorker.precision,
              }
            : null,
          baseModel: inferWorker?.baseModel || 'Qwen/Qwen3-8B',
          adapters: adapters.map((a) => ({
            id: a.id,
            runId: a.run_id,
            name: a.name,
            adapterKey: a.adapter_key,
            baseModel: a.base_model,
            storageType: a.storage_type,
            storageUri: a.storage_uri,
            isShared: Boolean(a.is_shared),
            isOwner: a.user_id === user.id,
            ownerName: a.owner_name,
            notes: a.notes,
            finalLoss: a.final_loss,
            sizeMb: a.size_mb,
            mounted: mountedSet.has(a.adapter_key),
            createdAt: a.created_at,
          })),
        });
      }

      // ───────── Multi-Tenant Novels & Chapters (Write workspace) ─────────
      if (pathname === '/api/workspace' && method === 'GET') {
        const { novel, chapters } = ensureDefaultNovelForUser(user.id);
        return sendJson(res, 200, {
          novel: {
            id: novel.id,
            title: novel.title,
            worldSetting: novel.world_setting,
            characters: novel.characters,
            recap: novel.recap,
            injectIntoPrompt: Boolean(novel.inject_into_prompt),
            updatedAt: novel.updated_at,
          },
          chapters: chapters.map(mapChapterRow),
        });
      }

      const novelMatch = pathname.match(/^\/api\/novels\/([^/]+)$/);
      if (novelMatch && method === 'PUT') {
        const body = await readJsonBody(req);
        const existing = db
          .prepare('SELECT id FROM novels WHERE id = ? AND user_id = ?')
          .get(novelMatch[1], user.id);
        if (!existing) return sendJson(res, 404, { error: '作品不存在' });

        db.prepare(
          `UPDATE novels
           SET title = ?, world_setting = ?, characters = ?, recap = ?, inject_into_prompt = ?, updated_at = ?
           WHERE id = ? AND user_id = ?`
        ).run(
          String(body.title ?? '未命名长篇'),
          String(body.worldSetting ?? ''),
          String(body.characters ?? ''),
          String(body.recap ?? ''),
          body.injectIntoPrompt ? 1 : 0,
          Date.now(),
          existing.id,
          user.id
        );
        return sendJson(res, 200, { ok: true });
      }

      const addChapMatch = pathname.match(/^\/api\/novels\/([^/]+)\/chapters$/);
      if (addChapMatch && method === 'POST') {
        const body = await readJsonBody(req);
        const novel = db
          .prepare('SELECT id FROM novels WHERE id = ? AND user_id = ?')
          .get(addChapMatch[1], user.id);
        if (!novel) return sendJson(res, 404, { error: '作品不存在' });

        const maxNum = db
          .prepare('SELECT COALESCE(MAX(number), 0) AS m FROM chapters WHERE novel_id = ? AND user_id = ?')
          .get(novel.id, user.id);
        const nextNum = Number(maxNum?.m || 0) + 1;
        const chapId = `chap_${crypto.randomBytes(6).toString('hex')}`;
        const now = Date.now();
        db.prepare(
          `INSERT INTO chapters
           (id, novel_id, user_id, number, title, model_id, model_label, style_id, style_label, target_words, thinking_enabled, updated_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
        ).run(
          chapId,
          novel.id,
          user.id,
          nextNum,
          String(body.title || `第${nextNum}章`),
          String(body.modelId || 'Qwen/Qwen3-8B'),
          String(body.modelLabel || 'Edda Base'),
          String(body.styleId || 'minimal-cold'),
          String(body.styleLabel || '白描冷峻'),
          Number(body.targetWords || 1000),
          body.thinkingEnabled === false ? 0 : 1,
          now
        );
        const row = db.prepare('SELECT * FROM chapters WHERE id = ?').get(chapId);
        return sendJson(res, 200, { chapter: mapChapterRow(row) });
      }

      const chapMatch = pathname.match(/^\/api\/chapters\/([^/]+)$/);
      if (chapMatch && method === 'PUT') {
        const body = await readJsonBody(req);
        const existing = db
          .prepare('SELECT * FROM chapters WHERE id = ? AND user_id = ?')
          .get(chapMatch[1], user.id);
        if (!existing) return sendJson(res, 404, { error: '章节不存在' });

        db.prepare(
          `UPDATE chapters
           SET title = ?, prompt = ?, content = ?, thinking = ?, model_id = ?, model_label = ?,
               style_id = ?, style_label = ?, target_words = ?, thinking_enabled = ?,
               tokens_per_sec = ?, duration_sec = ?, snapshots_json = ?, updated_at = ?
           WHERE id = ? AND user_id = ?`
        ).run(
          String(body.title ?? existing.title),
          String(body.prompt ?? existing.prompt),
          String(body.content ?? existing.content),
          String(body.thinking ?? existing.thinking),
          String(body.modelId ?? existing.model_id),
          String(body.modelLabel ?? existing.model_label),
          String(body.styleId ?? existing.style_id),
          String(body.styleLabel ?? existing.style_label),
          Number(body.targetWords ?? existing.target_words),
          body.thinkingEnabled === undefined
            ? existing.thinking_enabled
            : body.thinkingEnabled
              ? 1
              : 0,
          body.tokensPerSec !== undefined ? body.tokensPerSec : existing.tokens_per_sec,
          body.durationSec !== undefined ? body.durationSec : existing.duration_sec,
          body.snapshots !== undefined ? JSON.stringify(body.snapshots) : existing.snapshots_json,
          Date.now(),
          existing.id,
          user.id
        );
        return sendJson(res, 200, { ok: true });
      }

      if (chapMatch && method === 'DELETE') {
        const existing = db
          .prepare('SELECT id, novel_id FROM chapters WHERE id = ? AND user_id = ?')
          .get(chapMatch[1], user.id);
        if (!existing) return sendJson(res, 404, { error: '章节不存在' });
        const countRow = db
          .prepare('SELECT COUNT(*) AS cnt FROM chapters WHERE novel_id = ? AND user_id = ?')
          .get(existing.novel_id, user.id);
        if (Number(countRow?.cnt || 0) <= 1) {
          return sendJson(res, 400, { error: '至少保留一个章节' });
        }
        db.prepare('DELETE FROM chapters WHERE id = ? AND user_id = ?').run(existing.id, user.id);
        // Re-number sequentially
        const rem = db
          .prepare('SELECT id FROM chapters WHERE novel_id = ? AND user_id = ? ORDER BY number ASC')
          .all(existing.novel_id, user.id);
        rem.forEach((r, i) => {
          db.prepare('UPDATE chapters SET number = ? WHERE id = ?').run(i + 1, r.id);
        });
        return sendJson(res, 200, { ok: true });
      }

      // ───────── Streaming Inference ─────────
      if (pathname === '/api/chat/stream' && method === 'POST') {
        const body = await readJsonBody(req);
        const requestedModel = String(body.model || 'Qwen/Qwen3-8B');
        let adapterInfo = null;
        if (requestedModel !== 'Qwen/Qwen3-8B') {
          adapterInfo = db
            .prepare(
              'SELECT * FROM lora_adapters WHERE adapter_key = ? AND (user_id = ? OR is_shared = 1)'
            )
            .get(requestedModel, user.id);
          if (!adapterInfo) {
            return sendJson(res, 403, { error: '该 LoRA 权重不存在或尚未对你共享' });
          }
        }

        workerHub.startInference({
          req,
          res,
          modelId: requestedModel,
          adapterInfo,
          messages: Array.isArray(body.messages) ? body.messages : [],
          temperature: typeof body.temperature === 'number' ? body.temperature : 0.8,
          topP: typeof body.top_p === 'number' ? body.top_p : 0.9,
          repetitionPenalty: typeof body.repetition_penalty === 'number' ? body.repetition_penalty : 1.05,
          maxTokens: typeof body.max_tokens === 'number' ? body.max_tokens : 2048,
          enableThinking: typeof body.enable_thinking === 'boolean' ? body.enable_thinking : true,
        });
        return;
      }

      // ───────── Multi-Tenant Datasets ─────────
      if (pathname === '/api/datasets' && method === 'GET') {
        const rows = db
          .prepare('SELECT * FROM datasets WHERE user_id = ? ORDER BY created_at DESC')
          .all(user.id);
        return sendJson(res, 200, {
          datasets: rows.map((r) => ({
            id: r.id,
            name: r.name,
            filename: r.filename,
            format: r.format,
            sampleCount: r.sample_count,
            totalChars: r.total_chars,
            avgChars: r.avg_chars,
            preview: JSON.parse(r.preview_json || '[]'),
            createdAt: r.created_at,
          })),
        });
      }

      if (pathname === '/api/datasets' && method === 'POST') {
        const body = await readJsonBody(req);
        const result = ingestDataset({
          userId: user.id,
          name: body.name,
          filename: body.filename,
          content: body.content,
          chunkOptions: body.chunkOptions || {},
        });
        const now = Date.now();
        db.prepare(
          `INSERT INTO datasets
           (id, user_id, name, filename, format, file_path, sample_count, total_chars, avg_chars, preview_json, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
        ).run(
          result.id,
          user.id,
          result.name,
          result.filename,
          result.format,
          result.filePath,
          result.sampleCount,
          result.totalChars,
          result.avgChars,
          JSON.stringify(result.preview),
          now
        );
        return sendJson(res, 200, {
          dataset: {
            id: result.id,
            name: result.name,
            filename: result.filename,
            format: result.format,
            sampleCount: result.sampleCount,
            totalChars: result.totalChars,
            avgChars: result.avgChars,
            preview: result.preview,
            createdAt: now,
          },
        });
      }

      const dsMatch = pathname.match(/^\/api\/datasets\/([^/]+)$/);
      if (dsMatch && method === 'DELETE') {
        const row = db
          .prepare('SELECT id, file_path FROM datasets WHERE id = ? AND user_id = ?')
          .get(dsMatch[1], user.id);
        if (!row) return sendJson(res, 404, { error: '数据集不存在' });
        db.prepare('DELETE FROM datasets WHERE id = ? AND user_id = ?').run(row.id, user.id);
        if (row.file_path && fs.existsSync(row.file_path)) {
          fs.unlinkSync(row.file_path);
        }
        return sendJson(res, 200, { ok: true });
      }

      // ───────── Multi-Tenant Training Runs ─────────
      if (pathname === '/api/runs' && method === 'GET') {
        const rows = db
          .prepare('SELECT * FROM training_runs WHERE user_id = ? ORDER BY created_at DESC LIMIT 50')
          .all(user.id);
        return sendJson(res, 200, { runs: rows.map(mapRunRow) });
      }

      if (pathname === '/api/runs' && method === 'POST') {
        const body = await readJsonBody(req);
        const ds = db
          .prepare('SELECT * FROM datasets WHERE id = ? AND user_id = ?')
          .get(body.datasetId, user.id);
        if (!ds) return sendJson(res, 400, { error: '请选择一个属于你的有效数据集' });

        const runId = `run_${crypto.randomBytes(6).toString('hex')}`;
        const runName = String(body.name || `${ds.name}-lora`).trim().slice(0, 80);
        const baseModel = String(body.baseModel || 'Qwen/Qwen3-8B').trim();
        const cfg = body.config && typeof body.config === 'object' ? body.config : {};
        const now = Date.now();

        db.prepare(
          `INSERT INTO training_runs
           (id, user_id, dataset_id, dataset_name, name, base_model, status, config_json, created_at)
           VALUES (?, ?, ?, ?, ?, ?, 'queued', ?, ?)`
        ).run(runId, user.id, ds.id, ds.name, runName, baseModel, JSON.stringify(cfg), now);

        workerHub.dispatchQueue();
        const row = db.prepare('SELECT * FROM training_runs WHERE id = ?').get(runId);
        return sendJson(res, 200, { run: mapRunRow(row) });
      }

      const runDetailMatch = pathname.match(/^\/api\/runs\/([^/]+)$/);
      if (runDetailMatch && method === 'GET') {
        const row = db
          .prepare('SELECT * FROM training_runs WHERE id = ? AND user_id = ?')
          .get(runDetailMatch[1], user.id);
        if (!row) return sendJson(res, 404, { error: '训练任务不存在' });

        const metrics = db
          .prepare('SELECT step, epoch, train_loss, eval_loss, lr, grad_norm, created_at FROM training_metrics WHERE run_id = ? ORDER BY step ASC')
          .all(row.id);
        const samples = db
          .prepare('SELECT step, prompt, output, created_at FROM training_samples WHERE run_id = ? ORDER BY step ASC')
          .all(row.id);
        const logs = db
          .prepare('SELECT line, created_at FROM training_logs WHERE run_id = ? ORDER BY id DESC LIMIT 200')
          .all(row.id)
          .reverse();
        const adapter = db
          .prepare('SELECT * FROM lora_adapters WHERE run_id = ? AND user_id = ? LIMIT 1')
          .get(row.id, user.id);

        return sendJson(res, 200, {
          run: mapRunRow(row),
          metrics: metrics.map((m) => ({
            step: m.step,
            epoch: m.epoch,
            trainLoss: m.train_loss,
            evalLoss: m.eval_loss,
            lr: m.lr,
            gradNorm: m.grad_norm,
            ts: m.created_at,
          })),
          samples: samples.map((s) => ({
            step: s.step,
            prompt: s.prompt,
            output: s.output,
            ts: s.created_at,
          })),
          logs: logs.map((l) => ({ line: l.line, ts: l.created_at })),
          adapter: adapter
            ? {
                id: adapter.id,
                name: adapter.name,
                adapterKey: adapter.adapter_key,
                storageType: adapter.storage_type,
                storageUri: adapter.storage_uri,
                isShared: Boolean(adapter.is_shared),
                finalLoss: adapter.final_loss,
                sizeMb: adapter.size_mb,
              }
            : null,
        });
      }

      if (runDetailMatch && method === 'DELETE') {
        const row = db
          .prepare('SELECT id, status FROM training_runs WHERE id = ? AND user_id = ?')
          .get(runDetailMatch[1], user.id);
        if (!row) return sendJson(res, 404, { error: '训练任务不存在' });
        if (row.status === 'running') {
          return sendJson(res, 400, { error: '请先停止正在运行的训练任务后再删除' });
        }
        db.prepare('DELETE FROM training_runs WHERE id = ? AND user_id = ?').run(row.id, user.id);
        return sendJson(res, 200, { ok: true });
      }

      const runStopMatch = pathname.match(/^\/api\/runs\/([^/]+)\/stop$/);
      if (runStopMatch && method === 'POST') {
        const row = db
          .prepare('SELECT id, status FROM training_runs WHERE id = ? AND user_id = ?')
          .get(runStopMatch[1], user.id);
        if (!row) return sendJson(res, 404, { error: '训练任务不存在' });
        if (row.status === 'queued') {
          db.prepare("UPDATE training_runs SET status = 'stopped', finished_at = ? WHERE id = ?").run(
            Date.now(),
            row.id
          );
          return sendJson(res, 200, { ok: true, status: 'stopped' });
        }
        workerHub.stopTrainingRun(row.id);
        return sendJson(res, 200, { ok: true, stopping: true });
      }

      // ───────── LoRA Adapters (Publish Shared / Hot Mount / Delete) ─────────
      const loraPatchMatch = pathname.match(/^\/api\/loras\/([^/]+)$/);
      if (loraPatchMatch && method === 'PATCH') {
        const body = await readJsonBody(req);
        const existing = db
          .prepare('SELECT * FROM lora_adapters WHERE id = ? AND user_id = ?')
          .get(loraPatchMatch[1], user.id);
        if (!existing) return sendJson(res, 404, { error: '仅权重所有者可修改共享状态' });

        db.prepare('UPDATE lora_adapters SET is_shared = ?, name = ?, notes = ? WHERE id = ?').run(
          body.isShared !== undefined ? (body.isShared ? 1 : 0) : existing.is_shared,
          body.name !== undefined ? String(body.name).trim() || existing.name : existing.name,
          body.notes !== undefined ? String(body.notes) : existing.notes,
          existing.id
        );
        return sendJson(res, 200, { ok: true });
      }

      if (loraPatchMatch && method === 'DELETE') {
        const existing = db
          .prepare('SELECT * FROM lora_adapters WHERE id = ? AND user_id = ?')
          .get(loraPatchMatch[1], user.id);
        if (!existing) return sendJson(res, 404, { error: '仅权重所有者可删除' });
        db.prepare('DELETE FROM lora_adapters WHERE id = ?').run(existing.id);
        if (existing.storage_type === 'local') {
          const p = path.join(LORAS_DIR, `${existing.adapter_key}.tar.gz`);
          if (fs.existsSync(p)) fs.unlinkSync(p);
        }
        return sendJson(res, 200, { ok: true });
      }

      const loraMountMatch = pathname.match(/^\/api\/loras\/([^/]+)\/mount$/);
      if (loraMountMatch && method === 'POST') {
        const adapter = db
          .prepare('SELECT * FROM lora_adapters WHERE id = ? AND (user_id = ? OR is_shared = 1)')
          .get(loraMountMatch[1], user.id);
        if (!adapter) return sendJson(res, 404, { error: '权重不存在或无权限访问' });
        const result = workerHub.mountLoraOnInferenceWorker(adapter);
        return sendJson(res, result.ok ? 200 : 503, result);
      }

      // ───────── Admin Routes (Nodes, Invites, Storage Config) ─────────
      if (pathname.startsWith('/api/admin/')) {
        if (user.role !== 'admin') {
          return sendJson(res, 403, { error: '需要管理员权限' });
        }

        if (pathname === '/api/admin/overview' && method === 'GET') {
          const invites = db
            .prepare(
              `SELECT i.code, i.created_at, i.used_at, u.username AS used_by_username
               FROM invite_codes i LEFT JOIN users u ON u.id = i.used_by
               ORDER BY i.created_at DESC LIMIT 30`
            )
            .all();
          const members = db
            .prepare('SELECT id, username, display_name, role, created_at FROM users ORDER BY created_at ASC')
            .all();
          return sendJson(res, 200, {
            workerToken: getSetting('worker_token'),
            storage: getPublicStorageSettings(),
            invites,
            members: members.map((m) => ({
              id: m.id,
              username: m.username,
              displayName: m.display_name,
              role: m.role,
              createdAt: m.created_at,
            })),
          });
        }

        if (pathname === '/api/admin/invites' && method === 'POST') {
          const code = createInviteCode(user.id);
          return sendJson(res, 200, { code });
        }

        if (pathname === '/api/admin/storage' && method === 'POST') {
          const body = await readJsonBody(req);
          if (['hf', 's3', 'local'].includes(body.storageMode)) {
            setSetting('storage_mode', body.storageMode);
          }
          if (typeof body.hfRepoId === 'string') setSetting('hf_repo_id', body.hfRepoId.trim());
          if (typeof body.hfToken === 'string' && body.hfToken.trim()) {
            setSetting('hf_token', body.hfToken.trim());
          }
          if (typeof body.s3Endpoint === 'string') setSetting('s3_endpoint', body.s3Endpoint.trim());
          if (typeof body.s3Bucket === 'string') setSetting('s3_bucket', body.s3Bucket.trim());
          if (typeof body.s3AccessKey === 'string' && body.s3AccessKey.trim()) {
            setSetting('s3_access_key', body.s3AccessKey.trim());
          }
          if (typeof body.s3SecretKey === 'string' && body.s3SecretKey.trim()) {
            setSetting('s3_secret_key', body.s3SecretKey.trim());
          }
          return sendJson(res, 200, { ok: true, storage: getPublicStorageSettings() });
        }

        if (pathname === '/api/admin/worker-token/rotate' && method === 'POST') {
          const next = `edda_wk_${crypto.randomBytes(18).toString('hex')}`;
          setSetting('worker_token', next);
          return sendJson(res, 200, { workerToken: next });
        }
      }

      return sendJson(res, 404, { error: `Unknown API route: ${pathname}` });
    }

    return serveStatic(res, pathname);
  } catch (err) {
    console.error('[Edda Server Error]', err);
    return sendJson(res, 400, { error: err?.message || '服务器处理失败' });
  }
});

workerHub.attach(server);

server.listen(PORT, HOST, () => {
  console.log(`[Edda] Control Plane listening at http://${HOST}:${PORT}`);
  console.log(`[Edda] Worker WebSocket endpoint: ws://${HOST}:${PORT}/ws/worker`);
});
