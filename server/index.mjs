import { memoryReviewMessages, verifyMemoryReview } from './memoryReview.mjs';
import {bookEndpoint} from './bookJobs.mjs';
import { recoverInterruptedRuns } from './db.mjs';
import { trainingProbe, rewriteSuite } from '../src/lib/trainingProbe.ts';
import http from 'node:http';
import { Worker } from 'node:worker_threads';
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import zlib from 'node:zlib';
import { fileURLToPath } from 'node:url';
import {
  DATASETS_DIR,
  DEFAULT_BASE_MODEL,
  db,
  LORAS_DIR,
  getSetting,
  setSetting,
  getPublicStorageSettings,
  getStorageConfigForWorker,
  getEditorBrainConfigForServer,
  getPublicEditorBrainConfig,
  getEmbeddingConfigForServer,
  getPublicEmbeddingConfig,
  createNovelForUser,
  listNovelsForUser,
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
import {proofPreview,publishProof,getEdition} from './proofreading.mjs';
import { ingestDataset, readDatasetRecords, originalFiles } from './datasets.mjs';
import {
  callExternalOpenAi,
  clearSynthCheckpoint,
  listSynthCheckpoints,
  retrieveHistoricalContext,
  synthesizeMemoryAlignedSft,
} from './memory.mjs';
import {
  applyMemoryDiffToNovel,
  buildMemoryDiffExtractionMessages,
  deleteChapterAndRemapMemory,
  compileSceneContext,
  ensureNovelChunksIndexed,
  fetchEmbeddings,
  getNovelMemoryBundle,
  indexChapterMemoryChunks,
  saveNovelMemoryBundle,
} from './memoryCompiler.mjs';
import { workerHub } from './workerHub.mjs';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const ROOT_DIR = path.resolve(__dirname, '..');
const DIST_DIR = path.join(ROOT_DIR, 'dist');
const activeSynthJobs = new Map();
const loraFileHashCache = new Map();

function getCachedFileSha256(filePath) {
  const stat = fs.statSync(filePath);
  const cached = loraFileHashCache.get(filePath);
  if (cached && cached.size === stat.size && cached.mtimeMs === stat.mtimeMs) {
    return { size: stat.size, sha256: cached.sha256 };
  }
  const hash = crypto.createHash('sha256');
  const fd = fs.openSync(filePath, 'r');
  const buf = Buffer.allocUnsafe(1024 * 1024);
  try {
    let bytesRead = 0;
    while ((bytesRead = fs.readSync(fd, buf, 0, buf.length, null)) > 0) {
      hash.update(bytesRead === buf.length ? buf : buf.subarray(0, bytesRead));
    }
  } finally {
    fs.closeSync(fd);
  }
  const sha256 = hash.digest('hex');
  loraFileHashCache.set(filePath, { size: stat.size, mtimeMs: stat.mtimeMs, sha256 });
  if (loraFileHashCache.size > 64) {
    const oldest = loraFileHashCache.keys().next().value;
    if (oldest) loraFileHashCache.delete(oldest);
  }
  return { size: stat.size, sha256 };
}

const PORT = Number(process.env.EDDA_PORT || process.env.PORT || 3880);
const HOST = process.env.EDDA_HOST || '0.0.0.0';
const ALLOWED_TRAIN_METHODS = new Set(['sft_lora', 'cpt_lora', 'dpo_lora', 'full_ft']);

recoverInterruptedRuns();
bootstrapEnvAdminIfNeeded();
let buildingCorpus = false;
let scanningPlots = false;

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
  const cacheControl =
    ext === '.html'
      ? 'no-cache, no-store, must-revalidate'
      : pathname.startsWith('/assets/')
        ? 'public, max-age=31536000, immutable'
        : 'no-cache';
  res.writeHead(200, {
    'Content-Type': MIME_TYPES[ext] || 'application/octet-stream',
    'Cache-Control': cacheControl,
  });
  fs.createReadStream(filePath).pipe(res);
}

function safeParseJson(str, fallback) {
  try {
    return JSON.parse(str);
  } catch {
    return fallback;
  }
}

function stripJsonFenceServer(raw) {
  const trimmed = String(raw || '').trim();
  const thinkEnd = trimmed.lastIndexOf('</think>');
  const cleaned = thinkEnd !== -1 ? trimmed.slice(thinkEnd + '</think>'.length).trim() : trimmed;
  const fenced = cleaned.match(/```(?:json)?\s*([\s\S]*?)```/i);
  if (fenced) return fenced[1].trim();
  const firstBrace = cleaned.indexOf('{');
  const lastBrace = cleaned.lastIndexOf('}');
  if (firstBrace !== -1 && lastBrace > firstBrace) {
    return cleaned.slice(firstBrace, lastBrace + 1);
  }
  return cleaned;
}

async function memoryCompletion(messages, config) {
  const args = { messages, temperature: 0.15, maxTokens: 3000 };
  if (config.ready) {
    return callExternalOpenAi({ ...args, baseUrl: config.baseUrl, apiKey: config.apiKey, model: config.model });
  }
  return workerHub.runCompletionOnce({ ...args, topP: 0.85, enableThinking: false });
}

function mapNovelRow(novel) {
  const bundle = novel?.id && novel?.user_id ? getNovelMemoryBundle(novel.id, novel.user_id) : null;
  return {
    id: novel.id,
    title: novel.title,
    workMode: novel.work_mode === 'short' ? 'short' : 'long',
    theme: novel.theme || '',
    worldSetting: novel.world_setting,
    characters: '',
    characterCards: safeParseJson(novel.character_cards_json || '[]', []),
    roadmap: safeParseJson(novel.roadmap_json || '[]', []),
    foreshadowingItems: safeParseJson(novel.foreshadowing_json || '[]', []),
    canonRules: bundle?.canonRules || [],
    arcs: bundle?.arcs || [],
    epistemicFacts: bundle?.epistemicFacts || [],
    timelineEvents: bundle?.timelineEvents || [],
    chunkStats: bundle?.chunkStats || { totalChunks: 0, embeddedChunks: 0 },
    autoArchive: novel.auto_archive === undefined ? true : Boolean(novel.auto_archive),
    autoCritic: Boolean(novel.auto_critic),
    recap: '',
    injectIntoPrompt: Boolean(novel.inject_into_prompt),
    updatedAt: novel.updated_at,
  };
}

function mapChapterRow(row) {
  return {
    id: row.id,
    novelId: row.novel_id,
    number: row.number,
    title: row.title,
    prompt: row.prompt,
    content: row.content,
    summary: row.summary || '',
    foreshadowing: row.foreshadowing || '',
    archivedContentLen: Number(row.archived_content_len || 0),
    archiveState: row.archive_state || 'ready',
    archivedVersion: Number(row.archived_version || 0),
    thinking: row.thinking,
    modelId: row.model_id,
    modelLabel: row.model_label,
    styleId: row.style_id,
    styleLabel: row.style_label,
    targetWords: row.target_words,
    thinkingEnabled: Boolean(row.thinking_enabled),
    tokensPerSec: row.tokens_per_sec,
    durationSec: row.duration_sec,
    snapshots: safeParseJson(row.snapshots_json || '[]', []),
    contentVersion: Number(row.content_version || 1),
    updatedAt: row.updated_at,
  };
}

function getOrderedQueuedRunIds() {
  return db
    .prepare(
      `SELECT id FROM training_runs
       WHERE status = 'queued'
       ORDER BY CASE WHEN queue_order > 0 THEN queue_order ELSE created_at END ASC, created_at ASC`
    )
    .all()
    .map((r) => r.id);
}

function buildQueuePositionMap() {
  const map = new Map();
  const ids = getOrderedQueuedRunIds();
  ids.forEach((id, idx) => map.set(id, idx + 1));
  return map;
}

function normalizeQueueOrders(orderedIds) {
  const stmt = db.prepare("UPDATE training_runs SET queue_order = ? WHERE id = ? AND status = 'queued'");
  orderedIds.forEach((id, idx) => {
    stmt.run((idx + 1) * 10, id);
  });
}

function resolveTrainingRunSubmission(body, runId) {
  const datasetTag = String(body.datasetTag || '').trim();
  const rawIds = Array.isArray(body.datasetIds)
    ? [...new Set(body.datasetIds.map((x) => String(x || '').trim()).filter(Boolean))]
    : [];

  let selectedRows = [];
  if (rawIds.length > 0) {
    for (const id of rawIds) {
      const row = db.prepare('SELECT * FROM datasets WHERE id = ?').get(id);
      if (row && row.file_path && fs.existsSync(row.file_path)) selectedRows.push(row);
    }
  } else if (datasetTag) {
    const tagLower = datasetTag.toLowerCase();
    const allRows = db.prepare('SELECT * FROM datasets ORDER BY created_at ASC').all();
    selectedRows = allRows.filter((row) => {
      if (!row.file_path || !fs.existsSync(row.file_path)) return false;
      const tags = safeParseJson(row.tags_json || '[]', []);
      return tags.some((t) => String(t).trim().toLowerCase() === tagLower);
    });
  } else if (body.datasetId) {
    const single = db.prepare('SELECT * FROM datasets WHERE id = ?').get(body.datasetId);
    if (single && single.file_path && fs.existsSync(single.file_path)) {
      selectedRows = [single];
    }
  }

  if (selectedRows.length === 0) {
    return {
      errorStatus: 400,
      error: datasetTag ? `标签「${datasetTag}」下没有可用数据集` : '请选择一个有效的数据集',
    };
  }

  const cfg = body.config && typeof body.config === 'object' ? { ...body.config } : {};
  const rawMethod = String(body.trainMethod || cfg.trainMethod || 'sft_lora').trim();
  const trainMethod = ALLOWED_TRAIN_METHODS.has(rawMethod) ? rawMethod : 'sft_lora';
  cfg.trainMethod = trainMethod;

  if (trainMethod === 'dpo_lora') {
    const nonDpo = selectedRows.filter((r) => r.format !== 'dpo_preference');
    if (nonDpo.length > 0) {
      return {
        errorStatus: 400,
        error: `DPO 偏好对齐训练要求所选数据集均为 dpo_preference 格式（发现不匹配：${nonDpo
          .slice(0, 3)
          .map((r) => r.name)
          .join('、')}）`,
      };
    }
  }

  if (trainMethod === 'full_ft') {
    const storageCfg = getStorageConfigForWorker();
    const allowLocalCache = Boolean(cfg.allowLocalFullModelCache);
    if (storageCfg.mode === 'local' && !allowLocalCache) {
      return {
        errorStatus: 400,
        error:
          '全参数微调产物高达数十 GB，不能上传至控制面本地磁盘。请先在「节点与权限」配置 S3/OSS、Hugging Face 私有库或共享目录（shared_fs），或在训练页勾选“仅保存在训练卡本地缓存（单卡模式）”。',
      };
    }
  }

  let baseModel = String(body.baseModel || DEFAULT_BASE_MODEL).trim() || DEFAULT_BASE_MODEL;
  let resumeAdapterId = '';
  let resumeAdapterName = '';
  const rawResumeRef = String(body.resumeFromAdapterId || cfg.resumeFromAdapterId || '').trim();
  if (rawResumeRef) {
    const parentAdapter = db
      .prepare('SELECT * FROM lora_adapters WHERE id = ? OR adapter_key = ?')
      .get(rawResumeRef, rawResumeRef);
    if (!parentAdapter) {
      return { errorStatus: 404, error: '要继续训练的源模型版本不存在或已被删除' };
    }
    const parentArtifactType = parentAdapter.artifact_type || 'lora';
    if (trainMethod === 'full_ft' && parentArtifactType !== 'full') {
      return {
        errorStatus: 400,
        error: '全参数微调仅支持在全参版本上继续训练；要在 LoRA 版本上继续训练，请选择 SFT / CPT / DPO LoRA',
      };
    }
    resumeAdapterId = parentAdapter.id;
    resumeAdapterName = parentAdapter.name;
    baseModel = parentAdapter.base_model || baseModel;
    cfg.resumeFromAdapterId = parentAdapter.id;
    cfg.resumeFromAdapterName = parentAdapter.name;
  } else {
    delete cfg.resumeFromAdapterId;
    delete cfg.resumeFromAdapterName;
  }

  // A tagged bundle and its parent must share the same immutable work assignment.
  delete cfg._workPlan;
  delete cfg._budgetCheck;
  const preview = selectedRows.flatMap(row => safeParseJson(row.preview_json, []));
  // Always rebuild on create/edit. Never trust a browser-supplied or stale system message.
  delete cfg._probe;
  if (String(cfg.samplePrompt || '').trim()) {
    const probe = trainingProbe(cfg, preview, selectedRows.every(row => row.format === 'text_cpt'));
    if (probe.mode === 'rewrite') {
      if (probe.error) return {errorStatus:400,error:probe.error};
      if (cfg.probeSuite && cfg.probeExtras!==undefined &&
          (!Array.isArray(cfg.probeExtras) || cfg.probeExtras.length>2 || cfg.probeExtras.some(s=>typeof s!=='string'))) {
        return {errorStatus:400,error:'请提供至多两道复测题的剧情初稿'};
      }
      try {
        cfg._probe = {mode:'rewrite', ...probe.request, ...(cfg.probeSuite === true ? {suite:rewriteSuite(cfg)} : {})};
      } catch (err) {
        return {errorStatus:400,error:err.message};
      }
    } else if (probe.mode === 'creative') {
      cfg._probe = {mode:'creative'};
    }
  }
  const measured = preview.filter(r=>r.sftBudget);
  if (measured.length) {
    if (measured.some(r => r.sftBudget.targetModel !== baseModel)) {
      return {errorStatus:400,error:'目标底座与提炼分词器不同，请按实际底座重新提炼'};
    }
    if (trainMethod !== 'sft_lora' && !(trainMethod === 'full_ft' && cfg.trainMode !== 'cpt')) {
      return {errorStatus:400,error:'反向提炼的消息只能用于 SFT'};
    }
    cfg._budgetCheck = true;
  }
  const metadata = selectedRows.map(row => safeParseJson(row.preview_json, [])[0]?.edda);
  if (metadata.some(Boolean)) {
    const first = metadata[0];
    if (!first || metadata.some(m => !m || m.plan !== first.plan || m.stage !== first.stage)) {
      return {errorStatus:400, error:'隔离数据不能混合不同划分、不同阶段或普通数据集'};
    }
    const groupedBudget = metadata.map(m=>m.measured).filter(Boolean);
    if (groupedBudget.some(m=>m.targetModel!==baseModel || m.maxTokens>Number(cfg.cutoffLen || 4096))) {
      return {errorStatus:400,error:'所选模型或序列上限与分组中的提炼样本不匹配，请按目标配置重新提炼或提高上限'};
    }
    const method = {cpt:'cpt_lora',sft:'sft_lora',long:'sft_lora',dpo:'dpo_lora'}[first.stage];
    if (trainMethod !== method) return {errorStatus:400,error:'该作品分组应选择 ' + method};
    if (resumeAdapterId) {
      const parent = db.prepare('SELECT r.config_json FROM training_runs r JOIN lora_adapters a ON a.run_id=r.id WHERE a.id=?').get(resumeAdapterId);
      if (safeParseJson(parent?.config_json || '{}', {})._workPlan?.plan !== first.plan) {
        return {errorStatus:400,error:'父权重没有相同的作品划分，验证集可能泄漏。请从底座或同组权重开始'};
      }
    }
    if (first.measured) cfg._budgetCheck = true;
    cfg._workPlan = {plan:first.plan,stage:first.stage,works:first.works};
  }
  cfg._source = {
    mode: datasetTag || rawIds.length > 1 ? 'tag' : 'single',
    datasetTag: datasetTag || '',
    datasetIds: selectedRows.map((r) => r.id),
  };

  let effectiveDatasetId = selectedRows[0].id;
  let effectiveDatasetName = selectedRows[0].name;
  let effectiveDatasetPath = '';
  let effectiveDatasetFormat = selectedRows[0].format;

  if (selectedRows.length > 1) {
    const mergedLines = [];
    for (const row of selectedRows) {
      const raw = fs.readFileSync(row.file_path, 'utf8');
      for (const line of raw.split(/\r?\n/)) {
        const trimmed = line.trim();
        if (trimmed) mergedLines.push(trimmed);
      }
    }
    if (mergedLines.length === 0) {
      return { errorStatus: 400, error: '合并后的数据集为空，无法发起训练' };
    }
    const mergedPath = path.join(DATASETS_DIR, `run_merged_${runId}.jsonl`);
    fs.writeFileSync(mergedPath, mergedLines.join('\n') + '\n', 'utf8');

    const distinctFormats = new Set(selectedRows.map((r) => r.format));
    effectiveDatasetId = `merged_${runId}`;
    effectiveDatasetPath = mergedPath;
    effectiveDatasetFormat = distinctFormats.size === 1 ? [...distinctFormats][0] : 'mixed';
    effectiveDatasetName = datasetTag
      ? `#${datasetTag}（${selectedRows.length} 份合并 · ${mergedLines.length} 条）`
      : `${selectedRows[0].name} 等 ${selectedRows.length} 份合并（${mergedLines.length} 条）`;
  }

  const runName = String(body.name || `${effectiveDatasetName}-${trainMethod}`).trim().slice(0, 80);

  return {
    runName,
    baseModel,
    trainMethod,
    resumeAdapterId,
    resumeAdapterName,
    effectiveDatasetId,
    effectiveDatasetName,
    effectiveDatasetPath,
    effectiveDatasetFormat,
    cfg,
  };
}

function isAdapterUploadAborted(adapterKey) {
  const m = String(adapterKey || '').match(/^edda_([a-zA-Z0-9_-]+)$/);
  if (!m) return false;
  const candidateRunId = `run_${m[1]}`;
  if (workerHub.isRunDiscardRequested(candidateRunId)) return true;
  const runRow = db.prepare('SELECT id, status FROM training_runs WHERE id = ?').get(candidateRunId);
  if (runRow) return runRow.status === 'failed';
  const adapterRow = db.prepare('SELECT id FROM lora_adapters WHERE adapter_key = ?').get(adapterKey);
  return !adapterRow;
}

function mapRunRow(row, currentUserId, queuePosMap = null) {
  const posMap = queuePosMap || (row.status === 'queued' ? buildQueuePositionMap() : null);
  return {
    id: row.id,
    userId: row.user_id,
    ownerName: row.owner_name || '',
    isOwner: row.user_id === currentUserId,
    datasetId: row.dataset_id,
    datasetName: row.dataset_name,
    name: row.name,
    baseModel: row.base_model,
    trainMethod: row.train_method || 'sft_lora',
    resumeFromAdapterId: row.resume_adapter_id || null,
    resumeFromAdapterName: row.resume_adapter_name || null,
    workerId: row.worker_id,
    workerGpu: row.worker_gpu,
    status: row.status,
    stopping: row.status === 'running' && workerHub.isRunStopping(row.id),
    queueOrder: Number(row.queue_order || 0),
    queuePosition: row.status === 'queued' && posMap ? (posMap.get(row.id) ?? null) : null,
    config: safeParseJson(row.config_json || '{}', {}),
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

function mapDatasetRow(r, currentUserId) {
  return {
    id: r.id,
    ownerId: r.user_id,
    ownerName: r.owner_name || '',
    isOwner: r.user_id === currentUserId,
    name: r.name,
    filename: r.filename,
    format: r.format,
    sampleCount: r.sample_count,
    totalChars: r.total_chars,
    avgChars: r.avg_chars,
    preview: safeParseJson(r.preview_json || '[]', []),
    originals: r.user_id===currentUserId ? originalFiles(r.file_path) : [],
    proofRevision: db.prepare('SELECT revision FROM proof_editions WHERE cpt_id=? OR sft_id=? OR training_id=? OR clean_cpt_id=?').get(r.id,r.id,r.id,r.id)?.revision,
    plotSummary: r.format==='messages' ? safeParseJson(
      db.prepare('SELECT summary_json FROM plot_imports WHERE dataset_id=?').get(r.id)?.summary_json || 'null',null
    ) : null,
    tags: safeParseJson(r.tags_json || '[]', []),
    createdAt: r.created_at,
  };
}

const server = http.createServer(async (req, res) => {
  const urlObj = new URL(req.url || '/', `http://${req.headers.host || '127.0.0.1'}`);
  const pathname = urlObj.pathname;
  const method = req.method || 'GET';

  try {
    // ───────── Public Health ─────────
    if (pathname === '/api/ping' && method === 'GET') {
      return sendJson(res, 200, { ok: true, service: 'Edda', defaultBaseModel: DEFAULT_BASE_MODEL });
    }

    // ───────── Worker File Transfer Endpoints (Worker-token auth) ─────────
    const workerDsMatch = pathname.match(/^\/api\/worker\/datasets\/([^/]+)$/);
    if (workerDsMatch && method === 'GET') {
      if (!checkWorkerAuth(req, urlObj)) return sendJson(res, 401, { error: 'Unauthorized worker' });
      const dsKey = workerDsMatch[1];
      let ds = db.prepare('SELECT file_path, filename FROM datasets WHERE id = ?').get(dsKey);
      if (!ds) {
        const runRow = db
          .prepare("SELECT dataset_file_path AS file_path, dataset_name AS filename FROM training_runs WHERE dataset_id = ? AND dataset_file_path != '' ORDER BY created_at DESC LIMIT 1")
          .get(dsKey);
        if (runRow) ds = runRow;
      }
      if (!ds || !fs.existsSync(ds.file_path)) {
        return sendJson(res, 404, { error: 'Dataset file not found' });
      }

      const wantGzip = urlObj.searchParams.get('encoding') === 'gzip';
      let servePath = ds.file_path;
      let rawSize = fs.statSync(ds.file_path).size;

      if (wantGzip) {
        const gzPath = `${ds.file_path}.gz`;
        const srcStat = fs.statSync(ds.file_path);
        const gzStat = fs.existsSync(gzPath) ? fs.statSync(gzPath) : null;
        if (!gzStat || gzStat.mtimeMs < srcStat.mtimeMs) {
          const gzBuf = zlib.gzipSync(fs.readFileSync(ds.file_path), { level: 6 });
          const tmpGz = `${gzPath}.${process.pid}.${Date.now()}.tmp`;
          fs.writeFileSync(tmpGz, gzBuf);
          fs.renameSync(tmpGz, gzPath);
        }
        servePath = gzPath;
      }

      const { size: totalBytes, sha256 } = getCachedFileSha256(servePath);

      const offsetParam = urlObj.searchParams.get('offset');
      const lenParam = urlObj.searchParams.get('len');
      const rangeHeader = String(req.headers.range || '');

      let start = 0;
      let end = totalBytes - 1;
      let isPartial = false;

      if (offsetParam !== null) {
        start = Math.max(0, Math.min(totalBytes, Number(offsetParam) || 0));
        const reqLen = Math.max(1, Math.min(4 * 1024 * 1024, Number(lenParam) || 131072));
        end = Math.min(totalBytes - 1, start + reqLen - 1);
        isPartial = true;
      } else if (rangeHeader.startsWith('bytes=')) {
        const m = rangeHeader.match(/^bytes=(\d*)-(\d*)$/);
        if (m) {
          start = m[1] ? Math.max(0, Number(m[1])) : 0;
          end = m[2] ? Math.min(totalBytes - 1, Number(m[2])) : totalBytes - 1;
          isPartial = true;
        }
      }

      if (start >= totalBytes) {
        res.writeHead(200, {
          'Content-Type': 'application/octet-stream',
          'Content-Length': '0',
          'Cache-Control': 'no-store',
          'X-Total-Bytes': String(totalBytes),
          'X-Raw-Bytes': String(rawSize),
          'X-Chunk-Offset': String(start),
          'X-Chunk-Length': '0',
          'X-File-Sha256': sha256,
          'X-Dataset-Encoding': wantGzip ? 'gzip' : 'identity',
        });
        res.end();
        return;
      }

      const chunkLen = Math.max(0, end - start + 1);
      const buf = Buffer.allocUnsafe(chunkLen);
      const fd = fs.openSync(servePath, 'r');
      try {
        fs.readSync(fd, buf, 0, chunkLen, start);
      } finally {
        fs.closeSync(fd);
      }

      const status = !isPartial || offsetParam !== null ? 200 : 206;
      const headers = {
        'Content-Type': wantGzip ? 'application/octet-stream' : 'application/x-ndjson; charset=utf-8',
        'Content-Length': String(chunkLen),
        'Accept-Ranges': 'bytes',
        'Cache-Control': 'no-store',
        'X-Total-Bytes': String(totalBytes),
        'X-Raw-Bytes': String(rawSize),
        'X-Chunk-Offset': String(start),
        'X-Chunk-Length': String(chunkLen),
        'X-File-Sha256': sha256,
        'X-Dataset-Encoding': wantGzip ? 'gzip' : 'identity',
      };
      if (status === 206) {
        headers['Content-Range'] = `bytes ${start}-${end}/${totalBytes}`;
      }
      res.writeHead(status, headers);
      res.end(buf);
      return;
    }

    const workerLoraStatusMatch = pathname.match(/^\/api\/worker\/loras\/([a-zA-Z0-9_-]+)\/upload-status$/);
    if (workerLoraStatusMatch && method === 'GET') {
      if (!checkWorkerAuth(req, urlObj)) return sendJson(res, 401, { error: 'Unauthorized worker' });
      const key = workerLoraStatusMatch[1];
      if (isAdapterUploadAborted(key)) {
        workerHub.cleanupOrphanLocalArtifact(key);
        return sendJson(res, 410, { error: 'Training run was deleted or aborted; discard artifact upload', aborted: true });
      }
      const destPath = path.join(LORAS_DIR, `${key}.tar.gz`);
      if (fs.existsSync(destPath)) {
        try {
          const st = fs.statSync(destPath);
          if (st.isFile() && st.size > 0) {
            const { size, sha256 } = getCachedFileSha256(destPath);
            return sendJson(res, 200, {
              ok: true,
              completed: true,
              existing: {},
              storageType: 'local',
              storageUri: `local://${key}.tar.gz`,
              sizeMb: Number((size / (1024 * 1024)).toFixed(2)),
              sha256,
            });
          }
        } catch {
          // fall through to chunk scan
        }
      }
      const chunkDir = path.join(LORAS_DIR, `${key}.chunks`);
      const existing = {};
      if (fs.existsSync(chunkDir)) {
        for (const fname of fs.readdirSync(chunkDir)) {
          const m = fname.match(/^(\d+)\.bin$/);
          if (!m) continue;
          try {
            const st = fs.statSync(path.join(chunkDir, fname));
            if (st.isFile() && st.size > 0) existing[m[1]] = st.size;
          } catch {
            // ignore transient file
          }
        }
      }
      return sendJson(res, 200, { ok: true, completed: false, existing });
    }

    const workerLoraChunkMatch = pathname.match(/^\/api\/worker\/loras\/([a-zA-Z0-9_-]+)\/upload-chunk$/);
    if (workerLoraChunkMatch && method === 'POST') {
      if (!checkWorkerAuth(req, urlObj)) return sendJson(res, 401, { error: 'Unauthorized worker' });
      const key = workerLoraChunkMatch[1];
      if (isAdapterUploadAborted(key)) {
        workerHub.cleanupOrphanLocalArtifact(key);
        res.setHeader('Connection', 'close');
        req.resume();
        return sendJson(res, 410, { error: 'Training run was deleted or aborted; discard artifact upload', aborted: true });
      }
      const index = Number(urlObj.searchParams.get('index') || 0);
      const total = Math.max(1, Number(urlObj.searchParams.get('total') || 1));
      const finalizeOnly = urlObj.searchParams.get('finalize') === '1';
      const expectedSha = String(urlObj.searchParams.get('sha256') || '').trim().toLowerCase();
      const chunkDir = path.join(LORAS_DIR, `${key}.chunks`);
      const destPath = path.join(LORAS_DIR, `${key}.tar.gz`);
      await fs.promises.mkdir(chunkDir, { recursive: true });

      if (!finalizeOnly) {
        const chunks = [];
        await new Promise((resolve, reject) => {
          req.on('data', (c) => chunks.push(c));
          req.on('end', resolve);
          req.on('error', reject);
        });
        if (isAdapterUploadAborted(key)) {
          workerHub.cleanupOrphanLocalArtifact(key);
          res.setHeader('Connection', 'close');
          return sendJson(res, 410, { error: 'Training run was deleted or aborted; discard artifact upload', aborted: true });
        }
        const buf = Buffer.concat(chunks);
        const tmpChunkPath = path.join(chunkDir, `${index}.bin.tmp_${process.pid}_${Date.now()}_${Math.random().toString(16).slice(2, 6)}`);
        const finalChunkPath = path.join(chunkDir, `${index}.bin`);
        await fs.promises.writeFile(tmpChunkPath, buf);
        await fs.promises.rename(tmpChunkPath, finalChunkPath);
      }

      if (finalizeOnly || index + 1 >= total) {
        if (isAdapterUploadAborted(key)) {
          workerHub.cleanupOrphanLocalArtifact(key);
          res.setHeader('Connection', 'close');
          return sendJson(res, 410, { error: 'Training run was deleted or aborted; discard artifact upload', aborted: true });
        }
        // Idempotent finalization: if previous finalize assembled destPath and deleted chunkDir
        // before the HTTP response reached the worker (or a retry arrives after completion),
        // verify destPath and succeed cleanly.
        const firstChunkPath = path.join(chunkDir, '0.bin');
        if (fs.existsSync(destPath)) {
          try {
            const { size, sha256 } = getCachedFileSha256(destPath);
            const shaMatches = Boolean(expectedSha) && sha256 === expectedSha;
            if (size > 0 && (shaMatches || (!expectedSha && !fs.existsSync(firstChunkPath)))) {
              await fs.promises.rm(chunkDir, { recursive: true, force: true }).catch(() => {});
              return sendJson(res, 200, {
                ok: true,
                done: true,
                alreadyCompleted: true,
                storageType: 'local',
                storageUri: `local://${key}.tar.gz`,
                sizeMb: Number((size / (1024 * 1024)).toFixed(2)),
                sha256,
              });
            }
          } catch {
            // fall through to normal assembly error
          }
        }
        const tmpDest = `${destPath}.tmp_${Date.now()}`;
        const hash = expectedSha ? crypto.createHash('sha256') : null;
        const outHandle = await fs.promises.open(tmpDest, 'w');
        try {
          for (let i = 0; i < total; i++) {
            const p = path.join(chunkDir, `${i}.bin`);
            if (!fs.existsSync(p)) throw new Error(`Missing chunk ${i}/${total}`);
            const part = await fs.promises.readFile(p);
            if (hash) hash.update(part);
            await outHandle.write(part);
          }
        } catch (err) {
          await outHandle.close().catch(() => {});
          await fs.promises.rm(tmpDest, { force: true }).catch(() => {});
          throw err;
        }
        await outHandle.close();

        if (hash) {
          const actualSha = hash.digest('hex');
          if (actualSha !== expectedSha) {
            await fs.promises.rm(tmpDest, { force: true }).catch(() => {});
            await fs.promises.rm(chunkDir, { recursive: true, force: true }).catch(() => {});
            return sendJson(res, 400, {
              error: `LoRA archive SHA-256 mismatch (${actualSha.slice(0, 12)} != ${expectedSha.slice(0, 12)})`,
            });
          }
        }

        if (isAdapterUploadAborted(key)) {
          await fs.promises.rm(tmpDest, { force: true }).catch(() => {});
          workerHub.cleanupOrphanLocalArtifact(key);
          res.setHeader('Connection', 'close');
          return sendJson(res, 410, { error: 'Training run was deleted or aborted; discard artifact upload', aborted: true });
        }

        await fs.promises.rename(tmpDest, destPath);
        loraFileHashCache.delete(destPath);
        await fs.promises.rm(chunkDir, { recursive: true, force: true }).catch(() => {});
        const stat = await fs.promises.stat(destPath);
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
      if (isAdapterUploadAborted(key)) {
        workerHub.cleanupOrphanLocalArtifact(key);
        res.setHeader('Connection', 'close');
        req.resume();
        return sendJson(res, 410, { error: 'Training run was deleted or aborted; discard artifact upload', aborted: true });
      }
      const destPath = path.join(LORAS_DIR, `${key}.tar.gz`);
      const tmpUploadPath = `${destPath}.tmp_${process.pid}_${Date.now()}`;
      const ws = fs.createWriteStream(tmpUploadPath);
      try {
        await new Promise((resolve, reject) => {
          req.pipe(ws);
          ws.on('finish', resolve);
          ws.on('error', reject);
          req.on('error', reject);
        });
      } catch (err) {
        await fs.promises.rm(tmpUploadPath, { force: true }).catch(() => {});
        throw err;
      }
      if (isAdapterUploadAborted(key)) {
        await fs.promises.rm(tmpUploadPath, { force: true }).catch(() => {});
        workerHub.cleanupOrphanLocalArtifact(key);
        res.setHeader('Connection', 'close');
        return sendJson(res, 410, { error: 'Training run was deleted or aborted; discard artifact upload', aborted: true });
      }
      await fs.promises.rename(tmpUploadPath, destPath);
      loraFileHashCache.delete(destPath);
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

      const offsetParam = urlObj.searchParams.get('offset');
      const lenParam = urlObj.searchParams.get('len');
      if (offsetParam !== null || lenParam !== null) {
        const { size: totalBytes, sha256 } = getCachedFileSha256(filePath);
        const start = Math.max(0, Number(offsetParam || 0));
        const maxLen = Math.max(1, Math.min(8 * 1024 * 1024, Number(lenParam || 1024 * 1024)));
        if (start >= totalBytes) {
          res.writeHead(200, {
            'Content-Type': 'application/octet-stream',
            'Content-Length': '0',
            'Cache-Control': 'no-store',
            'X-Total-Bytes': String(totalBytes),
            'X-Chunk-Offset': String(start),
            'X-Chunk-Length': '0',
            'X-File-Sha256': sha256,
          });
          res.end();
          return;
        }
        const chunkLen = Math.min(maxLen, totalBytes - start);
        const buf = Buffer.allocUnsafe(chunkLen);
        const fh = await fs.promises.open(filePath, 'r');
        try {
          await fh.read(buf, 0, chunkLen, start);
        } finally {
          await fh.close();
        }
        res.writeHead(200, {
          'Content-Type': 'application/octet-stream',
          'Content-Length': String(chunkLen),
          'Accept-Ranges': 'bytes',
          'Cache-Control': 'no-store',
          'X-Total-Bytes': String(totalBytes),
          'X-Chunk-Offset': String(start),
          'X-Chunk-Length': String(chunkLen),
          'X-File-Sha256': sha256,
        });
        res.end(buf);
        return;
      }

      const stat = fs.statSync(filePath);
      res.writeHead(200, {
        'Content-Type': 'application/gzip',
        'Content-Length': String(stat.size),
        'Accept-Ranges': 'bytes',
      });
      fs.createReadStream(filePath).pipe(res);
      return;
    }

    // ───────── Auth Routes ─────────
    if (pathname === '/api/auth/status' && method === 'GET') {
      const user = getAuthUser(req);
      return sendJson(res, 200, {
        needsSetup: countUsers() === 0,
        defaultBaseModel: DEFAULT_BASE_MODEL,
        user: user
          ? { id: user.id, username: user.username, displayName: user.displayName, role: user.role }
          : null,
      });
    }

    if (pathname === '/api/auth/register' && method === 'POST') {
      const body = await readJsonBody(req);
      const user = registerUser(body);
      const session = createSession(user.id);
      return sendJson(res, 200, { user }, { 'Set-Cookie': makeSessionCookie(session.token) });
    }

    if (pathname === '/api/auth/login' && method === 'POST') {
      const body = await readJsonBody(req);
      const user = loginUser(body);
      const session = createSession(user.id);
      return sendJson(res, 200, { user }, { 'Set-Cookie': makeSessionCookie(session.token) });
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

      // Live SSE stream (workers + team training metrics/logs/samples + model switches)
      if (pathname === '/api/events' && method === 'GET') {
        res.writeHead(200, {
          'Content-Type': 'text/event-stream; charset=utf-8',
          'Cache-Control': 'no-cache, no-transform',
          Connection: 'keep-alive',
          'X-Accel-Buffering': 'no',
        });
        workerHub.addSseClient(user.id, res);
        res.write(`event: workers\ndata: ${JSON.stringify(workerHub.getPublicWorkers(user.id))}\n\n`);
        res.write(`event: queue_state\ndata: ${JSON.stringify({ paused: workerHub.isQueuePaused() })}\n\n`);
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

      // On-demand idle inference worker model switch (base model or full-FT checkpoint)
      if (pathname === '/api/workers/switch-model' && method === 'POST') {
        const body = await readJsonBody(req);
        const workerId = body.workerId ? String(body.workerId) : null;
        const adapterKey = body.adapterKey ? String(body.adapterKey).trim() : '';
        let targetBaseModel = String(body.baseModel || '').trim();
        let fullAdapter = null;
        let preMountLora = null;

        if (adapterKey) {
          const adapter = db
            .prepare('SELECT * FROM lora_adapters WHERE adapter_key = ?')
            .get(adapterKey);
          if (!adapter) {
            return sendJson(res, 404, { error: '指定的训练产物不存在' });
          }
          targetBaseModel = adapter.base_model;
          if ((adapter.artifact_type || 'lora') === 'full') {
            fullAdapter = adapter;
          } else {
            preMountLora = adapter;
          }
        }

        if (!targetBaseModel) {
          return sendJson(res, 400, { error: '请提供目标底座模型 ID 或训练产物标识' });
        }

        const result = workerHub.requestSwitchModel({
          workerId,
          targetBaseModel,
          fullAdapter,
          preMountLora,
        });
        return sendJson(res, result.status || (result.ok ? 202 : 400), result);
      }

      // Available Models (All team trained models + all online inference workers & bases)
      if (pathname === '/api/models' && method === 'GET') {
        const workers = workerHub.getPublicWorkers(user.id);
        const inferWorkers = workers.filter((w) => w.role === 'infer' || w.role === 'both');
        const primaryInfer = workerHub.pickInferenceWorker();

        const adapters = db
          .prepare(
            `SELECT a.*, u.display_name AS owner_name
             FROM lora_adapters a
             JOIN users u ON u.id = a.user_id
             ORDER BY a.created_at DESC`
          )
          .all();

        const onlineBases = [...new Set(inferWorkers.filter((w) => !w.activeModelKey).map((w) => w.baseModel))];

        return sendJson(res, 200, {
          connected: Boolean(primaryInfer),
          anyWorkerConnected: workers.length > 0,
          defaultBaseModel: DEFAULT_BASE_MODEL,
          activeWorker: primaryInfer
            ? {
                id: primaryInfer.id,
                name: primaryInfer.name,
                gpuName: primaryInfer.gpuName,
                status: primaryInfer.status,
                baseModel: primaryInfer.baseModel,
                activeModelKey: primaryInfer.activeModelKey,
                precision: primaryInfer.precision,
                engine: primaryInfer.engine,
              }
            : null,
          inferenceWorkers: inferWorkers.map((w) => ({
            id: w.id,
            name: w.name,
            gpuName: w.gpuName,
            status: w.status,
            baseModel: w.baseModel,
            activeModelKey: w.activeModelKey,
            precision: w.precision,
            engine: w.engine,
            loadedLoras: w.loadedLoras,
          })),
          onlineBases,
          baseModel: primaryInfer?.baseModel || onlineBases[0] || DEFAULT_BASE_MODEL,
          adapters: adapters.map((a) => {
            const artifactType = a.artifact_type || 'lora';
            const mounted = inferWorkers.some((w) =>
              artifactType === 'full'
                ? w.activeModelKey === a.adapter_key
                : (w.loadedLoras || []).includes(a.adapter_key) && w.baseModel === a.base_model && !w.activeModelKey
            );
            const compatibleOnline = inferWorkers.some(
              (w) =>
                w.status !== 'training' &&
                w.status !== 'loading_model' &&
                (artifactType === 'full'
                  ? w.activeModelKey === a.adapter_key
                  : w.baseModel === a.base_model && !w.activeModelKey)
            );
            return {
              id: a.id,
              runId: a.run_id,
              name: a.name,
              adapterKey: a.adapter_key,
              baseModel: a.base_model,
              artifactType,
              trainMethod: a.train_method || 'sft_lora',
              storageType: a.storage_type,
              storageUri: a.storage_uri,
              isShared: true,
              isOwner: a.user_id === user.id,
              ownerName: a.owner_name,
              notes: a.notes,
              finalLoss: a.final_loss,
              sizeMb: a.size_mb,
              mounted,
              compatibleOnline,
              createdAt: a.created_at,
            };
          }),
        });
      }

      // ───────── Private Per-User Novels & Chapters (Write workspace) ─────────
      if (pathname === '/api/workspace' && method === 'GET') {
        const preferredNovelId = urlObj.searchParams.get('novelId') || null;
        const { novel, chapters } = ensureDefaultNovelForUser(user.id, preferredNovelId);
        return sendJson(res, 200, {
          novel: mapNovelRow(novel),
          chapters: chapters.map(mapChapterRow),
          novels: listNovelsForUser(user.id),
        });
      }

      if (pathname === '/api/novels' && method === 'POST') {
        const body = await readJsonBody(req);
        const { novel, chapters } = createNovelForUser(user.id, {
          title: body.title,
          workMode: body.workMode === 'short' ? 'short' : 'long',
          theme: body.theme,
          worldSetting: body.worldSetting,
          modelId: body.modelId,
          modelLabel: body.modelLabel,
          styleId: body.styleId,
          styleLabel: body.styleLabel,
          targetWords: body.targetWords,
        });
        return sendJson(res, 200, {
          novel: mapNovelRow(novel),
          chapters: chapters.map(mapChapterRow),
          novels: listNovelsForUser(user.id),
        });
      }

      const novelMatch = pathname.match(/^\/api\/novels\/([^/]+)$/);
      if (novelMatch && method === 'DELETE') {
        const existing = db
          .prepare('SELECT id FROM novels WHERE id = ? AND user_id = ?')
          .get(novelMatch[1], user.id);
        if (!existing) return sendJson(res, 404, { error: '作品不存在' });
        const countRow = db
          .prepare('SELECT COUNT(*) AS cnt FROM novels WHERE user_id = ?')
          .get(user.id);
        if (Number(countRow?.cnt || 0) <= 1) {
          return sendJson(res, 400, { error: '至少保留一部文稿' });
        }
        db.prepare('DELETE FROM novels WHERE id = ? AND user_id = ?').run(existing.id, user.id);
        const { novel, chapters } = ensureDefaultNovelForUser(user.id);
        return sendJson(res, 200, {
          ok: true,
          novel: mapNovelRow(novel),
          chapters: chapters.map(mapChapterRow),
          novels: listNovelsForUser(user.id),
        });
      }

      if (novelMatch && method === 'PUT') {
        const body = await readJsonBody(req);
        const existing = db
          .prepare('SELECT * FROM novels WHERE id = ? AND user_id = ?')
          .get(novelMatch[1], user.id);
        if (!existing) return sendJson(res, 404, { error: '作品不存在' });

        const cardsJson = Array.isArray(body.characterCards)
          ? JSON.stringify(body.characterCards)
          : existing.character_cards_json || '[]';
        const roadmapJson = Array.isArray(body.roadmap)
          ? JSON.stringify(body.roadmap)
          : existing.roadmap_json || '[]';
        const foreshadowingJson = Array.isArray(body.foreshadowingItems)
          ? JSON.stringify(body.foreshadowingItems)
          : existing.foreshadowing_json || '[]';

        const nextWorkMode =
          body.workMode === 'short' || body.workMode === 'long'
            ? body.workMode
            : existing.work_mode || 'long';

        db.prepare(
          `UPDATE novels
           SET title = ?, work_mode = ?, theme = ?, world_setting = ?, characters = ?, character_cards_json = ?,
               roadmap_json = ?, foreshadowing_json = ?, auto_archive = ?, auto_critic = ?,
               recap = ?, inject_into_prompt = ?, updated_at = ?
           WHERE id = ? AND user_id = ?`
        ).run(
          String(body.title ?? existing.title ?? '未命名长篇'),
          nextWorkMode,
          String(body.theme ?? existing.theme ?? ''),
          String(body.worldSetting ?? existing.world_setting ?? ''),
          '',
          cardsJson,
          roadmapJson,
          foreshadowingJson,
          body.autoArchive === undefined ? (existing.auto_archive ?? 1) : body.autoArchive ? 1 : 0,
          body.autoCritic === undefined ? (existing.auto_critic ?? 0) : body.autoCritic ? 1 : 0,
          '',
          body.injectIntoPrompt === undefined
            ? existing.inject_into_prompt
            : body.injectIntoPrompt
              ? 1
              : 0,
          Date.now(),
          existing.id,
          user.id
        );
        // Keep L3 memory chunk index fresh in background whenever prose content changes
        if (typeof body.content === 'string' && body.content !== existing.content) {
          const parentNovel = db
            .prepare('SELECT id, character_cards_json FROM novels WHERE id = ? AND user_id = ?')
            .get(existing.novel_id, user.id);
          if (parentNovel) {
            const charNames = safeParseJson(parentNovel.character_cards_json || '[]', [])
              .map((c) => String(c?.name || '').trim())
              .filter((n) => n.length >= 2);
            void indexChapterMemoryChunks({
              novelId: existing.novel_id,
              userId: user.id,
              chapter: {
                id: existing.id,
                number: existing.number,
                title: String(body.title ?? existing.title),
                content: body.content,
              },
              characterNames: charNames,
            }).catch(() => {});
          }
        }
        return sendJson(res, 200, { ok: true });
      }

      const retrieveMatch = pathname.match(/^\/api\/novels\/([^/]+)\/retrieve-context$/);
      if (retrieveMatch && method === 'POST') {
        const body = await readJsonBody(req);
        const novel = db
          .prepare('SELECT * FROM novels WHERE id = ? AND user_id = ?')
          .get(retrieveMatch[1], user.id);
        if (!novel) return sendJson(res, 404, { error: '作品不存在' });

        const chapters = db
          .prepare('SELECT id, number, title, content FROM chapters WHERE novel_id = ? AND user_id = ? ORDER BY number ASC')
          .all(novel.id, user.id);

        const snippets = retrieveHistoricalContext({
          chapters,
          currentChapterNumber: Number(body.currentChapterNumber || chapters.length + 1),
          prompt: String(body.prompt || ''),
          characterCards: Array.isArray(body.characterCards)
            ? body.characterCards
            : safeParseJson(novel.character_cards_json || '[]', []),
          maxSnippets: Math.max(1, Math.min(8, Number(body.maxSnippets || 4))),
        });
        return sendJson(res, 200, { snippets });
      }

      // ───────── 50K-Word Hierarchical Memory CRUD, Context Compiler & Diff Archive ─────────
      const memMatch = pathname.match(/^\/api\/novels\/([^/]+)\/memory$/);
      if (memMatch && method === 'GET') {
        const novel = db
          .prepare('SELECT id FROM novels WHERE id = ? AND user_id = ?')
          .get(memMatch[1], user.id);
        if (!novel) return sendJson(res, 404, { error: '作品不存在' });
        return sendJson(res, 200, getNovelMemoryBundle(novel.id, user.id));
      }

      if (memMatch && method === 'PUT') {
        const novel = db
          .prepare('SELECT id FROM novels WHERE id = ? AND user_id = ?')
          .get(memMatch[1], user.id);
        if (!novel) return sendJson(res, 404, { error: '作品不存在' });
        const body = await readJsonBody(req);
        const updated = saveNovelMemoryBundle(novel.id, user.id, body);
        return sendJson(res, 200, { ok: true, ...updated });
      }

      const compileMatch = pathname.match(/^\/api\/novels\/([^/]+)\/compile-context$/);
      if (compileMatch && method === 'POST') {
        const novel = db
          .prepare('SELECT * FROM novels WHERE id = ? AND user_id = ?')
          .get(compileMatch[1], user.id);
        if (!novel) return sendJson(res, 404, { error: '作品不存在' });
        const body = await readJsonBody(req);
        const chapters = db
          .prepare('SELECT id, number, title, content, summary, foreshadowing, archive_state, archived_version, content_version FROM chapters WHERE novel_id = ? AND user_id = ? ORDER BY number ASC')
          .all(novel.id, user.id);

        const compiled = await compileSceneContext({
          novel,
          chapters,
          userId: user.id,
          currentChapterNumber: Number(body.currentChapterNumber || 1),
          scenePrompt: String(body.scenePrompt || body.prompt || ''),
          currentChapterContent: String(body.currentChapterContent || ''),
          fromChapterStart: body.fromChapterStart === true,
          budgetChars: Number(body.budgetChars || 2200),
          enableRetrieval: body.enableRetrieval !== false,
          maxSnippets: Math.max(1, Math.min(6, Number(body.maxSnippets || 3))),
        });
        return sendJson(res, 200, compiled);
      }

      const indexMemMatch = pathname.match(/^\/api\/novels\/([^/]+)\/index-memory$/);
      if (indexMemMatch && method === 'POST') {
        const novel = db
          .prepare('SELECT * FROM novels WHERE id = ? AND user_id = ?')
          .get(indexMemMatch[1], user.id);
        if (!novel) return sendJson(res, 404, { error: '作品不存在' });
        const chapters = db
          .prepare('SELECT id, number, title, content FROM chapters WHERE novel_id = ? AND user_id = ? ORDER BY number ASC')
          .all(novel.id, user.id);
        const charNames = safeParseJson(novel.character_cards_json || '[]', [])
          .map((c) => String(c?.name || '').trim())
          .filter((n) => n.length >= 2);
        let totalIndexed = 0;
        let totalEmbedded = 0;
        for (const ch of chapters) {
          const r = await indexChapterMemoryChunks({
            novelId: novel.id,
            userId: user.id,
            chapter: ch,
            characterNames: charNames,
          });
          totalIndexed += r.indexed;
          totalEmbedded += r.embedded;
        }
        return sendJson(res, 200, {
          ok: true,
          totalIndexed,
          totalEmbedded,
          chunkStats: getNovelMemoryBundle(novel.id, user.id).chunkStats,
        });
      }

      const extractDiffMatch = pathname.match(/^\/api\/novels\/([^/]+)\/extract-memory-diff$/);
      if (extractDiffMatch && method === 'POST') {
        const novel = db
          .prepare('SELECT * FROM novels WHERE id = ? AND user_id = ?')
          .get(extractDiffMatch[1], user.id);
        if (!novel) return sendJson(res, 404, { error: '作品不存在' });
        const body = await readJsonBody(req);
        const ch = db
          .prepare('SELECT * FROM chapters WHERE id = ? AND novel_id = ? AND user_id = ?')
          .get(String(body.chapterId || ''), novel.id, user.id);
        if (!ch) return sendJson(res, 404, { error: '章节不存在' });
        if (body.automatic && ch.archive_state !== 'ready') {
          return sendJson(res, 409, {error:'未完成或待复核的章节不能自动归档', code:'ARCHIVE_HELD'});
        }
        if (typeof body.content === 'string' && body.content !== ch.content) {
          return sendJson(res, 409, {error:'正文与已保存的版本不一致，请保存后再抽取', code:'CONTENT_VERSION_CONFLICT'});
        }
        if (!String(ch.content || '').trim()) {
          return sendJson(res, 400, { error: '章节正文为空，无法抽取记忆增量' });
        }

        const memoryBundle = getNovelMemoryBundle(novel.id, user.id);
        const chapters = db.prepare('SELECT number,archive_state,archived_version,content_version FROM chapters WHERE novel_id=? AND user_id=? AND number<?')
          .all(novel.id,user.id,ch.number);
        const messages = buildMemoryDiffExtractionMessages({ novel, chapter: ch, memoryBundle, chapters });

        const brainCfg = getEditorBrainConfigForServer();
        const rawContent = await memoryCompletion(messages, brainCfg);
        const usedProvider = brainCfg.ready ? 'editor_api' : 'worker';
        const usedModel = brainCfg.ready ? brainCfg.model : (workerHub.pickInferenceWorker()?.baseModel || DEFAULT_BASE_MODEL);
        const parsed = JSON.parse(stripJsonFenceServer(rawContent));
        if (typeof parsed?.summary !== 'string' || !parsed.summary.trim()) {
          return sendJson(res,502,{error:'编辑脑未返回章节摘要，原记忆已保留。请重新提炼。'});
        }
        return sendJson(res, 200, {
          ok: true,
          chapterId: ch.id,
          chapterNumber: ch.number,
          contentVersion: Number(ch.content_version || 1),
          provider: usedProvider,
          model: usedModel,
          diff: {
            summary: String(parsed?.summary || '').trim(),
            foreshadowing: String(parsed?.foreshadowing || '').trim(),
            characterUpdates: Array.isArray(parsed?.characterUpdates) ? parsed.characterUpdates : [],
            foreshadowingUpdates: Array.isArray(parsed?.foreshadowingUpdates) ? parsed.foreshadowingUpdates : [],
            newForeshadowing: Array.isArray(parsed?.newForeshadowing) ? parsed.newForeshadowing : [],
            epistemicUpdates: Array.isArray(parsed?.epistemicUpdates) ? parsed.epistemicUpdates : [],
            timelineEvents: Array.isArray(parsed?.timelineEvents) ? parsed.timelineEvents : [],
          },
        });
      }

      const applyDiffMatch = pathname.match(/^\/api\/novels\/([^/]+)\/apply-memory-diff$/);
      if (applyDiffMatch && method === 'POST') {
        let novel = db
          .prepare('SELECT * FROM novels WHERE id = ? AND user_id = ?')
          .get(applyDiffMatch[1], user.id);
        if (!novel) return sendJson(res, 404, { error: '作品不存在' });
        const body = await readJsonBody(req);
        const ch = db
          .prepare('SELECT * FROM chapters WHERE id = ? AND novel_id = ? AND user_id = ?')
          .get(String(body.chapterId || ''), novel.id, user.id);
        if (!ch) return sendJson(res, 404, { error: '章节不存在' });

        if (body.automatic && ch.archive_state !== 'ready') {
          return sendJson(res, 409, {error:'章节状态已变化，已跳过自动归档', code:'ARCHIVE_HELD'});
        }
        if (body.expectedContentVersion !== undefined && body.expectedContentVersion !== null) {
          const expectedVer = Number(body.expectedContentVersion);
          const currentVer = Number(ch.content_version || 1);
          if (Number.isFinite(expectedVer) && expectedVer !== currentVer) {
            return sendJson(res, 409, {
              error: '章节正文在抽取记忆后已有新修改，请重新抽取记忆增量后再写入',
              code: 'CONTENT_VERSION_CONFLICT',
              expectedContentVersion: expectedVer,
              currentContentVersion: currentVer,
            });
          }
        }

        let diff = body.diff || {}, corrections = [];
        if (body.automatic) {
          if (body.expectedContentVersion !== Number(ch.content_version || 1)) {
            return sendJson(res,409,{error:'自动归档需与已保存的版本一致',code:'CONTENT_VERSION_CONFLICT'});
          }
          const config = getEditorBrainConfigForServer();
          const provider = config.ready ? 'editor_api' : 'worker';
          const model = config.ready ? config.model : (workerHub.pickInferenceWorker()?.baseModel || DEFAULT_BASE_MODEL);
          let issues;
          if (body.provider !== provider || body.model !== model) {
            issues = ['提炼后编辑模型已切换，未向新模型发送内容。'];
          } else if (String(ch.content || '').length > 12000) {
            issues = ['正文超出当前单次归档范围，未自动写入节选的记忆。'];
          } else {
            try {
              const raw = await memoryCompletion(memoryReviewMessages(ch,diff),config);
              ({diff,issues,corrections}=verifyMemoryReview(ch,diff,JSON.parse(stripJsonFenceServer(raw))));
            } catch {
              issues = ['未获得完整的逐项复核结果。'];
            }
          }
          // While the model was reading, this or another chapter could have
          // changed. Check the chapter again and update the latest novel row.
          const latest = db.prepare('SELECT content_version,archive_state,number FROM chapters WHERE id=? AND novel_id=? AND user_id=?')
            .get(ch.id,novel.id,user.id);
          if (!latest || latest.content_version !== ch.content_version || latest.number !== ch.number || latest.archive_state !== 'ready') {
            return sendJson(res,409,{error:'归档期间章节已修改',code:'CONTENT_VERSION_CONFLICT'});
          }
          if (issues.length) {
            return sendJson(res,200,{ok:true,held:true,diff,issues,corrections});
          }
          novel = db.prepare('SELECT * FROM novels WHERE id=? AND user_id=?').get(novel.id,user.id);
        }
        const applied = applyMemoryDiffToNovel({
          novel,
          chapter: ch,
          userId: user.id,
          diff,
        });
        const charNames = (applied.characterCards || [])
          .map((c) => String(c?.name || '').trim())
          .filter((n) => n.length >= 2);
        await indexChapterMemoryChunks({
          novelId: novel.id,
          userId: user.id,
          chapter: { ...ch, contentVersion: Number(ch.content_version || 1) },
          characterNames: charNames,
        }).catch(() => {});

        const updatedChapter = db.prepare('SELECT * FROM chapters WHERE id = ?').get(ch.id);
        return sendJson(res, 200, {
          ok: true,
          chapter: mapChapterRow(updatedChapter),
          corrections,
          characterCards: applied.characterCards,
          foreshadowingItems: applied.foreshadowingItems,
          roadmap: applied.roadmap,
          memoryBundle: getNovelMemoryBundle(novel.id, user.id),
        });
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
          String(body.modelId || DEFAULT_BASE_MODEL),
          String(body.modelLabel || 'Edda Base'),
          String(body.styleId || ''),
          String(body.styleLabel || ''),
          Number(body.targetWords || 2000),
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

        if (body.archiveState !== undefined && !['draft','review','ready'].includes(body.archiveState)) {
          return sendJson(res, 400, {error:'章节归档状态无效'});
        }
        const nextArchiveState = body.archiveState ?? existing.archive_state;
        const nextContent = String(body.content ?? existing.content);
        const contentChanged = typeof body.content === 'string' && nextContent !== existing.content;
        const nextContentVersion = contentChanged
          ? Number(existing.content_version || 1) + 1
          : Number(existing.content_version || 1);

        const archivedVersion = Number(existing.archived_version || 0) ||
          (contentChanged && existing.archived_content_len ? Number(existing.content_version || 1) : 0);
        db.prepare(
          `UPDATE chapters
           SET title = ?, prompt = ?, content = ?, summary = ?, foreshadowing = ?, archive_state = ?, archived_version = ?, thinking = ?,
               model_id = ?, model_label = ?, style_id = ?, style_label = ?, target_words = ?,
               thinking_enabled = ?, tokens_per_sec = ?, duration_sec = ?, snapshots_json = ?, content_version = ?, updated_at = ?
           WHERE id = ? AND user_id = ?`
        ).run(
          String(body.title ?? existing.title),
          String(body.prompt ?? existing.prompt),
          nextContent,
          String(body.summary ?? existing.summary ?? ''),
          String(body.foreshadowing ?? existing.foreshadowing ?? ''),
          nextArchiveState,
          archivedVersion,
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
          nextContentVersion,
          Date.now(),
          existing.id,
          user.id
        );
        // Keep L3 memory chunk index fresh in background whenever prose content changes (CAS-protected by contentVersion)
        if (nextArchiveState === 'ready' && (contentChanged || existing.archive_state !== 'ready')) {
          const parentNovel = db
            .prepare('SELECT id, character_cards_json FROM novels WHERE id = ? AND user_id = ?')
            .get(existing.novel_id, user.id);
          if (parentNovel) {
            const charNames = safeParseJson(parentNovel.character_cards_json || '[]', [])
              .map((c) => String(c?.name || '').trim())
              .filter((n) => n.length >= 2);
            void indexChapterMemoryChunks({
              novelId: existing.novel_id,
              userId: user.id,
              chapter: {
                id: existing.id,
                number: existing.number,
                title: String(body.title ?? existing.title),
                content: nextContent,
                contentVersion: nextContentVersion,
              },
              characterNames: charNames,
            }).catch(() => {});
          }
        }
        return sendJson(res, 200, { ok: true, contentVersion: nextContentVersion, archivedVersion });
      }

      if (chapMatch && method === 'DELETE') {
        const result = deleteChapterAndRemapMemory(chapMatch[1], user.id);
        if (!result.ok) {
          return sendJson(res, result.status || 400, { error: result.error });
        }
        return sendJson(res, 200, { ok: true });
      }

      // ───────── Editor Brain API (DeepSeek / OpenAI-Compatible) ─────────
      if (pathname === '/api/editor/status' && method === 'GET') {
        return sendJson(res, 200, { editorBrain: getPublicEditorBrainConfig() });
      }

      if (pathname === '/api/editor/complete' && method === 'POST') {
        const body = await readJsonBody(req);
        const messages = Array.isArray(body.messages) ? body.messages : [];
        if (messages.length === 0) return sendJson(res, 400, { error: 'messages 不能为空' });
        const temperature = typeof body.temperature === 'number' ? body.temperature : 0.25;
        const maxTokens = Math.max(64, Math.min(4096, Number(body.maxTokens || 1400)));
        const prefer = body.prefer === 'worker' ? 'worker' : 'editor_api';

        const brainCfg = getEditorBrainConfigForServer();
        if (prefer !== 'worker' && brainCfg.ready) {
          const content = await callExternalOpenAi({
            baseUrl: brainCfg.baseUrl,
            apiKey: brainCfg.apiKey,
            model: brainCfg.model,
            messages,
            temperature,
            maxTokens,
          });
          return sendJson(res, 200, { content, provider: 'editor_api', model: brainCfg.model });
        }

        const content = await workerHub.runCompletionOnce({
          messages,
          temperature,
          topP: 0.85,
          maxTokens,
          enableThinking: false,
        });
        const activeInfer = workerHub.pickInferenceWorker();
        return sendJson(res, 200, {
          content,
          provider: 'worker',
          model: activeInfer?.baseModel || DEFAULT_BASE_MODEL,
        });
      }

      // ───────── Streaming Inference (Base-model agnostic + Team trained models) ─────────
      if (pathname === '/api/chat/stream' && method === 'POST') {
        const body = await readJsonBody(req);
        const primaryInfer = workerHub.pickInferenceWorker();
        const requestedModel = String(body.model || primaryInfer?.baseModel || DEFAULT_BASE_MODEL).trim();

        // Look up trained model across all team members by adapter_key (if not found, treat as base model ID)
        const adapterInfo = db
          .prepare('SELECT * FROM lora_adapters WHERE adapter_key = ?')
          .get(requestedModel);

        const isLoraAdapter = Boolean(adapterInfo && adapterInfo.train_method !== 'full_ft');
        workerHub.startInference({
          req,
          res,
          modelId: requestedModel,
          seed: Number.isSafeInteger(body.seed) && body.seed >= 0 && body.seed <= 2147483647 ? body.seed : null,
          adapterInfo: adapterInfo || null,
          messages: Array.isArray(body.messages) ? body.messages : [],
          temperature: typeof body.temperature === 'number' ? body.temperature : 0.78,
          topP: typeof body.top_p === 'number' ? body.top_p : 0.9,
          topK: typeof body.top_k === 'number' ? body.top_k : 0,
          minP: typeof body.min_p === 'number' ? body.min_p : 0.06,
          repetitionPenalty: typeof body.repetition_penalty === 'number' ? body.repetition_penalty : 1.0,
          presencePenalty: typeof body.presence_penalty === 'number' ? body.presence_penalty : 0.15,
          dryMultiplier: typeof body.dry_multiplier === 'number' ? body.dry_multiplier : 0.8,
          loraScale: typeof body.lora_scale === 'number' ? body.lora_scale : isLoraAdapter ? 0.85 : 1.0,
          maxTokens: typeof body.max_tokens === 'number' ? body.max_tokens : 3200,
          enableThinking: typeof body.enable_thinking === 'boolean' ? body.enable_thinking : false,
        });
        return;
      }

      // ───────── Shared Team Datasets (Public Read/Train, Owner/Admin Delete) ─────────
      if (pathname === '/api/book-jobs' || pathname.startsWith('/api/book-jobs/')) {
        return await bookEndpoint({pathname,method,req,res,user,readJsonBody,sendJson,workerHub});
      }

      if (pathname === '/api/datasets' && method === 'GET') {
        const rows = db
          .prepare(
            `SELECT d.*, u.display_name AS owner_name
             FROM datasets d
             JOIN users u ON u.id = d.user_id
             ORDER BY d.created_at DESC`
          )
          .all();
        return sendJson(res, 200, {
          datasets: rows.map((r) => mapDatasetRow(r, user.id)),
        });
      }

      if (pathname === '/api/datasets/work-corpus' && method === 'POST') {
        const {ids} = await readJsonBody(req, 64000);
        if (!Array.isArray(ids) || ids.length < 2 || ids.length > 200 || !ids.every(id => typeof id === 'string')) {
          return sendJson(res,400,{error:'请选择至少三部独立作品，最多 200 份数据集'});
        }
        const inputs = [...new Set(ids)].map(id =>
          db.prepare('SELECT id,name,format,file_path,preview_json FROM datasets WHERE id=?').get(id));
        if (inputs.some(row => !row || !['text_cpt','messages','dpo_preference'].includes(row.format) ||
            safeParseJson(row.preview_json, [])[0]?.edda)) {
          return sendJson(res,400,{error:'请选择未分组的原文和对应的 Messages 或偏好样本'});
        }
        if (buildingCorpus) return sendJson(res,409,{error:'已有作品正在分组，请在完成后重试'});
        buildingCorpus = true;
        try {
          const result = await new Promise((resolve,reject) => {
            const worker = new Worker(new URL('./workBuilder.mjs', import.meta.url), {
              workerData:{userId:user.id,inputs:inputs.map(({preview_json,...r}) => r)},
            });
            worker.once('message', resolve);
            worker.once('error', reject);
            worker.once('exit', code => reject(new Error('作品分组进程未返回结果 ' + code)));
          });
          const now = Date.now();
          const {saved, ...summary} = result;
          try {
            db.exec('BEGIN IMMEDIATE');
            const insert = db.prepare('INSERT INTO datasets (id,user_id,name,filename,format,file_path,sample_count,total_chars,avg_chars,preview_json,tags_json,created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)');
            for (const d of saved) insert.run(d.id,user.id,d.name,d.filename,d.format,d.filePath,d.sampleCount,
              d.totalChars,d.avgChars,JSON.stringify(d.preview),JSON.stringify(d.tags),now);
            db.exec('COMMIT');
          } catch (error) {
            if (db.isTransaction) db.exec('ROLLBACK');
            for (const d of saved) fs.rmSync(d.filePath,{force:true});
            throw error;
          }
          const datasetIds = saved.map(d => d.id);
          workerHub.broadcastToAll('datasets_changed', {action:'created',datasetIds,ownerName:user.displayName,ts:now});
          return sendJson(res,200,{...summary,stages:saved.map(d => d.name),datasetIds});
        } catch (err) {
          return sendJson(res,400,{error:err.message});
        } finally {
          buildingCorpus = false;
        }
      }

      if (pathname === '/api/datasets' && method === 'POST') {
        const body = await readJsonBody(req, 125 * 1024 * 1024);
        const result = ingestDataset({
          originals: body.originals,
          userId: user.id,
          name: body.name,
          filename: body.filename,
          content: body.content,
          tags: body.tags,
          chunkOptions: body.chunkOptions || {},
          cleanOptions: body.cleanOptions || {},
        });
        const now = Date.now();
        db.prepare(
          `INSERT INTO datasets
           (id, user_id, name, filename, format, file_path, sample_count, total_chars, avg_chars, preview_json, tags_json, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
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
          JSON.stringify(result.tags || []),
          now
        );
        workerHub.broadcastToAll('datasets_changed', {
          action: 'created',
          datasetIds: [result.id],
          ownerName: user.displayName,
          ts: now,
        });
        return sendJson(res, 200, {
          dataset: {
            id: result.id,
            ownerId: user.id,
            ownerName: user.displayName,
            isOwner: true,
            name: result.name,
            filename: result.filename,
            format: result.format,
            sampleCount: result.sampleCount,
            totalChars: result.totalChars,
            avgChars: result.avgChars,
            preview: result.preview,
            originals: result.originals,
            tags: result.tags || [],
            createdAt: now,
          },
          cleaningStats: result.cleaningStats || null,
        });
      }

      const original = pathname.match(/^\/api\/datasets\/([^/]+)\/original\/(\d+)$/);
      if (original && method==='GET') {
        const row=db.prepare('SELECT user_id,file_path FROM datasets WHERE id=?').get(original[1]);
        if (!row || (row.user_id!==user.id && user.role!=='admin')) return sendJson(res,403,{error:'仅上传者和管理员可取回清洗前的原件'});
        const index=Number(original[2]);
        const item=originalFiles(row.file_path)[index];
        if (!item) return sendJson(res,404,{error:'没有存档原件'});
        const data=fs.readFileSync(row.file_path+'.originals/'+index);
        if (crypto.createHash('sha256').update(data).digest('hex')!==item.sha256) throw Error('存档原件校验失败');
        res.writeHead(200,{'Content-Type':'application/octet-stream','Cache-Control':'no-store',
          'Content-Disposition':"attachment; filename=original.txt; filename*=UTF-8''"+encodeURIComponent(item.name)});
        return res.end(data);
      }

      const proof=pathname.match(/^\/api\/datasets\/([^/]+)\/proof$/);
      if (proof && method==='GET') {
        const edition=getEdition(proof[1]);
        if (!edition) return sendJson(res,404,{error:'该数据集没有校订记录'});
        return sendJson(res,200,edition);
      }
      if (proof && method==='POST') {
        const body=await readJsonBody(req,8*1024*1024);
        if (scanningPlots || activeSynthJobs.has(proof[1]) || activeSynthJobs.has(body.sftId))
          return sendJson(res,409,{error:'请等待当前校订或剧情任务完成'});
        scanningPlots=true;
        try {
          if (body.preview===true) return sendJson(res,200,proofPreview(proof[1],body.sftId));
          const report=await publishProof({...body,sourceId:proof[1]},{
            userId:user.id, runWorkerCompletion:messages=>workerHub.runCompletionOnce({
              messages,temperature:0.3,maxTokens:3072,enableThinking:false,
            }),
          });
          if (!report.existing) workerHub.broadcastToAll('datasets_changed',{action:'created',
            datasetIds:report.datasetIds,ownerName:user.displayName,ts:Date.now()});
          return sendJson(res,200,report);
        } catch (e) {return sendJson(res,400,{error:e.message});}
        finally {scanningPlots=false;}
      }

      const dsContentMatch = pathname.match(/^\/api\/datasets\/([^/]+)\/content$/);
      if (dsContentMatch && method === 'GET') {
        const row = db
          .prepare(
            `SELECT d.*, u.display_name AS owner_name
             FROM datasets d JOIN users u ON u.id = d.user_id
             WHERE d.id = ?`
          )
          .get(dsContentMatch[1]);
        if (!row || !fs.existsSync(row.file_path)) {
          return sendJson(res, 404, { error: '数据集不存在' });
        }
        if (urlObj.searchParams.get('raw') === '1') {
          res.writeHead(200, { 'Content-Type': 'text/plain; charset=utf-8', 'Cache-Control': 'no-store' });
          fs.createReadStream(row.file_path).pipe(res);
          return;
        }
        const page = readDatasetRecords(row.file_path, {
          offset: Number(urlObj.searchParams.get('offset') || 0),
          limit: Number(urlObj.searchParams.get('limit') || 50),
          query: urlObj.searchParams.get('q') || '',
        });
        return sendJson(res, 200, {
          dataset: mapDatasetRow(row, user.id),
          ...page,
        });
      }

      const dsDownloadMatch = pathname.match(/^\/api\/datasets\/([^/]+)\/download$/);
      if (dsDownloadMatch && method === 'GET') {
        const row = db.prepare('SELECT id, name, filename, file_path FROM datasets WHERE id = ?').get(dsDownloadMatch[1]);
        if (!row || !fs.existsSync(row.file_path)) {
          return sendJson(res, 404, { error: '数据集文件不存在' });
        }
        const baseName = String(row.filename || `${row.name || row.id}.jsonl`).replace(/\.[^.]+$/, '');
        const downloadName = `${baseName}.jsonl`;
        res.writeHead(200, {
          'Content-Type': 'application/x-ndjson; charset=utf-8',
          'Content-Disposition': `attachment; filename="dataset.jsonl"; filename*=UTF-8''${encodeURIComponent(downloadName)}`,
          'Cache-Control': 'no-store',
        });
        fs.createReadStream(row.file_path).pipe(res);
        return;
      }

      if (pathname === '/api/datasets/synth-checkpoints' && method === 'GET') {
        const checkpoints = listSynthCheckpoints();
        for (const [dsId, job] of activeSynthJobs.entries()) {
          const prev = checkpoints[dsId];
          checkpoints[dsId] = {
            datasetId: dsId,
            datasetName: job.datasetName || prev?.datasetName || '',
            outputName: job.outputName || prev?.outputName || '',
            completedCount: Math.max(Number(job.current || 0), Number(prev?.completedCount || 0)),
            totalTarget: Number(job.total || prev?.totalTarget || 0),
            maxSamples: Number(job.maxSamples || prev?.maxSamples || 0),
            updatedAt: Date.now(),
            running: true,
          };
        }
        return sendJson(res, 200, { checkpoints });
      }

      const dsCkptMatch = pathname.match(/^\/api\/datasets\/([^/]+)\/synth-checkpoint$/);
      if (dsCkptMatch && method === 'DELETE') {
        const activeJob = activeSynthJobs.get(dsCkptMatch[1]);
        if (activeJob) {
          return sendJson(res, 409, { error: '该数据集正在后台提炼中，请先停止后再清空断点' });
        }
        clearSynthCheckpoint(dsCkptMatch[1]);
        workerHub.broadcastToAll('datasets_changed', {
          action: 'updated',
          datasetIds: [dsCkptMatch[1]],
          ownerName: user.displayName,
          ts: Date.now(),
        });
        return sendJson(res, 200, { ok: true });
      }

      const scan = pathname.match(/^\/api\/datasets\/([^/]+)\/plot-scan$/);
      if (scan && method==='POST') {
        if (scanningPlots || activeSynthJobs.has(scan[1])) return sendJson(res,409,{error:'请等待当前剧情检查或提炼完成'});
        scanningPlots=true;
        try {
          const [result] = await new Promise((resolve,reject)=>{
            const worker = new Worker(new URL('./plotScanWorker.mjs',import.meta.url),{workerData:{ids:[scan[1]]}});
            worker.once('error',reject);
            worker.once('exit',()=>reject(new Error('剧情检查未返回结果')));
            worker.once('message',resolve);
          });
          if (!result) return sendJson(res,400,{error:'请从未分组的 Messages 数据集迁移'});
          return sendJson(res,200,result);
        } finally {scanningPlots=false;}
      }

      const dsSynthStopMatch = pathname.match(/^\/api\/datasets\/([^/]+)\/synthesize-stop$/);
      if (dsSynthStopMatch && method === 'POST') {
        const job = activeSynthJobs.get(dsSynthStopMatch[1]);
        if (job?.abortCtrl) {
          job.abortCtrl.abort();
          return sendJson(res, 200, { ok: true, stopped: true });
        }
        return sendJson(res, 200, { ok: true, stopped: false });
      }

      const dsSynthMatch = pathname.match(/^\/api\/datasets\/([^/]+)\/synthesize-sft$/);
      if (dsSynthMatch && method === 'POST') {
        const row = db.prepare('SELECT * FROM datasets WHERE id = ?').get(dsSynthMatch[1]);
        if (!row) return sendJson(res, 404, { error: '源数据集不存在' });
        if (safeParseJson(row.preview_json, [])[0]?.edda) {
          return sendJson(res,400,{error:'请从未分组的原始作品提炼，再与原文一起按作品构建训练集'});
        }
        if (activeSynthJobs.has(row.id)) {
          return sendJson(res, 409, { error: '该数据集正在后台提炼中，请等待完成或先手动停止' });
        }
        const body = await readJsonBody(req);

        const migrate = body.migrate === true;
        const repair = body.repair === true;
        if (migrate !== (row.format==='messages') || !['messages','text_cpt'].includes(row.format)) {
          return sendJson(res,400,{error:'原文用于提炼，Messages 用于迁移与重建'});
        }
        const reqProvider =
          body.provider === 'external'
            ? 'external'
            : body.provider === 'editor_api'
              ? 'editor_api'
              : 'worker';
        let effectiveExternal = body.externalConfig || null;
        if (reqProvider === 'editor_api' && (!migrate || repair)) {
          const brainCfg = getEditorBrainConfigForServer();
          if (!brainCfg.ready) {
            return sendJson(res, 400, {
              error: '尚未配置或启用全局强模型编辑脑 API（请管理员在「节点与权限」填写 DeepSeek API Key）',
            });
          }
          effectiveExternal = {
            baseUrl: brainCfg.baseUrl,
            apiKey: brainCfg.apiKey,
            model: brainCfg.model,
          };
        }

        res.writeHead(200, {
          'Content-Type': 'text/event-stream; charset=utf-8',
          'Cache-Control': 'no-cache, no-transform',
          Connection: 'keep-alive',
          'X-Accel-Buffering': 'no',
        });

        const sendEvt = (payload) => {
          if (!res.writableEnded && !res.destroyed) {
            try {
              res.write(`data: ${JSON.stringify(payload)}\n\n`);
            } catch {
              // Client detached; keep synthesizing in background until completion or explicit stop
            }
          }
        };

        // Decouple synthesis lifetime from transient client disconnect/refresh;
        // only explicit POST /synthesize-stop cancels the server-side synthesis loop.
        const abortCtrl = new AbortController();
        const jobState = {
          abortCtrl,
          datasetId: row.id,
          datasetName: row.name,
          outputName: String(body.outputName || '').trim(),
          maxSamples: Number(body.maxSamples) || 0,
          current: 0,
          total: 0,
          startedAt: Date.now(),
        };
        activeSynthJobs.set(row.id, jobState);
        workerHub.broadcastToAll('datasets_changed', {
          action: 'updated',
          datasetIds: [row.id],
          ownerName: user.displayName,
          ts: Date.now(),
        });

        try {
          let lastBroadcastAt = 0;
          const result = await synthesizeMemoryAlignedSft({
            datasetRow: row, migrate, repair,
            userId: user.id,
            outputName: body.outputName,
            targetModel: body.targetModel || DEFAULT_BASE_MODEL,
            cutoffLen: body.cutoffLen ?? 1800,
            bookTheme: body.bookTheme,
            styleHint: body.styleHint,
            synthMode: body.synthMode === 'outline_prose' ? 'outline_prose' : 'style_rewrite',
            minQualityScore: body.minQualityScore !== undefined ? Number(body.minQualityScore) : 3,
            mixGeneralReplay: body.mixGeneralReplay !== false,
            replayRatio: body.replayRatio !== undefined ? Number(body.replayRatio) : 0.2,
            maxSamples: body.maxSamples,
            provider: reqProvider,
            externalConfig: effectiveExternal,
            resume: body.resume !== false,
            signal: abortCtrl.signal,
            runWorkerCompletion: (messages, opts = {}) =>
              workerHub.runCompletionOnce({
                messages,
                temperature: opts.temperature ?? 0.3,
                maxTokens: opts.maxTokens ?? 2200,
                enableThinking: false,
                signal: abortCtrl.signal,
              }),
            onProgress: (p) => {
              jobState.current = Number(p.completed ?? p.current ?? jobState.current);
              jobState.total = Number(p.total ?? jobState.total);
              sendEvt({ type: 'progress', ...p });
              const nowTs = Date.now();
              if (nowTs - lastBroadcastAt >= 4000) {
                lastBroadcastAt = nowTs;
                workerHub.broadcastToAll('datasets_changed', {
                  action: 'updated',
                  datasetIds: [row.id],
                  ownerName: user.displayName,
                  ts: nowTs,
                });
              }
            },
          });

          if (result.paused) {
            workerHub.broadcastToAll('datasets_changed', {
              action: 'updated',
              datasetIds: [row.id],
              ownerName: user.displayName,
              ts: Date.now(),
            });
            sendEvt({
              type: 'paused',
              completedCount: result.completedCount,
              totalTarget: result.totalTarget,
            });
            return;
          }

          const saved = result.saved;
          const now = Date.now();
          const inheritedTags = safeParseJson(row.tags_json || '[]', []);
          const extraTags = Array.isArray(body.extraTags)
            ? body.extraTags.map((t) => String(t || '').trim().slice(0, 24)).filter(Boolean)
            : [];
          const mergedTags = [];
          const seenTag = new Set();
          for (const t of [...inheritedTags, ...extraTags]) {
            const k = t.toLowerCase();
            if (!seenTag.has(k)) {
              seenTag.add(k);
              mergedTags.push(t);
            }
          }
          db.prepare(
            `INSERT INTO datasets
             (id, user_id, name, filename, format, file_path, sample_count, total_chars, avg_chars, preview_json, tags_json, created_at)
             VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
          ).run(
            saved.id,
            user.id,
            saved.name,
            saved.filename,
            saved.format,
            saved.filePath,
            saved.sampleCount,
            saved.totalChars,
            saved.avgChars,
            JSON.stringify(saved.preview),
            JSON.stringify(mergedTags),
            now
          );

          workerHub.broadcastToAll('datasets_changed', {
            action: 'created',
            datasetIds: [saved.id],
            ownerName: user.displayName,
            ts: now,
          });

          sendEvt({
            type: 'done',
            synthStats: result.synthStats || null,
            dataset: {
              id: saved.id,
              ownerId: user.id,
              ownerName: user.displayName,
              isOwner: true,
              name: saved.name,
              filename: saved.filename,
              format: saved.format,
              sampleCount: saved.sampleCount,
              totalChars: saved.totalChars,
              avgChars: saved.avgChars,
              preview: saved.preview,
              tags: mergedTags,
              createdAt: now,
            },
          });
        } catch (err) {
          workerHub.broadcastToAll('datasets_changed', {
            action: 'updated',
            datasetIds: [row.id],
            ownerName: user.displayName,
            ts: Date.now(),
          });
          sendEvt({ type: 'error', error: err?.message || '反向提炼失败（已完成片段已落盘保存，可随时断点续传）' });
        } finally {
          if (activeSynthJobs.get(row.id) === jobState) {
            activeSynthJobs.delete(row.id);
          }
          if (!res.writableEnded && !res.destroyed) res.end();
        }
        return;
      }

      if (pathname === '/api/datasets/batch-delete' && method === 'POST') {
        const body = await readJsonBody(req);
        const ids = Array.isArray(body.ids)
          ? [...new Set(body.ids.map((x) => String(x || '').trim()).filter(Boolean))]
          : [];
        if (ids.length === 0) return sendJson(res, 400, { error: '请选择至少一个数据集' });

        const deletedIds = [];
        const skippedIds = [];
        for (const id of ids) {
          const existing = db.prepare('SELECT id, user_id, file_path FROM datasets WHERE id = ?').get(id);
          if (!existing) continue;
          if (existing.user_id !== user.id && user.role !== 'admin') {
            skippedIds.push(id);
            continue;
          }
          db.prepare('DELETE FROM datasets WHERE id = ?').run(existing.id);
          clearSynthCheckpoint(existing.id);
          if (existing.file_path && fs.existsSync(existing.file_path)) {
            try {
              fs.unlinkSync(existing.file_path);
              fs.rmSync(existing.file_path+'.originals',{recursive:true,force:true});
            } catch {
              // ignore unlink error
            }
          }
          deletedIds.push(existing.id);
        }

        if (deletedIds.length === 0 && skippedIds.length > 0) {
          return sendJson(res, 403, { error: '所选数据集均为其他协作者上传，仅上传者本人或管理员可删除' });
        }

        if (deletedIds.length > 0) {
          workerHub.broadcastToAll('datasets_changed', {
            action: 'deleted',
            datasetIds: deletedIds,
            ownerName: user.displayName,
            ts: Date.now(),
          });
        }
        return sendJson(res, 200, { ok: true, deletedIds, skippedIds });
      }

      if (pathname === '/api/datasets/batch-tags' && method === 'POST') {
        const body = await readJsonBody(req);
        const ids = Array.isArray(body.ids)
          ? [...new Set(body.ids.map((x) => String(x || '').trim()).filter(Boolean))]
          : [];
        const mode = body.mode === 'replace' ? 'replace' : 'append';
        const inputTags = Array.isArray(body.tags)
          ? body.tags.map((t) => String(t || '').trim().slice(0, 24)).filter(Boolean)
          : [];
        if (ids.length === 0) return sendJson(res, 400, { error: '请选择至少一个数据集' });
        if (mode === 'append' && inputTags.length === 0) {
          return sendJson(res, 400, { error: '请输入至少一个标签' });
        }

        const updatedIds = [];
        const skippedIds = [];
        for (const id of ids) {
          const existing = db.prepare('SELECT id, user_id, tags_json FROM datasets WHERE id = ?').get(id);
          if (!existing) continue;
          if (existing.user_id !== user.id && user.role !== 'admin') {
            skippedIds.push(id);
            continue;
          }
          const prevTags = safeParseJson(existing.tags_json || '[]', []);
          const rawNext = mode === 'replace' ? inputTags : [...prevTags, ...inputTags];
          const deduped = [];
          const seen = new Set();
          for (const t of rawNext) {
            const k = t.toLowerCase();
            if (!seen.has(k)) {
              seen.add(k);
              deduped.push(t);
            }
          }
          db.prepare('UPDATE datasets SET tags_json = ? WHERE id = ?').run(
            JSON.stringify(deduped.slice(0, 12)),
            existing.id
          );
          updatedIds.push(existing.id);
        }

        if (updatedIds.length > 0) {
          workerHub.broadcastToAll('datasets_changed', {
            action: 'updated',
            datasetIds: updatedIds,
            ownerName: user.displayName,
            ts: Date.now(),
          });
        }
        return sendJson(res, 200, { ok: true, updatedIds, skippedIds });
      }

      const dsMatch = pathname.match(/^\/api\/datasets\/([^/]+)$/);
      if (dsMatch && method === 'DELETE') {
        const existing = db.prepare('SELECT id, user_id, file_path FROM datasets WHERE id = ?').get(dsMatch[1]);
        if (!existing) return sendJson(res, 404, { error: '数据集不存在' });
        if (existing.user_id !== user.id && user.role !== 'admin') {
          return sendJson(res, 403, { error: '仅上传者本人或管理员可删除该数据集' });
        }
        db.prepare('DELETE FROM datasets WHERE id = ?').run(existing.id);
        clearSynthCheckpoint(existing.id);
        if (existing.file_path && fs.existsSync(existing.file_path)) {
          try {
            fs.unlinkSync(existing.file_path);
            fs.rmSync(existing.file_path+'.originals',{recursive:true,force:true});
          } catch {
            // ignore unlink error
          }
        }
        workerHub.broadcastToAll('datasets_changed', {
          action: 'deleted',
          datasetIds: [existing.id],
          ownerName: user.displayName,
          ts: Date.now(),
        });
        return sendJson(res, 200, { ok: true });
      }

      // ───────── Team-Visible Training Runs (Owner/Admin Stop, Owner-Only Delete) ─────────
      if (pathname === '/api/runs' && method === 'GET') {
        const rows = db
          .prepare(
            `SELECT r.*, u.display_name AS owner_name
             FROM training_runs r
             JOIN users u ON u.id = r.user_id
             ORDER BY r.created_at DESC LIMIT 80`
          )
          .all();
        const queuePosMap = buildQueuePositionMap();
        return sendJson(res, 200, {
          runs: rows.map((r) => mapRunRow(r, user.id, queuePosMap)),
          queuePaused: workerHub.isQueuePaused(),
        });
      }

      if (pathname === '/api/runs/queue-control' && method === 'POST') {
        const body = await readJsonBody(req);
        const paused = workerHub.setQueuePaused(Boolean(body.paused));
        return sendJson(res, 200, { ok: true, queuePaused: paused });
      }

      if (pathname === '/api/runs/reorder' && method === 'POST') {
        const body = await readJsonBody(req);
        const queuedRows = db
          .prepare(
            `SELECT id, user_id FROM training_runs
             WHERE status = 'queued'
             ORDER BY CASE WHEN queue_order > 0 THEN queue_order ELSE created_at END ASC, created_at ASC`
          )
          .all();
        if (queuedRows.length <= 1) {
          return sendJson(res, 200, { ok: true, orderedIds: queuedRows.map((r) => r.id) });
        }

        const currentIds = queuedRows.map((r) => r.id);
        let nextIds = [...currentIds];

        if (Array.isArray(body.orderedIds) && body.orderedIds.length > 0) {
          const validSet = new Set(currentIds);
          const requested = body.orderedIds.map((x) => String(x || '').trim()).filter((id) => validSet.has(id));
          if (user.role !== 'admin') {
            const ownerMap = new Map(queuedRows.map((r) => [r.id, r.user_id]));
            const changed = requested.some((id, idx) => currentIds[idx] !== id && ownerMap.get(id) !== user.id);
            if (changed) {
              return sendJson(res, 403, { error: '仅任务发起人或管理员可调整排队顺序' });
            }
          }
          const seen = new Set(requested);
          nextIds = [...requested, ...currentIds.filter((id) => !seen.has(id))];
        } else if (body.runId && body.direction) {
          const runId = String(body.runId).trim();
          const idx = currentIds.indexOf(runId);
          if (idx === -1) {
            return sendJson(res, 404, { error: '该任务当前不在排队队列中' });
          }
          const targetRow = queuedRows[idx];
          if (user.role !== 'admin' && targetRow.user_id !== user.id) {
            return sendJson(res, 403, { error: '仅任务发起人或管理员可调整该任务的排队顺序' });
          }
          const dir = String(body.direction);
          nextIds.splice(idx, 1);
          if (dir === 'top') {
            nextIds.unshift(runId);
          } else if (dir === 'bottom') {
            nextIds.push(runId);
          } else if (dir === 'up') {
            nextIds.splice(Math.max(0, idx - 1), 0, runId);
          } else if (dir === 'down') {
            nextIds.splice(Math.min(nextIds.length, idx + 1), 0, runId);
          } else {
            return sendJson(res, 400, { error: '不支持的排序方向' });
          }
        } else {
          return sendJson(res, 400, { error: '缺少排序参数' });
        }

        normalizeQueueOrders(nextIds);
        workerHub.broadcastToAll('run_update', { action: 'reordered', orderedIds: nextIds });
        return sendJson(res, 200, { ok: true, orderedIds: nextIds });
      }

      if (pathname === '/api/runs' && method === 'POST') {
        const body = await readJsonBody(req);
        const runId = `run_${crypto.randomBytes(6).toString('hex')}`;
        const resolved = resolveTrainingRunSubmission(body, runId);
        if (resolved.error) {
          return sendJson(res, resolved.errorStatus || 400, { error: resolved.error });
        }

        const now = Date.now();
        const enqueueOnly = Boolean(body.enqueueOnly);
        // When GPU is idle and user explicitly chooses "enqueue without starting", pause auto-dispatch
        // so they can stage multiple presets and start when ready. If a run is already active, keep
        // auto-dispatch enabled so this preset launches automatically once the active run finishes.
        if (enqueueOnly && !workerHub.hasRunningTraining() && !workerHub.isQueuePaused()) {
          workerHub.setQueuePaused(true);
        }

        const maxOrder = Number(
          db.prepare("SELECT COALESCE(MAX(queue_order), 0) AS m FROM training_runs WHERE status = 'queued'").get()?.m ||
            0
        );
        const nextQueueOrder = maxOrder > 0 ? maxOrder + 10 : 10;

        db.prepare(
          `INSERT INTO training_runs
           (id, user_id, dataset_id, dataset_name, dataset_file_path, dataset_format, name, base_model, train_method, resume_adapter_id, resume_adapter_name, status, queue_order, config_json, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'queued', ?, ?, ?)`
        ).run(
          runId,
          user.id,
          resolved.effectiveDatasetId,
          resolved.effectiveDatasetName,
          resolved.effectiveDatasetPath,
          resolved.effectiveDatasetFormat,
          resolved.runName,
          resolved.baseModel,
          resolved.trainMethod,
          resolved.resumeAdapterId,
          resolved.resumeAdapterName,
          nextQueueOrder,
          JSON.stringify(resolved.cfg),
          now
        );

        workerHub.dispatchQueue();

        const row = db
          .prepare(
            `SELECT r.*, u.display_name AS owner_name
             FROM training_runs r JOIN users u ON u.id = r.user_id
             WHERE r.id = ?`
          )
          .get(runId);

        const queuePosMap = buildQueuePositionMap();
        const mapped = mapRunRow(row, user.id, queuePosMap);

        if (mapped.status === 'queued') {
          const posText = mapped.queuePosition ? `队列第 #${mapped.queuePosition} 位` : '训练队列';
          const reasonText = workerHub.isQueuePaused()
            ? '当前自动排队已暂停，点击「恢复自动排队」后将按序自动启动。'
            : workerHub.hasRunningTraining()
              ? '将在上一个训练任务结束后自动开始训练。'
              : '等待训练节点空闲或上线后自动开始训练。';
          workerHub._appendRunLog(runId, `[Queue] 任务已预设进入${posText}，${reasonText}`);
          workerHub.broadcastToAll('run_update', {
            runId,
            status: 'queued',
            action: 'created',
            queuePosition: mapped.queuePosition,
          });
        }

        return sendJson(res, 200, { run: mapped, queuePaused: workerHub.isQueuePaused() });
      }

      if (pathname === '/api/runs/clear-queue' && method === 'POST') {
        const body = await readJsonBody(req);
        const scope = String(body.scope || 'queued');
        const isAdmin = user.role === 'admin';

        let candidates = [];
        if (scope === 'ids' && Array.isArray(body.ids)) {
          const ids = [...new Set(body.ids.map((x) => String(x || '').trim()).filter(Boolean))];
          for (const id of ids) {
            const row = db
              .prepare('SELECT id, user_id, status, dataset_file_path FROM training_runs WHERE id = ?')
              .get(id);
            if (row) candidates.push(row);
          }
        } else if (scope === 'failed_stopped') {
          candidates = db
            .prepare(
              isAdmin
                ? "SELECT id, user_id, status, dataset_file_path FROM training_runs WHERE status IN ('failed', 'stopped')"
                : "SELECT id, user_id, status, dataset_file_path FROM training_runs WHERE user_id = ? AND status IN ('failed', 'stopped')"
            )
            .all(...(isAdmin ? [] : [user.id]));
        } else {
          // default: 'queued'
          candidates = db
            .prepare(
              isAdmin
                ? "SELECT id, user_id, status, dataset_file_path FROM training_runs WHERE status = 'queued'"
                : "SELECT id, user_id, status, dataset_file_path FROM training_runs WHERE user_id = ? AND status = 'queued'"
            )
            .all(...(isAdmin ? [] : [user.id]));
        }

        const deletedIds = [];
        let skippedCount = 0;
        for (const row of candidates) {
          if (row.status === 'running') {
            skippedCount += 1;
            continue;
          }
          if (!isAdmin && row.user_id !== user.id) {
            skippedCount += 1;
            continue;
          }
          db.prepare('DELETE FROM training_runs WHERE id = ?').run(row.id);
          if (row.dataset_file_path && fs.existsSync(row.dataset_file_path)) {
            try {
              fs.unlinkSync(row.dataset_file_path);
              if (fs.existsSync(`${row.dataset_file_path}.gz`)) {
                fs.unlinkSync(`${row.dataset_file_path}.gz`);
              }
            } catch {
              // ignore cleanup error
            }
          }
          deletedIds.push(row.id);
        }

        if (deletedIds.length > 0) {
          workerHub.broadcastToAll('run_update', { action: 'deleted', deletedIds });
        }
        return sendJson(res, 200, { ok: true, deletedIds, skippedCount });
      }

      const runDetailMatch = pathname.match(/^\/api\/runs\/([^/]+)$/);
      if (runDetailMatch && method === 'GET') {
        const row = db
          .prepare(
            `SELECT r.*, u.display_name AS owner_name
             FROM training_runs r JOIN users u ON u.id = r.user_id
             WHERE r.id = ?`
          )
          .get(runDetailMatch[1]);
        if (!row) return sendJson(res, 404, { error: '训练任务不存在' });

        const metrics = db
          .prepare(
            'SELECT step, epoch, train_loss, eval_loss, lr, grad_norm, created_at FROM training_metrics WHERE run_id = ? ORDER BY step ASC, id ASC'
          )
          .all(row.id);
        const samples = db
          .prepare('SELECT step, prompt, output, variant, created_at FROM training_samples WHERE run_id = ? ORDER BY step ASC, id ASC')
          .all(row.id);
        const logs = db
          .prepare('SELECT line, created_at FROM training_logs WHERE run_id = ? ORDER BY id DESC LIMIT 500')
          .all(row.id)
          .reverse();
        const adapter = db
          .prepare(
            `SELECT a.*, u.display_name AS owner_name
             FROM lora_adapters a JOIN users u ON u.id = a.user_id
             WHERE a.run_id = ? LIMIT 1`
          )
          .get(row.id);

        return sendJson(res, 200, {
          run: mapRunRow(row, user.id),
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
            variant: s.variant,
            ts: s.created_at,
          })),
          logs: logs.map((l) => ({ line: l.line, ts: l.created_at })),
          adapter: adapter
            ? {
                id: adapter.id,
                name: adapter.name,
                adapterKey: adapter.adapter_key,
                baseModel: adapter.base_model,
                artifactType: adapter.artifact_type || 'lora',
                trainMethod: adapter.train_method || 'sft_lora',
                ownerName: adapter.owner_name,
                isOwner: adapter.user_id === user.id,
                storageType: adapter.storage_type,
                storageUri: adapter.storage_uri,
                isShared: true,
                finalLoss: adapter.final_loss,
                sizeMb: adapter.size_mb,
              }
            : null,
        });
      }

      if (runDetailMatch && method === 'PATCH') {
        const existing = db.prepare('SELECT * FROM training_runs WHERE id = ?').get(runDetailMatch[1]);
        if (!existing) return sendJson(res, 404, { error: '训练任务不存在' });
        if (existing.user_id !== user.id && user.role !== 'admin') {
          return sendJson(res, 403, { error: '仅任务发起人或管理员可修改排队中的预设' });
        }
        if (existing.status !== 'queued') {
          return sendJson(res, 409, { error: '该任务已开始或已结束，无法再修改预设参数' });
        }

        const body = await readJsonBody(req);
        const resolved = resolveTrainingRunSubmission(body, existing.id);
        if (resolved.error) {
          return sendJson(res, resolved.errorStatus || 400, { error: resolved.error });
        }

        const oldMergedPath = existing.dataset_file_path || '';
        const result = db
          .prepare(
            `UPDATE training_runs
             SET dataset_id = ?, dataset_name = ?, dataset_file_path = ?, dataset_format = ?,
                 name = ?, base_model = ?, train_method = ?,
                 resume_adapter_id = ?, resume_adapter_name = ?, config_json = ?
             WHERE id = ? AND status = 'queued'`
          )
          .run(
            resolved.effectiveDatasetId,
            resolved.effectiveDatasetName,
            resolved.effectiveDatasetPath,
            resolved.effectiveDatasetFormat,
            resolved.runName,
            resolved.baseModel,
            resolved.trainMethod,
            resolved.resumeAdapterId,
            resolved.resumeAdapterName,
            JSON.stringify(resolved.cfg),
            existing.id
          );

        if (result.changes === 0) {
          return sendJson(res, 409, { error: '该任务刚刚已开始训练，无法修改预设' });
        }

        if (oldMergedPath && oldMergedPath !== resolved.effectiveDatasetPath && fs.existsSync(oldMergedPath)) {
          try {
            fs.unlinkSync(oldMergedPath);
            if (fs.existsSync(`${oldMergedPath}.gz`)) fs.unlinkSync(`${oldMergedPath}.gz`);
          } catch {
            // ignore cleanup error
          }
        }

        workerHub._appendRunLog(existing.id, `[Queue] 已更新排队任务预设参数（${resolved.runName}）。`);
        workerHub.broadcastToAll('run_update', { runId: existing.id, action: 'updated' });

        const updatedRow = db
          .prepare(
            `SELECT r.*, u.display_name AS owner_name
             FROM training_runs r JOIN users u ON u.id = r.user_id
             WHERE r.id = ?`
          )
          .get(existing.id);
        return sendJson(res, 200, { run: mapRunRow(updatedRow, user.id) });
      }

      if (runDetailMatch && method === 'DELETE') {
        const row = db
          .prepare('SELECT id, user_id, status, dataset_file_path FROM training_runs WHERE id = ?')
          .get(runDetailMatch[1]);
        if (!row) return sendJson(res, 404, { error: '训练任务不存在' });
        if (row.user_id !== user.id && user.role !== 'admin') {
          return sendJson(res, 403, { error: '仅任务发起人或管理员可删除训练记录' });
        }
        const force = urlObj.searchParams.get('force') === '1';
        if (row.status === 'running' && !force) {
          return sendJson(res, 400, { error: '请先停止正在运行的训练任务后再删除（或强制删除）' });
        }
        if (row.status === 'running') {
          // Instruct worker to immediately abort & discard weights (skips slow export/upload)
          workerHub.stopTrainingRun(row.id, { discard: true });
          workerHub._clearDisconnectedRunByRunId(row.id);
        }
        db.prepare('DELETE FROM training_runs WHERE id = ?').run(row.id);
        if (row.status === 'running') {
          workerHub.cleanupOrphanLocalArtifact(row.id);
        }
        if (row.dataset_file_path && fs.existsSync(row.dataset_file_path)) {
          try {
            fs.unlinkSync(row.dataset_file_path);
            if (fs.existsSync(`${row.dataset_file_path}.gz`)) {
              fs.unlinkSync(`${row.dataset_file_path}.gz`);
            }
          } catch {
            // ignore cleanup error
          }
        }
        workerHub.broadcastToAll('run_update', { runId: row.id, action: 'deleted' });
        if (row.status === 'running') {
          workerHub.dispatchQueue();
        }
        return sendJson(res, 200, { ok: true });
      }

      const runStopMatch = pathname.match(/^\/api\/runs\/([^/]+)\/stop$/);
      if (runStopMatch && method === 'POST') {
        const row = db.prepare('SELECT id, user_id, status FROM training_runs WHERE id = ?').get(runStopMatch[1]);
        if (!row) return sendJson(res, 404, { error: '训练任务不存在' });
        if (row.user_id !== user.id && user.role !== 'admin') {
          return sendJson(res, 403, { error: '仅任务发起人或管理员可停止该训练任务' });
        }
        if (row.status === 'stopped' || row.status === 'completed' || row.status === 'failed') {
          return sendJson(res, 200, { ok: true, status: row.status });
        }
        if (row.status === 'queued') {
          const now = Date.now();
          db.prepare("UPDATE training_runs SET status = 'stopped', finished_at = ?, eta_sec = 0 WHERE id = ?").run(
            now,
            row.id
          );
          workerHub.broadcastToAll('run_update', { runId: row.id, status: 'stopped', stopping: false, finishedAt: now });
          return sendJson(res, 200, { ok: true, status: 'stopped' });
        }
        const delivered = workerHub.stopTrainingRun(row.id, { discard: false });
        if (!delivered) {
          // Keep pendingStops entry intact so if the worker reconnects seconds later,
          // register immediately delivers train_stop instead of letting it finish and overwrite status.
          workerHub._clearDisconnectedRunByRunId(row.id);
          const now = Date.now();
          db.prepare("UPDATE training_runs SET status = 'stopped', finished_at = ?, eta_sec = 0 WHERE id = ?").run(
            now,
            row.id
          );
          workerHub._appendRunLog(
            row.id,
            '[Hub] 节点当前离线，已立即标记任务为已停止（节点重连后将自动补发停止指令）。'
          );
          workerHub.broadcastToAll('run_update', { runId: row.id, status: 'stopped', stopping: false, finishedAt: now });
          workerHub.dispatchQueue();
          return sendJson(res, 200, { ok: true, status: 'stopped' });
        }
        workerHub._appendRunLog(
          row.id,
          '[Hub] 已向训练节点发送停止指令，正在完成当前步并保存上传权重（如需立即释放 GPU 可强制删除跳过上传）…'
        );
        workerHub.broadcastToAll('run_update', { runId: row.id, status: 'running', stopping: true });
        return sendJson(res, 200, { ok: true, stopping: true });
      }

      const runRenameMatch = pathname.match(/^\/api\/runs\/([^/]+)\/name$/);
      if (runRenameMatch && method === 'PATCH') {
        if (user.role !== 'admin') {
          return sendJson(res, 403, { error: '仅管理员可更改训练任务名' });
        }
        const existing = db.prepare('SELECT * FROM training_runs WHERE id = ?').get(runRenameMatch[1]);
        if (!existing) return sendJson(res, 404, { error: '训练任务不存在' });

        const body = await readJsonBody(req);
        const nextName = String(body.name || '').trim().slice(0, 80);
        if (!nextName) return sendJson(res, 400, { error: '训练任务名不能为空' });

        const linkedAdapters = db
          .prepare('SELECT id FROM lora_adapters WHERE run_id = ?')
          .all(existing.id);

        if (nextName !== existing.name) {
          db.prepare('UPDATE training_runs SET name = ? WHERE id = ?').run(nextName, existing.id);
          if (linkedAdapters.length > 0) {
            db.prepare('UPDATE lora_adapters SET name = ? WHERE run_id = ?').run(nextName, existing.id);
            const syncResumeStmt = db.prepare(
              'UPDATE training_runs SET resume_adapter_name = ? WHERE resume_adapter_id = ?'
            );
            for (const ad of linkedAdapters) {
              syncResumeStmt.run(nextName, ad.id);
            }
          }
          workerHub._appendRunLog(
            existing.id,
            `[Admin] ${user.displayName} 将训练任务名修改为「${nextName}」（原名：${existing.name}）。`
          );
          workerHub.broadcastToAll('run_update', {
            runId: existing.id,
            action: 'renamed',
            name: nextName,
          });
        }

        const updatedRow = db
          .prepare(
            `SELECT r.*, u.display_name AS owner_name
             FROM training_runs r JOIN users u ON u.id = r.user_id
             WHERE r.id = ?`
          )
          .get(existing.id);
        return sendJson(res, 200, {
          ok: true,
          run: mapRunRow(updatedRow, user.id, buildQueuePositionMap()),
          adapterUpdated: linkedAdapters.length > 0,
        });
      }

      // ───────── Trained Models (Team Shared Read/Mount, Owner-Only Rename/Delete) ─────────
      const loraPatchMatch = pathname.match(/^\/api\/loras\/([^/]+)$/);
      if (loraPatchMatch && method === 'PATCH') {
        const body = await readJsonBody(req);
        const existing = db.prepare('SELECT * FROM lora_adapters WHERE id = ?').get(loraPatchMatch[1]);
        if (!existing) return sendJson(res, 404, { error: '模型权重不存在' });
        if (existing.user_id !== user.id) {
          return sendJson(res, 403, { error: '仅训练者本人可修改权重信息' });
        }

        db.prepare('UPDATE lora_adapters SET name = ?, notes = ? WHERE id = ?').run(
          body.name !== undefined ? String(body.name).trim() || existing.name : existing.name,
          body.notes !== undefined ? String(body.notes) : existing.notes,
          existing.id
        );
        return sendJson(res, 200, { ok: true });
      }

      if (loraPatchMatch && method === 'DELETE') {
        const existing = db.prepare('SELECT * FROM lora_adapters WHERE id = ?').get(loraPatchMatch[1]);
        if (!existing) return sendJson(res, 404, { error: '模型权重不存在' });
        if (existing.user_id !== user.id) {
          return sendJson(res, 403, { error: '仅训练者本人可删除该模型权重' });
        }
        db.prepare('DELETE FROM lora_adapters WHERE id = ?').run(existing.id);
        if (existing.storage_type === 'local') {
          const p = path.join(LORAS_DIR, `${existing.adapter_key}.tar.gz`);
          if (fs.existsSync(p)) fs.unlinkSync(p);
        }
        return sendJson(res, 200, { ok: true });
      }

      const loraMountMatch = pathname.match(/^\/api\/loras\/([^/]+)\/mount$/);
      if (loraMountMatch && method === 'POST') {
        const adapter = db.prepare('SELECT * FROM lora_adapters WHERE id = ?').get(loraMountMatch[1]);
        if (!adapter) return sendJson(res, 404, { error: '权重不存在' });
        const result = workerHub.mountLoraOnInferenceWorker(adapter);
        return sendJson(res, result.status || (result.ok ? 200 : 503), result);
      }

      // ───────── Admin Routes (Equal-Privilege Admins + Self/Last-Admin Guard) ─────────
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
            defaultBaseModel: DEFAULT_BASE_MODEL,
            storage: getPublicStorageSettings(),
            editorBrain: getPublicEditorBrainConfig(),
            embeddingApi: getPublicEmbeddingConfig(),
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

        if (pathname === '/api/admin/editor-api' && method === 'POST') {
          const body = await readJsonBody(req);
          if (body.baseUrl !== undefined) {
            setSetting('editor_api_base_url', String(body.baseUrl || '').trim() || 'https://api.deepseek.com/v1');
          }
          if (body.model !== undefined) {
            setSetting('editor_api_model', String(body.model || '').trim() || 'deepseek-chat');
          }
          if (body.clearApiKey) {
            setSetting('editor_api_key', '');
            setSetting('editor_api_enabled', '0');
          } else if (typeof body.apiKey === 'string' && body.apiKey.trim()) {
            setSetting('editor_api_key', body.apiKey.trim());
          }
          if (body.enabled !== undefined) {
            setSetting('editor_api_enabled', body.enabled ? '1' : '0');
          }
          return sendJson(res, 200, { ok: true, editorBrain: getPublicEditorBrainConfig() });
        }

        if (pathname === '/api/admin/embedding-api' && method === 'POST') {
          const body = await readJsonBody(req);
          if (body.baseUrl !== undefined) {
            setSetting('embedding_api_base_url', String(body.baseUrl || '').trim() || 'https://api.siliconflow.cn/v1');
          }
          if (body.model !== undefined) {
            setSetting('embedding_api_model', String(body.model || '').trim() || 'BAAI/bge-m3');
          }
          if (body.clearApiKey) {
            setSetting('embedding_api_key', '');
            setSetting('embedding_api_enabled', '0');
          } else if (typeof body.apiKey === 'string' && body.apiKey.trim()) {
            setSetting('embedding_api_key', body.apiKey.trim());
          }
          if (body.enabled !== undefined) {
            setSetting('embedding_api_enabled', body.enabled ? '1' : '0');
          }
          return sendJson(res, 200, { ok: true, embeddingApi: getPublicEmbeddingConfig() });
        }

        if (pathname === '/api/admin/embedding-api/test' && method === 'POST') {
          const body = await readJsonBody(req);
          const saved = getEmbeddingConfigForServer();
          const baseUrl = String(body.baseUrl || saved.baseUrl || 'https://api.siliconflow.cn/v1').trim();
          const model = String(body.model || saved.model || 'BAAI/bge-m3').trim();
          const apiKey =
            typeof body.apiKey === 'string' && body.apiKey.trim() ? body.apiKey.trim() : saved.apiKey;
          const t0 = Date.now();
          const resEmb = await fetch(`${baseUrl.replace(/\/+$/, '')}/embeddings`, {
            method: 'POST',
            headers: {
              'Content-Type': 'application/json',
              ...(apiKey ? { Authorization: `Bearer ${apiKey}` } : {}),
            },
            body: JSON.stringify({ model, input: ['测试中文长篇小说语义向量召回'] }),
          });
          const data = await resEmb.json().catch(() => ({}));
          if (!resEmb.ok || !Array.isArray(data?.data?.[0]?.embedding)) {
            return sendJson(res, 400, { error: data?.error?.message || `Embedding 接口测试失败 (HTTP ${resEmb.status})` });
          }
          return sendJson(res, 200, {
            ok: true,
            model,
            dims: data.data[0].embedding.length,
            latencyMs: Date.now() - t0,
          });
        }

        if (pathname === '/api/admin/editor-api/test' && method === 'POST') {
          const body = await readJsonBody(req);
          const saved = getEditorBrainConfigForServer();
          const baseUrl = String(body.baseUrl || saved.baseUrl || 'https://api.deepseek.com/v1').trim();
          const model = String(body.model || saved.model || 'deepseek-chat').trim();
          const apiKey =
            typeof body.apiKey === 'string' && body.apiKey.trim() ? body.apiKey.trim() : saved.apiKey;
          if (!apiKey) {
            return sendJson(res, 400, { error: '请先填写 API Key 再测试连通性' });
          }
          const t0 = Date.now();
          const reply = await callExternalOpenAi({
            baseUrl,
            apiKey,
            model,
            messages: [{ role: 'user', content: '请只回复 OK' }],
            temperature: 0,
            maxTokens: 16,
          });
          return sendJson(res, 200, {
            ok: true,
            model,
            latencyMs: Date.now() - t0,
            reply: reply.slice(0, 60),
          });
        }

        const memberRoleMatch = pathname.match(/^\/api\/admin\/members\/([^/]+)\/role$/);
        if (memberRoleMatch && method === 'PATCH') {
          const targetId = memberRoleMatch[1];
          const body = await readJsonBody(req);
          const nextRole = String(body.role || '').trim();
          if (!['admin', 'collaborator'].includes(nextRole)) {
            return sendJson(res, 400, { error: '角色只能是 admin 或 collaborator' });
          }

          const target = db.prepare('SELECT id, username, display_name, role FROM users WHERE id = ?').get(targetId);
          if (!target) {
            return sendJson(res, 404, { error: '目标成员不存在' });
          }
          if (target.id === user.id && nextRole !== 'admin') {
            return sendJson(res, 400, { error: '不能取消自己的管理员权限，请由其他管理员操作' });
          }
          if (target.role === 'admin' && nextRole === 'collaborator') {
            const adminCountRow = db.prepare("SELECT COUNT(*) AS cnt FROM users WHERE role = 'admin'").get();
            if (Number(adminCountRow?.cnt || 0) <= 1) {
              return sendJson(res, 400, { error: '系统至少需要保留一位管理员，不能降级最后一位管理员' });
            }
          }

          db.prepare('UPDATE users SET role = ? WHERE id = ?').run(nextRole, target.id);
          return sendJson(res, 200, {
            ok: true,
            member: {
              id: target.id,
              username: target.username,
              displayName: target.display_name,
              role: nextRole,
            },
          });
        }

        if (pathname === '/api/admin/invites' && method === 'POST') {
          const code = createInviteCode(user.id);
          return sendJson(res, 200, { code });
        }

        if (pathname === '/api/admin/storage' && method === 'POST') {
          const body = await readJsonBody(req);
          if (['hf', 's3', 'shared_fs', 'local'].includes(body.storageMode)) {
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
          if (typeof body.sharedFsDir === 'string') {
            setSetting('shared_fs_dir', body.sharedFsDir.trim());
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
  console.log(`[Edda] Default base model: ${DEFAULT_BASE_MODEL}`);
  console.log(`[Edda] Worker WebSocket endpoint: ws://${HOST}:${PORT}/ws/worker`);
});
