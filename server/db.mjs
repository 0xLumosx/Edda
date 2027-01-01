import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { DatabaseSync } from 'node:sqlite';

const DEFAULT_DATA_DIR = path.resolve(process.cwd(), 'data');

export const DEFAULT_BASE_MODEL = (process.env.EDDA_DEFAULT_BASE_MODEL || 'Qwen/Qwen3-14B').trim();
export const DATA_DIR = path.resolve(process.env.EDDA_DATA_DIR || DEFAULT_DATA_DIR);
export const DATASETS_DIR = path.join(DATA_DIR, 'datasets');
export const LORAS_DIR = path.join(DATA_DIR, 'loras');
export const DB_PATH = path.join(DATA_DIR, 'edda.db');

fs.mkdirSync(DATASETS_DIR, { recursive: true });
fs.mkdirSync(LORAS_DIR, { recursive: true });

export const db = new DatabaseSync(DB_PATH);
db.exec('PRAGMA journal_mode = WAL;');
db.exec('PRAGMA foreign_keys = ON;');

db.exec(`
CREATE TABLE IF NOT EXISTS users (
  id TEXT PRIMARY KEY,
  username TEXT UNIQUE NOT NULL,
  display_name TEXT NOT NULL,
  password_hash TEXT NOT NULL,
  role TEXT NOT NULL DEFAULT 'collaborator',
  created_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS sessions (
  token TEXT PRIMARY KEY,
  user_id TEXT NOT NULL,
  expires_at INTEGER NOT NULL,
  created_at INTEGER NOT NULL,
  FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS invite_codes (
  code TEXT PRIMARY KEY,
  created_by TEXT NOT NULL,
  used_by TEXT,
  used_at INTEGER,
  created_at INTEGER NOT NULL,
  FOREIGN KEY (created_by) REFERENCES users(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS settings (
  key TEXT PRIMARY KEY,
  value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS datasets (
  id TEXT PRIMARY KEY,
  user_id TEXT NOT NULL,
  name TEXT NOT NULL,
  filename TEXT NOT NULL,
  format TEXT NOT NULL,
  file_path TEXT NOT NULL,
  sample_count INTEGER NOT NULL,
  total_chars INTEGER NOT NULL,
  avg_chars INTEGER NOT NULL,
  preview_json TEXT NOT NULL,
  tags_json TEXT NOT NULL DEFAULT '[]',
  created_at INTEGER NOT NULL,
  FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS training_runs (
  id TEXT PRIMARY KEY,
  user_id TEXT NOT NULL,
  dataset_id TEXT,
  dataset_name TEXT NOT NULL,
  name TEXT NOT NULL,
  base_model TEXT NOT NULL,
  train_method TEXT NOT NULL DEFAULT 'sft_lora',
  worker_id TEXT,
  worker_gpu TEXT,
  status TEXT NOT NULL DEFAULT 'queued',
  config_json TEXT NOT NULL,
  current_step INTEGER NOT NULL DEFAULT 0,
  total_steps INTEGER NOT NULL DEFAULT 0,
  current_epoch REAL NOT NULL DEFAULT 0,
  latest_loss REAL,
  eval_loss REAL,
  latest_lr REAL,
  eta_sec INTEGER,
  error_msg TEXT,
  started_at INTEGER,
  finished_at INTEGER,
  created_at INTEGER NOT NULL,
  FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS training_metrics (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  run_id TEXT NOT NULL,
  step INTEGER NOT NULL,
  epoch REAL,
  train_loss REAL,
  eval_loss REAL,
  lr REAL,
  grad_norm REAL,
  created_at INTEGER NOT NULL,
  FOREIGN KEY (run_id) REFERENCES training_runs(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS training_samples (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  run_id TEXT NOT NULL,
  step INTEGER NOT NULL,
  prompt TEXT NOT NULL,
  output TEXT NOT NULL,
  created_at INTEGER NOT NULL,
  FOREIGN KEY (run_id) REFERENCES training_runs(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS training_logs (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  run_id TEXT NOT NULL,
  line TEXT NOT NULL,
  created_at INTEGER NOT NULL,
  FOREIGN KEY (run_id) REFERENCES training_runs(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS lora_adapters (
  id TEXT PRIMARY KEY,
  user_id TEXT NOT NULL,
  run_id TEXT,
  name TEXT NOT NULL,
  adapter_key TEXT UNIQUE NOT NULL,
  base_model TEXT NOT NULL,
  artifact_type TEXT NOT NULL DEFAULT 'lora',
  train_method TEXT NOT NULL DEFAULT 'sft_lora',
  storage_type TEXT NOT NULL DEFAULT 'local',
  storage_uri TEXT NOT NULL,
  is_shared INTEGER NOT NULL DEFAULT 1,
  notes TEXT NOT NULL DEFAULT '',
  final_loss REAL,
  size_mb REAL,
  created_at INTEGER NOT NULL,
  FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS novels (
  id TEXT PRIMARY KEY,
  user_id TEXT NOT NULL,
  title TEXT NOT NULL,
  theme TEXT NOT NULL DEFAULT '',
  world_setting TEXT NOT NULL DEFAULT '',
  characters TEXT NOT NULL DEFAULT '',
  character_cards_json TEXT NOT NULL DEFAULT '[]',
  recap TEXT NOT NULL DEFAULT '',
  inject_into_prompt INTEGER NOT NULL DEFAULT 1,
  updated_at INTEGER NOT NULL,
  FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS chapters (
  id TEXT PRIMARY KEY,
  novel_id TEXT NOT NULL,
  user_id TEXT NOT NULL,
  number INTEGER NOT NULL,
  title TEXT NOT NULL,
  prompt TEXT NOT NULL DEFAULT '',
  content TEXT NOT NULL DEFAULT '',
  summary TEXT NOT NULL DEFAULT '',
  foreshadowing TEXT NOT NULL DEFAULT '',
  thinking TEXT NOT NULL DEFAULT '',
  model_id TEXT NOT NULL DEFAULT 'Qwen/Qwen3-14B',
  model_label TEXT NOT NULL DEFAULT 'Edda Base',
  style_id TEXT NOT NULL DEFAULT '',
  style_label TEXT NOT NULL DEFAULT '',
  target_words INTEGER NOT NULL DEFAULT 2000,
  thinking_enabled INTEGER NOT NULL DEFAULT 1,
  tokens_per_sec REAL,
  duration_sec REAL,
  snapshots_json TEXT NOT NULL DEFAULT '[]',
  content_version INTEGER NOT NULL DEFAULT 1,
  updated_at INTEGER NOT NULL,
  FOREIGN KEY (novel_id) REFERENCES novels(id) ON DELETE CASCADE,
  FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS novel_canon_rules (
  id TEXT PRIMARY KEY,
  novel_id TEXT NOT NULL,
  user_id TEXT NOT NULL,
  category TEXT NOT NULL DEFAULT 'physics',
  title TEXT NOT NULL,
  content TEXT NOT NULL,
  keywords TEXT NOT NULL DEFAULT '',
  is_locked INTEGER NOT NULL DEFAULT 1,
  priority INTEGER NOT NULL DEFAULT 5,
  updated_at INTEGER NOT NULL,
  FOREIGN KEY (novel_id) REFERENCES novels(id) ON DELETE CASCADE,
  FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS novel_arcs (
  id TEXT PRIMARY KEY,
  novel_id TEXT NOT NULL,
  user_id TEXT NOT NULL,
  arc_number INTEGER NOT NULL,
  title TEXT NOT NULL DEFAULT '',
  start_chapter INTEGER NOT NULL DEFAULT 1,
  end_chapter INTEGER NOT NULL DEFAULT 5,
  goal TEXT NOT NULL DEFAULT '',
  summary TEXT NOT NULL DEFAULT '',
  status TEXT NOT NULL DEFAULT 'planned',
  updated_at INTEGER NOT NULL,
  FOREIGN KEY (novel_id) REFERENCES novels(id) ON DELETE CASCADE,
  FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS novel_epistemic_facts (
  id TEXT PRIMARY KEY,
  novel_id TEXT NOT NULL,
  user_id TEXT NOT NULL,
  fact_key TEXT NOT NULL,
  fact_summary TEXT NOT NULL,
  introduced_chapter INTEGER NOT NULL DEFAULT 1,
  known_by_json TEXT NOT NULL DEFAULT '[]',
  unknown_by_json TEXT NOT NULL DEFAULT '[]',
  learned_events_json TEXT NOT NULL DEFAULT '[]',
  status TEXT NOT NULL DEFAULT 'active',
  updated_at INTEGER NOT NULL,
  FOREIGN KEY (novel_id) REFERENCES novels(id) ON DELETE CASCADE,
  FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS novel_timeline_events (
  id TEXT PRIMARY KEY,
  novel_id TEXT NOT NULL,
  user_id TEXT NOT NULL,
  chapter_id TEXT NOT NULL DEFAULT '',
  chapter_number INTEGER NOT NULL,
  story_time TEXT NOT NULL DEFAULT '',
  location TEXT NOT NULL DEFAULT '',
  summary TEXT NOT NULL,
  involved_chars_json TEXT NOT NULL DEFAULT '[]',
  key_items_json TEXT NOT NULL DEFAULT '[]',
  source TEXT NOT NULL DEFAULT 'auto',
  created_at INTEGER NOT NULL,
  FOREIGN KEY (novel_id) REFERENCES novels(id) ON DELETE CASCADE,
  FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS novel_memory_chunks (
  id TEXT PRIMARY KEY,
  novel_id TEXT NOT NULL,
  user_id TEXT NOT NULL,
  chapter_id TEXT NOT NULL,
  chapter_number INTEGER NOT NULL,
  chapter_title TEXT NOT NULL DEFAULT '',
  chunk_index INTEGER NOT NULL,
  content TEXT NOT NULL,
  entities_json TEXT NOT NULL DEFAULT '[]',
  embedding_json TEXT NOT NULL DEFAULT '',
  content_hash TEXT NOT NULL,
  chunk_version INTEGER NOT NULL DEFAULT 2,
  embedding_model TEXT NOT NULL DEFAULT '',
  content_version INTEGER NOT NULL DEFAULT 1,
  updated_at INTEGER NOT NULL,
  FOREIGN KEY (novel_id) REFERENCES novels(id) ON DELETE CASCADE,
  FOREIGN KEY (chapter_id) REFERENCES chapters(id) ON DELETE CASCADE,
  FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS plot_artifacts (
  id TEXT PRIMARY KEY,
  source_id TEXT NOT NULL,
  source_index INTEGER NOT NULL,
  prose_hash TEXT NOT NULL,
  kind TEXT NOT NULL,
  version INTEGER NOT NULL,
  payload TEXT NOT NULL,
  created_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_plot_source ON plot_artifacts(source_id, prose_hash, kind, created_at DESC);
CREATE TABLE IF NOT EXISTS sft_token_counts (
  cache_key TEXT PRIMARY KEY,
  counts TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS book_jobs (
  id TEXT PRIMARY KEY,
  user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  data TEXT NOT NULL,
  updated_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_book_jobs_owner ON book_jobs(user_id, updated_at DESC);
CREATE TABLE IF NOT EXISTS proof_editions (
  revision TEXT PRIMARY KEY,
  source_id TEXT NOT NULL,
  original_sft TEXT,
  cpt_id TEXT UNIQUE NOT NULL,
  sft_id TEXT UNIQUE,
  training_id TEXT UNIQUE,
  clean_cpt_id TEXT UNIQUE,
  report TEXT NOT NULL,
  created_at INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS plot_imports (
  dataset_id TEXT PRIMARY KEY,
  revision TEXT NOT NULL,
  summary_json TEXT NOT NULL,
  entries_json TEXT NOT NULL,
  updated_at INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_datasets_user ON datasets(user_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_datasets_created ON datasets(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_runs_user ON training_runs(user_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_runs_created ON training_runs(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_metrics_run ON training_metrics(run_id, step ASC);
CREATE INDEX IF NOT EXISTS idx_samples_run ON training_samples(run_id, step ASC);
CREATE INDEX IF NOT EXISTS idx_logs_run ON training_logs(run_id, id ASC);
CREATE INDEX IF NOT EXISTS idx_loras_vis ON lora_adapters(user_id, is_shared);
CREATE INDEX IF NOT EXISTS idx_chapters_novel ON chapters(novel_id, number ASC);
CREATE INDEX IF NOT EXISTS idx_canon_novel ON novel_canon_rules(novel_id, priority DESC);
CREATE INDEX IF NOT EXISTS idx_arcs_novel ON novel_arcs(novel_id, arc_number ASC);
CREATE INDEX IF NOT EXISTS idx_epistemic_novel ON novel_epistemic_facts(novel_id, introduced_chapter ASC);
CREATE INDEX IF NOT EXISTS idx_timeline_novel ON novel_timeline_events(novel_id, chapter_number ASC, created_at ASC);
CREATE INDEX IF NOT EXISTS idx_memchunks_novel ON novel_memory_chunks(novel_id, chapter_number ASC, chunk_index ASC);
`);

function ensureColumn(table, column, definition) {
  const cols = db.prepare(`PRAGMA table_info(${table})`).all();
  if (!cols.some((c) => c.name === column)) {
    db.exec(`ALTER TABLE ${table} ADD COLUMN ${column} ${definition}`);
  }
}

// Idempotent incremental migrations for existing SQLite databases
ensureColumn('training_samples', 'variant', "TEXT NOT NULL DEFAULT ''");
ensureColumn('datasets', 'tags_json', "TEXT NOT NULL DEFAULT '[]'");
ensureColumn('novels', 'theme', "TEXT NOT NULL DEFAULT ''");
ensureColumn('novels', 'character_cards_json', "TEXT NOT NULL DEFAULT '[]'");
ensureColumn('novels', 'roadmap_json', "TEXT NOT NULL DEFAULT '[]'");
ensureColumn('novels', 'foreshadowing_json', "TEXT NOT NULL DEFAULT '[]'");
ensureColumn('novels', 'auto_archive', 'INTEGER NOT NULL DEFAULT 1');
ensureColumn('novels', 'auto_critic', 'INTEGER NOT NULL DEFAULT 0');
ensureColumn('novels', 'work_mode', "TEXT NOT NULL DEFAULT 'long'");
ensureColumn('chapters', 'summary', "TEXT NOT NULL DEFAULT ''");
ensureColumn('chapters', 'foreshadowing', "TEXT NOT NULL DEFAULT ''");
ensureColumn('chapters', 'archived_content_len', 'INTEGER NOT NULL DEFAULT 0');
ensureColumn('chapters', 'content_version', 'INTEGER NOT NULL DEFAULT 1');
ensureColumn('chapters', 'archive_state', "TEXT NOT NULL DEFAULT 'ready'");
ensureColumn('chapters', 'archived_version', 'INTEGER NOT NULL DEFAULT 0');
ensureColumn('novel_epistemic_facts', 'summary_history_json', "TEXT NOT NULL DEFAULT '[]'");
ensureColumn('novel_epistemic_facts', 'learned_events_json', "TEXT NOT NULL DEFAULT '[]'");
ensureColumn('novel_timeline_events', 'chapter_id', "TEXT NOT NULL DEFAULT ''");
ensureColumn('novel_timeline_events', 'source', "TEXT NOT NULL DEFAULT 'auto'");
ensureColumn('novel_memory_chunks', 'chunk_version', 'INTEGER NOT NULL DEFAULT 2');
ensureColumn('novel_memory_chunks', 'embedding_model', "TEXT NOT NULL DEFAULT ''");
ensureColumn('novel_memory_chunks', 'content_version', 'INTEGER NOT NULL DEFAULT 1');
ensureColumn('training_runs', 'train_method', "TEXT NOT NULL DEFAULT 'sft_lora'");
ensureColumn('training_runs', 'dataset_file_path', "TEXT NOT NULL DEFAULT ''");
ensureColumn('training_runs', 'dataset_format', "TEXT NOT NULL DEFAULT ''");
ensureColumn('training_runs', 'resume_adapter_id', "TEXT NOT NULL DEFAULT ''");
ensureColumn('training_runs', 'resume_adapter_name', "TEXT NOT NULL DEFAULT ''");
ensureColumn('training_runs', 'queue_order', 'INTEGER NOT NULL DEFAULT 0');
ensureColumn('lora_adapters', 'artifact_type', "TEXT NOT NULL DEFAULT 'lora'");
ensureColumn('lora_adapters', 'train_method', "TEXT NOT NULL DEFAULT 'sft_lora'");

export function getSetting(key, fallback = '') {
  const row = db.prepare('SELECT value FROM settings WHERE key = ?').get(key);
  return row ? row.value : fallback;
}

export function setSetting(key, value) {
  db.prepare(
    'INSERT INTO settings (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value'
  ).run(key, String(value ?? ''));
}

// Bootstrap persistent worker token and storage defaults
if (!getSetting('worker_token')) {
  const envToken = process.env.EDDA_WORKER_TOKEN?.trim();
  setSetting('worker_token', envToken || `edda_wk_${crypto.randomBytes(18).toString('hex')}`);
}
if (!getSetting('storage_mode')) {
  setSetting('storage_mode', process.env.EDDA_STORAGE_MODE || 'hf');
}
if (!getSetting('hf_repo_id') && process.env.EDDA_HF_REPO_ID) {
  setSetting('hf_repo_id', process.env.EDDA_HF_REPO_ID);
}
if (!getSetting('hf_token') && process.env.EDDA_HF_TOKEN) {
  setSetting('hf_token', process.env.EDDA_HF_TOKEN);
}
if (!getSetting('s3_endpoint') && process.env.EDDA_S3_ENDPOINT) {
  setSetting('s3_endpoint', process.env.EDDA_S3_ENDPOINT);
}
if (!getSetting('s3_bucket') && process.env.EDDA_S3_BUCKET) {
  setSetting('s3_bucket', process.env.EDDA_S3_BUCKET);
}
if (!getSetting('s3_access_key') && process.env.EDDA_S3_ACCESS_KEY) {
  setSetting('s3_access_key', process.env.EDDA_S3_ACCESS_KEY);
}
if (!getSetting('s3_secret_key') && process.env.EDDA_S3_SECRET_KEY) {
  setSetting('s3_secret_key', process.env.EDDA_S3_SECRET_KEY);
}
if (!getSetting('shared_fs_dir') && process.env.EDDA_SHARED_FS_DIR) {
  setSetting('shared_fs_dir', process.env.EDDA_SHARED_FS_DIR);
}
if (!getSetting('editor_api_base_url')) {
  setSetting('editor_api_base_url', process.env.EDDA_EDITOR_API_BASE_URL || 'https://api.deepseek.com/v1');
}
if (!getSetting('editor_api_model')) {
  setSetting('editor_api_model', process.env.EDDA_EDITOR_API_MODEL || 'deepseek-chat');
}
if (!getSetting('queue_paused')) {
  setSetting('queue_paused', '0');
}
if (!getSetting('editor_api_key') && process.env.EDDA_EDITOR_API_KEY) {
  setSetting('editor_api_key', process.env.EDDA_EDITOR_API_KEY);
  if (!getSetting('editor_api_enabled')) setSetting('editor_api_enabled', '1');
}
if (!getSetting('embedding_api_base_url')) {
  setSetting('embedding_api_base_url', process.env.EDDA_EMBEDDING_API_BASE_URL || 'https://api.siliconflow.cn/v1');
}
if (!getSetting('embedding_api_model')) {
  setSetting('embedding_api_model', process.env.EDDA_EMBEDDING_API_MODEL || 'BAAI/bge-m3');
}
if (!getSetting('embedding_api_key') && process.env.EDDA_EMBEDDING_API_KEY) {
  setSetting('embedding_api_key', process.env.EDDA_EMBEDDING_API_KEY);
  if (!getSetting('embedding_api_enabled')) setSetting('embedding_api_enabled', '1');
}

// Import workers and offline corpus builders share this module with the control plane.
// They must not mark live training jobs as interrupted.
export function recoverInterruptedRuns() {
  db.prepare(
    "UPDATE training_runs SET status = 'failed', error_msg = 'Server restarted before training completed', finished_at = ? WHERE status = 'running'"
  ).run(Date.now());
}

export function getEditorBrainConfigForServer() {
  const enabled = getSetting('editor_api_enabled', '0') === '1';
  const baseUrl = getSetting('editor_api_base_url', 'https://api.deepseek.com/v1').trim();
  const model = getSetting('editor_api_model', 'deepseek-chat').trim();
  const apiKey = getSetting('editor_api_key', '').trim();
  const ready = Boolean(enabled && baseUrl && model && apiKey);
  return { enabled, baseUrl, model, apiKey, ready };
}

export function getPublicEditorBrainConfig() {
  const cfg = getEditorBrainConfigForServer();
  let keyPreview = '';
  if (cfg.apiKey) {
    keyPreview =
      cfg.apiKey.length >= 10
        ? `${cfg.apiKey.slice(0, 5)}…${cfg.apiKey.slice(-4)}`
        : `${cfg.apiKey.slice(0, 2)}…`;
  }
  return {
    enabled: cfg.enabled,
    baseUrl: cfg.baseUrl,
    model: cfg.model,
    hasApiKey: Boolean(cfg.apiKey),
    keyPreview,
    ready: cfg.ready,
  };
}

export function getEmbeddingConfigForServer() {
  const enabled = getSetting('embedding_api_enabled', '0') === '1';
  const baseUrl = getSetting('embedding_api_base_url', 'https://api.siliconflow.cn/v1').trim();
  const model = getSetting('embedding_api_model', 'BAAI/bge-m3').trim();
  const apiKey = getSetting('embedding_api_key', '').trim();
  // Local endpoints like Ollama may not require an API key
  const isLocal = /^https?:\/\/(?:127\.0\.0\.1|localhost)(?::\d+)?/i.test(baseUrl);
  const ready = Boolean(enabled && baseUrl && model && (apiKey || isLocal));
  return { enabled, baseUrl, model, apiKey, ready };
}

export function getPublicEmbeddingConfig() {
  const cfg = getEmbeddingConfigForServer();
  let keyPreview = '';
  if (cfg.apiKey) {
    keyPreview =
      cfg.apiKey.length >= 10
        ? `${cfg.apiKey.slice(0, 5)}…${cfg.apiKey.slice(-4)}`
        : `${cfg.apiKey.slice(0, 2)}…`;
  }
  return {
    enabled: cfg.enabled,
    baseUrl: cfg.baseUrl,
    model: cfg.model,
    hasApiKey: Boolean(cfg.apiKey),
    keyPreview,
    ready: cfg.ready,
  };
}

export function getStorageConfigForWorker() {
  const mode = getSetting('storage_mode', 'hf');
  const hfToken = getSetting('hf_token', '');
  const hfRepoId = getSetting('hf_repo_id', '');
  const s3Endpoint = getSetting('s3_endpoint', '');
  const s3Bucket = getSetting('s3_bucket', '');
  const s3AccessKey = getSetting('s3_access_key', '');
  const s3SecretKey = getSetting('s3_secret_key', '');
  const sharedFsDir = getSetting('shared_fs_dir', '');

  if (mode === 'hf' && hfToken && hfRepoId) {
    return { mode: 'hf', hfToken, hfRepoId };
  }
  if (mode === 's3' && s3Endpoint && s3Bucket && s3AccessKey && s3SecretKey) {
    return { mode: 's3', s3Endpoint, s3Bucket, s3AccessKey, s3SecretKey };
  }
  if (mode === 'shared_fs' && sharedFsDir) {
    return { mode: 'shared_fs', sharedFsDir };
  }
  return { mode: 'local' };
}

export function getPublicStorageSettings() {
  return {
    storageMode: getSetting('storage_mode', 'hf'),
    hfRepoId: getSetting('hf_repo_id', ''),
    hasHfToken: Boolean(getSetting('hf_token', '')),
    s3Endpoint: getSetting('s3_endpoint', ''),
    s3Bucket: getSetting('s3_bucket', ''),
    hasS3Keys: Boolean(getSetting('s3_access_key', '') && getSetting('s3_secret_key', '')),
    sharedFsDir: getSetting('shared_fs_dir', ''),
  };
}

export function createNovelForUser(
  userId,
  {
    title = '',
    workMode = 'long',
    theme = '',
    worldSetting = '',
    modelId = DEFAULT_BASE_MODEL,
    modelLabel = 'Edda Base',
    styleId = '',
    styleLabel = '',
    targetWords = 2000,
  } = {}
) {
  const mode = workMode === 'short' ? 'short' : 'long';
  const existingCount = Number(
    db.prepare('SELECT COUNT(*) AS cnt FROM novels WHERE user_id = ?').get(userId)?.cnt || 0
  );
  const cleanTitle =
    String(title || '').trim() ||
    (mode === 'short'
      ? `短篇新稿 ${existingCount + 1}`
      : existingCount === 0
        ? '未命名长篇'
        : `新文稿 ${existingCount + 1}`);
  const novelId = `nov_${crypto.randomBytes(6).toString('hex')}`;
  const now = Date.now();
  db.prepare(
    `INSERT INTO novels
     (id, user_id, title, work_mode, theme, world_setting, characters, character_cards_json, recap, auto_archive, inject_into_prompt, updated_at)
     VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?)`
  ).run(
    novelId,
    userId,
    cleanTitle,
    mode,
    String(theme || ''),
    String(worldSetting || ''),
    '',
    '[]',
    '',
    mode === 'short' ? 0 : 1,
    now
  );

  const chapId = `chap_${crypto.randomBytes(6).toString('hex')}`;
  db.prepare(
    `INSERT INTO chapters
     (id, novel_id, user_id, number, title, model_id, model_label, style_id, style_label, target_words, thinking_enabled, updated_at)
     VALUES (?, ?, ?, 1, ?, ?, ?, ?, ?, ?, 1, ?)`
  ).run(
    chapId,
    novelId,
    userId,
    mode === 'short' ? cleanTitle : '第1章',
    String(modelId || DEFAULT_BASE_MODEL),
    String(modelLabel || 'Edda Base'),
    String(styleId || ''),
    String(styleLabel || ''),
    Number(targetWords || 2000),
    now
  );

  const novel = db.prepare('SELECT * FROM novels WHERE id = ?').get(novelId);
  const chapters = db
    .prepare('SELECT * FROM chapters WHERE novel_id = ? AND user_id = ? ORDER BY number ASC')
    .all(novelId, userId);
  return { novel, chapters };
}

export function listNovelsForUser(userId) {
  const rows = db
    .prepare(
      `SELECT n.id, n.title, n.work_mode, n.updated_at,
              COUNT(c.id) AS chapter_count,
              COALESCE(SUM(LENGTH(REPLACE(REPLACE(REPLACE(COALESCE(c.content, ''), ' ', ''), char(10), ''), char(13), ''))), 0) AS total_chars
       FROM novels n
       LEFT JOIN chapters c ON c.novel_id = n.id AND c.user_id = n.user_id
       WHERE n.user_id = ?
       GROUP BY n.id
       ORDER BY n.updated_at DESC`
    )
    .all(userId);
  const latestChapters = db
    .prepare(
      `SELECT c.novel_id, c.model_id, c.model_label, a.base_model
       FROM chapters c
       LEFT JOIN lora_adapters a ON a.adapter_key = c.model_id
       WHERE c.user_id = ? AND LENGTH(TRIM(COALESCE(c.content, ''))) > 0
       ORDER BY c.updated_at DESC`
    )
    .all(userId);
  const latestByNovel = new Map();
  for (const ch of latestChapters) {
    if (!latestByNovel.has(ch.novel_id)) {
      latestByNovel.set(ch.novel_id, ch);
    }
  }
  return rows.map((r) => {
    const latest = latestByNovel.get(r.id);
    return {
      id: r.id,
      title: r.title || '未命名长篇',
      workMode: r.work_mode === 'short' ? 'short' : 'long',
      chapterCount: Number(r.chapter_count || 0),
      totalChars: Number(r.total_chars || 0),
      modelId: latest?.model_id || '',
      modelLabel: latest?.model_label || '',
      baseModel: latest?.base_model || '',
      updatedAt: Number(r.updated_at || 0),
    };
  });
}

export function ensureDefaultNovelForUser(userId, preferredNovelId = null) {
  let novel = null;
  if (preferredNovelId) {
    novel = db
      .prepare('SELECT * FROM novels WHERE id = ? AND user_id = ?')
      .get(preferredNovelId, userId);
  }
  if (!novel) {
    novel = db
      .prepare('SELECT * FROM novels WHERE user_id = ? ORDER BY updated_at DESC LIMIT 1')
      .get(userId);
  }
  if (!novel) {
    return createNovelForUser(userId);
  }
  let chapters = db
    .prepare('SELECT * FROM chapters WHERE novel_id = ? AND user_id = ? ORDER BY number ASC')
    .all(novel.id, userId);
  if (chapters.length === 0) {
    const chapId = `chap_${crypto.randomBytes(6).toString('hex')}`;
    const now = Date.now();
    db.prepare(
      `INSERT INTO chapters
       (id, novel_id, user_id, number, title, model_id, model_label, style_id, style_label, target_words, thinking_enabled, updated_at)
       VALUES (?, ?, ?, 1, ?, ?, ?, ?, ?, 2000, 1, ?)`
    ).run(chapId, novel.id, userId, '第1章', DEFAULT_BASE_MODEL, 'Edda Base', '', '', now);
    chapters = db
      .prepare('SELECT * FROM chapters WHERE novel_id = ? AND user_id = ? ORDER BY number ASC')
      .all(novel.id, userId);
  }
  return { novel, chapters };
}
