export type ThemeMode = 'light' | 'dark';
export type NavTab = 'write' | 'datasets' | 'train' | 'monitor' | 'nodes';

export interface AuthUser {
  id: string;
  username: string;
  displayName: string;
  role: 'admin' | 'collaborator';
}

export interface TelemetryPoint {
  ts: number;
  gpuUtil: number;
  vramUsedMb: number;
  vramTotalMb: number;
  tempC: number | null;
  powerW: number | null;
}

export interface GpuWorker {
  id: string;
  name: string;
  role: 'both' | 'train' | 'infer';
  gpuName: string;
  vramTotalMb: number;
  computeCap: string;
  baseModel: string;
  precision: string;
  status: string; // idle | loading_model | inferring | training | error
  loadedLoras: string[];
  busyByOther: boolean;
  activeRunId: string | null;
  connectedAt: number;
  lastSeenAt: number;
  latestTelemetry: TelemetryPoint | null;
  telemetryHistory: TelemetryPoint[];
}

export interface LoraAdapter {
  id: string;
  runId: string | null;
  name: string;
  adapterKey: string;
  baseModel: string;
  storageType: string;
  storageUri: string;
  isShared: boolean;
  isOwner: boolean;
  ownerName: string;
  notes: string;
  finalLoss: number | null;
  sizeMb: number | null;
  mounted: boolean;
  createdAt: number;
}

export interface ModelsResponse {
  connected: boolean;
  anyWorkerConnected: boolean;
  activeWorker: {
    id: string;
    name: string;
    gpuName: string;
    status: string;
    baseModel: string;
    precision: string;
  } | null;
  baseModel: string;
  adapters: LoraAdapter[];
}

export interface NovelWorkspace {
  id: string;
  title: string;
  worldSetting: string;
  characters: string;
  recap: string;
  injectIntoPrompt: boolean;
  updatedAt: number;
}

export interface DraftSnapshot {
  id: string;
  createdAt: number;
  modelId: string;
  modelLabel: string;
  styleLabel: string;
  prompt: string;
  content: string;
  thinking: string;
  thinkingEnabled: boolean;
  charCount: number;
  tokensPerSec: number | null;
  durationSec: number | null;
}

export interface Chapter {
  id: string;
  novelId?: string;
  number: number;
  title: string;
  prompt: string;
  content: string;
  thinking: string;
  modelId: string;
  modelLabel: string;
  styleId: string;
  styleLabel: string;
  targetWords: number;
  thinkingEnabled: boolean;
  updatedAt: number;
  tokensPerSec: number | null;
  durationSec: number | null;
  snapshots: DraftSnapshot[];
}

export interface WritingParams {
  styleId: string;
  customStyle: string;
  targetWords: number;
  enableThinking: boolean;
  temperature: number;
  topP: number;
  repetitionPenalty: number;
  includePrevEnding: boolean;
}

export interface StylePreset {
  id: string;
  label: string;
  shortDesc: string;
  instruction: string;
}

export interface SamplePrompt {
  id: string;
  genre: string;
  chapterTitle: string;
  worldSetting: string;
  characters: string;
  recap: string;
  prompt: string;
  styleId: string;
}

export interface DatasetItem {
  id: string;
  name: string;
  filename: string;
  format: 'alpaca' | 'sharegpt' | 'messages' | 'text_cpt' | string;
  sampleCount: number;
  totalChars: number;
  avgChars: number;
  preview: Array<Record<string, unknown>>;
  createdAt: number;
}

export interface TrainingConfig {
  trainMode: 'auto' | 'sft' | 'cpt';
  precision: '4bit' | 'bf16' | 'fp16';
  loraR: number;
  loraAlpha: number;
  loraDropout: number;
  targetModules: string;
  useRslora: boolean;
  useDora: boolean;
  epochs: number;
  maxSteps: number;
  batchSize: number;
  gradAccum: number;
  cutoffLen: number;
  learningRate: number;
  lrScheduler: 'cosine' | 'linear' | 'constant_with_warmup';
  warmupRatio: number;
  weightDecay: number;
  optim: 'paged_adamw_8bit' | 'adamw_torch' | 'adafactor';
  seed: number;
  gradientCheckpoint: boolean;
  packing: boolean;
  qwen3Thinking: boolean;
  valSize: number;
  evalSteps: number;
  saveSteps: number;
  loggingSteps: number;
  samplePrompt: string;
  sampleSteps: number;
}

export interface TrainingRun {
  id: string;
  datasetId: string | null;
  datasetName: string;
  name: string;
  baseModel: string;
  workerId: string | null;
  workerGpu: string | null;
  status: 'queued' | 'running' | 'completed' | 'stopped' | 'failed';
  config: Partial<TrainingConfig>;
  currentStep: number;
  totalSteps: number;
  currentEpoch: number;
  latestLoss: number | null;
  evalLoss: number | null;
  latestLr: number | null;
  etaSec: number | null;
  errorMsg: string | null;
  startedAt: number | null;
  finishedAt: number | null;
  createdAt: number;
}

export interface TrainingMetric {
  step: number;
  epoch: number | null;
  trainLoss: number | null;
  evalLoss: number | null;
  lr: number | null;
  gradNorm: number | null;
  ts: number;
}

export interface TrainingSample {
  step: number;
  prompt: string;
  output: string;
  ts: number;
}

export interface TrainingLog {
  line: string;
  ts: number;
}

export interface RunDetailResponse {
  run: TrainingRun;
  metrics: TrainingMetric[];
  samples: TrainingSample[];
  logs: TrainingLog[];
  adapter: {
    id: string;
    name: string;
    adapterKey: string;
    storageType: string;
    storageUri: string;
    isShared: boolean;
    finalLoss: number | null;
    sizeMb: number | null;
  } | null;
}

export interface AdminOverview {
  workerToken: string;
  storage: {
    storageMode: 'hf' | 's3' | 'local';
    hfRepoId: string;
    hasHfToken: boolean;
    s3Endpoint: string;
    s3Bucket: string;
    hasS3Keys: boolean;
  };
  invites: Array<{
    code: string;
    created_at: number;
    used_at: number | null;
    used_by_username: string | null;
  }>;
  members: Array<{
    id: string;
    username: string;
    displayName: string;
    role: string;
    createdAt: number;
  }>;
}
