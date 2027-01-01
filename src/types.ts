export type ThemeMode = 'light' | 'dark';
export type NavTab = 'write' | 'datasets' | 'train' | 'monitor' | 'nodes' | 'updates';
export type TrainMethod = 'sft_lora' | 'cpt_lora' | 'dpo_lora' | 'full_ft';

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
  workCorpus?: boolean;
  rewriteProbe?: boolean;
  sceneTraining?: boolean;
  id: string;
  name: string;
  role: 'both' | 'train' | 'infer';
  engine?: 'transformers' | 'vllm' | string;
  gpuName: string;
  vramTotalMb: number;
  computeCap: string;
  baseModel: string;
  activeModelKey?: string | null;
  precision: string;
  status: string; // idle | loading_model | inferring | training | error
  loadedLoras: string[];
  busyByOther: boolean;
  activeRunId: string | null;
  activeRunOwnerName?: string | null;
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
  artifactType: 'lora' | 'full';
  trainMethod: TrainMethod | string;
  storageType: string;
  storageUri: string;
  isShared: boolean;
  isOwner: boolean;
  ownerName: string;
  notes: string;
  finalLoss: number | null;
  sizeMb: number | null;
  mounted: boolean;
  compatibleOnline: boolean;
  createdAt: number;
}

export interface InferenceWorkerSummary {
  id: string;
  name: string;
  gpuName: string;
  status: string;
  baseModel: string;
  activeModelKey?: string | null;
  precision: string;
  engine?: string;
  loadedLoras?: string[];
}

export interface ModelsResponse {
  connected: boolean;
  anyWorkerConnected: boolean;
  defaultBaseModel: string;
  activeWorker: InferenceWorkerSummary | null;
  inferenceWorkers: InferenceWorkerSummary[];
  onlineBases: string[];
  baseModel: string;
  adapters: LoraAdapter[];
}

export interface CharacterCard {
  id: string;
  name: string;
  coreTraits: string;
  speechStyle: string;
  currentState: string;
  relationships: string;
  createdByArchive?: string;
  stateHistory?: Array<{ chapterNumber: number; state: string; relationships?: string; archiveId?: string }>;
}

export interface ChapterRoadmapItem {
  chapterNumber: number;
  title: string;
  goal: string;
  forbidden: string;
  cast: string[];
  status: 'planned' | 'drafting' | 'done';
}

export type ForeshadowingStatus = 'open' | 'reinforced' | 'resolved' | 'dropped';

export interface ForeshadowingItem {
  id: string;
  title: string;
  detail: string;
  plantedChapter: number;
  targetChapter: number | null;
  status: ForeshadowingStatus;
  resolvedChapter: number | null;
  resolutionNote: string;
}

export interface ConsistencyIssue {
  id: string;
  category: 'theme_forbidden' | 'ooc' | 'fact_state' | 'foreshadowing' | 'timeline_repeat';
  severity: 'high' | 'medium';
  quote: string;
  conflictSource: string;
  reason: string;
  suggestion: string;
}

export interface RetrievedSnippet {
  chapterNumber: number;
  chapterTitle: string;
  text: string;
  matchedTerms: string[];
  score: number;
  vecSim?: number | null;
}

export type CanonRuleCategory = 'theme' | 'physics' | 'world_law' | 'tech_spec' | 'taboo';

export interface CanonRule {
  id: string;
  novelId?: string;
  category: CanonRuleCategory;
  title: string;
  content: string;
  keywords: string;
  isLocked: boolean;
  priority: number;
  updatedAt?: number;
}

export interface NovelArc {
  id: string;
  novelId?: string;
  arcNumber: number;
  title: string;
  startChapter: number;
  endChapter: number;
  goal: string;
  summary: string;
  status: 'planned' | 'drafting' | 'done';
  updatedAt?: number;
}

export interface EpistemicFact {
  id: string;
  novelId?: string;
  factKey: string;
  factSummary: string;
  introducedChapter: number;
  knownBy: string[];
  unknownBy: string[];
  learnedEvents?: Array<{ name: string; chapterNumber: number; status: 'known' | 'unaware' | 'misled' }>;
  status: 'active' | 'public' | 'obsolete';
  updatedAt?: number;
}

export interface TimelineEvent {
  id: string;
  novelId?: string;
  chapterId?: string;
  chapterNumber: number;
  storyTime: string;
  location: string;
  summary: string;
  involvedChars: string[];
  keyItems: string[];
  source?: 'auto' | 'manual';
  createdAt?: number;
}

export interface MemoryChunkStats {
  totalChunks: number;
  embeddedChunks: number;
}

export interface NovelMemoryBundle {
  canonRules: CanonRule[];
  arcs: NovelArc[];
  epistemicFacts: EpistemicFact[];
  timelineEvents: TimelineEvent[];
  chunkStats: MemoryChunkStats;
}

export interface CompiledContextManifest {
  totalChars: number;
  budgetChars: number;
  retrievalMode: string;
  layers: Array<{ id: string; label: string; chars: number; cap: number }>;
  truncatedLayers?: string[];
  droppedConstraints?: string[];
}

export interface CompiledContextResponse {
  compiledMemoryText: string;
  activeCharacters: string[];
  prunedCharacters: string[];
  retrievedSnippets: RetrievedSnippet[];
  manifest: CompiledContextManifest;
}

export interface MemoryDiffProposal {
  summary: string;
  foreshadowing: string;
  characterUpdates: Array<{ name: string; currentState: string; relationships: string }>;
  foreshadowingUpdates: Array<{ title: string; status: string; resolutionNote: string }>;
  newForeshadowing: Array<{ title: string; detail: string; targetChapter?: number | null }>;
  epistemicUpdates: Array<{
    factKey: string;
    factSummary: string;
    knownBy: string[];
    unknownBy: string[];
    status?: string;
  }>;
  timelineEvents: Array<{
    storyTime: string;
    location: string;
    summary: string;
    involvedChars: string[];
    keyItems: string[];
  }>;
}

export type NovelWorkMode = 'long' | 'short';

export interface NovelSummary {
  id: string;
  title: string;
  workMode: NovelWorkMode;
  chapterCount: number;
  totalChars: number;
  modelId?: string;
  modelLabel?: string;
  baseModel?: string;
  updatedAt: number;
}

export interface NovelWorkspace {
  id: string;
  title: string;
  workMode: NovelWorkMode;
  theme: string;
  worldSetting: string;
  characters: string;
  characterCards: CharacterCard[];
  roadmap: ChapterRoadmapItem[];
  foreshadowingItems: ForeshadowingItem[];
  canonRules?: CanonRule[];
  arcs?: NovelArc[];
  epistemicFacts?: EpistemicFact[];
  timelineEvents?: TimelineEvent[];
  chunkStats?: MemoryChunkStats;
  autoArchive: boolean;
  autoCritic: boolean;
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
  summary: string;
  foreshadowing: string;
  archivedContentLen?: number;
  archiveState?: 'draft' | 'review' | 'ready';
  archivedVersion?: number;
  contentVersion?: number;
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
  topK: number;
  minP: number;
  repetitionPenalty: number;
  presencePenalty: number;
  dryMultiplier: number;
  loraScale: number;
  twoStageStyleRewrite: boolean;
  memoryBudgetChars: number;
  autoExpand: boolean;
  includePrevEnding: boolean;
  enableMemoryRetrieval: boolean;
}

export interface StylePreset {
  id: string;
  label: string;
  shortDesc: string;
  instruction: string;
}

export interface DatasetCleaningStats {
  enabled: boolean;
  rawChars: number;
  cleanedChars: number;
  removedChars: number;
  removedFrontMatterChars: number;
  removedNoiseChapters: number;
  removedAuthorNoteLines: number;
  removedWatermarkLines: number;
  removedInlineWatermarks: number;
}

export interface PlotSummary {
  total:number; reuse:number; repair:number; unmatched:number; invalid:number;
  creative:number; outline:number; replay:number; reasons:Record<string,number>;
}

export interface ProofEdit {
  index:number; offset:number; before:string; after:string; reason:string; semantic:boolean; context?:string;
}
export interface ProofInput {
  sourceId:string; sftId?:string; sourceSha256:string; sftSha256?:string; edits:ProofEdit[]; cutoffLen?:number; trainingCutoff?:number;
}
export interface ProofReport extends ProofInput {
  trainingId?:string; trainingIndexes:number[]; cleanCptId?:string; heldRows:number[];
  revision:string; datasetIds:string[]; reused:number; changed:number; refreshed:number; review:number; replay:number;
  total:number; maxTokens:number; budget?:{cutoffLen:number}; existing?:boolean;
}
export interface DatasetItem {
  originals?:{name:string;sha256:string}[];
  proofRevision?:string;
  plotSummary?: PlotSummary | null;
  id: string;
  ownerId: string;
  ownerName: string;
  isOwner: boolean;
  name: string;
  filename: string;
  format: 'alpaca' | 'sharegpt' | 'messages' | 'text_cpt' | 'dpo_preference' | string;
  sampleCount: number;
  totalChars: number;
  avgChars: number;
  preview: Array<Record<string, unknown>>;
  tags: string[];
  createdAt: number;
}

export interface DatasetContentResponse {
  dataset: DatasetItem;
  total: number;
  matched: number;
  offset: number;
  limit: number;
  hasMore: boolean;
  items: Array<{ index: number; record: Record<string, unknown> }>;
}

export interface TrainingConfig {
  trainMethod: TrainMethod;
  trainMode: 'auto' | 'sft' | 'cpt';
  precision: '4bit' | 'bf16' | 'fp16';
  loraR: number;
  loraAlpha: number;
  loraDropout: number;
  targetModules: string;
  useRslora: boolean;
  useDora: boolean;
  dpoBeta: number;
  allowLocalFullModelCache: boolean;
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
  neftuneNoiseAlpha?: number;
  loadBestModelAtEnd?: boolean;
  earlyStoppingPatience?: number;
  valSize: number;
  evalSteps: number;
  saveSteps: number;
  loggingSteps: number;
  pairedProbe?: boolean;
  probeSuite?: boolean;
  probeSuiteInterval?: number;
  probeExtras?: string[];
  retainSnapshots?: boolean;
  probeMode?: 'auto' | 'rewrite' | 'creative';
  probeTarget?: number;
  probePov?: string;
  probeStyle?: string;
  probeTail?: string;
  probeSceneEnd?: boolean;
  samplePrompt: string;
  sampleSteps: number;
  _source?: {
    mode: 'single' | 'tag';
    datasetTag?: string;
    datasetIds?: string[];
  };
}

export interface TrainingRun {
  id: string;
  userId: string;
  ownerName: string;
  isOwner: boolean;
  datasetId: string | null;
  datasetName: string;
  name: string;
  baseModel: string;
  trainMethod: TrainMethod | string;
  resumeFromAdapterId?: string | null;
  resumeFromAdapterName?: string | null;
  workerId: string | null;
  workerGpu: string | null;
  status: 'queued' | 'running' | 'completed' | 'stopped' | 'failed';
  stopping?: boolean;
  queueOrder?: number;
  queuePosition?: number | null;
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
  variant?: string;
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
    baseModel: string;
    artifactType: 'lora' | 'full';
    trainMethod: TrainMethod | string;
    ownerName: string;
    isOwner: boolean;
    storageType: string;
    storageUri: string;
    isShared: boolean;
    finalLoss: number | null;
    sizeMb: number | null;
  } | null;
}

export interface EditorBrainConfig {
  enabled: boolean;
  baseUrl: string;
  model: string;
  hasApiKey: boolean;
  keyPreview: string;
  ready: boolean;
}

export interface SynthCheckpointInfo {
  owned?: boolean;
  queued?: boolean;
  datasetId: string;
  datasetName: string;
  outputName: string;
  completedCount: number;
  totalTarget: number;
  maxSamples: number;
  updatedAt: number;
  running?: boolean;
}

export interface SftQueueItem {
  dual?:boolean;
  plotLabels?:string[];
  until?:number;
  reviewBreaks?:[number,number][];
  id:string;
  other?:false;
  migrate?:boolean;
  reframe?:boolean;
  kind:'book'|'dataset';
  name:string;
  outputName?:string;
  provider?:'editor_api'|'external'|'worker';
  position:number;
  stage:'waiting'|'queued'|'scanning'|'reviewing'|'planning'|'extracting';
  stopping:boolean;
  progress:{current:number;total:number;kept?:number;reused?:number;extracted?:number;retries?:number;lanes?:import('./lib/bookReview').LaneStatus;draftWindow?:import('./lib/bookReview').DraftWindow};
}

export interface DatasetQueue {
  total:number;
  items:SftQueueItem[];
  others?:Array<Pick<SftQueueItem,'kind'|'stage'|'position'|'stopping'|'progress'|'migrate'|'reframe'|'until'|'reviewBreaks'|'dual'|'plotLabels'> & {
    other:true;
    id?:string;
    name?:string;
  }>;
}

type PlotNode={id:string;name:string;model:string};
export interface PlotRouting {
  primary:PlotNode[];
  partners:PlotNode[];
  active?:{
    batchId:string;workerId:string;partnerId:string|null;model?:string;count:number;
    selected:{id:string;label:string}[];
    ready:{id:string;inFlight:number;limit:number;completed:number}[];
  };
}
export interface SftQueueSnapshot extends DatasetQueue {
  plotRouting?:PlotRouting;
  scans?:DatasetQueue;
  parked?:{
    total:number;
    revision:string;
    maintenance:boolean;
    channel:{version:string;host:string;model:string;canonical?:string}|null;
    items:Array<Pick<SftQueueItem,'id'|'kind'|'name'|'position'|'progress'|'other'|'reframe'>>;
    others:Array<{position:number;other:true;kind:'book'|'dataset';name:string;progress:{current:number;total:number}}>;
  };
  recent:Array<{
    id:string; name:string; outputName:string; count?:number; error?:string; reframe?:boolean;
    status:'done'|'failed'|'paused'|'cancelled'|'interrupted';
    current?:number; total?:number;
    stats?:{
      reused:number;extracted:number;apiCalls:number;needsRepair:number;unmatched:number;invalid:number;
      omittedTails?:number;
      maxTokens:number;cutoffLen:number;splitCount:number;overBudget:number;skippedReplay:number;skippedFailed:number;
      keptNovelSamples:number;mixedReplayCount:number;
      failures?:Array<{index:number;reason:string}>;
    };
  }>;
}

export interface AdminOverview {
  workerToken: string;
  defaultBaseModel: string;
  storage: {
    storageMode: 'hf' | 's3' | 'shared_fs' | 'local';
    hfRepoId: string;
    hasHfToken: boolean;
    s3Endpoint: string;
    s3Bucket: string;
    hasS3Keys: boolean;
    sharedFsDir: string;
  };
  editorBrain: EditorBrainConfig;
  embeddingApi?: EditorBrainConfig;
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
    role: 'admin' | 'collaborator';
    createdAt: number;
  }>;
}
