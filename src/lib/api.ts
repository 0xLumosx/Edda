import type { TagMode } from './datasetTags';
import type { BookJob, BookOptions, BookRendering } from './bookReview';
import type {
  AdminOverview,
  AuthUser,
  Chapter,
  CharacterCard,
  CompiledContextResponse,
  DatasetCleaningStats,
  DatasetContentResponse,
  DatasetItem,
  EditorBrainConfig,
  ForeshadowingItem,
  GpuWorker,
  MemoryDiffProposal,
  ModelsResponse,
  NovelMemoryBundle,
  NovelSummary,
  NovelWorkMode,
  NovelWorkspace,
  RetrievedSnippet,
  RunDetailResponse,
  SynthCheckpointInfo,
  SftQueueSnapshot,
  PlotRouting,
  TrainMethod,
  TrainingConfig,
  TrainingRun,
  ChapterRoadmapItem,
} from '../types';

async function request<T>(url: string, options: RequestInit = {}): Promise<T> {
  const res = await fetch(url, {
    credentials: 'same-origin',
    ...options,
    headers: {
      ...(options.body ? { 'Content-Type': 'application/json' } : {}),
      ...(options.headers || {}),
    },
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const err: any = new Error(data?.error || `请求失败 (HTTP ${res.status})`);
    err.status = res.status;
    err.code = data?.code;
    err.data = data;
    throw err;
  }
  return data as T;
}

export const api = {
  // Auth
  authStatus: () =>
    request<{ needsSetup: boolean; defaultBaseModel?: string; user: AuthUser | null }>('/api/auth/status'),
  login: (payload: { username: string; password: string }) =>
    request<{ user: AuthUser }>('/api/auth/login', { method: 'POST', body: JSON.stringify(payload) }),
  register: (payload: { username: string; displayName: string; password: string; inviteCode?: string }) =>
    request<{ user: AuthUser }>('/api/auth/register', { method: 'POST', body: JSON.stringify(payload) }),
  logout: () => request<{ ok: boolean }>('/api/auth/logout', { method: 'POST' }),

  // Workers & Models
  workers: () => request<{ workers: GpuWorker[] }>('/api/workers'),
  models: () => request<ModelsResponse>('/api/models'),
  switchWorkerModel: (payload: { workerId?: string; baseModel?: string; adapterKey?: string }) =>
    request<{
      ok: boolean;
      switching: boolean;
      workerId: string;
      workerName: string;
      gpuName: string;
      targetBaseModel: string;
      targetFullKey: string | null;
    }>('/api/workers/switch-model', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  // Write Workspace (Novels & Chapters)
  workspace: (novelId?: string) =>
    request<{ novel: NovelWorkspace; chapters: Chapter[]; novels: NovelSummary[] }>(
      novelId ? `/api/workspace?novelId=${encodeURIComponent(novelId)}` : '/api/workspace'
    ),
  createNovel: (payload?: {
    title?: string;
    workMode?: NovelWorkMode;
    theme?: string;
    worldSetting?: string;
    modelId?: string;
    modelLabel?: string;
    styleId?: string;
    styleLabel?: string;
    targetWords?: number;
  }) =>
    request<{ novel: NovelWorkspace; chapters: Chapter[]; novels: NovelSummary[] }>('/api/novels', {
      method: 'POST',
      body: JSON.stringify(payload || {}),
    }),
  deleteNovel: (novelId: string) =>
    request<{ ok: boolean; novel: NovelWorkspace; chapters: Chapter[]; novels: NovelSummary[] }>(
      `/api/novels/${novelId}`,
      { method: 'DELETE' }
    ),
  updateNovel: (novelId: string, payload: Partial<NovelWorkspace>) =>
    request<{ ok: boolean }>(`/api/novels/${novelId}`, { method: 'PUT', body: JSON.stringify(payload) }),
  retrieveContext: (
    novelId: string,
    payload: {
      currentChapterNumber: number;
      prompt: string;
      characterCards?: CharacterCard[];
      maxSnippets?: number;
    }
  ) =>
    request<{ snippets: RetrievedSnippet[] }>(`/api/novels/${novelId}/retrieve-context`, {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  getNovelMemory: (novelId: string) => request<NovelMemoryBundle>(`/api/novels/${novelId}/memory`),
  saveNovelMemory: (novelId: string, payload: Partial<NovelMemoryBundle>) =>
    request<{ ok: boolean } & NovelMemoryBundle>(`/api/novels/${novelId}/memory`, {
      method: 'PUT',
      body: JSON.stringify(payload),
    }),
  compileContext: (
    novelId: string,
    payload: {
      currentChapterNumber: number;
      scenePrompt: string;
      currentChapterContent?: string;
      fromChapterStart?: boolean;
      budgetChars?: number;
      enableRetrieval?: boolean;
      maxSnippets?: number;
    }
  ) =>
    request<CompiledContextResponse>(`/api/novels/${novelId}/compile-context`, {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  indexNovelMemory: (novelId: string) =>
    request<{ ok: boolean; totalIndexed: number; totalEmbedded: number; chunkStats: NovelMemoryBundle['chunkStats'] }>(
      `/api/novels/${novelId}/index-memory`,
      { method: 'POST', body: '{}' }
    ),
  extractMemoryDiff: (novelId: string, payload: { chapterId: string; content?: string; automatic?: boolean }) =>
    request<{
      ok: boolean;
      chapterId: string;
      chapterNumber: number;
      contentVersion?: number;
      provider: string;
      model: string;
      diff: MemoryDiffProposal;
    }>(`/api/novels/${novelId}/extract-memory-diff`, {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  applyMemoryDiff: (
    novelId: string,
    payload: { chapterId: string; diff: MemoryDiffProposal; expectedContentVersion?: number; automatic?: boolean; provider?: string; model?: string }
  ) =>
    request<{
      ok: boolean;
      held?: false;
      corrections?: Array<{label:string; field:string; before:string; after:string}>;
      chapter: Chapter;
      characterCards: CharacterCard[];
      foreshadowingItems: ForeshadowingItem[];
      roadmap: ChapterRoadmapItem[];
      memoryBundle: NovelMemoryBundle;
    } | {ok:true; held:true; diff:MemoryDiffProposal; issues:string[]; corrections:Array<{label:string; field:string; before:string; after:string}>}>(`/api/novels/${novelId}/apply-memory-diff`, {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  createChapter: (novelId: string, payload: Partial<Chapter>) =>
    request<{ chapter: Chapter }>(`/api/novels/${novelId}/chapters`, {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  updateChapter: (chapterId: string, payload: Partial<Chapter>) =>
    request<{ ok: boolean; contentVersion?: number; archivedVersion?: number }>(`/api/chapters/${chapterId}`, {
      method: 'PUT',
      body: JSON.stringify(payload),
    }),
  deleteChapter: (chapterId: string) =>
    request<{ ok: boolean }>(`/api/chapters/${chapterId}`, { method: 'DELETE' }),

  // Editor Brain API (DeepSeek / OpenAI-compatible, server-managed)
  editorStatus: () => request<{ editorBrain: EditorBrainConfig }>('/api/editor/status'),
  editorComplete: (
    payload: {
      messages: Array<{ role: 'system' | 'user' | 'assistant'; content: string }>;
      temperature?: number;
      maxTokens?: number;
      prefer?: 'editor_api' | 'worker';
      requireEditor?: boolean;
    },
    signal?: AbortSignal
  ) =>
    request<{ content: string; provider: 'editor_api' | 'worker'; model: string }>('/api/editor/complete', {
      method: 'POST',
      body: JSON.stringify(payload),
      signal,
    }),

  buildWorkCorpus: (ids: string[]) => request<{
    works: {name:string;split:string}[]; stages:string[]; skipped:number; counts:Record<string,number>
  }>('/api/datasets/work-corpus', {method:'POST', body:JSON.stringify({ids})}),
  proofPreview:(sourceId:string,sftId?:string)=>request<import('../types').ProofInput>(
    '/api/datasets/'+sourceId+'/proof',{method:'POST',body:JSON.stringify({preview:true,sftId})}),
  proofSave:(input:import('../types').ProofInput)=>request<import('../types').ProofReport>(
    '/api/datasets/'+input.sourceId+'/proof',{method:'POST',body:JSON.stringify(input)}),
  proofReport:(id:string)=>request<import('../types').ProofReport>('/api/datasets/'+id+'/proof'),
  scanPlots: (id:string)=>request<{summary:import('../types').PlotSummary}>(
    '/api/datasets/'+id+'/plot-scan',{method:'POST',body:'{}'}),
  bookJobs: () => request<{jobs:BookJob[]}>('/api/book-jobs'),
  deleteBookJob: (id:string) => request<{ok:boolean}>(`/api/book-jobs/${id}`,{method:'DELETE'}),
  startBook: (payload:{filename:string;name:string;tags:string[];base64:string;encoding:string},signal:AbortSignal) =>
    request<BookJob>('/api/book-jobs',{method:'POST',body:JSON.stringify(payload),signal}),
  bookParagraphs:(id:string)=>request<{lines:string[]}>('/api/book-jobs/'+id+'/paragraphs'),
  reviewBookBoundaries:(id:string,body:{boundaryHash?:string;channelVersion?:string;consent:boolean})=>
    request<BookJob>('/api/book-jobs/'+id+'/boundaries',{method:'POST',body:JSON.stringify({...body,review:true})}),
  setBookBoundaries:(id:string,body:{boundaryHash?:string;starts:{name:string;line:number;heading:boolean}[]})=>
    request<BookJob>('/api/book-jobs/'+id+'/boundaries',{method:'POST',body:JSON.stringify(body)}),
  confirmBook: (id:string,options:BookOptions & {boundaryHash?:string;consent:boolean;sceneConsent:boolean;workConsent?:boolean;keepBounds?:boolean;channelVersion?:string;reviewOnly:boolean}) =>
    request<BookJob>(`/api/book-jobs/${id}/confirm`,{method:'POST',body:JSON.stringify(options)}),
  renderBook: (id:string,body:Pick<BookOptions,'targetModel'|'cutoffLen'>) =>
    request<{job:BookJob;version:BookRendering;reused:boolean}>(`/api/book-jobs/${id}/render`,{method:'POST',body:JSON.stringify(body)}),
  stopBook: (id:string) => request<BookJob>(`/api/book-jobs/${id}/stop`,{method:'POST',body:'{}'}),
  // Shared Team Datasets
  datasets: () => request<{ datasets: DatasetItem[] }>('/api/datasets'),
  uploadDataset: (
    payload: {
      name: string;
      filename: string;
      content: string;
      tags?: string[];
      originals?:{name:string;base64:string}[];
      chunkOptions?: { splitMode?: 'chapter' | 'length'; chunkChars?: number; overlapChars?: number };
      cleanOptions?: { enabled?: boolean };
    },
    signal?: AbortSignal
  ) =>
    request<{ dataset: DatasetItem; cleaningStats?: DatasetCleaningStats | null }>('/api/datasets', {
      method: 'POST',
      body: JSON.stringify(payload),
      signal,
    }),
  datasetContent: (id: string, params: { offset?: number; limit?: number; q?: string } = {}) => {
    const qs = new URLSearchParams();
    if (params.offset) qs.set('offset', String(params.offset));
    if (params.limit) qs.set('limit', String(params.limit));
    if (params.q) qs.set('q', params.q);
    return request<DatasetContentResponse>(`/api/datasets/${id}/content?${qs.toString()}`);
  },
  datasetDownloadUrl: (id: string) => `/api/datasets/${id}/download`,
  updateDataset: (id: string, changes: {
    name?: string; tags?: string[]; original: Pick<DatasetItem,'name'|'tags'>;
  }) => request<{dataset: Pick<DatasetItem,'id'|'name'|'tags'>}>(`/api/datasets/${id}`, {
    method: 'PATCH', body: JSON.stringify(changes),
  }),
  deleteDataset: (id: string) => request<{ ok: boolean }>(`/api/datasets/${id}`, { method: 'DELETE' }),
  batchDeleteDatasets: (ids: string[]) =>
    request<{ ok: boolean; deletedIds: string[]; skippedIds: string[] }>('/api/datasets/batch-delete', {
      method: 'POST',
      body: JSON.stringify({ ids }),
    }),
  batchTagDatasets: (payload: { ids: string[]; tags: string[]; mode: TagMode }) =>
    request<{ ok: boolean; updatedIds: string[]; skippedIds: string[] }>('/api/datasets/batch-tags', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  synthCheckpoints: () =>
    request<{ checkpoints: Record<string, SynthCheckpointInfo>;queue:SftQueueSnapshot }>('/api/datasets/synth-checkpoints'),
  changePlotPair:(payload:{batchId:string;workerId:string;previousNodeIds:string[];nodeIds:string[]}) =>
    request<PlotRouting>('/api/datasets/plot-workers',{method:'POST',body:JSON.stringify(payload)}),
  resumePaused: (payload:{scope:'team'|'mine';revision:string;consent:boolean;channelVersion?:string;colabUntil?:number;plotPair?:{workerId:string;partnerId:string}}) =>
    request<{accepted:number;skipped:Array<{name:string;reason:string}>}>('/api/datasets/resume-paused',{
      method:'POST',body:JSON.stringify(payload),
    }),
  clearSynthCheckpoint: (id: string) =>
    request<{ ok: boolean }>(`/api/datasets/${id}/synth-checkpoint`, { method: 'DELETE' }),
  stopSynthesizeSft: (id: string) =>
    request<{ ok: boolean; stopped: boolean }>(`/api/datasets/${id}/synthesize-stop`, { method: 'POST', body: '{}' }),

  enqueueSft: (
    items: {id:string;outputName:string}[],
    params: {
      bookTheme?: string;
      styleHint?: string;
      synthMode?: 'style_rewrite' | 'outline_prose';
      migrate?: boolean;
      reframe?: boolean;
      repair?: boolean;
      cutoffLen?: number;
      targetModel?: string;
      minQualityScore?: number;
      mixGeneralReplay?: boolean;
      replayRatio?: number;
      maxSamples?: number;
      extraTags?: string[];
      resume?: boolean;
      provider: 'editor_api' | 'worker' | 'external';
      externalConfig?: { baseUrl: string; apiKey: string; model: string };
    },
  ) => request<{accepted:number;queue:SftQueueSnapshot}>('/api/datasets/synth-queue',{
    method:'POST',body:JSON.stringify({items,params}),
  }),

  // Team Training Runs
  runs: () => request<{ runs: TrainingRun[]; queuePaused: boolean }>('/api/runs'),
  createRun: (payload: {
    datasetId?: string;
    datasetTag?: string;
    datasetIds?: string[];
    name: string;
    baseModel: string;
    trainMethod: TrainMethod;
    resumeFromAdapterId?: string;
    enqueueOnly?: boolean;
    config: TrainingConfig;
  }) =>
    request<{ run: TrainingRun; queuePaused: boolean }>('/api/runs', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  updateQueuedRun: (
    id: string,
    payload: {
      datasetId?: string;
      datasetTag?: string;
      datasetIds?: string[];
      name: string;
      baseModel: string;
      trainMethod: TrainMethod;
      resumeFromAdapterId?: string;
      config: TrainingConfig;
    }
  ) =>
    request<{ run: TrainingRun }>(`/api/runs/${id}`, {
      method: 'PATCH',
      body: JSON.stringify(payload),
    }),
  reorderRunQueue: (payload: {
    runId?: string;
    direction?: 'up' | 'down' | 'top' | 'bottom';
    orderedIds?: string[];
  }) =>
    request<{ ok: boolean; orderedIds: string[] }>('/api/runs/reorder', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  setRunQueuePaused: (paused: boolean) =>
    request<{ ok: boolean; queuePaused: boolean }>('/api/runs/queue-control', {
      method: 'POST',
      body: JSON.stringify({ paused }),
    }),
  runDetail: (id: string) => request<RunDetailResponse>(`/api/runs/${id}`),
  renameRun: (id: string, name: string) =>
    request<{ ok: boolean; run: TrainingRun; adapterUpdated: boolean }>(`/api/runs/${id}/name`, {
      method: 'PATCH',
      body: JSON.stringify({ name }),
    }),
  stopRun: (id: string) => request<{ ok: boolean; status?: string; stopping?: boolean }>(`/api/runs/${id}/stop`, { method: 'POST' }),
  deleteRun: (id: string, force = false) =>
    request<{ ok: boolean }>(`/api/runs/${id}${force ? '?force=1' : ''}`, { method: 'DELETE' }),
  clearRunQueue: (payload: { scope: 'queued' | 'failed_stopped' | 'ids'; ids?: string[] }) =>
    request<{ ok: boolean; deletedIds: string[]; skippedCount: number }>('/api/runs/clear-queue', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  // Shared Trained Models
  updateLora: (id: string, payload: { name?: string; notes?: string }) =>
    request<{ ok: boolean }>(`/api/loras/${id}`, { method: 'PATCH', body: JSON.stringify(payload) }),
  mountLora: (id: string) =>
    request<{ ok: boolean; switching?: boolean; workerName?: string; gpuName?: string }>(`/api/loras/${id}/mount`, {
      method: 'POST',
    }),
  deleteLora: (id: string) => request<{ ok: boolean }>(`/api/loras/${id}`, { method: 'DELETE' }),

  // Admin
  adminOverview: () => request<AdminOverview>('/api/admin/overview'),
  updateMemberRole: (memberId: string, role: 'admin' | 'collaborator') =>
    request<{ ok: boolean; member: { id: string; username: string; displayName: string; role: 'admin' | 'collaborator' } }>(
      `/api/admin/members/${memberId}/role`,
      { method: 'PATCH', body: JSON.stringify({ role }) }
    ),
  createInvite: () => request<{ code: string }>('/api/admin/invites', { method: 'POST' }),
  updateStorage: (payload: {
    storageMode: 'hf' | 's3' | 'shared_fs' | 'local';
    hfRepoId?: string;
    hfToken?: string;
    s3Endpoint?: string;
    s3Bucket?: string;
    s3AccessKey?: string;
    s3SecretKey?: string;
    sharedFsDir?: string;
  }) =>
    request<{ ok: boolean; storage: AdminOverview['storage'] }>('/api/admin/storage', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  updateEditorApi: (payload: {
    enabled?: boolean;
    baseUrl?: string;
    model?: string;
    apiKey?: string;
    clearApiKey?: boolean;
  }) =>
    request<{ ok: boolean; editorBrain: EditorBrainConfig }>('/api/admin/editor-api', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  testEditorApi: (payload: { baseUrl?: string; model?: string; apiKey?: string }) =>
    request<{ ok: boolean; model: string; latencyMs: number; reply: string }>('/api/admin/editor-api/test', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  updateEmbeddingApi: (payload: {
    enabled?: boolean;
    baseUrl?: string;
    model?: string;
    apiKey?: string;
    clearApiKey?: boolean;
  }) =>
    request<{ ok: boolean; embeddingApi: EditorBrainConfig }>('/api/admin/embedding-api', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  testEmbeddingApi: (payload: { baseUrl?: string; model?: string; apiKey?: string }) =>
    request<{ ok: boolean; model: string; dims: number; latencyMs: number }>('/api/admin/embedding-api/test', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  rotateWorkerToken: () => request<{ workerToken: string }>('/api/admin/worker-token/rotate', { method: 'POST' }),
};
