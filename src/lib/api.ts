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
  startBook: (payload:{filename:string;name:string;tags:string[];base64:string;encoding:string},signal:AbortSignal) =>
    request<BookJob>('/api/book-jobs',{method:'POST',body:JSON.stringify(payload),signal}),
  bookParagraphs:(id:string)=>request<{lines:string[]}>('/api/book-jobs/'+id+'/paragraphs'),
  setBookBoundaries:(id:string,body:{boundaryHash?:string;starts:{name:string;line:number;heading:boolean}[]})=>
    request<BookJob>('/api/book-jobs/'+id+'/boundaries',{method:'POST',body:JSON.stringify(body)}),
  confirmBook: (id:string,options:BookOptions & {boundaryHash?:string;consent:boolean;sceneConsent:boolean;channelVersion?:string;reviewOnly:boolean}) =>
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
  deleteDataset: (id: string) => request<{ ok: boolean }>(`/api/datasets/${id}`, { method: 'DELETE' }),
  batchDeleteDatasets: (ids: string[]) =>
    request<{ ok: boolean; deletedIds: string[]; skippedIds: string[] }>('/api/datasets/batch-delete', {
      method: 'POST',
      body: JSON.stringify({ ids }),
    }),
  batchTagDatasets: (payload: { ids: string[]; tags: string[]; mode: 'append' | 'replace' }) =>
    request<{ ok: boolean; updatedIds: string[]; skippedIds: string[] }>('/api/datasets/batch-tags', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  synthCheckpoints: () =>
    request<{ checkpoints: Record<string, SynthCheckpointInfo> }>('/api/datasets/synth-checkpoints'),
  clearSynthCheckpoint: (id: string) =>
    request<{ ok: boolean }>(`/api/datasets/${id}/synth-checkpoint`, { method: 'DELETE' }),
  stopSynthesizeSft: (id: string) =>
    request<{ ok: boolean; stopped: boolean }>(`/api/datasets/${id}/synthesize-stop`, { method: 'POST', body: '{}' }),

  synthesizeSftStream: async (
    datasetId: string,
    payload: {
      outputName: string;
      bookTheme?: string;
      styleHint?: string;
      synthMode?: 'style_rewrite' | 'outline_prose';
      migrate?: boolean;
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
    onEvent: (evt: {
      type: 'progress' | 'done' | 'paused' | 'error';
      stage?: string;
      current?: number;
      total?: number;
      completed?: number;
      keptCount?: number;
      reused?:number; extracted?:number; apiCalls?:number;
      skippedLowQuality?: number;
      skippedFailed?: number;
      mixedReplayCount?: number;
      resumedFrom?: number;
      completedCount?: number;
      totalTarget?: number;
      synthStats?: {
        synthMode: string;
        totalProcessed: number;
        maxTokens?: number;
        reused?:number; extracted?:number; apiCalls?:number; unmatched?:number; invalid?:number; needsRepair?:number;
        failures?:Array<{index:number;reason:string}>;
        splitCount?: number;
        overBudget?: number;
        skippedReplay?: number;
        budgetErrors?: Array<{index:number;reason:string}>;
        keptNovelSamples: number;
        skippedLowQuality: number;
        skippedFailed: number;
        mixedReplayCount: number;
        totalSaved: number;
      } | null;
      dataset?: DatasetItem;
      error?: string;
    }) => void,
    signal?: AbortSignal
  ) => {
    const res = await fetch(`/api/datasets/${datasetId}/synthesize-sft`, {
      method: 'POST',
      credentials: 'same-origin',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
      signal,
    });
    if (!res.ok) {
      const errJson = await res.json().catch(() => ({}));
      throw new Error(errJson?.error || `反向提炼请求失败 (HTTP ${res.status})`);
    }
    if (!res.body) throw new Error('响应流为空');
    const reader = res.body.getReader();
    const decoder = new TextDecoder('utf-8');
    let buf = '';
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      const lines = buf.split('\n');
      buf = lines.pop() || '';
      for (const raw of lines) {
        const line = raw.trim();
        if (!line.startsWith('data:')) continue;
        try {
          const obj = JSON.parse(line.slice(5).trim());
          onEvent(obj);
          if (obj.type === 'error') throw new Error(obj.error || '反向提炼失败');
        } catch (err) {
          if (err instanceof SyntaxError) continue;
          throw err;
        }
      }
    }
  },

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
