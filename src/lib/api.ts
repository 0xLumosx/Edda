import type {
  AdminOverview,
  AuthUser,
  Chapter,
  DatasetItem,
  GpuWorker,
  ModelsResponse,
  NovelWorkspace,
  RunDetailResponse,
  TrainingConfig,
  TrainingRun,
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
    throw new Error(data?.error || `请求失败 (HTTP ${res.status})`);
  }
  return data as T;
}

export const api = {
  // Auth
  authStatus: () => request<{ needsSetup: boolean; user: AuthUser | null }>('/api/auth/status'),
  login: (payload: { username: string; password: string }) =>
    request<{ user: AuthUser }>('/api/auth/login', { method: 'POST', body: JSON.stringify(payload) }),
  register: (payload: { username: string; displayName: string; password: string; inviteCode?: string }) =>
    request<{ user: AuthUser }>('/api/auth/register', { method: 'POST', body: JSON.stringify(payload) }),
  logout: () => request<{ ok: boolean }>('/api/auth/logout', { method: 'POST' }),

  // Workers & Models
  workers: () => request<{ workers: GpuWorker[] }>('/api/workers'),
  models: () => request<ModelsResponse>('/api/models'),

  // Write Workspace (Novels & Chapters)
  workspace: () => request<{ novel: NovelWorkspace; chapters: Chapter[] }>('/api/workspace'),
  updateNovel: (novelId: string, payload: Partial<NovelWorkspace>) =>
    request<{ ok: boolean }>(`/api/novels/${novelId}`, { method: 'PUT', body: JSON.stringify(payload) }),
  createChapter: (novelId: string, payload: Partial<Chapter>) =>
    request<{ chapter: Chapter }>(`/api/novels/${novelId}/chapters`, {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  updateChapter: (chapterId: string, payload: Partial<Chapter>) =>
    request<{ ok: boolean }>(`/api/chapters/${chapterId}`, { method: 'PUT', body: JSON.stringify(payload) }),
  deleteChapter: (chapterId: string) =>
    request<{ ok: boolean }>(`/api/chapters/${chapterId}`, { method: 'DELETE' }),

  // Datasets
  datasets: () => request<{ datasets: DatasetItem[] }>('/api/datasets'),
  uploadDataset: (payload: {
    name: string;
    filename: string;
    content: string;
    chunkOptions?: { splitMode?: 'chapter' | 'length'; chunkChars?: number; overlapChars?: number };
  }) => request<{ dataset: DatasetItem }>('/api/datasets', { method: 'POST', body: JSON.stringify(payload) }),
  deleteDataset: (id: string) => request<{ ok: boolean }>(`/api/datasets/${id}`, { method: 'DELETE' }),

  // Training Runs
  runs: () => request<{ runs: TrainingRun[] }>('/api/runs'),
  createRun: (payload: { datasetId: string; name: string; baseModel: string; config: TrainingConfig }) =>
    request<{ run: TrainingRun }>('/api/runs', { method: 'POST', body: JSON.stringify(payload) }),
  runDetail: (id: string) => request<RunDetailResponse>(`/api/runs/${id}`),
  stopRun: (id: string) => request<{ ok: boolean }>(`/api/runs/${id}/stop`, { method: 'POST' }),
  deleteRun: (id: string) => request<{ ok: boolean }>(`/api/runs/${id}`, { method: 'DELETE' }),

  // LoRA Adapters
  updateLora: (id: string, payload: { isShared?: boolean; name?: string; notes?: string }) =>
    request<{ ok: boolean }>(`/api/loras/${id}`, { method: 'PATCH', body: JSON.stringify(payload) }),
  mountLora: (id: string) =>
    request<{ ok: boolean; workerName?: string; gpuName?: string }>(`/api/loras/${id}/mount`, {
      method: 'POST',
    }),
  deleteLora: (id: string) => request<{ ok: boolean }>(`/api/loras/${id}`, { method: 'DELETE' }),

  // Admin
  adminOverview: () => request<AdminOverview>('/api/admin/overview'),
  createInvite: () => request<{ code: string }>('/api/admin/invites', { method: 'POST' }),
  updateStorage: (payload: {
    storageMode: 'hf' | 's3' | 'local';
    hfRepoId?: string;
    hfToken?: string;
    s3Endpoint?: string;
    s3Bucket?: string;
    s3AccessKey?: string;
    s3SecretKey?: string;
  }) => request<{ ok: boolean; storage: AdminOverview['storage'] }>('/api/admin/storage', {
    method: 'POST',
    body: JSON.stringify(payload),
  }),
  rotateWorkerToken: () => request<{ workerToken: string }>('/api/admin/worker-token/rotate', { method: 'POST' }),
};
