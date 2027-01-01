import {gpuDisplayName} from './lib/gpuLabels';
import React, { useCallback, useEffect, useRef, useState } from 'react';
import { Brand, PageLoading } from './components/Brand';
import {
  ChartLineUp,
  Newspaper,
  Database,
  HardDrives,
  Moon,
  PenNib,
  SignOut,
  SlidersHorizontal,
  Sun,
} from '@phosphor-icons/react';
import { AuthView } from './components/AuthView';
import { DatasetsView } from './components/DatasetsView';
import { MonitorView } from './components/MonitorView';
import { UpdatesView } from './components/UpdatesView';
import { NodesView } from './components/NodesView';
import { trackGpuNodes, type KnownGpu } from './components/OfflineGpuNodes';
import { TrainView } from './components/TrainView';
import { WriteView } from './components/WriteView';
import { DEFAULT_BASE_MODEL } from './data/presets';
import { api } from './lib/api';
import type {
  AuthUser,
  GpuWorker,
  ModelsResponse,
  NavTab,
  ThemeMode,
  TrainingLog,
  TrainingMetric,
  TrainingRun,
  TrainingSample,
} from './types';

const STORAGE_KEY_THEME = 'edda_theme_v1';

export default function App() {
  const [theme, setTheme] = useState<ThemeMode>(() => {
    const saved = localStorage.getItem(STORAGE_KEY_THEME);
    if (saved === 'dark' || saved === 'light') return saved;
    return window.matchMedia?.('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
  });

  const [authLoading, setAuthLoading] = useState(true);
  const [needsSetup, setNeedsSetup] = useState(false);
  const [user, setUser] = useState<AuthUser | null>(null);

  const [activeTab, setActiveTab] = useState<NavTab>('write');
  const [workers, setWorkers] = useState<GpuWorker[]>([]);
  const [offlineGpus, setOfflineGpus] = useState<KnownGpu[]>([]);
  const [modelsData, setModelsData] = useState<ModelsResponse | null>(null);
  const [runs, setRuns] = useState<TrainingRun[]>([]);
  const [queuePaused, setQueuePaused] = useState(false);

  const [selectedModelId, setSelectedModelId] = useState<string>(DEFAULT_BASE_MODEL);
  const hasManualModelPickRef = useRef(false);
  const [preselectedDatasetId, setPreselectedDatasetId] = useState<string | null>(null);
  const [preselectedResumeAdapterId, setPreselectedResumeAdapterId] = useState<string | null>(null);
  const [editingQueuedRunId, setEditingQueuedRunId] = useState<string | null>(null);
  const [selectedRunId, setSelectedRunId] = useState<string | null>(null);
  const [datasetsVersion, setDatasetsVersion] = useState(0);
  const [runUpdateTick, setRunUpdateTick] = useState(0);
  const [writeActivity, setWriteActivity] = useState<{ active: boolean; label: string }>({
    active: false,
    label: '',
  });
  const [synthActivity, setSynthActivity] = useState<{
    active: boolean;
    current: number;
    total: number;
    fileName: string;
  }>({ active: false, current: 0, total: 0, fileName: '' });

  type LiveRunEvent =
    | { type: 'metric'; runId: string; item: TrainingMetric }
    | { type: 'log'; runId: string; item: TrainingLog }
    | { type: 'sample'; runId: string; item: TrainingSample };

  const liveListenersRef = useRef<Set<(ev: LiveRunEvent) => void>>(new Set());
  const emitLiveEvent = useCallback((ev: LiveRunEvent) => {
    liveListenersRef.current.forEach((fn) => fn(ev));
  }, []);
  const subscribeLiveEvent = useCallback((fn: (ev: LiveRunEvent) => void) => {
    liveListenersRef.current.add(fn);
    return () => {
      liveListenersRef.current.delete(fn);
    };
  }, []);

  const [toast, setToast] = useState<string | null>(null);
  const toastTimer = useRef<number | null>(null);

  const showToast = useCallback((msg: string) => {
    setToast(msg);
    if (toastTimer.current) window.clearTimeout(toastTimer.current);
    toastTimer.current = window.setTimeout(() => setToast(null), 3400);
  }, []);

  const handleSelectModel = useCallback((id: string) => {
    hasManualModelPickRef.current = true;
    setSelectedModelId(id);
  }, []);

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
    localStorage.setItem(STORAGE_KEY_THEME, theme);
  }, [theme]);

  useEffect(() => {
    api
      .authStatus()
      .then((res) => {
        setNeedsSetup(res.needsSetup);
        setUser(res.user);
        if (res.defaultBaseModel && !hasManualModelPickRef.current) {
          setSelectedModelId(res.defaultBaseModel);
        }
      })
      .catch(() => {})
      .finally(() => setAuthLoading(false));
  }, []);

  const refreshModels = useCallback(() => {
    api
      .models()
      .then((res) => {
        setModelsData(res);
        if (!hasManualModelPickRef.current && res.baseModel) {
          setSelectedModelId(res.activeWorker?.activeModelKey || res.baseModel);
        }
      })
      .catch(() => {});
  }, []);

  const refreshRuns = useCallback(() => {
    api
      .runs()
      .then((res) => {
        setRuns(res.runs);
        setQueuePaused(Boolean(res.queuePaused));
      })
      .catch(() => {});
  }, []);

  // Older controllers stream load and temperature only. Refresh engine fields
  // from the same connection without overwriting newer SSE metrics or status.
  useEffect(() => {
    if (!user || (activeTab !== 'monitor' && activeTab !== 'nodes')) return;
    let disposed = false;
    let timer: number;
    async function refreshEngines() {
      try {
        if (document.visibilityState !== 'visible') return;
        const { workers: snapshot } = await api.workers();
        if (disposed) return;
        setWorkers(prev => prev.map(w => {
          const next = snapshot.find(item => item.id === w.id && item.connectedAt === w.connectedAt);
          return next ? { ...w, engine: next.engine, precision: next.precision } : w;
        }));
      } catch {
        if (!disposed) setWorkers(prev => prev.map(w => ({ ...w, engine: undefined })));
      } finally {
        if (!disposed) timer = window.setTimeout(refreshEngines, 5000);
      }
    }
    void refreshEngines();
    return () => { disposed = true; window.clearTimeout(timer); };
  }, [user, activeTab]);

  useEffect(() => {
    if (!user) return;
    refreshModels();
    refreshRuns();

    const es = new EventSource('/api/events', { withCredentials: true });
    const offlineNodes = trackGpuNodes(user.id);
    let sseOpenedOnce = false;
    es.onopen = () => {
      if (sseOpenedOnce) {
        refreshRuns();
        refreshModels();
        setRunUpdateTick((t) => t + 1);
      }
      sseOpenedOnce = true;
    };

    es.addEventListener('workers', (e) => {
      try {
        const list = JSON.parse((e as MessageEvent).data) as GpuWorker[];
        for (const w of list) w.name = gpuDisplayName(w.id, w.name, w.gpuName);
        setWorkers(list);
        setOfflineGpus(offlineNodes(list));
        refreshModels();
      } catch {
        // ignore
      }
    });

    es.addEventListener('worker_telemetry', (e) => {
      try {
        const msg = JSON.parse((e as MessageEvent).data);
        setWorkers((prev) =>
          prev.map((w) => {
            if (w.id !== msg.workerId) return w;
            const history = [...w.telemetryHistory, msg.point].slice(-120);
            return {
              ...w,
              status: msg.status || w.status,
              baseModel: msg.baseModel || w.baseModel,
              activeModelKey: msg.activeModelKey !== undefined ? msg.activeModelKey : w.activeModelKey,
              loadedLoras: Array.isArray(msg.loadedLoras) ? msg.loadedLoras : w.loadedLoras,
              latestTelemetry: msg.point,
              telemetryHistory: history,
            };
          })
        );
      } catch {
        // ignore
      }
    });

    es.addEventListener('datasets_changed', () => {
      setDatasetsVersion((v) => v + 1);
    });

    es.addEventListener('queue_state', (e) => {
      try {
        const msg = JSON.parse((e as MessageEvent).data);
        setQueuePaused(Boolean(msg.paused));
      } catch {
        // ignore
      }
    });

    es.addEventListener('model_switched', (e) => {
      try {
        const msg = JSON.parse((e as MessageEvent).data);
        refreshModels();
        if (msg.ok) {
          showToast(`节点 ${msg.workerName} 已切换至 ${msg.activeModelKey || msg.baseModel}`);
        } else {
          showToast(`模型切换失败：${msg.error || '请检查节点日志'}`);
        }
      } catch {
        // ignore
      }
    });

    es.addEventListener('run_update', (e) => {
      try {
        const msg = JSON.parse((e as MessageEvent).data);
        if (msg.runId && (msg.stopping !== undefined || msg.status)) {
          setRuns((prev) =>
            prev.map((r) =>
              r.id === msg.runId
                ? {
                    ...r,
                    status: msg.status || r.status,
                    stopping: msg.stopping !== undefined ? Boolean(msg.stopping) : r.stopping,
                  }
                : r
            )
          );
        }
        refreshRuns();
        refreshModels();
        setRunUpdateTick((t) => t + 1);
        if (msg.status === 'completed') {
          showToast('模型训练完成，已自动入库并可供全员试写');
        } else if (msg.status === 'failed') {
          showToast(`训练任务失败：${msg.errorMsg || '请查看日志'}`);
        }
      } catch {
        // ignore
      }
    });

    es.addEventListener('run_metric', (e) => {
      try {
        const msg = JSON.parse((e as MessageEvent).data);
        setRuns((prev) =>
          prev.map((r) => {
            if (r.id !== msg.runId) return r;
            const isForward = msg.step >= r.currentStep;
            return {
              ...r,
              currentStep: Math.max(r.currentStep, msg.step),
              totalSteps: msg.totalSteps || r.totalSteps,
              currentEpoch: isForward ? (msg.epoch ?? r.currentEpoch) : r.currentEpoch,
              latestLoss: isForward ? (msg.trainLoss ?? r.latestLoss) : r.latestLoss,
              evalLoss: isForward ? (msg.evalLoss ?? r.evalLoss) : r.evalLoss,
              latestLr: isForward ? (msg.lr ?? r.latestLr) : r.latestLr,
              etaSec: isForward ? (msg.etaSec ?? r.etaSec) : r.etaSec,
            };
          })
        );
        emitLiveEvent({
          type: 'metric',
          runId: msg.runId,
          item: {
            step: msg.step,
            epoch: msg.epoch,
            trainLoss: msg.trainLoss,
            evalLoss: msg.evalLoss,
            lr: msg.lr,
            gradNorm: msg.gradNorm,
            ts: msg.ts,
          },
        });
      } catch {
        // ignore
      }
    });

    es.addEventListener('run_log', (e) => {
      try {
        const msg = JSON.parse((e as MessageEvent).data);
        emitLiveEvent({
          type: 'log',
          runId: msg.runId,
          item: { line: msg.line, ts: msg.ts },
        });
      } catch {
        // ignore
      }
    });

    es.addEventListener('run_sample', (e) => {
      try {
        const msg = JSON.parse((e as MessageEvent).data);
        emitLiveEvent({
          type: 'sample',
          runId: msg.runId,
          item: { step: msg.step, prompt: msg.prompt, output: msg.output, variant: msg.variant, ts: msg.ts },
        });
      } catch {
        // ignore
      }
    });

    return () => {
      es.close();
    };
  }, [user, refreshModels, refreshRuns, showToast, emitLiveEvent]);

  const handleLogout = async () => {
    await api.logout().catch(() => {});
    setUser(null);
    setWorkers([]);
    setOfflineGpus([]);
    setRuns([]);
    setModelsData(null);
    setWriteActivity({ active: false, label: '' });
    setSynthActivity({ active: false, current: 0, total: 0, fileName: '' });
  };

  if (authLoading) {
    return <PageLoading />;
  }

  if (!user) {
    return (
      <AuthView
        needsSetup={needsSetup}
        theme={theme}
        onToggleTheme={() => setTheme((t) => (t === 'dark' ? 'light' : 'dark'))}
        onAuthenticated={(u) => {
          setNeedsSetup(false);
          setUser(u);
        }}
      />
    );
  }

  const hasRunningJob = runs.some((r) => r.status === 'running' || r.status === 'queued');
  const primaryWorker = workers[0] || null;
  const gpuPillDot = !primaryWorker
    ? 'status-dot--warn'
    : primaryWorker.status === 'training' || primaryWorker.status === 'inferring'
      ? 'status-dot--streaming'
      : primaryWorker.status === 'idle'
        ? 'status-dot--ok'
        : 'status-dot--warn';
  const gpuPillLabel = !primaryWorker
    ? '未连接 GPU'
    : workers.some((w) => w.status === 'loading_model')
      ? '模型加载中'
      : workers.some((w) => w.status === 'training')
        ? `${workers.length} GPU · 训练中`
        : `${workers.length} GPU · ${primaryWorker.gpuName.replace(/^Tesla\s+|^NVIDIA\s+/i, '')}`;

  const navItems: Array<{
    id: NavTab;
    label: string;
    icon: React.ReactNode;
    badgeDot?: boolean;
    badgeTitle?: string;
  }> = [
    {
      id: 'write',
      label: '写作',
      icon: <PenNib size={15} />,
      badgeDot: writeActivity.active,
      badgeTitle: writeActivity.active ? writeActivity.label || '正在后台生成文本' : undefined,
    },
    {
      id: 'datasets',
      label: '数据集',
      icon: <Database size={15} />,
      badgeDot: synthActivity.active,
      badgeTitle: synthActivity.active
        ? synthActivity.total ? `后台提炼 SFT 中 (${synthActivity.current}/${synthActivity.total}) ${synthActivity.fileName}` : synthActivity.fileName
        : undefined,
    },
    { id: 'train', label: '训练', icon: <SlidersHorizontal size={15} /> },
    { id: 'monitor', label: '监测', icon: <ChartLineUp size={15} />, badgeDot: hasRunningJob },
  ];
  if (user.role === 'admin') {
    navItems.push({ id: 'nodes', label: '节点与权限', icon: <HardDrives size={15} /> });
  }

  navItems.push({ id: 'updates', label: '更新说明', icon: <Newspaper size={15} /> });

  return (
    <div className="platform-shell">
      <header className="global-nav">
        <div className="global-nav-left">
          <Brand />
          <nav className="nav-tabs" aria-label="主导航">
            {navItems.map((item) => (
              <button
                key={item.id}
                type="button"
                className={`nav-tab ${activeTab === item.id ? 'is-active' : ''}`}
                onClick={() => setActiveTab(item.id)}
                aria-current={activeTab === item.id ? 'page' : undefined}
                title={item.badgeTitle}
              >
                {item.icon}
                <span>{item.label}</span>
                {item.badgeDot && <span className="status-dot status-dot--streaming" />}
              </button>
            ))}
          </nav>
        </div>

        <div className="global-nav-right">
          <button
            type="button"
            className="conn-pill"
            onClick={() => setActiveTab(user.role === 'admin' && !primaryWorker ? 'nodes' : 'monitor')}
            title="查看 GPU 算力状态"
          >
            <span className={`status-dot ${gpuPillDot}`} />
            <span>{gpuPillLabel}</span>
          </button>

          <button
            type="button"
            className="icon-btn"
            onClick={() => setTheme((t) => (t === 'dark' ? 'light' : 'dark'))}
            aria-label="切换明暗主题"
            title={theme === 'dark' ? '切换浅色模式' : '切换深色模式'}
          >
            {theme === 'dark' ? <Sun size={16} /> : <Moon size={16} />}
          </button>

          <div className="user-pill">
            <span className="user-pill-name">{user.displayName}</span>
            <button
              type="button"
              className="icon-btn"
              onClick={handleLogout}
              aria-label="退出登录"
              title="退出登录"
              style={{ width: 26, height: 26 }}
            >
              <SignOut size={14} />
            </button>
          </div>
        </div>
      </header>

      <div className="platform-body">
        <div className="tab-pane" hidden={activeTab !== 'write'}>
          <WriteView
            isActive={activeTab === 'write'}
            modelsData={modelsData}
            onRefreshModels={refreshModels}
            selectedModelId={selectedModelId}
            onSelectModelId={handleSelectModel}
            onGeneratingChange={setWriteActivity}
            showToast={showToast}
          />
        </div>

        <div className="tab-pane" hidden={activeTab !== 'datasets'}>
          <DatasetsView
            isActive={activeTab === 'datasets'}
            currentUser={user}
            datasetsVersion={datasetsVersion}
            onSynthActivityChange={setSynthActivity}
            showToast={showToast}
            onStartTrainingWithDataset={(dsId) => {
              setPreselectedDatasetId(dsId);
              setActiveTab('train');
            }}
          />
        </div>

        {activeTab === 'train' && (
          <TrainView
            currentUser={user}
            datasetsVersion={datasetsVersion}
            preselectedDatasetId={preselectedDatasetId}
            preselectedResumeAdapterId={preselectedResumeAdapterId}
            onClearPreselectedResume={() => setPreselectedResumeAdapterId(null)}
            editingQueuedRunId={editingQueuedRunId}
            onClearEditingQueuedRun={() => setEditingQueuedRunId(null)}
            adapters={modelsData?.adapters || []}
            workers={workers}
            runs={runs}
            queuePaused={queuePaused}
            onQueuePausedChange={setQueuePaused}
            onRefreshRuns={refreshRuns}
            showToast={showToast}
            onGoDatasets={() => setActiveTab('datasets')}
            onOpenMonitorRun={(runId) => {
              if (runId) setSelectedRunId(runId);
              setActiveTab('monitor');
            }}
            onRunCreated={(runId, openMonitor) => {
              refreshRuns();
              if (openMonitor) {
                setSelectedRunId(runId);
                setActiveTab('monitor');
              }
            }}
          />
        )}

        {activeTab === 'monitor' && (
          <MonitorView
            currentUser={user}
            workers={workers}
            offlineGpus={offlineGpus}
            runs={runs}
            queuePaused={queuePaused}
            onQueuePausedChange={setQueuePaused}
            selectedRunId={selectedRunId}
            onSelectRunId={setSelectedRunId}
            onRefreshRuns={refreshRuns}
            onRefreshModels={refreshModels}
            onLoadAdapterInWrite={(adapterKey) => {
              handleSelectModel(adapterKey);
              setActiveTab('write');
              showToast('已切换至该训练模型，可以直接在下方试写');
            }}
            onContinueTrainingAdapter={(adapterId) => {
              setPreselectedResumeAdapterId(adapterId);
              setActiveTab('train');
              showToast('已选中该训练版本作为续训起点，选择语料后即可发起继续训练');
            }}
            onEditQueuedRun={(runId) => {
              setEditingQueuedRunId(runId);
              setActiveTab('train');
            }}
            runUpdateTick={runUpdateTick}
            subscribeLiveEvent={subscribeLiveEvent}
            showToast={showToast}
          />
        )}

        {activeTab === 'updates' && <UpdatesView />}
        {activeTab === 'nodes' && user.role === 'admin' && (
          <NodesView currentUser={user} workers={workers} offlineGpus={offlineGpus} showToast={showToast} />
        )}
      </div>

      {toast && (
        <div className="toast" role="status" aria-live="polite">
          <span>{toast}</span>
        </div>
      )}
    </div>
  );
}
