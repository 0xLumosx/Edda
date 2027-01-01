import { rewriteSuite, trainingProbe } from '../lib/trainingProbe';
import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  ArrowDown,
  ArrowRight,
  ArrowUp,
  CaretDown,
  CaretRight,
  Check,
  ListPlus,
  Pause,
  PencilSimple,
  Play,
  SlidersHorizontal,
  Sparkle,
  Tag,
  Trash,
  WarningCircle,
  X,
} from '@phosphor-icons/react';
import {
  DEFAULT_BASE_MODEL,
  DEFAULT_TRAINING_CONFIG,
  GPU_TRAINING_PRESETS,
  RECOMMENDED_BASE_MODELS,
  TRAIN_METHOD_OPTIONS,
} from '../data/presets';
import { api } from '../lib/api';
import type {
  AuthUser,
  DatasetItem,
  GpuWorker,
  LoraAdapter,
  TrainMethod,
  TrainingConfig,
  TrainingRun,
} from '../types';

interface TrainViewProps {
  currentUser: AuthUser;
  datasetsVersion: number;
  preselectedDatasetId: string | null;
  preselectedResumeAdapterId: string | null;
  onClearPreselectedResume: () => void;
  editingQueuedRunId: string | null;
  onClearEditingQueuedRun: () => void;
  adapters: LoraAdapter[];
  workers: GpuWorker[];
  runs: TrainingRun[];
  queuePaused: boolean;
  onQueuePausedChange: (paused: boolean) => void;
  onRefreshRuns: () => void;
  showToast: (msg: string) => void;
  onRunCreated: (runId: string, openMonitor: boolean) => void;
  onOpenMonitorRun: (runId?: string) => void;
  onGoDatasets: () => void;
}

const METHOD_SHORT_LABELS: Record<string, string> = {
  sft_lora: 'SFT LoRA',
  cpt_lora: 'CPT LoRA',
  dpo_lora: 'DPO LoRA',
  full_ft: 'Full-FT',
};

export const TrainView: React.FC<TrainViewProps> = ({
  currentUser,
  datasetsVersion,
  preselectedDatasetId,
  preselectedResumeAdapterId,
  onClearPreselectedResume,
  editingQueuedRunId,
  onClearEditingQueuedRun,
  adapters,
  workers,
  runs,
  queuePaused,
  onQueuePausedChange,
  onRefreshRuns,
  showToast,
  onRunCreated,
  onOpenMonitorRun,
  onGoDatasets,
}) => {
  const [datasets, setDatasets] = useState<DatasetItem[]>([]);
  const [sourceMode, setSourceMode] = useState<'single' | 'tag'>('single');
  const [selectedDatasetId, setSelectedDatasetId] = useState<string>(preselectedDatasetId || '');
  const [selectedTag, setSelectedTag] = useState<string>('');
  const [excludedTagDatasetIds, setExcludedTagDatasetIds] = useState<string[]>([]);
  const [startFrom, setStartFrom] = useState<'base' | 'resume'>('base');
  const [resumeAdapterId, setResumeAdapterId] = useState<string>('');
  const [runName, setRunName] = useState('');
  const [baseModel, setBaseModel] = useState(DEFAULT_BASE_MODEL);
  const [activePreset, setActivePreset] = useState<string>('5090-14b-style-rewrite');
  const [cfg, setCfg] = useState<TrainingConfig>({ ...DEFAULT_TRAINING_CONFIG });
  const [advancedOpen, setAdvancedOpen] = useState(false);

  const [dsMenuOpen, setDsMenuOpen] = useState(false);
  const [resumeMenuOpen, setResumeMenuOpen] = useState(false);
  const [schedMenuOpen, setSchedMenuOpen] = useState(false);
  const [optimMenuOpen, setOptimMenuOpen] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [queueBusy, setQueueBusy] = useState(false);
  const [editingRunId, setEditingRunId] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const runningRuns = useMemo(() => runs.filter((r) => r.status === 'running'), [runs]);
  const queuedRuns = useMemo(
    () =>
      runs
        .filter((r) => r.status === 'queued')
        .sort((a, b) => (a.queuePosition ?? 9999) - (b.queuePosition ?? 9999) || a.createdAt - b.createdAt),
    [runs]
  );
  const editingRun = useMemo(
    () => (editingRunId ? queuedRuns.find((r) => r.id === editingRunId) || null : null),
    [editingRunId, queuedRuns]
  );

  const dsMenuRef = useRef<HTMLDivElement | null>(null);
  const resumeMenuRef = useRef<HTMLDivElement | null>(null);
  const schedMenuRef = useRef<HTMLDivElement | null>(null);
  const optimMenuRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    api
      .datasets()
      .then((res) => {
        setDatasets(res.datasets);
        setSelectedDatasetId((curr) => {
          if (preselectedDatasetId && res.datasets.some((d) => d.id === preselectedDatasetId)) {
            return preselectedDatasetId;
          }
          if (curr && res.datasets.some((d) => d.id === curr)) {
            return curr;
          }
          return res.datasets.length > 0 ? res.datasets[0].id : '';
        });
      })
      .catch(() => {});
  }, [preselectedDatasetId, datasetsVersion]);

  useEffect(() => {
    const onMouseDown = (e: MouseEvent) => {
      const target = e.target as Node;
      if (dsMenuOpen && dsMenuRef.current && !dsMenuRef.current.contains(target)) setDsMenuOpen(false);
      if (resumeMenuOpen && resumeMenuRef.current && !resumeMenuRef.current.contains(target))
        setResumeMenuOpen(false);
      if (schedMenuOpen && schedMenuRef.current && !schedMenuRef.current.contains(target))
        setSchedMenuOpen(false);
      if (optimMenuOpen && optimMenuRef.current && !optimMenuRef.current.contains(target))
        setOptimMenuOpen(false);
    };
    document.addEventListener('mousedown', onMouseDown);
    return () => document.removeEventListener('mousedown', onMouseDown);
  }, [dsMenuOpen, resumeMenuOpen, schedMenuOpen, optimMenuOpen]);

  const compatibleAdapters = useMemo(() => {
    if (cfg.trainMethod === 'full_ft') {
      return adapters.filter((a) => a.artifactType === 'full');
    }
    return adapters;
  }, [adapters, cfg.trainMethod]);

  const selectedResumeAdapter = useMemo(
    () => compatibleAdapters.find((a) => a.id === resumeAdapterId) || null,
    [compatibleAdapters, resumeAdapterId]
  );

  const isResumingLora = Boolean(
    startFrom === 'resume' && selectedResumeAdapter && selectedResumeAdapter.artifactType !== 'full'
  );

  // Handle jump from MonitorView ("基于此版本继续训练")
  useEffect(() => {
    if (!preselectedResumeAdapterId || adapters.length === 0) return;
    const found = adapters.find(
      (a) => a.id === preselectedResumeAdapterId || a.adapterKey === preselectedResumeAdapterId
    );
    if (!found) return;
    setStartFrom('resume');
    setResumeAdapterId(found.id);
    setBaseModel(found.baseModel || DEFAULT_BASE_MODEL);
    setRunName((prev) => prev.trim() || `${found.name}-续训`);
    setCfg((prev) => ({
      ...prev,
      trainMethod:
        found.artifactType === 'full'
          ? 'full_ft'
          : prev.trainMethod === 'full_ft'
            ? 'sft_lora'
            : prev.trainMethod,
      learningRate: prev.learningRate >= 6e-5 ? 3e-5 : prev.learningRate,
    }));
    onClearPreselectedResume();
  }, [preselectedResumeAdapterId, adapters, onClearPreselectedResume]);

  // Keep selected resume adapter valid when list or trainMethod changes
  useEffect(() => {
    if (startFrom !== 'resume') return;
    if (compatibleAdapters.length === 0) {
      setResumeAdapterId('');
      return;
    }
    if (!compatibleAdapters.some((a) => a.id === resumeAdapterId)) {
      const first = compatibleAdapters[0];
      setResumeAdapterId(first.id);
      setBaseModel(first.baseModel || DEFAULT_BASE_MODEL);
    }
  }, [startFrom, compatibleAdapters, resumeAdapterId]);

  const handleSelectResumeAdapter = (ad: LoraAdapter) => {
    setResumeAdapterId(ad.id);
    setBaseModel(ad.baseModel || DEFAULT_BASE_MODEL);
    setResumeMenuOpen(false);
    if (!runName.trim() || runName.endsWith('-续训')) {
      setRunName(`${ad.name}-续训`);
    }
  };

  const handleSwitchStartFrom = (next: 'base' | 'resume') => {
    setError(null);
    setStartFrom(next);
    if (next === 'resume') {
      const target = selectedResumeAdapter || compatibleAdapters[0] || null;
      if (target) {
        setResumeAdapterId(target.id);
        setBaseModel(target.baseModel || DEFAULT_BASE_MODEL);
        if (!runName.trim()) setRunName(`${target.name}-续训`);
      }
      setCfg((prev) => ({
        ...prev,
        learningRate: prev.learningRate >= 6e-5 ? 3e-5 : prev.learningRate,
      }));
    } else if (runName.endsWith('-续训')) {
      setRunName('');
    }
  };

  const selectedDataset = useMemo(
    () => datasets.find((d) => d.id === selectedDatasetId) || null,
    [datasets, selectedDatasetId]
  );

  const teamTagGroups = useMemo(() => {
    const map = new Map<string, DatasetItem[]>();
    for (const ds of datasets) {
      for (const rawTag of ds.tags || []) {
        const t = rawTag.trim();
        if (!t) continue;
        const arr = map.get(t) || [];
        arr.push(ds);
        map.set(t, arr);
      }
    }
    return [...map.entries()].sort((a, b) => b[1].length - a[1].length);
  }, [datasets]);

  useEffect(() => {
    if (teamTagGroups.length === 0) {
      setSelectedTag('');
      return;
    }
    if (!selectedTag || !teamTagGroups.some(([t]) => t === selectedTag)) {
      setSelectedTag(teamTagGroups[0][0]);
      setExcludedTagDatasetIds([]);
    }
  }, [teamTagGroups, selectedTag]);

  const tagMatchedDatasets = useMemo(() => {
    if (!selectedTag) return [];
    const found = teamTagGroups.find(([t]) => t === selectedTag);
    return found ? found[1] : [];
  }, [teamTagGroups, selectedTag]);

  const activeTagDatasets = useMemo(() => {
    const excluded = new Set(excludedTagDatasetIds);
    return tagMatchedDatasets.filter((d) => !excluded.has(d.id));
  }, [tagMatchedDatasets, excludedTagDatasetIds]);

  const activeTrainingDatasets = sourceMode === 'tag' ? activeTagDatasets : selectedDataset ? [selectedDataset] : [];
  const probe = trainingProbe(cfg, activeTrainingDatasets.flatMap(d => d.preview || []),
    activeTrainingDatasets.length > 0 && activeTrainingDatasets.every(d => d.format === 'text_cpt'));
  const grouping = activeTrainingDatasets[0]?.preview?.[0]?.edda as {plan:string;stage:string;measured?:{targetModel:string;maxTokens:number}} | undefined;
  const extraction = activeTrainingDatasets[0]?.preview?.[0]?.sftBudget as {targetModel:string;cutoffLen:number} | undefined;
  const totalMergedSamples = useMemo(
    () => activeTrainingDatasets.reduce((acc, d) => acc + d.sampleCount, 0),
    [activeTrainingDatasets]
  );
  const totalMergedChars = useMemo(
    () => activeTrainingDatasets.reduce((acc, d) => acc + d.totalChars, 0),
    [activeTrainingDatasets]
  );

  const applyPreset = (presetId: string) => {
    const found = GPU_TRAINING_PRESETS.find((p) => p.id === presetId);
    if (!found) return;
    setActivePreset(presetId);
    setCfg((prev) => ({
      ...prev,
      ...found.patch,
      precision: prev.trainMethod === 'full_ft' ? 'bf16' : found.patch.precision || prev.precision,
    }));
  };

  const handleSelectMethod = (method: TrainMethod) => {
    setError(null);
    setCfg((prev) => {
      if (method === 'full_ft') {
        return {
          ...prev,
          trainMethod: method,
          precision: prev.precision === '4bit' ? 'bf16' : prev.precision,
          learningRate: 2e-5,
          optim: 'paged_adamw_8bit',
        };
      }
      if (method === 'dpo_lora') {
        return {
          ...prev,
          trainMethod: method,
          learningRate: 1e-5,
          dpoBeta: prev.dpoBeta || 0.1,
          neftuneNoiseAlpha: 0,
        };
      }
      if (method === 'cpt_lora') {
        return {
          ...prev,
          trainMethod: method,
          trainMode: 'cpt',
          packing: true,
          neftuneNoiseAlpha: 0,
        };
      }
      return {
        ...prev,
        trainMethod: 'sft_lora',
        trainMode: 'sft',
        neftuneNoiseAlpha:
          prev.trainMethod === 'sft_lora' ? (prev.neftuneNoiseAlpha ?? 5) : 5,
      };
    });
  };

  const patchCfg = <K extends keyof TrainingConfig>(key: K, val: TrainingConfig[K]) => {
    setCfg((prev) => ({ ...prev, [key]: val }));
  };

  const loadQueuedRunIntoForm = (run: TrainingRun) => {
    setError(null);
    setEditingRunId(run.id);
    setRunName(run.name);
    setBaseModel(run.baseModel || DEFAULT_BASE_MODEL);
    const mergedCfg: TrainingConfig = {
      ...DEFAULT_TRAINING_CONFIG,
      ...(run.config || {}),
      trainMethod: (run.trainMethod as TrainMethod) || (run.config?.trainMethod as TrainMethod) || 'sft_lora',
    };
    setCfg(mergedCfg);

    if (run.resumeFromAdapterId) {
      setStartFrom('resume');
      setResumeAdapterId(run.resumeFromAdapterId);
    } else {
      setStartFrom('base');
      setResumeAdapterId('');
    }

    const src = run.config?._source;
    if (src?.mode === 'tag' && src.datasetTag) {
      setSourceMode('tag');
      setSelectedTag(src.datasetTag);
      const keepIds = new Set(src.datasetIds || []);
      const group = teamTagGroups.find(([t]) => t === src.datasetTag)?.[1] || [];
      setExcludedTagDatasetIds(
        keepIds.size > 0 ? group.filter((d) => !keepIds.has(d.id)).map((d) => d.id) : []
      );
    } else if (run.datasetId && datasets.some((d) => d.id === run.datasetId)) {
      setSourceMode('single');
      setSelectedDatasetId(run.datasetId);
    }
  };

  // Handle jump from MonitorView ("修改预设")
  useEffect(() => {
    if (!editingQueuedRunId) return;
    const found = queuedRuns.find((r) => r.id === editingQueuedRunId);
    if (!found) {
      onClearEditingQueuedRun();
      return;
    }
    loadQueuedRunIntoForm(found);
    onClearEditingQueuedRun();
  }, [editingQueuedRunId, queuedRuns, datasets, onClearEditingQueuedRun]);

  // If the queued run being edited starts running or gets removed, leave edit mode cleanly
  useEffect(() => {
    if (editingRunId && !queuedRuns.some((r) => r.id === editingRunId)) {
      setEditingRunId(null);
      showToast('正在编辑的排队任务已开始训练或已移出队列，已退出编辑模式');
    }
  }, [editingRunId, queuedRuns, showToast]);

  const handleToggleQueuePaused = async () => {
    setQueueBusy(true);
    try {
      const nextPaused = !queuePaused;
      const res = await api.setRunQueuePaused(nextPaused);
      onQueuePausedChange(res.queuePaused);
      onRefreshRuns();
      showToast(
        res.queuePaused
          ? '已暂停自动接续（当前训练不受影响，结束后不会自动启动下一个）'
          : queuedRuns.length > 0 && runningRuns.length === 0
            ? '已恢复自动排队，正在拉起队列首位任务'
            : '已恢复自动接续，上一个训练结束后将自动开始下一个'
      );
    } catch (err: any) {
      showToast(err?.message || '切换队列状态失败');
    } finally {
      setQueueBusy(false);
    }
  };

  const handleReorderQueued = async (runId: string, direction: 'up' | 'down' | 'top') => {
    setQueueBusy(true);
    try {
      await api.reorderRunQueue({ runId, direction });
      onRefreshRuns();
    } catch (err: any) {
      showToast(err?.message || '调整排队顺序失败');
    } finally {
      setQueueBusy(false);
    }
  };

  const handleRemoveQueued = async (run: TrainingRun) => {
    if (!window.confirm(`确定将排队中的「${run.name}」移出训练队列吗？`)) return;
    setQueueBusy(true);
    try {
      await api.deleteRun(run.id, false);
      if (editingRunId === run.id) setEditingRunId(null);
      onRefreshRuns();
      showToast(`已将「${run.name}」移出训练队列`);
    } catch (err: any) {
      showToast(err?.message || '移出队列失败');
    } finally {
      setQueueBusy(false);
    }
  };

  const submitTrainingJob = async ({
    enqueueOnly = false,
    openMonitor = true,
  }: {
    enqueueOnly?: boolean;
    openMonitor?: boolean;
  }) => {
    if (activeTrainingDatasets.length === 0) {
      setError(
        sourceMode === 'tag'
          ? '请先选择一个包含语料的标签，并至少勾选 1 份数据集。'
          : '请先在「数据集」中上传或载入一份语料。'
      );
      return;
    }
    if (cfg.probeSuite && probe.mode==='rewrite' && !cfg.samplePrompt.trim()) {
      setError('多题复测需要先填写主试写的剧情初稿'); return;
    }
    if (cfg.probeSuite && probe.mode==='rewrite') {
      try { rewriteSuite(cfg); } catch (err) {
        setError(err instanceof Error ? err.message : '请检查复测题'); return;
      }
    }
    if (cfg.samplePrompt.trim() && probe.mode === 'rewrite' && probe.error) {
      setError(probe.error);
      return;
    }
    if (cfg.trainMethod === 'dpo_lora') {
      const nonDpo = activeTrainingDatasets.filter((d) => d.format !== 'dpo_preference');
      if (nonDpo.length > 0) {
        setError(
          `DPO 偏好对齐要求全部所选数据集均为 dpo_preference 格式（不匹配：${nonDpo
            .slice(0, 3)
            .map((d) => d.name)
            .join('、')}）。`
        );
        return;
      }
    }
    if (startFrom === 'resume' && !selectedResumeAdapter) {
      setError(
        cfg.trainMethod === 'full_ft'
          ? '当前没有可用于全参继续训练的已保存全参模型版本；请先完成全参训练或切回「从底座模型从头训」。'
          : '请先选择一个已训练成功的模型版本再发起继续训练。'
      );
      return;
    }
    setSubmitting(true);
    setError(null);
    try {
      const cleanBase =
        startFrom === 'resume' && selectedResumeAdapter
          ? selectedResumeAdapter.baseModel
          : baseModel.trim() || DEFAULT_BASE_MODEL;
      const defaultLabel =
        sourceMode === 'tag' && selectedTag
          ? `${selectedTag}-${activeTrainingDatasets.length}合集`
          : activeTrainingDatasets[0].name;
      const finalName =
        runName.trim() ||
        (startFrom === 'resume' && selectedResumeAdapter
          ? `${selectedResumeAdapter.name}-续训-${new Date().toTimeString().slice(0, 5).replace(':', '')}`
          : `${defaultLabel}-${cfg.trainMethod}-${new Date().toTimeString().slice(0, 5).replace(':', '')}`);

      const payload = {
        ...(sourceMode === 'tag'
          ? { datasetTag: selectedTag, datasetIds: activeTrainingDatasets.map((d) => d.id) }
          : { datasetId: activeTrainingDatasets[0].id }),
        name: finalName,
        baseModel: cleanBase,
        trainMethod: cfg.trainMethod,
        ...(startFrom === 'resume' && selectedResumeAdapter
          ? { resumeFromAdapterId: selectedResumeAdapter.id }
          : {}),
        config: cfg,
      };

      if (editingRunId) {
        const res = await api.updateQueuedRun(editingRunId, payload);
        setEditingRunId(null);
        setRunName('');
        onRefreshRuns();
        showToast(`已保存排队预设「${res.run.name}」的修改`);
        return;
      }

      const res = await api.createRun({ ...payload, enqueueOnly });
      onQueuePausedChange(res.queuePaused);

      if (res.run.status === 'running') {
        showToast(`已立即启动训练任务「${res.run.name}」`);
      } else if (res.queuePaused) {
        showToast(
          `「${res.run.name}」已加入预设队列第 #${res.run.queuePosition || 1} 位（自动拉起已暂停，配好全部任务后可一键启动）`
        );
      } else if (runningRuns.length > 0) {
        showToast(
          `「${res.run.name}」已排在第 #${res.run.queuePosition || 1} 位，上一个训练结束后将自动开始`
        );
      } else {
        showToast(`「${res.run.name}」已排在第 #${res.run.queuePosition || 1} 位，训练节点就绪后将自动开始`);
      }

      if (!openMonitor) {
        setRunName('');
      }
      onRunCreated(res.run.id, openMonitor);
    } catch (err: any) {
      setError(err?.message || (editingRunId ? '保存排队修改失败' : '创建训练任务失败'));
    } finally {
      setSubmitting(false);
    }
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (editingRunId) {
      await submitTrainingJob({ openMonitor: false });
      return;
    }
    const willQueueNow = runningRuns.length > 0 || queuePaused || onlineTrainWorkers.length === 0;
    await submitTrainingJob({ enqueueOnly: false, openMonitor: !willQueueNow });
  };

  const onlineTrainWorkers = workers.filter((w) => w.role === 'both' || w.role === 'train');
  const effectiveBatch = cfg.batchSize * cfg.gradAccum;
  const isFullFt = cfg.trainMethod === 'full_ft';
  const isDpo = cfg.trainMethod === 'dpo_lora';
  const currentMethodMeta = TRAIN_METHOD_OPTIONS.find((m) => m.id === cfg.trainMethod);
  const willQueueDirectly = runningRuns.length > 0 || queuePaused || onlineTrainWorkers.length === 0;
  const showQueuePanel = runningRuns.length > 0 || queuedRuns.length > 0 || queuePaused;

  return (
    <div className="page-scroll">
      <div className="page-container page-container--narrow">
        <header className="page-header">
          <div>
            <h1 className="page-title">模型后训练配置</h1>
            <p className="page-desc">
              默认底座为 {DEFAULT_BASE_MODEL}、默认方法为 SFT LoRA，均不锁定。可任选全员数据集与开源底座，训完后自动入库供全员推理对比。
            </p>
          </div>
          <div className="worker-pill-static">
            <span
              className={`status-dot ${
                onlineTrainWorkers.length > 0 ? 'status-dot--ok' : 'status-dot--warn'
              }`}
            />
            <span>
              {onlineTrainWorkers.length > 0
                ? `${onlineTrainWorkers.length} 台训练节点在线 (${onlineTrainWorkers[0].gpuName})`
                : '当前无训练节点在线（任务将先排队，开卡即自动拉起）'}
            </span>
          </div>
        </header>

        {error && (
          <div className="error-card" role="alert">
            <div style={{ display: 'flex', gap: 8 }}>
              <WarningCircle size={16} style={{ color: 'var(--status-error)', flexShrink: 0, marginTop: 2 }} />
              <span>{error}</span>
            </div>
          </div>
        )}

        {showQueuePanel && (
          <section className="panel train-queue-panel" aria-label="训练调度队列">
            <div className="panel-head">
              <div className="train-queue-head-left">
                <h2 className="panel-title">训练调度队列</h2>
                <span className="panel-meta tabular">
                  {runningRuns.length > 0 ? `${runningRuns.length} 运行中` : '当前空闲'}
                  {' · '}
                  {queuedRuns.length} 个待执行
                  {queuePaused ? ' · 自动接续已暂停' : ' · 前序结束后自动启动'}
                </span>
              </div>
              <div className="toolbar-group">
                <button
                  type="button"
                  className={queuePaused && queuedRuns.length > 0 && runningRuns.length === 0 ? 'btn btn--primary' : 'btn'}
                  style={{ height: 28, padding: '0 10px', fontSize: 12 }}
                  disabled={queueBusy}
                  onClick={handleToggleQueuePaused}
                >
                  {queuePaused ? <Play size={12} weight="fill" /> : <Pause size={12} weight="fill" />}
                  <span>
                    {queuePaused
                      ? runningRuns.length === 0 && queuedRuns.length > 0
                        ? '启动队列'
                        : '恢复自动接续'
                      : '暂停自动接续'}
                  </span>
                </button>
                <button
                  type="button"
                  className="link-btn"
                  onClick={() => onOpenMonitorRun(runningRuns[0]?.id || queuedRuns[0]?.id)}
                >
                  查看监测 →
                </button>
              </div>
            </div>

            <div className="train-queue-list">
              {runningRuns.map((run) => {
                const pct =
                  run.totalSteps > 0 ? Math.min(100, Math.round((run.currentStep / run.totalSteps) * 100)) : 0;
                return (
                  <div
                    key={run.id}
                    className="train-queue-row is-running"
                    role="button"
                    tabIndex={0}
                    onClick={() => onOpenMonitorRun(run.id)}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter' || e.key === ' ') {
                        e.preventDefault();
                        onOpenMonitorRun(run.id);
                      }
                    }}
                  >
                    <div className="train-queue-row-main">
                      <span className="queue-pos-badge queue-pos-badge--live">
                        <span
                          className={`status-dot ${run.stopping ? 'status-dot--warn' : 'status-dot--streaming'}`}
                        />
                        <span>{run.stopping ? '停止保存中' : '运行中'}</span>
                      </span>
                      <span className="train-queue-name">{run.name}</span>
                      <span className="model-tag">{METHOD_SHORT_LABELS[run.trainMethod] || run.trainMethod}</span>
                      <span className="panel-meta mono tabular">
                        Step {run.currentStep}/{run.totalSteps || '—'} ({pct}%)
                        {run.latestLoss != null ? ` · loss ${run.latestLoss.toFixed(3)}` : ''}
                      </span>
                    </div>
                    <div className="train-queue-row-actions">
                      <span className="panel-meta">{run.datasetName}</span>
                      <ArrowRight size={13} style={{ color: 'var(--text-muted)' }} />
                    </div>
                  </div>
                );
              })}

              {queuedRuns.map((run, idx) => {
                const canManage = run.isOwner || currentUser.role === 'admin';
                const isEditingThis = editingRunId === run.id;
                const lrText = run.config?.learningRate != null ? run.config.learningRate.toExponential(1) : '—';
                const epText =
                  run.config?.maxSteps && run.config.maxSteps > 0
                    ? `${run.config.maxSteps} 步`
                    : `${run.config?.epochs ?? '—'} ep`;
                return (
                  <div
                    key={run.id}
                    className={`train-queue-row ${isEditingThis ? 'is-editing' : ''}`}
                  >
                    <div className="train-queue-row-main">
                      <span className="queue-pos-badge mono tabular">#{run.queuePosition ?? idx + 1}</span>
                      <span className="train-queue-name">{run.name}</span>
                      <span className="model-tag">{METHOD_SHORT_LABELS[run.trainMethod] || run.trainMethod}</span>
                      <span className="panel-meta mono tabular">
                        {run.trainMethod !== 'full_ft' && run.config?.loraR ? `r=${run.config.loraR} · ` : ''}
                        lr {lrText} · {epText} · len {run.config?.cutoffLen ?? 4096}
                      </span>
                    </div>
                    <div className="train-queue-row-actions">
                      <span className="panel-meta train-queue-ds" title={run.datasetName}>
                        {run.datasetName}
                      </span>
                      {canManage && (
                        <>
                          <button
                            type="button"
                            className="icon-btn"
                            style={{ width: 24, height: 24 }}
                            disabled={queueBusy || idx === 0}
                            onClick={() => handleReorderQueued(run.id, 'up')}
                            title="上移一位"
                            aria-label={`上移 ${run.name}`}
                          >
                            <ArrowUp size={13} />
                          </button>
                          <button
                            type="button"
                            className="icon-btn"
                            style={{ width: 24, height: 24 }}
                            disabled={queueBusy || idx === queuedRuns.length - 1}
                            onClick={() => handleReorderQueued(run.id, 'down')}
                            title="下移一位"
                            aria-label={`下移 ${run.name}`}
                          >
                            <ArrowDown size={13} />
                          </button>
                          <button
                            type="button"
                            className="icon-btn"
                            style={{ width: 24, height: 24 }}
                            disabled={queueBusy}
                            onClick={() => loadQueuedRunIntoForm(run)}
                            title="加载到下方修改预设参数"
                            aria-label={`编辑 ${run.name}`}
                          >
                            <PencilSimple size={13} />
                          </button>
                          <button
                            type="button"
                            className="icon-btn"
                            style={{ width: 24, height: 24 }}
                            disabled={queueBusy}
                            onClick={() => handleRemoveQueued(run)}
                            title="移出队列"
                            aria-label={`移出 ${run.name}`}
                          >
                            <Trash size={13} />
                          </button>
                        </>
                      )}
                    </div>
                  </div>
                );
              })}

              {queuedRuns.length === 0 && (
                <div className="train-queue-empty">
                  在下方配置好下一轮训练参数后点「加入排队队列」，当前训练结束后会自动衔接执行。
                </div>
              )}
            </div>
          </section>
        )}

        {editingRun && (
          <div className="queue-edit-banner" role="status">
            <div style={{ display: 'flex', alignItems: 'center', gap: 8, minWidth: 0 }}>
              <PencilSimple size={15} style={{ flexShrink: 0 }} />
              <span>
                正在编辑排队任务 <strong>#{editingRun.queuePosition ?? 1} {editingRun.name}</strong>，修改完成后点击下方「保存排队修改」。
              </span>
            </div>
            <button
              type="button"
              className="btn"
              style={{ height: 26, padding: '0 9px', fontSize: 12, flexShrink: 0 }}
              onClick={() => {
                setEditingRunId(null);
                setRunName('');
              }}
            >
              <X size={12} />
              <span>取消编辑</span>
            </button>
          </div>
        )}

        <form className="train-form" onSubmit={handleSubmit}>
          {/* Post-training method selector */}
          <section className="panel">
            <div className="panel-head">
              <h2 className="panel-title">后训练方法（插件化策略）</h2>
              <span className="panel-meta">{currentMethodMeta?.desc}</span>
            </div>
            <div className="segmented">
              {TRAIN_METHOD_OPTIONS.map((m) => (
                <button
                  key={m.id}
                  type="button"
                  className={`segmented-item ${cfg.trainMethod === m.id ? 'is-active' : ''}`}
                  onClick={() => handleSelectMethod(m.id)}
                >
                  {m.label}
                </button>
              ))}
            </div>

            {isFullFt && (
              <div className="subpanel" style={{ marginTop: 12 }}>
                <p className="field-hint" style={{ marginBottom: 8 }}>
                  全参数微调产物约 16–56 GB，推荐在「节点与权限」提前配置 S3/阿里云 OSS、HF 私有库或共享目录（shared_fs），以支持双卡跨节点直读。
                </p>
                <label className="check-pill" style={{ display: 'inline-flex' }}>
                  <input
                    type="checkbox"
                    checked={cfg.allowLocalFullModelCache}
                    onChange={(e) => patchCfg('allowLocalFullModelCache', e.target.checked)}
                  />
                  <span>仅保存在训练卡本地缓存（单卡 both 模式可用，不走云端同步）</span>
                </label>
              </div>
            )}
          </section>

          {/* GPU Preset Bar (RTX 5090 32GB only) */}
          <section className="panel">
            <div className="panel-head">
              <h2 className="panel-title">训练卡预设</h2>
              <span className="panel-meta">按当前 RTX 5090 32GB 训练卡校准，下方仍可微调任意参数</span>
            </div>
            <div className="preset-strip">
              {GPU_TRAINING_PRESETS.map((p) => (
                <button
                  key={p.id}
                  type="button"
                  className={`preset-btn ${activePreset === p.id ? 'is-active' : ''}`}
                  onClick={() => applyPreset(p.id)}
                >
                  <span className="preset-btn-title">{p.label}</span>
                  <span className="preset-btn-meta mono">{p.meta}</span>
                </button>
              ))}
            </div>
          </section>

          {/* Basic Setup */}
          <section className="panel">
            <div className="panel-head">
              <h2 className="panel-title">语料与底座模型</h2>
              <div className="segmented" style={{ width: 'auto' }}>
                <button
                  type="button"
                  className={`segmented-item ${sourceMode === 'single' ? 'is-active' : ''}`}
                  onClick={() => setSourceMode('single')}
                >
                  单份语料
                </button>
                <button
                  type="button"
                  className={`segmented-item ${sourceMode === 'tag' ? 'is-active' : ''}`}
                  onClick={() => setSourceMode('tag')}
                >
                  按统一标签合并
                </button>
              </div>
            </div>

            {sourceMode === 'tag' ? (
              <div className="form-stack" style={{ marginBottom: 12 }}>
                {teamTagGroups.length === 0 ? (
                  <div className="subpanel">
                    <p className="field-hint" style={{ marginBottom: 8 }}>
                      当前还没有带标签的语料。先去「数据集」页面勾选多份语料点击「批量标签」打上统一标签，即可在此一键合并进同一轮训练集。
                    </p>
                    <button type="button" className="btn" onClick={onGoDatasets}>
                      前往「数据集」打标签
                    </button>
                  </div>
                ) : (
                  <>
                    <div className="field-group">
                      <label className="field-label">选择统一标签（自动合并该标签下的全部语料）</label>
                      <div className="tag-filter-bar" style={{ marginBottom: 0, paddingBottom: 0, borderBottom: 'none' }}>
                        {teamTagGroups.map(([tag, list]) => {
                          const totalCnt = list.reduce((acc, item) => acc + item.sampleCount, 0);
                          return (
                            <button
                              key={tag}
                              type="button"
                              className={`tag-filter-pill ${selectedTag === tag ? 'is-active' : ''}`}
                              onClick={() => {
                                setSelectedTag(tag);
                                setExcludedTagDatasetIds([]);
                              }}
                            >
                              <Tag size={10} />
                              <span>{tag}</span>
                              <span className="tabular">
                                ({list.length} 份 · {totalCnt} 条)
                              </span>
                            </button>
                          );
                        })}
                      </div>
                    </div>

                    {tagMatchedDatasets.length > 0 && (
                      <div className="subpanel form-stack" style={{ gap: 6 }}>
                        <div className="field-label-row">
                          <span className="field-label">
                            已合并 #{selectedTag}：纳入 {activeTagDatasets.length} / {tagMatchedDatasets.length} 份 · 共{' '}
                            {totalMergedSamples.toLocaleString()} 条样本（{totalMergedChars.toLocaleString()} 字）
                          </span>
                        </div>
                        <div className="train-tag-ds-list">
                          {tagMatchedDatasets.map((ds) => {
                            const included = !excludedTagDatasetIds.includes(ds.id);
                            return (
                              <label key={ds.id} className="train-tag-ds-row">
                                <input
                                  type="checkbox"
                                  className="ds-row-check"
                                  checked={included}
                                  onChange={() =>
                                    setExcludedTagDatasetIds((prev) =>
                                      prev.includes(ds.id) ? prev.filter((id) => id !== ds.id) : [...prev, ds.id]
                                    )
                                  }
                                />
                                <span className="train-tag-ds-name">{ds.name}</span>
                                <span className="model-tag">{ds.format}</span>
                                <span className="panel-meta tabular" style={{ marginLeft: 'auto' }}>
                                  {ds.sampleCount} 条 · {ds.totalChars.toLocaleString()} 字
                                </span>
                              </label>
                            );
                          })}
                        </div>
                      </div>
                    )}
                  </>
                )}

                <div className="field-group">
                  <label className="field-label" htmlFor="run-name">
                    训练任务 / 产出模型命名
                  </label>
                  <input
                    id="run-name"
                    className="minimal-input"
                    value={runName}
                    onChange={(e) => setRunName(e.target.value)}
                    placeholder="留空自动按标签与方法生成"
                  />
                </div>
              </div>
            ) : (
            <div className="form-row-2">
              <div className="field-group">
                <label className="field-label">选择团队训练集（支持复用协作者语料）</label>
                {datasets.length === 0 ? (
                  <button type="button" className="btn" onClick={onGoDatasets}>
                    前往「数据集」导入语料
                  </button>
                ) : (
                  <div className="popover-anchor" ref={dsMenuRef}>
                    <button
                      type="button"
                      className="select-btn"
                      onClick={() => setDsMenuOpen((v) => !v)}
                      aria-expanded={dsMenuOpen}
                    >
                      <span className="select-btn-text">
                        {selectedDataset
                          ? `${selectedDataset.name}（${selectedDataset.ownerName} · ${selectedDataset.sampleCount} 条 · ${selectedDataset.format}）`
                          : '请选择数据集'}
                      </span>
                      <CaretDown size={13} style={{ color: 'var(--text-muted)', flexShrink: 0 }} />
                    </button>
                    {dsMenuOpen && (
                      <div className="popover" style={{ width: '100%' }} role="listbox">
                        <div className="popover-list">
                          {datasets.map((ds) => (
                            <button
                              key={ds.id}
                              type="button"
                              role="option"
                              aria-selected={ds.id === selectedDatasetId}
                              className={`option-row ${ds.id === selectedDatasetId ? 'is-selected' : ''}`}
                              onClick={() => {
                                setSelectedDatasetId(ds.id);
                                setDsMenuOpen(false);
                              }}
                            >
                              <div className="option-top">
                                <span>{ds.name}</span>
                                {ds.id === selectedDatasetId && <Check size={13} />}
                              </div>
                              <span className="option-meta">
                                上传者：{ds.ownerName} · {ds.format} · {ds.sampleCount} 条 · 均长 {ds.avgChars} 字
                                {ds.tags && ds.tags.length > 0 ? ` · #${ds.tags.join(' #')}` : ''}
                              </span>
                            </button>
                          ))}
                        </div>
                      </div>
                    )}
                  </div>
                )}
              </div>

              <div className="field-group">
                <label className="field-label" htmlFor="run-name">
                  训练任务 / 产出模型命名
                </label>
                <input
                  id="run-name"
                  className="minimal-input"
                  value={runName}
                  onChange={(e) => setRunName(e.target.value)}
                  placeholder="留空自动按数据集与方法生成"
                />
              </div>
            </div>
            )}

            <div className="field-group" style={{ marginTop: 14 }}>
              <div className="field-label-row">
                <label className="field-label">训练起点</label>
                <span className="panel-meta">
                  {startFrom === 'resume'
                    ? '基于已有权重继续微调并产出新版本（不覆盖原版本），建议调低学习率至 2e-5 ～ 4e-5'
                    : '从原始开源底座从头开始训练'}
                </span>
              </div>
              <div className="segmented">
                <button
                  type="button"
                  className={`segmented-item ${startFrom === 'base' ? 'is-active' : ''}`}
                  onClick={() => handleSwitchStartFrom('base')}
                >
                  从底座模型从头训
                </button>
                <button
                  type="button"
                  className={`segmented-item ${startFrom === 'resume' ? 'is-active' : ''}`}
                  onClick={() => handleSwitchStartFrom('resume')}
                >
                  在已训练版本上继续训（{compatibleAdapters.length}）
                </button>
              </div>
            </div>

            {startFrom === 'resume' && (
              <div className="subpanel form-stack" style={{ marginTop: 10 }}>
                {compatibleAdapters.length === 0 ? (
                  <p className="field-hint">
                    {isFullFt
                      ? '暂无可续训的全参数模型版本（全参微调只能从全参版本继续；若要在 LoRA 版本上续训，请先切换到 SFT / CPT / DPO LoRA）。'
                      : '当前还没有已训练完成的模型版本，先完成一轮训练后即可在此选择继续微调。'}
                  </p>
                ) : (
                  <div className="field-group">
                    <label className="field-label">选择要继续训练的源版本（支持 SFT→SFT 加语料、CPT→SFT、SFT→DPO）</label>
                    <div className="popover-anchor" ref={resumeMenuRef}>
                      <button
                        type="button"
                        className="select-btn"
                        onClick={() => setResumeMenuOpen((v) => !v)}
                        aria-expanded={resumeMenuOpen}
                      >
                        <span className="select-btn-text">
                          {selectedResumeAdapter
                            ? `${selectedResumeAdapter.name}（${selectedResumeAdapter.ownerName} · ${selectedResumeAdapter.baseModel}${
                                selectedResumeAdapter.finalLoss != null
                                  ? ` · loss ${selectedResumeAdapter.finalLoss.toFixed(3)}`
                                  : ''
                              }）`
                            : '请选择已训练版本'}
                        </span>
                        <CaretDown size={14} />
                      </button>
                      {resumeMenuOpen && (
                        <div className="popover" style={{ width: '100%' }}>
                          <div className="popover-list">
                            {compatibleAdapters.map((ad) => (
                              <button
                                key={ad.id}
                                type="button"
                                className={`option-row ${ad.id === selectedResumeAdapter?.id ? 'is-selected' : ''}`}
                                onClick={() => handleSelectResumeAdapter(ad)}
                              >
                                <div className="option-top">
                                  <span className="option-top-left">
                                    <span>{ad.name}</span>
                                    <span className="model-tag model-tag--lora">
                                      {ad.artifactType === 'full' ? 'Full-FT' : ad.trainMethod}
                                    </span>
                                    <span className="model-tag">{ad.ownerName}</span>
                                  </span>
                                  {ad.id === selectedResumeAdapter?.id && <Check size={13} />}
                                </div>
                                <span className="option-desc mono">
                                  底座 {ad.baseModel}
                                  {ad.finalLoss != null ? ` · loss ${ad.finalLoss.toFixed(3)}` : ''}
                                  {ad.sizeMb != null ? ` · ${ad.sizeMb} MB` : ''}
                                </span>
                              </button>
                            ))}
                          </div>
                        </div>
                      )}
                    </div>
                  </div>
                )}
              </div>
            )}

            <div className="form-row-2" style={{ marginTop: 12 }}>
              <div className="field-group">
                <label className="field-label" htmlFor="base-model">
                  {startFrom === 'resume' && selectedResumeAdapter
                    ? '底座模型 ID（已自动锁定与源版本一致）'
                    : '底座模型 ID（任意 HF 仓库或本地路径）'}
                </label>
                <input
                  id="base-model"
                  className="minimal-input mono"
                  value={baseModel}
                  onChange={(e) => setBaseModel(e.target.value)}
                  disabled={startFrom === 'resume' && Boolean(selectedResumeAdapter)}
                  placeholder="Qwen/Qwen3-14B"
                />
              </div>

              {isFullFt ? (
                <div className="field-group">
                  <label className="field-label">全参微调数据目标</label>
                  <div className="segmented">
                    {(
                      [
                        ['auto', '自动识别'],
                        ['sft', 'SFT 指令'],
                        ['cpt', 'CPT 纯文本'],
                      ] as const
                    ).map(([val, label]) => (
                      <button
                        key={val}
                        type="button"
                        className={`segmented-item ${cfg.trainMode === val ? 'is-active' : ''}`}
                        onClick={() => patchCfg('trainMode', val)}
                      >
                        {label}
                      </button>
                    ))}
                  </div>
                </div>
              ) : (
                <div className="field-group">
                  <label className="field-label">对话模板思考开关</label>
                  <div className="segmented">
                    <button
                      type="button"
                      className={`segmented-item ${!cfg.qwen3Thinking ? 'is-active' : ''}`}
                      onClick={() => patchCfg('qwen3Thinking', false)}
                    >
                      直出正文（推荐小说）
                    </button>
                    <button
                      type="button"
                      className={`segmented-item ${cfg.qwen3Thinking ? 'is-active' : ''}`}
                      onClick={() => patchCfg('qwen3Thinking', true)}
                    >
                      保留思考链模板
                    </button>
                  </div>
                </div>
              )}
            </div>

            {startFrom === 'base' && (
              <div className="quick-chip-row" style={{ marginTop: 10 }}>
                {RECOMMENDED_BASE_MODELS.map((m) => (
                  <button
                    key={m.id}
                    type="button"
                    className={`chip ${baseModel === m.id ? 'is-on' : ''}`}
                    onClick={() => setBaseModel(m.id)}
                    title={m.note}
                  >
                    <span className="mono">{m.id.split('/').pop()}</span>
                  </button>
                ))}
              </div>
            )}
          </section>

          {/* Core Hyperparameters */}
          <section className="panel">
            <div className="panel-head">
              <h2 className="panel-title">核心超参数</h2>
              <span className="panel-meta mono">
                Effective Batch = {effectiveBatch}
                {isResumingLora ? ' · LoRA 结构沿用源版本' : ''}
              </span>
            </div>

            <div className="form-grid-4">
              {!isFullFt && (
                <>
                  <div className="field-group">
                    <label className="field-label" htmlFor="p-r">
                      LoRA Rank (r){isResumingLora ? '（沿用原版）' : ''}
                    </label>
                    <input
                      id="p-r"
                      type="number"
                      min={4}
                      max={256}
                      className="minimal-input mono"
                      value={cfg.loraR}
                      disabled={isResumingLora}
                      onChange={(e) => patchCfg('loraR', Number(e.target.value) || 16)}
                    />
                  </div>

                  <div className="field-group">
                    <label className="field-label" htmlFor="p-alpha">
                      LoRA Alpha{isResumingLora ? '（沿用原版）' : ''}
                    </label>
                    <input
                      id="p-alpha"
                      type="number"
                      min={4}
                      max={512}
                      className="minimal-input mono"
                      value={cfg.loraAlpha}
                      disabled={isResumingLora}
                      onChange={(e) => patchCfg('loraAlpha', Number(e.target.value) || 32)}
                    />
                  </div>
                </>
              )}

              {isDpo && (
                <div className="field-group">
                  <label className="field-label" htmlFor="p-beta">
                    DPO Beta
                  </label>
                  <input
                    id="p-beta"
                    type="number"
                    min={0.01}
                    max={1.0}
                    step={0.05}
                    className="minimal-input mono"
                    value={cfg.dpoBeta}
                    onChange={(e) => patchCfg('dpoBeta', Number(e.target.value) || 0.1)}
                  />
                </div>
              )}

              <div className="field-group">
                <label className="field-label" htmlFor="p-lr">
                  Learning Rate
                </label>
                <input
                  id="p-lr"
                  type="number"
                  step="0.00001"
                  className="minimal-input mono"
                  value={cfg.learningRate}
                  onChange={(e) => patchCfg('learningRate', Number(e.target.value) || 1e-4)}
                />
              </div>

              <div className="field-group">
                <label className="field-label" htmlFor="p-len">
                  完整序列上限（tokens）
                </label>
                <input
                  id="p-len"
                  type="number"
                  min={256}
                  max={16384}
                  step={1}
                  className="minimal-input mono"
                  value={cfg.cutoffLen}
                  onChange={(e) => patchCfg('cutoffLen', Number(e.target.value) || 4096)}
                />
                {extraction && <p className="field-hint">提炼底座 {extraction.targetModel}，当时上限 {extraction.cutoffLen}。训练前会重新核对每条样本。</p>}
                {grouping?.measured && <p className="field-hint">提炼底座 {grouping.measured.targetModel}，已计量的最长样本 {grouping.measured.maxTokens} tokens。</p>}
                {(grouping || extraction || cfg.pairedProbe || cfg.trainMethod === 'dpo_lora') &&
                  onlineTrainWorkers.length > 0 && !onlineTrainWorkers.some(w => w.workCorpus) && (
                    <p className="field-hint" role="status">训练节点版本较旧。分组、双试写和续训偏好任务会等待新版 Worker。</p>
                  )}
                <p className="field-hint">{grouping
                  ? '按作品隔离 · ' + grouping.plan.slice(0, 8) + ' · ' +
                    (grouping.stage === 'long' ? '长上下文建议先验证 8192，超长样本整条跳过' : '先分组再编码，忽略行级验证比例')
                  : '普通切分，未核对跨阶段作品重合。SFT 上限包含模板、前文、指令与正文。'}</p>
              </div>

              <div className="field-group">
                <label className="field-label" htmlFor="p-epochs">
                  Epochs
                </label>
                <input
                  id="p-epochs"
                  type="number"
                  min={0.5}
                  max={30}
                  step={0.5}
                  className="minimal-input mono"
                  value={cfg.epochs}
                  onChange={(e) => patchCfg('epochs', Number(e.target.value) || 3)}
                />
              </div>

              <div className="field-group">
                <label className="field-label" htmlFor="p-maxsteps">
                  Max Steps（-1 按 Epochs）
                </label>
                <input
                  id="p-maxsteps"
                  type="number"
                  min={-1}
                  max={50000}
                  className="minimal-input mono"
                  value={cfg.maxSteps}
                  onChange={(e) => patchCfg('maxSteps', Number(e.target.value))}
                />
              </div>

              <div className="field-group">
                <label className="field-label" htmlFor="p-bs">
                  Micro Batch Size
                </label>
                <input
                  id="p-bs"
                  type="number"
                  min={1}
                  max={32}
                  className="minimal-input mono"
                  value={cfg.batchSize}
                  onChange={(e) => patchCfg('batchSize', Math.max(1, Number(e.target.value) || 1))}
                />
              </div>

              <div className="field-group">
                <label className="field-label" htmlFor="p-ga">
                  Grad Accumulation
                </label>
                <input
                  id="p-ga"
                  type="number"
                  min={1}
                  max={128}
                  className="minimal-input mono"
                  value={cfg.gradAccum}
                  onChange={(e) => patchCfg('gradAccum', Math.max(1, Number(e.target.value) || 1))}
                />
              </div>
            </div>

            {(() => {
              const effBatch = Math.max(1, Number(cfg.batchSize) || 1) * Math.max(1, Number(cfg.gradAccum) || 1);
              const highLr = Number(cfg.learningRate) > 3e-5;
              const smallBatch = effBatch < 8;
              if (!highLr && !smallBatch) return null;
              return (
                <div className="warn-callout" role="status">
                  <WarningCircle size={16} weight="fill" className="warn-callout-icon" />
                  <div className="warn-callout-body">
                    <span className="warn-callout-title">超参数复读风险提示</span>
                    {highLr && (
                      <span>
                        当前学习率 <code className="mono">{cfg.learningRate}</code> 偏高（建议 SFT LoRA 控制在{' '}
                        <code className="mono">1e-5 ~ 3e-5</code>），过高学习率容易在前期破坏底座注意力分布并诱发复读提示词。
                      </span>
                    )}
                    {smallBatch && (
                      <span>
                        当前有效 Batch Size 为 <code className="mono">{effBatch}</code>（
                        <code className="mono">
                          {cfg.batchSize} × {cfg.gradAccum}
                        </code>
                        ，建议不少于 <code className="mono">8</code>），过小的梯度累积会放大单步噪声并降低文风稳定性。
                      </span>
                    )}
                  </div>
                </div>
              );
            })()}

            <div className="form-row-2" style={{ marginTop: 14 }}>
              <div className="field-group">
                <label className="field-label">量化与精度模式</label>
                <div className="segmented">
                  {(
                    [
                      ['4bit', 'QLoRA 4-bit NF4'],
                      ['bf16', 'BF16 全精度'],
                      ['fp16', 'FP16'],
                    ] as const
                  ).map(([val, label]) => (
                    <button
                      key={val}
                      type="button"
                      disabled={isFullFt && val === '4bit'}
                      className={`segmented-item ${cfg.precision === val ? 'is-active' : ''}`}
                      onClick={() => patchCfg('precision', val)}
                    >
                      {label}
                    </button>
                  ))}
                </div>
              </div>
            </div>
          </section>

          {/* Collapsible Expert Hyperparameters */}
          <section className="panel">
            <button
              type="button"
              className="collapse-head"
              onClick={() => setAdvancedOpen((v) => !v)}
              aria-expanded={advancedOpen}
            >
              <span className="collapse-head-left">
                {advancedOpen ? <CaretDown size={15} /> : <CaretRight size={15} />}
                <SlidersHorizontal size={15} />
                <span>高级优化器、验证集与模块参数</span>
              </span>
              <span className="panel-meta mono">
                {cfg.optim} · {cfg.lrScheduler}
                {!isFullFt ? ` · ${cfg.targetModules}` : ''}
              </span>
            </button>

            {advancedOpen && (
              <div className="collapse-body">
                <div className="form-grid-4">
                  {!isFullFt && (
                    <div className="field-group">
                      <label className="field-label" htmlFor="p-drop">
                        LoRA Dropout
                      </label>
                      <input
                        id="p-drop"
                        type="number"
                        min={0}
                        max={0.5}
                        step={0.01}
                        className="minimal-input mono"
                        value={cfg.loraDropout}
                        onChange={(e) => patchCfg('loraDropout', Number(e.target.value) || 0)}
                      />
                    </div>
                  )}

                  <div className="field-group">
                    <label className="field-label" htmlFor="p-warm">
                      Warmup Ratio
                    </label>
                    <input
                      id="p-warm"
                      type="number"
                      min={0}
                      max={0.5}
                      step={0.01}
                      className="minimal-input mono"
                      value={cfg.warmupRatio}
                      onChange={(e) => patchCfg('warmupRatio', Number(e.target.value) || 0)}
                    />
                  </div>

                  <div className="field-group">
                    <label className="field-label" htmlFor="p-wd">
                      Weight Decay
                    </label>
                    <input
                      id="p-wd"
                      type="number"
                      min={0}
                      max={0.3}
                      step={0.005}
                      className="minimal-input mono"
                      value={cfg.weightDecay}
                      onChange={(e) => patchCfg('weightDecay', Number(e.target.value) || 0)}
                    />
                  </div>

                  <div className="field-group">
                    <label className="field-label" htmlFor="p-seed">
                      Random Seed
                    </label>
                    <input
                      id="p-seed"
                      type="number"
                      className="minimal-input mono"
                      value={cfg.seed}
                      onChange={(e) => patchCfg('seed', Number(e.target.value) || 42)}
                    />
                  </div>

                  <div className="field-group">
                    <label className="field-label" htmlFor="p-val">
                      Validation Split (0–0.3)
                    </label>
                    <input
                      id="p-val"
                      type="number"
                      min={0}
                      max={0.3}
                      step={0.05}
                      className="minimal-input mono"
                      disabled={!!grouping}
                      value={cfg.valSize}
                      onChange={(e) => patchCfg('valSize', Number(e.target.value) || 0)}
                    />
                  </div>

                  <div className="field-group">
                    <label className="field-label" htmlFor="p-evals">
                      Eval Steps
                    </label>
                    <input
                      id="p-evals"
                      type="number"
                      min={1}
                      className="minimal-input mono"
                      value={cfg.evalSteps}
                      onChange={(e) => patchCfg('evalSteps', Math.max(1, Number(e.target.value) || 10))}
                    />
                  </div>

                  <div className="field-group">
                    <label className="field-label" htmlFor="p-logs">
                      Logging Steps
                    </label>
                    <input
                      id="p-logs"
                      type="number"
                      min={1}
                      className="minimal-input mono"
                      value={cfg.loggingSteps}
                      onChange={(e) => patchCfg('loggingSteps', Math.max(1, Number(e.target.value) || 1))}
                    />
                  </div>

                  {!isFullFt && (
                    <div className="field-group">
                      <label className="field-label" htmlFor="p-tm">
                        Target Modules{isResumingLora ? '（沿用原版）' : ''}
                      </label>
                      <input
                        id="p-tm"
                        className="minimal-input mono"
                        value={cfg.targetModules}
                        disabled={isResumingLora}
                        onChange={(e) => patchCfg('targetModules', e.target.value)}
                        placeholder="all-linear 或 q_proj,k_proj,v_proj,o_proj"
                      />
                    </div>
                  )}

                  <div className="field-group">
                    <label className="field-label" htmlFor="p-neft">
                      NEFTune 噪声 (防复读, 0=关)
                    </label>
                    <input
                      id="p-neft"
                      type="number"
                      min={0}
                      max={15}
                      step={1}
                      className="minimal-input mono"
                      value={cfg.neftuneNoiseAlpha ?? 5}
                      onChange={(e) => patchCfg('neftuneNoiseAlpha', Math.max(0, Number(e.target.value) || 0))}
                    />
                  </div>

                  <div className="field-group">
                    <label className="field-label" htmlFor="p-es">
                      早停耐心值 (Eval 次数, 0=关)
                    </label>
                    <input
                      id="p-es"
                      type="number"
                      min={0}
                      max={20}
                      step={1}
                      className="minimal-input mono"
                      value={cfg.earlyStoppingPatience ?? 3}
                      onChange={(e) => patchCfg('earlyStoppingPatience', Math.max(0, Number(e.target.value) || 0))}
                    />
                  </div>
                </div>

                <div className="form-row-2" style={{ marginTop: 12 }}>
                  <div className="field-group">
                    <label className="field-label">LR Scheduler</label>
                    <div className="popover-anchor" ref={schedMenuRef}>
                      <button
                        type="button"
                        className="select-btn mono"
                        onClick={() => setSchedMenuOpen((v) => !v)}
                      >
                        <span>{cfg.lrScheduler}</span>
                        <CaretDown size={13} />
                      </button>
                      {schedMenuOpen && (
                        <div className="popover" style={{ width: '100%' }}>
                          <div className="popover-list">
                            {(['cosine', 'linear', 'constant_with_warmup'] as const).map((s) => (
                              <button
                                key={s}
                                type="button"
                                className={`option-row ${cfg.lrScheduler === s ? 'is-selected' : ''}`}
                                onClick={() => {
                                  patchCfg('lrScheduler', s);
                                  setSchedMenuOpen(false);
                                }}
                              >
                                <div className="option-top mono">
                                  <span>{s}</span>
                                  {cfg.lrScheduler === s && <Check size={13} />}
                                </div>
                              </button>
                            ))}
                          </div>
                        </div>
                      )}
                    </div>
                  </div>

                  <div className="field-group">
                    <label className="field-label">Optimizer</label>
                    <div className="popover-anchor" ref={optimMenuRef}>
                      <button
                        type="button"
                        className="select-btn mono"
                        onClick={() => setOptimMenuOpen((v) => !v)}
                      >
                        <span>{cfg.optim}</span>
                        <CaretDown size={13} />
                      </button>
                      {optimMenuOpen && (
                        <div className="popover" style={{ width: '100%' }}>
                          <div className="popover-list">
                            {(['paged_adamw_8bit', 'adamw_torch', 'adafactor'] as const).map((o) => (
                              <button
                                key={o}
                                type="button"
                                className={`option-row ${cfg.optim === o ? 'is-selected' : ''}`}
                                onClick={() => {
                                  patchCfg('optim', o);
                                  setOptimMenuOpen(false);
                                }}
                              >
                                <div className="option-top mono">
                                  <span>{o}</span>
                                  {cfg.optim === o && <Check size={13} />}
                                </div>
                              </button>
                            ))}
                          </div>
                        </div>
                      )}
                    </div>
                  </div>
                </div>

                <div className="check-grid">
                  <label className="check-pill">
                    <input
                      type="checkbox"
                      checked={cfg.gradientCheckpoint}
                      onChange={(e) => patchCfg('gradientCheckpoint', e.target.checked)}
                    />
                    <span>Gradient Checkpointing（省显存）</span>
                  </label>
                  {!isFullFt && (
                    <label className="check-pill">
                      <input
                        type="checkbox"
                        checked={cfg.loadBestModelAtEnd !== false}
                        onChange={(e) => patchCfg('loadBestModelAtEnd', e.target.checked)}
                      />
                      <span>按 Eval Loss 自动回滚最优权重（防过拟合）</span>
                    </label>
                  )}
                  {!isFullFt && (
                    <>
                      <label className="check-pill">
                        <input
                          type="checkbox"
                          checked={cfg.useRslora}
                          onChange={(e) => patchCfg('useRslora', e.target.checked)}
                        />
                        <span>启用 rsLoRA</span>
                      </label>
                      <label className="check-pill">
                        <input
                          type="checkbox"
                          checked={cfg.useDora}
                          onChange={(e) => patchCfg('useDora', e.target.checked)}
                        />
                        <span>启用 DoRA</span>
                      </label>
                    </>
                  )}
                  {!isDpo && (
                    <label className="check-pill">
                      <input
                        type="checkbox"
                        checked={cfg.packing}
                        onChange={(e) => patchCfg('packing', e.target.checked)}
                      />
                      <span>Sequence Packing（CPT 长文拼接）</span>
                    </label>
                  )}
                </div>
              </div>
            )}
          </section>

          {/* Periodic Prose Probe */}
          <section className="panel">
            <div className="panel-head">
              <h2 className="panel-title">训练期固定试写观测</h2>
              {grouping && ['cpt','sft'].includes(grouping.stage) && <button type="button" className="btn btn-ghost" onClick={()=>{
                const sft=grouping.stage==='sft';
                setCfg(c=>({...c, trainMethod:sft?'sft_lora':'cpt_lora',trainMode:sft?'sft':'cpt',
                  precision:'4bit',epochs:1,maxSteps:-1,batchSize:1,gradAccum:sft?8:4,packing:!sft,
                  cutoffLen:sft?Math.max(1800,grouping.measured?.maxTokens||0):2048,learningRate:sft?1e-5:3e-5,
                  loraR:16,loraAlpha:16,loraDropout:.05,neftuneNoiseAlpha:sft?5:0,loadBestModelAtEnd:false,
                  earlyStoppingPatience:0,saveSteps:sft?10:30,retainSnapshots:true,evalSteps:sft?10:30,
                  sampleSteps:sft?10:30,pairedProbe:sft,probeSuite:sft && !!c.probeSuite,
                }));
              }}>套用分组一轮参数</button>}
              <span className="panel-meta">每隔 N 步自动用同一段题干试写，在监测页直观对比文风演化</span>
            </div>

            {probe.sft && (
              <div className="probe-settings">
                <label className="field-group">
                  <span className="field-label">试写方式</span>
                  <select className="minimal-input" value={cfg.probeMode || 'auto'}
                    onChange={e => patchCfg('probeMode',e.target.value as TrainingConfig['probeMode'])}>
                    <option value="auto">自动 · {probe.mode === 'rewrite' ? '方案 A 改写' : probe.mode === 'creative' ? '自由创作' : '剧情细纲'}</option>
                    <option value="rewrite">方案 A 改写</option>
                    <option value="creative">自由创作</option>
                  </select>
                </label>
                {probe.mode === 'rewrite' && <>
                  <label className="field-group">
                    <span className="field-label">本段目标字数</span>
                    <input className="minimal-input mono" type="number" min={1} step={1}
                      value={cfg.probeTarget ?? ''} placeholder={String(probe.targetChars)}
                      onChange={e => patchCfg('probeTarget',e.target.value ? Number(e.target.value) : undefined)} />
                  </label>
                  <label className="field-group">
                    <span className="field-label">叙事人称</span>
                    <select className="minimal-input" value={cfg.probePov || ''}
                      onChange={e => patchCfg('probePov',e.target.value)}>
                      <option value="">自动识别</option>
                      {['第一人称','第二人称','第三人称'].map(pov => <option key={pov}>{pov}</option>)}
                    </select>
                  </label>
                  <label className="field-group">
                    <span className="field-label">段落位置</span>
                    <select className="minimal-input" value={cfg.probeSceneEnd === false ? 'middle' : 'end'}
                      onChange={e => patchCfg('probeSceneEnd',e.target.value === 'end')}>
                      <option value="end">幕末停笔</option>
                      <option value="middle">幕中衔接</option>
                    </select>
                  </label>
                  <label className="field-group probe-wide">
                    <span className="field-label">目标文风（选填）</span>
                    <textarea className="minimal-textarea" rows={2} value={cfg.probeStyle ?? ''} placeholder="与写作页填相同的文风，留空则不指定"
                      onChange={e => patchCfg('probeStyle',e.target.value)} />
                  </label>
                  <label className="field-group probe-wide">
                    <span className="field-label">前文末尾（选填，取最后 160 字）</span>
                    <textarea className="minimal-textarea" rows={2} value={cfg.probeTail ?? ''}
                      placeholder="续写时粘贴上一段已定稿正文" onChange={e => patchCfg('probeTail',e.target.value)} />
                  </label>
                </>}
              </div>
            )}
            <div className="form-row-probe">
              <div className="field-group" style={{ flex: 1, minWidth: 0, width: '100%' }}>
                <label className="field-label" htmlFor="p-sample-prompt">
                  {probe.mode === 'rewrite' ? '本段剧情初稿' : '固定试写题干'}（留空则不采样）
                </label>
                <textarea
                  id="p-sample-prompt"
                  className="minimal-textarea"
                  rows={4}
                  value={cfg.samplePrompt}
                  onChange={(e) => patchCfg('samplePrompt', e.target.value)}
                  placeholder={probe.mode === 'rewrite'
                    ? '填入当前作品之外的一段剧情，交代人物、行动顺序和本段结束的位置。'
                    : '写深夜大雾中人物推开旧修船棚木门时的动作与对白。'}
                />
                <p className="field-hint">
                  {probe.mode === 'rewrite'
                    ? '直接贴一段剧情，也可用旧版初稿标签。只试写方案 A 的首轮改写，完整输入超过 2048 tokens 会跳过并记入日志。'
                    : probe.mode === 'creative' ? '直接填创作要求。自动模式会根据数据集预览和初稿标签识别改写任务。'
                    : '直接填写试写题干。'}
                </p>
              </div>
              <div className="field-group" style={{ width: 150 }}>
                <label className="field-label" htmlFor="p-sample-steps">
                  采样间隔（步）
                </label>
                <input
                  id="p-sample-steps"
                  type="number"
                  min={0}
                  className="minimal-input mono"
                  value={cfg.sampleSteps}
                  onChange={(e) => patchCfg('sampleSteps', Math.max(0, Number(e.target.value) || 0))}
                />
              </div>
            </div>
            {cfg.samplePrompt.trim() && probe.mode === 'rewrite' && (probe.error
              ? <p role="alert" className="field-hint">{probe.error}</p>
              : <details className="probe-preview">
                  <summary>查看实际改写提示词 · 最多生成 {probe.request.maxTokens} tokens</summary>
                  {probe.request.messages.map(msg => <div key={msg.role}>
                    <strong>{msg.role}</strong>
                    <pre>{msg.content}</pre>
                  </div>)}
                </details>)}
            {cfg.samplePrompt.trim() && probe.mode !== 'legacy' && onlineTrainWorkers.length > 0 &&
              !onlineTrainWorkers.some(w => w.rewriteProbe) &&
              <p className="field-hint" role="status">当前节点不支持新版试写模板，任务会等待兼容节点上线。</p>}
            <label className="field-hint" style={{display:'flex',alignItems:'center',gap:8,minHeight:44}}>
              <input type="checkbox" checked={!!cfg.pairedProbe}
                onChange={e => patchCfg('pairedProbe',e.target.checked)} />
              同种子双试写，比较原始采样与写作参数（LoRA 0.65、DRY 0.8）。每次多生成一篇。
            </label>
            {probe.mode === 'rewrite' && <label className="field-hint" style={{display:'flex',alignItems:'center',gap:8,minHeight:44}}>
              <input type="checkbox" checked={!!cfg.probeSuite} onChange={e=>patchCfg('probeSuite',e.target.checked)} />
              多题复测 · 导出时用两个种子复测主试写和两道附加题，增加约 5～6 次生成。需填写主试写初稿。
            </label>}
            {probe.mode === 'rewrite' && cfg.probeSuite && <>
              <label className="field-group">
                <span className="field-label">每隔几次固定试写复测一组（0 仅在导出时）</span>
                <input type="number" min={0} max={10000} step={1} className="minimal-input"
                  value={cfg.probeSuiteInterval??0}
                  onChange={e=>patchCfg('probeSuiteInterval',Math.min(10000,Math.max(0,Math.trunc(Number(e.target.value)||0))))}/>
              </label>
              <p className="field-hint">每组用三个场景、两个随机种子，占用训练卡。监测页可按步数选择一组交给编辑脑核对，训练不会自动发起付费复核。</p>
              <div className="probe-settings">
                {['水库续写','隔离舱对白'].map((example,i) => (
                  <label className="field-group" key={example}>
                    <span className="field-label">复测题 {i+1} · 留空使用{example}</span>
                    <textarea className="minimal-textarea" rows={3} value={cfg.probeExtras?.[i] || ''}
                      onChange={e=>{
                        const next = [...(cfg.probeExtras || ['',''])];
                        next[i] = e.target.value;
                        patchCfg('probeExtras',next);
                      }}
                      placeholder="粘贴另一段剧情，可附这道题自己的前文和人称标签。" />
                  </label>
                ))}
              </div>
              <p className="field-hint">自定题沿用主试写的字数、文风和幕末设置。前文与人称各题独立。</p>
            </>}
            {(cfg.trainMethod==='sft_lora'||cfg.trainMethod==='cpt_lora') && <div className="probe-settings">
              <label className="field-hint"><input type="checkbox" checked={!!cfg.retainSnapshots}
                onChange={e=>patchCfg('retainSnapshots',e.target.checked)} /> 在训练节点保留最近 3 份阶段 LoRA，独立于最终导出</label>
              {cfg.retainSnapshots && <label className="field-group">保存间隔（步）
                <input type="number" min={1} value={cfg.saveSteps} className="minimal-input"
                  onChange={e=>patchCfg('saveSteps',Math.max(1,Math.floor(Number(e.target.value)||1)))} /></label>}
            </div>}
            {(cfg.retainSnapshots || cfg.probeSuite) && !onlineTrainWorkers.some(w=>w.sceneTraining) &&
              <p className="field-hint" role="status">任务将等待支持多题复测和阶段权重的训练节点。</p>}
          </section>

          <div className="train-submit-bar">
            <div className="train-submit-summary">
              <Sparkle size={15} style={{ color: 'var(--text-muted)' }} />
              <span>
                {activeTrainingDatasets.length > 0
                  ? `${currentMethodMeta?.shortLabel} · ${baseModel.trim() || DEFAULT_BASE_MODEL} · ${
                      sourceMode === 'tag' && selectedTag
                        ? `#${selectedTag}（${activeTrainingDatasets.length} 份 / ${totalMergedSamples} 条）`
                        : activeTrainingDatasets[0].name
                    } · ${cfg.precision.toUpperCase()} · ${
                      cfg.maxSteps > 0 ? `Max ${cfg.maxSteps} 步` : `${cfg.epochs} Epochs`
                    }`
                  : '请先选择训练数据集'}
              </span>
            </div>
            <div className="train-submit-actions">
              {editingRun ? (
                <>
                  <button
                    type="button"
                    className="btn btn--lg"
                    disabled={submitting}
                    onClick={() => {
                      setEditingRunId(null);
                      setRunName('');
                    }}
                  >
                    取消编辑
                  </button>
                  <button
                    type="submit"
                    className="btn btn--primary btn--lg"
                    disabled={submitting || activeTrainingDatasets.length === 0}
                  >
                    <Check size={14} weight="bold" />
                    <span>{submitting ? '正在保存…' : '保存排队修改'}</span>
                  </button>
                </>
              ) : willQueueDirectly ? (
                <>
                  <button
                    type="button"
                    className="btn btn--lg"
                    disabled={submitting || activeTrainingDatasets.length === 0}
                    onClick={() => submitTrainingJob({ enqueueOnly: false, openMonitor: true })}
                  >
                    <span>加入并查看监测</span>
                  </button>
                  <button
                    type="submit"
                    className="btn btn--primary btn--lg"
                    disabled={submitting || activeTrainingDatasets.length === 0}
                  >
                    <ListPlus size={15} weight="bold" />
                    <span>
                      {submitting
                        ? '正在入队…'
                        : `加入排队队列（第 #${queuedRuns.length + 1} 位）`}
                    </span>
                  </button>
                </>
              ) : (
                <>
                  <button
                    type="button"
                    className="btn btn--lg"
                    disabled={submitting || activeTrainingDatasets.length === 0}
                    onClick={() => submitTrainingJob({ enqueueOnly: true, openMonitor: false })}
                    title="先暂停自动拉起并将本任务加入预设队列，方便连续预设多组任务后再统一启动"
                  >
                    <ListPlus size={15} />
                    <span>先加入队列（暂不启动）</span>
                  </button>
                  <button
                    type="submit"
                    className="btn btn--primary btn--lg"
                    disabled={submitting || activeTrainingDatasets.length === 0}
                  >
                    <Play size={14} weight="fill" />
                    <span>{submitting ? '正在提交…' : '立即开始训练'}</span>
                  </button>
                </>
              )}
            </div>
          </div>
        </form>
      </div>
    </div>
  );
};
