import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  CaretDown,
  CaretRight,
  Check,
  Play,
  SlidersHorizontal,
  Sparkle,
  Tag,
  WarningCircle,
} from '@phosphor-icons/react';
import {
  DEFAULT_BASE_MODEL,
  DEFAULT_TRAINING_CONFIG,
  GPU_TRAINING_PRESETS,
  RECOMMENDED_BASE_MODELS,
  TRAIN_METHOD_OPTIONS,
} from '../data/presets';
import { api } from '../lib/api';
import type { DatasetItem, GpuWorker, LoraAdapter, TrainMethod, TrainingConfig } from '../types';

interface TrainViewProps {
  datasetsVersion: number;
  preselectedDatasetId: string | null;
  preselectedResumeAdapterId: string | null;
  onClearPreselectedResume: () => void;
  adapters: LoraAdapter[];
  workers: GpuWorker[];
  showToast: (msg: string) => void;
  onRunCreated: (runId: string) => void;
  onGoDatasets: () => void;
}

export const TrainView: React.FC<TrainViewProps> = ({
  datasetsVersion,
  preselectedDatasetId,
  preselectedResumeAdapterId,
  onClearPreselectedResume,
  adapters,
  workers,
  showToast,
  onRunCreated,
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
  const [activePreset, setActivePreset] = useState<string>('5090-14b-qlora');
  const [cfg, setCfg] = useState<TrainingConfig>({ ...DEFAULT_TRAINING_CONFIG });
  const [advancedOpen, setAdvancedOpen] = useState(false);

  const [dsMenuOpen, setDsMenuOpen] = useState(false);
  const [resumeMenuOpen, setResumeMenuOpen] = useState(false);
  const [schedMenuOpen, setSchedMenuOpen] = useState(false);
  const [optimMenuOpen, setOptimMenuOpen] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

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
          learningRate: 5e-5,
          dpoBeta: prev.dpoBeta || 0.1,
        };
      }
      if (method === 'cpt_lora') {
        return {
          ...prev,
          trainMethod: method,
          trainMode: 'cpt',
          packing: true,
        };
      }
      return {
        ...prev,
        trainMethod: 'sft_lora',
        trainMode: 'sft',
      };
    });
  };

  const patchCfg = <K extends keyof TrainingConfig>(key: K, val: TrainingConfig[K]) => {
    setCfg((prev) => ({ ...prev, [key]: val }));
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (activeTrainingDatasets.length === 0) {
      setError(
        sourceMode === 'tag'
          ? '请先选择一个包含语料的标签，并至少勾选 1 份数据集。'
          : '请先在「数据集」中上传或载入一份语料。'
      );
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
      const res = await api.createRun({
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
      });
      showToast(`训练任务「${res.run.name}」已进入团队调度队列`);
      onRunCreated(res.run.id);
    } catch (err: any) {
      setError(err?.message || '创建训练任务失败');
    } finally {
      setSubmitting(false);
    }
  };

  const onlineTrainWorkers = workers.filter((w) => w.role === 'both' || w.role === 'train');
  const effectiveBatch = cfg.batchSize * cfg.gradAccum;
  const isFullFt = cfg.trainMethod === 'full_ft';
  const isDpo = cfg.trainMethod === 'dpo_lora';
  const currentMethodMeta = TRAIN_METHOD_OPTIONS.find((m) => m.id === cfg.trainMethod);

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
                  Cutoff Length (最高 16384)
                </label>
                <input
                  id="p-len"
                  type="number"
                  min={256}
                  max={16384}
                  step={256}
                  className="minimal-input mono"
                  value={cfg.cutoffLen}
                  onChange={(e) => patchCfg('cutoffLen', Number(e.target.value) || 4096)}
                />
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
                        placeholder="all-linear 或 q_proj,v_proj"
                      />
                    </div>
                  )}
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
              <span className="panel-meta">每隔 N 步自动用同一段题干试写，在监测页直观对比文风演化</span>
            </div>

            <div className="form-row-probe">
              <div className="field-group" style={{ flex: 1 }}>
                <label className="field-label" htmlFor="p-sample-prompt">
                  固定试写题干（留空则不采样）
                </label>
                <textarea
                  id="p-sample-prompt"
                  className="minimal-textarea"
                  rows={2}
                  value={cfg.samplePrompt}
                  onChange={(e) => patchCfg('samplePrompt', e.target.value)}
                  placeholder="例如：写深夜大雾中人物推开旧修船棚木门时的动作与对白…"
                />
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
            <button
              type="submit"
              className="btn btn--primary btn--lg"
              disabled={submitting || activeTrainingDatasets.length === 0}
            >
              <Play size={14} weight="fill" />
              <span>{submitting ? '正在提交…' : '提交训练任务'}</span>
            </button>
          </div>
        </form>
      </div>
    </div>
  );
};
