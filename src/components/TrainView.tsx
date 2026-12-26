import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  CaretDown,
  CaretRight,
  Check,
  Play,
  SlidersHorizontal,
  Sparkle,
  WarningCircle,
} from '@phosphor-icons/react';
import { DEFAULT_TRAINING_CONFIG, GPU_TRAINING_PRESETS } from '../data/presets';
import { api } from '../lib/api';
import type { DatasetItem, GpuWorker, TrainingConfig } from '../types';

interface TrainViewProps {
  preselectedDatasetId: string | null;
  workers: GpuWorker[];
  showToast: (msg: string) => void;
  onRunCreated: (runId: string) => void;
  onGoDatasets: () => void;
}

export const TrainView: React.FC<TrainViewProps> = ({
  preselectedDatasetId,
  workers,
  showToast,
  onRunCreated,
  onGoDatasets,
}) => {
  const [datasets, setDatasets] = useState<DatasetItem[]>([]);
  const [selectedDatasetId, setSelectedDatasetId] = useState<string>(preselectedDatasetId || '');
  const [runName, setRunName] = useState('');
  const [baseModel, setBaseModel] = useState('Qwen/Qwen3-8B');
  const [activePreset, setActivePreset] = useState<string>('t4-qlora');
  const [cfg, setCfg] = useState<TrainingConfig>({ ...DEFAULT_TRAINING_CONFIG });
  const [advancedOpen, setAdvancedOpen] = useState(false);

  const [dsMenuOpen, setDsMenuOpen] = useState(false);
  const [schedMenuOpen, setSchedMenuOpen] = useState(false);
  const [optimMenuOpen, setOptimMenuOpen] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const dsMenuRef = useRef<HTMLDivElement | null>(null);
  const schedMenuRef = useRef<HTMLDivElement | null>(null);
  const optimMenuRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    api
      .datasets()
      .then((res) => {
        setDatasets(res.datasets);
        if (preselectedDatasetId && res.datasets.some((d) => d.id === preselectedDatasetId)) {
          setSelectedDatasetId(preselectedDatasetId);
        } else if (!selectedDatasetId && res.datasets.length > 0) {
          setSelectedDatasetId(res.datasets[0].id);
        }
      })
      .catch(() => {});
  }, [preselectedDatasetId]);

  useEffect(() => {
    const onMouseDown = (e: MouseEvent) => {
      const target = e.target as Node;
      if (dsMenuOpen && dsMenuRef.current && !dsMenuRef.current.contains(target)) setDsMenuOpen(false);
      if (schedMenuOpen && schedMenuRef.current && !schedMenuRef.current.contains(target))
        setSchedMenuOpen(false);
      if (optimMenuOpen && optimMenuRef.current && !optimMenuRef.current.contains(target))
        setOptimMenuOpen(false);
    };
    document.addEventListener('mousedown', onMouseDown);
    return () => document.removeEventListener('mousedown', onMouseDown);
  }, [dsMenuOpen, schedMenuOpen, optimMenuOpen]);

  const selectedDataset = useMemo(
    () => datasets.find((d) => d.id === selectedDatasetId) || null,
    [datasets, selectedDatasetId]
  );

  const applyPreset = (presetId: string) => {
    const found = GPU_TRAINING_PRESETS.find((p) => p.id === presetId);
    if (!found) return;
    setActivePreset(presetId);
    setCfg((prev) => ({ ...prev, ...found.patch }));
  };

  const patchCfg = <K extends keyof TrainingConfig>(key: K, val: TrainingConfig[K]) => {
    setCfg((prev) => ({ ...prev, [key]: val }));
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!selectedDataset) {
      setError('请先在「数据集」中上传或载入一份语料。');
      return;
    }
    setSubmitting(true);
    setError(null);
    try {
      const finalName =
        runName.trim() ||
        `${selectedDataset.name}-r${cfg.loraR}-${new Date().toTimeString().slice(0, 5).replace(':', '')}`;
      const res = await api.createRun({
        datasetId: selectedDataset.id,
        name: finalName,
        baseModel: baseModel.trim() || 'Qwen/Qwen3-8B',
        config: cfg,
      });
      showToast(`训练任务「${res.run.name}」已进入调度队列`);
      onRunCreated(res.run.id);
    } catch (err: any) {
      setError(err?.message || '创建训练任务失败');
    } finally {
      setSubmitting(false);
    }
  };

  const onlineTrainWorkers = workers.filter((w) => w.role === 'both' || w.role === 'train');
  const effectiveBatch = cfg.batchSize * cfg.gradAccum;

  return (
    <div className="page-scroll">
      <div className="page-container page-container--narrow">
        <header className="page-header">
          <div>
            <h1 className="page-title">LoRA 训练配置</h1>
            <p className="page-desc">
              基于 PEFT + Transformers + bitsandbytes。单张 GPU 在训练开始时会自动卸载推理显存，训练完成后自动上传权重并热挂载回写作工作台。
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
                : '当前无训练节点在线（任务将先排队）'}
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
          {/* GPU Preset Bar */}
          <section className="panel">
            <div className="panel-head">
              <h2 className="panel-title">GPU 显存快捷预设</h2>
              <span className="panel-meta">一键匹配显存安全档位，后续仍可微调任意参数</span>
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
              <h2 className="panel-title">任务与语料</h2>
            </div>

            <div className="form-row-2">
              <div className="field-group">
                <label className="field-label">选择训练集</label>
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
                          ? `${selectedDataset.name}（${selectedDataset.sampleCount} 条 · ${selectedDataset.format}）`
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
                                {ds.format} · {ds.sampleCount} 条 · 均长 {ds.avgChars} 字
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
                  训练任务 / LoRA 命名
                </label>
                <input
                  id="run-name"
                  className="minimal-input"
                  value={runName}
                  onChange={(e) => setRunName(e.target.value)}
                  placeholder="留空自动按数据集名称生成"
                />
              </div>
            </div>

            <div className="form-row-2" style={{ marginTop: 12 }}>
              <div className="field-group">
                <label className="field-label" htmlFor="base-model">
                  基座模型 ID
                </label>
                <input
                  id="base-model"
                  className="minimal-input mono"
                  value={baseModel}
                  onChange={(e) => setBaseModel(e.target.value)}
                />
              </div>

              <div className="field-group">
                <label className="field-label">训练目标模式</label>
                <div className="segmented">
                  {(
                    [
                      ['auto', '自动识别'],
                      ['sft', 'SFT 指令微调'],
                      ['cpt', 'CPT 纯文本续训'],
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
            </div>
          </section>

          {/* Core Hyperparameters */}
          <section className="panel">
            <div className="panel-head">
              <h2 className="panel-title">核心超参数</h2>
              <span className="panel-meta mono">Effective Batch = {effectiveBatch}</span>
            </div>

            <div className="form-grid-4">
              <div className="field-group">
                <label className="field-label" htmlFor="p-r">
                  LoRA Rank (r)
                </label>
                <input
                  id="p-r"
                  type="number"
                  min={4}
                  max={256}
                  className="minimal-input mono"
                  value={cfg.loraR}
                  onChange={(e) => patchCfg('loraR', Number(e.target.value) || 16)}
                />
              </div>

              <div className="field-group">
                <label className="field-label" htmlFor="p-alpha">
                  LoRA Alpha
                </label>
                <input
                  id="p-alpha"
                  type="number"
                  min={4}
                  max={512}
                  className="minimal-input mono"
                  value={cfg.loraAlpha}
                  onChange={(e) => patchCfg('loraAlpha', Number(e.target.value) || 32)}
                />
              </div>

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
                  onChange={(e) => patchCfg('learningRate', Number(e.target.value) || 2e-4)}
                />
              </div>

              <div className="field-group">
                <label className="field-label" htmlFor="p-len">
                  Cutoff Length
                </label>
                <input
                  id="p-len"
                  type="number"
                  min={256}
                  max={8192}
                  step={128}
                  className="minimal-input mono"
                  value={cfg.cutoffLen}
                  onChange={(e) => patchCfg('cutoffLen', Number(e.target.value) || 1536)}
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
                      className={`segmented-item ${cfg.precision === val ? 'is-active' : ''}`}
                      onClick={() => patchCfg('precision', val)}
                    >
                      {label}
                    </button>
                  ))}
                </div>
              </div>

              <div className="field-group">
                <label className="field-label">Qwen3 对话模板模式</label>
                <div className="segmented">
                  <button
                    type="button"
                    className={`segmented-item ${!cfg.qwen3Thinking ? 'is-active' : ''}`}
                    onClick={() => patchCfg('qwen3Thinking', false)}
                  >
                    直出正文（推荐小说 SFT）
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
                <span>高级 LoRA、优化器与验证参数</span>
              </span>
              <span className="panel-meta mono">
                {cfg.optim} · {cfg.lrScheduler} · {cfg.targetModules}
              </span>
            </button>

            {advancedOpen && (
              <div className="collapse-body">
                <div className="form-grid-4">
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

                  <div className="field-group">
                    <label className="field-label" htmlFor="p-tm">
                      Target Modules
                    </label>
                    <input
                      id="p-tm"
                      className="minimal-input mono"
                      value={cfg.targetModules}
                      onChange={(e) => patchCfg('targetModules', e.target.value)}
                      placeholder="all-linear 或 q_proj,v_proj"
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
                  <label className="check-pill">
                    <input
                      type="checkbox"
                      checked={cfg.packing}
                      onChange={(e) => patchCfg('packing', e.target.checked)}
                    />
                    <span>Sequence Packing（CPT 长文拼接）</span>
                  </label>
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
                {selectedDataset
                  ? `语料：${selectedDataset.name} · LoRA r=${cfg.loraR} · ${cfg.precision.toUpperCase()} · ${
                      cfg.maxSteps > 0 ? `Max ${cfg.maxSteps} 步` : `${cfg.epochs} Epochs`
                    }`
                  : '请先选择训练数据集'}
              </span>
            </div>
            <button
              type="submit"
              className="btn btn--primary btn--lg"
              disabled={submitting || !selectedDataset}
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
