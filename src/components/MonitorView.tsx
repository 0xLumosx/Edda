import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  ArrowRight,
  Check,
  Copy,
  GlobeHemisphereWest,
  LockSimple,
  PenNib,
  Stop,
  TerminalWindow,
  Trash,
  WarningCircle,
} from '@phosphor-icons/react';
import { api } from '../lib/api';
import type {
  GpuWorker,
  RunDetailResponse,
  TrainingLog,
  TrainingMetric,
  TrainingRun,
  TrainingSample,
} from '../types';
import { LineChart } from './LineChart';

interface MonitorViewProps {
  workers: GpuWorker[];
  runs: TrainingRun[];
  selectedRunId: string | null;
  onSelectRunId: (id: string) => void;
  onRefreshRuns: () => void;
  onRefreshModels: () => void;
  onLoadAdapterInWrite: (adapterKey: string) => void;
  liveEventCounter: {
    metric?: { runId: string; item: TrainingMetric };
    log?: { runId: string; item: TrainingLog };
    sample?: { runId: string; item: TrainingSample };
    updateTick: number;
  };
  showToast: (msg: string) => void;
}

const STATUS_META: Record<string, { label: string; dot: string }> = {
  queued: { label: '排队中', dot: 'status-dot--warn' },
  running: { label: '训练中', dot: 'status-dot--streaming' },
  completed: { label: '已完成', dot: 'status-dot--ok' },
  stopped: { label: '已停止保存', dot: 'status-dot--warn' },
  failed: { label: '失败', dot: 'status-dot--error' },
};

const WORKER_STATUS_LABEL: Record<string, string> = {
  idle: '空闲就绪',
  loading_model: '加载模型中',
  inferring: '推理生成中',
  training: 'LoRA 训练中',
  error: '节点异常',
};

function formatEta(sec: number | null): string {
  if (sec == null || sec <= 0) return '—';
  if (sec < 60) return `${sec}s`;
  const m = Math.floor(sec / 60);
  const s = sec % 60;
  return `${m}m ${s}s`;
}

export const MonitorView: React.FC<MonitorViewProps> = ({
  workers,
  runs,
  selectedRunId,
  onSelectRunId,
  onRefreshRuns,
  onRefreshModels,
  onLoadAdapterInWrite,
  liveEventCounter,
  showToast,
}) => {
  const [detail, setDetail] = useState<RunDetailResponse | null>(null);
  const [loadingDetail, setLoadingDetail] = useState(false);
  const [stopping, setStopping] = useState(false);
  const [togglingShare, setTogglingShare] = useState(false);
  const [copiedLogs, setCopiedLogs] = useState(false);
  const logsEndRef = useRef<HTMLDivElement | null>(null);

  const activeRunId = useMemo(() => {
    if (selectedRunId && runs.some((r) => r.id === selectedRunId)) return selectedRunId;
    return runs[0]?.id || null;
  }, [selectedRunId, runs]);

  const fetchDetail = async (runId: string) => {
    setLoadingDetail(true);
    try {
      const res = await api.runDetail(runId);
      setDetail(res);
    } catch {
      // ignore transient
    } finally {
      setLoadingDetail(false);
    }
  };

  useEffect(() => {
    if (!activeRunId) {
      setDetail(null);
      return;
    }
    fetchDetail(activeRunId);
  }, [activeRunId, liveEventCounter.updateTick]);

  // Apply real-time SSE metric/log/sample appends without full refetch flicker
  useEffect(() => {
    const m = liveEventCounter.metric;
    if (!m || !detail || m.runId !== detail.run.id) return;
    setDetail((prev) => {
      if (!prev) return prev;
      const exists = prev.metrics.some((x) => x.step === m.item.step && x.ts === m.item.ts);
      if (exists) return prev;
      return {
        ...prev,
        metrics: [...prev.metrics, m.item],
        run: {
          ...prev.run,
          currentStep: m.item.step,
          latestLoss: m.item.trainLoss ?? prev.run.latestLoss,
          evalLoss: m.item.evalLoss ?? prev.run.evalLoss,
          latestLr: m.item.lr ?? prev.run.latestLr,
        },
      };
    });
  }, [liveEventCounter.metric]);

  useEffect(() => {
    const l = liveEventCounter.log;
    if (!l || !detail || l.runId !== detail.run.id) return;
    setDetail((prev) => {
      if (!prev) return prev;
      return {
        ...prev,
        logs: [...prev.logs.slice(-199), l.item],
      };
    });
  }, [liveEventCounter.log]);

  useEffect(() => {
    const s = liveEventCounter.sample;
    if (!s || !detail || s.runId !== detail.run.id) return;
    setDetail((prev) => {
      if (!prev) return prev;
      return {
        ...prev,
        samples: [...prev.samples, s.item],
      };
    });
  }, [liveEventCounter.sample]);

  useEffect(() => {
    logsEndRef.current?.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  }, [detail?.logs.length]);

  const handleStopRun = async () => {
    if (!detail) return;
    setStopping(true);
    try {
      await api.stopRun(detail.run.id);
      showToast('已发送停止信号，节点将在当前步结束后保存权重');
      onRefreshRuns();
    } catch (err: any) {
      showToast(err?.message || '停止失败');
    } finally {
      setStopping(false);
    }
  };

  const handleDeleteRun = async (run: TrainingRun, e: React.MouseEvent) => {
    e.stopPropagation();
    if (!window.confirm(`确定删除训练记录「${run.name}」吗？`)) return;
    try {
      await api.deleteRun(run.id);
      onRefreshRuns();
      showToast('已删除训练记录');
    } catch (err: any) {
      showToast(err?.message || '删除失败');
    }
  };

  const handleToggleShare = async () => {
    if (!detail?.adapter) return;
    setTogglingShare(true);
    try {
      const nextShared = !detail.adapter.isShared;
      await api.updateLora(detail.adapter.id, { isShared: nextShared });
      setDetail((prev) =>
        prev && prev.adapter ? { ...prev, adapter: { ...prev.adapter, isShared: nextShared } } : prev
      );
      onRefreshModels();
      showToast(nextShared ? '已公开该 LoRA 给团队共同创作者使用' : '已改为仅自己可见');
    } catch (err: any) {
      showToast(err?.message || '切换共享状态失败');
    } finally {
      setTogglingShare(false);
    }
  };

  const handleUseInWrite = async () => {
    if (!detail?.adapter) return;
    try {
      await api.mountLora(detail.adapter.id).catch(() => {});
      onRefreshModels();
      onLoadAdapterInWrite(detail.adapter.adapterKey);
    } catch {
      onLoadAdapterInWrite(detail.adapter.adapterKey);
    }
  };

  const handleCopyLogs = async () => {
    if (!detail?.logs.length) return;
    const text = detail.logs.map((l) => l.line).join('\n');
    await navigator.clipboard.writeText(text).catch(() => {});
    setCopiedLogs(true);
    setTimeout(() => setCopiedLogs(false), 1600);
  };

  const selectedRunSummary = useMemo(
    () => runs.find((r) => r.id === activeRunId) || detail?.run || null,
    [runs, activeRunId, detail]
  );

  const runObj = detail?.run
    ? {
        ...detail.run,
        ...(selectedRunSummary && selectedRunSummary.id === detail.run.id ? selectedRunSummary : {}),
      }
    : selectedRunSummary;

  const progressPct =
    runObj && runObj.totalSteps > 0
      ? Math.min(100, Math.round((runObj.currentStep / runObj.totalSteps) * 100))
      : runObj?.status === 'completed'
        ? 100
        : 0;

  return (
    <div className="page-scroll">
      <div className="page-container">
        <header className="page-header">
          <div>
            <h1 className="page-title">训练与 GPU 实时监测</h1>
            <p className="page-desc">
              实时追踪 Colab GPU 显存、算力利用率与当前账号的 Loss 曲线、试写演化样本；训练结束可直接载入写作台或发布共享。
            </p>
          </div>
        </header>

        {/* Live GPU Worker Telemetry */}
        <section className="panel" style={{ marginBottom: 18 }}>
          <div className="panel-head">
            <h2 className="panel-title">GPU 节点遥测</h2>
            <span className="panel-meta tabular">{workers.length} 台在线</span>
          </div>

          {workers.length === 0 ? (
            <div className="empty-inline">
              暂无在线 GPU 节点。管理员可在「节点与权限」复制接入命令并在 Colab 中启动 Worker。
            </div>
          ) : (
            <div className="worker-telemetry-list">
              {workers.map((w) => {
                const latest = w.latestTelemetry;
                const vramUsedGb = latest ? (latest.vramUsedMb / 1024).toFixed(1) : '0.0';
                const vramTotalGb = ((latest?.vramTotalMb || w.vramTotalMb || 1) / 1024).toFixed(1);
                const statusLabel = w.busyByOther
                  ? '协作者训练占用'
                  : WORKER_STATUS_LABEL[w.status] || w.status;
                const dotClass =
                  w.status === 'training' || w.status === 'inferring'
                    ? 'status-dot--streaming'
                    : w.status === 'idle'
                      ? 'status-dot--ok'
                      : 'status-dot--warn';

                const gpuSeries = [
                  {
                    id: 'vram',
                    label: 'VRAM %',
                    color: 'var(--chart-1)',
                    data: w.telemetryHistory.map((p, idx) => ({
                      x: idx + 1,
                      y: p.vramTotalMb > 0 ? Number(((p.vramUsedMb / p.vramTotalMb) * 100).toFixed(1)) : 0,
                    })),
                    formatValue: (v: number) => `${v.toFixed(0)}%`,
                  },
                  {
                    id: 'util',
                    label: 'GPU 利用率 %',
                    color: 'var(--chart-2)',
                    dashed: true,
                    data: w.telemetryHistory.map((p, idx) => ({
                      x: idx + 1,
                      y: p.gpuUtil,
                    })),
                    formatValue: (v: number) => `${v.toFixed(0)}%`,
                  },
                ];

                return (
                  <div key={w.id} className="worker-telemetry-row">
                    <div className="worker-telemetry-info">
                      <div className="worker-name-line">
                        <span className={`status-dot ${dotClass}`} />
                        <strong className="worker-name">{w.name}</strong>
                        <span className="model-tag">{w.gpuName}</span>
                        <span className="model-tag mono">{w.role}</span>
                      </div>
                      <div className="worker-metrics-strip">
                        <div className="metric-kv">
                          <span>状态</span>
                          <strong>{statusLabel}</strong>
                        </div>
                        <div className="metric-kv">
                          <span>显存</span>
                          <strong className="mono">
                            {vramUsedGb} / {vramTotalGb} GB
                          </strong>
                        </div>
                        <div className="metric-kv">
                          <span>利用率</span>
                          <strong className="mono">{latest ? `${latest.gpuUtil.toFixed(0)}%` : '—'}</strong>
                        </div>
                        <div className="metric-kv">
                          <span>温度 / 功耗</span>
                          <strong className="mono">
                            {latest?.tempC != null ? `${latest.tempC}°C` : '—'}
                            {latest?.powerW != null ? ` · ${latest.powerW}W` : ''}
                          </strong>
                        </div>
                        <div className="metric-kv">
                          <span>已挂 LoRA</span>
                          <strong className="mono">
                            {w.loadedLoras.length > 0 ? w.loadedLoras.join(', ') : '仅基座'}
                          </strong>
                        </div>
                      </div>
                    </div>

                    <div className="worker-telemetry-chart">
                      <LineChart
                        title="显存与算力曲线"
                        subtitle="每 2 秒采样"
                        series={gpuSeries}
                        height={144}
                        yMin={0}
                        yMax={100}
                        xLabelPrefix="#"
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </section>

        {/* Runs Split Layout */}
        <div className="monitor-grid">
          {/* Left: Run History List */}
          <section className="panel" aria-label="我的训练记录">
            <div className="panel-head">
              <h2 className="panel-title">训练任务</h2>
              <span className="panel-meta tabular">{runs.length} 条</span>
            </div>

            {runs.length === 0 ? (
              <div className="empty-inline">
                尚无训练记录。前往「训练」发起一次 LoRA 微调后，所有曲线与日志会在此实时展示。
              </div>
            ) : (
              <div className="run-list">
                {runs.map((r) => {
                  const st = STATUS_META[r.status] || { label: r.status, dot: '' };
                  const isAct = r.id === activeRunId;
                  return (
                    <div
                      key={r.id}
                      role="button"
                      tabIndex={0}
                      className={`run-item ${isAct ? 'is-active' : ''}`}
                      onClick={() => onSelectRunId(r.id)}
                      onKeyDown={(e) => {
                        if (e.key === 'Enter' || e.key === ' ') {
                          e.preventDefault();
                          onSelectRunId(r.id);
                        }
                      }}
                    >
                      <div className="run-item-top">
                        <span className="run-item-name">
                          <span className={`status-dot ${st.dot}`} />
                          <span>{r.name}</span>
                        </span>
                        {r.status !== 'running' && (
                          <button
                            type="button"
                            className="chapter-delete"
                            onClick={(e) => handleDeleteRun(r, e)}
                            aria-label={`删除 ${r.name}`}
                          >
                            <Trash size={13} />
                          </button>
                        )}
                      </div>
                      <div className="run-item-sub">
                        <span>{st.label}</span>
                        <span>·</span>
                        <span className="mono">
                          {r.totalSteps > 0 ? `${r.currentStep}/${r.totalSteps}` : '等待调度'}
                        </span>
                        {r.latestLoss != null && (
                          <>
                            <span>·</span>
                            <span className="mono">loss {r.latestLoss.toFixed(3)}</span>
                          </>
                        )}
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </section>

          {/* Right: Run Detail */}
          <section className="monitor-detail">
            {!runObj ? (
              <div className="panel">
                <div className="empty-inline">在左侧选择一个训练任务以查看详细曲线、试写样本与日志。</div>
              </div>
            ) : (
              <>
                <div className="panel">
                  <div className="run-detail-head">
                    <div>
                      <div className="run-detail-title-row">
                        <h2 className="panel-title" style={{ fontSize: 17 }}>
                          {runObj.name}
                        </h2>
                        <span className="model-tag">
                          <span
                            className={`status-dot ${(STATUS_META[runObj.status] || { dot: '' }).dot}`}
                            style={{ marginRight: 5 }}
                          />
                          {(STATUS_META[runObj.status] || { label: runObj.status }).label}
                        </span>
                      </div>
                      <div className="run-detail-meta">
                        <span>语料：{runObj.datasetName}</span>
                        <span>·</span>
                        <span className="mono">{runObj.baseModel}</span>
                        {runObj.workerGpu && (
                          <>
                            <span>·</span>
                            <span className="mono">{runObj.workerGpu}</span>
                          </>
                        )}
                      </div>
                    </div>

                    <div className="run-detail-actions">
                      {(runObj.status === 'running' || runObj.status === 'queued') && (
                        <button
                          type="button"
                          className="btn"
                          onClick={handleStopRun}
                          disabled={stopping}
                        >
                          <Stop size={13} weight="fill" />
                          <span>{stopping ? '停止中…' : '停止并保存'}</span>
                        </button>
                      )}

                      {detail?.adapter && (
                        <>
                          <button
                            type="button"
                            className="btn"
                            onClick={handleToggleShare}
                            disabled={togglingShare}
                          >
                            {detail.adapter.isShared ? (
                              <GlobeHemisphereWest size={14} />
                            ) : (
                              <LockSimple size={14} />
                            )}
                            <span>{detail.adapter.isShared ? '已对团队共享' : '发布给团队共享'}</span>
                          </button>
                          <button
                            type="button"
                            className="btn btn--primary"
                            onClick={handleUseInWrite}
                          >
                            <PenNib size={14} />
                            <span>在 Write 中试写</span>
                            <ArrowRight size={13} />
                          </button>
                        </>
                      )}
                    </div>
                  </div>

                  {/* Step Progress */}
                  <div className="progress-block">
                    <div className="progress-meta">
                      <span className="mono">
                        Step {runObj.currentStep} / {runObj.totalSteps || '—'} ({progressPct}%)
                      </span>
                      <span className="mono">
                        Loss: {runObj.latestLoss != null ? runObj.latestLoss.toFixed(4) : '—'}
                        {runObj.evalLoss != null ? ` · Eval: ${runObj.evalLoss.toFixed(4)}` : ''}
                        {runObj.etaSec ? ` · ETA ${formatEta(runObj.etaSec)}` : ''}
                      </span>
                    </div>
                    <div className="progress-track">
                      <div className="progress-fill" style={{ width: `${progressPct}%` }} />
                    </div>
                  </div>

                  {runObj.errorMsg && (
                    <div className="error-card" style={{ marginTop: 12, marginBottom: 0 }}>
                      <div style={{ display: 'flex', gap: 8 }}>
                        <WarningCircle size={16} style={{ color: 'var(--status-error)', flexShrink: 0, marginTop: 2 }} />
                        <span>{runObj.errorMsg}</span>
                      </div>
                    </div>
                  )}

                  {detail?.adapter && (
                    <div className="adapter-banner">
                      <span className="mono">
                        LoRA Key: {detail.adapter.adapterKey} · {detail.adapter.sizeMb ?? '—'} MB ·{' '}
                        {detail.adapter.storageUri}
                      </span>
                    </div>
                  )}
                </div>

                {/* Loss & Optimizer Charts */}
                <div className="charts-grid">
                  <LineChart
                    title="Loss 曲线"
                    subtitle="Train / Eval"
                    series={[
                      {
                        id: 'train-loss',
                        label: 'Train Loss',
                        color: 'var(--chart-1)',
                        data: (detail?.metrics || []).map((m) => ({
                          x: m.step,
                          y: m.trainLoss,
                        })),
                        formatValue: (v) => v.toFixed(4),
                      },
                      {
                        id: 'eval-loss',
                        label: 'Eval Loss',
                        color: 'var(--chart-2)',
                        dashed: true,
                        data: (detail?.metrics || []).map((m) => ({
                          x: m.step,
                          y: m.evalLoss,
                        })),
                        formatValue: (v) => v.toFixed(4),
                      },
                    ]}
                    emptyText={loadingDetail ? '加载曲线中…' : '训练步数上报后自动绘制 Loss 曲线'}
                    xLabelPrefix="Step "
                  />

                  <LineChart
                    title="梯度范数与学习率"
                    subtitle="Grad Norm / LR"
                    series={[
                      {
                        id: 'grad-norm',
                        label: 'Grad Norm',
                        color: 'var(--chart-3)',
                        data: (detail?.metrics || []).map((m) => ({
                          x: m.step,
                          y: m.gradNorm,
                        })),
                        formatValue: (v) => v.toFixed(3),
                      },
                      {
                        id: 'lr',
                        label: 'LR ×1e4',
                        color: 'var(--chart-4)',
                        dashed: true,
                        data: (detail?.metrics || []).map((m) => ({
                          x: m.step,
                          y: m.lr != null ? Number((m.lr * 1e4).toFixed(4)) : null,
                        })),
                        formatValue: (v) => `${v.toFixed(2)}e-4`,
                      },
                    ]}
                    emptyText={loadingDetail ? '加载曲线中…' : '等待优化器日志'}
                    xLabelPrefix="Step "
                  />
                </div>

                {/* Periodic Novel Sample Evolution */}
                {detail && detail.samples.length > 0 && (
                  <div className="panel">
                    <div className="panel-head">
                      <h2 className="panel-title">训练期试写样本演化</h2>
                      <span className="panel-meta tabular">{detail.samples.length} 次采样</span>
                    </div>
                    <p className="sample-prompt-line">
                      <strong>固定题干：</strong>
                      {detail.samples[0].prompt}
                    </p>
                    <div className="sample-list">
                      {detail.samples.map((s, idx) => (
                        <div key={idx} className="sample-item">
                          <div className="sample-item-head mono">Step {s.step}</div>
                          <div className="sample-item-prose">{s.output}</div>
                        </div>
                      ))}
                    </div>
                  </div>
                )}

                {/* Live Training Logs */}
                <div className="panel">
                  <div className="panel-head">
                    <h2 className="panel-title" style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                      <TerminalWindow size={15} />
                      <span>实时训练日志</span>
                    </h2>
                    <button type="button" className="link-btn" onClick={handleCopyLogs}>
                      {copiedLogs ? <Check size={12} /> : <Copy size={12} />}
                      <span style={{ marginLeft: 4 }}>{copiedLogs ? '已复制' : '复制'}</span>
                    </button>
                  </div>
                  <div className="log-viewport mono">
                    {!detail || detail.logs.length === 0 ? (
                      <div style={{ color: 'var(--text-muted)' }}>等待 GPU 节点回传日志…</div>
                    ) : (
                      detail.logs.map((l, idx) => (
                        <div key={idx} className="log-line">
                          {l.line}
                        </div>
                      ))
                    )}
                    <div ref={logsEndRef} />
                  </div>
                </div>
              </>
            )}
          </section>
        </div>
      </div>
    </div>
  );
};
