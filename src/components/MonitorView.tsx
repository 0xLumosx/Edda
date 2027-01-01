import { checkProbe, reviewProbe } from '../lib/trainingProbe';
import { focusReview, ProbeResult } from './ReviewLocations';
import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  ArrowDown,
  ArrowLineUp,
  ArrowRight,
  ArrowsClockwise,
  ArrowUp,
  CaretDown,
  CaretRight,
  Check,
  Copy,
  Pause,
  PencilSimple,
  PenNib,
  Play,
  Stop,
  TerminalWindow,
  Trash,
  WarningCircle,
  X,
} from '@phosphor-icons/react';
import { api } from '../lib/api';
import type {
  AuthUser,
  GpuWorker,
  RunDetailResponse,
  TrainingLog,
  TrainingMetric,
  TrainingRun,
  TrainingSample,
} from '../types';
import { LineChart } from './LineChart';
import { PlotMonitor, usePlotMonitor } from './PlotMonitor';
import { gpuDisplayName, liveEngine } from '../lib/gpuLabels';
import { gpuRows, OfflineGpuNodes, type KnownGpu } from './OfflineGpuNodes';

interface MonitorViewProps {
  currentUser: AuthUser;
  workers: GpuWorker[];
  offlineGpus: KnownGpu[];
  runs: TrainingRun[];
  queuePaused: boolean;
  onQueuePausedChange: (paused: boolean) => void;
  selectedRunId: string | null;
  onSelectRunId: (id: string) => void;
  onRefreshRuns: () => void;
  onRefreshModels: () => void;
  onLoadAdapterInWrite: (adapterKey: string) => void;
  onContinueTrainingAdapter: (adapterId: string) => void;
  onEditQueuedRun: (runId: string) => void;
  runUpdateTick: number;
  subscribeLiveEvent: (
    fn: (
      ev:
        | { type: 'metric'; runId: string; item: TrainingMetric }
        | { type: 'log'; runId: string; item: TrainingLog }
        | { type: 'sample'; runId: string; item: TrainingSample }
    ) => void
  ) => () => void;
  showToast: (msg: string) => void;
}

const STATUS_META: Record<string, { label: string; dot: string }> = {
  queued: { label: '排队中', dot: 'status-dot--warn' },
  running: { label: '训练中', dot: 'status-dot--streaming' },
  completed: { label: '已完成', dot: 'status-dot--ok' },
  stopped: { label: '已停止保存', dot: 'status-dot--warn' },
  failed: { label: '失败', dot: 'status-dot--error' },
};

const METHOD_LABELS: Record<string, string> = {
  sft_lora: 'SFT LoRA',
  cpt_lora: 'CPT LoRA',
  dpo_lora: 'DPO LoRA',
  full_ft: 'Full-FT 全参',
};

const WORKER_STATUS_LABEL: Record<string, string> = {
  idle: '空闲就绪',
  loading_model: '加载模型中',
  inferring: '推理生成中',
  training: '训练中',
  error: '节点异常',
};

function formatEta(sec: number | null): string {
  if (sec == null || sec <= 0) return '—';
  if (sec < 60) return `${sec}s`;
  const m = Math.floor(sec / 60);
  const s = sec % 60;
  return `${m}m ${s}s`;
}

function TrainingSamples({ samples,config }: { samples: TrainingSample[];config:RunDetailResponse['run']['config'] }) {
  const [reports,setReports]=useState<Record<string,string[]>>({});
  const [busyStep,setBusyStep]=useState<number|null>(null);
  const [problem,setProblem]=useState('');
  const request=useRef<AbortController|null>(null);
  useEffect(()=>()=>request.current?.abort(),[]);
  const list = useRef<HTMLDivElement>(null);
  const id = React.useId();
  const [expanded, setExpanded] = useState<Set<string>>(() => new Set());
  const rows = useMemo(() => samples.map(sample => ({
    sample,
    // Live samples may arrive out of step order or share a step across variants.
    key: `${sample.step}:${sample.ts}:${sample.variant ?? ''}`,
    check: checkProbe(sample.prompt, sample.output, sample.variant),
  })), [samples]);
  const pending = rows.flatMap(({check,key}, i) => check.alerts.length || reports[key]?.length ? [i] : []);
  const needsReview=(step:number)=>rows.filter(r=>r.sample.step===step && reports[r.key]===undefined &&
      r.sample.prompt.includes('【待文风改写的剧情逻辑初稿】'));
  const assess=async(step:number)=>{
    if(request.current)return;
    const chosen=needsReview(step);
    if(!chosen.length||!window.confirm('将本步 '+chosen.length+' 篇改写试写的题干、前文与输出发送给已配置的编辑脑，核对逻辑和停笔。每篇调用一次，按量计费。结果仅在本页保留，不影响训练。'))return;
    const ctrl=new AbortController();
    request.current=ctrl;setBusyStep(step);setProblem('');
    try{
      for(const {sample:s,key} of chosen){
        ctrl.signal.throwIfAborted();
        const report = await reviewProbe(s.prompt, s.output, config, async messages =>
          (await api.editorComplete({
            messages,temperature:0.1,maxTokens:1300,prefer:'editor_api',requireEditor:true,
          }, ctrl.signal)).content);
        ctrl.signal.throwIfAborted();
        setReports(prev=>({...prev,[key]:report}));
      }
    }catch(e){if(!ctrl.signal.aborted)setProblem('本组未核完，已完成的篇目会保留。'+(e as Error).message);}
    finally{request.current=null;setBusyStep(null);}
  };

  function showSample(key: string, open: boolean) {
    setExpanded(prev => {
      const next = new Set(prev);
      if (open) next.add(key);
      else next.delete(key);
      return next;
    });
  }

  function openPending(after = -1) {
    const idx = pending.find(i => i > after);
    if (idx === undefined) return;
    showSample(rows[idx].key, true);
    focusReview(list.current?.querySelector<HTMLButtonElement>(`[data-sample="${idx}"] .sample-toggle`) ?? null);
  }

  return (
    <div className="panel">
      <div className="panel-head">
        <h2 className="panel-title">训练期试写样本演化</h2>
        <span className="panel-meta tabular">{rows.length} 次采样</span>
      </div>
      <p className="sample-prompt-line">
        待复核 {pending.length} / {rows.length} 篇。重合字数为本篇题干与正文去掉标点和空白后，最长连续相同片段的长度。提示不影响训练。
        {pending.length > 0 && <button type="button" className="link-btn"
          onClick={() => openPending()}>展开首篇待复核试写</button>}
        {busyStep!==null && <button type="button" className="link-btn" onClick={()=>request.current?.abort()}>停止核对 Step {busyStep}</button>}
        {problem && <span role="alert">{problem}</span>}
      </p>
      <div className="sample-list" ref={list}>
        {rows.map(({sample: s, key, check: q}, idx) => {
          const open = expanded.has(key);
          const bodyId = `${id}-sample-${idx}`;
          return (
            <div key={key} className="sample-item" data-sample={idx}>
              <div className="sample-item-head">
                <div className="sample-summary tabular">
                  <strong>Step {s.step} · {s.variant || '历史试写'} · <span>{q.chars} 字</span></strong>
                  {(q.alerts.length > 0 || !!reports[key]?.length) && <span className="sample-alert">待复核</span>}
                  {reports[key] && <span>逻辑疑点 {reports[key].length}</span>}
                  <div>
                    <span>内部重复 {q.repeat} 字</span> · <span>输入重合 {q.copy} 字</span> · <span>对白相似 {q.dialogue}%</span>
                  </div>
                </div>
                <button type="button" className="link-btn sample-toggle" aria-expanded={open}
                  aria-controls={bodyId} onClick={() => showSample(key, !open)}>
                  {open ? '收起' : '展开'}<span className="sr-only">第 {idx + 1} 篇试写</span>
                  {open ? <CaretDown size={14} aria-hidden /> : <CaretRight size={14} aria-hidden />}
                </button>
              </div>
              <div id={bodyId} hidden={!open}>
                {open && <>
                  <ProbeResult prompt={s.prompt} output={s.output} alerts={q.alerts} overlap={q.overlap}/>
                  {reports[key]?.map((reason,i)=><p key={i} className="field-hint">{reason}</p>)}
                  {needsReview(s.step).length>0 && <button type="button" className="link-btn"
                    disabled={busyStep!==null} onClick={()=>void assess(s.step)}>核对本步剩余 {needsReview(s.step).length} 篇逻辑（按量计费）</button>}
                  {pending.includes(idx) && idx !== pending.at(-1) &&
                    <button type="button" className="link-btn" onClick={() => openPending(idx)}>展开下一篇待复核试写</button>}
                </>}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}

export const MonitorView: React.FC<MonitorViewProps> = ({
  currentUser,
  workers,
  offlineGpus: rememberedGpus,
  runs,
  queuePaused,
  onQueuePausedChange,
  selectedRunId,
  onSelectRunId,
  onRefreshRuns,
  onRefreshModels,
  onLoadAdapterInWrite,
  onContinueTrainingAdapter,
  onEditQueuedRun,
  runUpdateTick,
  subscribeLiveEvent,
  showToast,
}) => {
  const [detail, setDetail] = useState<RunDetailResponse | null>(null);
  const [loadingDetail, setLoadingDetail] = useState(false);
  const [stopping, setStopping] = useState(false);
  const [clearingQueue, setClearingQueue] = useState(false);
  const [queueBusy, setQueueBusy] = useState(false);
  const [copiedLogs, setCopiedLogs] = useState(false);
  const [renamingRunId, setRenamingRunId] = useState<string | null>(null);
  const [renameDraft, setRenameDraft] = useState('');
  const [renamingSaving, setRenamingSaving] = useState(false);
  const page = useRef<HTMLDivElement>(null);
  const title = useRef<HTMLHeadingElement>(null);
  const [showBackToTop, setShowBackToTop] = useState(false);
  const logViewport = useRef<HTMLDivElement | null>(null);
  const followLogs = useRef(true);
  const fetchSeqRef = useRef(0);
  const isAdmin = currentUser.role === 'admin';
  const plot = usePlotMonitor(isAdmin);
  // A new browser may have never seen a currently disconnected batch member.
  const labels = new Map(rememberedGpus.map(node => [node.id, node]));
  for (const { id, label } of plot.queue?.plotRouting?.active?.selected ?? []) {
    if (!labels.has(id)) labels.set(id, { id, name: gpuDisplayName(id, label), gpuName: label, role: 'infer' });
  }
  for (const worker of workers) labels.delete(worker.id);
  const offlineGpus = [...labels.values()];
  const telemetryRows = gpuRows(workers, offlineGpus);

  const activeRuns = useMemo(() => runs.filter((r) => r.status === 'running'), [runs]);
  const queuedRuns = useMemo(
    () =>
      runs
        .filter((r) => r.status === 'queued')
        .sort((a, b) => (a.queuePosition ?? 9999) - (b.queuePosition ?? 9999) || a.createdAt - b.createdAt),
    [runs]
  );
  const historyRuns = useMemo(
    () => runs.filter((r) => r.status !== 'running' && r.status !== 'queued'),
    [runs]
  );

  const activeRunId = useMemo(() => {
    if (selectedRunId && runs.some((r) => r.id === selectedRunId)) return selectedRunId;
    return activeRuns[0]?.id || queuedRuns[0]?.id || runs[0]?.id || null;
  }, [selectedRunId, runs, activeRuns, queuedRuns]);

  const fetchDetail = async (runId: string) => {
    const seq = ++fetchSeqRef.current;
    setLoadingDetail(true);
    try {
      const res = await api.runDetail(runId);
      if (seq !== fetchSeqRef.current) return;
      setDetail((prev) => {
        if (!prev || prev.run.id !== res.run.id) return res;

        const mergedMetrics = [...res.metrics];
        for (const m of prev.metrics) {
          const exists = mergedMetrics.some(
            (x) =>
              x.step === m.step &&
              x.ts === m.ts &&
              x.trainLoss === m.trainLoss &&
              x.evalLoss === m.evalLoss
          );
          if (!exists) mergedMetrics.push(m);
        }
        mergedMetrics.sort((a, b) => a.step - b.step || a.ts - b.ts);

        const mergedSamples = [...res.samples];
        for (const s of prev.samples) {
          const exists = mergedSamples.some(
            (x) => x.step === s.step && x.variant === s.variant && (x.ts === s.ts || x.output === s.output)
          );
          if (!exists) mergedSamples.push(s);
        }
        mergedSamples.sort((a, b) => a.step - b.step || a.ts - b.ts);

        const mergedLogs = [...res.logs];
        for (const l of prev.logs) {
          const exists = mergedLogs.some((x) => x.ts === l.ts && x.line === l.line);
          if (!exists) mergedLogs.push(l);
        }
        mergedLogs.sort((a, b) => a.ts - b.ts);

        return {
          ...res,
          run: {
            ...res.run,
            currentStep: Math.max(res.run.currentStep, prev.run.currentStep),
          },
          metrics: mergedMetrics,
          samples: mergedSamples,
          logs: mergedLogs.slice(-500),
        };
      });
    } catch {
      // ignore transient
    } finally {
      if (seq === fetchSeqRef.current) setLoadingDetail(false);
    }
  };

  useEffect(() => {
    if (!activeRunId) {
      setDetail(null);
      return;
    }
    fetchDetail(activeRunId);
  }, [activeRunId, runUpdateTick]);

  useEffect(() => {
    return subscribeLiveEvent((ev) => {
      setDetail((prev) => {
        if (!prev || ev.runId !== prev.run.id) return prev;
        if (ev.type === 'metric') {
          const item = ev.item;
          const exists = prev.metrics.some(
            (x) =>
              x.step === item.step &&
              x.ts === item.ts &&
              x.trainLoss === item.trainLoss &&
              x.evalLoss === item.evalLoss
          );
          if (exists) return prev;
          const nextMetrics = [...prev.metrics, item].sort((a, b) => a.step - b.step || a.ts - b.ts);
          const isForward = item.step >= prev.run.currentStep;
          return {
            ...prev,
            metrics: nextMetrics,
            run: {
              ...prev.run,
              currentStep: Math.max(prev.run.currentStep, item.step),
              latestLoss: isForward ? (item.trainLoss ?? prev.run.latestLoss) : prev.run.latestLoss,
              evalLoss: isForward ? (item.evalLoss ?? prev.run.evalLoss) : prev.run.evalLoss,
              latestLr: isForward ? (item.lr ?? prev.run.latestLr) : prev.run.latestLr,
            },
          };
        }
        if (ev.type === 'log') {
          const item = ev.item;
          const dup = prev.logs.some((x) => x.ts === item.ts && x.line === item.line);
          if (dup) return prev;
          return {
            ...prev,
            logs: [...prev.logs.slice(-499), item],
          };
        }
        if (ev.type === 'sample') {
          const item = ev.item;
          const dup = prev.samples.some(
            (x) => x.step === item.step && x.variant === item.variant && (x.ts === item.ts || x.output === item.output)
          );
          if (dup) return prev;
          return {
            ...prev,
            samples: [...prev.samples, item].sort((a, b) => a.step - b.step || a.ts - b.ts),
          };
        }
        return prev;
      });
    });
  }, [subscribeLiveEvent]);

  useEffect(() => { followLogs.current = true; }, [detail?.run.id]);
  useEffect(() => {
    const el = logViewport.current;
    if (el && followLogs.current) el.scrollTop = el.scrollHeight;
  }, [detail?.logs]);

  const handleStopRun = async () => {
    const targetRunId = detail?.run.id || activeRunId;
    if (!targetRunId) return;
    setStopping(true);
    try {
      const res = await api.stopRun(targetRunId);
      if (res.stopping) {
        setDetail((prev) =>
          prev && prev.run.id === targetRunId
            ? { ...prev, run: { ...prev.run, stopping: true } }
            : prev
        );
      }
      showToast(
        res.status === 'stopped'
          ? '已立即停止该训练任务'
          : '已发送停止信号：当前步完成后将保存上传权重；如需立刻释放 GPU 可点「强制删除」'
      );
      onRefreshRuns();
    } catch (err: any) {
      showToast(err?.message || '停止失败');
    } finally {
      setStopping(false);
    }
  };

  const handleDeleteRun = async (run: TrainingRun, e?: React.MouseEvent) => {
    e?.stopPropagation();
    const isRunning = run.status === 'running';
    const msg = isRunning
      ? `「${run.name}」仍在运行中，确定强制停止并从训练队列中删除吗？`
      : run.status === 'queued'
        ? `确定将排队中的「${run.name}」移出训练队列吗？`
        : `确定删除训练记录「${run.name}」吗？（不会删除已保存的模型权重）`;
    if (!window.confirm(msg)) return;
    try {
      await api.deleteRun(run.id, isRunning);
      if (detail?.run.id === run.id) setDetail(null);
      onRefreshRuns();
      showToast(run.status === 'queued' ? '已移出训练队列' : '已删除训练记录');
    } catch (err: any) {
      showToast(err?.message || '删除失败');
    }
  };

  const handleClearQueue = async (scope: 'queued' | 'failed_stopped') => {
    const label = scope === 'queued' ? '所有排队中任务' : '所有失败与已停止记录';
    if (!window.confirm(`确定清空${currentUser.role === 'admin' ? '团队' : '你的'}${label}吗？（不会影响运行中任务及已保存模型权重）`)) {
      return;
    }
    setClearingQueue(true);
    try {
      const res = await api.clearRunQueue({ scope });
      onRefreshRuns();
      showToast(
        res.deletedIds.length > 0
          ? `已清理 ${res.deletedIds.length} 条训练队列记录`
          : '没有可清理的队列记录'
      );
    } catch (err: any) {
      showToast(err?.message || '清理队列失败');
    } finally {
      setClearingQueue(false);
    }
  };

  const handleToggleQueuePaused = async () => {
    setQueueBusy(true);
    try {
      const res = await api.setRunQueuePaused(!queuePaused);
      onQueuePausedChange(res.queuePaused);
      onRefreshRuns();
      showToast(
        res.queuePaused
          ? '已暂停自动接续（当前训练结束后不会自动拉起下一个任务）'
          : queuedRuns.length > 0 && activeRuns.length === 0
            ? '已恢复自动排队，正在拉起队列首位任务'
            : '已恢复自动接续，上一个训练结束后将自动开始下一个'
      );
    } catch (err: any) {
      showToast(err?.message || '切换队列状态失败');
    } finally {
      setQueueBusy(false);
    }
  };

  const handleReorderQueued = async (
    runId: string,
    direction: 'up' | 'down' | 'top',
    e?: React.MouseEvent
  ) => {
    e?.stopPropagation();
    setQueueBusy(true);
    try {
      await api.reorderRunQueue({ runId, direction });
      onRefreshRuns();
      if (direction === 'top') {
        showToast('已将该任务置顶为下一个优先执行');
      }
    } catch (err: any) {
      showToast(err?.message || '调整排队顺序失败');
    } finally {
      setQueueBusy(false);
    }
  };

  const handleDeleteAdapter = async () => {
    if (!detail?.adapter) return;
    if (!window.confirm(`确定删除模型权重「${detail.adapter.name}」吗？`)) return;
    try {
      await api.deleteLora(detail.adapter.id);
      setDetail((prev) => (prev ? { ...prev, adapter: null } : prev));
      onRefreshModels();
      showToast('已删除该训练产物');
    } catch (err: any) {
      showToast(err?.message || '删除失败');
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

  const startRenamingRun = (target: TrainingRun, e?: React.MouseEvent) => {
    e?.stopPropagation();
    if (!isAdmin) return;
    if (target.id !== activeRunId) {
      onSelectRunId(target.id);
    }
    setRenamingRunId(target.id);
    setRenameDraft(target.name);
  };

  const handleRenameSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!runObj || !isAdmin || renamingSaving) return;
    const nextName = renameDraft.trim().slice(0, 80);
    if (!nextName) {
      showToast('训练任务名不能为空');
      return;
    }
    if (nextName === runObj.name) {
      setRenamingRunId(null);
      return;
    }
    setRenamingSaving(true);
    try {
      const res = await api.renameRun(runObj.id, nextName);
      setDetail((prev) =>
        prev && prev.run.id === runObj.id
          ? {
              ...prev,
              run: { ...prev.run, name: res.run.name },
              adapter: prev.adapter ? { ...prev.adapter, name: res.run.name } : null,
            }
          : prev
      );
      setRenamingRunId(null);
      onRefreshRuns();
      if (res.adapterUpdated) onRefreshModels();
      showToast(
        res.adapterUpdated
          ? `已重命名为「${res.run.name}」（关联模型名已同步）`
          : `已重命名为「${res.run.name}」`
      );
    } catch (err: any) {
      showToast(err?.message || '修改训练任务名失败');
    } finally {
      setRenamingSaving(false);
    }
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

  const canStopRun = Boolean(runObj && (runObj.isOwner || currentUser.role === 'admin'));
  const deletableQueuedCount = useMemo(
    () => runs.filter((r) => r.status === 'queued' && (r.isOwner || currentUser.role === 'admin')).length,
    [runs, currentUser.role]
  );
  const deletableFailedStoppedCount = useMemo(
    () =>
      runs.filter(
        (r) =>
          (r.status === 'failed' || r.status === 'stopped') &&
          (r.isOwner || currentUser.role === 'admin')
      ).length,
    [runs, currentUser.role]
  );

  return (
    <div className="page-scroll monitor-scroll" ref={page}
      onScroll={e => setShowBackToTop(e.currentTarget.scrollTop > 160)}>
      <div className="page-container">
        <header className="page-header">
          <div>
            <h1 className="page-title" ref={title} tabIndex={-1}>团队训练与 GPU 监测</h1>
            <p className="page-desc">
              实时追踪各算力节点的显存、算力利用率以及团队全部训练队列的 Loss 曲线与试写演化；训练完成后产物自动对全员开放试写。
            </p>
          </div>
        </header>

        {/* Live GPU Worker Telemetry */}
        <section className="panel" style={{ marginBottom: 18 }}>
          <div className="panel-head">
            <h2 className="panel-title">GPU 节点遥测</h2>
            <span className="panel-meta tabular">
              {workers.length} 台在线{offlineGpus.length > 0 && ` · ${offlineGpus.length} 台离线`}
            </span>
          </div>

          {isAdmin && <PlotMonitor workers={workers} {...plot} />}
          {workers.length === 0 && offlineGpus.length === 0 ? (
            <div className="empty-inline">
              暂无在线 GPU 节点。管理员可在「节点与权限」复制接入命令并启动推理或训练节点。
            </div>
          ) : (
            <div className="worker-telemetry-list">
              {telemetryRows.map((w) => {
                if (!('telemetryHistory' in w)) {
                  return <div key={w.id} className="worker-telemetry-row">
                    <OfflineGpuNodes nodes={[w]} />
                  </div>;
                }
                const latest = w.latestTelemetry;
                const vramUsedGb = latest ? (latest.vramUsedMb / 1024).toFixed(1) : '0.0';
                const vramTotalGb = ((latest?.vramTotalMb || w.vramTotalMb || 1) / 1024).toFixed(1);
                const statusLabel =
                  w.status === 'training' && w.activeRunOwnerName
                    ? `${w.activeRunOwnerName} 训练中`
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
                  <div key={w.id} className={w.status === 'error' ? 'worker-telemetry-row worker-telemetry-row--error' : 'worker-telemetry-row'}>
                    <div className="worker-telemetry-info">
                      <div className="worker-name-line">
                        <span className={`status-dot ${dotClass}`} />
                        <strong className="worker-name">{w.name}</strong>
                        <span className="model-tag">{w.gpuName}</span>
                        <span className="model-tag mono">{w.role}</span>
                        {liveEngine(w) && <span className="model-tag mono">{liveEngine(w)}</span>}
                      </div>
                      <div className="worker-metrics-strip">
                        <div className="metric-kv">
                          <span>状态</span>
                          <strong>{statusLabel}</strong>
                        </div>
                        <div className="metric-kv">
                          <span>当前模型</span>
                          <strong className="mono">{w.activeModelKey || w.baseModel}</strong>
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
                          <span>已挂 LoRA</span>
                          <strong className="mono">
                            {w.loadedLoras.length > 0 ? w.loadedLoras.join(', ') : '仅底座'}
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
          {/* Left: Team Run History List */}
          <section className="panel" aria-label="团队训练记录">
            <div className="panel-head">
              <h2 className="panel-title">团队训练队列</h2>
              <div className="toolbar-group">
                {deletableQueuedCount > 0 && (
                  <button
                    type="button"
                    className="link-btn"
                    disabled={clearingQueue}
                    onClick={() => handleClearQueue('queued')}
                    title="移除所有排队中任务"
                  >
                    清空排队({deletableQueuedCount})
                  </button>
                )}
                {deletableFailedStoppedCount > 0 && (
                  <button
                    type="button"
                    className="link-btn"
                    disabled={clearingQueue}
                    onClick={() => handleClearQueue('failed_stopped')}
                    title="批量清理失败和已停止的历史记录"
                  >
                    清理异常({deletableFailedStoppedCount})
                  </button>
                )}
                <span className="panel-meta tabular">{runs.length} 条</span>
              </div>
            </div>

            {(queuedRuns.length > 0 || queuePaused) && (
              <div className="queue-control-strip">
                <div className="queue-control-left">
                  <span
                    className={`status-dot ${queuePaused ? 'status-dot--warn' : 'status-dot--ok'}`}
                  />
                  <span>
                    {queuePaused
                      ? `自动接续已暂停 · ${queuedRuns.length} 个待执行`
                      : `自动接续已开启 · ${queuedRuns.length} 个待执行`}
                  </span>
                </div>
                <button
                  type="button"
                  className={queuePaused && activeRuns.length === 0 && queuedRuns.length > 0 ? 'btn btn--primary' : 'btn'}
                  style={{ height: 24, padding: '0 8px', fontSize: 11.5 }}
                  disabled={queueBusy}
                  onClick={handleToggleQueuePaused}
                >
                  {queuePaused ? <Play size={11} weight="fill" /> : <Pause size={11} weight="fill" />}
                  <span>
                    {queuePaused
                      ? activeRuns.length === 0 && queuedRuns.length > 0
                        ? '启动队列'
                        : '恢复'
                      : '暂停'}
                  </span>
                </button>
              </div>
            )}

            {runs.length === 0 ? (
              <div className="empty-inline">
                尚无训练记录。前往「训练」发起一次微调后，所有曲线、日志与试写演化会在此实时展示。
              </div>
            ) : (
              <div className="run-list">
                {(activeRuns.length > 0 || queuedRuns.length > 0) && (
                  <>
                    <div className="run-group-label">
                      进行中与待执行队列（{activeRuns.length + queuedRuns.length}）
                    </div>
                    {[...activeRuns, ...queuedRuns].map((r) => {
                      const isStoppingRun = r.status === 'running' && Boolean(r.stopping);
                      const st = isStoppingRun
                        ? { label: '停止中·保存权重', dot: 'status-dot--warn' }
                        : STATUS_META[r.status] || { label: r.status, dot: '' };
                      const isAct = r.id === activeRunId;
                      const canDel = r.isOwner || currentUser.role === 'admin';
                      const qIdx = r.status === 'queued' ? queuedRuns.findIndex((q) => q.id === r.id) : -1;
                      return (
                        <div
                          key={r.id}
                          role="button"
                          tabIndex={0}
                          className={`run-item ${isAct ? 'is-active' : ''}`}
                          onClick={() => {
                            setRenamingRunId(null);
                            onSelectRunId(r.id);
                          }}
                          onKeyDown={(e) => {
                            if (e.key === 'Enter' || e.key === ' ') {
                              e.preventDefault();
                              setRenamingRunId(null);
                              onSelectRunId(r.id);
                            }
                          }}
                        >
                          <div className="run-item-top">
                            <span className="run-item-name">
                              {r.status === 'queued' ? (
                                <span className="queue-pos-badge mono tabular">
                                  #{r.queuePosition ?? qIdx + 1}
                                </span>
                              ) : (
                                <span className={`status-dot ${st.dot}`} />
                              )}
                              <span>{r.name}</span>
                            </span>
                            {canDel && (
                              <div className="run-item-tools" onClick={(e) => e.stopPropagation()}>
                                {r.status === 'running' && isAdmin && (
                                  <button
                                    type="button"
                                    className="icon-btn"
                                    style={{ width: 22, height: 22 }}
                                    onClick={(e) => startRenamingRun(r, e)}
                                    aria-label={`重命名 ${r.name}`}
                                    title="重命名训练任务"
                                  >
                                    <PencilSimple size={12} />
                                  </button>
                                )}
                                {r.status === 'queued' && (
                                  <>
                                    <button
                                      type="button"
                                      className="icon-btn"
                                      style={{ width: 22, height: 22 }}
                                      disabled={queueBusy || qIdx <= 0}
                                      onClick={(e) => handleReorderQueued(r.id, 'up', e)}
                                      aria-label={`上移 ${r.name}`}
                                      title="上移一位"
                                    >
                                      <ArrowUp size={12} />
                                    </button>
                                    <button
                                      type="button"
                                      className="icon-btn"
                                      style={{ width: 22, height: 22 }}
                                      disabled={queueBusy || qIdx === queuedRuns.length - 1}
                                      onClick={(e) => handleReorderQueued(r.id, 'down', e)}
                                      aria-label={`下移 ${r.name}`}
                                      title="下移一位"
                                    >
                                      <ArrowDown size={12} />
                                    </button>
                                    <button
                                      type="button"
                                      className="icon-btn"
                                      style={{ width: 22, height: 22 }}
                                      onClick={(e) => {
                                        e.stopPropagation();
                                        onEditQueuedRun(r.id);
                                      }}
                                      aria-label={`修改预设 ${r.name}`}
                                      title="修改预设参数"
                                    >
                                      <PencilSimple size={12} />
                                    </button>
                                  </>
                                )}
                                <button
                                  type="button"
                                  className="icon-btn"
                                  style={{ width: 22, height: 22 }}
                                  onClick={(e) => handleDeleteRun(r, e)}
                                  aria-label={`删除 ${r.name}`}
                                  title={
                                    r.status === 'running'
                                      ? '强制停止并删除任务'
                                      : '移出训练队列'
                                  }
                                >
                                  <Trash size={12} />
                                </button>
                              </div>
                            )}
                          </div>
                          <div className="run-item-sub">
                            <span>{r.ownerName || '协作者'}</span>
                            <span>·</span>
                            <span>{METHOD_LABELS[r.trainMethod] || r.trainMethod}</span>
                            <span>·</span>
                            <span>
                              {r.status === 'queued'
                                ? queuePaused
                                  ? '已暂停排队'
                                  : '待自动启动'
                                : st.label}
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
                  </>
                )}

                {historyRuns.length > 0 && (
                  <>
                    {(activeRuns.length > 0 || queuedRuns.length > 0) && (
                      <div className="run-group-label" style={{ marginTop: 8 }}>
                        历史记录（{historyRuns.length}）
                      </div>
                    )}
                    {historyRuns.map((r) => {
                      const st = STATUS_META[r.status] || { label: r.status, dot: '' };
                      const isAct = r.id === activeRunId;
                      const canDel = r.isOwner || currentUser.role === 'admin';
                      return (
                        <div
                          key={r.id}
                          role="button"
                          tabIndex={0}
                          className={`run-item ${isAct ? 'is-active' : ''}`}
                          onClick={() => {
                            setRenamingRunId(null);
                            onSelectRunId(r.id);
                          }}
                          onKeyDown={(e) => {
                            if (e.key === 'Enter' || e.key === ' ') {
                              e.preventDefault();
                              setRenamingRunId(null);
                              onSelectRunId(r.id);
                            }
                          }}
                        >
                          <div className="run-item-top">
                            <span className="run-item-name">
                              <span className={`status-dot ${st.dot}`} />
                              <span>{r.name}</span>
                            </span>
                            {canDel && (
                              <div className="run-item-tools" onClick={(e) => e.stopPropagation()}>
                                {isAdmin && (
                                  <button
                                    type="button"
                                    className="icon-btn"
                                    style={{ width: 24, height: 24 }}
                                    onClick={(e) => startRenamingRun(r, e)}
                                    aria-label={`重命名 ${r.name}`}
                                    title="重命名训练任务"
                                  >
                                    <PencilSimple size={13} />
                                  </button>
                                )}
                                <button
                                  type="button"
                                  className="icon-btn"
                                  style={{ width: 24, height: 24 }}
                                  onClick={(e) => handleDeleteRun(r, e)}
                                  aria-label={`删除 ${r.name}`}
                                  title="删除训练记录"
                                >
                                  <Trash size={13} />
                                </button>
                              </div>
                            )}
                          </div>
                          <div className="run-item-sub">
                            <span>{r.ownerName || '协作者'}</span>
                            <span>·</span>
                            <span>{METHOD_LABELS[r.trainMethod] || r.trainMethod}</span>
                            <span>·</span>
                            <span>{st.label}</span>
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
                  </>
                )}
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
                      <div className="run-detail-title-row" style={{ flexWrap: 'wrap' }}>
                        {isAdmin && renamingRunId === runObj.id ? (
                          <form
                            onSubmit={handleRenameSubmit}
                            style={{ display: 'inline-flex', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}
                          >
                            <input
                              className="minimal-input"
                              style={{ height: 30, minWidth: 220, fontSize: 15, fontWeight: 600 }}
                              value={renameDraft}
                              maxLength={80}
                              autoFocus
                              disabled={renamingSaving}
                              onChange={(e) => setRenameDraft(e.target.value)}
                              onKeyDown={(e) => {
                                if (e.key === 'Escape') {
                                  setRenamingRunId(null);
                                }
                              }}
                              aria-label="新的训练任务名"
                            />
                            <button
                              type="submit"
                              className="btn btn--primary"
                              style={{ height: 28, padding: '0 10px' }}
                              disabled={renamingSaving || !renameDraft.trim()}
                            >
                              <Check size={13} />
                              <span>{renamingSaving ? '保存中…' : '保存'}</span>
                            </button>
                            <button
                              type="button"
                              className="btn btn--ghost"
                              style={{ height: 28, padding: '0 8px' }}
                              disabled={renamingSaving}
                              onClick={() => setRenamingRunId(null)}
                            >
                              <X size={13} />
                              <span>取消</span>
                            </button>
                          </form>
                        ) : (
                          <>
                            <h2 className="panel-title" style={{ fontSize: 17 }}>
                              {runObj.name}
                            </h2>
                            {isAdmin && (
                              <button
                                type="button"
                                className="icon-btn"
                                style={{ width: 24, height: 24 }}
                                onClick={(e) => startRenamingRun(runObj, e)}
                                aria-label={`重命名 ${runObj.name}`}
                                title="管理员重命名训练任务"
                              >
                                <PencilSimple size={13} />
                              </button>
                            )}
                          </>
                        )}
                        <span className="model-tag">
                          <span
                            className={`status-dot ${
                              runObj.status === 'running' && runObj.stopping
                                ? 'status-dot--warn'
                                : (STATUS_META[runObj.status] || { dot: '' }).dot
                            }`}
                            style={{ marginRight: 5 }}
                          />
                          {runObj.status === 'running' && runObj.stopping
                            ? '停止中（保存权重中）'
                            : (STATUS_META[runObj.status] || { label: runObj.status }).label}
                        </span>
                        <span className="model-tag">
                          {METHOD_LABELS[runObj.trainMethod] || runObj.trainMethod}
                        </span>
                        {runObj.resumeFromAdapterName && (
                          <span className="model-tag model-tag--lora">
                            续训自 {runObj.resumeFromAdapterName}
                          </span>
                        )}
                      </div>
                      <div className="run-detail-meta">
                        <span>发起人：{runObj.ownerName}{runObj.isOwner ? '（我）' : ''}</span>
                        <span>·</span>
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
                      {runObj.status === 'queued' && canStopRun && (runObj.queuePosition ?? 1) > 1 && (
                        <button
                          type="button"
                          className="btn"
                          disabled={queueBusy}
                          onClick={() => handleReorderQueued(runObj.id, 'top')}
                          title="移至队列首位，当前训练结束后优先启动"
                        >
                          <ArrowLineUp size={14} />
                          <span>优先下一个</span>
                        </button>
                      )}

                      {runObj.status === 'queued' && canStopRun && (
                        <button
                          type="button"
                          className="btn"
                          onClick={() => onEditQueuedRun(runObj.id)}
                          title="在训练配置页修改此排队任务的预设参数"
                        >
                          <PencilSimple size={14} />
                          <span>修改预设</span>
                        </button>
                      )}

                      {(runObj.status === 'running' || runObj.status === 'queued') && canStopRun && (
                        <button
                          type="button"
                          className="btn"
                          onClick={handleStopRun}
                          disabled={stopping || Boolean(runObj.stopping)}
                        >
                          <Stop size={13} weight="fill" />
                          <span>
                            {stopping || runObj.stopping
                              ? '停止保存中…'
                              : runObj.status === 'queued'
                                ? '停止排队'
                                : '停止任务'}
                          </span>
                        </button>
                      )}

                      {canStopRun && (
                        <button
                          type="button"
                          className="btn btn--ghost"
                          onClick={() => handleDeleteRun(runObj)}
                          title={
                            runObj.status === 'running'
                              ? '强制中断当前训练/权重上传并释放 GPU，立即调度下一排队任务'
                              : runObj.status === 'queued'
                                ? '从训练队列中移除'
                                : '删除该训练记录（不影响已保存的模型权重）'
                          }
                        >
                          <Trash size={14} />
                          <span>
                            {runObj.status === 'queued'
                              ? '移出队列'
                              : runObj.status === 'running'
                                ? '强制删除'
                                : '删除记录'}
                          </span>
                        </button>
                      )}

                      {detail?.adapter && (
                        <>
                          {detail.adapter.isOwner && (
                            <button
                              type="button"
                              className="btn btn--ghost"
                              onClick={handleDeleteAdapter}
                              title="仅训练者本人可删除权重"
                            >
                              <Trash size={14} />
                              <span>删除权重</span>
                            </button>
                          )}
                          <button
                            type="button"
                            className="btn"
                            onClick={() => onContinueTrainingAdapter(detail.adapter!.id)}
                            title="以该训练成功版本的权重为起点，加载新语料继续微调"
                          >
                            <ArrowsClockwise size={14} />
                            <span>继续训练</span>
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

                  {runObj.status === 'running' && runObj.stopping && (
                    <div className="warn-callout" role="status" style={{ marginTop: 0, marginBottom: 12 }}>
                      <WarningCircle size={16} weight="fill" className="warn-callout-icon" />
                      <div className="warn-callout-body">
                        <span className="warn-callout-title">正在停止并保存当前权重</span>
                        <span>
                          节点会在当前步完成后导出并上传权重，随后自动释放 GPU 拉起下一排队任务；若不需要保留当前权重，可点击右上角「强制删除」立即中止上传并释放算力。
                        </span>
                      </div>
                    </div>
                  )}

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

                  {runObj.status === 'queued' && (
                    <>
                      <div className="queue-wait-banner">
                        <div className="queue-wait-text">
                          <span className="queue-pos-badge mono tabular">
                            #{runObj.queuePosition ?? 1}
                          </span>
                          <span>
                            {queuePaused
                              ? '自动排队已暂停，恢复后将在训练节点空闲时按序自动开始训练。'
                              : activeRuns.length > 0
                                ? `等待当前运行任务「${activeRuns[0].name}」结束后自动开始训练。`
                                : '等待在线训练节点空闲或上线后自动开始训练。'}
                          </span>
                        </div>
                        {queuePaused && (
                          <button
                            type="button"
                            className="btn btn--primary"
                            style={{ height: 26, padding: '0 10px', fontSize: 12, flexShrink: 0 }}
                            disabled={queueBusy}
                            onClick={handleToggleQueuePaused}
                          >
                            <Play size={11} weight="fill" />
                            <span>{activeRuns.length === 0 ? '立即启动队列' : '恢复自动接续'}</span>
                          </button>
                        )}
                      </div>

                      <div className="preset-summary-grid">
                        <div className="metric-kv">
                          <span>精度 / 长度</span>
                          <strong className="mono">
                            {String(runObj.config?.precision || '4bit').toUpperCase()} · cutoff{' '}
                            {runObj.config?.cutoffLen ?? 4096}
                          </strong>
                        </div>
                        <div className="metric-kv">
                          <span>学习率 / 调度</span>
                          <strong className="mono">
                            {runObj.config?.learningRate != null
                              ? runObj.config.learningRate.toExponential(1)
                              : '—'}{' '}
                            · {runObj.config?.lrScheduler || 'cosine'}
                          </strong>
                        </div>
                        <div className="metric-kv">
                          <span>轮次 / Batch</span>
                          <strong className="mono">
                            {runObj.config?.maxSteps && runObj.config.maxSteps > 0
                              ? `${runObj.config.maxSteps} 步`
                              : `${runObj.config?.epochs ?? '—'} epochs`}{' '}
                            · BS {(runObj.config?.batchSize || 1) * (runObj.config?.gradAccum || 1)}
                          </strong>
                        </div>
                        {runObj.trainMethod !== 'full_ft' && (
                          <div className="metric-kv">
                            <span>LoRA 结构</span>
                            <strong className="mono">
                              r={runObj.config?.loraR ?? 16} · α={runObj.config?.loraAlpha ?? 32} · dropout{' '}
                              {runObj.config?.loraDropout ?? 0.05}
                            </strong>
                          </div>
                        )}
                      </div>
                    </>
                  )}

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
                        {detail.adapter.artifactType === 'full' ? '全参模型' : 'LoRA'} Key:{' '}
                        {detail.adapter.adapterKey} · 训练者：{detail.adapter.ownerName} ·{' '}
                        {detail.adapter.sizeMb ?? '—'} MB · {detail.adapter.storageUri}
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
                {detail && detail.run.id === activeRunId && detail.samples.length > 0 && (
                  <TrainingSamples key={detail.run.id} samples={detail.samples} config={detail.run.config} />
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
                  <div className="log-viewport mono" ref={logViewport} onScroll={e => {
                    const el = e.currentTarget;
                    followLogs.current = el.scrollHeight - el.clientHeight - el.scrollTop <= 16;
                  }}>
                    {!detail || detail.logs.length === 0 ? (
                      <div style={{ color: 'var(--text-muted)' }}>等待 GPU 节点回传日志…</div>
                    ) : (
                      detail.logs.map((l, idx) => (
                        <div key={idx} className="log-line">
                          {l.line}
                        </div>
                      ))
                    )}
                  </div>
                </div>
              </>
            )}
          </section>
        </div>
      </div>
      {showBackToTop && (
        <button type="button" className="icon-btn monitor-back-top" aria-label="回到顶部" title="回到顶部"
          onClick={() => {
            title.current?.focus({ preventScroll: true });
            const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
            page.current?.scrollTo({ top: 0, behavior: reduceMotion ? 'instant' : 'smooth' });
          }}>
          <ArrowLineUp size={20} weight="bold" aria-hidden />
        </button>
      )}
    </div>
  );
};
