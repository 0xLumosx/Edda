import React, { useEffect, useState } from 'react';
import { PageLoading } from './Brand';
import { gpuRows, OfflineGpuNodes, type KnownGpu } from './OfflineGpuNodes';
import {
  ArrowsClockwise,
  Brain,
  Check,
  Copy,
  HardDrives,
  Key,
  Plus,
  ShieldCheck,
  Users,
} from '@phosphor-icons/react';
import { DEFAULT_BASE_MODEL } from '../data/presets';
import { api } from '../lib/api';
import { liveEngine } from '../lib/gpuLabels';
import type { AdminOverview, AuthUser, GpuWorker } from '../types';

const nodeStatus: Record<string, string> = {
  idle: '空闲就绪', loading_model: '加载模型中', switching_model: '切换模型中',
  inferring: '推理中', training: '训练中', error: '节点异常',
};

interface NodesViewProps {
  currentUser: AuthUser;
  workers: GpuWorker[];
  offlineGpus: KnownGpu[];
  showToast: (msg: string) => void;
}

export const NodesView: React.FC<NodesViewProps> = ({ currentUser, workers, offlineGpus, showToast }) => {
  const [overview, setOverview] = useState<AdminOverview | null>(null);
  const [loading, setLoading] = useState(true);
  const [joinTab, setJoinTab] = useState<'linux' | 'direct'>('linux');
  const [joinRole, setJoinRole] = useState<'infer' | 'train' | 'both'>('infer');
  const [joinEngine, setJoinEngine] = useState<'transformers' | 'vllm'>('transformers');
  const [joinModel, setJoinModel] = useState(DEFAULT_BASE_MODEL);
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [updatingRoleId, setUpdatingRoleId] = useState<string | null>(null);

  // Storage form state
  const [storageMode, setStorageMode] = useState<'hf' | 's3' | 'shared_fs' | 'local'>('s3');
  const [hfRepoId, setHfRepoId] = useState('');
  const [hfToken, setHfToken] = useState('');
  const [s3Endpoint, setS3Endpoint] = useState('');
  const [s3Bucket, setS3Bucket] = useState('');
  const [s3AccessKey, setS3AccessKey] = useState('');
  const [s3SecretKey, setS3SecretKey] = useState('');
  const [sharedFsDir, setSharedFsDir] = useState('');
  const [savingStorage, setSavingStorage] = useState(false);

  // External Editor Brain API (DeepSeek / OpenAI-compatible)
  const [editorEnabled, setEditorEnabled] = useState(true);
  const [editorBaseUrl, setEditorBaseUrl] = useState('https://api.deepseek.com/v1');
  const [editorModel, setEditorModel] = useState('deepseek-chat');
  const [editorApiKey, setEditorApiKey] = useState('');
  const [savingEditor, setSavingEditor] = useState(false);
  const [testingEditor, setTestingEditor] = useState(false);
  const [editorTestMsg, setEditorTestMsg] = useState<string | null>(null);

  // Optional Embedding API for Hybrid Semantic RAG (50k-word L3 memory)
  const [embEnabled, setEmbEnabled] = useState(false);
  const [embBaseUrl, setEmbBaseUrl] = useState('https://api.siliconflow.cn/v1');
  const [embModel, setEmbModel] = useState('BAAI/bge-m3');
  const [embApiKey, setEmbApiKey] = useState('');
  const [savingEmb, setSavingEmb] = useState(false);
  const [testingEmb, setTestingEmb] = useState(false);
  const [embTestMsg, setEmbTestMsg] = useState<string | null>(null);

  const loadOverview = async () => {
    try {
      const res = await api.adminOverview();
      setOverview(res);
      setStorageMode(res.storage.storageMode);
      setHfRepoId(res.storage.hfRepoId);
      setS3Endpoint(res.storage.s3Endpoint);
      setS3Bucket(res.storage.s3Bucket);
      setSharedFsDir(res.storage.sharedFsDir || '');
      if (res.editorBrain) {
        setEditorEnabled(res.editorBrain.hasApiKey ? res.editorBrain.enabled : true);
        setEditorBaseUrl(res.editorBrain.baseUrl || 'https://api.deepseek.com/v1');
        setEditorModel(res.editorBrain.model || 'deepseek-chat');
      }
      if (res.embeddingApi) {
        setEmbEnabled(Boolean(res.embeddingApi.enabled));
        setEmbBaseUrl(res.embeddingApi.baseUrl || 'https://api.siliconflow.cn/v1');
        setEmbModel(res.embeddingApi.model || 'BAAI/bge-m3');
      }
      if (res.defaultBaseModel) {
        setJoinModel((prev) => prev || res.defaultBaseModel);
      }
    } catch (err: any) {
      showToast(err?.message || '读取管理信息失败');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadOverview();
  }, []);

  const copyText = async (id: string, text: string) => {
    await navigator.clipboard.writeText(text).catch(() => {});
    setCopiedId(id);
    showToast('已复制到剪贴板');
    setTimeout(() => setCopiedId(null), 1600);
  };

  const handleGenerateInvite = async () => {
    try {
      const res = await api.createInvite();
      await loadOverview();
      copyText(res.code, res.code);
      showToast(`已生成并复制邀请码：${res.code}`);
    } catch (err: any) {
      showToast(err?.message || '生成邀请码失败');
    }
  };

  const handleToggleMemberRole = async (member: AdminOverview['members'][number]) => {
    const nextRole = member.role === 'admin' ? 'collaborator' : 'admin';
    const actionLabel = nextRole === 'admin' ? '设为管理员' : '取消管理员权限';
    if (
      !window.confirm(
        nextRole === 'admin'
          ? `确定将「${member.displayName}」设为管理员吗？设后对方可以接入 GPU 节点、签发邀请码并管理存储配置。`
          : `确定取消「${member.displayName}」的管理员权限吗？`
      )
    ) {
      return;
    }
    setUpdatingRoleId(member.id);
    try {
      await api.updateMemberRole(member.id, nextRole);
      setOverview((prev) =>
        prev
          ? {
              ...prev,
              members: prev.members.map((m) => (m.id === member.id ? { ...m, role: nextRole } : m)),
            }
          : prev
      );
      showToast(`已对「${member.displayName}」执行${actionLabel}`);
    } catch (err: any) {
      showToast(err?.message || '修改权限失败');
    } finally {
      setUpdatingRoleId(null);
    }
  };

  const handleRotateToken = async () => {
    if (!window.confirm('轮换 Worker Token 后，已断开重连的节点需使用新 Token 启动。确认轮换吗？')) {
      return;
    }
    try {
      const res = await api.rotateWorkerToken();
      setOverview((prev) => (prev ? { ...prev, workerToken: res.workerToken } : prev));
      showToast('已更新 Worker Token');
    } catch (err: any) {
      showToast(err?.message || '轮换失败');
    }
  };

  const handleSaveStorage = async (e: React.FormEvent) => {
    e.preventDefault();
    setSavingStorage(true);
    try {
      const res = await api.updateStorage({
        storageMode,
        hfRepoId,
        hfToken: hfToken.trim() || undefined,
        s3Endpoint,
        s3Bucket,
        s3AccessKey: s3AccessKey.trim() || undefined,
        s3SecretKey: s3SecretKey.trim() || undefined,
        sharedFsDir,
      });
      setOverview((prev) => (prev ? { ...prev, storage: res.storage } : prev));
      setHfToken('');
      setS3AccessKey('');
      setS3SecretKey('');
      showToast('已保存模型权重存储配置');
    } catch (err: any) {
      showToast(err?.message || '保存失败');
    } finally {
      setSavingStorage(false);
    }
  };

  const handleSaveEditorApi = async (e: React.FormEvent) => {
    e.preventDefault();
    setSavingEditor(true);
    setEditorTestMsg(null);
    try {
      const res = await api.updateEditorApi({
        enabled: editorEnabled,
        baseUrl: editorBaseUrl.trim() || 'https://api.deepseek.com/v1',
        model: editorModel.trim() || 'deepseek-chat',
        apiKey: editorApiKey.trim() || undefined,
      });
      setOverview((prev) => (prev ? { ...prev, editorBrain: res.editorBrain } : prev));
      setEditorApiKey('');
      showToast(
        res.editorBrain.ready
          ? `已启用强模型编辑脑：${res.editorBrain.model}`
          : '已保存编辑脑配置'
      );
    } catch (err: any) {
      showToast(err?.message || '保存编辑脑配置失败');
    } finally {
      setSavingEditor(false);
    }
  };

  const handleClearEditorKey = async () => {
    if (!window.confirm('确定清除已保存的编辑脑 API Key 吗？清除后编辑任务将回退到本地推理卡。')) {
      return;
    }
    try {
      const res = await api.updateEditorApi({ clearApiKey: true });
      setOverview((prev) => (prev ? { ...prev, editorBrain: res.editorBrain } : prev));
      setEditorApiKey('');
      setEditorTestMsg(null);
      showToast('已清除编辑脑 API Key');
    } catch (err: any) {
      showToast(err?.message || '清除失败');
    }
  };

  const handleTestEditorApi = async () => {
    setTestingEditor(true);
    setEditorTestMsg(null);
    try {
      const res = await api.testEditorApi({
        baseUrl: editorBaseUrl.trim() || 'https://api.deepseek.com/v1',
        model: editorModel.trim() || 'deepseek-chat',
        apiKey: editorApiKey.trim() || undefined,
      });
      setEditorTestMsg(`连通正常 · ${res.model} · ${res.latencyMs} ms`);
      showToast(`编辑脑 API 测试通过（${res.latencyMs} ms）`);
    } catch (err: any) {
      setEditorTestMsg(`测试失败：${err?.message || '请检查 Key 与 Base URL'}`);
    } finally {
      setTestingEditor(false);
    }
  };

  const handleSaveEmbeddingApi = async (e: React.FormEvent) => {
    e.preventDefault();
    setSavingEmb(true);
    setEmbTestMsg(null);
    try {
      const res = await api.updateEmbeddingApi({
        enabled: embEnabled,
        baseUrl: embBaseUrl.trim() || 'https://api.siliconflow.cn/v1',
        model: embModel.trim() || 'BAAI/bge-m3',
        apiKey: embApiKey.trim() || undefined,
      });
      setOverview((prev) => (prev ? { ...prev, embeddingApi: res.embeddingApi } : prev));
      setEmbApiKey('');
      showToast(
        res.embeddingApi.ready
          ? `已启用语义向量检索：${res.embeddingApi.model}`
          : '已保存向量检索配置'
      );
    } catch (err: any) {
      showToast(err?.message || '保存向量检索配置失败');
    } finally {
      setSavingEmb(false);
    }
  };

  const handleTestEmbeddingApi = async () => {
    setTestingEmb(true);
    setEmbTestMsg(null);
    try {
      const res = await api.testEmbeddingApi({
        baseUrl: embBaseUrl.trim() || 'https://api.siliconflow.cn/v1',
        model: embModel.trim() || 'BAAI/bge-m3',
        apiKey: embApiKey.trim() || undefined,
      });
      setEmbTestMsg(`连通正常 · ${res.model} · ${res.dims} 维 · ${res.latencyMs} ms`);
      showToast(`Embedding API 测试通过（${res.dims} 维）`);
    } catch (err: any) {
      setEmbTestMsg(`测试失败：${err?.message || '请检查地址与模型名'}`);
    } finally {
      setTestingEmb(false);
    }
  };

  if (loading || !overview) {
    return <PageLoading label="正在加载节点与权限配置…" />;
  }

  const wsProtocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  const publicWsUrl = `${wsProtocol}//${window.location.host}/ws/worker`;
  const token = overview.workerToken;
  const cleanModel = joinModel.trim() || overview.defaultBaseModel || DEFAULT_BASE_MODEL;
  const nodeAlias = `gpu-${joinRole}-1`;

  const linuxScriptCmd = `./scripts/start_linux_worker.sh ${publicWsUrl} ${token} ${joinRole} ${nodeAlias} ${cleanModel} ${joinEngine} 0`;
  const directPythonCmd = `export HF_ENDPOINT=https://hf-mirror.com
export HF_HOME=/root/autodl-tmp/hf_cache
python3 -u worker/edda_worker.py \\
  --server ${publicWsUrl} \\
  --token ${token} \\
  --role ${joinRole} \\
  --engine ${joinEngine} \\
  --name ${nodeAlias} \\
  --model ${cleanModel} \\
  --max-model-len 24576 \\
  --cache-dir /root/autodl-tmp/edda_cache`;

  const adminCount = overview.members.filter((m) => m.role === 'admin').length;

  return (
    <div className="page-scroll">
      <div className="page-container">
        <header className="page-header">
          <div>
            <h1 className="page-title">节点、协作者与存储</h1>
            <p className="page-desc">
              管理员共享面板。接入任意 CUDA GPU 算力节点（支持训推双卡分离与 vLLM 引擎）、授权协作者为管理员，并配置 LoRA 与全参模型的持久化存储。
            </p>
          </div>
        </header>

        {/* GPU Nodes & Join Command */}
        <section className="panel" style={{ marginBottom: 18 }}>
          <div className="panel-head">
            <h2 className="panel-title" style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
              <HardDrives size={16} />
              <span>接入 GPU 算力节点</span>
            </h2>
            <span className="panel-meta tabular">
              {workers.length} 台在线{offlineGpus.length > 0 && ` · ${offlineGpus.length} 台离线`}
            </span>
          </div>

          {gpuRows(workers, offlineGpus).map((worker) => 'telemetryHistory' in worker ? (
            <div className="worker-name-line" key={worker.id}>
              <strong className="worker-name" style={{ overflowWrap: 'anywhere' }}>{worker.name}</strong>
              <span className="model-tag">{worker.role === 'infer' ? '推理' : worker.role === 'train' ? '训练' : '训练和推理'}</span>
              <span className="model-tag">{nodeStatus[worker.status] || worker.status}</span>
              {liveEngine(worker) && <span className="model-tag mono">{liveEngine(worker)}</span>}
              <span className="panel-meta tabular" style={{ overflowWrap: 'anywhere' }}>
                {worker.gpuName}
                {worker.vramTotalMb > 0 && ` · ${(worker.vramTotalMb / 1024).toFixed(1)} GiB`}
                {worker.baseModel && ` · ${worker.baseModel}`}
              </span>
            </div>
          ) : <OfflineGpuNodes key={worker.id} nodes={[worker]} />)}
          <div className="token-row">
            <div className="token-label">
              <span>Worker Token</span>
              <code className="mono">{token}</code>
            </div>
            <div className="toolbar-group">
              <button type="button" className="btn" onClick={() => copyText('wk-token', token)}>
                {copiedId === 'wk-token' ? <Check size={13} /> : <Copy size={13} />}
                <span>复制 Token</span>
              </button>
              <button type="button" className="btn btn--ghost" onClick={handleRotateToken}>
                <ArrowsClockwise size={13} />
                <span>轮换</span>
              </button>
            </div>
          </div>

          <div className="form-row-3" style={{ marginBottom: 12 }}>
            <div className="field-group">
              <label className="field-label">节点角色</label>
              <div className="segmented">
                {(
                  [
                    ['infer', '仅推理'],
                    ['train', '仅训练'],
                    ['both', '训推一体'],
                  ] as const
                ).map(([r, label]) => (
                  <button
                    key={r}
                    type="button"
                    className={`segmented-item ${joinRole === r ? 'is-active' : ''}`}
                    onClick={() => setJoinRole(r)}
                  >
                    {label}
                  </button>
                ))}
              </div>
            </div>

            <div className="field-group">
              <label className="field-label">推理引擎后端</label>
              <div className="segmented">
                <button
                  type="button"
                  className={`segmented-item ${joinEngine === 'transformers' ? 'is-active' : ''}`}
                  onClick={() => setJoinEngine('transformers')}
                >
                  transformers（默认）
                </button>
                <button
                  type="button"
                  className={`segmented-item ${joinEngine === 'vllm' ? 'is-active' : ''}`}
                  onClick={() => setJoinEngine('vllm')}
                >
                  vLLM（Prefix Caching）
                </button>
              </div>
            </div>

            <div className="field-group">
              <label className="field-label" htmlFor="join-model">
                初始底座模型（不锁定）
              </label>
              <input
                id="join-model"
                className="minimal-input mono"
                value={joinModel}
                onChange={(e) => setJoinModel(e.target.value)}
                placeholder="Qwen/Qwen3-14B"
              />
            </div>
          </div>

          <div className="segmented" style={{ maxWidth: 420, marginBottom: 10 }}>
            <button
              type="button"
              className={`segmented-item ${joinTab === 'linux' ? 'is-active' : ''}`}
              onClick={() => setJoinTab('linux')}
            >
              国内 GPU 一键脚本（AutoDL / 优云智算）
            </button>
            <button
              type="button"
              className={`segmented-item ${joinTab === 'direct' ? 'is-active' : ''}`}
              onClick={() => setJoinTab('direct')}
            >
              通用 Python 直连命令
            </button>
          </div>

          <div className="cmd-box">
            <pre className="code-block" style={{ margin: 0, flex: 1 }}>
              {joinTab === 'linux' ? linuxScriptCmd : directPythonCmd}
            </pre>
            <button
              type="button"
              className="btn"
              onClick={() =>
                copyText('join-cmd', joinTab === 'linux' ? linuxScriptCmd : directPythonCmd)
              }
            >
              {copiedId === 'join-cmd' ? <Check size={13} /> : <Copy size={13} />}
              <span>复制</span>
            </button>
          </div>
          <p className="field-hint" style={{ marginTop: 8 }}>
            双卡分离推荐租两台独立单卡：推理卡跑 <code>infer</code>（如 4090 24GB + <code>vllm</code>），训练卡平时关机、提交任务后再开机跑{' '}
            <code>train</code>。脚本会自动设置 <code>HF_ENDPOINT=https://hf-mirror.com</code> 并把缓存落到数据盘。
          </p>
        </section>

        <div className="split-grid">
          {/* Left: Invites & Members with Admin Role Management */}
          <section className="panel">
            <div className="panel-head">
              <h2 className="panel-title" style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                <Key size={15} />
                <span>协作者邀请码</span>
              </h2>
              <button type="button" className="btn btn--primary" onClick={handleGenerateInvite}>
                <Plus size={13} />
                <span>生成邀请码</span>
              </button>
            </div>

            {overview.invites.length === 0 ? (
              <div className="empty-inline">尚未生成邀请码。点击右上角按钮为共同创作者签发一次性邀请码。</div>
            ) : (
              <div className="row-list">
                {overview.invites.map((inv) => {
                  const used = Boolean(inv.used_at);
                  return (
                    <div key={inv.code} className="invite-row">
                      <div className="invite-left">
                        <code className={`mono ${used ? 'is-used' : ''}`}>{inv.code}</code>
                        <span className="invite-status">
                          {used ? `已由 ${inv.used_by_username} 使用` : '未使用'}
                        </span>
                      </div>
                      {!used && (
                        <button
                          type="button"
                          className="link-btn"
                          onClick={() => copyText(inv.code, inv.code)}
                        >
                          {copiedId === inv.code ? '已复制' : '复制'}
                        </button>
                      )}
                    </div>
                  );
                })}
              </div>
            )}

            <div className="panel-head" style={{ marginTop: 22 }}>
              <h2 className="panel-title" style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                <Users size={15} />
                <span>团队成员与管理员权限（{overview.members.length}）</span>
              </h2>
            </div>

            <div className="row-list">
              {overview.members.map((m) => {
                const isSelf = m.id === currentUser.id;
                const isOnlyAdmin = m.role === 'admin' && adminCount <= 1;
                const disableToggle = isSelf || isOnlyAdmin || updatingRoleId === m.id;
                const disabledReason = isSelf
                  ? '不能在界面中取消自己的管理员权限'
                  : isOnlyAdmin
                    ? '至少保留一位管理员'
                    : '';
                return (
                  <div key={m.id} className="invite-row">
                    <div className="invite-left">
                      <strong>{m.displayName}</strong>
                      <span className="mono" style={{ color: 'var(--text-muted)', fontSize: 12 }}>
                        @{m.username}
                      </span>
                      {isSelf && <span className="model-tag">当前账号</span>}
                    </div>
                    <div className="toolbar-group">
                      <span className={`model-tag ${m.role === 'admin' ? 'model-tag--lora' : ''}`}>
                        {m.role === 'admin' && <ShieldCheck size={11} style={{ marginRight: 3 }} />}
                        {m.role === 'admin' ? '管理员' : '协作者'}
                      </span>
                      <button
                        type="button"
                        className="btn btn--ghost"
                        style={{ height: 26, padding: '0 8px', fontSize: 12 }}
                        disabled={disableToggle}
                        title={disabledReason || undefined}
                        onClick={() => handleToggleMemberRole(m)}
                      >
                        {updatingRoleId === m.id
                          ? '保存中…'
                          : m.role === 'admin'
                            ? '取消管理员'
                            : '设为管理员'}
                      </button>
                    </div>
                  </div>
                );
              })}
            </div>
            <p className="field-hint" style={{ marginTop: 10 }}>
              设为管理员的协作者可自行查看 Worker Token、接入 GPU 节点、签发邀请码及配置存储。系统禁止自降权限或降级最后一位管理员。
            </p>
          </section>

          {/* Right: Weight Storage */}
          <section className="panel">
            <div className="panel-head">
              <h2 className="panel-title">模型权重持久化存储</h2>
              <span className="panel-meta">LoRA 与全参模型跨节点同步</span>
            </div>

            <form className="form-stack" onSubmit={handleSaveStorage}>
              <div className="segmented">
                {(
                  [
                    ['s3', 'S3 / 阿里云 OSS'],
                    ['hf', 'HF 私有库'],
                    ['shared_fs', '共享目录'],
                    ['local', '控制面归档'],
                  ] as const
                ).map(([mode, label]) => (
                  <button
                    key={mode}
                    type="button"
                    className={`segmented-item ${storageMode === mode ? 'is-active' : ''}`}
                    onClick={() => setStorageMode(mode)}
                  >
                    {label}
                  </button>
                ))}
              </div>

              {storageMode === 's3' && (
                <>
                  <div className="field-group">
                    <label className="field-label" htmlFor="st-s3-ep">
                      S3 / OSS Endpoint URL
                    </label>
                    <input
                      id="st-s3-ep"
                      className="minimal-input mono"
                      value={s3Endpoint}
                      onChange={(e) => setS3Endpoint(e.target.value)}
                      placeholder="https://oss-cn-beijing.aliyuncs.com"
                    />
                  </div>
                  <div className="field-group">
                    <label className="field-label" htmlFor="st-s3-bk">
                      Bucket 名称
                    </label>
                    <input
                      id="st-s3-bk"
                      className="minimal-input mono"
                      value={s3Bucket}
                      onChange={(e) => setS3Bucket(e.target.value)}
                      placeholder="edda-weights"
                    />
                  </div>
                  <div className="form-row-2">
                    <div className="field-group">
                      <label className="field-label" htmlFor="st-s3-ak">
                        Access Key {overview.storage.hasS3Keys ? '（已保存）' : ''}
                      </label>
                      <input
                        id="st-s3-ak"
                        type="password"
                        className="minimal-input mono"
                        value={s3AccessKey}
                        onChange={(e) => setS3AccessKey(e.target.value)}
                      />
                    </div>
                    <div className="field-group">
                      <label className="field-label" htmlFor="st-s3-sk">
                        Secret Key
                      </label>
                      <input
                        id="st-s3-sk"
                        type="password"
                        className="minimal-input mono"
                        value={s3SecretKey}
                        onChange={(e) => setS3SecretKey(e.target.value)}
                      />
                    </div>
                  </div>
                  <p className="field-hint">
                    国内双卡分离首选阿里云 OSS，LoRA 几秒同步，全参模型按文件分片直传不经过控制面。
                  </p>
                </>
              )}

              {storageMode === 'hf' && (
                <>
                  <div className="field-group">
                    <label className="field-label" htmlFor="st-hf-repo">
                      私有仓库 ID（如 username/edda-models）
                    </label>
                    <input
                      id="st-hf-repo"
                      className="minimal-input mono"
                      value={hfRepoId}
                      onChange={(e) => setHfRepoId(e.target.value)}
                      placeholder="username/edda-models"
                    />
                  </div>
                  <div className="field-group">
                    <label className="field-label" htmlFor="st-hf-token">
                      HF Write Token{' '}
                      {overview.storage.hasHfToken ? '（已保存，留空则保持不变）' : ''}
                    </label>
                    <input
                      id="st-hf-token"
                      type="password"
                      className="minimal-input mono"
                      value={hfToken}
                      onChange={(e) => setHfToken(e.target.value)}
                      placeholder="hf_xxxxxxxxxxxxxxxx"
                    />
                  </div>
                </>
              )}

              {storageMode === 'shared_fs' && (
                <>
                  <div className="field-group">
                    <label className="field-label" htmlFor="st-shared-dir">
                      共享挂载目录路径（双卡同机或共享盘）
                    </label>
                    <input
                      id="st-shared-dir"
                      className="minimal-input mono"
                      value={sharedFsDir}
                      onChange={(e) => setSharedFsDir(e.target.value)}
                      placeholder="/root/autodl-fs/edda_artifacts"
                    />
                  </div>
                  <p className="field-hint">
                    训练卡和推理卡挂载同一目录时（如平台文件存储或双卡同机），LoRA 与几十 GB 的全参模型可直接读写，零网络传输开销。
                  </p>
                </>
              )}

              {storageMode === 'local' && (
                <p className="field-hint">
                  LoRA 权重会打包存至控制面服务器的 <code>data/loras/</code> 目录。注意：为保护控制面磁盘与带宽，全参数微调（Full-FT）不支持上传至控制面本机归档。
                </p>
              )}

              <button type="submit" className="btn btn--primary" disabled={savingStorage}>
                {savingStorage ? '保存中…' : '保存存储配置'}
              </button>
            </form>
          </section>
        </div>

        {/* External Strong-Model Editor Brain API (DeepSeek default) */}
        <section className="panel" style={{ marginTop: 18 }}>
          <div className="panel-head">
            <h2 className="panel-title" style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
              <Brain size={15} />
              <span>强模型编辑脑 API（默认 DeepSeek）</span>
            </h2>
            <div className="worker-pill-static">
              <span
                className={`status-dot ${
                  overview.editorBrain?.ready ? 'status-dot--ok' : 'status-dot--warn'
                }`}
              />
              <span>
                {overview.editorBrain?.ready
                  ? `已生效 · ${overview.editorBrain.model}`
                  : '未配置（编辑脑将回退本地推理卡）'}
              </span>
            </div>
          </div>

          <p className="field-hint" style={{ marginBottom: 12 }}>
            将「反向提炼 SFT」「10 章路线图规划」「自动归档账本/伏笔」「写后防穿帮审校」交由外部强模型 API 处理，本地 14B LoRA 推理卡专心写正文、不被打断也不混入外部文风。API Key 仅保存在控制面服务端，不向前端泄露。
          </p>

          <form className="form-stack" onSubmit={handleSaveEditorApi}>
            <div className="toolbar-group" style={{ flexWrap: 'wrap' }}>
              <button
                type="button"
                className={`tag-filter-pill ${
                  editorBaseUrl.includes('deepseek') && editorModel === 'deepseek-chat' ? 'is-active' : ''
                }`}
                onClick={() => {
                  setEditorBaseUrl('https://api.deepseek.com/v1');
                  setEditorModel('deepseek-chat');
                }}
              >
                DeepSeek V3 (deepseek-chat · 推荐)
              </button>
              <button
                type="button"
                className={`tag-filter-pill ${
                  editorBaseUrl.includes('deepseek') && editorModel === 'deepseek-reasoner' ? 'is-active' : ''
                }`}
                onClick={() => {
                  setEditorBaseUrl('https://api.deepseek.com/v1');
                  setEditorModel('deepseek-reasoner');
                }}
              >
                DeepSeek R1 (deepseek-reasoner · 深度推理)
              </button>
            </div>

            <div className="form-row-2">
              <div className="field-group">
                <label className="field-label" htmlFor="ed-base-url">
                  API Base URL（兼容 OpenAI 协议）
                </label>
                <input
                  id="ed-base-url"
                  className="minimal-input mono"
                  value={editorBaseUrl}
                  onChange={(e) => setEditorBaseUrl(e.target.value)}
                  placeholder="https://api.deepseek.com/v1"
                />
              </div>
              <div className="field-group">
                <label className="field-label" htmlFor="ed-model">
                  模型名称
                </label>
                <input
                  id="ed-model"
                  className="minimal-input mono"
                  value={editorModel}
                  onChange={(e) => setEditorModel(e.target.value)}
                  placeholder="deepseek-chat"
                />
              </div>
            </div>

            <div className="field-group">
              <div className="field-label-row">
                <label className="field-label" htmlFor="ed-api-key">
                  API Key
                  {overview.editorBrain?.hasApiKey
                    ? `（已保存 ${overview.editorBrain.keyPreview}，留空则保持不变）`
                    : ''}
                </label>
                {overview.editorBrain?.hasApiKey && (
                  <button type="button" className="link-btn" onClick={handleClearEditorKey}>
                    清除已存 Key
                  </button>
                )}
              </div>
              <input
                id="ed-api-key"
                type="password"
                className="minimal-input mono"
                value={editorApiKey}
                onChange={(e) => setEditorApiKey(e.target.value)}
                placeholder={overview.editorBrain?.hasApiKey ? '留空保持已保存的 API Key' : 'sk-...'}
              />
            </div>

            <label className="check-pill" style={{ display: 'inline-flex', width: 'fit-content' }}>
              <input
                type="checkbox"
                checked={editorEnabled}
                onChange={(e) => setEditorEnabled(e.target.checked)}
              />
              <span>启用强模型编辑脑（写作台路线/归档/防穿帮审校 + 语料库提炼 SFT 默认使用此 API）</span>
            </label>

            {editorTestMsg && (
              <div className="field-hint mono" style={{ color: editorTestMsg.startsWith('测试失败') ? 'var(--status-error)' : 'var(--status-online, #1b7352)' }}>
                {editorTestMsg}
              </div>
            )}

            <div className="toolbar-group">
              <button type="submit" className="btn btn--primary" disabled={savingEditor}>
                {savingEditor ? '保存中…' : '保存编辑脑配置'}
              </button>
              <button
                type="button"
                className="btn btn--ghost"
                disabled={testingEditor}
                onClick={handleTestEditorApi}
              >
                {testingEditor ? '测试中…' : '测试连通性'}
              </button>
            </div>
          </form>
        </section>

        {/* Optional Embedding API for 50K-Word L3 Hybrid Semantic RAG */}
        <section className="panel" style={{ marginTop: 18 }}>
          <div className="panel-head">
            <h2 className="panel-title">5 万字记忆向量检索 Embedding API（可选）</h2>
            <div className="worker-pill-static">
              <span
                className={`status-dot ${
                  overview.embeddingApi?.ready ? 'status-dot--ok' : 'status-dot--warn'
                }`}
              />
              <span>
                {overview.embeddingApi?.ready
                  ? `混合检索已生效 · ${overview.embeddingApi.model}`
                  : '未配置（默认使用本地 BM25 + 实体加权检索）'}
              </span>
            </div>
          </div>

          <p className="field-hint" style={{ marginBottom: 12 }}>
            兼容 OpenAI <code>/v1/embeddings</code> 协议（支持硅基流动 <code>BAAI/bge-m3</code>、本机 Ollama <code>http://127.0.0.1:11434/v1</code> 等）。配置后，L3 跨章召回自动升级为语义向量 + BM25 混合召回，能跨同义表述命中硬科幻设定与前文伏笔。
          </p>

          <form className="form-stack" onSubmit={handleSaveEmbeddingApi}>
            <div className="form-row-3">
              <div className="field-group">
                <label className="field-label" htmlFor="emb-base-url">
                  Embedding Base URL
                </label>
                <input
                  id="emb-base-url"
                  className="minimal-input mono"
                  value={embBaseUrl}
                  onChange={(e) => setEmbBaseUrl(e.target.value)}
                  placeholder="https://api.siliconflow.cn/v1"
                />
              </div>
              <div className="field-group">
                <label className="field-label" htmlFor="emb-model">
                  模型名
                </label>
                <input
                  id="emb-model"
                  className="minimal-input mono"
                  value={embModel}
                  onChange={(e) => setEmbModel(e.target.value)}
                  placeholder="BAAI/bge-m3"
                />
              </div>
              <div className="field-group">
                <label className="field-label" htmlFor="emb-key">
                  API Key {overview.embeddingApi?.hasApiKey ? `（已存 ${overview.embeddingApi.keyPreview}）` : '（本地 Ollama 可留空）'}
                </label>
                <input
                  id="emb-key"
                  type="password"
                  className="minimal-input mono"
                  value={embApiKey}
                  onChange={(e) => setEmbApiKey(e.target.value)}
                  placeholder={overview.embeddingApi?.hasApiKey ? '留空保持不变' : 'sk-...'}
                />
              </div>
            </div>

            <label className="check-pill" style={{ display: 'inline-flex', width: 'fit-content' }}>
              <input
                type="checkbox"
                checked={embEnabled}
                onChange={(e) => setEmbEnabled(e.target.checked)}
              />
              <span>启用语义向量混合召回（不勾选则仅用零依赖 BM25 + 实体召回）</span>
            </label>

            {embTestMsg && (
              <div
                className="field-hint mono"
                style={{
                  color: embTestMsg.startsWith('测试失败')
                    ? 'var(--status-error)'
                    : 'var(--status-online, #1b7352)',
                }}
              >
                {embTestMsg}
              </div>
            )}

            <div className="toolbar-group">
              <button type="submit" className="btn btn--primary" disabled={savingEmb}>
                {savingEmb ? '保存中…' : '保存向量配置'}
              </button>
              <button
                type="button"
                className="btn btn--ghost"
                disabled={testingEmb}
                onClick={handleTestEmbeddingApi}
              >
                {testingEmb ? '测试中…' : '测试 Embedding'}
              </button>
            </div>
          </form>
        </section>
      </div>
    </div>
  );
};
