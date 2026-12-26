import React, { useEffect, useState } from 'react';
import {
  ArrowsClockwise,
  Check,
  Copy,
  HardDrives,
  Key,
  Plus,
  Users,
} from '@phosphor-icons/react';
import { api } from '../lib/api';
import type { AdminOverview, GpuWorker } from '../types';

interface NodesViewProps {
  workers: GpuWorker[];
  showToast: (msg: string) => void;
}

export const NodesView: React.FC<NodesViewProps> = ({ workers, showToast }) => {
  const [overview, setOverview] = useState<AdminOverview | null>(null);
  const [loading, setLoading] = useState(true);
  const [joinTab, setJoinTab] = useState<'public' | 'local'>('public');
  const [copiedId, setCopiedId] = useState<string | null>(null);

  // Storage form state
  const [storageMode, setStorageMode] = useState<'hf' | 's3' | 'local'>('hf');
  const [hfRepoId, setHfRepoId] = useState('');
  const [hfToken, setHfToken] = useState('');
  const [s3Endpoint, setS3Endpoint] = useState('');
  const [s3Bucket, setS3Bucket] = useState('');
  const [s3AccessKey, setS3AccessKey] = useState('');
  const [s3SecretKey, setS3SecretKey] = useState('');
  const [savingStorage, setSavingStorage] = useState(false);

  const loadOverview = async () => {
    try {
      const res = await api.adminOverview();
      setOverview(res);
      setStorageMode(res.storage.storageMode);
      setHfRepoId(res.storage.hfRepoId);
      setS3Endpoint(res.storage.s3Endpoint);
      setS3Bucket(res.storage.s3Bucket);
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
      });
      setOverview((prev) => (prev ? { ...prev, storage: res.storage } : prev));
      setHfToken('');
      setS3AccessKey('');
      setS3SecretKey('');
      showToast('已保存 LoRA 权重存储配置');
    } catch (err: any) {
      showToast(err?.message || '保存失败');
    } finally {
      setSavingStorage(false);
    }
  };

  if (loading || !overview) {
    return (
      <div className="page-loading">
        <span>正在加载节点与权限配置…</span>
      </div>
    );
  }

  const wsProtocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  const publicWsUrl = `${wsProtocol}//${window.location.host}/ws/worker`;
  const token = overview.workerToken;

  const publicJoinCmd = `./scripts/bootstrap_worker.sh edda ${publicWsUrl} ${token} both colab-gpu-1`;
  const localJoinCmd = `# 1. 本地先建立反向 SSH 桥接（暴露 3880 -> Colab 13880）
./scripts/start_local_bridge.sh edda 3880 13880

# 2. 另一终端把 Colab GPU 注册为 Edda Worker
./scripts/bootstrap_worker.sh edda ws://127.0.0.1:13880/ws/worker ${token} both colab-gpu-1`;

  return (
    <div className="page-scroll">
      <div className="page-container">
        <header className="page-header">
          <div>
            <h1 className="page-title">节点、协作者与存储</h1>
            <p className="page-desc">
              管理员专属面板。通过反向 WebSocket 接入任意一张或多张 Colab GPU，签发一次性邀请码，并配置 LoRA 权重持久化仓库。
            </p>
          </div>
        </header>

        {/* GPU Nodes & Join Command */}
        <section className="panel" style={{ marginBottom: 18 }}>
          <div className="panel-head">
            <h2 className="panel-title" style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
              <HardDrives size={16} />
              <span>接入 Colab GPU 算力节点</span>
            </h2>
            <span className="panel-meta tabular">{workers.length} 台在线</span>
          </div>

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

          <div className="segmented" style={{ maxWidth: 420, marginBottom: 10 }}>
            <button
              type="button"
              className={`segmented-item ${joinTab === 'public' ? 'is-active' : ''}`}
              onClick={() => setJoinTab('public')}
            >
              公网域名 / Mac Mini 反代接入
            </button>
            <button
              type="button"
              className={`segmented-item ${joinTab === 'local' ? 'is-active' : ''}`}
              onClick={() => setJoinTab('local')}
            >
              本地调试 SSH 桥接
            </button>
          </div>

          <div className="cmd-box">
            <pre className="code-block" style={{ margin: 0, flex: 1 }}>
              {joinTab === 'public' ? publicJoinCmd : localJoinCmd}
            </pre>
            <button
              type="button"
              className="btn"
              onClick={() =>
                copyText('join-cmd', joinTab === 'public' ? publicJoinCmd : localJoinCmd)
              }
            >
              {copiedId === 'join-cmd' ? <Check size={13} /> : <Copy size={13} />}
              <span>复制</span>
            </button>
          </div>
          <p className="field-hint" style={{ marginTop: 8 }}>
            单卡模式传 <code>both</code>（训练时自动卸载推理显存、训完自动回挂）；多张 Colab GPU 并行时可分别传{' '}
            <code>train</code> 与 <code>infer</code>，实现边训练边写作互不阻塞。
          </p>
        </section>

        <div className="split-grid">
          {/* Left: Invites & Members */}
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

            <div className="panel-head" style={{ marginTop: 20 }}>
              <h2 className="panel-title" style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                <Users size={15} />
                <span>团队成员（{overview.members.length}）</span>
              </h2>
            </div>

            <div className="row-list">
              {overview.members.map((m) => (
                <div key={m.id} className="invite-row">
                  <div className="invite-left">
                    <strong>{m.displayName}</strong>
                    <span className="mono" style={{ color: 'var(--text-muted)', fontSize: 12 }}>
                      @{m.username}
                    </span>
                  </div>
                  <span className="model-tag">{m.role === 'admin' ? '管理员' : '协作者'}</span>
                </div>
              ))}
            </div>
          </section>

          {/* Right: Weight Storage */}
          <section className="panel">
            <div className="panel-head">
              <h2 className="panel-title">LoRA 权重持久化存储</h2>
              <span className="panel-meta">Colab 释放后不丢权重</span>
            </div>

            <form className="form-stack" onSubmit={handleSaveStorage}>
              <div className="segmented">
                {(
                  [
                    ['hf', 'Hugging Face 私有库'],
                    ['s3', 'S3 (R2 / OSS)'],
                    ['local', '控制台本机归档'],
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

              {storageMode === 'hf' && (
                <>
                  <div className="field-group">
                    <label className="field-label" htmlFor="st-hf-repo">
                      私有仓库 ID（如 0xLumosx/edda-loras）
                    </label>
                    <input
                      id="st-hf-repo"
                      className="minimal-input mono"
                      value={hfRepoId}
                      onChange={(e) => setHfRepoId(e.target.value)}
                      placeholder="username/edda-loras"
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
                  <p className="field-hint">
                    未填写 HF Token 时，Worker 会自动降级回传至控制台本机归档（<code>data/loras/</code>），避免训练结果丢失。
                  </p>
                </>
              )}

              {storageMode === 's3' && (
                <>
                  <div className="field-group">
                    <label className="field-label" htmlFor="st-s3-ep">
                      S3 Endpoint URL
                    </label>
                    <input
                      id="st-s3-ep"
                      className="minimal-input mono"
                      value={s3Endpoint}
                      onChange={(e) => setS3Endpoint(e.target.value)}
                      placeholder="https://<account>.r2.cloudflarestorage.com"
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
                </>
              )}

              {storageMode === 'local' && (
                <p className="field-hint">
                  训练结束的 LoRA 会压缩打包上传至 Mac Mini / 控制台服务器的 <code>data/loras/</code> 目录，无需任何第三方云存储账号。
                </p>
              )}

              <button type="submit" className="btn btn--primary" disabled={savingStorage}>
                {savingStorage ? '保存中…' : '保存存储配置'}
              </button>
            </form>
          </section>
        </div>
      </div>
    </div>
  );
};
